// src/runtime/22_init_lifecycle.cuh — Ds41Tp4Runtime init, teardown, GLP, HFD, and PB-cert lifecycle
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/22_init_lifecycle.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// Ds41Tp4Runtime Implementation
// ============================================================================

Ds41Tp4Runtime::Ds41Tp4Runtime() = default;

Ds41Tp4Runtime::~Ds41Tp4Runtime() {
    destroy();
}

static uint64_t read_host_mem_available_mib_cqsp64() noexcept;

static bool cqsp64_shard_eligible(const LayerWeights& lw) noexcept;

// Engine startup runs on the initializing thread. No runtime instance is
// retained here, and standalone runtimes keep their lazy first-SP path.
thread_local bool (*prewarm_prefill_resources)(Ds41Tp4Runtime&, std::string*) = nullptr;

// Keep the CUDA kernel headers in this translation unit.
uint64_t Ds41Tp4Runtime::prefill_w2_startup_digest(uint64_t h) const noexcept {
    using namespace ds41::ced_w2_p24b;
    auto mix = [&](uint64_t v) noexcept {
        h = (h ^ v) * 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(ds41::prefill_w1w3_p24d::env_w1w3_p43a()));
    h = ds41::prefill_p24a::fold_w2_decoupled_tx_startup_digest(
        h, ds41::prefill_p24a::env_w2_decoupled_tx_mode());
    h = ds41::prefill_p24a::fold_w2_decoupled_tx_unified_startup_digest(
        h, ds41::prefill_p24a::env_w2_decoupled_tx_unified());
    h = startup_digest(h, env_ced_w2_p24b(), env_ced_w2_p24b_min_m(), env_ced_w2_p24b_max_m(),
                       cyclic4_ced::env_prefill_moe_p13c_max_m(sp_ranks()), env_m1_p24b(), env_pp_fuse_p43b());
    // Fold all transport-critical prefill W2 overrides so no two ranks can diverge across
    // PingPong, Mode 1/2/4 staged vs Direct-MR, SingleBatch, or CED layers.
    const auto pp_cfg = ds41::pingpong::PingPongConfig::from_env();
    const int pp_min_env = []() noexcept -> int {
        const char* e = std::getenv("DS41_PREFILL_PINGPONG_MIN_M");
        return (e && e[0] != '\0') ? std::max(64, std::atoi(e)) : 0;
    }();
    const bool sp_w2_ovl_env = []() noexcept -> bool {
        const char* e = std::getenv("DS41_SP_W2_OVERLAP");
        return (!e || e[0] == '\0') ? true : (std::atoi(e) != 0);
    }();
    const int pp_m1_bands_env = []() noexcept -> int {
        const char* e = std::getenv("DS41_PP_M1_BANDS");
        return (e && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    uint64_t transport_flags = 0ULL;
    if (env_prefill_opt_enabled()) transport_flags |= 1ULL << 0;
    if (env_prefill_w2_p13e()) transport_flags |= 1ULL << 1;
    if (env_prefill_w2_l2pin()) transport_flags |= 1ULL << 2;
    if (ds41::prefill_p16b::env_w2_direct_mr_tx()) transport_flags |= 1ULL << 3;
    if (ds41::prefill_p16b::env_h16_unified_w2()) transport_flags |= 1ULL << 4;
    if (ds41::prefill_dual_mb::enabled()) transport_flags |= 1ULL << 5;
    if (ds41::prefill_dual_mb::p24a_enabled()) transport_flags |= 1ULL << 6;
    if (ds41::prefill_p24a::env_w2_p24a_enabled()) transport_flags |= 1ULL << 7;
    if (sp_w2_ovl_env) transport_flags |= 1ULL << 8;
    if (env_flag_with_alias("DS41_PP_M1_STAGED_P24A", nullptr, false)) transport_flags |= 1ULL << 9;
    if (env_decode_moe_opt()) transport_flags |= 1ULL << 10;
    if (dspark_cfg_.tc_decode_gemv) transport_flags |= 1ULL << 11;
    if (env_prefill_mhc_p13e()) transport_flags |= 1ULL << 12;
    if (env_prefill_mhc64()) transport_flags |= 1ULL << 13;
    if (env_prefill_mhc_skip_h4b()) transport_flags |= 1ULL << 14;
    if (ds41::ced_w2_p18b::env_ced_w2_stream_p18b()) transport_flags |= 1ULL << 15;
    if (ced_cyclic4_on()) transport_flags |= 1ULL << 16;
    if (ds41::cyclic4_ced::env_ced_c4_fused_idx_ag()) transport_flags |= 1ULL << 17;
    if (env_longctx_opt()) transport_flags |= 1ULL << 18;
    if (env_enc_cqsp64()) transport_flags |= 1ULL << 19;
    if (ds41::prefill_cqsp64::env_dec_cqsp64_enabled()) transport_flags |= 1ULL << 20;
    if (ds41::prefill_cqsp64::env_local_pair_kv_any_m()) transport_flags |= 1ULL << 21;
    if (env_l39_prefill_tail_trim()) transport_flags |= 1ULL << 22;
    if (env_graph_ring_argmax()) transport_flags |= 1ULL << 23;
    if (env_wormhole_low_m()) transport_flags |= 1ULL << 24;
    if (ds41::decode_moe_lpt::lpt_early_w2_env_default()) transport_flags |= 1ULL << 25;
    if (ds41::c1::opt_in(std::getenv("DS41_TTFT_LPT_PAIR"))) transport_flags |= 1ULL << 26;
    if (env_flag_default_on("DS41_TTFT_LPT")) transport_flags |= 1ULL << 27;
    if (dspark_cfg_.decode_fused) transport_flags |= 1ULL << 28;
    if (env_defer_dspark_seed()) transport_flags |= 1ULL << 29;
    if (dspark_cfg_.mtp2_demand_prune) transport_flags |= 1ULL << 30;
    if (ds41::dspark_diet_p20a::env_dspark_mk_shortlist_1ag()) transport_flags |= 1ULL << 31;
    if (dspark_cfg_.direct_mr) transport_flags |= 1ULL << 32;
    if (dspark_cfg_.dense_fp4) transport_flags |= 1ULL << 33;
    if (env_dspark_int8_head()) transport_flags |= 1ULL << 34;
    if (env_dspark_int4_head()) transport_flags |= 1ULL << 35;
    if (env_dspark_graph()) transport_flags |= 1ULL << 36;
    if (env_dspark_ring_graph()) transport_flags |= 1ULL << 37;
    if (env_prefill_mhc_direct_moe_ag()) transport_flags |= 1ULL << 38;
    {
        const char* prof_env = std::getenv("DS41_PROFILE_STEP");
        if (prof_env && std::atoi(prof_env) != 0) transport_flags |= 1ULL << 39;
    }
    if (env_flag_with_alias("DS41_PP_M1_SHW2_OVL", nullptr, true)) transport_flags |= 1ULL << 40;
    if (pp_cfg.hybrid_16k_w1w3) transport_flags |= 1ULL << 41;
    if (pp_cfg.h16_asym_split) transport_flags |= 1ULL << 42;
    if (ds41::prefill_cqsp64::env_cqsp64_all_chunks()) transport_flags |= 1ULL << 43;
    if (ds41::prefill_p16b::env_prefill_inband_shared_w2()) transport_flags |= 1ULL << 44;
    if (env_decode_short_idx_skip()) transport_flags |= 1ULL << 45;
    if (env_prefill_attn_opt()) transport_flags |= 1ULL << 46;
    if (ds41::prefill_p21b::env_prefill_mhc_p21b()) transport_flags |= 1ULL << 47;
    if (env_prefill_cublaslt_enabled()) transport_flags |= 1ULL << 48;
    if (env_engram_sp_grid()) transport_flags |= 1ULL << 49; // block grid of the lockstep fetch_rows
    transport_flags |= static_cast<uint64_t>(kv_search_mode_) << 50; // bits 50 and 51
    mix(0x50465732454E5637ULL); // "PFW2ENV7"
    mix(transport_flags);
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::prefill_p16b::env_w2_direct_mr_bands())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::prefill_p16b::env_h16_w2_bands())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::prefill_moe_tma::env_moe_tma_w2_mode())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_m1_bands_env)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::ced_w2_p18b::env_ced_w2_stream_min_m())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::ced_w2_p18b::env_ced_w2_stream_max_m())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::cyclic4_ced::env_ced_c4_cont_min_m())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::cyclic4_ced::env_ced_c4_exit_layer())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(env_sp_min_m())));
    // Picks the MoE wire protocol of small prefill chunks and the row count from which they are sharded.
    if (const unsigned fast = ds41::force_prefill_fast::startup_mask(ds41::force_prefill_fast::mask())) {
        mix(0x4650464153543031ULL); // "FPFAST01"
        mix(static_cast<uint64_t>(fast));
    }
    mix(static_cast<uint64_t>(static_cast<uint32_t>(env_strided_enc_indexer_mode())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(env_strided_enc_indexer_min_clen())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int>(ds41::decode_moe_lpt::decode_moe_lpt_env_mode()))));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::decode_moe_lpt::decode_moe_lpt_fused_mode_env_default())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(dspark_cfg_.c16_blk)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::dspark_diet_p20a::env_tristate("DS41_DSPARK_MK_INT8"))));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(ds41::engram_dedup_p24d::env_engram_dedup_p24d_mode())));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.requested_mode)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.w2_num_bands)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.min_pingpong_tokens)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.auto_min_pingpong_tokens)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.hybrid_16k_min_tokens)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_cfg.h16_ma_tokens)));
    mix(static_cast<uint64_t>(static_cast<uint32_t>(pp_min_env)));
    {
        const float bsc = env_dspark_base_scale();
        const float msc = env_dspark_mk_scale();
        uint32_t bsc_bits = 0u, msc_bits = 0u;
        std::memcpy(&bsc_bits, &bsc, sizeof(bsc_bits));
        std::memcpy(&msc_bits, &msc, sizeof(msc_bits));
        mix((static_cast<uint64_t>(bsc_bits) << 32) | static_cast<uint64_t>(msc_bits));
    }
    h = ds41::scratch_arena::mix_startup_digest(h, pf_scratch_enabled_);
    mix(paired_32k_w2_decoupled_tx_allowed_ ? 1ULL : 0ULL);
    // Other rows in the lists of the experts would mean other experts to wait for.
    if (const int tail = weights_ ? ds41::ced_tail::mask_from_env(weights_->world_size()) : 0) {
        mix(0x4345445441494C31ULL); // "CEDTAIL1"
        mix(static_cast<uint64_t>(tail));
    }
    return ds41::paired_32k::mix_28b_unblocked_c1_startup_digest(h, paired_32k_unblocked_c1_);
}

uint64_t Ds41Tp4Runtime::prefill_transport_hw_digest() const noexcept {
    auto mix = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= (h >> 30);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= (h >> 27);
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    };
    const bool l2pin_hw_ok = (l2_persist_max_bytes_ > 0u) && (l2_policy_max_win_bytes_ > 0u);
    uint64_t h = 0x5046545248573032ULL; // "PFTRHW02"
    uint64_t flags = 0ULL;
    if (l2pin_hw_ok) flags |= 1ULL << 0;
    if (comm_.sp_w2_overlap_enabled) flags |= 1ULL << 1;
    if (comm_.w2_direct_mr_enabled) flags |= 1ULL << 2;
    if (comm_.w2_direct_mr_cdfp16_enabled) flags |= 1ULL << 3;
    if (d_moe_out_band_ != nullptr) flags |= 1ULL << 4;
    if (d_sub_out_band_bf16_ != nullptr) flags |= 1ULL << 5;
    if (comm_stream_ != nullptr) flags |= 1ULL << 6;
    if (static_cast<bool>(comm_.w2_direct_mr_reserve_tx) &&
        static_cast<bool>(comm_.w2_direct_mr_signal_tx) &&
        static_cast<bool>(comm_.w2_direct_mr_wait_reduce)) flags |= 1ULL << 7;
    if (static_cast<bool>(comm_.w2_direct_mr_signal_tx_decoupled) &&
        static_cast<bool>(comm_.w2_direct_mr_wait_reduce_band)) flags |= 1ULL << 8;
    if (mhc_onthefly_fp32_) flags |= 1ULL << 9;
    if (resw2_ready_) flags |= 1ULL << 10;
    if (comm_.ring_direct_a2a_active) flags |= 1ULL << 11;
    if (static_cast<bool>(comm_.alltoall_idx_q) || static_cast<bool>(comm_.alltoall_bytes)) flags |= 1ULL << 12;
    if (d_iq_packed_ != nullptr) flags |= 1ULL << 13;
    if (kv_pool_.d_idx_k_packed_pool() != nullptr) flags |= 1ULL << 14;
    if (d_c4_pos_sp_ != nullptr && d_c4_slot_sp_ != nullptr) flags |= 1ULL << 15;
    if (enc_cqsp64_enabled_) flags |= 1ULL << 16;
    if (enc_cqsp64_needs_lazy_gather_) flags |= 1ULL << 17;
    if (dec_cqsp64_enabled_) flags |= 1ULL << 18;
    if (dec_cqsp64_needs_lazy_gather_) flags |= 1ULL << 19;
    if (comm_.allgather_decode_bytes_graph_capturable) flags |= 1ULL << 20;
    if (comm_.wormhole_roce_enabled) flags |= 1ULL << 21;
    if (comm_.wormhole_high_m_rsag_enabled) flags |= 1ULL << 22;
    if (comm_.lpt_wormhole_2wave_enabled) flags |= 1ULL << 23;
    if (d_moe_lpt_state_ != nullptr) flags |= 1ULL << 24;
    if (d_wormhole_wave_sync_ != nullptr) flags |= 1ULL << 25;
    if (cuda_graph_enabled_) flags |= 1ULL << 26;
    if (d_dspark_mk_i8_w_ != nullptr && d_dspark_mk_i8_sc_ != nullptr) flags |= 1ULL << 27;
    if (dspark_sl_cap_k_ >= kMaxSpecK) flags |= 1ULL << 28;
    if (dspark_dense_fp4_ready_) flags |= 1ULL << 29;
    if (res16_adapter_.valid() && !res16_adapter_.is_global_identity_noop()) flags |= 1ULL << 30;
    h = mix(h, flags);
    // Both halves of KV search require Wide loads. Compare the effective choice
    // per layer, never addresses. All eligible row counts have the same alignment test.
    if (kv_search_mode_) {
        uint64_t layers = 0;
        if (weights_ && env_longctx_opt() && d_iq_packed_ && kv_pool_.d_idx_k_packed_pool() &&
            decode_fused_ && tc_decode_gemv_ && batch_invariant_exact_ > 0) {
            for (int l = 0; l < kNumLayers; ++l) {
                if (!is_index_source_layer(l) || !weights_->has_layer(l)) continue;
                const auto& lw = weights_->layer(l);
                if (lw.idx_wq_b.cols == kQLoraRank && lw.idx_weights_proj.dtype == pack::DTYPE_BF16 &&
                    ds41::kv_search::front_ok(1, d_act_fp8_, d_act_scale_, lw.idx_wq_b.weight, lw.idx_wq_b.scale,
                                              d_x_norm_, lw.idx_weights_proj.data))
                    layers |= 1ULL << l;
            }
        }
        h = mix(h, layers);
    }
    // Unconditionally hash exact per-layer CQSP-64 membership and attention-sink width
    // (1 = ready, 4 = pending F32 sink shard, 2 = pending BF16 sink shard, 0 = none),
    // independent of DS41_PREWARM_CQSP64.
    const int sp_min = ds41::prefix_resume::sp_min_rows_from_env(effective_batch_invariant_exact() > 0, sp_ranks());
    const bool sp = comm_.sp_prefill_enabled && static_cast<bool>(comm_.allgather_bytes) &&
                    static_cast<bool>(comm_.reducescatter_f32_to_bf16) && cfg_.max_batch_tokens >= sp_min;
    const bool enc = sp && cfg_.start_layer < kNumEncoderLayers &&
                     env_enc_cqsp64() && enc_cqsp64_needs_lazy_gather_;
    const bool dec = sp && cfg_.end_layer > kNumEncoderLayers &&
                     prefill_cqsp64::env_dec_cqsp64_enabled() && dec_cqsp64_needs_lazy_gather_;
    const bool phys = sp && env_cqsp64_phys_cache() && (kv_pool_.d_comp_kv_fp4_pool() != nullptr);
    const bool all_chunks = prefill_cqsp64::env_cqsp64_all_chunks();
    const uint64_t plan_hdr = (enc ? 1ULL : 0ULL) | (dec ? 2ULL : 0ULL) |
                              (phys ? 4ULL : 0ULL) | (sp ? 8ULL : 0ULL) |
                              (all_chunks ? 16ULL : 0ULL);
    h = mix(h, plan_hdr);
    if (weights_) {
        for (int l = 0; l < prefill_cqsp64::kDecCqsp64EndLayer; ++l) {
            uint64_t code = 0ULL;
            if (enc_cqsp64_layers_[static_cast<size_t>(l)].ready) {
                code = 1ULL;
            } else if ((l < kNumEncoderLayers ? enc : dec) && weights_->has_layer(l)) {
                const auto& lw = weights_->layer(l);
                if (cqsp64_shard_eligible(lw)) {
                    code = (lw.attn_sink.dtype == pack::DTYPE_F32) ? 4ULL : 2ULL;
                }
            }
            h = mix(h, (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 8) | code);
        }
    }
    h = mix(h, (static_cast<uint64_t>(static_cast<uint32_t>(enc_cqsp64_num_sharded_)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(dec_cqsp64_num_sharded_)));
    h = mix(h, static_cast<uint64_t>(comm_.w2_direct_mr_max_q_bytes));
    h = mix(h, static_cast<uint64_t>(comm_.w2_direct_mr_cdfp16_cap_q_elems));
    h = mix(h, static_cast<uint64_t>(comm_.w2_direct_mr_pairwise_min_bytes));
    h = mix(h, static_cast<uint64_t>(comm_.w2_direct_mr_ring_slots));
    return h;
}

bool Ds41Tp4Runtime::init(
    const Ds41ModelWeights* weights,
    const ForwardConfig& cfg,
    const Tp4CommHooks& comm,
    const EngramRuntimeProvider& engram,
    std::string* err_out
) {
    if (teardown_quarantined_) {
        if (err_out) *err_out = "Cannot re-initialize a teardown-quarantined Ds41Tp4Runtime";
        return false;
    }
    // Suspend any active thread-local runtime override for the entire init() body
    // so startup snapshot reads and init_early_work() always observe the process env.
    TcDecodeGemvSuspendGuard init_env_guard;
    destroy();
    if (teardown_quarantined_) {
        if (err_out) *err_out = "Teardown quarantined Ds41Tp4Runtime during re-initialization";
        return false;
    }
    if (!weights || cfg.max_slots <= 0 || cfg.max_slots > kMaxSlots || cfg.max_batch_tokens <= 0 || cfg.max_batch_tokens > kMaxPrefillBatch) {
        if (err_out) *err_out = "Invalid Ds41Tp4Runtime init arguments";
        return false;
    }

    owns_resources_ = true; // from here on destroy() has something to release
    tp2_one_w2_ = OneW2::Unknown; // the ranks agree again, perhaps other ones
    tp2_one_w2_min_m_ = ds41::tp2_one_w2::env_min_rows();
    weights_ = weights;
    cfg_ = cfg;
    ds41::tp::TpCapabilities tp_caps{weights_->world_size(), 0};
    for (int L = cfg_.start_layer; L < cfg_.end_layer && tp_caps.inter_per_rank == 0; ++L) {
        if (weights_->has_layer(L)) tp_caps.inter_per_rank = weights_->layer(L).experts.inter_per_rank;
    }
    tp_policy_ = ds41::tp::tp_feature_policy(tp_caps);
    min_free_ram_mib_ = ds41::resolve_min_free_ram_mib(cfg.min_free_ram_mib);
    comm_ = comm;
    engram_ = engram;
    comm_seq_ = 1;

    {
        const char* prio_env = std::getenv("DS41_GRAPH_NODE_PRIO");
        if (!ds41::mhc_behind_ar::graph_node_prio_value_recognised(prio_env)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_GRAPH_NODE_PRIO='%s' not recognised "
                         "(expected 0 or 1; unset = 0); graph node priority off\n", weights_->rank(), prio_env);
        }
        graph_node_prio_ = ds41::mhc_behind_ar::parse_graph_node_prio(prio_env);
        int least_prio = 0, greatest_prio = 0;
        (void)cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        const auto sp = ds41::mhc_behind_ar::resolve_stream_priorities(
            least_prio, greatest_prio, graph_node_prio_, /*mhc_low=*/false);
        if (graph_node_prio_) {
            if (!check_cuda(cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, sp.main_prio),
                            "cudaStreamCreateWithPriority stream", err_out)) {
                destroy();
                return false;
            }
        } else {
            if (!check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate", err_out)) {
                destroy();
                return false;
            }
        }
        aux_stream_prio_ = sp.aux_prio;
        if (!check_cuda(cudaStreamCreateWithPriority(&s_aux_, cudaStreamNonBlocking, sp.aux_prio),
                        "cudaStreamCreateWithPriority s_aux", err_out)) {
            destroy();
            return false;
        }
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_GRAPH_NODE_PRIO=%d (stream_=%d s_aux_=%d range=[%d..%d])\n",
                     weights_->rank(), graph_node_prio_ ? 1 : 0, sp.main_prio, sp.aux_prio,
                     greatest_prio, least_prio);
    }
    aux_stream_used_ = false;
    aux_stream_drain_failed_ = false;
    forward_is_prefill_ = false;
    gap_l2pf_ = ds41::l2pf_windows::gap_mask(weights_->world_size());
    if (!check_cuda(cudaEventCreateWithFlags(&ev_moe_in_ready_, cudaEventDisableTiming), "ev_moe_in_ready", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_shared_done_, cudaEventDisableTiming), "ev_shared_done", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_l2pf_trigger_, cudaEventDisableTiming), "ev_l2pf_trigger", err_out) ||
        ((gap_l2pf_ & ds41::l2pf_windows::kGapExperts) != 0u &&
         !check_cuda(cudaEventCreateWithFlags(&ev_gap_l2pf_, cudaEventDisableTiming), "ev_gap_l2pf", err_out)) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_aux_idle_, cudaEventDisableTiming), "ev_aux_idle", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_dspark_mhc_start_, cudaEventDisableTiming), "ev_dspark_mhc_start", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&ev_dspark_mhc_done_, cudaEventDisableTiming), "ev_dspark_mhc_done", err_out)) {
        destroy();
        return false;
    }
    if (!check_cuda(cudaEventCreate(&prof_ev0_), "cudaEventCreate prof0", err_out) ||
        !check_cuda(cudaEventCreate(&prof_ev1_), "cudaEventCreate prof1", err_out)) {
        destroy();
        return false;
    }
    // High-priority non-blocking stream & events for overlapped 4-band C4 W2 ReduceScatter
    {
        int low_prio = 0, high_prio = 0;
        (void)cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
        if (cudaStreamCreateWithPriority(&comm_stream_, cudaStreamNonBlocking, high_prio) != cudaSuccess) {
            if (!check_cuda(cudaStreamCreateWithFlags(&comm_stream_, cudaStreamNonBlocking),
                            "cudaStreamCreate comm_stream", err_out)) {
                destroy();
                return false;
            }
        }
        for (int b = 0; b < kMaxSpW2Bands; ++b) {
            if (!check_cuda(cudaEventCreateWithFlags(&sp_w2_ev_[b], cudaEventDisableTiming),
                            "cudaEventCreate sp_w2_ev", err_out) ||
                !check_cuda(cudaEventCreateWithFlags(&sp_w2_tx_ev_[b], cudaEventDisableTiming),
                            "cudaEventCreate sp_w2_tx_ev", err_out)) {
                destroy();
                return false;
            }
        }
        if (!check_cuda(cudaEventCreateWithFlags(&sp_moe_ag_done_ev_, cudaEventDisableTiming),
                        "cudaEventCreate sp_moe_ag_done_ev", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&sp_comm_done_ev_, cudaEventDisableTiming),
                        "cudaEventCreate sp_comm_done_ev", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_a_ready_, cudaEventDisableTiming), "pp_ev_a_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_b_ready_, cudaEventDisableTiming), "pp_ev_b_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_a_comm_, cudaEventDisableTiming), "pp_ev_a_comm", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_b_comm_, cudaEventDisableTiming), "pp_ev_b_comm", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_a_w2_rs_, cudaEventDisableTiming), "pp_ev_a_w2_rs", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_b_w2_rs_, cudaEventDisableTiming), "pp_ev_b_w2_rs", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_kv_ready_, cudaEventDisableTiming), "pp_ev_kv_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&pp_ev_kv_done_, cudaEventDisableTiming), "pp_ev_kv_done", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_a2_ready_, cudaEventDisableTiming), "p32k_ev_a2_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_b2_ready_, cudaEventDisableTiming), "p32k_ev_b2_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_a2_comm_, cudaEventDisableTiming), "p32k_ev_a2_comm", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_b2_comm_, cudaEventDisableTiming), "p32k_ev_b2_comm", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_a2_w2_rs_, cudaEventDisableTiming), "p32k_ev_a2_w2_rs", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&p32k_ev_b2_w2_rs_, cudaEventDisableTiming), "p32k_ev_b2_w2_rs", err_out)) {
            destroy();
            return false;
        }
    }

    // Opt-in DS41_DECODE_BLOCKING_SYNC=1 (default 0): use cudaEventBlockingSync on long
    // decode/draft host output completion events for CPU-power A/B without altering default behavior.
    decode_blocking_sync_ = ds41::sync_opt::env_decode_blocking_sync();
    if (decode_blocking_sync_) {
        if (!check_cuda(cudaEventCreateWithFlags(
                            &ev_decode_out_blocking_,
                            ds41::sync_opt::decode_output_event_flags(
                                true, cudaEventDisableTiming, cudaEventBlockingSync)),
                        "cudaEventCreate ev_decode_out_blocking", err_out)) {
            destroy();
            return false;
        }
    }
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DECODE_BLOCKING_SYNC=%d\n",
                 weights_->rank(), decode_blocking_sync_ ? 1 : 0);

    // A6 (DS41_SYNC_OVERLAP_AUTOSEED=1): dedicated events + pinned slot/pos staging (0 alloc when off)
    a6_overlap_autoseed_enabled_ = ds41::sync_opt::env_sync_overlap_autoseed();
    if (a6_overlap_autoseed_enabled_ && weights_->has_dspark()) {
        const unsigned auto_seed_out_flags = ds41::sync_opt::decode_output_event_flags(
            decode_blocking_sync_, cudaEventDisableTiming, cudaEventBlockingSync);
        if (!check_cuda(cudaEventCreateWithFlags(&ev_auto_seed_out_, auto_seed_out_flags),
                        "cudaEventCreate ev_auto_seed_out", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_dspark_seed_h2d_done_, cudaEventDisableTiming),
                        "cudaEventCreate ev_dspark_seed_h2d_done", err_out) ||
            !check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_dspark_seed_slot_),
                                      static_cast<size_t>(kSwaWindow) * sizeof(int32_t), cudaHostAllocDefault),
                        "cudaHostAlloc h_dspark_seed_slot", err_out) ||
            !check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_dspark_seed_pos_),
                                      static_cast<size_t>(kSwaWindow) * sizeof(int32_t), cudaHostAllocDefault),
                        "cudaHostAlloc h_dspark_seed_pos", err_out)) {
            destroy();
            return false;
        }
        dspark_seed_h2d_pending_ = false;
        a6_seed_h2d_faulted_ = false;
        auto_seed_overlapped_pending_ = false;
    }

    // A7 (DS41_SYNC_ASYNC_CKPT=1): dedicated non-blocking s_ckpt_ stream (never s_aux_) + events (0 alloc when off)
    a7_async_ckpt_enabled_ = ds41::sync_opt::env_sync_async_ckpt();
    async_ckpt_faulted_ = false;
    if (a7_async_ckpt_enabled_) {
        int least_prio = 0, greatest_prio = 0;
        (void)cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
        if (!check_cuda(cudaStreamCreateWithPriority(&s_ckpt_, cudaStreamNonBlocking, least_prio),
                        "cudaStreamCreateWithPriority s_ckpt", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_ckpt_ready_, cudaEventDisableTiming),
                        "cudaEventCreate ev_ckpt_ready", err_out) ||
            !check_cuda(cudaEventCreateWithFlags(&ev_ckpt_done_, cudaEventDisableTiming),
                        "cudaEventCreate ev_ckpt_done", err_out)) {
            destroy();
            return false;
        }
    }

    const int n_layers_kv = std::max(1, std::min(kNumLayers, cfg_.end_layer));
    kv_pool_.set_vmm_min_free_ram_mib(min_free_ram_mib_);
    kv_pool_.set_vmm_auto_grow(weights_->world_size() <= 1);
    if (!kv_pool_.init(cfg_.max_slots, cfg_.kv_pool_tokens, n_layers_kv, cfg_.max_model_len, stream_)) {
        if (err_out) *err_out = "Failed to initialize Ds41KvPool";
        destroy();
        return false;
    }

    const int W = weights_->world_size();
    const int H = kHiddenSize;
    // The widest rank sizes the buffers on every rank (24 heads at world_size 3, not 64 / 3 = 21).
    const auto tp_shard = ds41::tp::max_attn_shard(W);
    const int H_local = tp_shard.heads;
    const int o_mid_local_dim = tp_shard.o_mid;
    const int max_M = static_cast<int>(ds41::tp::sp_alloc_rows(cfg_.max_batch_tokens, W));
    const int max_pairs = max_M * kTopK;
    int inter_rank = kMoeInterSize / W;
    int shared_inter_max = tp_policy_.nvme_offload
        ? ds41::tp::NvmeOffloadSpec::for_world(W).inter_per_rank
        : kMoeInterSize;
    int enc_shared_inter_max = 0;
    for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
        if (weights_->has_layer(L)) {
            inter_rank = std::max(inter_rank, weights_->layer(L).experts.inter_per_rank);
            shared_inter_max = std::max(shared_inter_max, weights_->layer(L).shared_w1.rows);
            if (L < kNumEncoderLayers) {
                enc_shared_inter_max = std::max(enc_shared_inter_max, weights_->layer(L).shared_w1.rows);
            }
        }
    }
    if (enc_shared_inter_max <= 0) {
        enc_shared_inter_max = inter_rank;
    }
    if (weights_->has_dspark()) {
        if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
            if (!check_cuda(cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0),
                            "wait HFD before DSpark init", err_out)) {
                return false;
            }
            hfd_upd_pending_ = false;
        }
    pb_cert_zhat_active_   = false;
    pb_cert_zhat_M_        = 0;
    last_draft_top8_valid_   = false;
    last_draft_top8_is_pi_   = false;
    last_draft_top8_K_       = 0;
    last_draft_top8_B_       = 0;
    last_draft_sparse_valid_ = false;
    last_draft_sparse_K_     = 0;
    last_dspark_cont_ctx_.valid = false;

    const auto& dsp = weights_->dspark();
        for (int m = 0; m < dsp.num_layers; ++m) {
            if (dsp.layers[m].bound) {
                inter_rank = std::max(inter_rank, dsp.layers[m].experts.inter_per_rank);
                shared_inter_max = std::max(shared_inter_max, dsp.layers[m].shared_w1.rows);
            }
        }
    }

    // Configure exact DSpark target tap layers:
    //   - Full 40-layer 1214 model: {37, 38, 39} (`kDsparkTargetLayers`, captured BEFORE layers 37/38/39)
    //   - Partial-layer test packs: last `num_taps` bound layers in `[start_layer, end_layer)`
    dspark_num_taps_ = weights_->has_dspark() ? weights_->dspark().num_taps : kDsparkLayers;
    if (dspark_num_taps_ == kDsparkLayers && cfg_.start_layer <= kDsparkTargetLayers[0] &&
        cfg_.end_layer > kDsparkTargetLayers[kDsparkLayers - 1]) {
        for (int t = 0; t < kDsparkLayers; ++t) dspark_tap_layers_[t] = kDsparkTargetLayers[t];
    } else {
        for (int t = 0; t < dspark_num_taps_; ++t) {
            int lid = cfg_.end_layer - dspark_num_taps_ + t;
            if (lid < cfg_.start_layer) lid = cfg_.start_layer;
            dspark_tap_layers_[t] = lid;
        }
    }
    dspark_max_tap_rows_ = std::min(max_M, 2048);
    invalidate_batch_row_state();

    // On NVMe-offload worlds (`W <= 2`), probe GB10 Display Carve-Out (+1,968 MiB physical LPDDR5X
    // outside Linux MemTotal) early so large static GPU scratch buffers and/or Mode A resident
    // expert slabs suballocate from carve-out first, failing closed cleanly to 0 B if unavailable.
    const char* env_expb_early = std::getenv("DS41_TP2_EXPERTS_BIN");
    const bool tp2_offload_planned = tp_policy_.nvme_offload &&
        (weights_->nvme_offload_active() || !cfg_.tp2_experts_bin_path.empty() ||
         !weights_->tp2_experts_bin_path().empty() ||
         (env_expb_early && env_expb_early[0] != '\0'));
    if (tp2_offload_planned) {
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        (void)init_tp2_display_carveout(cur_dev);
    }

    auto alloc_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), tag, err_out)) return false;
        return check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out);
    };
    // Suballocates large non-swapped TP=2 GPU scratch buffers from GB10 Display Carve-Out when active,
    // falling back seamlessly to standard `cudaMalloc`. Carve-out pointers are tracked in
    // `tp2_carveout_ptrs_` so `destroy()` never calls `cudaFree` on them.
    auto alloc_carveout_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (tp2_offload_planned && tp2_display_carveout_.active() && bytes > 0u) {
            ds41::gb10_carveout::DisplayCarveoutSlice slice{};
            if (tp2_display_carveout_.suballocate(
                    static_cast<uint64_t>(bytes),
                    ds41::gb10_carveout::CarveoutCachePolicy::GpuCacheableYes,
                    slice,
                    ds41::gb10_carveout::kCarveoutDefaultSubAlign)) {
                *ptr = static_cast<std::remove_reference_t<decltype(*ptr)>>(slice.ptr);
                tp2_carveout_ptrs_.push_back(slice.ptr);
                return check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out);
            }
        }
        return alloc_z(ptr, bytes, tag);
    };
    const bool scratch_fit = tp2_offload_planned && ds41::scratch_arena::env_scratch_fit();
    // Scratch with one entry per row. With DS41_TP2_WS_LOAN=1 the memory behind the first rows also holds expert slots
    // (ds41_tp2_ws_loan.hpp).
    tp2_ws_mode_ = ds41::tp2_ws::Mode::Off;
    tp2_ws_tails_.clear();
    tp2_ws_owner_ = {};
    if (tp2_offload_planned && !ds41::tp2_ws::parse_mode(std::getenv("DS41_TP2_WS_LOAN"), tp2_ws_mode_)) {
        if (err_out) *err_out = "DS41_TP2_WS_LOAN must be 0, 1 or 2";
        destroy();
        return false;
    }
    const bool ws_loan = tp2_ws_mode_ != ds41::tp2_ws::Mode::Off;
    if (ws_loan && !tp_policy_.uses_rdma && !ds41::tp2_ws::parse_head_rows(std::getenv("DS41_TP2_WS_LOAN_ROWS"), tp2_ws_owner_.head_rows)) {
        if (err_out) *err_out = "DS41_TP2_WS_LOAN_ROWS must be a number from 640 to 1152";
        destroy();
        return false;
    }
    const auto alloc_rows = [&](auto&& alloc, auto** ptr, size_t rows, size_t row_bytes, const char* tag) {
        if (!alloc(ptr, rows * row_bytes, tag)) return false;
        if (ws_loan) ds41::tp2_ws::add_tail(tp2_ws_tails_, reinterpret_cast<uintptr_t>(*ptr), rows, row_bytes, tp2_ws_owner_.head_rows);
        return true;
    };

    // Precompute exact RoPE frequencies [2][32]
    float h_freqs[2][32];
    compute_rope_freqs_host(h_freqs);
    if (!alloc_z(&d_rope_freqs_, sizeof(h_freqs), "d_rope_freqs") ||
        !check_cuda(cudaMemcpy(d_rope_freqs_, h_freqs, sizeof(h_freqs), cudaMemcpyHostToDevice),
                    "copy rope freqs", err_out)) {
        destroy();
        return false;
    }

    const int head_rows = weights_->head_weight().valid() ? weights_->head_weight().rows : static_cast<int>(ds41::tp::vocab_range(0, W).size());
    logits_buf_rows_ = std::min(max_M, (head_rows > 65536) ? kMaxVerifyRows : 512);
    cert_head_rows_ = head_rows;
    {
        const auto cu = ds41::conc_unify::EffectiveConfig::from_env();
        cert_int8_max_m_      = cu.cert_int8_max_m;
        cert_int8_wide_fused_ = cu.cert_int8_wide_fused;
        dspark_m3_allow_m16_  = cu.dspark_m3_allow_m16;
        dspark_c16_blk_       = cu.dspark_c16_blk;
    }

    prefill_slice_test_ = ds41::prefill_slice::env_int("DS41_PREFILL_SLICE_TEST", 0, 0, 3);
    profile_experts_ = ds41::c1::profile_enabled(
        std::getenv("DS41_PROFILE_STEP"), std::getenv("DS41_PROFILE_EXPERTS"), weights_->rank());
    static_assert((ds41::moe_tetris::kTetrisBufBytes + ds41::c1::kCountBytes) % alignof(uint64_t) == 0);
    const size_t tap_bytes = ds41::moe_tetris::kTetrisBufBytes +
        (profile_experts_ ? ds41::c1::kCountBytes + ds41::p35a::kStampBytes : 0u);
    const int p13c_ticket_max_m = std::max(2560, ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(W));
    const int max_m_pad4 = ((max_M + 3) / 4) * 4;
    const int c4_sp_cap  = sp_stride(max_M); // one rank's rows of the largest chunk
    c4_cand_sp_cap_      = tp_policy_.sp_prefill ? c4_sp_cap : 0;
    if (!alloc_z(&d_slot_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_slot_ids") ||
        !alloc_z(&d_token_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_token_ids") ||
        !alloc_z(&d_positions_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_positions") ||
        (tp_policy_.sp_prefill && (
            !alloc_z(&d_c4_slot_sp_, static_cast<size_t>(c4_sp_cap) * sizeof(int32_t), "d_c4_slot_sp") ||
            !alloc_z(&d_c4_pos_sp_, static_cast<size_t>(c4_sp_cap) * sizeof(int32_t), "d_c4_pos_sp") ||
            !alloc_z(&d_c4_cblk_sp_, static_cast<size_t>(c4_cand_sp_cap_) * kCandidateTopKBlocks * sizeof(int32_t), "d_c4_cblk_sp") ||
            !alloc_z(&d_c4_ccnt_sp_, static_cast<size_t>(c4_cand_sp_cap_) * sizeof(int32_t), "d_c4_ccnt_sp"))) ||
        !alloc_z(&d_batch_win_prev_, static_cast<size_t>(max_M) * kSwaWindow * sizeof(int32_t), "d_batch_win_prev") ||
        !alloc_z(&d_slot_base_pos_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_slot_base_pos") ||
        !alloc_rows(alloc_carveout_z, &d_h4_a_, static_cast<size_t>(max_m_pad4 + 8), kHcMult * H * sizeof(__nv_bfloat16), "d_h4_a") ||
        !alloc_rows(alloc_carveout_z, &d_h4_b_, static_cast<size_t>(max_m_pad4 + 8), kHcMult * H * sizeof(__nv_bfloat16), "d_h4_b") ||
        !alloc_z(&d_pre_mix_a_, static_cast<size_t>(max_m_pad4) * kHcMult * sizeof(float), "d_pre_mix_a") ||
        !alloc_z(&d_pre_mix_b_, static_cast<size_t>(max_M) * kHcMult * sizeof(float), "d_pre_mix_b") ||
        !alloc_z(&d_hc_mixes_, static_cast<size_t>(max_M) * 24 * sizeof(float), "d_hc_mixes") ||
        !alloc_z(&d_hc_post_, static_cast<size_t>(max_M) * kHcMult * sizeof(float), "d_hc_post") ||
        !alloc_z(&d_hc_comb_, static_cast<size_t>(max_M) * 16 * sizeof(float), "d_hc_comb") ||
        !alloc_z(&d_mhc_rsqrt_, static_cast<size_t>(max_M) * sizeof(float), "d_mhc_rsqrt") ||
        !alloc_z(&d_mhc_rsqrt_b_, static_cast<size_t>(max_M) * sizeof(float), "d_mhc_rsqrt_b") ||
        !alloc_z(&d_mhc_split_scratch_, ds41::mhc_behind_ar::kMhcSplitScratchAllocBytes, "d_mhc_split_scratch") ||
        !alloc_z(&d_mhc_arrive_ctr_, ds41::mhc_behind_ar::kMhcArriveCtrAllocBytes, "d_mhc_arrive_ctr") ||
        !alloc_z(&d_mhc_sq_part_, static_cast<size_t>(16 * 8) * sizeof(double), "d_mhc_sq_part") ||
        !alloc_z(&d_mhc_inv_rms_, static_cast<size_t>(16) * sizeof(float), "d_mhc_inv_rms") ||
        !alloc_z(&d_mhc_barrier_, static_cast<size_t>(32) * sizeof(uint32_t), "d_mhc_barrier") ||
        !alloc_z(&d_mhc_x_raw_tmp_, static_cast<size_t>(8) * H * sizeof(__nv_bfloat16), "d_mhc_x_raw_tmp") ||
        !alloc_z(&d_mhc_sq_h4_8_, static_cast<size_t>(8 * 8) * sizeof(double), "d_mhc_sq_h4_8") ||
        !alloc_z(&d_mhc_sq_x_8_, static_cast<size_t>(8 * 8) * sizeof(double), "d_mhc_sq_x_8") ||
        !alloc_z(&d_pdl_epilogue_scratch_, sizeof(ds41::pdl_epilogue::PdlEpilogueScratch), "d_pdl_epilogue_scratch") ||
        !alloc_z(&d_idx_split_val_, static_cast<size_t>(48) * 48 * kIndexTopK * sizeof(float), "d_idx_split_val") ||
        !alloc_z(&d_idx_split_idx_, 2u * ds41::longctx::cand::plane_words * sizeof(int32_t), "d_idx_split_idx") ||
        !alloc_z(&d_idx_split_cnt_, static_cast<size_t>(48) * 48 * sizeof(int32_t), "d_idx_split_cnt") ||
        !alloc_rows(alloc_carveout_z, &d_x_norm_, static_cast<size_t>(max_m_pad4), H * sizeof(__nv_bfloat16), "d_x_norm") ||
        !alloc_rows(alloc_carveout_z, &d_sub_out_, static_cast<size_t>(max_m_pad4), H * sizeof(float), "d_sub_out") ||
        (tp_policy_.sp_prefill && (
            !alloc_carveout_z(&d_sub_out_bf16_, static_cast<size_t>(c4_sp_cap) * H * sizeof(__nv_bfloat16), "d_sub_out_bf16") ||
            !alloc_carveout_z(&d_sub_out_band_bf16_, static_cast<size_t>(c4_sp_cap) * H * sizeof(__nv_bfloat16), "d_sub_out_band_bf16"))) ||
        !alloc_rows(alloc_carveout_z, &d_act_fp8_, static_cast<size_t>(max_m_pad4), static_cast<size_t>(std::max(8192, H_local * kHeadDim)), "d_act_fp8") ||
        !alloc_z(&d_fork_meta_, sizeof(ForkMetaDev), "d_fork_meta") ||
        !alloc_rows(alloc_z, &d_comp_topk_, static_cast<size_t>(max_m_pad4), kIndexTopK * sizeof(int32_t), "d_comp_topk") ||
        !alloc_z(&d_comp_topk_n_, static_cast<size_t>(max_m_pad4) * sizeof(int32_t), "d_comp_topk_n") ||
        !alloc_rows(alloc_z, &d_cand_blocks_, static_cast<size_t>(max_m_pad4), kCandidateTopKBlocks * sizeof(int32_t), "d_cand_blocks") ||
        !alloc_z(&d_cand_count_, static_cast<size_t>(max_m_pad4) * sizeof(int32_t), "d_cand_count") ||
        !alloc_rows(alloc_z, &d_router_raw_, static_cast<size_t>(max_M), kNumRoutedExperts * sizeof(float), "d_router_raw") ||
        !alloc_z(&d_router_eids_, static_cast<size_t>(max_pairs) * sizeof(int32_t), "d_router_eids") ||
        !alloc_z(&d_tetris_eids_, tap_bytes, "d_tetris_eids") ||
        !alloc_z(&d_router_rw_, static_cast<size_t>(max_pairs) * sizeof(float), "d_router_rw") ||
        !alloc_z(&d_cert_router_surv_mask_, static_cast<size_t>(ds41::p20bd::kCertRouterHardMaxM) * ds41::p20bd::kCertRouterMaskWords * sizeof(uint32_t), "d_cert_router_surv_mask") ||
        !alloc_z(&d_cert_router_cand_eids_, static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_cert_router_cand_eids") ||
        !alloc_z(&d_cert_router_cand_cnt_, sizeof(int32_t), "d_cert_router_cand_cnt") ||
        !alloc_z(&d_cert_router_arrive_, 2u * sizeof(uint32_t), "d_cert_router_arrive") ||
        !alloc_z(&d_active_exp_, static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_active_exp") ||
        !alloc_z(&d_expert_offs_, static_cast<size_t>(kNumRoutedExperts + 1) * sizeof(int32_t), "d_expert_offs") ||
        !alloc_z(&d_expert_mid_, static_cast<size_t>(kNumRoutedExperts + 1) * sizeof(int32_t), "d_expert_mid") ||
        !alloc_z(&d_expert_rows_, static_cast<size_t>(max_pairs) * sizeof(int32_t), "d_expert_rows") ||
        !alloc_z(&d_pair_rw_, static_cast<size_t>(max_pairs) * sizeof(float), "d_pair_rw") ||
        !alloc_z(&d_tok_to_pairs_, static_cast<size_t>(max_pairs) * sizeof(int32_t), "d_tok_to_pairs") ||
        !alloc_z(&d_pair_slot_, static_cast<size_t>(max_pairs) * sizeof(uint8_t), "d_pair_slot") ||
        !alloc_z(&d_num_active_, sizeof(int32_t), "d_num_active") ||
        !alloc_z(&d_moe_ticket_, ds41::moe_w2::ticket_words(inter_rank, static_cast<size_t>(max_M), static_cast<size_t>(p13c_ticket_max_m), static_cast<size_t>(H)) * sizeof(uint32_t), "d_moe_ticket") ||
        !alloc_z(&d_moe_work_ctr_, 64 * sizeof(uint32_t), "d_moe_work_ctr") ||
        (ds41::wide_csr::env_enabled() &&
         !alloc_z(&d_wide_csr_tile_counts_, ds41::wide_csr::kWideCsrTileCountsBytes, "d_wide_csr_tile_counts")) ||
        !alloc_z(&d_moe_lpt_state_, ds41::decode_moe_lpt::kLptStateU32Count * sizeof(uint32_t), "d_moe_lpt_state") ||
        !alloc_z(&d_moe_tile_ei_, static_cast<size_t>(4096) * sizeof(int32_t), "d_moe_tile_ei") ||
        !alloc_z(&d_moe_tile_moff_, static_cast<size_t>(4096) * sizeof(int32_t), "d_moe_tile_moff") ||
        !alloc_z(&d_moe_num_tiles_, sizeof(int32_t), "d_moe_num_tiles") ||
        !alloc_z(&d_p16a_work_items_, static_cast<size_t>(4096) * static_cast<size_t>(std::max(6, inter_rank / 96)) * sizeof(Ds41P16aWorkItem), "d_p16a_work_items") ||
        !alloc_z(&d_p16a_num_work_, sizeof(int32_t), "d_p16a_num_work") ||
        !alloc_z(&d_moe_sparse_ei_, static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_moe_sparse_ei") ||
        !alloc_z(&d_moe_num_sparse_, sizeof(int32_t), "d_moe_num_sparse") ||
        !alloc_z(&d_moe_dense_tile_ei_, static_cast<size_t>(4096) * sizeof(int32_t), "d_moe_dense_tile_ei") ||
        !alloc_z(&d_moe_dense_tile_moff_, static_cast<size_t>(4096) * sizeof(int32_t), "d_moe_dense_tile_moff") ||
        !alloc_z(&d_moe_num_dense_tiles_, sizeof(int32_t), "d_moe_num_dense_tiles") ||
        !alloc_rows(alloc_z, &d_shared_act_fp8_, static_cast<size_t>(max_M), static_cast<size_t>(shared_inter_max), "d_shared_act_fp8") ||
        !alloc_z(&d_shared_act_sc_, static_cast<size_t>(max_M) * (shared_inter_max / 32), "d_shared_act_sc") ||
        !alloc_z(&d_sh_p12_scratch_, static_cast<size_t>(2 * kMaxVerifyRows) * shared_inter_max * sizeof(float), "d_sh_p12_scratch") ||
        !alloc_z(&d_sh_p12_ctr_, static_cast<size_t>((kMaxVerifyRows / 32) * std::max(1, shared_inter_max / 32)) * sizeof(uint32_t), "d_sh_p12_ctr") ||
        !alloc_z(&d_sh_pair_buf_, static_cast<size_t>(ds41::prefill_attn_opt::kNarrowMaxRows) * shared_inter_max * sizeof(__nv_bfloat16), "d_sh_pair_buf") ||
        !alloc_z(&d_sh_pair_ctr_, static_cast<size_t>(std::max(1, shared_inter_max / 32)) * sizeof(uint32_t), "d_sh_pair_ctr") ||
        !alloc_z(&d_wormhole_wave_sync_, sizeof(ds41::wormhole::WormholeSharedWaveSync), "d_wormhole_wave_sync") ||
        !alloc_z(&d_cert_x_norms_, static_cast<size_t>(cert_int8_max_m_) * sizeof(float), "d_cert_x_norms") ||
        !alloc_z(&d_cert_best_lb_, static_cast<size_t>(cert_int8_max_m_) * sizeof(unsigned long long), "d_cert_best_lb") ||
        !alloc_z(&d_cert_seed_v_, static_cast<size_t>(cert_int8_max_m_) * sizeof(unsigned long long), "d_cert_seed_v") ||
        !alloc_z(&d_cert_n_surv_, static_cast<size_t>(cert_int8_max_m_) * sizeof(int32_t), "d_cert_n_surv") ||
        !alloc_z(&d_arg_scores_, static_cast<size_t>(max_M) * sizeof(double), "d_arg_scores") ||
        !alloc_z(&d_arg_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_arg_ids") ||
        !alloc_z(&d_lm_arg_local_, static_cast<size_t>(kDecodeGraphMaxM) * sizeof(DistributedArgmaxCandidate), "d_lm_arg_local") ||
        !alloc_z(&d_lm_arg_gather_, static_cast<size_t>(kWorldSize) * static_cast<size_t>(kDecodeGraphMaxM) * sizeof(DistributedArgmaxCandidate), "d_lm_arg_gather") ||
        !alloc_z(&d_sample_seeds_, static_cast<size_t>(max_M) * sizeof(uint64_t), "d_sample_seeds") ||
        !alloc_z(&d_sample_pos_, static_cast<size_t>(max_M) * sizeof(uint64_t), "d_sample_pos") ||
        !alloc_z(&d_sample_temps_, static_cast<size_t>(max_M) * sizeof(float), "d_sample_temps") ||
        !alloc_z(&d_sample_top_ps_, static_cast<size_t>(max_M) * sizeof(float), "d_sample_top_ps") ||
        !alloc_z(&d_slot_taps_, static_cast<size_t>(cfg_.max_slots) * dspark_num_taps_ * H * sizeof(__nv_bfloat16), "d_slot_taps") ||
        !alloc_z(&d_batch_taps_, static_cast<size_t>(dspark_max_tap_rows_) * dspark_num_taps_ * H * sizeof(__nv_bfloat16), "d_batch_taps") ||
        !alloc_z(&d_slot_last_hidden_, static_cast<size_t>(cfg_.max_slots) * H * sizeof(__nv_bfloat16), "d_slot_last_hidden") ||
        !alloc_z(&d_tap_slot_dst_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_tap_slot_dst")) {
        destroy();
        return false;
    }
    pre_think_ckpt_enabled_ = ds41::pre_think_ckpt::effective_enabled(
        ds41::pre_think_ckpt::enabled_from_env(weights_->world_size()), ds41::pre_think_ckpt::requirements_in_env());
    if (pre_think_ckpt_enabled_) {
        const size_t pt_carry_bytes =
            static_cast<size_t>(cfg_.max_slots) * ds41::pre_think_ckpt::kCarryFloats * sizeof(float);
        const size_t pt_ag_bytes =
            static_cast<size_t>(kWorldSize) * ds41::pre_think_ckpt::kAllGatherBytesPerRank;
        if (!alloc_z(&d_pre_think_carry_ckv_, pt_carry_bytes, "d_pre_think_carry_ckv") ||
            !alloc_z(&d_pre_think_carry_cscore_, pt_carry_bytes, "d_pre_think_carry_cscore") ||
            !alloc_z(&d_pre_think_ag_buf_, pt_ag_bytes, "d_pre_think_ag_buf")) {
            destroy();
            return false;
        }
        pre_think_prompt_seq_len_.assign(static_cast<size_t>(cfg_.max_slots), 0);
        pre_think_prompt_epoch_.assign(static_cast<size_t>(cfg_.max_slots), 0u);
        pre_think_arm_seq_len_.assign(static_cast<size_t>(cfg_.max_slots), 0);
        pre_think_arm_epoch_.assign(static_cast<size_t>(cfg_.max_slots), 0u);
        pre_think_carry_seq_len_.assign(static_cast<size_t>(cfg_.max_slots), 0);
        pre_think_carry_epoch_.assign(static_cast<size_t>(cfg_.max_slots), 0u);
        pre_think_carry_mask_.assign(static_cast<size_t>(cfg_.max_slots), 0u);
    }
    if (a7_async_ckpt_enabled_) {
        const auto lay = ds41::sync_opt::compute_async_ckpt_layout(
            kv_pool_.num_layers(), kSwaWindow, kHeadDim, kHiddenSize, dspark_num_taps_,
            weights_->has_dspark() ? weights_->dspark().num_layers : 0,
            pre_think_ckpt_enabled_);
        if (!lay.valid || !ensure_async_ckpt_stage(lay, err_out)) {
            if (err_out && err_out->empty()) *err_out = "Invalid async checkpoint staging layout";
            destroy();
            return false;
        }
    }

    // Target 2: Persistent pinned host staging buffers for zero-alloc forward_tokens H2D/D2H
    {
        auto alloc_fwd_pinned = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
            return check_cuda(cudaHostAlloc(reinterpret_cast<void**>(ptr), bytes, cudaHostAllocDefault), tag, err_out);
        };
        if (p36a::profile_enabled(std::getenv("DS41_DECODE_STAGE_PROF"), weights_->rank()) &&
            (!alloc_fwd_pinned(&h_stage_stamps_, p38a::bytes(), "h_stage_stamps") ||
             !alloc_z(&d_stage_stamps_, p38a::bytes(), "d_stage_stamps"))) {
            destroy();
            return false;
        }
        if (!alloc_fwd_pinned(&h_fwd_slot_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_fwd_slot_ids") ||
            !alloc_fwd_pinned(&h_fwd_token_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_fwd_token_ids") ||
            !alloc_fwd_pinned(&h_fwd_positions_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_fwd_positions") ||
            !alloc_fwd_pinned(&h_fwd_tap_dst_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_fwd_tap_dst") ||
            !alloc_fwd_pinned(&h_fwd_pair_even_, static_cast<size_t>(kDecodeGraphMaxM) * sizeof(int32_t), "h_fwd_pair_even") ||
            !alloc_fwd_pinned(&h_fwd_save_even_, static_cast<size_t>(kDecodeGraphMaxM) * sizeof(int32_t), "h_fwd_save_even") ||
            !alloc_fwd_pinned(&h_fwd_win_prev_, static_cast<size_t>(kDecodeGraphMaxM) * kSwaWindow * sizeof(int32_t), "h_fwd_win_prev") ||
            !alloc_fwd_pinned(&h_fwd_seeds_, static_cast<size_t>(max_M) * sizeof(uint64_t), "h_fwd_seeds") ||
            !alloc_fwd_pinned(&h_fwd_spos_, static_cast<size_t>(max_M) * sizeof(uint64_t), "h_fwd_spos") ||
            !alloc_fwd_pinned(&h_fwd_temps_, static_cast<size_t>(max_M) * sizeof(float), "h_fwd_temps") ||
            !alloc_fwd_pinned(&h_lm_arg_out_, static_cast<size_t>(max_M) * sizeof(DistributedArgmaxCandidate), "h_lm_arg_out") ||
            !alloc_fwd_pinned(&h_row_fault_, static_cast<size_t>(max_M) * sizeof(uint32_t), "h_row_fault") ||
            !alloc_fwd_pinned(&h_masked_, sizeof(MaskedDrawHost), "h_masked") ||
            (weights_->rank() == 0 &&
             !alloc_fwd_pinned(&h_row_logits_, size_t{MaskedDrawInput::kRows} * kVocabSize * sizeof(float), "h_row_logits")) ||
            !alloc_fwd_pinned(&h_fault_sink_, sizeof(ds41::router_guard::FaultSink), "h_fault_sink") ||
            (cfg_.max_slots > kMaxActiveRequests &&
             !alloc_fwd_pinned(&h_fault_sink_ext_, sizeof(ds41::router_guard::FaultSinkExt), "h_fault_sink_ext")) ||
            !alloc_fwd_pinned(&h_tetris_eids_, tap_bytes, "h_tetris_eids") ||
            !alloc_fwd_pinned(&h_dec_meta_slab_, sizeof(ds41::p17g::DecodeMetaSlab), "h_dec_meta_slab") ||
            !alloc_z(&d_dec_meta_slab_, sizeof(ds41::p17g::DecodeMetaSlab), "d_dec_meta_slab")) {
            destroy();
            return false;
        }
        std::memset(h_row_fault_, 0, static_cast<size_t>(max_M) * sizeof(uint32_t)); // a masked draw may precede the first verifier
        std::memset(h_dec_meta_slab_, 0, sizeof(ds41::p17g::DecodeMetaSlab));
        std::memset(static_cast<void*>(h_fault_sink_), 0, sizeof(*h_fault_sink_));
        for (int i = 0; i < kMaxActiveRequests; ++i) h_fault_sink_->slot_fault_pos[i] = UINT32_MAX;
        if (h_fault_sink_ext_) {
            std::memset(static_cast<void*>(h_fault_sink_ext_), 0, sizeof(*h_fault_sink_ext_));
            for (int i = 0; i < kMaxSlots; ++i) h_fault_sink_ext_->slot_fault_pos[i] = UINT32_MAX;
            slot_cleared_seq_ext_.assign(static_cast<size_t>(kMaxSlots), 0u);
            slot_logged_seq_ext_.assign(static_cast<size_t>(kMaxSlots), 0u);
        } else {
            slot_cleared_seq_ext_.clear();
            slot_logged_seq_ext_.clear();
        }
        fault_seq_ = 1u;
        std::memset(slot_cleared_seq_, 0, sizeof(slot_cleared_seq_));
        std::memset(slot_logged_seq_, 0, sizeof(slot_logged_seq_));
        if (!check_cuda(cudaMemcpyToSymbol(ds41::router_guard::g_fault_sink, &h_fault_sink_, sizeof(h_fault_sink_)),
                        "set fault sink", err_out)) {
            destroy();
            return false;
        }
        static_assert(ds41::router_guard::kBadRowFault == ds41::comm::kRingStatusBadRow, "one code for a damaged row");
        uint32_t* bad_row_word = comm_.ring_fault_dev;
        if (bad_row_word == nullptr && comm_.check_fault) {
            bad_row_word = &h_fault_sink_->ring_word; // several nodes without the GPU ring
            ds41::router_guard::check_ring_word(comm_, [this] {
                return h_fault_sink_ != nullptr ? __atomic_load_n(&h_fault_sink_->ring_word, __ATOMIC_ACQUIRE) : 0u;
            }, weights_->rank());
        }
        if (!check_cuda(cudaMemcpyToSymbol(ds41::router_guard::g_ring_fault, &bad_row_word, sizeof(bad_row_word)),
                        "set ring fault word", err_out)) {
            destroy();
            return false;
        }
        std::fprintf(stderr, "[ds41_tp4] fault reporting on rank=%d\n", weights_->rank());
        std::memset(h_tetris_eids_, 0xFF, ds41::moe_tetris::kTetrisBufBytes);
        moe_tetris_capture_enabled_ = ds41::moe_tetris::parse_env_enabled();
        tetris_last_m_ = 0;
        tetris_last_tap_mask_ = 0u;
    }
    if (!init_embed_stage(err_out)) {
        destroy();
        return false;
    }

    dspark_win_last_pos_.assign(static_cast<size_t>(cfg_.max_slots), -1);
    dspark_win_valid_count_.assign(static_cast<size_t>(cfg_.max_slots), 0);
    dspark_win_slot_epoch_.assign(static_cast<size_t>(cfg_.max_slots), 0ULL);
    spec_verify_mode_ = ds41::bverify::parse_spec_verify_mode_env();
    gumbel_top8_cfg_  = ds41::gumbel_top8::parse_top8_switch_config_env();
    last_draft_top8_valid_   = false;
    last_draft_top8_is_pi_   = false;
    last_draft_top8_K_       = 0;
    last_draft_top8_B_       = 0;
    last_draft_sparse_valid_ = false;
    last_draft_sparse_K_     = 0;
    last_dspark_cont_ctx_.valid = false;

    if (weights_->has_dspark()) {
        const size_t tap_dim = static_cast<size_t>(dspark_num_taps_) * H;
        const size_t win_kv_bytes =
            static_cast<size_t>(cfg_.max_slots) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
        for (int m = 0; m < kDsparkLayers; ++m) {
            if (!alloc_z(&d_dspark_win_kv_[static_cast<size_t>(m)], win_kv_bytes, "d_dspark_win_kv")) {
                destroy();
                return false;
            }
        }
        if (!alloc_z(&d_dspark_main_in_, static_cast<size_t>(cfg_.max_slots) * tap_dim * sizeof(__nv_bfloat16), "d_dspark_main_in") ||
            !alloc_z(&d_dspark_main_x_, static_cast<size_t>(cfg_.max_slots) * H * sizeof(__nv_bfloat16), "d_dspark_main_x") ||
            !alloc_z(&d_dspark_main_kv_, static_cast<size_t>(cfg_.max_slots) * kHeadDim * sizeof(__nv_bfloat16), "d_dspark_main_kv") ||
            !alloc_z(&d_dspark_main_pos_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_dspark_main_pos") ||
            !alloc_z(&d_dspark_slot_ids_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_dspark_slot_ids") ||
            !alloc_z(&d_dspark_win_start_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_dspark_win_start") ||
            !alloc_z(&d_dspark_win_count_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_dspark_win_count") ||
            !alloc_z(&d_dspark_part_s_, static_cast<size_t>(cfg_.max_slots) * 64 * sizeof(double), "d_dspark_part_s") ||
            !alloc_z(&d_dspark_part_id_, static_cast<size_t>(cfg_.max_slots) * 64 * sizeof(int32_t), "d_dspark_part_id") ||
            !alloc_z(&d_dspark_part_top2_, static_cast<size_t>(cfg_.max_slots) * 64 * sizeof(ds41::gumbel_top8::RankTop12LseCand), "d_dspark_part_top2") ||
            !alloc_z(&d_dspark_top8_out_, static_cast<size_t>(cfg_.max_slots) * kMaxSpecK * sizeof(ds41::gumbel_top8::DsparkTop8Out), "d_dspark_top8_out") ||
            !alloc_z(&d_dspark_act_fp8_, static_cast<size_t>(cfg_.max_slots) * tap_dim, "d_dspark_act_fp8") ||
            !alloc_z(&d_dspark_act_scale_, static_cast<size_t>(cfg_.max_slots) * (tap_dim / 32), "d_dspark_act_scale") ||
            !alloc_z(&d_dspark_head_x_, static_cast<size_t>(logits_buf_rows_) * H * sizeof(__nv_bfloat16), "d_dspark_head_x") ||
            !alloc_z(&d_dspark_prev_toks_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "d_dspark_prev_toks") ||
            !alloc_z(&d_dspark_conf_, static_cast<size_t>(cfg_.max_slots) * sizeof(float), "d_dspark_conf") ||
            !alloc_z(&d_dspark_seed_taps_, static_cast<size_t>(kSwaWindow) * tap_dim * sizeof(__nv_bfloat16), "d_dspark_seed_taps") ||
            !alloc_z(&d_dspark_seed_x_, static_cast<size_t>(kSwaWindow) * H * sizeof(__nv_bfloat16), "d_dspark_seed_x") ||
            !alloc_z(&d_dspark_seed_kv_, static_cast<size_t>(kSwaWindow) * kHeadDim * sizeof(__nv_bfloat16), "d_dspark_seed_kv") ||
            !alloc_z(&d_dspark_seed_pos_, static_cast<size_t>(kMaxVerifyRows) * sizeof(int32_t), "d_dspark_seed_pos") ||
            !alloc_z(&d_dspark_seed_slot_, static_cast<size_t>(kSwaWindow) * sizeof(int32_t), "d_dspark_seed_slot") ||
            !alloc_z(&d_dspark_seed_row_, static_cast<size_t>(kSwaWindow) * sizeof(int32_t), "d_dspark_seed_row") ||
            !alloc_z(&d_dspark_seed_act_fp8_, static_cast<size_t>(kSwaWindow) * tap_dim, "d_dspark_seed_act_fp8") ||
            !alloc_z(&d_dspark_seed_act_sc_, static_cast<size_t>(kSwaWindow) * (tap_dim / 32), "d_dspark_seed_act_sc") ||
            !alloc_z(&d_dspark_step_pack_, static_cast<size_t>(cfg_.max_slots) * std::max<size_t>(static_cast<size_t>(kMaxSpecK) * sizeof(dspark_int8::DsparkStepOut), sizeof(ds41::gumbel_top8::RankTop12LseCand)), "d_dspark_step_pack") ||
            !alloc_z(&d_dspark_gather_pack_, static_cast<size_t>(kWorldSize) * static_cast<size_t>(cfg_.max_slots) * std::max<size_t>(sizeof(dspark_int8::DsparkStepOut), sizeof(ds41::gumbel_top8::RankTop12LseCand)), "d_dspark_gather_pack") ||
            !alloc_z(&d_dspark_out_all_, static_cast<size_t>(cfg_.max_slots) * kMaxSpecK * sizeof(dspark_int8::DsparkStepOut), "d_dspark_out_all") ||
            !alloc_z(&d_dspark_mhc_split_, static_cast<size_t>(kMaxVerifyRows * 24 * 8) * sizeof(float), "d_dspark_mhc_split") ||
            !alloc_z(&d_dspark_mhc_arrive_, static_cast<size_t>(kMaxVerifyRows) * sizeof(uint32_t), "d_dspark_mhc_arrive") ||
            !alloc_z(&d_dspark_dedup_ids_, static_cast<size_t>(cfg_.max_slots + 1) * sizeof(int32_t), "d_dspark_dedup_ids") ||
            !alloc_z(&d_proposal_scales_, sizeof(ds41::spec_fork::DeviceProposalScales), "d_proposal_scales") ||
            !alloc_z(&d_dspark_meta_slab_, c1_pipe::enabled() ? sizeof(c1_pipe::Device) :
                     sizeof(c1_pipe::Slab), "d_dspark_meta_slab") ||
            !alloc_z(&d_dspark_sparse_local_, static_cast<size_t>(kMaxSpecK) * sizeof(ds41::gumbel_top8::RankTop12LseCand), "d_dspark_sparse_local") ||
            !alloc_z(&d_dspark_sparse_gather_, static_cast<size_t>(kWorldSize * kMaxSpecK) * sizeof(ds41::gumbel_top8::RankTop12LseCand), "d_dspark_sparse_gather")) {
            destroy();
            return false;
        }
        auto alloc_pinned = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
            return check_cuda(cudaHostAlloc(reinterpret_cast<void**>(ptr), bytes, cudaHostAllocDefault), tag, err_out);
        };
        if (!alloc_pinned(&h_dspark_slot_ids_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "h_dspark_slot_ids") ||
            !alloc_pinned(&h_dspark_win_start_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "h_dspark_win_start") ||
            !alloc_pinned(&h_dspark_win_count_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "h_dspark_win_count") ||
            !alloc_pinned(&h_dspark_draft_ids_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_dspark_draft_ids") ||
            !alloc_pinned(&h_dspark_draft_pos_, static_cast<size_t>(max_M) * sizeof(int32_t), "h_dspark_draft_pos") ||
            !alloc_pinned(&h_dspark_dedup_ids_, static_cast<size_t>(cfg_.max_slots + 1) * sizeof(int32_t), "h_dspark_dedup_ids") ||
            !alloc_pinned(&h_dspark_prev_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t), "h_dspark_prev") ||
            !alloc_pinned(&h_dspark_seeds_, static_cast<size_t>(cfg_.max_slots) * sizeof(uint64_t), "h_dspark_seeds") ||
            !alloc_pinned(&h_dspark_spos_, static_cast<size_t>(cfg_.max_slots) * sizeof(uint64_t), "h_dspark_spos") ||
            !alloc_pinned(&h_dspark_temps_, static_cast<size_t>(cfg_.max_slots) * sizeof(float), "h_dspark_temps") ||
            !alloc_pinned(&h_dspark_top_ps_, static_cast<size_t>(cfg_.max_slots) * sizeof(float), "h_dspark_top_ps") ||
            !alloc_pinned(&h_dspark_conf_, static_cast<size_t>(cfg_.max_slots) * sizeof(float), "h_dspark_conf") ||
            !alloc_pinned(&h_dspark_step_pack_, static_cast<size_t>(cfg_.max_slots) * std::max<size_t>(static_cast<size_t>(kMaxSpecK) * sizeof(dspark_int8::DsparkStepOut), sizeof(ds41::gumbel_top8::RankTop12LseCand)), "h_dspark_step_pack") ||
            !alloc_pinned(&h_dspark_top8_out_, static_cast<size_t>(cfg_.max_slots) * kMaxSpecK * sizeof(ds41::gumbel_top8::DsparkTop8Out), "h_dspark_top8_out") ||
            !alloc_pinned(&h_dspark_sparse_gather_, static_cast<size_t>(kWorldSize * kMaxSpecK) * sizeof(ds41::gumbel_top8::RankTop12LseCand), "h_dspark_sparse_gather") ||
            !alloc_pinned(&h_dspark_meta_slab_, sizeof(ds41::dspark_p17f::DsparkHostState), "h_dspark_meta_slab")) {
            destroy();
            return false;
        }
        new (h_dspark_meta_slab_) ds41::dspark_p17f::DsparkHostState{};
        // Target 1: Mapped host mailbox for GPU->CPU incremental draft-depth Engram L1 prefetch
        if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_dspark_stream_mb_),
                                      sizeof(ds41::engram_dpf::DsparkStreamMailbox),
                                      cudaHostAllocMapped), "h_dspark_stream_mb", err_out) ||
            !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_dspark_stream_mb_),
                                                 h_dspark_stream_mb_, 0), "d_dspark_stream_mb", err_out)) {
            destroy();
            return false;
        }
        const char* profile_step = std::getenv("DS41_PROFILE_STEP");
        if (d_stage_stamps_ || (profile_step && std::atoi(profile_step) != 0)) {
            if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_dspark_stamps_),
                                          (DsparkStepProfile::kStamps + p38a::PrepCount) * sizeof(uint64_t),
                                          cudaHostAllocMapped), "h_dspark_stamps", err_out) ||
                !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_dspark_stamps_),
                                                     h_dspark_stamps_, 0), "d_dspark_stamps", err_out)) {
                destroy();
                return false;
            }
        }
        std::memset(h_dspark_stream_mb_, 0, sizeof(ds41::engram_dpf::DsparkStreamMailbox));
        if (c1_pipe::enabled()) {
            if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_c1_), sizeof(c1_pipe::State), cudaHostAllocMapped),
                            "C1 mapped output", err_out) ||
                !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_c1_), h_c1_, 0), "C1 mapped alias", err_out)) {
                destroy();
                return false;
            }
            new (h_c1_) c1_pipe::State{};
        }
        dspark_stream_gen_ = 0ULL;
        dspark_stream_mb_armed_ = false;
        h_dspark_miss_slots_.reserve(static_cast<size_t>(cfg_.max_slots));
        h_dspark_miss_pos_.reserve(static_cast<size_t>(cfg_.max_slots));
        h_dspark_cands_.resize(static_cast<size_t>(cfg_.max_slots));
        h_dspark_top4_all_.resize(static_cast<size_t>(kWorldSize) * static_cast<size_t>(cfg_.max_slots));
    }

    // Engram chunk scratch raised 256 -> 2048 (stops reading 162 MB engram.wkv 8x/L!), then
    // to 2304 so that a rank's quarter of a 9,216-row microbatch is one projection.
    static_assert(ds41::scratch_arena::kEngramChunkCap ==
                  static_cast<size_t>(ds41::engram_dedup_p24d::kMaxEngramDedupChunk));
    const int eng_chunk = std::min(max_M, ds41::engram_dedup_p24d::kMaxEngramDedupChunk);
    const int eng_graph_rows = std::min(max_M, kDecodeGraphMaxM);
    if (!alloc_z(&d_engram_rows_, static_cast<size_t>(eng_chunk) * kEngramFlatDim * sizeof(__nv_bfloat16), "d_engram_rows") ||
        !alloc_z(&d_engram_rows_l14_, static_cast<size_t>(eng_graph_rows) * kEngramFlatDim * sizeof(__nv_bfloat16), "d_engram_rows_l14") ||
        !alloc_z(&d_engram_dedup_src_, static_cast<size_t>(eng_chunk) * sizeof(int32_t), "d_engram_dedup_src") ||
        !alloc_z(&d_engram_dedup_map_, static_cast<size_t>(eng_chunk) * sizeof(int32_t), "d_engram_dedup_map") ||
        !alloc_z(&d_comp_pair_even_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_comp_pair_even") ||
        !alloc_z(&d_comp_save_even_, static_cast<size_t>(max_M) * sizeof(int32_t), "d_comp_save_even")) {
        destroy();
        return false;
    }

    // TP4 Sharded Replicated Reads scratch (<= 5.86 MiB total, fixed pointers for CUDA Graphs)
    {
        const auto ms_cfg = ds41::multislot_sync::RuntimeConfig::from_env();
        a1_prologue_commit_fix_ = ms_cfg.prologue_commit_fix;
        a3_kv_batch_snapshot_   = ms_cfg.kv_batch_snapshot;
        std::fprintf(stderr,
                     "[ds41_tp4] rank=%d DS41_MULTISLOT_SYNC_OPT=%d (A1 prologue_commit_fix=%d A3 kv_batch_snapshot=%d)\n",
                     weights_->rank(),
                     ds41::multislot_sync::env_multislot_sync_opt() ? 1 : 0,
                     a1_prologue_commit_fix_ ? 1 : 0,
                     a3_kv_batch_snapshot_ ? 1 : 0);
    }
    dspark_shard_main_proj_ = ds41::sharded::env_shard_flag(
        "DS41_SHARD_MAIN_PROJ", comm_.ring_decode_ag_enabled);
    defer_dspark_seed_ = env_defer_dspark_seed();
    dspark_mtp2_demand_prune_ = env_dspark_mtp2_demand_prune();
    graph_ring_argmax_ = env_graph_ring_argmax();
    dspark_fast_p17f_ = ds41::dspark_p17f::env_dspark_fast_p17f();
    dspark_ring_graph_ = env_dspark_ring_graph();
    dspark_graph_ = env_dspark_graph();
    tc_decode_gemv_ = env_tc_decode_gemv();
    decode_fused_ = env_decode_fused();
    dspark_body_opt_ = env_dspark_body_opt();
    batch_invariant_exact_ = env_batch_invariant_exact();
    decode_m192_mask_ = ds41::m192_fast::mask();
    dspark_win_kv_ = env_dspark_win_kv();
    dspark_dense_fp4_want_ = ds41::dspark_diet_p20a::env_dspark_dense_fp4();
    dspark_direct_mr_ = ds41::dspark_diet_p20a::env_dspark_direct_mr();
    dspark_mk_int8_tristate_ = ds41::dspark_diet_p20a::env_tristate("DS41_DSPARK_MK_INT8");
    dspark_shard_qkv_ = ds41::sharded::env_shard_flag("DS41_SHARD_QKV", comm_.ring_decode_ag_enabled);
    dspark_shard_qkv_max_m_ = ds41::sharded::env_shard_qkv_max_m();
    dspark_wait_l2pf_ = weights_->has_dspark() && ds41::dspark_wait_l2pf::enabled(
        std::getenv("DS41_DSPARK_WAIT_L2PF"), weights_->world_size());
    // dspark_c16_blk_ was already snapshotted from ds41::conc_unify::EffectiveConfig::from_env() above.
    inflight_dspark_win_slots_.fill(0ULL);
    sharded_max_m_ = 0;
    if (tp_policy_.sharded_reads() && comm_.allgather_bf16) {
        sharded_max_m_ = std::min(std::max(max_M, 1), ds41::m192_fast::shard_scratch_rows(
            decode_m192_mask_, ds41::sharded::kShardScratchMaxM));
        // The widest payload: 6400 columns per row on four ranks, 8544 on three (main_proj and QKV need less).
        const size_t shard_cols_max = static_cast<size_t>(
            ds41::sharded::row_shard(kEngramKvOutDim, weights_->rank(), weights_->world_size()).slot);
        const size_t tx_bytes = static_cast<size_t>(sharded_max_m_) * shard_cols_max * sizeof(__nv_bfloat16);
        const size_t ag_bytes = static_cast<size_t>(weights_->world_size()) * tx_bytes;
        if (!alloc_z(&d_sharded_ag_tx_, tx_bytes, "d_sharded_ag_tx") ||
            !alloc_z(&d_sharded_ag_buf_, ag_bytes, "d_sharded_ag_buf")) {
            destroy();
            return false;
        }
    }

    // Long-Context MXFP4 Radix Indexer Workspace + Pre-Resolved Physical Row Scratch
    // Self-zeroing histograms/counters (d_lctx_hist0/1_, d_lctx_out/piv_cnt_) stay outside the arena.
    topk_phys_cap_ = std::min(max_M, 384);
    topk_phys_resolved_src_ = -1;
    cqsp64_phys_resolved_src_ = -1;
    p15k_phys_topk_ptr_ = nullptr;
    p15k_phys_resolved_src_ = -1;
    // Full L20 rows are indexed by logical position, including shared pages.
    lctx_ws_max_c_len_ = cfg_.max_model_len;
    lctx_ws_max_c_len_ = ((lctx_ws_max_c_len_ + 63) & ~63);
    lctx_ws_max_m_ = (lctx_ws_max_c_len_ > 131072) ? 16 : 32;
    if (lctx_ws_max_m_ > max_M) lctx_ws_max_m_ = max_M;
    if (!alloc_z(&d_topk_phys_, static_cast<size_t>(topk_phys_cap_) * kIndexTopK * sizeof(int32_t), "d_topk_phys") ||
        !alloc_z(&d_lctx_hist0_, static_cast<size_t>(lctx_ws_max_m_) * ds41::longctx::kLctxRadixBins0 * sizeof(uint32_t), "d_lctx_hist0") ||
        !alloc_z(&d_lctx_hist1_, static_cast<size_t>(lctx_ws_max_m_) * ds41::longctx::kLctxRadixBins1 * sizeof(uint32_t), "d_lctx_hist1") ||
        !alloc_z(&d_lctx_piv_ord_, static_cast<size_t>(lctx_ws_max_m_) * ds41::longctx::kLctxMaxPivCand * sizeof(uint32_t), "d_lctx_piv_ord") ||
        !alloc_z(&d_lctx_piv_idx_, static_cast<size_t>(lctx_ws_max_m_) * ds41::longctx::kLctxMaxPivCand * sizeof(int32_t), "d_lctx_piv_idx") ||
        !alloc_z(&d_lctx_out_cnt_, static_cast<size_t>(lctx_ws_max_m_) * sizeof(int32_t), "d_lctx_out_cnt") ||
        !alloc_z(&d_lctx_piv_cnt_, static_cast<size_t>(lctx_ws_max_m_) * sizeof(int32_t), "d_lctx_piv_cnt")) {
        destroy();
        return false;
    }

    // Typed two-pass 4-phase prefill scratch arena (`DS41_PF_SCRATCH`, default 0).
    // When enabled, aliases 22 disjoint-phase scratch buffers into one 256B-aligned
    // backing allocation (~992 MiB/rank net saved at max_batch_tokens=16384);
    // `d_moe_act_fp8_` and `d_moe_act_sc_` stay independently allocated so paired-32K
    // can safely swap them to 2x slabs. When disabled, delegates to per-buffer `alloc_z`.
    {
        namespace sa = ds41::scratch_arena;
        const char* scr_env = std::getenv("DS41_PF_SCRATCH");
        const bool scr_rec = sa::pf_scratch_value_recognised(scr_env);
        if (!scr_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_PF_SCRATCH='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = %d); scratch arena off\n",
                         weights_->rank(), scr_env, sa::kDefaultPfScratch ? 1 : 0);
        }
        pf_scratch_enabled_ = scr_rec && sa::parse_pf_scratch_env(scr_env);

        sa::RuntimeScratchDims sdims{};
        sdims.max_m            = static_cast<size_t>(max_M);
        sdims.max_m_pad4       = static_cast<size_t>(max_m_pad4);
        sdims.max_pairs        = static_cast<size_t>(max_pairs);
        sdims.hidden_size      = static_cast<size_t>(H);
        sdims.heads_local      = static_cast<size_t>(H_local);
        sdims.head_dim         = static_cast<size_t>(kHeadDim);
        sdims.q_lora_rank      = static_cast<size_t>(kQLoraRank);
        sdims.o_mid_local_dim  = static_cast<size_t>(o_mid_local_dim);
        sdims.idx_heads        = static_cast<size_t>(kIndexHeads);
        sdims.idx_head_dim     = static_cast<size_t>(kIndexHeadDim);
        sdims.lctx_max_m       = static_cast<size_t>(lctx_ws_max_m_);
        sdims.lctx_max_c_len   = static_cast<size_t>(lctx_ws_max_c_len_);
        sdims.cand_block_size  = static_cast<size_t>(kCandidateBlockSize);
        sdims.flash_split_rows = static_cast<size_t>(std::max(512, std::min(max_M, 384) * 3));
        sdims.eng_chunk        = static_cast<size_t>(eng_chunk);
        sdims.eng_kv_out_dim   = static_cast<size_t>(kEngramKvOutDim);
        sdims.inter_rank       = static_cast<size_t>(inter_rank);
        sdims.shared_inter_max = static_cast<size_t>(shared_inter_max);
        sdims.o_local_rows = sa::o_local_rows(sdims.max_m_pad4, static_cast<size_t>(cfg_.max_slots), W, scratch_fit);
        o_local_bytes_     = sdims.o_local_rows * sdims.heads_local * sdims.head_dim * sizeof(__nv_bfloat16);
        moe_pair_out_rows_ = ds41::moe_w2::pair_out_rows(
            inter_rank, static_cast<size_t>(max_M), static_cast<size_t>(cfg_.max_slots), static_cast<size_t>(H), scratch_fit);
        sdims.moe_pair_out_rows = moe_pair_out_rows_;

        sa::RuntimeScratchPtrs<__nv_bfloat16, ds41::longctx::PackedIndexQuery> sptrs{};
        sa::ScratchArena arena{};
        std::vector<std::pair<size_t, size_t>> arena_spans;
        if (ws_loan) arena.spans = &arena_spans;
        size_t c4_ded_bytes = 0u;
        if (pf_scratch_enabled_) {
            if (!sa::bind_runtime_scratch_arena(arena, sdims, sptrs, alloc_z) || arena.peak == 0u) {
                if (err_out) *err_out = "ScratchArena Pass-0 layout sizing failed";
                destroy();
                return false;
            }
            // Dedicated persistent storage for cross-layer Cyclic-4 CQSP-64 local top-k
            // so Phase 4 MoE aliasing d_o_local_ cannot clobber retained top-k across layers.
            if ((tp_policy_.sp_prefill && (
                    !alloc_z(&d_c4_local_topk_, static_cast<size_t>(c4_cand_sp_cap_) * kIndexTopK * sizeof(int32_t), "d_c4_local_topk") ||
                    !alloc_z(&d_c4_local_topk_n_, static_cast<size_t>(c4_cand_sp_cap_) * sizeof(int32_t), "d_c4_local_topk_n"))) ||
                !alloc_carveout_z(&d_pf_scratch_arena_, arena.peak, "d_pf_scratch_arena")) {
                destroy();
                return false;
            }
            c4_ded_bytes = tp_policy_.sp_prefill
                ? sa::c4_local_topk_bytes(static_cast<size_t>(max_M), sp_ranks())
                : 0u;
            if (ws_loan) {
                // The same buffers for a pass with few rows: each keeps that much from its start.
                sa::RuntimeScratchDims few = sdims;
                few.max_m = few.max_m_pad4 = std::min(sdims.max_m, static_cast<size_t>(tp2_ws_owner_.head_rows + ds41::tp2_ws::kPadRows));
                few.eng_chunk         = std::min(sdims.eng_chunk, few.max_m);
                few.o_local_rows      = std::min(sdims.o_local_rows, few.max_m_pad4);
                few.moe_pair_out_rows = std::min(sdims.moe_pair_out_rows, ds41::moe_w2::pair_out_rows(
                    inter_rank, few.max_m, static_cast<size_t>(cfg_.max_slots), static_cast<size_t>(H), scratch_fit));
                sa::RuntimeScratchPtrs<__nv_bfloat16, ds41::longctx::PackedIndexQuery> none{};
                std::vector<std::pair<size_t, size_t>> few_spans;
                sa::ScratchArena small{};
                small.spans = &few_spans;
                if (sa::bind_runtime_scratch_arena(small, few, none, alloc_z) && few_spans.size() == arena_spans.size()) {
                    std::vector<ds41::tp2_ws::Span> heads;
                    for (size_t i = 0; i < few_spans.size(); ++i) {
                        heads.push_back({arena_spans[i].first, arena_spans[i].first + few_spans[i].second});
                    }
                    const uintptr_t at = reinterpret_cast<uintptr_t>(d_pf_scratch_arena_);
                    for (const auto& gap : ds41::tp2_ws::gaps(arena.peak, heads)) tp2_ws_tails_.push_back({at + gap.begin, at + gap.end});
                }
            }
            pf_scratch_arena_bytes_ = arena.peak;
            pf_scratch_saved_bytes_ = (arena.saved_bytes() > c4_ded_bytes)
                ? (arena.saved_bytes() - c4_ded_bytes) : 0u;
        }
        // Allocate d_moe_act_fp8_ and d_moe_act_sc_ independently outside ScratchArena so
        // paired-32K (28b) can safely swap them to 2x slabs via cudaFree without interior frees.
        if (!alloc_rows(alloc_z, &d_moe_act_fp8_, static_cast<size_t>(max_M), static_cast<size_t>(kTopK) * static_cast<size_t>(inter_rank), "d_moe_act_fp8") ||
            !alloc_z(&d_moe_act_sc_, static_cast<size_t>(max_pairs) * static_cast<size_t>(inter_rank / 32), "d_moe_act_sc")) {
            destroy();
            return false;
        }
        if (!arena.begin_bind(d_pf_scratch_arena_) ||
            !sa::bind_runtime_scratch_arena(arena, sdims, sptrs, alloc_z)) {
            if (err_out && err_out->empty()) *err_out = "ScratchArena Pass-1 binding failed";
            // If arena disabled, copy any partially allocated pointers before destroy() frees them.
            if (!d_pf_scratch_arena_) {
                d_q_local_ = sptrs.q_local; d_o_local_ = sptrs.o_local; d_o_mid_local_ = sptrs.o_mid_local;
                d_qr_ = sptrs.qr; d_kv_win_cur_ = sptrs.kv_win_cur;
                d_comp_ckv_ = sptrs.comp_ckv; d_comp_cscore_ = sptrs.comp_cscore; d_comp_latent_ = sptrs.comp_latent;
                d_iq_ = sptrs.iq; d_iq_packed_ = sptrs.iq_packed; d_iw_ = sptrs.iw;
                d_lctx_ord_scores_ = sptrs.lctx_ord; d_lctx_blk_max_ = sptrs.lctx_blk_max;
                d_flash_split_o_ = sptrs.flash_split_o; d_flash_split_ml_ = sptrs.flash_split_ml;
                d_engram_kv_ = sptrs.engram_kv;
                d_shared_gate_ = sptrs.shared_gate; d_shared_act_ = sptrs.shared_act;
                d_shared_out_ = sptrs.shared_out; d_shared_up_ = sptrs.shared_up;
                d_moe_pair_out_ = sptrs.moe_pair_out; d_moe_out_band_ = sptrs.moe_out_band;
            }
            destroy();
            return false;
        }
        d_q_local_         = sptrs.q_local;
        d_o_local_         = sptrs.o_local;
        d_o_mid_local_     = sptrs.o_mid_local;
        d_qr_              = sptrs.qr;
        d_kv_win_cur_      = sptrs.kv_win_cur;
        d_comp_ckv_        = sptrs.comp_ckv;
        d_comp_cscore_     = sptrs.comp_cscore;
        d_comp_latent_     = sptrs.comp_latent;
        d_iq_              = sptrs.iq;
        d_iq_packed_       = sptrs.iq_packed;
        d_iw_              = sptrs.iw;
        d_lctx_ord_scores_ = sptrs.lctx_ord;
        d_lctx_blk_max_    = sptrs.lctx_blk_max;
        d_flash_split_o_   = sptrs.flash_split_o;
        d_flash_split_ml_  = sptrs.flash_split_ml;
        d_engram_kv_       = sptrs.engram_kv;
        d_shared_gate_     = sptrs.shared_gate;
        d_shared_act_      = sptrs.shared_act;
        d_shared_out_      = sptrs.shared_out;
        d_shared_up_       = sptrs.shared_up;
        d_moe_pair_out_    = sptrs.moe_pair_out;
        d_moe_out_band_    = sptrs.moe_out_band;

        tp2_shared_copy_range_ = ds41::tp2_prefill_tma::shared_copy_range(
            W, ws_loan ? std::getenv("DS41_PREFILL_SHARED_COPY") : nullptr,
            reinterpret_cast<uintptr_t>(d_pf_scratch_arena_), arena.mark(), reinterpret_cast<uintptr_t>(d_o_local_));
        if (pf_scratch_enabled_) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d DS41_PF_SCRATCH=1 (arena %.2f MiB, c4_topk %.2f MiB, separate %.2f MiB, net_saved %.2f MiB for max_M=%d)\n",
                         weights_->rank(),
                         static_cast<double>(arena.peak) / (1024.0 * 1024.0),
                         static_cast<double>(c4_ded_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(arena.separate) / (1024.0 * 1024.0),
                         static_cast<double>(pf_scratch_saved_bytes_) / (1024.0 * 1024.0),
                         max_M);
        } else {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PF_SCRATCH=0 (separate scratch allocations)\n",
                         weights_->rank());
        }
    }
    // DS41_SCRATCH_FIT also fills what the large buffers leave of the display carve-out: 208 MiB on one node, 47 MiB on two.
    // No expert layer fits into that.
    const auto alloc_rest_z = [&](auto** ptr, size_t bytes, const char* tag) {
        return scratch_fit ? alloc_carveout_z(ptr, bytes, tag) : alloc_z(ptr, bytes, tag);
    };
    if (!alloc_rest_z(&d_act_scale_, static_cast<size_t>(max_m_pad4) * (std::max(8192, H_local * kHeadDim) / 32), "d_act_scale") ||
        !alloc_rest_z(&d_logits_local_, static_cast<size_t>(logits_buf_rows_) * head_rows * sizeof(float), "d_logits_local") ||
        !alloc_rest_z(&d_cert_coarse_, std::max<size_t>(static_cast<size_t>(cert_int8_max_m_) * head_rows, static_cast<size_t>(cert_int8_max_m_) * 48u * 2u) * sizeof(double), "d_cert_coarse") ||
        !alloc_rest_z(&d_cert_surv_ids_, static_cast<size_t>(16) * head_rows * sizeof(int32_t), "d_cert_surv_ids") ||
        !alloc_rest_z(&d_batch_last_hidden_, static_cast<size_t>(dspark_max_tap_rows_) * H * sizeof(__nv_bfloat16), "d_batch_last_hidden") ||
        !alloc_rest_z(&d_masked_, sizeof(MaskedDrawDevice), "d_masked") ||
        !alloc_rest_z(&d_masked_logits_, size_t{MaskedDrawInput::kRows} * static_cast<size_t>(W) *
                      static_cast<size_t>(ds41::tp::vocab_range(0, W).size()) * sizeof(float), "d_masked_logits")) {
        destroy();
        return false;
    }
    // Higham-Certified Prefill CSA2 Sub-Page Pruner Workspace (4-way LRU per KV source when Q8 is active)
    csa2_cert_max_pages_ = ((std::max(kv_pool_.max_pages_per_slot(), 64) + 63) & ~63);
    prefill_indexer_q8_  = ds41::csa2_prune::env_prefill_indexer_q8();
    {
        const int    n_ways  = prefill_indexer_q8_ ? ds41::csa2_prune::kCertLruWays : 1;
        const size_t n_src   = prefill_indexer_q8_ ? static_cast<size_t>(kNumKvSources) : 1u;
        const size_t n_pages = static_cast<size_t>(n_ways) * n_src * static_cast<size_t>(csa2_cert_max_pages_);
        const size_t n_super = n_pages / static_cast<size_t>(ds41::csa2_prune::kSuperPagePages);
        if (!alloc_z(&d_csa2_super_c_, n_super * sizeof(ds41::longctx::PackedIndexPage), "d_csa2_super_c") ||
            !alloc_z(&d_csa2_r_lo_, n_pages * sizeof(float), "d_csa2_r_lo") ||
            !alloc_z(&d_csa2_r_hi_, n_pages * sizeof(float), "d_csa2_r_hi")) {
            destroy();
            return false;
        }
        kv_pool_.csa2_certs().set_ways(n_ways);
    }
    {
        const int inv_slots = ds41::cold_prefill::inv_rope_cache_slot_count(W);
        const int inv_cap   = ds41::cold_prefill::inv_rope_cache_slot_cap(max_M, W);
        const size_t inv_n  = ds41::cold_prefill::inv_rope_cache_total_float2s(max_M, W);
        if (inv_n > 0) {
            if (!alloc_z(&d_cqsp64_inv_rope_tab_, inv_n * sizeof(float2), "d_cqsp64_inv_rope_tab")) {
                destroy();
                return false;
            }
            cqsp64_inv_rope_cache_.configure(inv_slots, inv_cap);
        }
    }
    tp4_idx_max_m_ = 0;
    if (tp_policy_.sharded_indexer && (comm_.allgather_decode_bytes || comm_.allgather_bytes)) {
        tp4_idx_max_m_ = std::min(max_M, 256);
        const size_t loc_elems = static_cast<size_t>(tp4_idx_max_m_) * kIndexTopK;
        if (!alloc_z(&d_tp4_idx_local_val_, loc_elems * sizeof(float), "d_tp4_idx_local_val") ||
            !alloc_z(&d_tp4_idx_local_idx_, loc_elems * sizeof(int32_t), "d_tp4_idx_local_idx") ||
            !alloc_z(&d_tp4_idx_gather_val_, static_cast<size_t>(W) * loc_elems * sizeof(float), "d_tp4_idx_gather_val") ||
            !alloc_z(&d_tp4_idx_gather_idx_, static_cast<size_t>(W) * loc_elems * sizeof(int32_t), "d_tp4_idx_gather_idx")) {
            destroy();
            return false;
        }
    }

    // Cache SM count once (avoids per-layer driver query during CUDA Graph capture!)
    sm_count_ = 48;
    (void)cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, 0);
    if (sm_count_ <= 0) sm_count_ = 48;
    resw2_ready_ = false;
    if (prefill_p42a::enabled() &&
        !check_cuda(prefill_p42a::configure(resw2_ready_), "resident W2 shared memory", err_out)) {
        return false;
    }
    cuda_graph_enabled_ = DecodeGraphGate::parse_env_enabled();
    graph_engram_split_enabled_ = DecodeGraphGate::parse_engram_split_env();
    if (comm_.is_graph_capturable && !comm_.ring_decode_ag_enabled && comm_.allgather_bf16 &&
        ds41::sharded::any_shard_explicitly_forced()) {
        // Host-sync fallback allgather_bytes cannot run inside CUDA Graph capture.
        cuda_graph_enabled_ = false;
    }
    decode_graphs_.set_strict_buckets(DecodeGraphGate::parse_strict_buckets_env());
    decode_graphs_.invalidate_all();

    // Cache on-the-fly FP32->3xBF16 split (`DS41_MHC_ONTHEFLY_FP32=1`, default ON)
    // and mHC-behind-AR overlap (`DS41_MHC_BEHIND_AR=1`, default ON).
    // When on-the-fly FP32 split is ON, skip allocating & pre-packing `d_hc_{attn,ffn}_hilo_`
    // (-235.93 MB RAM saved per Spark, -78.64 MB/step DRAM read saved, 0-ULP bit-identical!).
    mhc_onthefly_fp32_ = ds41::mhc_behind_ar::env_mhc_onthefly_fp32();
    mhc_behind_ar_     = ds41::mhc_behind_ar::env_mhc_behind_ar();
    prefill_mhc_rows_  = tp_policy_.sp_prefill ? 0 : ds41::force_prefill_fast::mhc_rows_from_env();
    // DS41_MHC_SIDE_STREAM (default 1; 0 = off): the deferred projection runs on
    // its own stream, joined by event before the AR epilogue. Nothing is created
    // when off or when DS41_MHC_BEHIND_AR=0.
    mhc_side_mode_         = ds41::mhc_behind_ar::MhcSideStreamMode::kOff;
    mhc_core_fork_task_    = nullptr;
    mhc_side_decode_scope_ = false;
    mhc_side_prefill_      = false;
    mhc_one_node_side_     = false;
    mhc_shard_attn_        = false;
    mhc_shard_req_         = MhcShardReq{};
    mhc_attn_tx_forked_    = false;
    mhc_recovery_fatal_    = false;
    mhc_side_err_          = cudaSuccess;
    mhc_side_err_what_     = nullptr;
    swa_boundary_ag_enabled_ = ds41::prefill_swa_boundary::env_enabled();
    if (swa_boundary_ag_enabled_) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_SWA_BOUNDARY_AG=1 (opt-in 128-row boundary-only SWA KV AllGather)\n",
                     weights_->rank());
    }
    lmhead_pdl_enabled_ = ds41::pdl_epilogue::env_lmhead_pdl_enabled();
    lmhead_g16_enabled_  = false;
    lmhead_int8_refused_ = false;
    if (weights_->has_lmhead_g16()) {
        namespace g16 = ds41::lmhead_g16;
        const int max_rows = g16::env_max_rows(), vocab_rows = weights_->lmhead_g16().vocab_local;
        const size_t scratch   = static_cast<size_t>(cert_int8_max_m_) * cert_head_rows_ * sizeof(double);
        const size_t survivors = static_cast<size_t>(16) * cert_head_rows_ * sizeof(int32_t);
        if (max_rows > cert_int8_max_m_ || !g16::buffers_fit(vocab_rows, sm_count_, max_rows, scratch, survivors)) {
            if (err_out) *err_out = "DS41_LMHEAD_G16=1: LM head scratch too small for this GPU";
            destroy();
            return false;
        }
        if (!check_cuda(g16rt::configure(max_rows, vocab_rows), "g16 LM head shared memory", err_out) ||
            !alloc_z(&d_g16_thresholds_, static_cast<size_t>(1 + W) * max_rows * sizeof(float), "d_g16_thresholds")) {
            destroy();
            return false;
        }
        lmhead_g16_warps_    = g16::env_scan_warps();
        lmhead_g16_max_rows_ = max_rows;
        lmhead_g16_enabled_  = true;
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_LMHEAD_G16=1 (two-stage 4-bit LM head, %d tokens, up to %d rows, %d warps per scan CTA)\n",
                     weights_->rank(), vocab_rows, max_rows, lmhead_g16_warps_);
    }
    // DS41_DSPARK_HEAD_G16: the drafter scans the coarse plane of the target head. Local to a rank:
    // the packets of the rollout keep their size, and every rank merges the same gathered bytes.
    dspark_head_g16_ = dspark_head_bf16_refine_ = false;
    if (ds41::dspark_g16::env_enabled(weights_->world_size()) && weights_->has_dspark()) {
        const int vocab_local = weights_->lmhead_g16().vocab_local;
        const bool have_plane = lmhead_g16_enabled_ && vocab_local == weights_->head_weight().rows;
        const bool packed = env_dspark_int8_head() && ds41::p37d::env_dspark_head_packed7() && !env_dspark_int4_head() &&
                            !(dspark_svd::env_dspark_svd_head_enabled() && weights_->has_dspark_svd_head()) && !env_cert_hi4_low_m();
        const bool shard_ok = ds41::lmhead_g16::shard_supported(vocab_local);
        std::string why = !have_plane ? "it needs DS41_LMHEAD_G16=1" : !shard_ok ? "unsupported vocab shard size"
                        : !packed ? "it needs the Packed7 draft head" : "";
        if (why.empty()) {
            const cudaError_t st = g16d::configure(vocab_local);
            if (st != cudaSuccess) { why = cudaGetErrorString(st); (void)cudaGetLastError(); }
        }
        if (why.empty() && !alloc_z(&d_dspark_g16_cand_, ds41::dspark_g16::kCandBytes, "d_dspark_g16_cand")) {
            destroy();
            return false;
        }
        dspark_head_g16_ = why.empty();
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DSPARK_HEAD_G16=1: %s%s\n", weights_->rank(),
                     dspark_head_g16_ ? "draft head scans the 4-bit plane of the target head (up to 56 draft rows, no Packed5 copy)"
                                      : "not active, ", why.c_str());
    }
    prefill_superbatch_enabled_ = env_prefill_superbatch();
    if (lmhead_pdl_enabled_) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_LMHEAD_PDL=1 (Blackwell sm_121a Target LM Head PDL chain)\n",
                     weights_->rank());
    }
    {
        const auto& rs_cfg = ds41::prefill_sb::frozen_rowsplit_config();
        const bool clt_req = env_prefill_opt_enabled() && env_prefill_cublaslt_enabled();
        ds41::prefill_sb::CublasLtStartupState clt_st{};
        if (env_prefill_superbatch()) {
            clt_st = ds41::prefill_sb::probe_cublaslt_startup_state(clt_req, rs_cfg);
        } else {
            clt_st.requested       = clt_req ? 1u : 0u;
            clt_st.enable_fp32_out = rs_cfg.enable_fp32_out ? 1u : 0u;
            clt_st.policy          = static_cast<uint8_t>(rs_cfg.policy);
            clt_st.allow_k32_align = rs_cfg.allow_k32_align ? 1u : 0u;
            clt_st.row_split_mxfp8 = rs_cfg.row_split_mxfp8;
            clt_st.row_split_bf16  = rs_cfg.row_split_bf16;
            clt_st.min_m           = rs_cfg.min_m;
            clt_st.min_k           = rs_cfg.min_k;
            if (clt_req) {
                auto& st = prefill_cublaslt_state();
                std::lock_guard<std::mutex> lk(st.mu);
                if (st.ensure_init()) {
                    clt_st.available        = 1u;
                    clt_st.cublaslt_version = static_cast<uint32_t>(st.cublaslt_version);
                }
            }
        }
        cublaslt_startup_tag_ = ds41::prefill_sb::fold_cublaslt_startup_agreement(
            14695981039346656037ULL, clt_st);
        if (clt_req && weights_->rank() == 0) {
            std::fprintf(stderr, "[ds41_tp4] rank=0 cuBLASLt prefill: avail=%u ver=%u policy=%u row_split=%d fp32_out=%u\n",
                         static_cast<unsigned>(clt_st.available),
                         static_cast<unsigned>(clt_st.cublaslt_version),
                         static_cast<unsigned>(clt_st.policy),
                         clt_st.row_split_mxfp8,
                         static_cast<unsigned>(clt_st.enable_fp32_out));
        }
    }
    {
        namespace mbar = ds41::mhc_behind_ar;
        namespace msh  = ds41::mhc_sharded;
        const char* side_env = std::getenv("DS41_MHC_SIDE_STREAM");
        if (!mbar::mhc_side_stream_value_recognised(side_env)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_MHC_SIDE_STREAM='%s' not recognised "
                         "(expected 0, 1, 2 or 3; unset = 1); side stream off\n", weights_->rank(), side_env);
        }
        const auto side_mode = mbar::parse_mhc_side_stream(side_env);

        const char* shard_env = std::getenv("DS41_MHC_SHARDED");
        if (!msh::mhc_sharded_value_recognised(shard_env)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_MHC_SHARDED='%s' not recognised "
                         "(expected 0 or 1; unset = 1); sharded mHC off\n", weights_->rank(), shard_env);
        }
        const bool req_shard_attn = msh::parse_mhc_sharded(shard_env);
        // Three ranks shard it only as part of DS41_TP3_RANK2_BALANCE; W=1 keeps sharded_mhc off.
        tp3_mhc_balance_ = mhc_behind_ar_ && req_shard_attn && tp_policy_.sharded_mhc &&
                           ds41::tp3_rank2::enabled(weights_->world_size());
        const bool eff_shard_attn = mhc_behind_ar_ && req_shard_attn && tp_policy_.sharded_mhc &&
                                    (tp3_mhc_balance_ || !ds41::tp3_rank2::applies(weights_->world_size()));
        const bool need_side_stream =
            mhc_behind_ar_ && (side_mode != mbar::MhcSideStreamMode::kOff || eff_shard_attn);

        const char* off_reason = side_mode == mbar::MhcSideStreamMode::kOff ? "off"
                               : (!mhc_behind_ar_ ? "off: DS41_MHC_BEHIND_AR=0" : nullptr);
        if (need_side_stream) {
            int least_prio = 0, greatest_prio = 0;
            (void)cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
            const bool low = mbar::parse_mhc_side_stream_low_prio(std::getenv("DS41_MHC_SIDE_STREAM_PRIO"));
            const auto sp = mbar::resolve_stream_priorities(
                least_prio, greatest_prio, graph_node_prio_, low);
            const char* what = "cudaStreamCreateWithPriority s_mhc";
            cudaError_t e = cudaStreamCreateWithPriority(&s_mhc_, cudaStreamNonBlocking, sp.mhc_prio);
            if (e == cudaSuccess) { what = "ev_mhc_fork";      e = cudaEventCreateWithFlags(&ev_mhc_fork_, cudaEventDisableTiming); }
            if (e == cudaSuccess) { what = "ev_mhc_join_attn"; e = cudaEventCreateWithFlags(&ev_mhc_join_attn_, cudaEventDisableTiming); }
            if (e == cudaSuccess) { what = "ev_mhc_join_ffn";  e = cudaEventCreateWithFlags(&ev_mhc_join_ffn_, cudaEventDisableTiming); }
            if (e != cudaSuccess) {
                (void)cudaGetLastError();
                if (ev_mhc_fork_)      { cudaEventDestroy(ev_mhc_fork_);      ev_mhc_fork_ = nullptr; }
                if (ev_mhc_join_attn_) { cudaEventDestroy(ev_mhc_join_attn_); ev_mhc_join_attn_ = nullptr; }
                if (ev_mhc_join_ffn_)  { cudaEventDestroy(ev_mhc_join_ffn_);  ev_mhc_join_ffn_ = nullptr; }
                if (s_mhc_)            { cudaStreamDestroy(s_mhc_);           s_mhc_ = nullptr; }
                if (eff_shard_attn) {
                    if (err_out) *err_out = std::string("DS41_MHC_SHARDED setup failed: ") + what;
                    destroy();
                    return false;
                }
                std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_MHC_SIDE_STREAM setup failed (%s: %s); "
                             "falling back to 0\n", weights_->rank(), what, cudaGetErrorString(e));
                off_reason = "off: setup failed";
            } else {
                if (side_mode != mbar::MhcSideStreamMode::kOff) {
                    mhc_side_mode_ = side_mode;
                    mhc_side_prefill_ = mbar::parse_mhc_side_stream_prefill(std::getenv("DS41_MHC_SIDE_STREAM_PREFILL"));
                    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_MHC_SIDE_STREAM=%d (deferred mHC on a side stream, %s; "
                                 "%s priority, %s)\n",
                                 weights_->rank(), static_cast<int>(side_mode),
                                 mhc_side_prefill_ ? "decode+prefill" : "decode only", low ? "low" : "high",
                                 graph_node_prio_ ? "graph+eager" : "eager decode only");
                }
                if (eff_shard_attn) {
                    if (!check_cuda(cudaEventCreateWithFlags(&ev_mhc_shard_tx_done_, cudaEventDisableTiming),
                                    "ev_mhc_shard_tx_done", err_out) ||
                        !alloc_z(&d_mhc_shard_seq_, sizeof(uint64_t), "d_mhc_shard_seq") ||
                        !alloc_z(&d_mhc_shard_grp_ctr_, msh::kGroupCtrAllocBytes, "d_mhc_shard_grp_ctr")) {
                        destroy();
                        return false;
                    }
                    mhc_shard_attn_ = true;
                    const bool tp2_mhc = tp_policy_.nvme_offload;
                    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_MHC_SHARDED=1 (attention only; splits %d..%d, %zu B/row/rank)\n",
                                 weights_->rank(),
                                 tp2_mhc ? 4 * msh::tp2_first_sum(weights_->rank())
                                         : (tp3_mhc_balance_ ? 4 * msh::tp3_first_sum(weights_->rank()) : msh::rank_split_begin(weights_->rank())),
                                 tp2_mhc ? 4 * (msh::tp2_first_sum(weights_->rank()) + msh::kTp2Sums) - 1
                                         : (tp3_mhc_balance_ ? 4 * (msh::tp3_first_sum(weights_->rank()) + msh::tp3_sums(weights_->rank())) - 1
                                                             : msh::rank_split_begin(weights_->rank()) + msh::kSplitsPerRank - 1),
                                 tp2_mhc ? msh::kTp2PayloadBytesPerRow
                                         : (tp3_mhc_balance_ ? static_cast<size_t>(msh::kCols * msh::tp3_sums(weights_->rank())) * sizeof(float)
                                                             : msh::kPayloadBytesPerRow));
                }
            }
        }
        if (off_reason != nullptr)
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_MHC_SIDE_STREAM=0 (%s)\n", weights_->rank(), off_reason);
        mhc_one_node_side_ = !tp_policy_.uses_rdma && mbar::env_tp1_mhc_side() && mhc_side_mode_ != mbar::MhcSideStreamMode::kOff;
        if (mhc_one_node_side_)
            std::fprintf(stderr, "[ds41_tp4] rank=0 DS41_TP1_MHC_SIDE=1 (decode mHC projections beside the attention core%s)\n",
                         mbar::side_stream_ffn(mhc_side_mode_) ? " and the router" : "");
        if (!eff_shard_attn) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_MHC_SHARDED=0 (%s)\n", weights_->rank(),
                         !req_shard_attn ? "off" : !mhc_behind_ar_ ? "off: DS41_MHC_BEHIND_AR=0"
                                         : !tp_policy_.sharded_mhc ? "off: single rank" : "off: three ranks");
        }
    }
    // Snapshot DSpark dispatch-critical controls once at init so StartupAgreement,
    // graph keys, eligibility, and eager dispatch always observe an immutable boot-agreed config.
    {
        const char* m3_env = std::getenv("DS41_DSPARK_MOE_M3_PDL");
        const bool m3_rec = ds41::bool_value_recognised(m3_env);
        if (!m3_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_DSPARK_MOE_M3_PDL='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = %d); DSpark M3 off\n",
                         weights_->rank(), m3_env,
                         ds41::dspark_moe_m3::kDefaultDsparkMoeM3Pdl ? 1 : 0);
        }
        dspark_cfg_ = DsparkDispatchCfg{};
        dspark_cfg_.moe_m3_pdl        = m3_rec && ds41::dspark_moe_m3::parse_dspark_moe_m3_pdl_env(m3_env);
        dspark_cfg_.tp1_fast_moe      = ds41::dspark_moe_m3::env_tp1_dspark_fast_moe();
        dspark_cfg_.mk_l2_keep_mib    = ds41::dspark_p17f::env_mk_l2_keep_mib();
        dspark_cfg_.decode_pdl        = ds41::decode_fused::decode_pdl_env_enabled();
        dspark_cfg_.mtp2_demand_prune = env_dspark_mtp2_demand_prune();
        dspark_cfg_.direct_mr         = ds41::dspark_diet_p20a::env_dspark_direct_mr();
        dspark_cfg_.dense_fp4         = ds41::dspark_diet_p20a::env_dspark_dense_fp4();
        dspark_cfg_.body_opt          = env_dspark_body_opt();
        dspark_cfg_.decode_direct_mr  = comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled();
        dspark_cfg_.fast_p17f         = ds41::dspark_p17f::env_dspark_fast_p17f();
        dspark_cfg_.c16_blk           = dspark_c16_blk_;
        dspark_cfg_.tc_decode_gemv    = env_tc_decode_gemv();
        dspark_cfg_.decode_fused      = env_decode_fused();
        dspark_cfg_.prefill_attn_opt  = env_prefill_attn_opt();
        dspark_cfg_.binv_exact_val    = env_batch_invariant_exact();
        dspark_cfg_.binv_exact        = (dspark_cfg_.binv_exact_val != 0);
        dspark_cfg_.k7_protect_mask   = ds41::predraft_p27d::env_dspark_k7_protect_mask();
    }
    // Snapshot DS41_PREFILL_PAIRED_32K_W1W3 once at init so SMEM setup, StartupAgreement,
    // cluster-agreed scratch admission, and runtime dispatch always agree.
    {
        const char* p32k_env = std::getenv("DS41_PREFILL_PAIRED_32K_W1W3");
        const bool p32k_rec = ds41::bool_value_recognised(p32k_env);
        if (!p32k_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_PREFILL_PAIRED_32K_W1W3='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = %d); paired-32K off\n",
                         weights_->rank(), p32k_env,
                         ds41::paired_32k::kDefaultPaired32k ? 1 : 0);
        }
        paired_32k_enabled_ = p32k_rec && ds41::paired_32k::parse_paired_32k_env(p32k_env);
        const char* ubc1_env = std::getenv("DS41_PREFILL_28B_UNBLOCKED_C1");
        const bool ubc1_rec = ds41::bool_value_recognised(ubc1_env);
        if (!ubc1_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_PREFILL_28B_UNBLOCKED_C1='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = %d); unblocked-C1 off\n",
                         weights_->rank(), ubc1_env,
                         ds41::paired_32k::kDefaultPaired32kUnblockedC1 ? 1 : 0);
        }
        paired_32k_unblocked_c1_ = ubc1_rec && ds41::paired_32k::parse_unblocked_c1_env(ubc1_env);
        const char* p32k_dec_env = std::getenv("DS41_P32K_W2_DECOUPLED_TX");
        const bool p32k_dec_rec = ds41::bool_value_recognised(p32k_dec_env);
        if (!p32k_dec_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_P32K_W2_DECOUPLED_TX='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = 1); paired-32K decoupled TX off\n",
                         weights_->rank(), p32k_dec_env);
        }
        paired_32k_w2_decoupled_tx_allowed_ =
            p32k_dec_rec && ds41::parse_bool_with_default(p32k_dec_env, true);
    }
    // DS41_C1_MOE_PDL_REDASYNC: dedicated s_w2_ stream (matching s_aux_ priority
    // policy under DS41_GRAPH_NODE_PRIO) and per-layer programmatic/join events for
    // C1 decode W1/W3 -> W2 overlap (Shared-W2 preserved on s_aux_).
    // Explicit =1 fails closed on unsupported environments; defaulted ON logs and
    // falls back cleanly to OFF on recoverable capability/resource errors (still
    // verified uniformly across all ranks via StartupAgreement).
    {
        const auto c1_opts = ds41::c1::options();
        wide_sh_enabled_ = env_wide_sh();
        c1_moe_pdl_redasync_ctrl_flags_ = ds41::c1::pack_pdl_redasync_control_flags(
            c1_opts.w1w3,
            c1_opts.w2,
            ds41::decode_moe_lpt::lpt_split_shared_overlap_enabled(),
            wide_sh_enabled_,
            ds41::decode_moe_opt::decode_pdl_enabled(1));
        const char* pdl_ra_env = std::getenv("DS41_C1_MOE_PDL_REDASYNC");
        const bool pdl_ra_rec = ds41::bool_value_recognised(pdl_ra_env);
        if (!pdl_ra_rec) {
            std::fprintf(stderr,
                         "[ds41_tp4] rank=%d WARNING: DS41_C1_MOE_PDL_REDASYNC='%s' not recognised "
                         "(expected 0/1/true/false/yes/no/on/off; unset = %d); PDL red.async off\n",
                         weights_->rank(), pdl_ra_env,
                         ds41::decode_moe_lpt::kDefaultC1MoePdlRedasync ? 1 : 0);
        }
        const bool pdl_ra_want = pdl_ra_rec && ds41::decode_moe_lpt::parse_c1_moe_pdl_redasync(pdl_ra_env);
        const bool pdl_ra_explicit = ds41::env_is_explicitly_set(pdl_ra_env);
        if (pdl_ra_want) {
            auto is_recoverable_pdl_err = [](cudaError_t e) noexcept -> bool {
                return e == cudaErrorInvalidConfiguration ||
                       e == cudaErrorNotSupported ||
                       e == cudaErrorInsufficientDriver ||
                       e == cudaErrorInvalidValue ||
                       e == cudaErrorMemoryAllocation;
            };
            auto cleanup_pdl_ra = [&]() noexcept -> cudaError_t {
                cudaError_t first_err = cudaSuccess;
                auto record = [&](cudaError_t e) noexcept {
                    if (e != cudaSuccess && first_err == cudaSuccess) first_err = e;
                };
                if (s_w2_ != nullptr) {
                    record(cudaStreamDestroy(s_w2_));
                    s_w2_ = nullptr;
                }
                for (int l = 0; l < kNumLayers; ++l) {
                    if (ev_csr_ready_[static_cast<size_t>(l)] != nullptr) {
                        record(cudaEventDestroy(ev_csr_ready_[static_cast<size_t>(l)]));
                        ev_csr_ready_[static_cast<size_t>(l)] = nullptr;
                    }
                    if (ev_w1w3_pdl_[static_cast<size_t>(l)] != nullptr) {
                        record(cudaEventDestroy(ev_w1w3_pdl_[static_cast<size_t>(l)]));
                        ev_w1w3_pdl_[static_cast<size_t>(l)] = nullptr;
                    }
                    if (ev_w2_done_[static_cast<size_t>(l)] != nullptr) {
                        record(cudaEventDestroy(ev_w2_done_[static_cast<size_t>(l)]));
                        ev_w2_done_[static_cast<size_t>(l)] = nullptr;
                    }
                }
                c1_moe_pdl_redasync_ = false;
                c1_moe_pdl_redasync_fatal_ = false;
                return first_err;
            };
#if CUDART_VERSION >= 12030
            const char* fail_what = nullptr;
            cudaError_t fail_err = cudaSuccess;
            // A width without these kernels never reaches them, so prepare the ones of width 576 as before.
            const int redasync_width = ds41::moe_w2::c1_width(inter_rank) ? inter_rank : kMoeInterPerRank;
            fail_err = cudaStreamCreateWithFlags(&s_w2_, cudaStreamNonBlocking);
            if (fail_err != cudaSuccess) {
                fail_what = "cudaStreamCreateWithFlags s_w2";
            }
            for (int l = 0; l < kNumLayers && fail_err == cudaSuccess; ++l) {
                fail_err = cudaEventCreateWithFlags(&ev_csr_ready_[static_cast<size_t>(l)], cudaEventDisableTiming);
                if (fail_err != cudaSuccess) { fail_what = "cudaEventCreateWithFlags ev_csr_ready"; break; }
                fail_err = cudaEventCreateWithFlags(&ev_w1w3_pdl_[static_cast<size_t>(l)], cudaEventDisableTiming);
                if (fail_err != cudaSuccess) { fail_what = "cudaEventCreateWithFlags ev_w1w3_pdl"; break; }
                fail_err = cudaEventCreateWithFlags(&ev_w2_done_[static_cast<size_t>(l)], cudaEventDisableTiming);
                if (fail_err != cudaSuccess) { fail_what = "cudaEventCreateWithFlags ev_w2_done"; break; }
            }
            if (fail_err == cudaSuccess) {
                fail_err = ds41::decode_moe_lpt::prepare_c1_pdl_redasync_kernels(
                    ds41::wormhole::c1_rdma_stripe_env(), redasync_width);
                if (fail_err != cudaSuccess) {
                    fail_what = "prepare_c1_pdl_redasync_kernels";
                }
            }
            // The same kernels serve 9..32 rows (redasync) and 33..64 rows (redasync64). A capture cannot prepare them.
            if (fail_err == cudaSuccess && (c1_opts.redasync || c1_opts.redasync64)) {
                fail_err = ds41::decode_moe_lpt::prepare_m32_redasync_kernels(redasync_width);
                if (fail_err != cudaSuccess) {
                    fail_what = "prepare_m32_redasync_kernels";
                }
            }
            if (fail_err == cudaSuccess && (c1_opts.redasync || c1_opts.redasync64) && c1_opts.redasync_fast_m8 != 0u) {
                const cudaError_t fm8_err = ds41::decode_moe_lpt::prepare_m32_redasync_fast_m8_kernels(
                    redasync_width, c1_opts.redasync_fast_m8);
                if (fm8_err == cudaErrorInvalidConfiguration) {
                    (void)cudaGetLastError();
                    std::fprintf(stderr,
                        "[ds41_tp4] rank=%d DS41_MOE_REDASYNC_FAST_M8: fallback to 0 (< 3 CTAs/SM); keeping RedAsync active\n",
                        weights_->rank());
                } else if (fm8_err != cudaSuccess) {
                    fail_err = fm8_err;
                    fail_what = "prepare_m32_redasync_fast_m8_kernels";
                }
            }
            if (fail_err != cudaSuccess) {
                if (pdl_ra_explicit || !is_recoverable_pdl_err(fail_err)) {
                    (void)check_cuda(fail_err, fail_what ? fail_what : "c1_moe_pdl_redasync init", err_out);
                    destroy();
                    return false;
                }
                // Clear sticky recoverable error before cleanup and verify cleanup succeeds cleanly.
                (void)cudaGetLastError();
                const cudaError_t clean_err = cleanup_pdl_ra();
                if (clean_err != cudaSuccess) {
                    (void)check_cuda(clean_err, "c1_moe_pdl_redasync fallback cleanup", err_out);
                    destroy();
                    return false;
                }
                (void)cudaGetLastError();
                if (weights_->rank() == 0 || fail_err != cudaErrorInvalidConfiguration) {
                    std::fprintf(stderr,
                        "[ds41_tp4] rank=%d DS41_C1_MOE_PDL_REDASYNC=0 (defaulted off: %s failed: %s)\n",
                        weights_->rank(), fail_what ? fail_what : "init", cudaGetErrorString(fail_err));
                }
            } else {
                c1_moe_pdl_redasync_ = true;
                c1_moe_pdl_redasync_fatal_ = false;
                std::fprintf(stderr,
                    "[ds41_tp4] rank=%d DS41_C1_MOE_PDL_REDASYNC=1 (mid-K2 PDL + red.async C1 W1/W3 -> W2 overlap on s_w2_ prio=0, Shared-W2 on s_aux_)\n",
                    weights_->rank());
            }
#else
            if (pdl_ra_explicit) {
                if (err_out) *err_out = "DS41_C1_MOE_PDL_REDASYNC=1 requires CUDA >= 12.3 (cudaLaunchAttributeProgrammaticEvent)";
                destroy();
                return false;
            }
            (void)cleanup_pdl_ra();
            if (weights_->rank() == 0) {
                std::fprintf(stderr,
                    "[ds41_tp4] rank=0 DS41_C1_MOE_PDL_REDASYNC=0 (defaulted off: requires CUDA >= 12.3)\n");
            }
#endif
        }
    }
    // DS41_C1_RDMA_STRIPE (default 0). Without RedAsync, or on another transport, the rows would
    // silently take slower kernels or the old AllReduce, so an A/B run would measure something else.
    const char* stripe_env = std::getenv("DS41_C1_RDMA_STRIPE");
    if (!ds41::bool_value_recognised(stripe_env)) {
        if (err_out) *err_out = "DS41_C1_RDMA_STRIPE: expected 0/1/true/false/yes/no/on/off";
        destroy();
        return false;
    }
    if (ds41::wormhole::c1_rdma_stripe_env() && tp_policy_.wormhole) {
        const uint32_t all_ctrl = ds41::c1::pack_pdl_redasync_control_flags(true, true, true, true, true);
        if (!c1_moe_pdl_redasync_ || c1_moe_pdl_redasync_ctrl_flags_ != all_ctrl) {
            if (err_out) *err_out = "DS41_C1_RDMA_STRIPE=1 needs DS41_C1_MOE_PDL_REDASYNC=1 with its C1 kernels "
                                    "(DS41_C1_W1W3, DS41_C1_W2, DS41_WIDE_SH, DS41_LPT_SPLIT_SHARED_OVERLAP, decode PDL)";
            destroy();
            return false;
        }
        if (!comm_.lpt_wormhole_2wave_enabled || !comm_.wormhole_high_m_rsag_enabled) {
            if (err_out) *err_out = "DS41_C1_RDMA_STRIPE=1 needs the Direct-MR ring with DS41_WORMHOLE_ROCE=1 on every rank";
            destroy();
            return false;
        }
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_C1_RDMA_STRIPE=1 (routed-MoE AllReduce at %d..%d rows: "
                     "%u columns RS+AG during W2, %u columns in one FP32 hop)\n", weights_->rank(),
                     ds41::wormhole::kC1StripeMinM, ds41::wormhole::kC1StripeMaxM,
                     ds41::comm::kRingWormhole2WaveStripeW0Cols,
                     ds41::comm::kRingWormholeHiddenSize - ds41::comm::kRingWormhole2WaveStripeW0Cols);
    }
    // DS41_L2PF_WINDOWS (default 31; 0 = off): print the effective mask, whether the
    // wait-kernel prefetch is really armed (env AND the cluster installed the hint hook, i.e.
    // DS41_RING_WAIT_L2PF with the direct ring), and the attention-core budget after the clamp.
    {
        const char* l2pf_env = std::getenv("DS41_L2PF_WINDOWS");
        const unsigned m = ds41::l2pf_windows::mask();
        const bool ring_pf = env_ring_wait_l2pf() && static_cast<bool>(comm_.set_next_l2_prefetch);
        const size_t cap_env = ds41::p20bd::env_attn_l2pf_cap_bytes(tp_policy_.long_core_l2pf);
        const int ctas = ds41::p20bd::env_attn_l2pf_ctas(tp_policy_.long_core_l2pf);
        const uint32_t pace = ds41::p20bd::env_attn_l2pf_pace_ns();
        const size_t cap = ds41::p20bd::clamp_attn_l2pf_cap_bytes(cap_env, ctas, pace);
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L2PF_WINDOWS=%u (W2 ag_wqb=%d W4 gate=%d W3 evict_normal=%d "
                     "W1 qkv=%d W1 post=%d; ring wait L2PF %s; attn-core L2PF %s %.2f MiB %d CTA %u ns max_m %d)%s%s\n",
                     weights_->rank(), m,
                     (m & ds41::l2pf_windows::kAgWqb) ? 1 : 0, (m & ds41::l2pf_windows::kAttnArGate) ? 1 : 0,
                     (m & ds41::l2pf_windows::kW3EvictNormal) ? 1 : 0, (m & ds41::l2pf_windows::kW1Qkv) ? 1 : 0,
                     ((m & ds41::l2pf_windows::kW1Post) && comm_.set_next_l2_post) ? 1 : 0,
                     ring_pf ? "on" : (env_ring_wait_l2pf() ? "OFF: no direct ring, bits 1/2/8/16 inactive"
                                                            : "OFF: DS41_RING_WAIT_L2PF=0, bits 1/2/8/16 inactive"),
                     ds41::p20bd::env_attn_window_l2pf() ? "on" : "off",
                     static_cast<double>(cap) / (1024.0 * 1024.0), ctas, pace,
                     ds41::p20bd::env_attn_l2pf_max_m(),
                     ds41::l2pf_windows::recognised(l2pf_env) ? "" : " WARNING: DS41_L2PF_WINDOWS value not recognised, off",
                     cap != cap_env ? " WARNING: DS41_ATTN_L2PF_MB clamped to the 48 us window budget" : "");
        // DS41_L2PF_W1_WQB_TAIL (default 1): silent when off, unless the value is malformed.
        const char* tail_env = std::getenv("DS41_L2PF_W1_WQB_TAIL");
        if (!ds41::bool_value_recognised(tail_env)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_L2PF_W1_WQB_TAIL must be 0 or 1, off\n", weights_->rank());
        } else if (ds41::l2pf_windows::w1_tail_enabled()) {
            const bool on = ring_pf && comm_.set_next_l2_prefetch_third &&
                            ds41::l2pf_windows::w1_tail(ds41::l2pf_windows::kW1TailMaxM);
            const int min_m = ds41::l2pf_windows::w1_tail_min_m();
            if (!on) {
                std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L2PF_W1_WQB_TAIL=1: INACTIVE, needs the ring wait L2PF and "
                             "DS41_L2PF_WINDOWS bits 1 and 8\n", weights_->rank());
            } else {
                std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_L2PF_W1_WQB_TAIL=1: MoE AllReduce wait at %d..%d rows also "
                             "prefetches the last 6 MiB of wq_b%s, the L1 Engram shard and the LM head\n", weights_->rank(),
                             min_m, ds41::l2pf_windows::kW1TailMaxM,
                             ds41::l2pf_windows::w1_tail_first(weights_->world_size()) ? " (first)" : "");
            }
            if (!ds41::l2pf_windows::w1_tail_min_m_recognised(std::getenv("DS41_L2PF_W1_TAIL_MIN_M")))
                std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_L2PF_W1_TAIL_MIN_M must be 1..8, using %d\n",
                             weights_->rank(), min_m);
            if (on && ds41::wormhole::c1_rdma_stripe_env())
                std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_C1_RDMA_STRIPE=1 takes the same AllReduce and "
                             "ignores the third span (no wq_b tail)\n", weights_->rank());
        }
        // DS41_GAP_L2PF: silent when off.
        if (gap_l2pf_ != 0u) {
            using namespace ds41::l2pf_windows;
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_GAP_L2PF=%u: behind the experts %d, behind the attention %d, up to %d rows\n",
                         weights_->rank(), gap_l2pf_, (gap_l2pf_ & kGapExperts) ? 1 : 0, (gap_l2pf_ & kGapAttn) ? 1 : 0, kGapMaxM);
        }
        // DS41_TP3_WQB_FULL_L2PF (default 1): three ranks only, silent with four.
        if (ds41::l2pf_windows::wqb_full_on(true, weights_->world_size(), ds41::l2pf_windows::kWqbFullMinM)) {
            using namespace ds41::l2pf_windows;
            const char* full_env = std::getenv("DS41_TP3_WQB_FULL_L2PF");
            const bool want = wqb_full_enabled();
            const bool on = want && ring_pf && comm_.set_next_l2_prefetch_third && comm_.decode_direct_mr_enabled;
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_TP3_WQB_FULL_L2PF=%d: whole wq_b slice in L2 at %d..%d rows %s%s\n",
                         weights_->rank(), want ? 1 : 0, kWqbFullMinM, kWqbFullMaxM,
                         on ? "on" : (want ? "INACTIVE, needs the ring wait L2PF and Direct-MR decode" : "off"),
                         ds41::bool_value_recognised(full_env) ? "" : " WARNING: value must be 0 or 1");
        }
        // DS41_DSPARK_WAIT_L2PF (default 1 with three ranks, 0 with four): silent when off by default.
        const char* dspark_env = std::getenv("DS41_DSPARK_WAIT_L2PF");
        if (!ds41::bool_value_recognised(dspark_env)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: DS41_DSPARK_WAIT_L2PF must be 0 or 1, off\n", weights_->rank());
        } else if (dspark_wait_l2pf_ || ds41::env_is_explicitly_set(dspark_env)) {
            const bool fused = comm_.allreduce_f32_dspark_fused_mhc && dspark_cfg_.body_opt && dspark_cfg_.fast_p17f;
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DSPARK_WAIT_L2PF=%d: DSpark AllReduce waits up to %d rows prefetch %zu MiB %s\n",
                         weights_->rank(), dspark_wait_l2pf_ ? 1 : 0, ds41::dspark_wait_l2pf::kMaxM,
                         ds41::dspark_wait_l2pf::kCapBytes >> 20,
                         !dspark_wait_l2pf_ ? "off" : (ring_pf && fused ? "on" : "INACTIVE, needs the ring wait L2PF and the fused DSpark AllReduce"));
        }
    }
    // Both silent while they are off, and neither changes an output bit.
    if (const int mode = ds41::prefill_cqsp64::env_prefill_fa_fast_start()) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_FA_FAST_START=%d: layers 0-%d%s\n", weights_->rank(), mode,
                     mode == 1 ? 1 : 19, mode == 3 ? ", one query per CTA in layers 2-19" : "");
    }
    const char* search = std::getenv("DS41_KV_SEARCH_ASIDE");
    kv_search_mode_ = ds41::longctx::kv_search_mode(search, weights_->world_size());
    if (!ds41::decode_fused::decode_pdl_env_enabled()) kv_search_mode_ &= ~ds41::kv_search::kBack;
    if (search || kv_search_mode_ != 0u) // silent when off by default
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_KV_SEARCH_ASIDE=%u%s\n", weights_->rank(), static_cast<unsigned>(kv_search_mode_), search ? "" : " (default)");
    {
        const auto& ef = ds41::decode_evict_first::snapshot();
        if (ef.mask != 0u || !ef.known) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DECODE_EVICT_FIRST=%u: wo_b=%d router+W2=%d at %d-%d rows, wo_b=%d below%s\n",
                         weights_->rank(), ef.mask, (ef.mask & ds41::decode_evict_first::kAttention) ? 1 : 0,
                         (ef.mask & ds41::decode_evict_first::kMoe) ? 1 : 0, ds41::decode_evict_first::kMinRows,
                         ds41::decode_evict_first::kMaxRows, (ef.mask & ds41::decode_evict_first::kSmallWoB) ? 1 : 0,
                         ef.known ? "" : " WARNING: value not recognised, off");
        }
    }
    // DS41_ROUTER_SHARED_M32_PDL (default 0): silent while it is off, changes no output bit.
    {
        namespace m32 = ds41::m32_fast;
        const auto& rp = m32::router_pdl_snapshot();
        if (rp.mask != 0u || !rp.known) {
            const auto bit = [&](unsigned b) { return (rp.mask & b) ? 1 : 0; };
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_ROUTER_SHARED_M32_PDL=%u: grid=%d topk_csr=%d epilogue=%d at %d-%d rows%s%s\n",
                         weights_->rank(), rp.mask, bit(m32::kRouterGridPdl), bit(m32::kRouterCsrPdl), bit(m32::kRouterPreStart),
                         m32::kPdlMinM, m32::kMaxM, rp.known ? "" : " WARNING: value not recognised, off",
                         rp.mask != 0u && !ds41::decode_fused::decode_pdl_env_enabled() ? " WARNING: DS41_DECODE_PDL=0, inactive" : "");
        }
    }
    // DS41_MOE_REDASYNC_FAST_M8 (default 3 since v0.18.0): changes no output bit.
    {
        namespace m32 = ds41::m32_fast;
        const auto& fm8 = m32::moe_redasync_fast_m8_snapshot();
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_MOE_REDASYNC_FAST_M8=%u: w1w3=%d w2=%d at %d-%d rows%s%s\n",
                     weights_->rank(), fm8.mask,
                     (fm8.mask & m32::kFastM8W1W3) ? 1 : 0,
                     (fm8.mask & m32::kFastM8W2) ? 1 : 0,
                     m32::kMinM, m32::kMaxM64,
                     fm8.known ? "" : " WARNING: value not recognised, off",
                     fm8.mask != 0u && !(c1_moe_pdl_redasync_ && ds41::decode_moe_opt::decode_pdl_env_default())
                         ? " WARNING: needs DS41_C1_MOE_PDL_REDASYNC and DS41_DECODE_PDL, inactive" : "");
    }
    // DS41_DECODE_M32_FAST (default 14): decode fast paths for 9..32 rows.
    {
        using namespace ds41::m32_fast;
        const unsigned m = mask() & kAll;
        const auto bit = [m](unsigned b) { return (m & b) ? 1 : 0; };
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DECODE_M32_FAST=%u (moe_tile8=%d dense_wide=%d attn_pdl=%d "
                     "moe_redasync=%d)%s%s\n",
                     weights_->rank(), m, bit(kMoeTile8), bit(kDenseWide), bit(kAttnPdl), bit(kMoeRedAsync),
                     recognised(std::getenv("DS41_DECODE_M32_FAST"))
                         ? "" : " WARNING: DS41_DECODE_M32_FAST value not recognised, off",
                     bit(kMoeRedAsync) && !(c1_moe_pdl_redasync_ && ds41::decode_moe_opt::decode_pdl_env_default())
                         ? " WARNING: moe_redasync needs DS41_C1_MOE_PDL_REDASYNC and DS41_DECODE_PDL, inactive" : "");
        // DS41_DECODE_M64_FAST (default 14): the same for 33..64 rows.
        const char* const env64 = std::getenv("DS41_DECODE_M64_FAST");
        const unsigned m64 = mask() >> kM64Shift;
        if (m64 != 0u || !recognised64(env64)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DECODE_M64_FAST=%u (dense_wide=%d attn_pdl=%d "
                         "moe_two_wave=%d)%s%s\n",
                         weights_->rank(), m64, (m64 & kDenseWide) ? 1 : 0, (m64 & kAttnPdl) ? 1 : 0,
                         (m64 & kMoeRedAsync) ? 1 : 0,
                         recognised64(env64) ? "" : " WARNING: DS41_DECODE_M64_FAST value not recognised, off",
                         (m64 & kMoeRedAsync) && !(comm_.lpt_wormhole_2wave_enabled && comm_.wormhole_high_m_rsag_enabled &&
                                                  ds41::decode_moe_lpt::lpt_wormhole_w0_cols(kMinM64) > 0 &&
                                                  ds41::decode_moe_lpt::decode_moe_lpt_env_default())
                             ? " WARNING: moe_two_wave needs DS41_DECODE_MOE_LPT, DS41_LPT_WORMHOLE and the two-wave ring, "
                               "inactive" : "");
        }
    }
    {
        // DS41_DECODE_M192_FAST (default 94): 65..192 rows. Silent while it is off.
        namespace m192 = ds41::m192_fast;
        const unsigned m = decode_m192_mask_;
        const bool known = m192::snapshot().known;
        const auto bit = [m](unsigned b) { return (m & b) ? 1 : 0; };
        if (m != 0u || !known) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DECODE_M192_FAST=%u (qkv=%d engram_wkv=%d shared_side=%d router=%d "
                         "one_w1w3=%d head_parts=%d cost_knots=%d)%s%s%s%s\n",
                         weights_->rank(), m, bit(m192::kQkv), bit(m192::kEngramWkv), bit(m192::kSharedSide),
                         bit(m192::kRouter), bit(m192::kOneW1W3), bit(m192::kHeadParts), bit(m192::kCostKnots),
                         known ? "" : " WARNING: value not recognised, off",
                         (m & m192::kKernels) && env_batch_invariant_exact() <= 0
                             ? " WARNING: bits 2 to 32 need DS41_BATCH_INVARIANT_EXACT=1, inactive" : "",
                         (m & m192::kHeadParts) && !(lmhead_g16_enabled_ && lm_head_caps().g16_parts_max > 0)
                             ? " WARNING: head_parts needs DS41_LMHEAD_G16=1 with 64 rows, inactive" : "",
                         (m & m192::kOneW1W3)
                             ? " WARNING: one_w1w3 (bit 32) is slower from 160 rows on, for comparisons only" : "");
        }
    }
    // DS41_FORCE_PREFILL_FAST (default 15, with sp256 on three ranks): scheduling of the small prefill class, BINV=1 only.
    {
        using namespace ds41::force_prefill_fast;
        const unsigned m = mask();
        const auto bit = [m](unsigned b) { return (m & b) ? 1 : 0; };
        const bool binv = env_batch_invariant_exact() > 0;
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_FORCE_PREFILL_FAST=%u (indexer=%d moe=%d mhc=%d sp256=%d) "
                     "sp_min_rows=%d%s%s\n",
                     weights_->rank(), m, bit(kIndexer), bit(kMoe), bit(kMhc), sp256_on(W) ? 1 : 0,
                     static_cast<int>(ds41::prefix_resume::sp_min_rows_from_env(binv, W)),
                     recognised(std::getenv("DS41_FORCE_PREFILL_FAST"))
                         ? "" : " WARNING: DS41_FORCE_PREFILL_FAST value not recognised, off",
                     m != 0u && !binv ? " WARNING: needs DS41_BATCH_INVARIANT_EXACT=1, inactive" : "");
    }
    if (!init_early_work(err_out) || !init_tp3_router_rank2(err_out) || !init_tp3_moe_2wave(err_out)) {
        destroy();
        return false;
    }
    if (!mhc_onthefly_fp32_ && (H & 63) == 0) {
        const size_t hilo_bytes = static_cast<size_t>(24) * 4 * H * 3 * sizeof(__nv_bfloat16);
        for (int L = cfg_.start_layer; L < cfg_.end_layer && L < kNumLayers; ++L) {
            const LayerWeights& lw = weights_->layer(L);
            if (lw.hc_attn_fn.valid() && lw.hc_attn_fn.dtype == ds41::pack::DTYPE_F32) {
                if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_hc_attn_hilo_[L]), hilo_bytes),
                                "d_hc_attn_hilo", err_out)) {
                    destroy();
                    return false;
                }
                rt_split_pack_hc_fn_f32_kernel<<<dim3(H / 64, 4), 192, 0, stream_>>>(
                    static_cast<const float*>(lw.hc_attn_fn.data), d_hc_attn_hilo_[L], H);
            }
            if (lw.hc_ffn_fn.valid() && lw.hc_ffn_fn.dtype == ds41::pack::DTYPE_F32) {
                if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_hc_ffn_hilo_[L]), hilo_bytes),
                                "d_hc_ffn_hilo", err_out)) {
                    destroy();
                    return false;
                }
                rt_split_pack_hc_fn_f32_kernel<<<dim3(H / 64, 4), 192, 0, stream_>>>(
                    static_cast<const float*>(lw.hc_ffn_fn.data), d_hc_ffn_hilo_[L], H);
            }
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "sync hc_fn_hilo pack", err_out)) {
            destroy();
            return false;
        }
    } else if (mhc_onthefly_fp32_ && H == kHiddenSize && ds41::prefill_p21b::env_prefill_mhc_p21b()) {
        // Single reusable 2.81 MiB L2-hot scratch buffer for once-per-layer hc_fn pre-split
        // (eliminates 256x redundant per-tile FP32->3xBF16 splits across A+B without 236 MiB VRAM overhead!).
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_hc_fn_hilo_scratch_),
                                   ds41::prefill_p21b::kHcFnHiloScratchBytes),
                        "d_hc_fn_hilo_scratch", err_out)) {
            destroy();
            return false;
        }
    }

    // Opt-in extended dynamic SMEM for CQSP-v2 (49 KiB -> 2 CTAs/SM!), Indexer Q8/Q4/Q1, A4 W1+W3, C4 W2
    (void)cudaFuncSetAttribute(rt_csa2_swa_flash_attn_cqsp_v2_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(rt_csa2_swa_flash_attn_cqsp_v2_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(rt_csa2_swa_flash_attn_cqsp_v2_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 50176);
    (void)cudaFuncSetAttribute(ds41::prefill_attn_opt::rt_prefill_csa2_flash_attn_opt_kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(ds41::prefill_attn_opt::kPrefillFlashOptSmemBytes));
    (void)ds41::prefill_p15k::init_p15k_kernel_attributes();
    ds41::prefill_tma::init_prefill_tma_kernel_attributes();
    {
        namespace dense_p = ds41::prefill_dense_p;
        const std::string line = dense_p::startup_line(std::getenv("DS41_PREFILL_DENSE_PERSIST"),
                                                       std::getenv("DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS"), sm_count_, W);
        if (!line.empty()) std::fprintf(stderr, "[ds41_tp4] %s\n", line.c_str());
        if (dense_p::env_stages(W) != 0 && !d_pp_dense_ctr_) {
            dense_p::init_kernel_attributes();
            // The two flash attention kernels of a whole chunk, loaded now instead of in the first long prompt.
            if (dense_p::whole_chunks(W) && (dense_p::env_stages(W) & dense_p::kWqb) != 0 &&
                (!check_cuda(ds41::prefill_p15k::init_p15k_rope_q_kernel_attributes(), "p15k rope_q attributes", err_out) ||
                 !check_cuda(ds41::prefill_cqsp64::init_cqsp64_rope_q_kernel_attributes(), "cqsp64 rope_q attributes", err_out))) {
                return false;
            }
            if (!check_cuda(cudaMalloc(&d_pp_dense_ctr_, dense_p::kCounterBytes), "d_pp_dense_ctr", err_out) ||
                !check_cuda(cudaMemset(d_pp_dense_ctr_, 0, dense_p::kCounterBytes), "d_pp_dense_ctr zero", err_out)) {
                return false;
            }
        }
    }
    ds41::prefill_moe_tma::init_prefill_moe_tma_kernel_attributes();
    p24d_smem_ok_ = ds41::prefill_w1w3_p24d::init_prefill_w1w3_p24d_kernel_attributes();
    w1w3_pipe_ready_ = false;
    if (ds41::prefill_w1w3_p24d::env_w1w3_pipe()) {
        const cudaError_t st = ds41::prefill_w1w3_p24d::init_prefill_w1w3_pipe_kernel_attributes(inter_rank);
        w1w3_pipe_ready_ = st == cudaSuccess;
        if (st == cudaErrorInvalidValue || st == cudaErrorInvalidConfiguration || st == cudaErrorNotSupported ||
            st == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError(); // handled here: P24D takes over
            std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_W1W3_PIPE=1: not active, %s\n", weights_->rank(), cudaGetErrorString(st));
        } else if (!check_cuda(st, "configure W1/W3 pipe kernel", err_out)) {
            destroy();
            return false;
        }
    }
    w1w3_pipe_single_ = w1w3_pipe_ready_ && ds41::prefill_w1w3_p24d::env_w1w3_pipe_single();
    if (ds41::prefill_w1w3_p24d::env_w1w3_pipe_single()) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_W1W3_PIPE_SINGLE=1: %s\n", weights_->rank(),
                     w1w3_pipe_single_ ? "on" : "not active, needs DS41_PREFILL_W1W3_PIPE=1 and its kernel");
    }
    if (weights_->world_size() == 3) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d world_size=3 (TP3) keeps these off, whatever the lines above say: %s%s\n",
                     weights_->rank(), ds41::tp::features_off(tp_policy_).c_str(),
                     sharded_max_m_ > 0 ? "" : ", sharded QKV/Engram/DSpark projections (they need the GPU ring)");
    }
    if (ds41::w2_group::env_switch(tp_policy_.w2_groups) && !ds41::w2_group::world_ok(weights_->world_size()) &&
        !ds41::w2_group::pair_world_ok(weights_->world_size())) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_W2_GROUP=1: ignored, it is for two and four ranks\n", weights_->rank());
    }
    if (ds41::cyclic4_ced::env_tp3_cyclic3_ced()) {
        // The ranks compare ced_cyclic4_on() at startup, so one that decides differently stops the start.
        std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: %s\n", weights_->rank(), ds41::cyclic4_ced::kTp3Cyclic3Env,
                     !ds41::tp3_rank2::applies(weights_->world_size()) ? "ignored, it is for three ranks"
                     : ced_cyclic4_on() ? "on, L20-L35 of a trimmed prompt run on cyclic rows"
                                        : "off, needs DS41_PREFILL_CHUNK of 2544 or more");
    }
    (void)cudaFuncSetAttribute(rt_csa2_indexer_tc_kernel,             cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
    (void)cudaFuncSetAttribute(rt_csa2_indexer_q4_tc_kernel,          cudaFuncAttributeMaxDynamicSharedMemorySize, 49664);
    {
        const cudaError_t q8_st = cudaFuncSetAttribute(
            rt_csa2_indexer_q8_tc_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kIndexerQ8DynSmemBytes));
        idx_q8_smem_ok_ = (q8_st == cudaSuccess);
        if (!idx_q8_smem_ok_) (void)cudaGetLastError();
    }
    (void)cudaFuncSetAttribute(rt_moe_prefill_w1w3_a4_kernel<64>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
    (void)cudaFuncSetAttribute(rt_moe_prefill_w1w3_a4_kernel<128>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 57344);
    (void)cudaFuncSetAttribute(rt_moe_prefill_w2_c4_ticket_kernel<64>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 32768);
    (void)cudaFuncSetAttribute(rt_moe_prefill_w2_c4_ticket_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_moe_prefill_w2_c4_k128_kernel<64>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_moe_prefill_w2_c4_k128_kernel<128>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<64>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 40960);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 57344);
    p16a_work_cap_ = 4096 * std::max(6, inter_rank / 96);
    p32k_inter_rank_ = inter_rank;
    p32k_shared_inter_max_ = enc_shared_inter_max;
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<64, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w1w3_p16a_dyn_smem_bytes<64>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_p16a_kernel<128, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w1w3_p16a_dyn_smem_bytes<128>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<64, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<64, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_c4_opt_kernel<128, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<64, true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, true>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<64, false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p13e_kernel<128, false>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, false>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, true>,      cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, false, 1>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, true, 1>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 1>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(ds41::ced_w2_p18b::rt_ced_w2_dense_slot_p18b_kernel<128, 256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, false, 2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<64, false, true, true, 2>,   cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, false, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, true, true, 2>,  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (ds41::prefill_dual_mb::p24a_enabled() &&
        (!check_cuda(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<true, false, true, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "dual P24A N256", err_out) ||
         !check_cuda(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, false, true, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "dual P24A N256", err_out) ||
         !check_cuda(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<true, false, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "dual P24A", err_out) ||
         !check_cuda(cudaFuncSetAttribute(rt_prefill_moe_w2_p24a_kernel<false, false, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "dual P24A", err_out))) {
        destroy();
        return false;
    }
    // Paired-32K always runs production Split W2; Dual-MB W2 is unsafe inside Paired-32K.
    // Register checked 64 KiB dynamic SMEM for staged P16B W2 fallback used by paired-32K.
    p32k_w2_smem_ready_ = false;
    if (paired_32k_enabled_) {
        const bool smem_ok =
            (cudaFuncSetAttribute(rt_prefill_moe_w2_p16b_kernel<128, false, false, false>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) == cudaSuccess);
        if (!smem_ok) (void)cudaGetLastError();
        p32k_w2_smem_ready_ = smem_ok;
    }
    if ((ds41::prefill_dual_mb::enabled() || ds41::prefill_p16b::env_h16_unified_w2()) &&
        !check_cuda(cudaFuncSetAttribute(rt_dual_mb_w2_pairs, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         ds41::prefill_dual_mb::kSmem), "dual W2 shared memory", err_out)) {
        destroy();
        return false;
    }
    if (comm_.w2_direct_mr_cdfp16_enabled && ds41::prefill_p24a::env_w2_p24a_enabled()) {
        auto setup = [&](auto compressed, auto discard) {
            using Tx = ds41::prefill_p16l::cuda::BandTx<decltype(compressed)::value>;
            return check_cuda(cudaFuncSetAttribute(
                rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, false, false, false, Tx>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "CDFP16 P24A", err_out);
        };
        if (!setup(std::true_type{}, std::true_type{}) || !setup(std::true_type{}, std::false_type{}) ||
            !setup(std::false_type{}, std::true_type{}) || !setup(std::false_type{}, std::false_type{})) {
            destroy();
            return false;
        }
    }
    if (env_flag_with_alias("DS41_PP_P41H_W2_FRESH", nullptr, false)) {
        auto setup = [&](auto discard, auto fused) {
            return ds41::prefill_moe::with_tile_width(inter_rank, [&](auto w) {
                return check_cuda(cudaFuncSetAttribute(
                    rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                 false, false, P24aRawTx, true, false, false, decltype(w)::value>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "P41H W2 shared memory", err_out);
            });
        };
        if (!setup(std::false_type{}, std::false_type{}) || !setup(std::false_type{}, std::true_type{}) ||
            !setup(std::true_type{}, std::false_type{}) || !setup(std::true_type{}, std::true_type{})) {
            destroy();
            return false;
        }
    }
    if (ds41::prefill_p24a::env_w2_one_fence()) {
        auto setup = [&](auto discard, auto fused) {
            return ds41::prefill_moe::with_tile_width(inter_rank, [&](auto w) {
                return check_cuda(cudaFuncSetAttribute(
                    rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                 false, false, P24aRawTx, false, true, false, decltype(w)::value>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536), "W2 one-fence shared memory", err_out);
            });
        };
        if (!setup(std::false_type{}, std::false_type{}) || !setup(std::false_type{}, std::true_type{}) ||
            !setup(std::true_type{}, std::false_type{}) || !setup(std::true_type{}, std::true_type{})) {
            destroy();
            return false;
        }
    }
    p24a_smem_ok_ = false;
    ds41::prefill_moe::with_tile_width(inter_rank, [&](auto w) {
        bool ok = true;
        auto setup = [&](auto discard, auto fused, auto tx) {
            if (cudaFuncSetAttribute(
                    rt_prefill_moe_w2_p24a_kernel<decltype(discard)::value, decltype(fused)::value,
                                                 false, false, decltype(tx), false, false, false, decltype(w)::value>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize, 65536) != cudaSuccess) {
                (void)cudaGetLastError();
                ok = false;
            }
        };
        auto setup_all = [&](auto tx) {
            setup(std::false_type{}, std::false_type{}, tx);
            setup(std::true_type{},  std::false_type{}, tx);
            setup(std::false_type{}, std::true_type{}, tx);
            setup(std::true_type{},  std::true_type{}, tx);
        };
        setup_all(P24aRawTx{});
        if constexpr (ds41::prefill_moe::tile_world(decltype(w)::value) == 3) {
            if (ced_cyclic4_on()) setup_all(P24aCyclic3Tx{}); // DS41_TP3_CYCLIC3_CED
        }
        p24a_smem_ok_ = ok;
    });
    (void)cudaFuncSetAttribute(rt_prefill_moe_w1w3_p15l_ldmat_kernel<96, 192, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w1w3_p15l_smem_bytes<96, 192, false>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, true, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w2_p15l_smem_bytes<64, 256, false>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, true, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w2_p15l_smem_bytes<128, 256, false>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p15l_ldmat_kernel<64, 256, false, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w2_p15l_smem_bytes<64, 256, false>());
    (void)cudaFuncSetAttribute(rt_prefill_moe_w2_p15l_ldmat_kernel<128, 256, false, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               ds41_w2_p15l_smem_bytes<128, 256, false>());
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            l2_persist_max_bytes_    = (prop.persistingL2CacheMaxSize > 0) ? static_cast<size_t>(prop.persistingL2CacheMaxSize) : 0u;
            l2_policy_max_win_bytes_ = (prop.accessPolicyMaxWindowSize > 0) ? static_cast<size_t>(prop.accessPolicyMaxWindowSize) : 0u;
        } else {
            l2_persist_max_bytes_    = 0u;
            l2_policy_max_win_bytes_ = 0u;
        }
        l2_persist_cur_bytes_ = 0u;
    }
    (void)cudaFuncSetAttribute(rt_mhc_post_update_next_fused_mhc64_kernel<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kMhc64DynSmemBytes);
    (void)cudaFuncSetAttribute(rt_mhc_post_update_next_fused_mhc64_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kMhc64DynSmemBytes);
    (void)cudaFuncSetAttribute(rt_mhc_post_update_next_fused_mhc64_kernel<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, kMhc64DynSmemBytes);
    (void)cudaFuncSetAttribute(rt_mhc_post_update_next_fused_mhc64_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kMhc64DynSmemBytes);
    ds41::longctx::init_longctx_kernel_attributes();
    ds41::longctx::init_longctx_mxf4_attributes();
    (void)ds41::csa2_prune::init_csa2_prefill_prune_attributes();
    (void)ds41::prefill_cqsp64::init_cqsp64_kernel_attributes();

    initialized_ = true;
    // Encoder-only (L0..L19) CQSP-64 full-64-head attention setup
    // (0 B extra RAM when rank*.ds41 is unsharded; boot AllGather + fail-closed fallback if pre-sharded!)
    {
        std::string cq_err;
        (void)init_enc_cqsp64_weights(&cq_err);
    }
    // Ensure INT8 + INT4 + SVD proposal heads/scratch are ready upfront when DSpark is bound.
    if (weights_->has_dspark() && env_dspark_int8_head()) {
        std::string cert_err;
        if (ensure_cert_int8_head(&cert_err)) {
            const auto* head = active_dspark_int8_head();
            if (env_dspark_int4_head()) {
                (void)ensure_dspark_int4_head(&cert_err);
            } else if (head && ds41::p37d::env_dspark_head_packed7() &&
                       ds41::p37d::can_launch_packed7(1, head->vocab_local, head->hidden_size, head->split_nibble, false) &&
                       !(dspark_svd::env_dspark_svd_head_enabled() && weights_->has_dspark_svd_head()) &&
                       !(head == &owned_dspark_int8_head_ && env_cert_hi4_low_m())) {
                auto& state = *static_cast<ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_);
                // The g16 draft head refines from head.weight, with the scales of this table, or from Packed7. It never
                // scans Packed5. Exact Token and Block verification read all proposal logits, so they need Packed7.
                const auto& hw = weights_->head_weight();
                dspark_head_bf16_refine_ = dspark_head_g16_ && head == &owned_dspark_int8_head_ &&
                    (reinterpret_cast<uintptr_t>(hw.data) & 15u) == 0u &&
                    ds41::bverify::parse_spec_verify_policy_env() == ds41::bverify::SpecVerifyPolicy::Gumbel &&
                    ds41::dspark_g16::env_refine_from_bf16(weights_->world_size());
                const bool want_draft5 = ds41::p37d::env_dspark_head_packed5() && !dspark_head_g16_;
                if (dspark_head_bf16_refine_) {
                    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DSPARK_HEAD_BF16_REFINE=1: draft head refines from head.weight, "
                                 "no Packed7 copy (at least %zu MiB saved)\n", weights_->rank(),
                                 (static_cast<size_t>(head->vocab_local) * ds41::dspark_g16::kPacked7RowMin) >> 20);
                } else if (!check_cuda(ds41::dspark_p17f::prepare_packed7(state, head->w_int8, head->row_scale,
                                                                          head->vocab_local, head->hidden_size, want_draft5),
                                       "initialize DSpark packed7", err_out)) {
                    destroy();
                    return false;
                }
                if (dspark_head_g16_ && !dspark_head_bf16_refine_ && !state.packed7.tiles) {
                    dspark_head_g16_ = false; // the raw INT8 head stays, as without the flag
                    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DSPARK_HEAD_G16=1: not active, no memory for Packed7\n", weights_->rank());
                }
                // A shared certified matrix must stay raw for target verification.
                // For a private proposal head retain only the scales and packed bytes, if there are any.
                if ((dspark_head_bf16_refine_ || state.packed7.tiles) && head == &owned_dspark_int8_head_) {
                    cudaFree(const_cast<int8_t*>(head->w_int8));
                    owned_dspark_int8_head_.w_int8 = nullptr;
                }
            }
        }
    }
    if (weights_->has_dspark() && weights_->has_dspark_svd_head()) {
        std::string svd_err;
        const int init_rk = dspark_svd::env_dspark_svd_rescore_k();
        (void)ensure_dspark_svd_scratch(std::max(logits_buf_rows_, 128),
                                        weights_->dspark_svd_head().rank_svd,
                                        std::max(init_rk, 256), &svd_err);
    }
    // Optional non-invasive runtime DSpark confidence/Markov override packs
    // (`DS41_DSPARK_MARKOV_OVERRIDE`, `DS41_DSPARK_CONF_OVERRIDE`) — never touches production `rank*.ds41`!
    if (weights_->has_dspark()) {
        if (!load_dspark_overrides_from_env(err_out)) {
            destroy();
            return false;
        }
        if (weights_->embed_cache() && (causal_refiner_w_.valid || d_c1_)) {
            // The engine keeps embed.weight resident for these; see embed_offload::decide().
            if (err_out) *err_out = "the causal refiner and DS41_C1_GPU_PIPELINE need DS41_OFFLOAD_EMBED=0";
            destroy();
            return false;
        }
        // Pre-quantize DSpark's own 3-layer body dense weights + main_proj to Blackwell MXFP4
        // and eff_mk_head to L2-resident per-row symmetric INT8 upfront at boot (~1.4 ms total, 0 warmup spike!).
        std::string p20a_err;
        if (dspark_cfg_.dense_fp4) {
            (void)ensure_dspark_dense_fp4(&p20a_err);
        }
        if (ds41::dspark_diet_p20a::should_use_dspark_mk_int8(/*save_draft_logits=*/false, /*p19c_online_eff=*/false)) {
            const DenseTensorView& eff_mk_h =
                override_markov_head_.valid() ? override_markov_head_ : weights_->dspark().markov_head;
            const auto& hw_boot = weights_->head_weight();
            if (eff_mk_h.valid() && hw_boot.valid()) {
                // This changes collective sizes. Include actual readiness in startup
                // agreement and never allocate or retry from a queued draft.
                const bool mk_ready = ensure_dspark_mk_int8_head(
                    eff_mk_h, hw_boot.rows, weights_->head_vocab_offset(), &p20a_err);
                dspark_mk_int8_ready_ = mk_ready;
                const bool g1ag_want = tp_policy_.gumbel_1ag && ds41::gumbel_1ag::enabled();
                const bool sl1ag_want = tp_policy_.shortlist_1ag && ds41::dspark_diet_p20a::env_dspark_mk_shortlist_1ag();
                const bool sl_ready = mk_ready && (g1ag_want || sl1ag_want) &&
                    ensure_dspark_shortlist_scratch(kMaxSpecK, &p20a_err);
                gumbel_1ag_ready_ = sl_ready && g1ag_want;
                dspark_mk_shortlist_1ag_ready_ = sl_ready && sl1ag_want;
            }
        }
        if (!init_draft_vocab(err_out)) {
            destroy();
            return false;
        }
    }
    // Async pre-touch of the first 256 KV pool pages + slot-0 SWA ring at boot (<1 ms)
    // to prevent cold demand-paging faults on the very first PF_4K/PF_8K prefill!
    {
        const int touch_pages = std::min(256, kv_pool_.mapped_contiguous_prefix_pages());
        if (touch_pages > 0) {
            if (kv_pool_.d_comp_kv_pool()) {
                (void)cudaMemsetAsync(kv_pool_.d_comp_kv_pool(), 0,
                    static_cast<size_t>(touch_pages) * kKvPageTokens * kHeadDim * sizeof(__nv_bfloat16), stream_);
            }
            if (kv_pool_.d_comp_kv_fp4_pool()) {
                (void)cudaMemsetAsync(kv_pool_.d_comp_kv_fp4_pool(), 0,
                    static_cast<size_t>(touch_pages) * kKvPageTokens * kKvEntryBytes, stream_);
            }
            if (kv_pool_.d_idx_k_pool()) {
                (void)cudaMemsetAsync(kv_pool_.d_idx_k_pool(), 0,
                    static_cast<size_t>(touch_pages) * kKvPageTokens * kIndexHeadDim * sizeof(__nv_bfloat16), stream_);
            }
            if (kv_pool_.d_idx_k_packed_pool()) {
                (void)cudaMemsetAsync(kv_pool_.d_idx_k_packed_pool(), 0,
                    static_cast<size_t>(touch_pages) * sizeof(ds41::longctx::PackedIndexPage), stream_);
            }
        }
        if (kv_pool_.d_win_ring() && kv_pool_.num_layers() > 0) {
            (void)cudaMemsetAsync(kv_pool_.d_win_ring(), 0,
                static_cast<size_t>(kv_pool_.num_layers()) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16), stream_);
        }
    }
    // Pre-allocate Ping-Pong staging buffers once at boot (when SP can run && M>=8192)
    // so the very first PF_16K/PF_32K call never pays a ~900 ms cold lazy-cudaMalloc stall!
    if (split_prefill_ok() && cfg_.max_batch_tokens >= 8192 && !weights_->nvme_offload_active()) {
        auto pp_cfg = ds41::pingpong::PingPongConfig::from_env();
        pp_cfg.world_size = weights_->world_size();
        pp_cfg.total_tokens = cfg_.max_batch_tokens;
        pp_cfg.worst_rank_free_mib = read_host_mem_available_mib_cqsp64();
        pp_cfg.hard_ram_floor_mib = min_free_ram_mib_;
        const auto plan = ds41::pingpong::select_pingpong_mode(pp_cfg);
        if (plan.selected_mode != ds41::pingpong::PingPongMode::kSingleBatch && plan.split.valid) {
            std::string pp_err;
            (void)ensure_pingpong_scratch(std::max(plan.split.a_tokens, plan.split.b_tokens), &pp_err);
        }
    }
    init_tile_moe();
    if (W == 3 && comm_.sp_prefill_enabled) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d split prefill (ping-pong, paired 32K, decoupled W2): %s\n", weights_->rank(),
                     split_prefill_ok() ? "on"
                                        : "off, it needs the Direct-MR GPU ring and the 768-column prefill MoE kernels");
        std::fprintf(stderr, "[ds41_tp4] rank=%d single-batch prefill MoE above %d rows: %s\n", weights_->rank(),
                     ds41::cyclic4_ced::env_prefill_moe_p13c_max_m(W),
                     tile_moe_ready_ && comm_.w2_direct_mr_enabled ? "tiled (P24D, P24A)" : "p13c");
        std::fprintf(stderr, "[ds41_tp4] rank=%d single-batch prefill attention above layer %d: %s\n", weights_->rank(),
                     kNumEncoderLayers - 1, dec_cqsp64_enabled_ ? "CQSP-64" : "by heads");
    }
    if (!init_dense_one_copy(err_out)) {
        destroy();
        return false;
    }
    // Pre-warm cuBLASLt handle, SFB swizzle cache, and heuristics once at boot
    // (eliminates the +890-1,000 ms cold first-prefill stall!).
    if (dense_one_) dense_one_->show_all(true);
    if (!prewarm_prefill_cublaslt(err_out)) {
        destroy();
        return false;
    }
    if (dense_one_) dense_one_->show_all(false);
    // audit fix: pre-build inline W2 scale tables once at boot (strictly
    // outside CUDA Graph capture so M=7 graph capture never hits cudaMalloc!)
    // and cache each layer's immutable descriptor view to avoid per-layer lookup overhead.
    for (int L = 0; L < kNumLayers; ++L) lpt_w2_rows_cache_[L] = {};
    if (ds41::decode_moe_lpt::inline_w2_enabled() && !weights_->nvme_offload_active()) {
        for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
            if (weights_->has_layer(L)) {
                const auto& e = weights_->layer(L).experts;
                if (e.d_s2_ptrs != nullptr) {
                    (void)ds41::decode_moe_lpt::detail::prepare_w2_rows(
                        e.d_s2_ptrs, e.d_s2_offs, H, e.inter_per_rank);
                    const auto w2v = ds41::decode_moe_lpt::detail::w2_rows(
                        e.d_s2_ptrs, e.d_s2_offs, H, e.inter_per_rank);
                    lpt_w2_rows_cache_[L] = {w2v.table, w2v.descriptors};
                }
            }
        }
    }
    // Optional 0-ULP Z2B-MXFP8 decode bridge (fail-closed: honors 8192 MiB RAM floor
    // & runs zero-scratch GPU 0-bit-diff round-trip verification; falls back to raw FP8 on any error).
    // With NVMe offload (W <= 2) Z2B defaults OFF (reclaiming ~7.6 GiB for expert residency) unless
    // explicitly enabled via DS41_Z2B_MXFP8=1.
    if (!dense_one_ && (!weights_->nvme_offload_active() || ds41::tp2_budget::env_z2b_mxfp8_for_world(weights_->world_size()))) {
        const auto zcfg = ds41::z2b::Z2bRuntimeConfig::from_env(min_free_ram_mib_);
        auto* zb = new ds41::z2b::RuntimeBridge();
        if (zb->init_from_runtime_weights(
                *weights_, cfg_, H,
                kIndexHeads * kIndexHeadDim, kQLoraRank,
                [](int L) noexcept { return is_index_source_layer(L); },
                stream_, zcfg)) {
            z2b_bridge_ = zb;
        } else {
            delete zb;
            z2b_bridge_ = nullptr;
        }
    }

    // HFD-1214 L2-Resident Sharded Hippocampal Fast-Weights (`DS41_HFD_FASTWEIGHTS`, <= 18 MB, fail-closed!)
    hfd_cfg_ = ds41::hfd::default_config_from_env(cfg_.max_slots, weights_->world_size());
    hfd_upd_pending_ = false;
    if (hfd_cfg_.enabled && weights_->has_dspark() && weights_->head_weight().valid()) {
        const size_t kHfdBudgetBytes = 18u * 1024u * 1024u;
        int32_t hfd_rank = ds41::hfd::kRankHigh;
        int32_t hfd_slots = cfg_.max_slots;
        const size_t bytes_r32 = ds41::hfd::slot_state_bytes(head_rows, ds41::hfd::kRankHigh);
        const size_t bytes_r16 = ds41::hfd::slot_state_bytes(head_rows, ds41::hfd::kRankLow);
        if (bytes_r32 * static_cast<size_t>(cfg_.max_slots) <= kHfdBudgetBytes) {
            hfd_rank = ds41::hfd::kRankHigh;
            hfd_slots = cfg_.max_slots;
        } else if (bytes_r16 * static_cast<size_t>(cfg_.max_slots) <= kHfdBudgetBytes) {
            hfd_rank = ds41::hfd::kRankLow;
            hfd_slots = cfg_.max_slots;
        } else if (batch_invariant_exact_ > 0) {
            // (Fix 2c / BINV=1): NEVER under-allocate `hfd_slots < cfg_.max_slots` in BINV=1
            // so slot_id never changes whether HFD runs! Allow up to 40 MiB if RAM permits, else fail-closed disable.
            const size_t need_r16_bytes = bytes_r16 * static_cast<size_t>(cfg_.max_slots);
            const uint64_t avail_mib_hfd = read_host_mem_available_mib_cqsp64();
            if (need_r16_bytes <= 40u * 1024u * 1024u &&
                avail_mib_hfd >= min_free_ram_mib_ + 256ULL) {
                hfd_rank = ds41::hfd::kRankLow;
                hfd_slots = cfg_.max_slots;
            } else {
                hfd_slots = 0;
            }
        } else {
            hfd_rank = ds41::hfd::kRankLow;
            hfd_slots = std::min(cfg_.max_slots, std::max<int32_t>(1, static_cast<int32_t>(kHfdBudgetBytes / std::max<size_t>(1u, bytes_r16))));
        }
        hfd_cfg_.rank = hfd_rank;
        if (hfd_slots <= 0) {
            hfd_cfg_.enabled = false;
            std::fprintf(stderr,
                "[ds41_runtime] rank=%d HFD-1214 disabled in BINV=1 (cannot cover all %d slots within budget)\n",
                weights_->rank(), cfg_.max_slots);
        } else {
        auto* bank = new ds41::hfd::HfdDeviceBank();
        const int keys_rows = cfg_.max_slots * kMaxSpecK;
        bool ok_hfd =
            (bank->init(hfd_slots, head_rows, weights_->head_vocab_offset(), hfd_rank) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_keys_, static_cast<size_t>(keys_rows) * static_cast<size_t>(hfd_rank) * sizeof(float)) == cudaSuccess) &&
            (cudaMemset(d_hfd_keys_, 0, static_cast<size_t>(keys_rows) * static_cast<size_t>(hfd_rank) * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_keys_step_, static_cast<size_t>(cfg_.max_slots) * static_cast<size_t>(hfd_rank) * sizeof(float)) == cudaSuccess) &&
            (cudaMemset(d_hfd_keys_step_, 0, static_cast<size_t>(cfg_.max_slots) * static_cast<size_t>(hfd_rank) * sizeof(float)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_slot_ids_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_v_off_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_d_off_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_k_neural_, static_cast<size_t>(cfg_.max_slots) * sizeof(int32_t)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_inv_tp_, static_cast<size_t>(cfg_.max_slots) * sizeof(double)) == cudaSuccess) &&
            (cudaMalloc(&d_hfd_bv_inv_tq_, static_cast<size_t>(cfg_.max_slots) * sizeof(double)) == cudaSuccess) &&
            (cudaEventCreateWithFlags(&ev_hfd_bv_ready_, cudaEventDisableTiming) == cudaSuccess) &&
            (cudaEventCreateWithFlags(&ev_hfd_upd_done_, cudaEventDisableTiming) == cudaSuccess);
        if (ok_hfd) {
            hfd_bank_ = bank;
            hfd_keys_rows_cap_ = keys_rows;
            std::fprintf(stderr,
                "[ds41_runtime] rank=%d HFD-1214 fast-weights ready (slots=%d/%d, V_local=%d, R=%d, %.2f MiB)\n",
                weights_->rank(), hfd_slots, cfg_.max_slots, head_rows, hfd_rank,
                static_cast<double>(ds41::hfd::slot_state_bytes(head_rows, hfd_rank) * static_cast<size_t>(hfd_slots)) / (1024.0 * 1024.0));
        } else {
            delete bank;
            auto freep_hfd = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
            freep_hfd(d_hfd_keys_); freep_hfd(d_hfd_keys_step_);
            freep_hfd(d_hfd_bv_slot_ids_); freep_hfd(d_hfd_bv_v_off_); freep_hfd(d_hfd_bv_d_off_);
            freep_hfd(d_hfd_bv_k_neural_);
            freep_hfd(d_hfd_bv_inv_tp_); freep_hfd(d_hfd_bv_inv_tq_);
            if (ev_hfd_bv_ready_) { cudaEventDestroy(ev_hfd_bv_ready_); ev_hfd_bv_ready_ = nullptr; }
            if (ev_hfd_upd_done_) { cudaEventDestroy(ev_hfd_upd_done_); ev_hfd_upd_done_ = nullptr; }
            hfd_keys_rows_cap_ = 0;
            hfd_cfg_.enabled = false;
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ds41_runtime] rank=%d HFD-1214 disabled (fail-closed OOM)\n", weights_->rank());
        }
        }
    } else {
        hfd_cfg_.enabled = false;
    }

    // PB-Cert-BV 0-ULP Certified BlockVerify LM Head (`DS41_PB_CERT_BV=1`, requires MemAvailable >= 8192 + 300 MiB)
    {
        std::string pbc_err;
        (void)init_pb_cert_head(&pbc_err);
    }

    // Install a stateless startup callback. init itself must never communicate
    // (standalone callers may initialize multiple ranks sequentially).
    prewarm_prefill_resources = [](Ds41Tp4Runtime& rt, std::string* error) {
        return rt.prewarm_prefill_cluster_agreed(error);
    };

    if (!start_draft_experts(err_out) ||
        !init_nvme_offload(err_out) ||
        !init_l20_ckpt(err_out) ||
        !dense_complete(err_out) ||
        !check_cuda(cudaStreamSynchronize(stream_), "Ds41Tp4Runtime::init final sync", err_out)) {
        destroy();
        return false;
    }
    return true;
}

// The memory of the store exists since the pack was loaded, so the slot budget of the main model already sees it.
bool Ds41Tp4Runtime::start_draft_experts(std::string* err_out) {
    auto* const store = weights_ ? weights_->draft_expert_store() : nullptr;
    if (!store) return true;
    const auto& dsp = weights_->dspark();
    ds41::dspark_expert_cache::DsparkExpertWait w{};
    for (int l = 0; l < ds41::dspark_expert_cache::kLayers; ++l) {
        const auto& ex = dsp.layers[l].experts;
        if (!dsp.layers[l].bound || ex.num_experts != ds41::dspark_expert_cache::kExperts) {
            if (err_out) *err_out = "DS41_TP1_DSPARK_EXPERT_CACHE needs a draft model of 3 layers with 128 experts each";
            return false;
        }
        w.d_weight[0][l] = ex.d_w1_ptrs;
        w.d_weight[1][l] = ex.d_w3_ptrs;
        w.d_weight[2][l] = ex.d_w2_ptrs;
    }
    // The counters and, behind them, the zeros that take the place of all experts after a fault. stop_draft_experts() frees it.
    constexpr size_t kZerosAt = 256u;
    const size_t bytes = kZerosAt + static_cast<size_t>(store->geometry().part_bytes());
    static_assert(kZerosAt >= ds41::dspark_expert_cache::kStateWords * sizeof(uint64_t));
    if (!check_cuda(cudaMalloc(&w.d_state, bytes), "draft expert state", err_out)) return false;
    draft_expert_wait_.d_state = w.d_state;
    if (!check_cuda(cudaMemset(w.d_state, 0, bytes), "draft expert state", err_out)) return false;
    w.page = store->page();
    w.pool = store->pool();
    w.zero = reinterpret_cast<const uint8_t*>(w.d_state) + kZerosAt;
    if (!store->start(&tp2_arbiter_)) {
        if (err_out) *err_out = "the draft experts were stopped before and cannot start again";
        return false;
    }
    draft_expert_wait_ = w;
    return true;
}

// The streams are idle, or their state is unknown and `preserve_gpu_bufs` keeps all memory.
void Ds41Tp4Runtime::stop_draft_experts(bool preserve_gpu_bufs) noexcept {
    if (draft_expert_wait_.active()) {
        auto* const store = weights_->draft_expert_store();
        if (preserve_gpu_bufs) store->abort(/*keep_memory=*/true);
        store->stop();
        const auto s = store->stats();
        std::fprintf(stderr, "[ds41_dspark] rank=%d draft experts: %d of %d in memory, %llu read from NVMe in %llu waits, "
                             "%.2f ms per wait, longest %.2f ms\n",
                     weights_->rank(), store->slots(), ds41::dspark_expert_cache::kAllExperts,
                     static_cast<unsigned long long>(s.experts), static_cast<unsigned long long>(s.requests),
                     s.requests ? static_cast<double>(s.busy_ns) / 1e6 / static_cast<double>(s.requests) : 0.0,
                     static_cast<double>(s.worst_ns) / 1e6);
    }
    if (draft_expert_wait_.d_state && !preserve_gpu_bufs) (void)cudaFree(draft_expert_wait_.d_state);
    draft_expert_wait_ = {};
}

bool Ds41Tp4Runtime::init_tp2_display_carveout(int cuda_device) noexcept {
    if (tp2_carveout_probed_) {
        return tp2_display_carveout_.active();
    }
    tp2_carveout_probed_ = true;
    if (!weights_ || !tp_policy_.nvme_offload) {
        return false;
    }
    if (!ds41::gb10_carveout::env_carveout_enabled()) {
        std::fprintf(stderr,
                     "[ds41_tp2] rank=%d GB10 display carve-out disabled via DS41_GB10_DISPLAY_CARVEOUT=0\n",
                     weights_->rank());
        return false;
    }
    const uint64_t req_mib   = ds41::gb10_carveout::env_carveout_mib();
    const uint64_t req_bytes = req_mib * ds41::gb10_carveout::kMiB;
    if (req_bytes == 0ULL) {
        return false;
    }
    // Fail-closed: if `/dev/nvidiactl` or RM carve-out is unavailable (desktop display active
    // or non-GB10 host), returns 0 bytes cleanly and runtime falls back to standard cudaMalloc.
    const bool ok = tp2_display_carveout_.init(
        req_bytes, /*uncacheable_bytes=*/0ULL, cuda_device, /*allow_partial=*/true);
    if (ok && tp2_display_carveout_.total_bytes() > 0ULL) {
        std::fprintf(stderr,
                     "[ds41_tp2] rank=%d GB10 display carve-out active: %llu MiB acquired outside Linux MemTotal "
                     "(requested=%llu MiB, policy=GpuCacheableYes)\n",
                     weights_->rank(),
                     static_cast<unsigned long long>(tp2_display_carveout_.total_bytes() / ds41::gb10_carveout::kMiB),
                     static_cast<unsigned long long>(req_mib));
        return true;
    }
    std::fprintf(stderr,
                 "[ds41_tp2] rank=%d GB10 display carve-out unavailable (reason=%s); "
                 "falling back cleanly to standard cudaMalloc\n",
                 weights_->rank(), tp2_display_carveout_.status_reason().c_str());
    return false;
}

// Chooses the resident slot layout. A compact experts file has compact slots, always. With a raw file, compact slots
// (`DS41_TP2_COMPACT_SLOTS`, default on) need Mode A and scales that fit for every expert. Two ranks must choose the
// same one: the slot size sets the layer caps, and the two residency directories run in lockstep. The same vote gives the
// number of loan slots of every rank (DS41_TP2_WS_LOAN) and says whether one or two nodes start with large prefill banks.
bool Ds41Tp4Runtime::resolve_tp2_compact_slots(bool is_mode_a, bool& out_compact, uint32_t& out_loan, bool& out_large_banks,
                                               std::string* err_out) {
    const auto  t0 = std::chrono::steady_clock::now();
    std::string why;
    uint64_t    local_ok  = 0ULL;
    uint32_t    pool_used = 0u; // wide-row pool bytes of the expert that needs most
    out_compact     = false;
    out_loan        = 0u;
    out_large_banks = false;
    const auto layout       = ds41::tp2::compact_slot_layout(nvme_spec().blob_offsets());
    const bool compact_file = (tp2_expb_index_.hdr.flags & ds41::tp2::kExpbFlagCompact) != 0u;
    if (compact_file) {
        local_ok = 1ULL;
    } else if (!is_mode_a) {
        why = "Mode B reads NVMe straight into resident slots";
    } else if (!env_flag_default_on("DS41_TP2_COMPACT_SLOTS")) {
        why = "DS41_TP2_COMPACT_SLOTS=0";
    } else if (!env_flag_default_on("DS41_TP2_SCALE_HYB")) { // the name of this switch before one node had it
        why = "DS41_TP2_SCALE_HYB=0";
    } else if (ds41::tp2::expb_scales_are_packable(tp2_experts_fd_, tp2_expb_index_, /*n_threads=*/8u, &why,
                                                  &pool_used)) {
        local_ok = 1ULL;
    }
    const auto loan_slots = [&](uint64_t stride) { // the pool of Mode A alone can hold slots in other memory
        return is_mode_a ? ds41::tp2_ws::count_slots(ds41::tp2_ws::cut_slots(tp2_ws_tails_, stride)) : 0u;
    };
    const bool auto_cap = tp2_stage_a::is_tp2_avg_cap_auto(std::getenv("DS41_TP2_AVG_CAP"));
    const int world = weights_->world_size();
    const int wait = ds41::early_work::engram_in_wait_level(world, ds41::early_work::mask(), std::getenv("DS41_TP2_ENGRAM_IN_WAIT"));
    namespace wl = ds41::tp2_wave_lm;
    // Whether the banks are large enough for a stream is known later. Without one nothing starts early.
    const uint64_t early = tp_policy_.short_last_chunk && is_mode_a && wl::env_prefill_stream() && wl::env_tp2_prefill_eid_wave()
        ? wl::early_w13_vote(std::getenv("DS41_PREFILL_EARLY_W13"))
        : 0ULL;
    namespace ws = ds41::tp2_ws;
    const auto output = [&](const __nv_bfloat16* p) {
        const uintptr_t at = reinterpret_cast<uintptr_t>(p);
        return ws::Span{at, at + static_cast<size_t>(c4_cand_sp_cap_) * kHiddenSize * sizeof(*p)};
    };
    const ws::SpOutputs outputs{output(d_sub_out_bf16_), output(d_sub_out_band_bf16_)};
    const uint64_t sp = tp_policy_.sp_prefill && !ced_cyclic4_on()
        ? ws::sp_vote(std::getenv("DS41_TP2_SP_SCRATCH"), is_mode_a && tp2_ws_mode_ != ws::Mode::Off, outputs) : 0ULL;
    uint64_t own_vote = early | ds41::tp2_ws::slot_vote(
        local_ok != 0ULL, loan_slots(layout.stride_bytes), loan_slots(layout.raw.slot_bytes), auto_cap,
        tp2_stage_a::large_banks_fit(weights_->world_size(), is_mode_a, auto_cap, read_host_mem_available_mib_cqsp64())) | sp;
    if (tp_policy_.sharded_engram && wait) own_vote |= ds41::tp2_ws::kVoteEngramWait;
    std::array<uint64_t, kWorldSize> votes{};
    const bool can_vote = static_cast<bool>(comm_.allgather_host_small);
    if (can_vote && !comm_.allgather_host_small(&own_vote, votes.data(), sizeof(uint64_t), comm_seq_++)) {
        if (err_out) *err_out = "resident slot layout consensus allgather failed";
        return false;
    }
    const uint64_t* all = can_vote ? votes.data() : nullptr;
    tp2_engram_in_wait_ = tp_policy_.sharded_engram ? ds41::tp2_ws::engram_wait_agreed(world, all) : wait;
    if (!ds41::tp2_ws::auto_cap_agreed(own_vote, weights_->world_size(), all)) {
        if (err_out) *err_out = "DS41_TP2_AVG_CAP=auto is set on one rank only";
        return false;
    }
    out_compact = tp2_stage_a::compact_slots_agreed(local_ok != 0ULL, weights_->world_size(), all);
    out_loan    = ds41::tp2_ws::loan_slots_agreed(out_compact, own_vote, weights_->world_size(), all);
    out_large_banks = ds41::tp2_ws::large_banks_agreed(weights_->world_size(), own_vote, all);
    tp2_early_w13_rows_ = wl::early_w13_agreed(all);
    tp2_early_w13_chunk_ = false;
    if (early != 0ULL) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_PREFILL_EARLY_W13=%d agreed=%d\n", weights_->rank(),
                     static_cast<int>(early >> 3), tp2_early_w13_rows_);
    }
    const uint32_t before = out_loan;
    if (ws::sp_agreed(weights_->world_size(), all, outputs, out_compact ? layout.stride_bytes : layout.raw.slot_bytes,
                      tp2_ws_tails_, out_loan)) {
        // Only the cyclic indexer uses these. Release before measuring MemAvailable for the expert slabs.
        for (auto** p : {&d_c4_cblk_sp_, &d_c4_ccnt_sp_, &d_c4_local_topk_, &d_c4_local_topk_n_}) {
            if (*p && !check_cuda(cudaFree(*p), "free the cyclic scratch", err_out)) return false;
            *p = nullptr;
        }
        c4_cand_sp_cap_ = 0;
        tp2_sp_scratch_ = out_loan > before ? 2 : 1;
        std::fprintf(stderr, "[ds41_tp2] rank=%d cyclic scratch released, %u SP loan slots\n", weights_->rank(), out_loan - before);
    }
    if (local_ok != 0ULL && !out_compact) {
        why = can_vote ? "the peer rank needs raw slots" : "no collective to agree with the peer rank";
    }
    if (compact_file) {
        if (can_vote && !out_compact) {
            if (err_out) *err_out = "the experts file of this rank is compact, but " + why;
            return false;
        }
        out_compact = true;
        std::fprintf(stderr, "[ds41_tp2] rank=%d experts file and resident slots: compact, %llu B (raw %llu B)\n",
                     weights_->rank(), static_cast<unsigned long long>(layout.stride_bytes),
                     static_cast<unsigned long long>(layout.raw.slot_bytes));
        return true;
    }
    const double check_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_compact) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d resident slots: compact, %llu B (raw %llu B), wide scale rows use "
                             "at most %u of %u B, scale check %.2fs\n",
                     weights_->rank(), static_cast<unsigned long long>(layout.stride_bytes),
                     static_cast<unsigned long long>(layout.raw.slot_bytes), pool_used, layout.pool_bytes, check_s);
    } else {
        std::fprintf(stderr, "[ds41_tp2] rank=%d resident slots: raw, %llu B (%s)\n", weights_->rank(),
                     static_cast<unsigned long long>(layout.raw.slot_bytes), why.c_str());
    }
    return true;
}

// The memory of the slots that the drive can write (DS41_TP1_ROTATE_SLOTS). False: the caller frees what is there.
bool Ds41Tp4Runtime::alloc_writable_slabs(uint32_t slots_per_layer, uint64_t slot_bytes) {
    const uint32_t most = ds41::tp2::writable_slots_in_slab(slot_bytes);
    for (uint32_t left = ds41::tp2::kNumLayers * slots_per_layer; left > 0u; left -= std::min(left, most)) {
        auto& slab = tp2_writable_slabs_.emplace_back();
        if (!slab.alloc(static_cast<size_t>(std::min(left, most)) * slot_bytes, /*zero_init=*/false, /*for_uring_register=*/true)) return false;
    }
    return true;
}

bool Ds41Tp4Runtime::init_nvme_offload(std::string* err_out) {
    nvme_offload_active_          = false;
    tp2_decode_active_flag_      = false;
    tp2_residency_digest_u64_    = 0ULL;
    tp2_step_id_                 = 1ULL;
    tp2_promo_in_wait_           = 0; // both also for a runtime that starts again with more nodes and returns below
    tp2_engram_in_wait_          = 0;
    tp2_sp_scratch_              = 0;
    tp2_shared_copy_slots_       = 0;
    tp2_pass_open_               = false;
    tp2_rotate_idle_             = false;
    tp1_lm_subs_                 = 0;
    share_max_parts_             = 0;
    tp2_carveout_resident_bytes_ = 0ULL;
    tp2_resident_cuda_ptrs_.fill(nullptr);
    tp2_resident_from_carveout_.fill(false);
    tp2_ewma_.reset();
    tp2_step_decoded_ = false;

    if (!weights_ || !tp_policy_.nvme_offload) {
        return true;
    }
    const auto offload_spec = nvme_spec();

    const char* env_expb = std::getenv("DS41_TP2_EXPERTS_BIN");
    std::string expb_path = !cfg_.tp2_experts_bin_path.empty()
        ? cfg_.tp2_experts_bin_path
        : (!weights_->tp2_experts_bin_path().empty()
               ? weights_->tp2_experts_bin_path()
               : ((env_expb && env_expb[0] != '\0') ? std::string(env_expb) : std::string{}));

    if (!weights_->nvme_offload_active() && expb_path.empty()) {
        return true;
    }
    if (expb_path.empty()) {
        if (err_out) {
            *err_out = "WORLD=" + std::to_string(weights_->world_size()) +
                       " NVMe offload active in weights but experts.bin path is empty";
        }
        return false;
    }

    // Ensure GB10 Display Carve-Out is probed BEFORE budget check & Mode A resident allocation.
    {
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);
        (void)init_tp2_display_carveout(cur_dev);
    }

    ds41::tp2::ExpbValidateOptions vopts{};
    vopts.expected_world_size                = static_cast<uint32_t>(weights_->world_size());
    vopts.expected_rank                      = static_cast<uint32_t>(weights_->rank());
    vopts.expected_checkpoint_sha256         = weights_->checkpoint_sha256();
    vopts.require_mod8_align                 = true;
    vopts.require_canonical_offload_geometry = true;
    vopts.use_o_direct                       = true;
    vopts.allow_buffered_fallback            = true;
    if (!ds41::tp2::load_expb_index(expb_path, tp2_expb_index_, vopts, err_out)) {
        return false;
    }
    if (!tp2_stage_a::validate_expb_for_offload_runtime(
            tp2_expb_index_, weights_->world_size(), weights_->rank(), err_out)) {
        return false;
    }

    if (const char* vsha = std::getenv("DS41_VERIFY_EXPERTS_SHA256"); vsha && std::atoi(vsha) != 0) {
        uint64_t verified_cnt = 0ULL;
        if (!ds41::tp2::verify_expb_boot_sha256(expb_path, tp2_expb_index_, &verified_cnt, err_out, true)) {
            return false;
        }
        std::fprintf(stderr, "[ds41_tp2] rank=%d verified SHA-256 for %llu experts in %s\n",
                     weights_->rank(), static_cast<unsigned long long>(verified_cnt), expb_path.c_str());
    }

    bool used_o_direct = false;
    tp2_experts_fd_ = ds41::tp2::open_expb_fd_readonly(
        expb_path, /*use_o_direct=*/true, /*allow_buffered_fallback=*/true, &used_o_direct, err_out);
    if (tp2_experts_fd_ < 0) {
        return false;
    }
    // The index comes from an earlier open. A file replaced since then may have its experts in another order.
    alignas(ds41::tp2::kExpbPageBytes) uint8_t expb_page0[ds41::tp2::kExpbPageBytes];
    if (::pread(tp2_experts_fd_, expb_page0, sizeof(expb_page0), 0) != static_cast<ssize_t>(sizeof(expb_page0)) ||
        std::memcmp(expb_page0, &tp2_expb_index_.hdr, sizeof(tp2_expb_index_.hdr)) != 0) {
        if (err_out) *err_out = expb_path + " changed during the start";
        return false;
    }

    // Mode A (`HybridCudaMallocHostNuma`, 234.5 GB/s hot tier) is default ON;
    // `DS41_TP2_POOL_MODE=host_numa` / `mode_b` cleanly selects Mode B (`DirectHostNumaVmm`).
    tp2_pool_mode_ = tp2_stage_a::resolve_tp2_pool_mode(std::getenv("DS41_TP2_POOL_MODE"));
    const bool is_mode_a = (tp2_pool_mode_ == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma);

    bool compact_slots = false;
    uint32_t ws_loan_slots = 0u;
    bool large_banks = false;
    if (!resolve_tp2_compact_slots(is_mode_a, compact_slots, ws_loan_slots, large_banks, err_out)) {
        return false;
    }
    // Before the budget: tp2_sweep_max_rows() depends on them. The layer-major encoder and the shared pass borrow their
    // memory from the contiguous slabs of mode A.
    tp1_lm_subs_     = is_mode_a ? ds41::tp1_lm::max_subchunks_from_env(weights_->world_size()) : 0;
    tp1_lm_tail_     = tp1_lm_subs_ > 0 && ds41::tp1_lm::short_tail_from_env(weights_->world_size());
    tp2_copy_slots_  = tp1_lm_subs_ > 0 || tp2_shared_copy_range_.begin ? ds41::tp1_lm::copy_slots_from_env(weights_->world_size()) : 0;
    share_max_parts_ = is_mode_a ? ds41::shared_prefill::max_parts_from_env(weights_->world_size()) : 0;

    tp2_staging_slots_ = tp2_stage_a::resolve_tp2_staging_slots_for_mode(
        tp2_pool_mode_, std::getenv("DS41_TP2_STAGING_SLOTS"), weights_->world_size());
    tp2_prefill_own_slots_ = tp2_stage_a::resolve_tp2_prefill_bank_slots(
        std::getenv("DS41_TP2_PREFILL_BANK_SLOTS"),
        large_banks ? tp2_stage_a::large_prefill_bank_slots(weights_->world_size()) : tp2_stage_a::kDefaultModeBPrefillBankSlots,
        tp2_expb_index_.hdr.blob_stride_bytes);
    // Only mode A has a staging ring worth sharing. Mode B reads misses into their resident slots.
    const auto pf_banks = ds41::tp2::plan_prefill_banks(
        tp2_prefill_own_slots_, tp2_staging_slots_, is_mode_a && env_flag_default_on("DS41_TP2_PREFILL_BANK_STAGING"),
        ds41::tp2::expert_slab_layout(tp2_expb_index_.hdr.blob_stride_bytes).split_slots);
    tp2_prefill_bank_slots_ = pf_banks.total();
    // Two banks of one slot are too few for a stream. They keep the reads bank by bank.
    const bool prefill_stream = is_mode_a && ds41::tp2_wave_lm::env_prefill_stream() &&
                                ds41::tp2_wave_lm::env_tp2_prefill_eid_wave() &&
                                ds41::tp2::kPrefillScratchBanks * tp2_prefill_bank_slots_ >= ds41::tp2::PrefillStream::kMinSlots;

    const int default_partials_max_m = (d_pf_scratch_arena_ != nullptr)
        ? tp2_stage_a::kDefaultModeBPartialsMaxM
        : tp2_stage_a::kDefaultPartialsMaxM;
    const int partials_cap_cfg = static_cast<int>(tp2_stage_a::resolve_clamped_u32_env(
        std::getenv("DS41_TP2_PARTIALS_MAX_M"),
        static_cast<uint32_t>(default_partials_max_m),
        static_cast<uint32_t>(kDecodeGraphMaxM),
        static_cast<uint32_t>(std::max(kDecodeGraphMaxM, cfg_.max_batch_tokens))));
    tp2_partials_max_m_ = std::max(kDecodeGraphMaxM, std::min(cfg_.max_batch_tokens, partials_cap_cfg));

    const uint64_t slot_bytes          = tp2_expb_index_.hdr.blob_stride_bytes; // file, staging, banks
    const uint64_t resident_slot_bytes =
        compact_slots ? ds41::tp2::compact_slot_layout(offload_spec.blob_offsets()).stride_bytes : slot_bytes;
    const size_t partials_bytes =
        static_cast<size_t>(tp2_partials_max_m_) * static_cast<size_t>(kTopK) *
        static_cast<size_t>(kHiddenSize) * sizeof(float);
    const uint64_t aux_slots = static_cast<uint64_t>(tp2_staging_slots_) +
        static_cast<uint64_t>(ds41::tp2::kPrefillScratchBanks) * static_cast<uint64_t>(tp2_prefill_own_slots_);
    // Tables of init_tp2_prefill_tma(): 5.4 MiB at an average cap of 252, 7.9 MiB with DS41_TP2_PREFILL_PIPE. The caps
    // are not known yet, so this counts every expert as resident (6.7 or 10.5 MiB).
    const uint64_t tma_bytes = ds41::tp2_prefill_tma::enabled_for(offload_spec.inter_per_rank)
        ? ds41::tp2_prefill_tma::memory_bytes(uint64_t{ds41::tp2::kNumLayers} * kNumRoutedExperts + aux_slots,
                                              static_cast<uint64_t>(tp2_sweep_max_rows()),
                                              ds41::tp2_prefill_tma::env_pipe(offload_spec.inter_per_rank)) +
          (ds41::tp2_prefill_tma::join_from_env(weights_->world_size())
               ? ds41::tp2_prefill_tma::join_bytes(static_cast<uint64_t>(tp2_sweep_max_rows())) : 0ULL) +
          (ds41::w2_group::env_switch(tp_policy_.w2_groups) && ds41::w2_group::world_ok(weights_->world_size()) && tp_policy_.one_w2 && tp2_one_w2_min_m_ > 0
               ? ds41::w2_group::Tables::bytes(static_cast<size_t>(cfg_.max_batch_tokens) + 4u) : 0ULL)
        : 0ULL;
    const char* env_eviction = std::getenv("DS41_TP2_EVICTION");
    ds41::tp2::EvictionPolicy eviction{};
    if (!ds41::tp2::parse_eviction_policy(env_eviction, weights_->world_size(), eviction)) {
        if (err_out) *err_out = std::string("DS41_TP2_EVICTION must be lfu, corouted or corouted-next, got '") + env_eviction + "'";
        return false;
    }

    const uint64_t counts_bytes =
        ds41::tp2::is_co_routed(eviction) ? ds41::tp2::kNumLayers * ds41::tp2::CoRoutingStats::kPairBytes : 0ULL;
    const uint64_t strip_ctr_bytes =
        ds41::tp2_split_moe::env_tp2_decode_stream() ? ds41::split_strips::kCounterWords * sizeof(uint32_t) : 0ULL;
    const uint64_t aux_tp2_bytes = aux_slots * slot_bytes + static_cast<uint64_t>(partials_bytes) + tma_bytes + counts_bytes +
        strip_ctr_bytes + (prefill_stream ? tp2_guess_bytes() : 0ULL) + ds41::tp2::kPageBytes;
    uint64_t avail_mib = read_host_mem_available_mib_cqsp64();
    if (avail_mib == 0ULL) { // the checks below let it pass, and cudaMalloc does not look
        if (err_out) *err_out = "MemAvailable could not be read from /proc/meminfo";
        return false;
    }
    // cudaMalloc takes whole pages for the slab of each layer. Always the full 80 MiB: small tables are not counted anywhere else.
    uint64_t whole_pages = is_mode_a ? ds41::tp2::kNumLayers * uint64_t{ds41::page_kinds::kPageBytes} : 0ULL;

    const bool sort_slots = is_mode_a && ds41::page_kinds::switch_from_env(weights_->world_size()).experts();

    const uint32_t default_avg_cap = tp2_stage_a::resolve_offload_default_avg_cap(weights_->world_size());
    const char* env_cap_profile = std::getenv("DS41_TP2_CAP_PROFILE");
    ds41::tp2_budget::CapProfile cap_profile{};
    if (!ds41::tp2_budget::parse_cap_profile(env_cap_profile, weights_->world_size(), cap_profile)) {
        if (err_out) {
            *err_out = std::string("DS41_TP2_CAP_PROFILE must be entropy, routed or tail, got '") + env_cap_profile + "'";
        }
        return false;
    }

    // Next-layer read-ahead. Its slots and small gates are not part of the plan below, so the resident caps are the same with
    // it on and off. If the RAM does not hold them as well, the offload runs without it.
    cold_shield_cfg_ = ds41::cold_shield::config_from_env(weights_->world_size());
    tp2_router_pred_ = ds41::router_pred::config_from_env(weights_->world_size(), !ds41::p20bd::env_cert_int8_router());
    offload_doorbell_first_ = ds41::router_pred::doorbell_first_from(
        weights_->world_size(), std::getenv("DS41_OFFLOAD_DOORBELL_FIRST"));
    auto read_ahead  = tp2_stage_a::plan_read_ahead(
        tp2_router_pred_, std::getenv("DS41_TP2_LOOKAHEAD_MAX"), is_mode_a, weights_->world_size());
    if (read_ahead.max_guesses == 0u) tp2_router_pred_ = ds41::router_pred::Config{};
    const uint64_t ahead_slab_bytes = static_cast<uint64_t>(read_ahead.slots()) * slot_bytes;
    const uint64_t ahead_bytes = ahead_slab_bytes + tp2_router_pred_.extra_bytes();

    // DS41_TP1_ROTATE_SLOTS: this many slots of each layer are not in its cudaMalloc slab but in memory that the drive can write.
    // If something that it needs is missing, the server runs as without it. All of that is decided before any other memory is taken,
    // so from there on such a start is the same as one with 0. If io_uring does not take their memory later, see open_rings_with_cells().
    uint32_t writable = ds41::tp2::rotate_slots_from_env(weights_->world_size(), std::getenv("DS41_TP1_ROTATE_SLOTS"));
    tp2_writable_slabs_.clear();
    const auto writable_slabs      = [&] { return ds41::tp2::writable_slab_count(writable, slot_bytes); };
    const auto without_rotation_if = [&](const char* why) { // true: it was on until now
        if (why == nullptr || writable == 0u) return false;
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_TP1_ROTATE_SLOTS=%u is off, experts are copied to their places as without it: it %s\n",
                     weights_->rank(), writable, why);
        whole_pages -= writable_slabs() * uint64_t{ds41::page_kinds::kPageBytes};
        writable = 0u;
        return true;
    };
    whole_pages += writable_slabs() * uint64_t{ds41::page_kinds::kPageBytes}; // each of them takes whole pages, too
    const bool compact_file = is_mode_a && ds41::tp::expert_blob_form(slot_bytes).compact;
    const bool no_lock_limit = ds41::tp2::may_lock_everything();
    const uint32_t places_for_misses = tp2_staging_slots_ + ds41::tp2::kPrefillScratchBanks * tp2_prefill_own_slots_;
    (void)without_rotation_if(ds41::tp2::rotate_slots_refusal(writable, compact_file, prefill_stream, no_lock_limit));

    const char* env_avg_cap = std::getenv("DS41_TP2_AVG_CAP");
    uint32_t total_slots = 0u;
    const uint64_t auto_headroom_mib = tp2_stage_a::auto_headroom_mib(weights_->world_size(), sort_slots) -
        (engram_.startup_spare_bytes ? uint64_t{engram_.startup_spare_bytes(cfg_.max_batch_tokens)} >> 20 : 0ULL);
    const uint64_t engram_later_bytes = engram_.startup_bytes ? uint64_t{engram_.startup_bytes(cfg_.max_batch_tokens)} : 0ULL;
    uint32_t avg_cap = 0u, min_cap = 0u, max_cap = 0u, active_slabs = 0u;
    uint64_t total_resident_bytes = 0ULL, planned_carveout_resident_bytes = 0ULL;
    std::array<uint32_t, ds41::tp2::kNumLayers> caps{}, fixed_caps{}; // all slots, those in the slabs of the layers
    std::array<std::array<uint64_t, ds41::tp2::kMaxSlabsPerLayer>, ds41::tp2::kNumLayers> slab_bytes{};
    const auto room_for = [&](uint64_t more) { // beside the experts and the buffers
        return tp2_stage_a::check_tp2_mem_budget(
            avail_mib, min_free_ram_mib_, total_resident_bytes, aux_tp2_bytes + whole_pages + more,
            resident_slot_bytes, avg_cap, nullptr, nullptr, planned_carveout_resident_bytes, engram_later_bytes);
    };
    for (;;) { // a second time only without the slots that the drive can write
        if (tp2_stage_a::is_tp2_avg_cap_auto(env_avg_cap)) {
            tp2_stage_a::AutoSlotBudget own_budget{
                avail_mib, min_free_ram_mib_, aux_tp2_bytes,
                is_mode_a ? tp2_display_carveout_.remaining_bytes() : 0ULL, resident_slot_bytes,
                auto_headroom_mib, offload_spec.min_layer_cap, default_avg_cap};
            own_budget.reserve_startup(whole_pages + engram_later_bytes, dense_free_mib(avail_mib));
            std::array<tp2_stage_a::AutoSlotBudget, kWorldSize> budgets{};
            budgets[0]       = own_budget;
            int budget_ranks = 1;
            if (weights_->world_size() > 1 && comm_.allgather_host_small) {
                budget_ranks = weights_->world_size();
                if (!comm_.allgather_host_small(&own_budget, budgets.data(), sizeof(own_budget), comm_seq_++)) {
                    if (err_out) *err_out = "DS41_TP2_AVG_CAP=auto cross-rank consensus allgather failed";
                    return false;
                }
            }
            total_slots = tp2_stage_a::solve_common_auto_total_slots(budgets.data(), budget_ranks, cap_profile, writable);
            if (total_slots < ds41::tp2::kNumLayers) {
                if (without_rotation_if("leaves less than one expert for each layer")) continue; // its slabs take whole pages
                if (err_out) *err_out = "DS41_TP2_AVG_CAP=auto: not enough free RAM for one resident expert per layer";
                return false;
            }
            std::fprintf(stderr,
                         "[ds41_tp2] rank=%d DS41_TP2_AVG_CAP=auto resolved total_slots=%u (avg_cap=%u + %u slots, "
                         "MemAvailable=%llu MiB, carveout_total=%llu MiB, carveout_rem=%llu MiB, target_floor>=%llu MiB)\n",
                         weights_->rank(), total_slots, total_slots / ds41::tp2::kNumLayers,
                         total_slots % ds41::tp2::kNumLayers,
                         static_cast<unsigned long long>(avail_mib),
                         static_cast<unsigned long long>(tp2_display_carveout_.total_bytes() >> 20),
                         static_cast<unsigned long long>(tp2_display_carveout_.remaining_bytes() >> 20),
                         static_cast<unsigned long long>(std::max(own_budget.min_free_ram_mib, own_budget.target_headroom_mib)));
        } else {
            total_slots = ds41::tp2::kNumLayers * tp2_stage_a::residents_for_avg_cap(
                tp2_stage_a::resolve_tp2_avg_cap(env_avg_cap, default_avg_cap), resident_slot_bytes);
        }
        avg_cap = total_slots / ds41::tp2::kNumLayers;

        caps    = {};
        min_cap = 0u;
        max_cap = 0u;
        if (!tp2_stage_a::compute_stage_a_layer_caps_for_total(
                total_slots, caps, min_cap, max_cap, offload_spec.min_layer_cap, cap_profile)) {
            if (err_out) *err_out = "compute_stage_a_layer_caps_for_total failed";
            return false;
        }

        if (without_rotation_if(ds41::tp2::rotate_slots_refusal(writable, compact_file, prefill_stream, no_lock_limit, min_cap, places_for_misses))) continue;
        fixed_caps = caps;
        for (uint32_t& c : fixed_caps) c -= writable;

        slab_bytes                      = {};
        active_slabs                    = 0u;
        total_resident_bytes            = 0ULL;
        planned_carveout_resident_bytes = 0ULL;

        if (is_mode_a) {
            for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
                total_resident_bytes += static_cast<uint64_t>(caps[l]) * resident_slot_bytes;
            }
            active_slabs = ds41::tp2::kNumLayers;
            if (tp2_display_carveout_.active() && tp2_display_carveout_.remaining_bytes() > 0ULL) {
                planned_carveout_resident_bytes = tp2_stage_a::plan_carveout_resident_bytes(
                    fixed_caps, resident_slot_bytes, tp2_display_carveout_.remaining_bytes());
            }
        } else {
            if (!ds41::tp2::plan_mode_b_layer_slab_sizes(caps, slot_bytes, slab_bytes, &active_slabs)) {
                if (err_out) *err_out = "plan_mode_b_layer_slab_sizes failed (slab > 1 GiB)";
                return false;
            }
            for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
                for (uint32_t k = 0u; k < ds41::tp2::kMaxSlabsPerLayer; ++k) {
                    total_resident_bytes += slab_bytes[l][k];
                }
            }
        }

        // Fail-closed RAM pre-check against live MemAvailable + hard OS floor (>= 3072 MiB)
        // BEFORE cudaMalloc / cuMemCreate so tight-RAM boots never OOM and emit exact DS41_TP2_AVG_CAP guidance.
        // Any resident bytes backed by GB10 Display Carve-Out sit outside Linux MemTotal and are subtracted!
        uint32_t    rec_avg_cap = avg_cap;
        std::string no_room;
        if (!tp2_stage_a::check_tp2_mem_budget(
                avail_mib, min_free_ram_mib_, total_resident_bytes, aux_tp2_bytes + whole_pages,
                resident_slot_bytes, avg_cap, &rec_avg_cap, &no_room, planned_carveout_resident_bytes, engram_later_bytes, auto_headroom_mib)) {
            if (without_rotation_if("does not fit into the free memory with this DS41_TP2_AVG_CAP")) continue; // fewer layers may fit into the display memory
            if (err_out) *err_out = no_room;
            return false;
        }
        if (writable == 0u) break;
        if (ahead_slab_bytes > 0ULL && !room_for(ahead_bytes)) {
            (void)without_rotation_if("leaves no room for reading ahead");
        } else if (alloc_writable_slabs(writable, slot_bytes)) {
            break;
        } else {
            const auto fb = ds41::tp2::drop_writable_slabs_and_refresh_mem(
                tp2_writable_slabs_, avail_mib, read_host_mem_available_mib_cqsp64);
            if (fb == ds41::tp2::WritableFallbackStatus::CleanupFailed) {
                mark_teardown_quarantined();
                if (err_out) *err_out = "DS41_TP1_ROTATE_SLOTS: failed to release drive-writable slabs cleanly after allocation failure";
                return false;
            }
            if (fb == ds41::tp2::WritableFallbackStatus::MemRefreshFailed) {
                if (err_out) *err_out = "DS41_TP1_ROTATE_SLOTS: MemAvailable could not be read from /proc/meminfo after freeing drive-writable slabs";
                return false;
            }
            (void)without_rotation_if("needs memory for the drive that the driver did not give");
        }
    }

    if (ahead_slab_bytes > 0ULL && !room_for(ahead_bytes)) {
        read_ahead       = tp2_stage_a::ReadAheadPlan{};
        tp2_router_pred_ = ds41::router_pred::Config{};
        std::fprintf(stderr, "[ds41_tp2] rank=%d next-layer read-ahead off: no room for its %llu MiB\n",
                     weights_->rank(), static_cast<unsigned long long>(ahead_bytes >> 20));
    }

    // The slabs below take nearly every free 2 MiB page of the node. The pages for what comes later are set aside first:
    // the staging slabs, the context memory that is not mapped yet and the buffers of the first requests.
    struct HeldPages {
        Ds41Tp4Runtime& rt;
        ~HeldPages() { if (!rt.teardown_quarantined_) rt.kv_pool_.vmm_drop_held_pages(); }
    } held_pages{*this};
    if (const uint64_t first_use_mib = tp2_stage_a::resolve_clamped_u32_env(
            std::getenv("DS41_TP2_HOLD_MIB"), tp2_stage_a::kDefaultHoldMiB, 0u, 8192u);
        first_use_mib != 0ULL && kv_pool_.vmm_enabled()) {
        const auto     t0     = std::chrono::steady_clock::now();
        const uint64_t kv     = kv_pool_.vmm_state().reserved_va_bytes() - kv_pool_.vmm_state().physical_mapped_bytes();
        const uint64_t wanted = kv + aux_slots * slot_bytes + ahead_bytes + (first_use_mib << 20);
        // Every page with a handle of its own needs a table. Slabs take about 1.3 % more memory than their
        // size, 1.1 GiB on one Spark (measured on pages that hold_free() sorted).
        const uint64_t extra  = whole_pages + (sort_slots ? 1ULL << 30 : 0ULL) + wanted / ds41::page_kinds::kPageBytes * ds41::page_kinds::kHandleBytes;
        const size_t   held   = kv_pool_.vmm_hold_pages(static_cast<size_t>(tp2_stage_a::hold_bytes_above_floor(
            avail_mib, min_free_ram_mib_, total_resident_bytes + extra, planned_carveout_resident_bytes, wanted)));
        std::fprintf(stderr, "[ds41_tp2] rank=%d holds %zu of %llu MiB for later requests while the experts get their memory (%.0f ms)\n",
                     weights_->rank(), held >> 20, static_cast<unsigned long long>(wanted >> 20),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    if (is_mode_a) {
        // Mode A (`HybridCudaMallocHostNuma`): allocate one contiguous GPU resident slab per layer
        // (`fixed_caps[l] * resident_slot_bytes`), suballocating from GB10 Display Carve-Out FIRST when a layer
        // fits in remaining carve-out capacity, and falling back to standard `cudaMalloc` otherwise.
        struct SortedPages {
            Ds41Tp4Runtime& rt;
            ~SortedPages() { if (!ds41::page_kinds::give_back_rest()) rt.mark_teardown_quarantined(); } // the GPU may not answer any more
        } sorted_pages{*this};
        if (sort_slots && !ds41::page_kinds::hold_free(min_free_ram_mib_, weights_->rank())) {
            if (err_out) *err_out = "DS41_PAGE_KINDS: memory could not be given back";
            return false;
        }
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            const uint64_t layer_bytes = static_cast<uint64_t>(fixed_caps[l]) * resident_slot_bytes;
            if (layer_bytes == 0ULL) continue;
            ds41::gb10_carveout::DisplayCarveoutSlice co_slice{};
            if (tp2_display_carveout_.active() &&
                tp2_display_carveout_.suballocate(
                    layer_bytes,
                    ds41::gb10_carveout::CarveoutCachePolicy::GpuCacheableYes,
                    co_slice,
                    ds41::gb10_carveout::kCarveoutDefaultSubAlign)) {
                tp2_resident_cuda_ptrs_[l]     = static_cast<uint8_t*>(co_slice.ptr);
                tp2_resident_from_carveout_[l] = true;
                tp2_carveout_resident_bytes_  += layer_bytes;
                continue;
            }
            void* dev_ptr = nullptr;
            if (!ds41::page_kinds::device_malloc(&dev_ptr, static_cast<size_t>(layer_bytes)) || !dev_ptr) {
                if (err_out) *err_out = "Failed allocating Mode A cudaMalloc resident slab for layer " + std::to_string(l);
                return false;
            }
            tp2_resident_cuda_ptrs_[l]     = static_cast<uint8_t*>(dev_ptr);
            tp2_resident_from_carveout_[l] = false;
        }
        if (!ds41::page_kinds::give_back_rest()) {
            if (err_out) *err_out = "DS41_PAGE_KINDS: memory could not be given back";
            return false;
        }
        if (sort_slots) {
            std::fprintf(stderr, "[ds41_memory] rank=%d expert slots: %d of %td slabs came right after enough pages of one kind went back, now %llu MiB are free\n", weights_->rank(), ds41::page_kinds::sorted_mallocs(),
                         std::count(tp2_resident_from_carveout_.begin(), tp2_resident_from_carveout_.end(), false), static_cast<unsigned long long>(read_host_mem_available_mib_cqsp64()));
        }
    } else {
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            for (uint32_t k = 0u; k < ds41::tp2::kMaxSlabsPerLayer; ++k) {
                if (slab_bytes[l][k] == 0ULL) continue;
                if (!tp2_resident_slabs_[l][k].alloc(
                        static_cast<size_t>(slab_bytes[l][k]), /*zero_init=*/false, /*for_uring_register=*/true)) {
                    if (err_out) {
                        *err_out = "Failed allocating Mode B HOST_NUMA VMM resident slab for layer " +
                                   std::to_string(l) + " sub=" + std::to_string(k);
                    }
                    return false;
                }
            }
        }
    }

    if (!kv_pool_.vmm_drop_held_pages()) {
        if (err_out) *err_out = "The driver did not take back the memory pages held for later requests";
        return false;
    }

    if (!tp2_staging_slab_.alloc(
            static_cast<size_t>(tp2_staging_slots_) * static_cast<size_t>(slot_bytes),
            /*zero_init=*/false, /*for_uring_register=*/true)) {
        if (err_out) *err_out = "Failed allocating HOST_NUMA demand staging slab";
        return false;
    }
    for (uint32_t b = 0u; b < ds41::tp2::kPrefillScratchBanks; ++b) {
        if (!tp2_prefill_bank_slabs_[b].alloc(
                static_cast<size_t>(tp2_prefill_own_slots_) * static_cast<size_t>(slot_bytes),
                /*zero_init=*/false, /*for_uring_register=*/true)) {
            if (err_out) *err_out = "Failed allocating HOST_NUMA prefill cold bank slab";
            return false;
        }
    }
    if (!tp2_pad_slab_.alloc(ds41::tp2::kPageBytes, /*zero_init=*/true, /*for_uring_register=*/true)) {
        if (err_out) *err_out = "Failed allocating 4 KiB mod-8 pad slab";
        return false;
    }
    if (read_ahead.max_guesses > 0u &&
        !tp2_probation_slab_.alloc(static_cast<size_t>(ahead_slab_bytes), /*zero_init=*/false, /*for_uring_register=*/true)) {
        if (err_out) *err_out = "Failed allocating HOST_NUMA read-ahead slab";
        return false;
    }

    // Coherent GPU<->CPU doorbell, split slot pointer tables, and GPU watchdog fault latch via cudaHostAllocMapped
    if (!check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&tp2_doorbell_host_),
                                  sizeof(ds41::tp2::Tp2DoorbellAbi), cudaHostAllocMapped),
                    "tp2_doorbell_host", err_out) ||
        !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&tp2_doorbell_dev_),
                                             tp2_doorbell_host_, 0),
                    "tp2_doorbell_dev", err_out) ||
        !check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&tp2_slot_table_host_),
                                  sizeof(ds41::tp2::Tp2SplitSlotTable), cudaHostAllocMapped),
                    "tp2_slot_table_host", err_out) ||
        !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&tp2_slot_table_dev_),
                                             tp2_slot_table_host_, 0),
                    "tp2_slot_table_dev", err_out) ||
        !check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&tp2_gpu_fault_host_),
                                  sizeof(uint32_t), cudaHostAllocMapped),
                    "tp2_gpu_fault_host", err_out) ||
        !check_cuda(cudaHostGetDevicePointer(reinterpret_cast<void**>(&tp2_gpu_fault_dev_),
                                             tp2_gpu_fault_host_, 0),
                    "tp2_gpu_fault_dev", err_out)) {
        return false;
    }
    new (tp2_doorbell_host_) ds41::tp2::Tp2DoorbellAbi{};
    new (tp2_slot_table_host_) ds41::tp2::Tp2SplitSlotTable{};
    __atomic_store_n(tp2_gpu_fault_host_, ds41::tp2::kTp2FaultNone, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();

    // Device & pinned scratch for TP=2 Split-MoE decode and prefill cold bank sweeps
    auto alloc_dev_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), bytes), tag, err_out)) return false;
        return check_cuda(cudaMemset(*ptr, 0, bytes), tag, err_out);
    };
    auto alloc_pin = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        return check_cuda(cudaHostAlloc(reinterpret_cast<void**>(ptr), bytes, cudaHostAllocDefault), tag, err_out);
    };

    const size_t mask_bytes = (static_cast<size_t>(std::max(cfg_.max_batch_tokens, 1)) + 3u) & ~static_cast<size_t>(3u);

    tp2_promo_late_  = ds41::tp2_split_moe::promo_stream_on(is_mode_a, weights_->world_size(), std::getenv("DS41_TP2_PROMO_STREAM"));
    tp2_cold_beside_ = ds41::tp2_split_moe::cold_beside_on(is_mode_a, weights_->world_size(), std::getenv("DS41_TP2_COLD_BESIDE"));
    tp2_promo_in_wait_ = 0; // no setting turns the held copies on: this version of them can lose a copy
    if (!alloc_dev_z(&d_tp2_work_ctrs_,     12u * sizeof(uint32_t), "d_tp2_work_ctrs") ||
        !alloc_dev_z(&d_tp2_combine_,       sizeof(ds41::tp2_split_moe::Tp2CombineState), "d_tp2_combine") ||
        (strip_ctr_bytes != 0ULL && !alloc_dev_z(&d_tp2_strip_ctrs_, strip_ctr_bytes, "d_tp2_strip_ctrs")) ||
        !alloc_dev_z(&d_tp2_req_seq_,       sizeof(uint64_t), "d_tp2_req_seq") ||
        !alloc_dev_z(&d_tp2_wait_req_,      sizeof(uint32_t), "d_tp2_wait_req") ||
        !alloc_dev_z(&d_tp2_promo_barrier_, ds41::tp2_split_moe::kTp2PromoCtrWords * sizeof(uint32_t),
                     "d_tp2_promo_barrier") ||
        !alloc_dev_z(&d_tp2_promo_orders_,  sizeof(ds41::tp2_split_moe::PromoOrders), "d_tp2_promo_orders") ||
        !alloc_dev_z(&d_tp2_hot_ei_map_,    static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_tp2_hot_ei_map") ||
        !alloc_dev_z(&d_tp2_cold_ei_map_,   static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_tp2_cold_ei_map") ||
        !alloc_dev_z(&d_tp2_cold_eids_,     static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_tp2_cold_eids") ||
        !alloc_dev_z(&d_tp2_num_hot_,          sizeof(int32_t), "d_tp2_num_hot") ||
        !alloc_dev_z(&d_tp2_num_cold_,         sizeof(int32_t), "d_tp2_num_cold") ||
        !alloc_dev_z(&d_tp2_num_misses_,       kNumLayers * sizeof(int32_t), "d_tp2_num_misses") ||
        !alloc_dev_z(&d_tp2_hot_active_ptrs_,  static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*), "d_tp2_hot_active_ptrs") ||
        !alloc_dev_z(&d_tp2_cold_active_ptrs_, static_cast<size_t>(kNumRoutedExperts) * sizeof(const uint8_t*), "d_tp2_cold_active_ptrs") ||
        !alloc_dev_z(&d_tp2_step_id_dev_,      sizeof(uint64_t), "d_tp2_step_id_dev") ||
        !alloc_dev_z(&d_tp2_tok_cold_mask_,    mask_bytes, "d_tp2_tok_cold_mask") ||
        !alloc_dev_z(&d_tp2_partials_,         partials_bytes, "d_tp2_partials") ||
        (tp2_router_pred_.enabled &&
         !alloc_dev_z(&d_tp2_pred_raw_, ds41::router_pred::raw_bytes(tp2_router_pred_.one_kernel()),
                      "d_tp2_pred_raw")) ||
        (tp2_router_pred_.gate4 &&
         !alloc_dev_z(&d_tp2_pred_gate4_, tp2_router_pred_.gate4_layers() * ds41::guess_gate::kLayerBytes, "d_tp2_pred_gate4")) ||
        (tp2_router_pred_.learn &&
         !alloc_dev_z(&d_tp2_pred_correction_, sizeof(ds41::router_pred::Correction), "d_tp2_pred_correction")) ||
        !alloc_dev_z(&d_tp2_pf_ei_map_,        2u * static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "d_tp2_pf_ei_map") ||
        !alloc_dev_z(&d_tp2_pf_num_sub_,       2u * sizeof(int32_t), "d_tp2_pf_num_sub") ||
        !alloc_dev_z(&d_tp2_pf_slot_ptrs_,     2u * static_cast<size_t>(kNumRoutedExperts) * sizeof(uint8_t*), "d_tp2_pf_slot_ptrs") ||
        !alloc_pin(&h_tp2_pf_num_active_,      sizeof(int32_t), "h_tp2_pf_num_active") ||
        !alloc_pin(&h_tp2_pf_active_exp_,      static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "h_tp2_pf_active_exp") ||
        !alloc_pin(&h_tp2_pf_expert_offs_,     static_cast<size_t>(kNumRoutedExperts + 1) * sizeof(int32_t), "h_tp2_pf_expert_offs") ||
        !alloc_pin(&h_tp2_pf_ei_map_,          3u * static_cast<size_t>(kNumRoutedExperts) * sizeof(int32_t), "h_tp2_pf_ei_map") ||
        !alloc_pin(&h_tp2_pf_num_sub_,         2u * kTp2MaxWaveLaunches * sizeof(int32_t), "h_tp2_pf_num_sub") ||
        !alloc_pin(&h_tp2_pf_slot_ptrs_,    2u * static_cast<size_t>(kNumRoutedExperts) * sizeof(uint8_t*), "h_tp2_pf_slot_ptrs") ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_pf_bank_ev_[0], cudaEventDisableTiming), "tp2_pf_bank_ev[0]", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_pf_bank_ev_[1], cudaEventDisableTiming), "tp2_pf_bank_ev[1]", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_promo_ev_[0], cudaEventDisableTiming), "tp2_promo_ev[0]", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_promo_ev_[1], cudaEventDisableTiming), "tp2_promo_ev[1]", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_promo_ev_[2], cudaEventDisableTiming), "tp2_promo_ev[2]", err_out) ||
        !check_cuda(cudaEventCreateWithFlags(&tp2_promo_ev_[3], cudaEventDisableTiming), "tp2_promo_ev[3]", err_out) ||
        ((tp2_promo_late_ || tp2_cold_beside_) &&
         !check_cuda(cudaStreamCreateWithFlags(&s_promo_, cudaStreamNonBlocking), "tp2 promotion stream", err_out))) {
        return false;
    }

    // Build flat DS41EXPB offset & disk-slot lookup tables
    const size_t total_exp = static_cast<size_t>(ds41::tp2::kNumLayers) * ds41::tp2::kNumExperts;
    tp2_expb_byte_offsets_.assign(total_exp, 0ULL);
    tp2_expb_disk_slots_.assign(total_exp, 0u);
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        for (uint32_t e = 0u; e < ds41::tp2::kNumExperts; ++e) {
            const size_t flat = static_cast<size_t>(l) * ds41::tp2::kNumExperts + e;
            tp2_expb_byte_offsets_[flat] = tp2_expb_index_.byte_offset_of[l][e];
            tp2_expb_disk_slots_[flat]   = tp2_expb_index_.disk_slot_of[l][e];
        }
    }

    // Configure Mode A (HybridCudaMallocHostNuma) or Mode B (DirectHostNumaVmm) pool backing
    tp2_pool_backing_ = ds41::tp2::Tp2PoolBacking{};
    tp2_pool_backing_.mode                  = tp2_pool_mode_;
    tp2_pool_backing_.slot_bytes            = slot_bytes;
    tp2_pool_backing_.file_data_offset      = tp2_expb_index_.hdr.data_offset;
    tp2_pool_backing_.disk_slot_of          = tp2_expb_disk_slots_.data();
    tp2_pool_backing_.expert_byte_offset_of = tp2_expb_byte_offsets_.data();
    tp2_pool_backing_.demand_staging_base   = tp2_staging_slab_.bytes_ptr();
    tp2_pool_backing_.demand_staging_slots  = tp2_staging_slots_;
    tp2_pool_backing_.prefill_bank_slots    = tp2_prefill_bank_slots_;
    if (is_mode_a) {
        tp2_pool_backing_.resident_compact       = compact_slots;
        tp2_pool_backing_.demand_staging_buf_idx = tp2_stage_a::kModeAStagingBufIdx;
        tp2_pool_backing_.resident_is_device_mem = true;
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            tp2_pool_backing_.resident_layer_bases[l] = tp2_resident_cuda_ptrs_[l];
        }
        if (!plan_tp2_ws_loan(caps, total_slots, ws_loan_slots, cap_profile, resident_slot_bytes, err_out)) return false;
    } else {
        tp2_pool_backing_.demand_staging_buf_idx = tp2_stage_a::mode_b_staging_buf_idx(slot_bytes);
        tp2_pool_backing_.resident_is_device_mem = false;
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            for (uint32_t k = 0u; k < ds41::tp2::kMaxSlabsPerLayer; ++k) {
                tp2_pool_backing_.direct_vmm_slabs[l][k] =
                    tp2_resident_slabs_[l][k] ? tp2_resident_slabs_[l][k].bytes_ptr() : nullptr;
            }
        }
    }

    // Register fixed buffers and initialize primary decode io_uring engine (7 ms APST keepalive)
    std::vector<ds41::tp2::RegisteredBufDesc> decode_bufs;
    uint16_t decode_pad_buf_idx = tp2_stage_a::mode_b_pad_buf_idx(slot_bytes);
    tp2_overflow_staging_slots_ = 0u;
    if (is_mode_a) {
        if (!tp2_stage_a::build_mode_a_registered_buffers(
                tp2_staging_slab_, tp2_pad_slab_, decode_bufs)) {
            if (err_out) *err_out = "Failed building Mode A registered buffer list";
            return false;
        }
        decode_pad_buf_idx = tp2_stage_a::kModeAPadBufIdx;
        // Zero-RAM overflow demand staging: register idle prefill cold-bank slabs as
        // compute-only (NO_ADMIT) decode overflow slots (indices 2..3).
        for (uint32_t b = 0u; b < ds41::tp2::kPrefillScratchBanks; ++b) {
            if (tp2_prefill_bank_slabs_[b] && tp2_prefill_own_slots_ > 0u) {
                const uint16_t bidx = static_cast<uint16_t>(decode_bufs.size());
                decode_bufs.push_back(ds41::tp2::RegisteredBufDesc{
                    const_cast<void*>(tp2_prefill_bank_slabs_[b].data()),
                    tp2_prefill_bank_slabs_[b].requested_bytes()});
                tp2_pool_backing_.overflow_staging_bases[b]          = tp2_prefill_bank_slabs_[b].bytes_ptr();
                tp2_pool_backing_.overflow_staging_slots_per_bank[b] = tp2_prefill_own_slots_;
                tp2_pool_backing_.overflow_staging_buf_idxs[b]       = bidx;
                tp2_pool_backing_.overflow_staging_total_slots      += tp2_prefill_own_slots_;
            }
        }
        if (!ds41::tp2::validate_registered_buffers(decode_bufs, err_out)) {
            return false;
        }
        tp2_overflow_staging_slots_ = tp2_pool_backing_.overflow_staging_total_slots;
    } else {
        if (!tp2_stage_a::build_mode_b_registered_buffers(
                tp2_resident_slabs_, tp2_staging_slab_, tp2_pad_slab_, slot_bytes, decode_bufs)) {
            if (err_out) *err_out = "Failed building Mode B registered buffer list";
            return false;
        }
    }
    if (tp2_probation_slab_) {
        tp2_stage_a::attach_probation_slab(tp2_probation_slab_, decode_bufs, tp2_pool_backing_);
    }
    // The ring for misses, read-ahead and the drive-writable slots swap their memory, so each of the two io_uring rings below
    // knows all of it.
    constexpr uint16_t kPfStagingBufIdx = 3u;
    std::vector<ds41::tp2::RegisteredBufDesc> pf_writable_bufs;
    const size_t decode_bufs_without = decode_bufs.size();
    tp2_drive_cells_ = ds41::tp2::DriveCells{};
    if (writable > 0u) {
        std::vector<ds41::tp2::DriveCell> cells;
        const auto sweep_buf = [&] { return static_cast<uint16_t>(kPfStagingBufIdx + 1u + pf_writable_bufs.size()); };
        for (auto& slab : tp2_writable_slabs_) {
            const ds41::tp2::RegisteredBufDesc b{slab.bytes_ptr(), slab.requested_bytes()};
            ds41::tp2::append_cells(cells, slab.bytes_ptr(), static_cast<uint32_t>(b.bytes / slot_bytes), slot_bytes,
                                    static_cast<uint16_t>(decode_bufs.size()), sweep_buf());
            decode_bufs.push_back(b);
            pf_writable_bufs.push_back(b);
        }
        ds41::tp2::append_cells(cells, tp2_staging_slab_.bytes_ptr(), tp2_staging_slots_, slot_bytes,
                                tp2_pool_backing_.demand_staging_buf_idx, kPfStagingBufIdx);
        if (tp2_probation_slab_) {
            ds41::tp2::append_cells(cells, tp2_probation_slab_.bytes_ptr(), tp2_pool_backing_.probation_slots, slot_bytes,
                                    tp2_pool_backing_.probation_buf_idx, sweep_buf());
            pf_writable_bufs.push_back({tp2_probation_slab_.data(), tp2_probation_slab_.requested_bytes()});
        }
        if (!tp2_drive_cells_.init(writable, tp2_staging_slots_, tp2_pool_backing_.probation_slots, std::move(cells)) ||
            !ds41::tp2::validate_registered_buffers(decode_bufs, err_out)) {
            if (err_out && err_out->empty()) *err_out = "DS41_TP1_ROTATE_SLOTS: its slots do not fit together";
            return false;
        }
        tp2_pool_backing_.cells = &tp2_drive_cells_;
    }
    ds41::tp2::Tp2NvmeEngineConfig dec_ucfg{};
    dec_ucfg.enable_apst_keepalive = true;
    dec_ucfg.apst_keepalive_ms     = ds41::tp2::kApstKeepaliveMs; // 7 ms
    dec_ucfg.drive                 = ds41::tp2::read_drive_command_map(tp2_experts_fd_);
    const char* why_plain          = nullptr;
    dec_ucfg.align_bytes           = ds41::tp2::resolve_aligned_reads(
        weights_->world_size(), std::getenv("DS41_OFFLOAD_ALIGNED_READS"), dec_ucfg.drive, &why_plain);
    std::fprintf(stderr, "[ds41_tp2_nvme] rank=%d reads: at most %u KiB per drive command, expert file in %zu extents, %s%s%s\n",
                 weights_->rank(), dec_ucfg.drive.command_bytes / 1024u, dec_ucfg.drive.borders.size() + 1u,
                 dec_ucfg.align_bytes > 0u ? "aligned" : "plain", why_plain != nullptr ? ": " : "", why_plain != nullptr ? why_plain : "");
    const bool ahead_tail = ds41::tp2::resolve_read_ahead_tail(std::getenv("DS41_OFFLOAD_READ_AHEAD_TAIL"), tp_policy_.read_ahead_tail);
    if (ahead_tail) dec_ucfg.read_ahead_chunks = ds41::tp2::kReadAheadTailChunks;

    // Initialize primary decode and isolated prefill cold-bank io_uring engines (shared read-only O_DIRECT fd).
    // If the prefill ring refuses the extra rotation slabs after the decode ring accepted them, open_rings_with_cells()
    // closes and reopens the decode ring with its original buffer list before retrying the prefill ring.
    std::vector<ds41::tp2::RegisteredBufDesc> pf_bufs = {
        {tp2_prefill_bank_slabs_[0].data(), tp2_prefill_bank_slabs_[0].requested_bytes()},
        {tp2_prefill_bank_slabs_[1].data(), tp2_prefill_bank_slabs_[1].requested_bytes()},
        {tp2_pad_slab_.data(),              tp2_pad_slab_.requested_bytes()},
    };
    if (pf_banks.borrowed > 0u) {
        pf_bufs.push_back({tp2_staging_slab_.data(), tp2_staging_slab_.requested_bytes()});
    }
    ds41::tp2::Tp2NvmeEngineConfig pf_ucfg{};
    pf_ucfg.enable_apst_keepalive = false;
    pf_ucfg.drive                 = dec_ucfg.drive;
    pf_ucfg.align_bytes           = dec_ucfg.align_bytes;
    if (prefill_stream) {
        pf_ucfg.read_ahead_chunk_bytes = ds41::tp2::kStreamChunkBytes;
        pf_ucfg.read_ahead_chunks      = ds41::tp2::kStreamWindowBytes / ds41::tp2::kStreamChunkBytes;
        pf_ucfg.read_ahead_budget      = false;
    }
    const std::vector<ds41::tp2::RegisteredBufDesc> no_extra_bufs;
    const auto ring_res = ds41::tp2::open_rings_with_cells(
        tp2_drive_cells_,
        decode_bufs,
        decode_bufs_without,
        pf_bufs,
        pf_banks.borrowed > 0u ? pf_writable_bufs : no_extra_bufs,
        [&] {
            return tp2_uring_.init(dec_ucfg,
                                   ds41::tp2::create_linux_uring_backend(),
                                   decode_bufs,
                                   decode_pad_buf_idx,
                                   tp2_pad_slab_.data(),
                                   tp2_experts_fd_,
                                   tp2_experts_fd_,
                                   &tp2_arbiter_);
        },
        [&] {
            tp2_uring_.shutdown();
            return !tp2_uring_.buffers_quarantined();
        },
        [&] {
            return tp2_prefill_uring_.init(pf_ucfg,
                                           ds41::tp2::create_linux_uring_backend(),
                                           pf_bufs,
                                           /*pad_buf_index=*/2u,
                                           tp2_pad_slab_.data(),
                                           tp2_experts_fd_,
                                           /*keepalive_fd=*/-1,
                                           &tp2_arbiter_);
        },
        [&] {
            tp2_prefill_uring_.shutdown();
            return !tp2_prefill_uring_.buffers_quarantined();
        });
    if (ring_res != ds41::tp2::RingPairResult::Ok) {
        if (ring_res == ds41::tp2::RingPairResult::PrimaryQuarantined ||
            ring_res == ds41::tp2::RingPairResult::SecondaryQuarantined) {
            mark_teardown_quarantined();
        }
        if (err_out) {
            const char* const pfx = writable > 0u ? "DS41_TP1_ROTATE_SLOTS: " : "";
            switch (ring_res) {
                case ds41::tp2::RingPairResult::PrimaryQuarantined:
                    *err_out = std::string(pfx) + "primary NVMe io_uring engine did not release registered buffers cleanly";
                    break;
                case ds41::tp2::RingPairResult::SecondaryQuarantined:
                    *err_out = std::string(pfx) + "prefill cold-bank NVMe io_uring engine did not release registered buffers cleanly";
                    break;
                case ds41::tp2::RingPairResult::PrimaryReopenFailed:
                    *err_out = std::string(pfx) + "failed reopening primary NVMe io_uring engine without slot buffers";
                    break;
                case ds41::tp2::RingPairResult::PrimaryFailed:
                    *err_out = writable > 0u && !tp2_drive_cells_.may_swap()
                        ? "DS41_TP1_ROTATE_SLOTS: failed initializing primary NVMe io_uring engine after fallback"
                        : "Failed initializing primary NVMe io_uring engine";
                    break;
                case ds41::tp2::RingPairResult::SecondaryFailed:
                    *err_out = writable > 0u && !tp2_drive_cells_.may_swap()
                        ? "DS41_TP1_ROTATE_SLOTS: failed initializing prefill cold-bank io_uring engine after fallback"
                        : "Failed initializing prefill cold-bank io_uring engine";
                    break;
                case ds41::tp2::RingPairResult::Ok:
                    break;
            }
            if (!no_lock_limit &&
                ring_res != ds41::tp2::RingPairResult::PrimaryQuarantined &&
                ring_res != ds41::tp2::RingPairResult::SecondaryQuarantined) {
                *err_out += ". Check ulimit -l. The drive buffers need unlimited locked memory.";
            }
        }
        return false;
    }

    // Preload initial resident experts (disk_slot < cap[L]) sequentially per layer & compute lockstep digest
    const auto t_pre0 = std::chrono::steady_clock::now();
    bool preload_ok = false;
    if (is_mode_a) {
        preload_ok = tp2_stage_a::preload_mode_a_residency_from_expb(
            tp2_expb_index_,
            caps,
            static_cast<uint32_t>(cfg_.max_batch_tokens),
            tp2_uring_,
            tp2_pool_backing_,
            *tp2_slot_table_host_,
            tp2_cache_dir_,
            tp2_residency_digest_u64_,
            [this](uint8_t* dst, const uint8_t* src_staging, size_t bytes) -> bool {
                for (const auto& slab : tp2_writable_slabs_) { // memory of the host, only if io_uring did not take it
                    const uintptr_t offset = reinterpret_cast<uintptr_t>(dst) - reinterpret_cast<uintptr_t>(slab.bytes_ptr());
                    if (offset >= slab.requested_bytes()) continue;
                    if (bytes > slab.requested_bytes() - offset) return false;
                    std::memcpy(dst, src_staging, bytes);
                    return true;
                }
                return cudaMemcpy(dst, src_staging, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
            },
            err_out, eviction);
    } else {
        preload_ok = tp2_stage_a::preload_mode_b_residency_from_expb(
            tp2_expb_index_,
            caps,
            static_cast<uint32_t>(cfg_.max_batch_tokens),
            tp2_uring_,
            tp2_pool_backing_,
            *tp2_slot_table_host_,
            tp2_cache_dir_,
            tp2_residency_digest_u64_,
            err_out, eviction);
    }
    if (!preload_ok) {
        return false;
    }
    tp2_residency_digest_u64_ = ds41::tp2_ws::fold_split(tp2_residency_digest_u64_, tp2_pool_backing_.loan_count);
    const double preload_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pre0).count();
    // Not right after the slabs were allocated: for some seconds the driver still cleans what went back.
    if (is_mode_a && ds41::page_kinds::switch_from_env(weights_->world_size()).weights()) {
        std::vector<ds41::page_kinds::Span> layers;
        for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
            if (!tp2_resident_cuda_ptrs_[l] || tp2_resident_from_carveout_[l]) continue;
            layers.push_back({reinterpret_cast<size_t>(tp2_resident_cuda_ptrs_[l]), static_cast<size_t>(fixed_caps[l]) * static_cast<size_t>(resident_slot_bytes), static_cast<int>(l)});
        }
        if (!ds41::page_kinds::log_speed(layers, weights_->rank(), "expert slots")) {
            mark_teardown_quarantined();
            if (err_out) *err_out = "DS41_PAGE_KINDS: the GPU does not answer";
            return false;
        }
    }

    tp2_few_guesses_chunk_ = false;
    tp2_few_guesses_rows_ = !prefill_stream || !tp_policy_.short_last_chunk ? 0 : static_cast<int>(
        tp2_stage_a::resolve_clamped_u32_env(std::getenv("DS41_PREFILL_FEW_GUESSES"), 0u, 0u, 16384u));
    if (tp2_few_guesses_rows_ > 0) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_PREFILL_FEW_GUESSES=%d\n", weights_->rank(), tp2_few_guesses_rows_);
    }

    // Mode B would need a copy between two host buffers, which CUDA does not queue on a stream, and the path
    // without waves (DS41_TP2_PREFILL_EID_WAVE=0) has no point where a slot is free. Both run without the seed.
    tp2_prefill_seed_max_ = (is_mode_a && ds41::tp2_wave_lm::env_tp2_prefill_eid_wave())
        ? ds41::tp2_wave_lm::parse_tp2_prefill_seed_env(std::getenv("DS41_TP2_PREFILL_SEED"), weights_->world_size())
        : 0u;
    tp2_seed_beside_chunk_ = false;
    tp2_seed_beside_rows_ = !prefill_stream || !tp_policy_.short_last_chunk || !tp2_promo_late_ || tp2_prefill_seed_max_ == 0u
        ? 0 : static_cast<int>(tp2_stage_a::resolve_clamped_u32_env(std::getenv("DS41_PREFILL_SEED_BESIDE"), 0u, 0u, 16384u));
    if (tp2_seed_beside_rows_ > 0) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_PREFILL_SEED_BESIDE=%d\n", weights_->rank(), tp2_seed_beside_rows_);
    }
    tp2_prefill_seed_rows_ = ds41::tp2_wave_lm::parse_tp2_prefill_seed_rows_env(
        std::getenv("DS41_TP2_PREFILL_SEED_ROWS"), weights_->world_size());
    tp2_new_chat_.init(tp2_prefill_seed_max_ > 0u && ds41::tp2::is_co_routed(eviction) &&
                       ds41::tp2::parse_tp2_new_chat_env(std::getenv("DS41_TP2_NEW_CHAT"), weights_->world_size()));
    tp2_prefill_seed_tag_ = ds41::tp2_wave_lm::prefill_seed_startup_tag(
        tp2_prefill_seed_max_, tp2_prefill_bank_slots_,
        !prefill_stream && ds41::tp2_wave_lm::env_tp2_prefill_bank0_prestream()); // as in tp2_bulk_cold()
    tp2_prefill_seed_tag_ = ds41::tp2_wave_lm::short_last_chunk_startup_tag(tp2_prefill_seed_tag_, tp2_few_guesses_rows_, tp2_seed_beside_rows_);

    // Initialize double-buffered PrefillColdBankController (never mutates decode cache LRU)
    ds41::tp2::PrefillBankConfig pf_cfg{};
    pf_cfg.slots_per_bank        = tp2_prefill_bank_slots_;
    pf_cfg.slot_bytes            = slot_bytes;
    pf_cfg.file_data_offset      = tp2_expb_index_.hdr.data_offset;
    pf_cfg.disk_slot_of          = tp2_expb_disk_slots_.data();
    pf_cfg.expert_byte_offset_of = tp2_expb_byte_offsets_.data();
    pf_cfg.bank_bases[0]         = tp2_prefill_bank_slabs_[0].bytes_ptr();
    pf_cfg.bank_bases[1]         = tp2_prefill_bank_slabs_[1].bytes_ptr();
    pf_cfg.bank_buf_indices[0]   = 0u;
    pf_cfg.bank_buf_indices[1]   = 1u;
    pf_cfg.borrowed_slots        = pf_banks.borrowed;
    pf_cfg.borrowed_buf_index    = kPfStagingBufIdx;
    for (uint32_t b = 0u; b < ds41::tp2::kPrefillScratchBanks && pf_banks.borrowed > 0u; ++b) {
        pf_cfg.borrowed_bases[b] = tp2_staging_slab_.bytes_ptr() + static_cast<uint64_t>(b) * pf_banks.borrowed * slot_bytes;
    }
    // With DS41_TP1_ROTATE_SLOTS only the stream borrows from the ring for misses, because only it asks where the slots are now.
    ds41::tp2::PrefillBankConfig ctrl_cfg = pf_cfg;
    if (writable > 0u) {
        ctrl_cfg.slots_per_bank -= ctrl_cfg.borrowed_slots;
        ctrl_cfg.borrowed_slots  = 0u;
    }
    if (!tp2_prefill_ctrl_.init(ctrl_cfg, &tp2_cache_dir_, &tp2_prefill_uring_, &tp2_arbiter_)) {
        if (err_out) *err_out = "Failed initializing PrefillColdBankController";
        return false;
    }
    if (prefill_stream && !init_tp2_prefill_stream(pf_cfg)) {
        if (err_out) *err_out = "Failed starting the expert stream of the prefill (DS41_PREFILL_STREAM)";
        return false;
    }

    // Initialize & start background Tp2NvmeProxy thread (owns tp2_uring_ exclusively from here on!)
    ds41::tp2::Tp2NvmeProxyConfig pcfg{};
    pcfg.rank          = static_cast<uint32_t>(weights_->rank());
    pcfg.lookahead_max      = read_ahead.max_guesses;
    pcfg.history_max        = read_ahead.history_max;
    pcfg.lookahead_whole    = tp2_router_pred_.enabled && tp2_router_pred_.whole;
    pcfg.lookahead_tail     = ahead_tail;
    pcfg.keep_guesses = ds41::tp2::keep_guesses_from_env(weights_->world_size(), std::getenv("DS41_OFFLOAD_KEEP_GUESSES"));
    pcfg.count_named        = tp2_router_pred_.mix && ds41::tp2::nvme_profile_env_enabled();
    pcfg.engram_wait_two    = tp_policy_.sharded_engram && tp2_engram_in_wait_ != 0;
    pcfg.movers_behind_bytes = ds41::tp2::rotate_behind_from_env(std::getenv("DS41_TP1_ROTATE_BEHIND_MIB"));
    pcfg.enable_role_major_pipeline =
        ds41::tp::expert_blob_form(slot_bytes).valid() &&
        env_flag_default_on("DS41_TP2_ROLE_MAJOR_PIPELINE");
    tp2_decode_doorbell_flags_ = ds41::tp2_split_moe::decode_doorbell_flags(
        pcfg.enable_role_major_pipeline, is_mode_a, weights_->world_size(), std::getenv("DS41_TP2_EARLY_PROMOTE"),
        tp2_promo_in_wait_ != 0);
    const char* idle = std::getenv("DS41_TP1_ROTATE_IDLE");
    tp2_rotate_idle_ = tp_policy_.rotate_idle && idle && std::strcmp(idle, "1") == 0 &&
        tp2_drive_cells_ && tp2_drive_cells_.may_swap() && !pcfg.movers_behind_bytes &&
        (tp2_decode_doorbell_flags_ & ds41::tp2::kTp2DoorbellFlagEarlyPromote) != 0u;
    if (tp2_rotate_idle_ && pcfg.keep_guesses) { // both leave experts in the cells of the misses
        if (err_out) *err_out = "DS41_TP1_ROTATE_IDLE=1 and DS41_OFFLOAD_KEEP_GUESSES=1 use the same buffers, choose one of them";
        return false;
    }
    if (idle && std::strcmp(idle, "1") == 0) std::fprintf(stderr, "[ds41_tp2] DS41_TP1_ROTATE_IDLE active=%d\n", int(tp2_rotate_idle_));
    if (!tp2_proxy_.init(pcfg,
                         &tp2_cache_dir_,
                         &tp2_uring_,
                         &tp2_arbiter_,
                         tp2_doorbell_host_,
                         /*slot_table=*/nullptr,
                         tp2_pool_backing_,
                         tp2_slot_table_host_,
                         comm_.ring_fault_host)) {
        if (err_out) *err_out = "Failed initializing Tp2NvmeProxy";
        return false;
    }
    if (!tp2_proxy_.start()) {
        if (err_out) *err_out = "Failed starting Tp2NvmeProxy background thread";
        return false;
    }

    if (d_tp2_pred_gate4_ != nullptr) {
        for (int target = 1; target < kNumLayers; ++target) {
            if (!tp2_router_pred_.predicts(target - 1, 1) || !weights_->has_layer(target) || !weights_->has_layer(target - 1)) continue;
            const LayerWeights& to = weights_->layer(target);
            const LayerWeights& from = weights_->layer(target - 1);
            // Guesses only happen for bf16 gates (guesses_layer).
            if (to.ffn_gate_weight.dtype != ds41::pack::DTYPE_BF16) continue;
            const bool norms = to.ffn_norm.dtype == ds41::pack::DTYPE_BF16 && from.ffn_norm.dtype == ds41::pack::DTYPE_BF16;
            if (!check_cuda(ds41::guess_gate::launch_build(
                                to.ffn_gate_weight.data, norms ? to.ffn_norm.data : nullptr, norms ? from.ffn_norm.data : nullptr,
                                d_tp2_pred_gate4_ + tp2_router_pred_.gate4_index(target) * ds41::guess_gate::kLayerBytes, stream_),
                            "4-bit router copy", err_out)) {
                return false;
            }
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "4-bit router copies", err_out)) return false;
    }

    tp2_pf_tma_ready_ = init_tp2_prefill_tma(caps);
    if (tp_policy_.shared_copy && ds41::parse_bool_with_default(std::getenv("DS41_PREFILL_SHARED_COPY"), false)) {
        std::vector<uint8_t*> refs;
        ds41::tp2_ws::Owner full;
        full.large = 1; // as in a shared pass
        if (tp2_join_on_ && share_max_parts_ > 1) {
            ds41::tp2_prefill_tma::shared_copy_refs(0, ds41::tp2_prefill_tma::kSharedCopyMinRows, full, tp2_shared_copy_range_, tp2_ws_slots_,
                tp2_pf_slot_index_, tp2_pool_backing_.resident_slot_stride(), tp2_copy_slots_, refs);
        }
        tp2_shared_copy_slots_ = refs.size();
        if (refs.empty()) {
            std::fprintf(stderr, "[ds41_tp2] WARNING: DS41_PREFILL_SHARED_COPY has no effect: needs DS41_PREFILL_SHARED, "
                         "DS41_PREFILL_JOIN_CHUNKS, DS41_PREFILL_COPY_COLD, DS41_TP2_WS_LOAN and free scratch memory\n");
        } else {
            std::fprintf(stderr, "[ds41_tp2] shared prefill passes copy cold experts to %zu scratch slots of %llu B\n", refs.size(),
                         static_cast<unsigned long long>(tp2_pool_backing_.resident_slot_stride()));
        }
    }
    tp2_group_ready_  = tp2_pf_tma_ready_ && init_tp2_groups();
    // It needs the slots of the stream, and the seed's reason not to run on Mode B holds here too.
    tp2_idle_.init(is_mode_a && tp2_pf_stream_.ready() && ds41::tp2::is_co_routed(eviction)
        ? ds41::tp2_idle::parse_per_layer(std::getenv("DS41_TP2_IDLE_LOAD"), weights_->world_size()) : 0u,
        tp2_pf_stream_.slot_count());
    nvme_offload_active_ = true;
    tp2_combine_tx_ = ds41::tp2_split_moe::combine_tx_on(weights_->world_size(), std::getenv("DS41_TP2_COMBINE_TX")) &&
                      comm_.decode_direct_mr_enabled && ds41::decode_moe_lpt::decode_direct_mr_enabled() && tp_policy_.direct_mr;
    // TP=2 NVMe offload decode runs eager by default unless DS41_TP2_CUDA_GRAPH=1 is set.
    cuda_graph_enabled_ = tp2_stage_a::effective_cuda_graph_enabled(
        cuda_graph_enabled_, true, std::getenv("DS41_TP2_CUDA_GRAPH"));

    std::fprintf(stderr,
                 "[ds41_tp2] rank=%d %s NVMe offload ready: avg_cap=%u (total_slots=%u %s, min=%u max=%u, slabs=%u, "
                 "o_direct=%d) staging=%u+%u prefill_bank=2x%u(%u borrowed) prefill_stream=%d prefill_tma=%d from %d rows prefill_join=%d partials_max_m=%d carveout=%llu/%llu MiB "
                 "preload=%.2fs residency_digest=0x%016llx cuda_graph=%d prefill_seed=%u from %d rows new_chat=%d idle_load=%u early_promote=%d promo_stream=%d promo_in_wait=%d cold_beside=%d combine_tx=%d doorbell_first=%d eviction=%s\n",
                 weights_->rank(), is_mode_a ? "Mode-A(cudaMalloc)" : "Mode-B(HOST_NUMA)",
                 avg_cap, total_slots, ds41::tp2_budget::cap_profile_name(cap_profile), min_cap, max_cap, active_slabs,
                 used_o_direct ? 1 : 0, tp2_staging_slots_, tp2_overflow_staging_slots_, tp2_prefill_bank_slots_, pf_banks.borrowed,
                 tp2_pf_stream_.ready() ? 1 : 0, tp2_pf_tma_ready_ ? 1 : 0, ds41::tp2_prefill_tma::env_min_rows(nvme_spec().inter_per_rank),
                 tp2_join_on_ ? 1 : 0, tp2_partials_max_m_,
                 static_cast<unsigned long long>(tp2_display_carveout_.used_bytes() >> 20),
                 static_cast<unsigned long long>(tp2_display_carveout_.total_bytes() >> 20),
                 preload_s,
                 static_cast<unsigned long long>(tp2_residency_digest_u64_),
                 cuda_graph_enabled_ ? 1 : 0, tp2_prefill_seed_max_, tp2_prefill_seed_rows_, tp2_new_chat_.on() ? 1 : 0, tp2_idle_.per_layer(),
                 (tp2_decode_doorbell_flags_ & ds41::tp2::kTp2DoorbellFlagEarlyPromote) != 0u ? 1 : 0,
                 tp2_promo_late_ ? 1 : 0, tp2_promo_in_wait_, tp2_cold_beside_ ? 1 : 0, tp2_combine_tx_ ? 1 : 0, offload_doorbell_first_ ? 1 : 0,
                 ds41::tp2::eviction_policy_name(eviction));
    if (tp2_proxy_.lookahead_enabled()) {
        std::fprintf(stderr,
                     "[ds41_tp2] rank=%d next-layer read-ahead on: up to %u experts per layer, %llu MiB, w2=%d reach=%d first=%d tail=%d gate4=%d learn=%d%s%s, guessed %s\n",
                     weights_->rank(), read_ahead.max_guesses, static_cast<unsigned long long>(ahead_bytes >> 20),
                     tp2_router_pred_.whole ? 1 : 0, tp2_router_pred_.two_layers ? 2 : 1, static_cast<int>(tp2_router_pred_.start),
                     pcfg.lookahead_tail ? 1 : 0, d_tp2_pred_gate4_ != nullptr ? 1 : 0, d_tp2_pred_correction_ != nullptr ? 1 : 0,
                     tp2_router_pred_.mix ? " mix=1" : "",
                     tp2_router_pred_.tile ? " tile=1" : "",
                     tp2_router_pred_.by_misses    ? "by the router of the next layer while experts are missing that past requests do not name, else from past requests (DS41_OFFLOAD_ROUTER_PRED=0: only those, DS41_TP2_LOOKAHEAD_MAX=0 turns it off)"
                     : read_ahead.history_max > 0u ? "from past requests (DS41_TP2_LOOKAHEAD_MAX=0 turns it off)"
                                             : "by the router of the next layer (DS41_OFFLOAD_ROUTER_PRED=0 turns it off)");
    }
    if (writable > 0u) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d DS41_TP1_ROTATE_SLOTS=%u: %u slots of each layer %s, %zu slabs, %llu MiB\n", weights_->rank(), writable, writable,
                     tp2_drive_cells_.may_swap() ? "can take an expert where it was read" : "lie in memory that io_uring did not accept, so experts are copied there as into the others",
                     tp2_writable_slabs_.size(), static_cast<unsigned long long>((uint64_t{ds41::tp2::kNumLayers} * writable * slot_bytes) >> 20));
    }
    if (cold_shield_cfg_.enabled) {
        std::fprintf(stderr,
                     "[ds41_tp2] rank=%d cold shield on: tau=%.3f per new cold expert at layer 0, %.3f at the last one "
                     "(DS41_TP2_COLD_SHIELD=0 turns it off)\n",
                     weights_->rank(), cold_shield_cfg_.tau_at(0), cold_shield_cfg_.tau_at(kNumLayers - 1));
    }
    return true;
}

void Ds41Tp4Runtime::release_tp2_ring_borrows(bool preserve_gpu_bufs) noexcept {
    if (!tp2_proxy_.is_initialized()) return;
    // GPU work in flight may still wait for a cold expert, so the streams drain while the proxy can serve them.
    // After a fault nothing is served any more: the abort wakes the waiters.
    bool drained = !preserve_gpu_bufs && !teardown_quarantined_ && !nvme_offload_is_faulted();
    for (cudaStream_t s : {stream_, s_aux_, s_promo_, s_mhc_, s_early_, s_w2_, comm_stream_, s_ckpt_}) {
        if (drained && s != nullptr) drained = cudaStreamSynchronize(s) == cudaSuccess;
    }
    if (!drained) {
        tp2_proxy_.abort_on_fault(ds41::tp2::NvmeFaultCode::Aborted);
        if (draft_expert_wait_.active()) weights_->draft_expert_store()->abort(preserve_gpu_bufs);
    }
    tp2_proxy_.stop_and_detach_ring();
    comm_.ring_fault_host = nullptr;
}

void Ds41Tp4Runtime::destroy_nvme_offload(bool preserve_gpu_bufs) noexcept {
    // 1. Drain any pending cross-layer pre-stream and stop proxy thread BEFORE shutting down rings!
    (void)drain_tp2_pf_prestream();
    tp2_overflow_staging_slots_ = 0u;
    tp2_lm_handoff_l20_active_  = false;
    tp2_prefill_seed_max_       = 0u;
    tp2_prefill_seed_tag_       = 0ULL;
    tp2_new_chat_.init(false);
    tp2_idle_.init(0u);
    tp2_ws_owner_ = {};

    if (preserve_gpu_bufs || nvme_offload_is_faulted()) {
        tp2_proxy_.abort_on_fault(ds41::tp2::NvmeFaultCode::Aborted);
    }
    tp2_proxy_.stop_and_detach(); // the doorbell and the tables are freed below

    if (tp2_decode_active_flag_) {
        tp2_decode_active_flag_ = false;
        tp2_arbiter_.exit_active_decode();
    }

    // 2. Shutdown both io_uring engines before releasing registered HOST_NUMA slabs
    if (tp2_wave_trace_ && preserve_gpu_bufs) tp2_trace_forget_events();
    tp2_wave_trace_.reset();
    tp2_pf_stream_.shutdown();
    tp2_prefill_uring_.shutdown();
    tp2_uring_.shutdown();

    const bool ring_quarantined =
        tp2_uring_.buffers_quarantined() ||
        tp2_prefill_uring_.buffers_quarantined();
    if (ring_quarantined) mark_teardown_quarantined();
    const bool quarantine_slabs = preserve_gpu_bufs || ring_quarantined;

    auto release_slab = [this, quarantine_slabs](ds41::tp2::Tp2HostNumaSlab& s) noexcept {
        if (s.is_quarantined()) {
            mark_teardown_quarantined();
            return;
        }
        if (!s) return;
        if (quarantine_slabs) {
            s.quarantine();
        } else if (!s.free()) {
            mark_teardown_quarantined();
        }
    };
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        if (tp2_resident_cuda_ptrs_[l] != nullptr) {
            if (!tp2_resident_from_carveout_[l] && !preserve_gpu_bufs) {
                (void)cudaFree(tp2_resident_cuda_ptrs_[l]);
            }
            tp2_resident_cuda_ptrs_[l]     = nullptr;
            tp2_resident_from_carveout_[l] = false;
        }
        for (uint32_t k = 0u; k < ds41::tp2::kMaxSlabsPerLayer; ++k) {
            release_slab(tp2_resident_slabs_[l][k]);
        }
    }
    tp2_carveout_resident_bytes_ = 0ULL;
    release_slab(tp2_staging_slab_);
    for (uint32_t b = 0u; b < ds41::tp2::kPrefillScratchBanks; ++b) {
        release_slab(tp2_prefill_bank_slabs_[b]);
    }
    release_slab(tp2_probation_slab_);
    for (auto& slab : tp2_writable_slabs_) release_slab(slab);
    release_slab(tp2_pad_slab_);
    if (tp2_engram_in_wait_ && weights_ && tp_policy_.sharded_engram) {
        std::fprintf(stderr, "[ds41_tp2] rank=%d L14 miss=%llu deadline=%llu aborted=%llu\n", weights_->rank(),
                     static_cast<unsigned long long>(early_stats_.l14_miss), static_cast<unsigned long long>(early_stats_.l14_deadline),
                     static_cast<unsigned long long>(early_stats_.l14_aborted));
        early_stats_.l14_miss = early_stats_.l14_deadline = early_stats_.l14_aborted = 0;
    }
    if (tp2_router_pred_.by_misses) {
        const ds41::router_pred::GuessSwitch& g = tp2_guess_switch_;
        std::fprintf(stderr, "[ds41_tp2] rank=%d guesses by the router in %llu of %llu decode passes, %llu changes\n", weights_ ? weights_->rank() : -1,
                     static_cast<unsigned long long>(g.by_router), static_cast<unsigned long long>(g.passes), static_cast<unsigned long long>(g.changes));
    }
    tp2_guess_switch_   = {};
    tp2_router_guesses_ = true;
    tp2_router_pred_ = ds41::router_pred::Config{};
    offload_doorbell_first_ = offload_doorbell_first_ran_ = false;
    cold_shield_cfg_ = ds41::cold_shield::Config{};

    auto freep = [preserve_gpu_bufs](auto*& p) noexcept {
        if (p) {
            if (!preserve_gpu_bufs) (void)cudaFree(p);
            p = nullptr;
        }
    };
    auto freeh = [preserve_gpu_bufs](auto*& p) noexcept {
        if (p) {
            if (!preserve_gpu_bufs) (void)cudaFreeHost(p);
            p = nullptr;
        }
    };

    for (int b = 0; b < 2; ++b) {
        if (tp2_pf_bank_ev_[b]) {
            if (!preserve_gpu_bufs) (void)cudaEventDestroy(tp2_pf_bank_ev_[b]);
            tp2_pf_bank_ev_[b] = nullptr;
        }
    }
    for (cudaEvent_t& ev : tp2_promo_ev_) {
        if (ev && !preserve_gpu_bufs) (void)cudaEventDestroy(ev);
        ev = nullptr;
    }
    if (s_promo_ && !preserve_gpu_bufs) (void)cudaStreamDestroy(s_promo_);
    s_promo_        = nullptr;
    tp2_promo_open_ = false;

    freep(d_tp2_work_ctrs_); freep(d_tp2_combine_); freep(d_tp2_strip_ctrs_);
    freep(d_tp2_req_seq_);
    freep(d_tp2_wait_req_);
    freep(d_tp2_promo_barrier_);
    freep(d_tp2_promo_orders_);
    freep(d_tp2_hot_ei_map_);
    freep(d_tp2_cold_ei_map_);
    freep(d_tp2_cold_eids_);
    freep(d_tp2_num_hot_);
    freep(d_tp2_num_cold_);
    freep(d_tp2_num_misses_);
    freep(d_tp2_hot_active_ptrs_);
    freep(d_tp2_cold_active_ptrs_);
    freep(d_tp2_step_id_dev_);
    freep(d_tp2_tok_cold_mask_);
    freep(d_tp2_partials_);
    freep(d_tp2_pred_raw_);
    freep(d_tp2_pred_gate4_);
    freep(d_tp2_pred_correction_);
    freep(d_tp2_guess_eids_);
    freep(d_tp2_guess_rw_);
    freep(d_tp2_guess_blk_);
    freep(d_tp2_pf_ei_map_);
    freep(d_tp2_pf_num_sub_);
    freep(d_tp2_pf_slot_ptrs_);

    freeh(h_tp2_pf_num_active_);
    freeh(h_tp2_pf_active_exp_);
    freeh(h_tp2_pf_expert_offs_);
    freeh(h_tp2_pf_ei_map_);
    freeh(h_tp2_pf_num_sub_);
    freeh(h_tp2_pf_slot_ptrs_);
    freeh(h_tp2_guess_blk_);

    tp2_pf_tma_ready_ = false;
    tp2_pf_slot_index_.clear();
    tp2_pf_slot_maps_.clear();
    tp2_pf_pipe_maps_.clear();
    freeh(h_tp2_pf_tma_);
    freeh(h_tp2_ws_ptrs_);
    tp2_ws_slots_.clear();
    tp2_ws_regions_.clear();
    freep(d_tp2_pf_tma_);
    freep(d_tp2_pf_ticket_);
    tp2_join_on_ = false;
    freeh(h_tp2_join_tab_);
    freep(d_tp2_join_tab_);
    freep(d_tp2_join_expert_rows_);
    freep(d_tp2_join_pair_rw_);
    freep(d_tp2_join_pair_slot_);
    release_tp2_groups(preserve_gpu_bufs);

    tp2_doorbell_dev_ = nullptr;
    freeh(tp2_doorbell_host_);
    tp2_slot_table_dev_ = nullptr;
    freeh(tp2_slot_table_host_);
    tp2_gpu_fault_dev_ = nullptr;
    freeh(tp2_gpu_fault_host_);

    if (tp2_experts_fd_ >= 0) {
        ::close(tp2_experts_fd_);
        tp2_experts_fd_ = -1;
    }

    tp2_expb_byte_offsets_.clear();
    tp2_expb_disk_slots_.clear();
    tp2_pool_backing_         = ds41::tp2::Tp2PoolBacking{};
    nvme_offload_active_       = false;
    tp2_residency_digest_u64_ = 0ULL;
    tp2_partials_max_m_       = 0;
    tp2_ewma_.reset();
}

bool Ds41Tp4Runtime::prewarm_prefill_cluster_agreed(std::string* error) {
    Ds41Tp4Runtime& rt = *this;
    short_prefill_mask_ = 0;
    if (!rt.is_initialized() || !rt.weights_) return false;
    if (!rt.tp_policy_.sp_prefill) return true;
    const int W = rt.weights_->world_size();
    auto fail = [&](const char* reason) {
        if (error) *error = reason;
        return false;
    };

    // Compare exact layer membership and sink widths, not just counts.
    // Every rank participates even for unsharded packs or disabled SP.
    const int sp_min = ds41::prefix_resume::sp_min_rows_from_env(rt.effective_batch_invariant_exact() > 0, W);
    const bool sp = rt.comm_.sp_prefill_enabled && rt.comm_.allgather_bytes &&
                    rt.comm_.reducescatter_f32_to_bf16 && rt.cfg_.max_batch_tokens >= sp_min;
    const bool enc = sp && rt.cfg_.start_layer < kNumEncoderLayers &&
                     env_enc_cqsp64() && rt.enc_cqsp64_needs_lazy_gather_;
    const bool dec = sp && rt.cfg_.end_layer > kNumEncoderLayers &&
                     prefill_cqsp64::env_dec_cqsp64_enabled() && rt.dec_cqsp64_needs_lazy_gather_;
    const bool phys = sp && env_cqsp64_phys_cache() && rt.kv_pool_.d_comp_kv_fp4_pool();
    const bool all_chunks = prefill_cqsp64::env_cqsp64_all_chunks();
    using Plan = std::array<uint8_t, prefill_cqsp64::kDecCqsp64EndLayer + 1>;
    Plan plan{};
    plan.back() = enc | (dec << 1) | (phys << 2) | (sp << 3) | (all_chunks << 4);
    // The three high bits offer the parts of DS41_SHORT_PREFILL. Only parts that every rank offers are used.
    int mask = sp ? cyclic4_ced::short_mask(W) : 0;
    if (mask & cyclic4_ced::kBlockExperts) {
        bool ready = p24d_smem_ok_ && d_p16a_work_items_ && d_p16a_num_work_ && d_moe_sparse_ei_ &&
                     env_prefill_moe_hybrid_w1w3() && ds41::p37b::ced_sized_w1w3() &&
                     prefill_moe_tma::env_moe_tma_w1w3_mode() && prefill_w1w3_p24d::env_w1w3_p24d_mode();
        for (int l = cfg_.start_layer; ready && l < cfg_.end_layer; ++l)
            ready = weights_->has_layer(l) && weights_->layer(l).experts.tma_w1w3_valid;
        if (!ready) mask &= ~cyclic4_ced::kBlockExperts;
    }
    plan.back() |= mask << 5;
    for (int l = 0; l < prefill_cqsp64::kDecCqsp64EndLayer; ++l) {
        const auto& lw = rt.weights_->layer(l);
        if (rt.enc_cqsp64_layers_[l].ready) plan[l] = 1;
        else if ((l < kNumEncoderLayers ? enc : dec) && cqsp64_shard_eligible(lw))
            plan[l] = lw.attn_sink.dtype == pack::DTYPE_F32 ? 4 : 2;
    }
    const int requested = mhc_behind_ar_ ? ds41::force_prefill_fast::mhc_rows_from_env() : 0;
    Plan vote = plan;
    ds41::force_prefill_fast::put_mhc_rows(vote.data(), requested);
    Plan peers[kWorldSize]{}; // the gather fills one entry per rank
    if (!rt.comm_.allgather_host_small ||
        !rt.comm_.allgather_host_small(vote.data(), peers, sizeof(vote), rt.comm_seq_++))
        return fail("CQSP-64 startup agreement failed");
    const int agreed = ds41::force_prefill_fast::agree_mhc_rows(peers, W);
    plan.back() &= 31;
    for (int r = 0; r < W; ++r) {
        mask &= peers[r].back() >> 5;
        peers[r].back() &= 31;
        if (peers[r] != plan) return fail("CQSP-64 startup plans differ across ranks");
    }
    prefill_mhc_rows_ = agreed;
    if (requested) std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_PREFILL_MHC_ROWS=%d agreed=%d\n",
                                weights_->rank(), requested, agreed);
    if (!sp) return true;

    // A budget rejection or coordinated OOM is a normal fallback.
    // A failed collective or stream is fatal before any later phase.
    std::string err;
    bool cq_fatal = false;
    if (enc) (void)rt.ensure_enc_cqsp64_sharded_gathered(&err, &cq_fatal);
    if (cq_fatal || !err.empty()) return fail(!err.empty() ? err.c_str() : "CQSP-64 encoder gather failed");
    if (dec) (void)rt.ensure_dec_cqsp64_sharded_gathered(&err, &cq_fatal);
    if (cq_fatal || !err.empty()) return fail(!err.empty() ? err.c_str() : "CQSP-64 decoder gather failed");
    if (phys && (rt.enc_cqsp64_enabled_ || rt.dec_cqsp64_enabled_)) {
        // Independently rounding the two ping-pong halves up to SP
        // strides can require one more row than rounding their sum.
        const int rows = std::max(std::min(rt.cfg_.max_batch_tokens, kMaxVerifyRows),
            rt.sp_stride(rt.cfg_.max_batch_tokens) + int(prefill_cqsp64::env_cqsp64_all_chunks()));
        const size_t bytes = size_t(rows) * kIndexTopK * sizeof(int32_t);
        const uint64_t need_mib = (bytes + (1ULL << 20) - 1ULL) >> 20;
        bool phys_ram_ok = true;
        const uint64_t phys_avail_mib = rt.cluster_min_host_mem_available_mib(&phys_ram_ok);
        if (!phys_ram_ok) return fail("CQSP-64 phys cache RAM collective failed");
        if (phys_avail_mib >= rt.min_free_ram_mib_ + need_mib) {
            // Pass nullptr for err_out so diagnostic string construction can never throw before vote_all_ranks!
            const bool cached = rt.ensure_cqsp64_phys_cache(rows, nullptr, /*startup=*/true);
            if (!cached) (void)cudaGetLastError();
            bool phys_all_ok = false;
            if (!rt.vote_all_ranks(cached, &phys_all_ok)) {
                return fail("CQSP-64 phys cache vote transport failed");
            }
            if (!phys_all_ok && cached) {
                cudaFree(rt.d_cqsp64_topk_phys_);
                rt.d_cqsp64_topk_phys_ = nullptr;
                rt.cqsp64_topk_phys_cap_ = 0;
            }
        }
    }
    const bool synced = cudaStreamSynchronize(rt.stream_) == cudaSuccess;
    if (!synced) rt.mark_teardown_quarantined();
    const bool healthy = !rt.comm_.check_fault || rt.comm_.check_fault();
    if (!rt.cluster_all_ranks_ok(synced && healthy, 1ULL))
        return fail("CQSP-64 startup stream or transport fault");
    short_prefill_mask_ = mask;
    return true;
}

bool Ds41Tp4Runtime::load_dspark_overrides_from_env(std::string* err_out) {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_override_conf_proj_);
    freep(d_override_markov_embed_);
    freep(d_override_markov_head_);
    override_conf_proj_    = DenseTensorView{};
    override_markov_embed_ = DenseTensorView{};
    override_markov_head_  = DenseTensorView{};
    ds41::causal_refiner::free_refiner_weights(causal_refiner_w_);
    ds41::causal_refiner::free_refiner_scratch(causal_refiner_scratch_);
    ds41::res16::free_device_adapter(res16_adapter_);
    ds41::res16::free_device_scratch(res16_scratch_);
    freep(d_b2_weights_);
    freep(d_b2_ctx_);
    if (h_b2_ctx_) { cudaFreeHost(h_b2_ctx_); h_b2_ctx_ = nullptr; }
    b2_adapter_ = {};
    dspark_override_digest_u64_ = 0ULL;

    const char* ov_pack_path = std::getenv("DS41_DSPARK_OVERRIDE_PACK");
    const char* mk_env_path  = std::getenv("DS41_DSPARK_MARKOV_OVERRIDE");
    const char* cf_path      = std::getenv("DS41_DSPARK_CONF_OVERRIDE");
    const std::string res16_path = ds41::res16::env_res16_adapter_path();
    const bool has_ov_pack   = (ov_pack_path != nullptr && ov_pack_path[0] != '\0');
    const char* mk_path      = has_ov_pack ? ov_pack_path : mk_env_path;
    const char* mk_label     = has_ov_pack ? "DS41_DSPARK_OVERRIDE_PACK" : "DS41_DSPARK_MARKOV_OVERRIDE";
    const bool has_mk        = (mk_path != nullptr && mk_path[0] != '\0');
    const bool has_cf        = (cf_path != nullptr && cf_path[0] != '\0');
    const bool has_res16     = !res16_path.empty();
    const char* b2_path = std::getenv("DS41_DSPARK_B2_ADAPTER");
    const bool has_b2 = b2_path && *b2_path;
    if (!has_mk && !has_cf && !has_res16 && !has_b2) {
        return true;
    }

    auto fnv_update = [](uint64_t h, const void* ptr, size_t n) noexcept -> uint64_t {
        const auto* b = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };
    auto find_any = [](const ds41::pack::PackVmmLoader& ldr,
                       std::initializer_list<std::string> names) -> const ds41::pack::TensorEntry* {
        for (const auto& nm : names) {
            if (const auto* e = ldr.find(nm)) return e;
        }
        return nullptr;
    };
    auto dtype_ok = [](uint32_t dt) noexcept -> bool {
        return dt == ds41::pack::DTYPE_BF16 || dt == ds41::pack::DTYPE_F32;
    };
    auto elem_bytes = [](uint32_t dt) noexcept -> size_t {
        return (dt == ds41::pack::DTYPE_F32) ? 4u : 2u;
    };

    const int V_local   = weights_->head_weight().valid() ? weights_->head_weight().rows : static_cast<int>(ds41::tp::vocab_range(weights_->rank(), weights_->world_size()).size());
    const int vocab_off = weights_->head_vocab_offset();
    const int W         = weights_->world_size();
    const int mtp_last  = std::max(0, weights_->dspark().num_layers - 1);
    const std::string p_last = "mtp." + std::to_string(mtp_last) + ".";

    uint64_t ov_h = 14695981039346656037ULL;
    const uint8_t tag[8] = {'P','1','5','J','O','V','1',
                            static_cast<uint8_t>((has_mk ? 1u : 0u) | (has_cf ? 2u : 0u))};
    ov_h = fnv_update(ov_h, tag, sizeof(tag));

    auto upload_conf = [&](const ds41::pack::PackVmmLoader& ldr,
                           const ds41::pack::TensorEntry* e,
                           const char* src_label) -> bool {
        if (!dtype_ok(e->dtype) || (e->ndim != 1u && e->ndim != 2u)) {
            if (err_out) *err_out = std::string(src_label) + ": invalid confidence_head.proj.weight dtype/ndim";
            return false;
        }
        const int rows = (e->ndim == 1u) ? 1 : static_cast<int>(e->shape[0]);
        const int cols = (e->ndim == 1u) ? static_cast<int>(e->shape[0]) : static_cast<int>(e->shape[1]);
        const int len  = std::max(rows, cols);
        if (std::min(rows, cols) != 1 || len < kHiddenSize) {
            if (err_out) *err_out = std::string(src_label) + ": invalid confidence_head.proj.weight shape";
            return false;
        }
        std::vector<uint8_t> h_bytes;
        if (!ldr.copy_tensor_to_host(e, h_bytes) || h_bytes.empty()) {
            if (err_out) *err_out = std::string(src_label) + ": failed to read confidence_head.proj.weight";
            return false;
        }
        void* d_buf = nullptr;
        if (!check_cuda(cudaMalloc(&d_buf, h_bytes.size()), "cudaMalloc override conf_proj", err_out)) {
            return false;
        }
        if (!check_cuda(cudaMemcpy(d_buf, h_bytes.data(), h_bytes.size(), cudaMemcpyHostToDevice),
                        "H2D override conf_proj", err_out)) {
            cudaFree(d_buf);
            return false;
        }
        freep(d_override_conf_proj_);
        d_override_conf_proj_ = d_buf;
        override_conf_proj_.data  = d_override_conf_proj_;
        override_conf_proj_.dtype = e->dtype;
        override_conf_proj_.rows  = rows;
        override_conf_proj_.cols  = cols;

        const uint32_t meta[3] = {e->dtype, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols)};
        ov_h = fnv_update(ov_h, meta, sizeof(meta));
        ov_h = fnv_update(ov_h, e->sha256, sizeof(e->sha256));
        std::fprintf(stderr,
            "[ds41_runtime] rank=%d loaded %s confidence_proj override [%d, %d] dtype=%u (%.2f KiB)\n",
            weights_->rank(), src_label, rows, cols, e->dtype, static_cast<double>(h_bytes.size()) / 1024.0);
        return true;
    };

    // 1. Optional DSpark override pack (`DS41_DSPARK_OVERRIDE_PACK` or `DS41_DSPARK_MARKOV_OVERRIDE`)
    if (has_mk) {
        ds41::pack::PackVmmLoader mk_ldr;
        if (!mk_ldr.load_file(std::string(mk_path), /*use_o_direct=*/false)) {
            if (err_out) *err_out = std::string(mk_label) + " failed to load: " + mk_path;
            return false;
        }
        const auto* e_emb = find_any(mk_ldr, {
            p_last + "markov_embed.weight",
            p_last + "markov_head.embed.weight",
            "mtp.2.markov_embed.weight",
            "mtp.2.markov_head.embed.weight",
        });
        const auto* e_hd = find_any(mk_ldr, {
            p_last + "markov_head.weight",
            p_last + "markov_head.head.weight",
            "mtp.2.markov_head.weight",
            "mtp.2.markov_head.head.weight",
        });
        const auto* e_ref_probe = find_any(mk_ldr, {
            p_last + "causal_refiner.w_x.weight",
            "mtp.2.causal_refiner.w_x.weight",
            "causal_refiner.w_x.weight",
        });
        const bool has_refiner_in_pack = (e_ref_probe != nullptr);
        if (!e_emb && !e_hd && !has_refiner_in_pack) {
            if (err_out) *err_out = std::string(mk_label) + " missing markov/causal_refiner tensors in: " + mk_path;
            return false;
        }
        if ((e_emb != nullptr) != (e_hd != nullptr)) {
            if (err_out) *err_out = std::string(mk_label) + " missing paired markov embed/head tensors in: " + mk_path;
            return false;
        }
        if (e_emb && e_hd) {
            if (!dtype_ok(e_emb->dtype) || !dtype_ok(e_hd->dtype) || e_emb->ndim != 2u || e_hd->ndim != 2u) {
                if (err_out) *err_out = std::string(mk_label) + ": markov tensors must be 2D BF16/F32";
                return false;
            }
            const int emb_rows = static_cast<int>(e_emb->shape[0]);
            const int emb_cols = static_cast<int>(e_emb->shape[1]);
            const int hd_rows  = static_cast<int>(e_hd->shape[0]);
            const int hd_cols  = static_cast<int>(e_hd->shape[1]);
            if (emb_rows <= 0 || emb_cols <= 0 || emb_cols != hd_cols) {
                if (err_out) *err_out = std::string(mk_label) + ": markov embed/head col mismatch";
                return false;
            }
            const bool hd_is_full    = (hd_rows >= vocab_off + V_local);
            const bool hd_is_sharded = (!hd_is_full && hd_rows == V_local);
            if (!hd_is_full && !hd_is_sharded) {
                if (err_out) *err_out = std::string(mk_label) + ": markov_head rows incompatible with V_local/vocab_off";
                return false;
            }

            std::vector<uint8_t> h_emb, h_hd;
            if (!mk_ldr.copy_tensor_to_host(e_emb, h_emb) || !mk_ldr.copy_tensor_to_host(e_hd, h_hd)) {
                if (err_out) *err_out = std::string(mk_label) + ": failed to read markov tensor bytes";
                return false;
            }

            const size_t hd_elem_b = elem_bytes(e_hd->dtype);
            const size_t hd_row_bytes = static_cast<size_t>(hd_cols) * hd_elem_b;
            const int slice_start = (hd_is_full && W > 1) ? vocab_off : 0;
            const int slice_rows  = (hd_is_full && W > 1) ? V_local : hd_rows;
            const size_t slice_off_bytes = static_cast<size_t>(slice_start) * hd_row_bytes;
            const size_t slice_bytes     = static_cast<size_t>(slice_rows) * hd_row_bytes;
            if (slice_off_bytes + slice_bytes > h_hd.size()) {
                if (err_out) *err_out = std::string(mk_label) + ": markov_head slice out of bounds";
                return false;
            }

            if (!check_cuda(cudaMalloc(&d_override_markov_embed_, h_emb.size()), "cudaMalloc override mk_embed", err_out) ||
                !check_cuda(cudaMemcpy(d_override_markov_embed_, h_emb.data(), h_emb.size(), cudaMemcpyHostToDevice),
                            "H2D override mk_embed", err_out) ||
                !check_cuda(cudaMalloc(&d_override_markov_head_, slice_bytes), "cudaMalloc override mk_head", err_out) ||
                !check_cuda(cudaMemcpy(d_override_markov_head_, h_hd.data() + slice_off_bytes, slice_bytes, cudaMemcpyHostToDevice),
                            "H2D override mk_head", err_out)) {
                return false;
            }

            override_markov_embed_.data  = d_override_markov_embed_;
            override_markov_embed_.dtype = e_emb->dtype;
            override_markov_embed_.rows  = emb_rows;
            override_markov_embed_.cols  = emb_cols;

            override_markov_head_.data  = d_override_markov_head_;
            override_markov_head_.dtype = e_hd->dtype;
            override_markov_head_.rows  = slice_rows;
            override_markov_head_.cols  = hd_cols;

            const uint32_t mk_meta[5] = {
                e_emb->dtype, static_cast<uint32_t>(emb_rows), static_cast<uint32_t>(emb_cols),
                e_hd->dtype, static_cast<uint32_t>(slice_rows)
            };
            ov_h = fnv_update(ov_h, mk_meta, sizeof(mk_meta));
            ov_h = fnv_update(ov_h, e_emb->sha256, sizeof(e_emb->sha256));
            if (hd_is_full) {
                ov_h = fnv_update(ov_h, e_hd->sha256, sizeof(e_hd->sha256));
            } else {
                ov_h = fnv_update(ov_h, mk_ldr.header().checkpoint_sha256, sizeof(mk_ldr.header().checkpoint_sha256));
            }

            std::fprintf(stderr,
                "[ds41_runtime] rank=%d loaded %s '%s': "
                "embed=[%d,%d] (%.2f MB), head=[%d,%d] slice=[%d..%d) (%.2f MB, D_mk=%d)\n",
                weights_->rank(), mk_label, mk_path,
                emb_rows, emb_cols, static_cast<double>(h_emb.size()) / 1e6,
                slice_rows, hd_cols, slice_start, slice_start + slice_rows,
                static_cast<double>(slice_bytes) / 1e6, emb_cols);
        }

        // Automatically detect & load all 29 `mtp.2.causal_refiner.*` tensors when present
        if (has_refiner_in_pack) {
            if (ds41::causal_refiner::env_causal_refiner_enabled()) {
                const auto t_ref0 = std::chrono::steady_clock::now();
                ds41::causal_refiner::HostRawRefinerPack raw_pack{};
                for (int ti = 0; ti < ds41::causal_refiner::kNumTensors; ++ti) {
                    const auto& sp = ds41::causal_refiner::kTensorManifest[static_cast<size_t>(ti)];
                    const std::string suf(sp.suffix);
                    const auto* e = find_any(mk_ldr, {
                        p_last + "causal_refiner." + suf,
                        "mtp.2.causal_refiner." + suf,
                        "causal_refiner." + suf,
                    });
                    if (!e) {
                        if (err_out) *err_out = std::string(mk_label) + ": missing causal_refiner tensor " + suf;
                        return false;
                    }
                    if (!dtype_ok(e->dtype) || static_cast<int>(e->ndim) != sp.ndim) {
                        if (err_out) *err_out = std::string(mk_label) + ": invalid dtype/ndim for causal_refiner." + suf;
                        return false;
                    }
                    const int s0 = static_cast<int>(e->shape[0]);
                    const int s1 = (sp.ndim >= 2) ? static_cast<int>(e->shape[1]) : 1;
                    if (s0 != sp.d0 || s1 != sp.d1) {
                        if (err_out) *err_out = std::string(mk_label) + ": shape mismatch for causal_refiner." + suf;
                        return false;
                    }
                    if (!mk_ldr.copy_tensor_to_host(e, raw_pack.raw[static_cast<size_t>(ti)])) {
                        if (err_out) *err_out = std::string(mk_label) + ": failed to read causal_refiner." + suf;
                        return false;
                    }
                    raw_pack.dtype[static_cast<size_t>(ti)] = e->dtype;
                    std::memcpy(raw_pack.sha256[static_cast<size_t>(ti)].data(), e->sha256, 32u);
                    const uint32_t rmeta[3] = {e->dtype, static_cast<uint32_t>(s0), static_cast<uint32_t>(s1)};
                    ov_h = fnv_update(ov_h, rmeta, sizeof(rmeta));
                    ov_h = fnv_update(ov_h, e->sha256, sizeof(e->sha256));
                }

                const bool use_int8 = ds41::causal_refiner::env_causal_refiner_int8();
                const float ls_ov   = ds41::causal_refiner::env_causal_refiner_logit_scale_override();
                if (!ds41::causal_refiner::upload_refiner_weights(
                        raw_pack, use_int8, ls_ov, causal_refiner_w_, err_out) ||
                    !ds41::causal_refiner::alloc_refiner_scratch(
                        causal_refiner_scratch_, cfg_.max_slots, err_out)) {
                    ds41::causal_refiner::free_refiner_weights(causal_refiner_w_);
                    ds41::causal_refiner::free_refiner_scratch(causal_refiner_scratch_);
                    return false;
                }

                const uint8_t cr_tag[4] = {'C', 'R', 'K', static_cast<uint8_t>(use_int8 ? 8u : 16u)};
                ov_h = fnv_update(ov_h, cr_tag, sizeof(cr_tag));
                ov_h = fnv_update(ov_h, causal_refiner_w_.h_logit_scale, sizeof(causal_refiner_w_.h_logit_scale));

                const double load_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ref0).count();
                std::fprintf(stderr,
                    "[ds41_runtime] rank=%d loaded %s CausalDsparkRefiner (29 tensors, K_max=%d, mode=%s, "
                    "mats=%.2f MB, scratch=%.2f KiB, logit_scale[0]=%.4f, load=%.2f ms)\n",
                    weights_->rank(), mk_label, causal_refiner_w_.k_max,
                    use_int8 ? "INT8" : "BF16",
                    static_cast<double>(causal_refiner_w_.mat_slab_bytes) / 1e6,
                    static_cast<double>(causal_refiner_scratch_.slab_bytes) / 1024.0,
                    causal_refiner_w_.h_logit_scale[0], load_ms);
            } else {
                const uint8_t cr_off[4] = {'C', 'R', '0', 0u};
                ov_h = fnv_update(ov_h, cr_off, sizeof(cr_off));
                std::fprintf(stderr,
                    "[ds41_runtime] rank=%d detected CausalDsparkRefiner in '%s' but disabled via DS41_CAUSAL_REFINER=0\n",
                    weights_->rank(), mk_path);
            }
        }

        // Optional bundled confidence_head.proj.weight inside override pack
        if (!has_cf) {
            if (const auto* e_cf = find_any(mk_ldr, {
                    p_last + "confidence_head.proj.weight",
                    "mtp.2.confidence_head.proj.weight",
                    "confidence_head.proj.weight"})) {
                if (!upload_conf(mk_ldr, e_cf, mk_label)) {
                    return false;
                }
            }
        }
    }

    // 2. Explicit Confidence Head override (`DS41_DSPARK_CONF_OVERRIDE=<path.ds41>`, takes precedence!)
    if (has_cf) {
        ds41::pack::PackVmmLoader cf_ldr;
        if (!cf_ldr.load_file(std::string(cf_path), /*use_o_direct=*/false)) {
            if (err_out) *err_out = std::string("DS41_DSPARK_CONF_OVERRIDE failed to load: ") + cf_path;
            return false;
        }
        const auto* e_cf = find_any(cf_ldr, {
            p_last + "confidence_head.proj.weight",
            "mtp.2.confidence_head.proj.weight",
            "confidence_head.proj.weight",
        });
        if (!e_cf) {
            if (err_out) *err_out = std::string("DS41_DSPARK_CONF_OVERRIDE missing confidence_head.proj.weight in: ") + cf_path;
            return false;
        }
        if (!upload_conf(cf_ldr, e_cf, "DS41_DSPARK_CONF_OVERRIDE")) {
            return false;
        }
    }

    // 3. Tiny < 5.6 MB (1.03 MB/rank) Frozen-DSpark Rank-16 Residual Logit Calibrator
    //    (`DS41_DSPARK_RES16_ADAPTER=<path.bin>`, default OFF / 0 bytes when unset!)
    if (has_res16) {
        ds41::res16::Res16HostAdapter host_r16;
        if (!ds41::res16::load_res16_file(res16_path, kHiddenSize, vocab_off, V_local, host_r16, err_out)) {
            return false;
        }
        if (!ds41::res16::upload_device_adapter(host_r16, res16_adapter_, err_out) ||
            !ds41::res16::ensure_device_scratch(res16_scratch_, std::max(cfg_.max_batch_tokens, 128), err_out)) {
            ds41::res16::free_device_adapter(res16_adapter_);
            ds41::res16::free_device_scratch(res16_scratch_);
            return false;
        }
        const uint64_t r16_tag = res16_adapter_.is_v2
            ? 0x5032334152313642ULL  // "P23AR16B"
            : 0x5031394552313641ULL; // "P19ER16A"
        ov_h = fnv_update(ov_h, &r16_tag, sizeof(r16_tag));
        ov_h = fnv_update(ov_h, &res16_adapter_.digest_u64, sizeof(res16_adapter_.digest_u64));
        // Fold effective rank-independent lambda_cap & global identity status so mixed DS41_RES16_LAMBDA_CAP fails closed.
        ov_h = fnv_update(ov_h, &res16_adapter_.lambda_cap, sizeof(res16_adapter_.lambda_cap));
        const uint8_t r16_global_flags = static_cast<uint8_t>(
            (res16_adapter_.all_lambdas_zero_global ? 1u : 0u) |
            (res16_adapter_.has_nonunit_scales ? 2u : 0u) |
            (res16_adapter_.has_post_head_cond ? 4u : 0u));
        ov_h = fnv_update(ov_h, &r16_global_flags, sizeof(r16_global_flags));
        if (weights_->rank() == 0) {
            std::fprintf(stderr,
                "[ds41_tp4] Pass %s Res16 adapter loaded (%s, R=%d): path=%s V_local=%d/%d vram=%.2f MB "
                "lambda_cap=%.3f post_cond=%d nonunit_scales=%d identity_noop=%d digest=0x%016llx\n",
                res16_adapter_.is_v2 ? "23A" : "19E",
                res16_adapter_.is_v2 ? "DS41R16B" : "DS41R16A",
                res16_adapter_.rank,
                res16_path.c_str(), res16_adapter_.vocab_local, res16_adapter_.vocab_total,
                static_cast<double>(res16_adapter_.vram_bytes) / 1e6,
                res16_adapter_.lambda_cap,
                res16_adapter_.has_post_head_cond ? 1 : 0,
                res16_adapter_.has_nonunit_scales ? 1 : 0,
                res16_adapter_.is_identity_noop() ? 1 : 0,
                static_cast<unsigned long long>(res16_adapter_.digest_u64));
        }
    }

    if (has_b2) {
        if (W != kWorldSize || V_local * W != ds41::b2::V) {
            if (err_out) *err_out = "DS41C16B requires the TP4 vocabulary shards";
            return false;
        }
        if (!ds41::b2::load(b2_path, b2_adapter_, err_out)) return false;
        const size_t bytes = ds41::b2::Count * sizeof(uint16_t);
        const size_t ctx_bytes = static_cast<size_t>(logits_buf_rows_) * ds41::b2::C * sizeof(float);
        if (!check_cuda(cudaMalloc(&d_b2_weights_, bytes), "B2 weights", err_out) ||
            !check_cuda(cudaMalloc(&d_b2_ctx_, ctx_bytes), "B2 context", err_out) ||
            !check_cuda(cudaMallocHost(&h_b2_ctx_, ctx_bytes), "B2 host context", err_out) ||
            !check_cuda(cudaMemcpy(d_b2_weights_, b2_adapter_.weights.data(), bytes,
                                   cudaMemcpyHostToDevice), "B2 upload", err_out)) return false;
        ov_h = fnv_update(ov_h, "DS41C16B", 8);
        ov_h = fnv_update(ov_h, &b2_adapter_.digest, sizeof(b2_adapter_.digest));
    }

    dspark_override_digest_u64_ = (ov_h == 0ULL) ? 1ULL : ov_h;
    return true;
}

bool Ds41Tp4Runtime::prewarm_prefill_cublaslt(std::string* err_out) {
    if (!initialized_ || !weights_ || cfg_.max_batch_tokens < 129) return true;
    if (!env_prefill_opt_enabled() || !env_prefill_cublaslt_enabled()) return true;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (!check_cuda(cudaStreamIsCapturing(stream_, &cap_st), "prewarm_prefill_cublaslt capture check", err_out)) {
        return false;
    }
    if (cap_st == cudaStreamCaptureStatusInvalidated) {
        return check_cuda(cudaErrorStreamCaptureInvalidated, "prewarm_prefill_cublaslt invalidated capture", err_out);
    }
    if (cap_st != cudaStreamCaptureStatusNone) return true;

    const int W = weights_->world_size();
    const int R = weights_->rank();
    const int H = kHiddenSize;
    const auto tp_shard = ds41::tp::attn_shard(R, W);
    const int H_local = tp_shard.heads;
    const int o_mid_local_dim = tp_shard.o_mid;

    std::vector<PrefillCublasLtWarmEntry> entries;
    std::vector<ds41::prefill_sb::WarmShapeEntry> sb_entries;
    entries.reserve(static_cast<size_t>(kNumLayers) * 4u);
    sb_entries.reserve(static_cast<size_t>(kNumLayers) * 7u + 2u);
    const __nv_bfloat16* bf16_w = nullptr;
    int bf16_n = 0, bf16_k = 0;

    for (int L = cfg_.start_layer; L < cfg_.end_layer && L < kNumLayers; ++L) {
        if (!weights_->has_layer(L)) continue;
        const LayerWeights& lw = weights_->layer(L);
        if (lw.wq_a.valid()) {
            entries.push_back({lw.wq_a.weight, lw.wq_a.scale, kQLoraRank, H, 0});
            sb_entries.push_back({lw.wq_a.weight, lw.wq_a.scale, kQLoraRank, H, 0, /*out_bf16=*/true});
        }
        if (lw.wkv.valid()) {
            entries.push_back({lw.wkv.weight, lw.wkv.scale, kHeadDim, H, 0});
            sb_entries.push_back({lw.wkv.weight, lw.wkv.scale, kHeadDim, H, 0, /*out_bf16=*/true});
        }
        if (lw.wq_b.valid()) {
            const int wqb_row_off = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
            entries.push_back({lw.wq_b.weight, lw.wq_b.scale, H_local * kHeadDim, kQLoraRank, wqb_row_off});
            sb_entries.push_back({lw.wq_b.weight, lw.wq_b.scale, H_local * kHeadDim, kQLoraRank, wqb_row_off, /*out_bf16=*/true});
        }
        if (is_index_source_layer(L) && lw.idx_wq_b.valid()) {
            entries.push_back({lw.idx_wq_b.weight, lw.idx_wq_b.scale, kIndexHeads * kIndexHeadDim, kQLoraRank, 0});
            sb_entries.push_back({lw.idx_wq_b.weight, lw.idx_wq_b.scale, kIndexHeads * kIndexHeadDim, kQLoraRank, 0, /*out_bf16=*/true});
        }
        if (lw.wo_b.valid() && lw.wo_b.cols == o_mid_local_dim && !lw.wo_b.cut_cols) {
            sb_entries.push_back({lw.wo_b.weight, lw.wo_b.scale, H, o_mid_local_dim, 0, /*out_bf16=*/false});
        }
        if (lw.shared_w2.valid() && lw.shared_w2.rows == H && (lw.shared_w2.cols & 31) == 0) {
            sb_entries.push_back({lw.shared_w2.weight, lw.shared_w2.scale, H, lw.shared_w2.cols, 0, /*out_bf16=*/false});
        }
        if (lw.shared_w1.valid() && (lw.shared_w1.rows & 15) == 0 && lw.shared_w1.cols == H) {
            sb_entries.push_back({lw.shared_w1.weight, lw.shared_w1.scale, lw.shared_w1.rows, H, 0, /*out_bf16=*/true});
        }
        if (is_engram_layer(L) && lw.engram.wkv.valid() && lw.engram.wkv.rows == kEngramKvOutDim &&
            lw.engram.wkv.cols == kEngramFlatDim) {
            // Without its scale copy (4.7 MiB) every live call falls back to the K128 kernel.
            sb_entries.push_back({lw.engram.wkv.weight, lw.engram.wkv.scale, kEngramKvOutDim, kEngramFlatDim, 0, /*out_bf16=*/true});
        }
        if (!bf16_w && lw.comp_wkv.valid() && lw.comp_wkv.dtype == ds41::pack::DTYPE_BF16) {
            bf16_w = static_cast<const __nv_bfloat16*>(lw.comp_wkv.data);
            bf16_n = kHeadDim;
            bf16_k = H;
        }
    }

    if (env_prefill_superbatch()) {
        // Prewarm superbatch cuBLASLt SFB swizzles + BF16/FP32-out heuristics for M in {256..16384}
        bool sb_warmed_all = false;
        if (!check_cuda(ds41::prefill_sb::prewarm_superbatch_cublaslt(
                sb_entries.data(), sb_entries.size(),
                d_act_fp8_, d_act_scale_, d_sub_out_,
                cfg_.max_batch_tokens, stream_, &sb_warmed_all), "prewarm_superbatch_cublaslt", err_out)) {
            mark_teardown_quarantined();
            return false;
        }
        if (!sb_warmed_all) {
            // Recoverable prewarm skip (cuBLASLt unavailable or bulk SFB OOM): skip dummy warmups
            // so we do not trigger cold SFB allocations under low memory.
            return true;
        }
        // Also warm one dummy execution per unique (N, K, out_bf16) to preload SASS cubins at boot
        const ds41::prefill_sb::RowSplitConfig& sb_cfg = ds41::prefill_sb::frozen_rowsplit_config();
        const int warm_m = std::min(cfg_.max_batch_tokens, 4096);
        struct SeenShape { int n, k; bool out_bf16; };
        std::vector<SeenShape> warmed;
        for (const auto& e : sb_entries) {
            bool found = false;
            for (const auto& s : warmed) {
                if (s.n == e.N && s.k == e.K && s.out_bf16 == e.out_bf16) { found = true; break; }
            }
            if (found) continue;
            warmed.push_back({e.N, e.K, e.out_bf16});
            if (e.N == kEngramKvOutDim && e.K == kEngramFlatDim) {
                // 51,200 output bytes per row: 4,096 rows would overrun d_q_local_. Engram blocks have at
                // most kMaxEngramDedupChunk rows and their own output buffer. Both halves of a 16K chunk
                // and the common shorter prompts are warmed at their exact row counts.
                const int cap = std::min(cfg_.max_batch_tokens, ds41::engram_dedup_p24d::kMaxEngramDedupChunk);
                for (const int rows : engram_wkv_warm_rows(weights_->world_size())) {
                    if (rows > cap) continue;
                    bool fatal = false;
                    cudaError_t err = cudaSuccess;
                    (void)ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                        d_act_fp8_, d_act_scale_, e.w_weight, e.w_scale, d_engram_kv_, true,
                        rows, e.N, e.K, e.w_row_off, stream_, sb_cfg, false, &fatal, &err,
                        /*allow_alloc=*/false);
                    const cudaError_t perr = cudaPeekAtLastError();
                    if (fatal || perr != cudaSuccess) {
                        mark_teardown_quarantined();
                        return check_cuda(err != cudaSuccess ? err : (perr != cudaSuccess ? perr : cudaErrorLaunchFailure),
                                          "prewarm_superbatch engram_wkv", err_out);
                    }
                }
                continue;
            }
            void* dummy_out = e.out_bf16 ? static_cast<void*>(d_q_local_) : static_cast<void*>(d_sub_out_);
            bool clt_fatal = false;
            cudaError_t clt_err = cudaSuccess;
            (void)ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                d_act_fp8_, d_act_scale_, e.w_weight, e.w_scale, dummy_out, e.out_bf16,
                warm_m, e.N, e.K, e.w_row_off, stream_, sb_cfg, false, &clt_fatal, &clt_err,
                /*allow_alloc=*/false);
            if (clt_fatal) {
                mark_teardown_quarantined();
                const cudaError_t perr = cudaPeekAtLastError();
                const cudaError_t ferr = (clt_err != cudaSuccess) ? clt_err
                                       : ((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure);
                return check_cuda(ferr, "prewarm_superbatch mxfp8 4k fatal", err_out);
            }
            if (!check_cuda(cudaPeekAtLastError(), "prewarm_superbatch mxfp8 4k", err_out)) {
                mark_teardown_quarantined();
                return false;
            }
            if (cfg_.max_batch_tokens >= 8192) {
                clt_fatal = false;
                clt_err = cudaSuccess;
                (void)ds41::prefill_sb::launch_prefill_rowsplit_mxfp8(
                    d_act_fp8_, d_act_scale_, e.w_weight, e.w_scale, dummy_out, e.out_bf16,
                    std::min(cfg_.max_batch_tokens, 8192), e.N, e.K, e.w_row_off, stream_, sb_cfg, false, &clt_fatal, &clt_err,
                    /*allow_alloc=*/false);
                if (clt_fatal) {
                    mark_teardown_quarantined();
                    const cudaError_t perr = cudaPeekAtLastError();
                    const cudaError_t ferr = (clt_err != cudaSuccess) ? clt_err
                                           : ((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure);
                    return check_cuda(ferr, "prewarm_superbatch mxfp8 8k fatal", err_out);
                }
                if (!check_cuda(cudaPeekAtLastError(), "prewarm_superbatch mxfp8 8k", err_out)) {
                    mark_teardown_quarantined();
                    return false;
                }
            }
        }
        if (bf16_w && bf16_n > 0 && bf16_k > 0) {
            for (size_t wi = 0; wi < ds41::prefill_sb::kNumWarmMs; ++wi) {
                const int wm = ds41::prefill_sb::kWarmMs[wi];
                if (wm > cfg_.max_batch_tokens) continue;
                bool clt_fatal = false;
                (void)ds41::prefill_sb::launch_prefill_cublaslt_bf16_single(
                    d_x_norm_, bf16_w, d_q_local_, true, wm, bf16_n, bf16_k, 1.0f, stream_, &clt_fatal,
                    /*allow_alloc=*/false);
                if (clt_fatal) {
                    mark_teardown_quarantined();
                    const cudaError_t perr = cudaPeekAtLastError();
                    return check_cuda((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure,
                                      "prewarm_superbatch bf16 fatal", err_out);
                }
                if (!check_cuda(cudaPeekAtLastError(), "prewarm_superbatch bf16", err_out)) {
                    mark_teardown_quarantined();
                    return false;
                }
                // Also prewarm FP32-out BF16 cuBLASLt (used by L2/L8/L14 comp_wkv & comp_wgate)
                // to eliminate the +85 ms cold cubin load on the first PF_4K!
                clt_fatal = false;
                (void)ds41::prefill_sb::launch_prefill_cublaslt_bf16_single(
                    d_x_norm_, bf16_w, d_sub_out_, false, wm, bf16_n, bf16_k, 1.0f, stream_, &clt_fatal,
                    /*allow_alloc=*/false);
                if (clt_fatal) {
                    mark_teardown_quarantined();
                    const cudaError_t perr = cudaPeekAtLastError();
                    return check_cuda((perr != cudaSuccess) ? perr : cudaErrorLaunchFailure,
                                      "prewarm_superbatch bf16_fp32 fatal", err_out);
                }
                if (!check_cuda(cudaPeekAtLastError(), "prewarm_superbatch bf16_fp32", err_out)) {
                    mark_teardown_quarantined();
                    return false;
                }
            }
        }
        if (!check_cuda(cudaStreamSynchronize(stream_), "prewarm_superbatch sync", err_out)) {
            mark_teardown_quarantined();
            return false;
        }
        return true;
    } else {
        if (!check_cuda(ds41_prefill_prewarm_cublaslt(
                entries.data(), entries.size(),
                d_act_fp8_, d_act_scale_, d_q_local_,
                d_x_norm_, bf16_w, bf16_n, bf16_k,
                cfg_.max_batch_tokens, stream_), "ds41_prefill_prewarm_cublaslt", err_out)) {
            mark_teardown_quarantined();
            return false;
        }
        return true;
    }
}

void Ds41Tp4Runtime::ensure_w2_l2_pin_limit(size_t pin_bytes) noexcept {
    if (l2_persist_max_bytes_ == 0u || l2_policy_max_win_bytes_ == 0u || pin_bytes == 0u) return;
    const size_t clamped = std::min(pin_bytes, l2_persist_max_bytes_);
    if (clamped > l2_persist_cur_bytes_) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, clamped) == cudaSuccess) {
            l2_persist_cur_bytes_ = clamped;
        }
    }
}

void Ds41Tp4Runtime::reset_w2_l2_pin_limit() noexcept {
    if (l2_persist_cur_bytes_ == 0u) return;
    if (stream_) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0u;
        (void)cudaStreamSetAttribute(stream_, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
    (void)cudaCtxResetPersistingL2Cache();
    (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    l2_persist_cur_bytes_ = 0u;
}

bool Ds41Tp4Runtime::sync_all_streams_for_vmm_unmap() noexcept {
    if (teardown_quarantined_ || kv_pool_.gpu_sync_lost() || aux_stream_drain_failed_ || async_ckpt_faulted_) {
        mark_teardown_quarantined();
        return false;
    }
    if (s_ckpt_ && cudaStreamSynchronize(s_ckpt_) != cudaSuccess) {
        async_ckpt_faulted_ = true;
        mark_teardown_quarantined();
        return false;
    }
    if (s_aux_ && cudaStreamSynchronize(s_aux_) != cudaSuccess) {
        aux_stream_drain_failed_ = true;
        mark_teardown_quarantined();
        return false;
    }
    aux_stream_used_ = false;
    if (s_promo_ && cudaStreamSynchronize(s_promo_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    tp2_promo_open_ = false;
    if (s_w2_ && cudaStreamSynchronize(s_w2_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    if (comm_stream_ && cudaStreamSynchronize(comm_stream_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    if (s_mhc_ && cudaStreamSynchronize(s_mhc_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    if (s_early_ && cudaStreamSynchronize(s_early_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    if (stream_ && cudaStreamSynchronize(stream_) != cudaSuccess) {
        mark_teardown_quarantined();
        return false;
    }
    return true;
}

bool Ds41Tp4Runtime::sync_decode_output_stream(const char* tag, std::string* err_out) const {
    if (decode_blocking_sync_ && ev_decode_out_blocking_ != nullptr) {
        return check_cuda(cudaEventRecord(ev_decode_out_blocking_, stream_), tag, err_out) &&
               check_cuda(cudaEventSynchronize(ev_decode_out_blocking_), tag, err_out);
    }
    return check_cuda(cudaStreamSynchronize(stream_), tag, err_out);
}

void Ds41Tp4Runtime::destroy() {
    if (!owns_resources_) return; // never initialized, or already destroyed
    if (initialized_ && ds41::multislot_sync::env_multislot_sync_stats()) {
        const auto ms = multislot_sync_stats();
        const int rank = weights_ ? weights_->rank() : -1;
        std::fprintf(
            stderr,
            "[ds41_multislot_sync] rank=%d a1_fix=%d a3_batch_snap=%d "
            "a1_deferred=%llu a1_staged=%llu a1_prologue=%llu a1_entry_flush=%llu "
            "a1_miss_flush=%llu a1_non_prologue=%llu a1_outside=%llu a1_invalidated=%llu a1_inflight_err=%llu "
            "a3_batch_calls=%llu a3_batch_slots=%llu a3_legacy_calls=%llu\n",
            rank,
            a1_prologue_commit_fix_ ? 1 : 0,
            a3_kv_batch_snapshot_ ? 1 : 0,
            static_cast<unsigned long long>(ms.a1_deferred_commits_requested),
            static_cast<unsigned long long>(ms.a1_staged_seed_used),
            static_cast<unsigned long long>(ms.a1_graph_prologue_consumed),
            static_cast<unsigned long long>(ms.a1_eager_flushed_at_entry),
            static_cast<unsigned long long>(ms.a1_flushed_on_miss),
            static_cast<unsigned long long>(ms.a1_flushed_non_prologue),
            static_cast<unsigned long long>(ms.a1_flushed_outside_draft),
            static_cast<unsigned long long>(ms.a1_invalidated_before_flush),
            static_cast<unsigned long long>(ms.a1_inflight_invalidated_on_err),
            static_cast<unsigned long long>(ms.a3_batched_snapshot_calls),
            static_cast<unsigned long long>(ms.a3_batched_snapshot_slots),
            static_cast<unsigned long long>(ms.a3_legacy_snapshot_calls));
    }
    if (const auto* cache = initialized_ && weights_ ? weights_->embed_cache() : nullptr) {
        const auto s = cache->stats();
        std::fprintf(stderr, "[ds41_tp4] rank=%d embed.weight offload: %llu rows staged, %llu read from NVMe in %llu batches\n",
                     weights_->rank(), static_cast<unsigned long long>(s.rows),
                     static_cast<unsigned long long>(s.nvme_rows), static_cast<unsigned long long>(s.batches));
    }
    if (teardown_quarantined_ && !initialized_) {
        // Prior teardown already quarantined unresolved GPU resources: never release on repeated destruction!
        return;
    }
    const bool already_quarantined = teardown_quarantined_;
    // If already faulted/quarantined, abort proxy before stream sync so any GPU cold-waiter wakes up.
    // On clean teardown, let stream sync finish before destroy_nvme_offload() stops & joins proxy.
    if (already_quarantined || nvme_offload_is_faulted()) {
        tp2_proxy_.abort_on_fault(ds41::tp2::NvmeFaultCode::Aborted);
        if (draft_expert_wait_.active()) weights_->draft_expert_store()->abort(already_quarantined);
    }
    if (!already_quarantined) reset_w2_l2_pin_limit();
    const bool vmm_on = kv_pool_.vmm_enabled();
    bool teardown_sync_lost = already_quarantined || kv_pool_.gpu_sync_lost() || async_ckpt_faulted_;
    if (!teardown_sync_lost) {
        if (s_ckpt_ && cudaStreamSynchronize(s_ckpt_) != cudaSuccess) teardown_sync_lost = true;
        if (s_aux_ && cudaStreamSynchronize(s_aux_) != cudaSuccess) teardown_sync_lost = true;
        if (s_promo_ && cudaStreamSynchronize(s_promo_) != cudaSuccess) teardown_sync_lost = true;
        if (s_w2_ && cudaStreamSynchronize(s_w2_) != cudaSuccess) teardown_sync_lost = true;
        if (comm_stream_ && cudaStreamSynchronize(comm_stream_) != cudaSuccess) teardown_sync_lost = true;
        if (s_mhc_ && cudaStreamSynchronize(s_mhc_) != cudaSuccess) teardown_sync_lost = true;
        if (s_early_ && cudaStreamSynchronize(s_early_) != cudaSuccess) teardown_sync_lost = true;
        if (stream_) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) teardown_sync_lost = true;
        } else if (vmm_on) {
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) teardown_sync_lost = true;
        }
    }
    if (teardown_sync_lost) {
        // Propagate ANY failed teardown fence (regardless of KV allocation backend!) into
        // kv_pool_ and latch permanent runtime quarantine so ~Ds41Tp4Runtime() never frees skipped bufs!
        teardown_quarantined_ = true;
        kv_pool_.set_vmm_gpu_sync_lost();
    }
    bool preserve_gpu_bufs = teardown_quarantined_;
    destroy_nvme_offload(preserve_gpu_bufs);
    preserve_gpu_bufs = preserve_gpu_bufs || teardown_quarantined_;
    stop_draft_experts(preserve_gpu_bufs);
    async_ckpt_fsm_ = ds41::sync_opt::AsyncCkptFsm{};
    async_ckpt_layout_ = ds41::sync_opt::AsyncCkptLayout{};
    async_ckpt_dst_ = nullptr;
    async_ckpt_meta_.invalidate();
    async_ckpt_on_complete_ = nullptr;
    if (!preserve_gpu_bufs) {
        if (ev_decode_out_blocking_) { (void)cudaEventDestroy(ev_decode_out_blocking_); }
        if (ev_auto_seed_out_) { (void)cudaEventDestroy(ev_auto_seed_out_); }
        if (ev_dspark_seed_h2d_done_) { (void)cudaEventDestroy(ev_dspark_seed_h2d_done_); }
        if (h_dspark_seed_slot_) { (void)cudaFreeHost(h_dspark_seed_slot_); }
        if (h_dspark_seed_pos_) { (void)cudaFreeHost(h_dspark_seed_pos_); }
        if (ev_ckpt_ready_) { (void)cudaEventDestroy(ev_ckpt_ready_); }
        if (ev_ckpt_done_) { (void)cudaEventDestroy(ev_ckpt_done_); }
        if (s_ckpt_) { (void)cudaStreamDestroy(s_ckpt_); }
        if (h_ckpt_stage_) { (void)cudaFreeHost(h_ckpt_stage_); }
        if (d_ckpt_dspark_stage_) { (void)cudaFree(d_ckpt_dspark_stage_); }
        decode_graphs_.invalidate_all();
        invalidate_dspark_body_graphs();
        for (cudaStream_t s : {stream_, s_aux_, s_mhc_, s_early_, s_w2_, comm_stream_, s_ckpt_}) {
            if (s != nullptr) {
                ds41_prefill_cublaslt_clear_stream(s);
                ds41::prefill_sb::clear_superbatch_cublaslt_stream(s);
            }
        }
        ds41_prefill_cublaslt_clear_stream(nullptr);
        ds41::prefill_sb::clear_superbatch_cublaslt_stream(nullptr);
    }
    ev_decode_out_blocking_ = nullptr;
    decode_blocking_sync_ = false;
    ev_auto_seed_out_ = nullptr;
    ev_dspark_seed_h2d_done_ = nullptr;
    h_dspark_seed_slot_ = nullptr;
    h_dspark_seed_pos_ = nullptr;
    dspark_seed_h2d_pending_ = false;
    a6_seed_h2d_faulted_ = false;
    auto_seed_overlapped_pending_ = false;
    a6_overlap_autoseed_enabled_ = false;
    ev_ckpt_ready_ = nullptr;
    ev_ckpt_done_ = nullptr;
    s_ckpt_ = nullptr;
    h_ckpt_stage_ = nullptr;
    h_ckpt_stage_cap_ = 0u;
    d_ckpt_dspark_stage_ = nullptr;
    d_ckpt_dspark_stage_elems_ = 0u;
    a7_async_ckpt_enabled_ = false;
    async_ckpt_faulted_ = false;
    comp_pair_preloaded_ = false;
    kv_cap_prechecked_ = false;
    prestaged_engram_mask_ = 0u;
    aux_stream_used_ = false;
    aux_stream_drain_failed_ = false;
    forward_is_prefill_ = false;
    pending_force_prefill_class_ = false;
    force_prefill_class_active_ = false;
    if (!preserve_gpu_bufs) unload_eagle3();
    auto is_carveout_ptr = [&](const void* p) noexcept -> bool {
        for (const void* cp : tp2_carveout_ptrs_) {
            if (cp == p) return true;
        }
        return false;
    };
    auto freep = [&preserve_gpu_bufs, &is_carveout_ptr](auto*& p) {
        if (p) {
            if (!preserve_gpu_bufs && !is_carveout_ptr(static_cast<const void*>(p))) {
                cudaFree(p);
            }
            p = nullptr;
        }
    };
    auto freeh = [&preserve_gpu_bufs](auto*& p) {
        if (p) {
            if (!preserve_gpu_bufs) cudaFreeHost(p);
            p = nullptr;
        }
    };
    freep(d_rope_freqs_);
    freep(d_slot_ids_); freep(d_token_ids_); freep(d_positions_);
    freep(d_c4_slot_sp_); freep(d_c4_pos_sp_);
    freep(d_c4_cblk_sp_); freep(d_c4_ccnt_sp_);
    freep(d_c4_local_topk_); freep(d_c4_local_topk_n_);
    c4_cand_sp_cap_ = 0;
    inline_win_p0_ = -1;
    freep(d_batch_win_prev_); freep(d_slot_base_pos_);
    freep(d_h4_a_); freep(d_h4_b_);
    freep(d_slice_sum_);
    l20_resume_ = ds41::l20_ckpt::Resume{};
    l20_cap_ = nullptr;
    l20_store_ = ds41::l20_ckpt::Store{};
    freep(d_l20_ckpt_);
    prefill_slice_cuts_ = nullptr;
    prefill_slice_yield_ = nullptr;
    freep(d_pre_mix_a_); freep(d_pre_mix_b_);
    freep(d_hc_mixes_); freep(d_hc_post_); freep(d_hc_comb_); freep(d_mhc_rsqrt_);
    freep(d_mhc_rsqrt_b_); freep(d_mhc_split_scratch_); freep(d_mhc_arrive_ctr_);
    freep(d_mhc_sq_part_); freep(d_mhc_inv_rms_); freep(d_mhc_barrier_);
    freep(d_mhc_x_raw_tmp_); freep(d_mhc_sq_h4_8_); freep(d_mhc_sq_x_8_);
    freep(d_pdl_epilogue_scratch_);
    auto free_arena_member = [&](auto*& p) {
        if (p) {
            if (!d_pf_scratch_arena_ && !preserve_gpu_bufs) cudaFree(p);
            p = nullptr;
        }
    };
    free_arena_member(d_flash_split_o_); free_arena_member(d_flash_split_ml_);
    freep(d_idx_split_val_); freep(d_idx_split_idx_); freep(d_idx_split_cnt_);
    freep(d_x_norm_); freep(d_sub_out_);
    freep(d_sub_out_bf16_); freep(d_sub_out_band_bf16_);
    freep(d_act_fp8_); freep(d_act_scale_);
    free_arena_member(d_qr_); free_arena_member(d_q_local_); free_arena_member(d_kv_win_cur_);
    free_arena_member(d_o_local_); free_arena_member(d_o_mid_local_);
    o_local_bytes_ = 0u;
    free_arena_member(d_comp_ckv_); free_arena_member(d_comp_cscore_); free_arena_member(d_comp_latent_);
    free_arena_member(d_iq_); free_arena_member(d_iq_packed_); free_arena_member(d_iw_);
    freep(d_comp_topk_); freep(d_comp_topk_n_);
    freep(d_topk_phys_);
    topk_phys_cap_ = 0;
    topk_phys_resolved_src_ = -1;
    freep(d_cqsp64_topk_phys_);
    cqsp64_topk_phys_cap_ = 0;
    cqsp64_phys_resolved_src_ = -1;
    p15k_phys_topk_ptr_ = nullptr;
    p15k_phys_resolved_src_ = -1;
    cqsp64_phys_resolved_m_sp_ = 0;
    free_arena_member(d_lctx_ord_scores_); freep(d_lctx_hist0_); freep(d_lctx_hist1_);
    freep(d_lctx_piv_ord_); freep(d_lctx_piv_idx_);
    freep(d_lctx_out_cnt_); freep(d_lctx_piv_cnt_); free_arena_member(d_lctx_blk_max_);
    lctx_ws_max_m_ = 0; lctx_ws_max_c_len_ = 0;
    freep(d_csa2_super_c_); freep(d_csa2_r_lo_); freep(d_csa2_r_hi_);
    csa2_cert_max_pages_ = 0;
    freep(d_cqsp64_inv_rope_tab_);
    cqsp64_inv_rope_cache_.configure(0, 0);
    freep(d_tp4_idx_local_val_); freep(d_tp4_idx_local_idx_);
    freep(d_tp4_idx_gather_val_); freep(d_tp4_idx_gather_idx_);
    tp4_idx_max_m_ = 0;
    freep(d_cand_blocks_); freep(d_cand_count_);
    freep(d_router_raw_); freep(d_router_eids_); freep(d_tetris_eids_); freep(d_router_rw_);
    freep(d_vis_chunk_rows_); freep(d_vis_embed_idx_); freep(d_vis_row_mask_);
    freeh(h_vis_chunk_rows_); freeh(h_vis_embed_idx_); freeh(h_vis_row_mask_);
    vis_buf_cap_ = 0;
    vis_chunk_active_ = false;
    pending_vision_inject_ = ds41::vision::VisionInjectDesc{};
    freep(d_cert_router_surv_mask_);
    freep(d_cert_router_cand_eids_); freep(d_cert_router_cand_cnt_); freep(d_cert_router_arrive_);
    freep(d_active_exp_); freep(d_expert_offs_); freep(d_expert_mid_); freep(d_expert_rows_);
    freep(d_pair_rw_); freep(d_tok_to_pairs_); freep(d_pair_slot_); freep(d_num_active_);
    freep(d_moe_act_fp8_); freep(d_moe_act_sc_); free_arena_member(d_moe_pair_out_);
    free_arena_member(d_moe_out_band_); freep(d_moe_ticket_); freep(d_moe_work_ctr_); freep(d_wide_csr_tile_counts_); freep(d_moe_lpt_state_);
    freep(d_moe_tile_ei_); freep(d_moe_tile_moff_); freep(d_moe_num_tiles_);
    freep(d_p16a_work_items_); freep(d_p16a_num_work_);
    p16a_work_cap_ = 0;
    tile_moe_ready_ = false;
    freep(d_moe_sparse_ei_); freep(d_moe_num_sparse_);
    freep(d_moe_dense_tile_ei_); freep(d_moe_dense_tile_moff_); freep(d_moe_num_dense_tiles_);
    free_arena_member(d_shared_gate_); free_arena_member(d_shared_up_); free_arena_member(d_shared_act_);
    freep(d_shared_act_fp8_); freep(d_shared_act_sc_);
    freep(d_sh_p12_scratch_); freep(d_sh_p12_ctr_);
    freep(d_sh_pair_buf_); freep(d_sh_pair_ctr_);
    freep(d_wormhole_wave_sync_);
    free_arena_member(d_shared_out_);
    freep(d_engram_rows_); freep(d_engram_rows_l14_); free_arena_member(d_engram_kv_);
    freep(d_pf_scratch_arena_);
    pf_scratch_arena_bytes_ = 0u;
    pf_scratch_saved_bytes_ = 0u;
    pf_scratch_enabled_     = false;
    freep(d_engram_dedup_src_); freep(d_engram_dedup_map_);
    freep(d_sharded_ag_tx_); freep(d_sharded_ag_buf_);
    sharded_max_m_ = 0;
    freep(d_comp_pair_even_); freep(d_comp_save_even_);
    freep(d_logits_local_);
    freep(d_masked_);
    freep(d_masked_logits_);
    freep(d_draft_logits_local_);
    bv_draft_rows_cap_ = 0;
    bv_draft_v_local_ = 0;
    bv_items_cap_ = 0;
    bv_slots_cap_ = 0;
    freep(d_bv_t_row_); freep(d_bv_d_row_); freep(d_bv_tok_ids_);
    freep(d_bv_sam_kind_); freep(d_bv_sam_tok_); freep(d_bv_sam_alpha_);
    freep(d_bv_inv_tp_); freep(d_bv_inv_tq_);
    freep(d_bv_r2_t_row_); freep(d_bv_r2_d_row_);
    freep(d_bv_r2_sam_kind_); freep(d_bv_r2_sam_tok_); freep(d_bv_r2_sam_alpha_);
    freep(d_bv_r2_inv_tp_); freep(d_bv_r2_inv_tq_);
    freep(d_bv_log_w_); freep(d_bv_logz_p_); freep(d_bv_logz_q_);
    freep(d_bv_seeds_); freep(d_bv_pos_);
    freep(d_bv_lse_part_); freep(d_bv_lse_out_); freep(d_bv_all_lse_);
    freep(d_bv_res_part_); freep(d_bv_res_out_); freep(d_bv_all_res_);
    freep(d_bv_slot_seeds_); freep(d_bv_slot_base_pos_);
    freep(d_bv_slot_k_); freep(d_bv_slot_draft_off_); freep(d_bv_slot_item_off_);
    freep(d_bv_slot_fork_item_idx_);
    freep(d_bv_r1_slots_); freep(d_bv_results_);
    freeh(h_bv_results_);
    freep(d_bv_r2_bonus_dom_);
    freep(d_bv_sparse_sup_); freep(d_bv_sparse_part_); freep(d_bv_sparse_dec_);
    freeh(h_bv_sparse_dec_);
    freep(d_cert_x_norms_); freep(d_cert_coarse_); freep(d_cert_best_lb_); freep(d_cert_seed_v_);
    freep(d_cert_surv_ids_); freep(d_cert_n_surv_); freep(d_g16_thresholds_); freep(d_dspark_g16_cand_);
    cert_head_rows_ = 0;
    freep(d_arg_scores_); freep(d_arg_ids_);
    freep(d_lm_arg_local_); freep(d_lm_arg_gather_);
    {
        freeh(h_stage_stamps_);
        freep(d_stage_stamps_);
        draft_profile_pending_ = false;
        freeh(h_fwd_slot_ids_);
        freeh(h_fwd_token_ids_);
        for (auto& seg : embed_stage_segs_) {
            freeh(seg.h_rows);
            freeh(seg.h_row_idx);
        }
        freep(d_embed_staged_);
        freep(d_embed_row_idx_);
        embed_stage_next_ = 0;
        embed_staged_tokens_ = 0;
        freeh(h_fwd_positions_);
        freeh(h_fwd_tap_dst_);
        freeh(h_fwd_pair_even_);
        freeh(h_fwd_save_even_);
        freeh(h_fwd_win_prev_);
        freeh(h_fwd_seeds_);
        freeh(h_fwd_spos_);
        freeh(h_fwd_temps_);
        freeh(h_lm_arg_out_);
        freeh(h_row_fault_);
        freeh(h_masked_);
        freeh(h_row_logits_);
        if (h_fault_sink_) { // no kernel may see the freed pointer
            if (!preserve_gpu_bufs) {
                log_new_faults();
                const ds41::router_guard::FaultSink* none = nullptr;
                (void)cudaMemcpyToSymbol(ds41::router_guard::g_fault_sink, &none, sizeof(none));
                const uint32_t* no_word = nullptr;
                (void)cudaMemcpyToSymbol(ds41::router_guard::g_ring_fault, &no_word, sizeof(no_word));
            }
        }
        freeh(h_fault_sink_);
        freeh(h_fault_sink_ext_);
        slot_cleared_seq_ext_.clear();
        slot_logged_seq_ext_.clear();
        freeh(h_tetris_eids_);
        freeh(h_dec_meta_slab_);
        tetris_last_m_ = 0;
        tetris_last_tap_mask_ = 0u;
    }
    freep(d_dec_meta_slab_);
    freep(d_sample_seeds_); freep(d_sample_pos_); freep(d_sample_temps_); freep(d_sample_top_ps_);
    freep(d_slot_taps_); freep(d_batch_taps_);
    freep(d_slot_last_hidden_); freep(d_batch_last_hidden_);
    freep(d_pre_think_carry_ckv_); freep(d_pre_think_carry_cscore_); freep(d_pre_think_ag_buf_);
    pre_think_ckpt_enabled_ = false;
    pre_think_prompt_seq_len_.clear();
    pre_think_prompt_epoch_.clear();
    pre_think_arm_seq_len_.clear();
    pre_think_arm_epoch_.clear();
    pre_think_carry_seq_len_.clear();
    pre_think_carry_epoch_.clear();
    pre_think_carry_mask_.clear();
    pre_think_targets_scratch_.clear();
    freep(d_tap_slot_dst_);
    freep(d_dspark_main_in_); freep(d_dspark_main_x_); freep(d_dspark_main_kv_);
    freep(d_dspark_main_pos_); freep(d_dspark_slot_ids_);
    freep(d_dspark_win_start_); freep(d_dspark_win_count_);
    freep(d_dspark_part_s_); freep(d_dspark_part_id_);
    freep(d_dspark_part_top2_); freep(d_dspark_top8_out_);
    freep(d_dspark_act_fp8_); freep(d_dspark_act_scale_);
    freep(d_dspark_head_x_); freep(d_dspark_prev_toks_); freep(d_dspark_conf_);
    for (int m = 0; m < kDsparkLayers; ++m) freep(d_dspark_win_kv_[static_cast<size_t>(m)]);
    freep(d_dspark_seed_taps_); freep(d_dspark_seed_x_); freep(d_dspark_seed_kv_);
    freep(d_dspark_seed_pos_); freep(d_dspark_seed_slot_); freep(d_dspark_seed_row_);
    freep(d_dspark_seed_act_fp8_); freep(d_dspark_seed_act_sc_);
    freep(d_dspark_step_pack_);
    freep(d_dspark_gather_pack_);
    freep(d_dspark_out_all_);
    freep(d_dspark_sparse_local_);
    freep(d_dspark_sparse_gather_);
    freep(d_dspark_mhc_split_);
    freep(d_dspark_mhc_arrive_);
    freep(d_dspark_dedup_ids_);
    freep(d_proposal_scales_);
    freep(d_fork_meta_);
    // buffers
    freep(d_p19c_tables_); freep(d_p19c_suffix_tbls_);
    freep(d_p19c_ctx_); freep(d_p19c_ctx_len_);
    freep(d_p19c_sam_tok_); freep(d_p19c_sam_phat_); freep(d_p19c_sam_order_);
    freep(d_p19c_ent_local_); freep(d_p19c_ent_all_);
    freep(d_p19c_h_buckets_); freep(d_p19c_row_cB_); freep(d_p19c_row_cM_);
    freep(d_p19c_step_out_);
    freeh(h_p19c_step_out_);
    freeh(h_p19c_h_buckets_);
    freep(d_p19c_base_b_); freep(d_p19c_mk_m_);
    freep(d_p19c_mom_part_); freep(d_p19c_psam_part_);
    freep(d_p19c_r2_piggy_out_); freep(d_p19c_r2_piggy_all_);
    freep(d_p19c_merged_mom_); freep(d_p19c_merged_psam_);
    freeh(h_p19c_merged_mom_);
    freeh(h_p19c_merged_psam_);
    p19c_slots_cap_ = 0; p19c_bm_rows_cap_ = 0; p19c_bm_v_local_ = 0; p19c_r2_items_cap_ = 0;
    p19c_last_step_valid_ = false;
    // buffers
    freep(d_p25b_oco_inv_tau_); freep(d_p25b_eff_cB_); freep(d_p25b_eff_cM_);
    freep(d_p25b_sp_tbls_); freep(d_p25b_sp_ctx_); freep(d_p25b_sp_ctx_len_);
    freep(d_p25b_hfd_slot_ids_);
    p25b_slots_cap_        = 0;
    p25b_oco_scale_active_ = false;
    p25b_sp_active_        = false;
    p25b_hfd_gate_active_  = false;
    p25b_hfd_any_allowed_  = true;
    p25b_hfd_all_allowed_  = true;
    freep(d_override_conf_proj_);
    freep(d_override_markov_embed_);
    freep(d_override_markov_head_);
    override_conf_proj_    = DenseTensorView{};
    override_markov_embed_ = DenseTensorView{};
    override_markov_head_  = DenseTensorView{};
    if (!preserve_gpu_bufs) {
        ds41::causal_refiner::free_refiner_weights(causal_refiner_w_);
        ds41::causal_refiner::free_refiner_scratch(causal_refiner_scratch_);
        ds41::res16::free_device_adapter(res16_adapter_);
        ds41::res16::free_device_scratch(res16_scratch_);
    } else {
        causal_refiner_w_ = {};
        causal_refiner_scratch_ = {};
        res16_adapter_ = {};
        res16_scratch_ = {};
    }
    freep(d_b2_weights_);
    freep(d_b2_ctx_);
    freeh(h_b2_ctx_);
    b2_adapter_ = {};
    dspark_override_digest_u64_ = 0ULL;
    dspark_conf_x_pre_ptr_ = nullptr;
    proposal_scales_dynamic_ = false;
    proposal_scales_staged_once_ = false;
    {
        freeh(h_dspark_slot_ids_);
        freeh(h_dspark_win_start_);
        freeh(h_dspark_win_count_);
        freeh(h_dspark_draft_ids_);
        freeh(h_dspark_draft_pos_);
        freeh(h_dspark_dedup_ids_);
        freeh(h_dspark_prev_);
        freeh(h_dspark_seeds_);
        freeh(h_dspark_spos_);
        freeh(h_dspark_temps_);
        freeh(h_dspark_top_ps_);
        freeh(h_dspark_conf_);
        freeh(h_dspark_step_pack_);
        freeh(h_dspark_top8_out_);
        if (h_dspark_meta_slab_) {
            if (!preserve_gpu_bufs) {
                static_cast<ds41::dspark_p17f::DsparkHostState*>(h_dspark_meta_slab_)->release_packed7();
            }
            freeh(h_dspark_meta_slab_);
        }
        freeh(h_dspark_sparse_gather_);
        freeh(h_dspark_stamps_);
        d_dspark_stamps_ = nullptr;
        freeh(h_dspark_stream_mb_);
        freeh(h_c1_);
        d_c1_ = nullptr;
        freep(d_dspark_meta_slab_);
        freep(d_dspark_sparse_local_);
        freep(d_dspark_sparse_gather_);
        d_dspark_stream_mb_ = nullptr;
        dspark_stream_gen_ = 0ULL;
        dspark_stream_mb_armed_ = false;
        pending_dspark_seed_ = false;
        pending_dspark_seed_count_ = 0;
        pending_batch_seed_slots_.clear();
        pending_batch_seed_rows_.clear();
        pending_batch_seed_pos_.clear();
        h_win_prev_scratch_ = SwaWinPrevScratch{};
        pending_batch_win_commit_ = false;
        pending_batch_win_commit_count_ = 0;
        a1_prologue_commit_fix_ = false;
        a3_kv_batch_snapshot_ = false;
        dspark_shard_main_proj_ = false;
        defer_dspark_seed_ = true;
        dspark_mtp2_demand_prune_ = true;
        graph_ring_argmax_ = true;
        dspark_fast_p17f_ = true;
        dspark_ring_graph_ = true;
        dspark_graph_ = true;
        tc_decode_gemv_ = true;
        decode_fused_ = true;
        dspark_body_opt_ = true;
        batch_invariant_exact_ = 1;
        dspark_win_kv_ = true;
        dspark_dense_fp4_want_ = false;
        dspark_direct_mr_ = true;
        dspark_mk_int8_tristate_ = -1;
        dspark_shard_qkv_ = false;
        dspark_shard_qkv_max_m_ = 128;
        dspark_wait_l2pf_ = false;
        dspark_c16_blk_ = 0;
        inflight_dspark_win_slots_.fill(0ULL);
        multislot_sync_stats_ = {};
        h_dspark_miss_slots_.clear();
        h_dspark_miss_pos_.clear();
        h_dspark_cands_.clear();
        h_dspark_top4_all_.clear();
        last_draft_top16_pi1_.clear();
        last_draft_top16_is_pi_.clear();
        last_draft_top8_valid_ = false;
        last_draft_top8_is_pi_ = false;
        last_draft_top8_K_     = 0;
        last_draft_top8_B_     = 0;
        last_draft_sparse_valid_ = false;
        last_draft_sparse_K_     = 0;
    }
    {
        if (!preserve_gpu_bufs) {
            if (owned_dspark_int8_head_.w_int8) {
                ds41::cert_p17c::cuda::DecoupledHi4Plane dec{};
                if (ds41::cert_p17c::cuda::lookup_decoupled_hi4_plane(
                        owned_dspark_int8_head_.w_int8,
                        owned_dspark_int8_head_.vocab_local,
                        owned_dspark_int8_head_.hidden_size, dec)) {
                    ds41::cert_p17c::cuda::unregister_decoupled_hi4_plane(owned_dspark_int8_head_.w_int8);
                    if (dec.hi4_plane)     cudaFree(const_cast<uint8_t*>(dec.hi4_plane));
                    if (dec.row_bound_hi4) cudaFree(const_cast<float*>(dec.row_bound_hi4));
                }
                cudaFree(const_cast<int8_t*>(owned_dspark_int8_head_.w_int8));
            }
            if (owned_dspark_int8_head_.row_scale) cudaFree(const_cast<float*>(owned_dspark_int8_head_.row_scale));
            if (owned_dspark_int8_head_.row_wnorm) cudaFree(const_cast<float*>(owned_dspark_int8_head_.row_wnorm));
            if (owned_dspark_int8_head_.row_bound) cudaFree(const_cast<float*>(owned_dspark_int8_head_.row_bound));
        }
        owned_dspark_int8_head_ = CertInt8HeadView{};
        dspark_head_bf16_refine_ = false;
        freep(d_dspark_int4_w_);
        freep(d_dspark_int4_amax_);
        d_dspark_int4_rscale_ = nullptr;
        dspark_int4_v_local_  = 0;
        dspark_int4_hidden_   = 0;
        freep(d_dspark_mk_i8_w_);
        freep(d_dspark_mk_i8_sc_);
        if (!preserve_gpu_bufs) dvoc::release(draft_vocab_, draft_vocab_packed_);
        draft_vocab_           = {};
        draft_vocab_packed_    = {};
        dspark_mk_i8_src_      = nullptr;
        dspark_mk_i8_v_local_  = 0;
        dspark_mk_i8_d_mk_     = 0;
        dspark_mk_i8_head_off_ = 0;
        freep(d_dspark_sl_local_);
        freep(d_dspark_sl_gather_);
        dspark_sl_cap_k_ = 0;
        gumbel_1ag_ready_ = false;
        dspark_mk_int8_ready_ = false;
        dspark_mk_shortlist_1ag_ready_ = false;
        if (!preserve_gpu_bufs) release_dspark_dense_fp4();
        freep(dspark_svd_scratch_.d_z_f32);
        freep(dspark_svd_scratch_.d_z_q);
        freep(dspark_svd_scratch_.d_z_scale);
        freep(dspark_svd_scratch_.d_cand_ids);
        dspark_svd_scratch_ = dspark_svd::DsparkSvdHeadScratch{};
    }
    dspark_win_last_pos_.clear();
    dspark_win_valid_count_.clear();
    dspark_win_slot_epoch_.clear();
    invalidate_batch_row_state();
    for (int L = 0; L < kNumLayers; ++L) {
        freep(d_hc_attn_hilo_[L]);
        freep(d_hc_ffn_hilo_[L]);
    }
    freep(d_hc_fn_hilo_scratch_);
    kv_pool_.destroy(preserve_gpu_bufs);
    if (kv_pool_.gpu_sync_lost()) {
        teardown_quarantined_ = true;
        preserve_gpu_bufs = true;
    }
    if (!preserve_gpu_bufs) release_enc_cqsp64_weights();
    release_paired_32k_scratch(preserve_gpu_bufs);
    for (int i = 0; i < 2; ++i) {
        freep(d_pp_qkv_ag_[i]);
        freep(d_pp_wo_a2a_tx_[i]);
        freep(d_pp_wo_a2a_rx_[i]);
        freep(d_pp_moe_ag_[i]);
    }
    freep(d_pp_win_prev_b_);
    freep(d_pp_dense_ctr_);
    pp_scratch_max_mb_ = 0;
    auto destroy_ev = [&preserve_gpu_bufs](cudaEvent_t& e) {
        if (e) {
            if (!preserve_gpu_bufs) cudaEventDestroy(e);
            e = nullptr;
        }
    };
    for (int b = 0; b < kMaxSpW2Bands; ++b) {
        destroy_ev(sp_w2_ev_[b]);
        destroy_ev(sp_w2_tx_ev_[b]);
    }
    destroy_ev(sp_moe_ag_done_ev_);
    destroy_ev(sp_comm_done_ev_);
    destroy_ev(pp_ev_a_ready_);
    destroy_ev(pp_ev_b_ready_);
    destroy_ev(pp_ev_a_comm_);
    destroy_ev(pp_ev_b_comm_);
    destroy_ev(pp_ev_a_w2_rs_);
    destroy_ev(pp_ev_b_w2_rs_);
    destroy_ev(pp_ev_kv_ready_);
    destroy_ev(pp_ev_kv_done_);
    destroy_ev(p32k_ev_a2_ready_);
    destroy_ev(p32k_ev_b2_ready_);
    destroy_ev(p32k_ev_a2_comm_);
    destroy_ev(p32k_ev_b2_comm_);
    destroy_ev(p32k_ev_a2_w2_rs_);
    destroy_ev(p32k_ev_b2_w2_rs_);
    if (comm_stream_) {
        if (!preserve_gpu_bufs) {
            (void)cudaStreamSynchronize(comm_stream_);
            cudaStreamDestroy(comm_stream_);
        }
        comm_stream_ = nullptr;
    }
    destroy_ev(prof_ev0_);
    destroy_ev(prof_ev1_);
    destroy_ev(ev_moe_in_ready_);
    destroy_ev(ev_shared_done_);
    destroy_ev(ev_l2pf_trigger_);
    destroy_ev(ev_gap_l2pf_);
    destroy_ev(ev_aux_idle_);
    for (auto& seg : embed_stage_segs_) destroy_ev(seg.uploaded);
    destroy_prefill_slice_events(preserve_gpu_bufs);
    destroy_ev(ev_dspark_mhc_start_);
    destroy_ev(ev_dspark_mhc_done_);
    destroy_ev(ev_mhc_fork_);
    destroy_ev(ev_mhc_join_attn_);
    destroy_ev(ev_mhc_join_ffn_);
    destroy_ev(ev_mhc_shard_tx_done_);
    freep(d_mhc_shard_seq_);
    freep(d_mhc_shard_grp_ctr_);
    for (int l = 0; l < kNumLayers; ++l) {
        destroy_ev(ev_csr_ready_[static_cast<size_t>(l)]);
        destroy_ev(ev_w1w3_pdl_[static_cast<size_t>(l)]);
        destroy_ev(ev_w2_done_[static_cast<size_t>(l)]);
    }
    if (z2b_bridge_) {
        if (!preserve_gpu_bufs) {
            z2b_bridge_->destroy();
            delete z2b_bridge_;
        }
        z2b_bridge_ = nullptr;
    }
    for (int L = 0; L < kNumLayers; ++L) lpt_w2_rows_cache_[L] = {};
    if (preserve_gpu_bufs) (void)dense_one_.release();
    dense_one_.reset();
    if (hfd_bank_) {
        if (!preserve_gpu_bufs) {
            hfd_bank_->destroy();
            delete hfd_bank_;
        }
        hfd_bank_ = nullptr;
    }
    freep(d_hfd_keys_);
    freep(d_hfd_keys_step_);
    freep(d_hfd_bv_slot_ids_);
    freep(d_hfd_bv_v_off_);
    freep(d_hfd_bv_d_off_);
    freep(d_hfd_bv_k_neural_);
    freep(d_hfd_bv_inv_tp_);
    freep(d_hfd_bv_inv_tq_);
    hfd_keys_rows_cap_ = 0;
    hfd_upd_pending_ = false;
    destroy_ev(ev_hfd_bv_ready_);
    destroy_ev(ev_hfd_upd_done_);
    if (!preserve_gpu_bufs) {
        destroy_pb_cert_head();
        clear_glp();
        destroy_early_work();
    }
    if (s_mhc_)  {
        if (!preserve_gpu_bufs) {
            (void)cudaStreamSynchronize(s_mhc_);
            cudaStreamDestroy(s_mhc_);
        }
        s_mhc_ = nullptr;
    }
    mhc_side_mode_       = ds41::mhc_behind_ar::MhcSideStreamMode::kOff;
    mhc_shard_attn_      = false;
    mhc_core_fork_task_  = nullptr;
    mhc_shard_req_       = MhcShardReq{};
    mhc_attn_tx_forked_  = false;
    mhc_recovery_fatal_  = false;
    mhc_side_err_        = cudaSuccess;
    mhc_side_err_what_   = nullptr;
    graph_node_prio_     = false;
    if (s_w2_)   {
        if (!preserve_gpu_bufs) {
            (void)cudaStreamSynchronize(s_w2_);
            cudaStreamDestroy(s_w2_);
        }
        s_w2_ = nullptr;
    }
    c1_moe_pdl_redasync_ = false;
    c1_moe_pdl_redasync_fatal_ = false;
    c1_moe_pdl_redasync_ctrl_flags_ = 0u;
    wide_sh_enabled_ = true;
    dspark_cfg_ = DsparkDispatchCfg{};
    paired_32k_enabled_ = false;
    tp2_lm_ready_ = false;
    paired_32k_unblocked_c1_ = false;
    paired_32k_w2_decoupled_tx_allowed_ = true;
    if (s_aux_)  { if (!preserve_gpu_bufs) cudaStreamDestroy(s_aux_);  s_aux_ = nullptr; }
    if (stream_) { if (!preserve_gpu_bufs) cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (!preserve_gpu_bufs) {
        tp2_display_carveout_.release();
    } else {
        tp2_display_carveout_.detach_for_quarantine();
    }
    tp2_carveout_ptrs_.clear();
    tp2_carveout_probed_         = false;
    tp2_carveout_resident_bytes_ = 0ULL;
    tp2_ws_tails_.clear();
    initialized_ = false;
    owns_resources_ = false;
}

void Ds41Tp4Runtime::clear_glp() noexcept {
    if (d_glp_dirs_) {
        (void)cudaFree(d_glp_dirs_);
        d_glp_dirs_ = nullptr;
        d_glp_rsqrt_part_ = nullptr;
    }
    glp_enabled_ = false;
    glp_step_active_ = true;
    glp_alpha_ = 0.0f;
    glp_hook_point_ = ds41::GlpHookPoint::PostLayerResidual;
    glp_cache_namespace_id_ = ds41::glp::kStockCacheNamespaceId;
    glp_steered_count_ = 0;
    glp_layer_mask_.fill(0u);
    glp_device_bytes_ = 0u;
    invalidate_decode_graphs();
}

bool Ds41Tp4Runtime::set_glp(const ds41::GlpFile& glp, std::string* err_out) {
    clear_glp();
    if (!glp.enabled) {
        return true;
    }
    if (!std::isfinite(glp.effective_alpha) ||
        glp.effective_alpha < 0.0f ||
        glp.effective_alpha > ds41::glp::kGlpAlphaMax) {
        if (err_out) *err_out = "GLP effective_alpha must be finite and in [0.0, 8.0]";
        return false;
    }

    std::array<uint8_t, kNumLayers> mask{};
    int count = 0;
    for (const auto& entry : glp.layers) {
        if (entry.layer_index < 0 || entry.layer_index >= kNumLayers) {
            if (err_out) *err_out = "GLP layer_index out of [0..39]";
            return false;
        }
        if (static_cast<int>(entry.direction.size()) != kHiddenSize) {
            if (err_out) *err_out = "GLP direction length mismatch (expected 5120)";
            return false;
        }
        mask[entry.layer_index] = 1u;
        ++count;
    }

    glp_enabled_ = true;
    glp_alpha_ = (glp.effective_alpha == 0.0f) ? 0.0f : glp.effective_alpha;
    glp_hook_point_ = glp.hook_point;
    glp_cache_namespace_id_ = glp.cache_namespace_id;
    glp_layer_mask_ = mask;
    glp_steered_count_ = count;

    // Bit-exact 0-ULP no-op when alpha == 0.0f or 0 steered layers -> ZERO extra VRAM!
    if (glp_alpha_ == 0.0f || glp_steered_count_ == 0) {
        return true;
    }

    const size_t total_floats = static_cast<size_t>(kNumLayers) * static_cast<size_t>(kHiddenSize);
    const size_t dir_bytes = total_floats * sizeof(float);
    // DS41_GLP_FUSED: 8 KiB of FP64 rsqrt partials appended to the same allocation (flag off: 0 B).
    const size_t rsqrt_part_bytes = env_glp_fused_ffn()
        ? static_cast<size_t>(ds41::mhc_behind_ar::kMhcSplitScratchMaxM) * 8u * sizeof(double) : 0u;
    const size_t total_bytes = dir_bytes + rsqrt_part_bytes;
    std::vector<float> host_table(total_floats, 0.0f);
    for (const auto& entry : glp.layers) {
        std::memcpy(
            host_table.data() + static_cast<size_t>(entry.layer_index) * static_cast<size_t>(kHiddenSize),
            entry.direction.data(),
            static_cast<size_t>(kHiddenSize) * sizeof(float));
    }

    float* d_buf = nullptr;
    if (!check_cuda(cudaMalloc(&d_buf, total_bytes), "cudaMalloc d_glp_dirs_", err_out)) {
        clear_glp();
        return false;
    }
    if (!check_cuda(cudaMemcpy(d_buf, host_table.data(), dir_bytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy d_glp_dirs_", err_out)) {
        (void)cudaFree(d_buf);
        clear_glp();
        return false;
    }
    d_glp_dirs_ = d_buf;
    d_glp_rsqrt_part_ = (rsqrt_part_bytes > 0u)
        ? reinterpret_cast<double*>(reinterpret_cast<uint8_t*>(d_buf) + dir_bytes) : nullptr;
    glp_device_bytes_ = total_bytes;
    return true;
}

void Ds41Tp4Runtime::invalidate_decode_graphs() noexcept {
    decode_graphs_.invalidate_all();
    invalidate_dspark_body_graphs();
}

bool Ds41Tp4Runtime::reset_hfd_slot(int32_t slot_id) {
    if (!initialized_ || !hfd_bank_ || !hfd_cfg_.enabled || !hfd_bank_->valid()) {
        return true;
    }
    if (slot_id < 0 || slot_id >= hfd_bank_->view().max_slots) {
        return true;
    }
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0) != cudaSuccess) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    return hfd_bank_->reset_slot(slot_id, stream_) == cudaSuccess;
}

bool Ds41Tp4Runtime::prime_hfd_slot(int32_t slot_id, const int32_t* h_prompt_tokens, int32_t num_tokens) {
    if (!initialized_ || !hfd_bank_ || !hfd_cfg_.enabled || !hfd_bank_->valid() ||
        !h_prompt_tokens || num_tokens <= 0 || !d_token_ids_) {
        return true;
    }
    const auto& bank = hfd_bank_->view();
    if (slot_id < 0 || slot_id >= bank.max_slots) {
        return true;
    }
    if (hfd_upd_pending_ && ev_hfd_upd_done_ != nullptr) {
        if (cudaStreamWaitEvent(stream_, ev_hfd_upd_done_, 0) != cudaSuccess) {
            return false;
        }
        hfd_upd_pending_ = false;
    }
    if (hfd_bank_->reset_slot(slot_id, stream_) != cudaSuccess) {
        return false;
    }
    const int chunk_cap = std::max(1, cfg_.max_batch_tokens);
    for (int off = 0; off < num_tokens; off += chunk_cap) {
        const int nc = std::min(chunk_cap, num_tokens - off);
        if (cudaMemcpyAsync(d_token_ids_, h_prompt_tokens + off,
                            static_cast<size_t>(nc) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            return false;
        }
        const int blocks = (nc + 255) / 256;
        const int grid = (blocks > 96) ? 96 : blocks;
        ds41::hfd::rt_hfd_prime_count_kernel<<<grid, 256, 0, stream_>>>(
            d_token_ids_, nc, bank.vocab_off, bank.V_local,
            bank.d_prime_counts, bank.d_prime_touched, bank.d_prime_ntouch);
    }
    ds41::hfd::HfdConfig cfg = hfd_cfg_;
    ds41::hfd::sanitize_config(cfg);
    ds41::hfd::rt_hfd_prime_apply_kernel<<<1, 512, 0, stream_>>>(
        bank.slot_b(slot_id), bank.d_prime_counts, bank.d_prime_touched, bank.d_prime_ntouch,
        num_tokens, bank.V_local, kVocabSize,
        cfg.prime_scale, cfg.prime_min, cfg.prime_max, cfg.clamp_b);
    return cudaGetLastError() == cudaSuccess;
}

void Ds41Tp4Runtime::destroy_pb_cert_head() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freeh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    freep(d_pbc_outlier_idx_);
    freep(d_pbc_rem_idx_);
    freep(d_pbc_w_out_bf16_);
    freep(d_pbc_w_int8_);
    freep(d_pbc_blk_scale_u8_);
    freep(d_pbc_row_scale_);
    freep(d_pbc_err_norm_);
    freep(d_pbc_w_norm_);
    freep(d_pbc_x_out_);
    freep(d_pbc_x_rem_);
    freep(d_pbc_x_rem_norm_);
    freep(d_pbc_x_full_norm_);
    freep(d_pbc_max_ub_ord_);
    freep(d_pbc_n_active_);
    freep(d_pbc_row_tie_taken_);
    freep(d_pbc_exact_bitmap_);
    freep(d_pbc_row_cut_hi_);
    freep(d_pbc_row_cut_tie_);
    freep(d_pbc_row_tie_budget_);
    freep(d_pbc_active_ids_);
    freep(d_pbc_active_masks_);
    freep(d_pbc_lse_part_);
    freep(d_pbc_lse_out_);
    freep(d_pbc_all_lse_);
    freep(d_pbc_cand_part_);
    freep(d_pbc_cand_out_);
    freep(d_pbc_all_cands_);
    freep(d_pbc_r1_slots_);
    freeh(h_pbc_r1_slots_);
    freep(d_pbc_r2_log_w_lo_);
    freep(d_pbc_r2_log_w_hi_);
    freep(d_pbc_r2_logz_p_lo_);
    freep(d_pbc_r2_logz_p_hi_);
    pb_cert_head_ = ds41::pb_cert::PbCertHeadDeviceView{};
    pb_cert_ready_ = false;
    pb_cert_zhat_active_ = false;
    pb_cert_zhat_M_ = 0;
}

static uint64_t read_host_mem_available_mib_cqsp64() noexcept;

bool Ds41Tp4Runtime::init_pb_cert_head(std::string* err_out) {
    destroy_pb_cert_head();
    if (!weights_ || !env_pb_cert_bv()) {
        return false;
    }
    const auto& hw  = weights_->head_weight();
    const auto& fnw = weights_->final_norm();
    if (!hw.valid() || hw.dtype != ds41::pack::DTYPE_BF16 || hw.cols != kHiddenSize || hw.rows <= 0 ||
        !fnw.valid() || (fnw.dtype != ds41::pack::DTYPE_BF16 && fnw.dtype != ds41::pack::DTYPE_F32)) {
        return false;
    }
    const auto layout = ds41::pb_cert::PbCertHeadLayout::make(
        hw.rows, kHiddenSize, ds41::pb_cert::kOutlierChannels);
    if (!layout.valid()) return false;

    // Honor configured free-RAM floor + 300 MiB headroom before allocating 165.09 MiB packed head!
    const uint64_t avail_mib = read_host_mem_available_mib_cqsp64();
    const uint64_t need_mib  = min_free_ram_mib_ + 300ULL;
    if (avail_mib < need_mib) {
        std::fprintf(stderr,
            "[ds41_runtime] rank=%d PB-Cert-BV skipped (MemAvailable=%llu MiB < %llu MiB floor+300); using BF16 head\n",
            weights_->rank(), static_cast<unsigned long long>(avail_mib),
            static_cast<unsigned long long>(need_mib));
        return false;
    }

    // Select deterministic top-64 outlier channels from final_norm.weight (bit-identical on all 4 ranks!)
    std::vector<float> h_fnw(static_cast<size_t>(kHiddenSize), 1.0f);
    if (fnw.dtype == ds41::pack::DTYPE_F32) {
        if (cudaMemcpy(h_fnw.data(), fnw.data, static_cast<size_t>(kHiddenSize) * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    } else {
        std::vector<uint16_t> h_bf16(static_cast<size_t>(kHiddenSize), 0u);
        if (cudaMemcpy(h_bf16.data(), fnw.data, static_cast<size_t>(kHiddenSize) * sizeof(uint16_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        for (int i = 0; i < kHiddenSize; ++i) {
            h_fnw[static_cast<size_t>(i)] = ds41::pb_cert::bf16_bits_to_f32(h_bf16[static_cast<size_t>(i)]);
        }
    }
    const std::vector<int32_t> outlier_idx =
        ds41::pb_cert::select_outlier_channels_top64(h_fnw.data(), kHiddenSize, layout.O);
    if (static_cast<int32_t>(outlier_idx.size()) != layout.O) return false;
    std::vector<uint8_t> is_out(static_cast<size_t>(kHiddenSize), 0u);
    for (int32_t c : outlier_idx) is_out[static_cast<size_t>(c)] = 1u;
    std::vector<int32_t> rem_idx;
    rem_idx.reserve(static_cast<size_t>(layout.K_rem));
    for (int32_t c = 0; c < kHiddenSize; ++c) {
        if (!is_out[static_cast<size_t>(c)]) rem_idx.push_back(c);
    }
    if (static_cast<int32_t>(rem_idx.size()) != layout.K_rem) return false;

    const int M_cap = ds41::pb_cert::kMaxSupportedM; // 64
    const int R2_cap = ds41::cert_p17c::BlockVerifyMetaSlab::items;
    const int bmp_w = ds41::pb_cert::cuda::pb_cert_bitmap_words(layout.V_local);

    auto alloc_dev = [](auto** p, size_t bytes) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), bytes) == cudaSuccess;
    };
    auto alloc_dev_z = [](auto** p, size_t bytes) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(p), bytes) != cudaSuccess) return false;
        return cudaMemset(*p, 0, bytes) == cudaSuccess;
    };
    auto alloc_pin = [](auto** p, size_t bytes) -> bool {
        return cudaHostAlloc(reinterpret_cast<void**>(p), bytes, cudaHostAllocDefault) == cudaSuccess;
    };

    const bool ok_alloc =
        alloc_dev(&d_pbc_outlier_idx_, static_cast<size_t>(layout.O) * sizeof(int32_t)) &&
        alloc_dev(&d_pbc_rem_idx_, static_cast<size_t>(layout.K_rem) * sizeof(int32_t)) &&
        alloc_dev(&d_pbc_w_out_bf16_, layout.w_out_bytes()) &&
        alloc_dev(&d_pbc_w_int8_, layout.w_int8_bytes()) &&
        alloc_dev(&d_pbc_blk_scale_u8_, layout.blk_scale_bytes()) &&
        alloc_dev(&d_pbc_row_scale_, static_cast<size_t>(layout.V_local) * sizeof(float)) &&
        alloc_dev(&d_pbc_err_norm_, static_cast<size_t>(layout.V_local) * sizeof(float)) &&
        alloc_dev(&d_pbc_w_norm_, static_cast<size_t>(layout.V_local) * sizeof(float)) &&
        alloc_dev_z(&d_pbc_x_out_, static_cast<size_t>(M_cap) * static_cast<size_t>(layout.O) * sizeof(__nv_bfloat16)) &&
        alloc_dev_z(&d_pbc_x_rem_, static_cast<size_t>(M_cap) * static_cast<size_t>(layout.K_rem) * sizeof(__nv_bfloat16)) &&
        alloc_dev_z(&d_pbc_x_rem_norm_, static_cast<size_t>(M_cap) * sizeof(float)) &&
        alloc_dev_z(&d_pbc_x_full_norm_, static_cast<size_t>(M_cap) * sizeof(float)) &&
        alloc_dev_z(&d_pbc_max_ub_ord_, static_cast<size_t>(M_cap) * sizeof(int)) &&
        alloc_dev_z(&d_pbc_n_active_, sizeof(int32_t)) &&
        alloc_dev_z(&d_pbc_row_tie_taken_, static_cast<size_t>(M_cap) * sizeof(int32_t)) &&
        alloc_dev_z(&d_pbc_exact_bitmap_, static_cast<size_t>(M_cap) * static_cast<size_t>(bmp_w) * sizeof(uint32_t)) &&
        alloc_dev_z(&d_pbc_row_cut_hi_, static_cast<size_t>(M_cap) * sizeof(float)) &&
        alloc_dev_z(&d_pbc_row_cut_tie_, static_cast<size_t>(M_cap) * sizeof(float)) &&
        alloc_dev_z(&d_pbc_row_tie_budget_, static_cast<size_t>(M_cap) * sizeof(int32_t)) &&
        alloc_dev_z(&d_pbc_active_ids_, static_cast<size_t>(layout.V_local) * sizeof(int32_t)) &&
        alloc_dev_z(&d_pbc_active_masks_, static_cast<size_t>(layout.V_local) * sizeof(uint64_t)) &&
        alloc_dev_z(&d_pbc_lse_part_, static_cast<size_t>(M_cap * ds41::pb_cert::cuda::kPbCertSplitParts) * sizeof(ds41::pb_cert::ShardIntervalLseTok)) &&
        alloc_dev_z(&d_pbc_lse_out_, static_cast<size_t>(M_cap) * sizeof(ds41::pb_cert::ShardIntervalLseTok)) &&
        alloc_dev_z(&d_pbc_all_lse_, static_cast<size_t>(kWorldSize * M_cap) * sizeof(ds41::pb_cert::ShardIntervalLseTok)) &&
        alloc_dev_z(&d_pbc_cand_part_, static_cast<size_t>(R2_cap * ds41::pb_cert::cuda::kPbCertSplitParts) * sizeof(ds41::pb_cert::ShardIntervalCand)) &&
        alloc_dev_z(&d_pbc_cand_out_, static_cast<size_t>(R2_cap) * sizeof(ds41::pb_cert::ShardIntervalCand)) &&
        alloc_dev_z(&d_pbc_all_cands_, static_cast<size_t>(kWorldSize * R2_cap) * sizeof(ds41::pb_cert::ShardIntervalCand)) &&
        alloc_dev_z(&d_pbc_r1_slots_, sizeof(ds41::cert_p17c::BlockVerifyMetaSlab)) &&
        alloc_pin(&h_pbc_r1_slots_, sizeof(ds41::cert_p17c::BlockVerifyMetaSlab)) &&
        alloc_dev_z(&d_pbc_r2_log_w_lo_, static_cast<size_t>(R2_cap) * sizeof(double)) &&
        alloc_dev_z(&d_pbc_r2_log_w_hi_, static_cast<size_t>(R2_cap) * sizeof(double)) &&
        alloc_dev_z(&d_pbc_r2_logz_p_lo_, static_cast<size_t>(R2_cap) * sizeof(double)) &&
        alloc_dev_z(&d_pbc_r2_logz_p_hi_, static_cast<size_t>(R2_cap) * sizeof(double));

    if (!ok_alloc) {
        destroy_pb_cert_head();
        (void)cudaGetLastError();
        if (err_out) *err_out = "PB-Cert-BV allocation OOM (fail-closed)";
        std::fprintf(stderr, "[ds41_runtime] rank=%d PB-Cert-BV disabled (fail-closed OOM)\n", weights_->rank());
        return false;
    }

    // Both R1 pointers own the whole slab. Only these base addresses are freed.
    ::new (static_cast<void*>(h_pbc_r1_slots_)) ds41::cert_p17c::BlockVerifyMetaSlab{};

    const auto t0 = std::chrono::steady_clock::now();
    if (cudaMemcpyAsync(d_pbc_outlier_idx_, outlier_idx.data(),
                        static_cast<size_t>(layout.O) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(d_pbc_rem_idx_, rem_idx.data(),
                        static_cast<size_t>(layout.K_rem) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        destroy_pb_cert_head();
        (void)cudaGetLastError();
        return false;
    }

    ds41::pb_cert::cuda::launch_pack_lm_head_pb_cert_int8_o64(
        static_cast<const __nv_bfloat16*>(hw.data),
        d_pbc_outlier_idx_, d_pbc_rem_idx_,
        d_pbc_w_out_bf16_, d_pbc_w_int8_, d_pbc_blk_scale_u8_,
        d_pbc_row_scale_, d_pbc_err_norm_, d_pbc_w_norm_,
        layout, stream_);

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        destroy_pb_cert_head();
        (void)cudaGetLastError();
        return false;
    }

    pb_cert_head_.layout       = layout;
    pb_cert_head_.outlier_idx  = d_pbc_outlier_idx_;
    pb_cert_head_.rem_idx      = d_pbc_rem_idx_;
    pb_cert_head_.w_out_bf16   = d_pbc_w_out_bf16_;
    pb_cert_head_.w_int8       = d_pbc_w_int8_;
    pb_cert_head_.blk_scale_u8 = d_pbc_blk_scale_u8_;
    pb_cert_head_.row_scale    = d_pbc_row_scale_;
    pb_cert_head_.err_norm     = d_pbc_err_norm_;
    pb_cert_head_.w_norm       = d_pbc_w_norm_;
    pb_cert_ready_ = pb_cert_head_.valid();
    if (!pb_cert_ready_) {
        destroy_pb_cert_head();
        return false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
        "[ds41_runtime] rank=%d PB-Cert-BV packed LM head ready (V_local=%d, H=%d, O=%d, %.2f MiB, %.2f b/w, %.1f ms)\n",
        weights_->rank(), layout.V_local, layout.H, layout.O,
        static_cast<double>(layout.total_bytes()) / (1024.0 * 1024.0),
        layout.bits_per_weight(), ms);
    return true;
}

