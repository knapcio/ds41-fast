// src/runtime/02_env_flags.cuh — Runtime environment flags and HFD/SAM helper kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/02_env_flags.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

inline bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return true;
    return std::atoi(v) != 0;
}

// Bit-exact GLP fusions (default ON): the same immutable snapshot the startup
// agreement folds into the cross-rank digest.
inline bool env_glp_fused_ffn() { return ds41::glp::glp_fused_switches_snapshot().ffn; }
inline bool env_glp_fused_ag()  { return ds41::glp::glp_fused_switches_snapshot().ag; }

inline thread_local int  g_tl_tc_decode_gemv_override = -1; // -1 = live env, 0/1 = frozen snapshot
inline thread_local bool g_tl_batch_invariant_exact_active = false;
inline thread_local int  g_tl_batch_invariant_exact_val = 1;

// cuBLASLt picks its algorithm from (M, N, K), so the bits of a row depend on how many rows share the
// call. Under BINV=1 a prefill chunk of up to kPrefillBatchMaxRows rows can be one prompt or a batch
// of short ones, and both must give the same bits. Such a chunk keeps every projection on the in-tree
// kernels; larger chunks always hold one prompt and keep DS41_PREFILL_CUBLASLT.
inline thread_local bool g_tl_prefill_cublaslt_blocked = false;
// Projections this thread ran through cuBLASLt (PrefillDiag::cublaslt_gemms).
inline thread_local uint32_t g_tl_prefill_cublaslt_gemms = 0u;
struct PrefillCublasLtCountScope {
    int& out;
    uint32_t start = g_tl_prefill_cublaslt_gemms;
    explicit PrefillCublasLtCountScope(int& o) noexcept : out(o) {}
    ~PrefillCublasLtCountScope() noexcept { out = static_cast<int>(g_tl_prefill_cublaslt_gemms - start); }
    PrefillCublasLtCountScope(const PrefillCublasLtCountScope&) = delete;
    PrefillCublasLtCountScope& operator=(const PrefillCublasLtCountScope&) = delete;
};
struct PrefillCublasLtBlockGuard {
    bool prev;
    explicit PrefillCublasLtBlockGuard(bool block) noexcept : prev(g_tl_prefill_cublaslt_blocked) {
        g_tl_prefill_cublaslt_blocked = block;
    }
    ~PrefillCublasLtBlockGuard() noexcept { g_tl_prefill_cublaslt_blocked = prev; }
    PrefillCublasLtBlockGuard(const PrefillCublasLtBlockGuard&) = delete;
    PrefillCublasLtBlockGuard& operator=(const PrefillCublasLtBlockGuard&) = delete;
};

struct TcDecodeGemvScopeGuard {
    int  prev_tc = -1;
    bool prev_binv_active = false;
    int  prev_binv_val = 1;
    TcDecodeGemvScopeGuard(bool active, bool frozen_val, int frozen_binv) noexcept
        : prev_tc(g_tl_tc_decode_gemv_override),
          prev_binv_active(g_tl_batch_invariant_exact_active),
          prev_binv_val(g_tl_batch_invariant_exact_val) {
        if (active) {
            g_tl_tc_decode_gemv_override = frozen_val ? 1 : 0;
            g_tl_batch_invariant_exact_active = true;
            g_tl_batch_invariant_exact_val = frozen_binv;
        }
    }
    ~TcDecodeGemvScopeGuard() noexcept {
        g_tl_tc_decode_gemv_override = prev_tc;
        g_tl_batch_invariant_exact_active = prev_binv_active;
        g_tl_batch_invariant_exact_val = prev_binv_val;
    }
};
struct TcDecodeGemvSuspendGuard {
    int  prev_tc = -1;
    bool prev_binv_active = false;
    int  prev_binv_val = 1;
    bool prev_cublaslt_blocked = false;
    TcDecodeGemvSuspendGuard() noexcept
        : prev_tc(g_tl_tc_decode_gemv_override),
          prev_binv_active(g_tl_batch_invariant_exact_active),
          prev_binv_val(g_tl_batch_invariant_exact_val),
          prev_cublaslt_blocked(g_tl_prefill_cublaslt_blocked) {
        g_tl_tc_decode_gemv_override = -1;
        g_tl_batch_invariant_exact_active = false;
        g_tl_prefill_cublaslt_blocked = false;
    }
    ~TcDecodeGemvSuspendGuard() noexcept {
        g_tl_prefill_cublaslt_blocked = prev_cublaslt_blocked;
        g_tl_tc_decode_gemv_override = prev_tc;
        g_tl_batch_invariant_exact_active = prev_binv_active;
        g_tl_batch_invariant_exact_val = prev_binv_val;
    }
};
inline bool env_tc_decode_gemv() {
    if (g_tl_tc_decode_gemv_override >= 0) return g_tl_tc_decode_gemv_override != 0;
    return env_flag_default_on("DS41_TC_DECODE_GEMV");
}
inline bool env_decode_fused()   { return env_flag_default_on("DS41_DECODE_FUSED"); }
inline bool env_longctx_opt()    { return env_flag_default_on("DS41_LONGCTX_OPT"); }
inline bool env_longctx_shared_idx() { return env_flag_default_on("DS41_LONGCTX_SHARED_IDX"); }
inline bool env_longctx_cert_prune() {
    return ds41::csa2_prune::parse_env_tristate("DS41_LONGCTX_CERT_PRUNE") != 0;
}
inline bool env_engram_gate_fast() { return env_flag_default_on("DS41_ENGRAM_GATE_FAST"); }
inline bool env_wide_sh()        { return env_flag_default_on("DS41_WIDE_SH"); }
inline bool env_l2pf()           { return env_flag_default_on("DS41_L2PF"); }
inline bool env_dspark_win_kv()    { return env_flag_default_on("DS41_DSPARK_WIN_KV"); }
inline bool env_dspark_int8_head() { return env_flag_default_on("DS41_DSPARK_INT8_HEAD"); }
inline bool env_dspark_int4_head() {
    const char* v = std::getenv("DS41_DSPARK_INT4_HEAD");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool env_cert_p17c_enabled() {
    // Pass 17C Stage 17C-1 (TC-INT8 + Integer-Philox LUT, default ON; set =0 for legacy scalar Pass 1)
    return env_flag_default_on("DS41_CERT_P17C");
}
inline bool env_cert_split_nibble() {
    // Pass 17C Stage 17C-2 (2-Plane Split-Nibble hi4/lo4, 0 B extra RAM; Kill/Auto Gate controlled!)
    const char* v = std::getenv("DS41_CERT_SPLIT_NIBBLE");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool env_cert_split_nibble_lo4_refine() {
    // Stage 17C-2 sub-mode: 0 = hi4 -> direct MLP=4 BF16 (default, faster on GB10: 0.553 vs 0.634 ms!),
    //                       1 = hi4 -> lo4 Stage-2 refine -> BF16 (opt-in)
    const char* v = std::getenv("DS41_CERT_SPLIT_LO4_REFINE");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool env_cert_hi4_low_m() {
    // Pass 27C: Decoupled low-M hi4 plane (`82.7 MB/rank`) keeping flat INT8 intact for Pass 25A M32!
    const char* v = std::getenv("DS41_CERT_HI4_LOW_M");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline int env_cert_hi4_low_m_max_m() {
    const char* v = std::getenv("DS41_CERT_HI4_LOW_M_MAX_M");
    if (!v || !*v) return 12;
    const int parsed = std::atoi(v);
    if (parsed < 1) return 1;
    if (parsed > 16) return 16;
    return parsed;
}
inline bool env_cert_hi4_low_m_i8_refine() {
    const char* v = std::getenv("DS41_CERT_HI4_LOW_M_I8_REFINE");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline uint64_t env_cert_hi4_min_free_mib(uint64_t runtime_floor_mib = 0ULL) {
    const uint64_t resolved_floor = ds41::resolve_min_free_ram_mib(runtime_floor_mib);
    const char* v = std::getenv("DS41_CERT_HI4_MIN_FREE_MIB");
    if (v && v[0] >= '0' && v[0] <= '9') {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(v, &end, 10);
        if (end != v && *end == '\0') {
            return std::max(resolved_floor, static_cast<uint64_t>(parsed));
        }
    }
    return resolved_floor;
}
inline bool env_gate_sep() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("DS41_GATE_SEP");
        return v && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}
static __global__ void rt_gate_sep_nop_kernel() {}
inline bool env_attn_fuse_ring_commit() {
    // Pass 27C: Fuse SWA ring commit into `lctx_csa2_flash_split_merge_kernel` (`hd == 0`, 0-ULP exact!)
    return env_flag_default_on("DS41_ATTN_FUSE_RING_COMMIT");
}
inline bool env_attn_serial3_m16() {
    // Pass 27C: Opt-in Single-CTA Serial 3-Split + Exact Merge for `M >= 16` (`num_splits == 3`, 0-ULP `BINV=1` exact!).
    // Default OFF (0): GB10 silicon A/B proved 3-CTA split+merge is 0.69-2.10 ms/32L faster (`split_o` is 3.1-9.4 MB < 24 MB L2,
    // and 3-CTA keeps 2 CTAs/SM + 3x K-dimension MLP vs 1 CTA/SM in serial3).
    const char* v = std::getenv("DS41_ATTN_SERIAL3_M16");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool env_dspark_mtp2_demand_prune() {
    // Pass 27C: Exact Level-2 final-layer (`mtp.2`) demand pruning (keeps full `blk` K/V, prunes Q/wo/MoE/head!)
    return env_flag_default_on("DS41_DSPARK_MTP2_DEMAND_PRUNE");
}
inline bool env_ring_wait_l2pf_skip_when_mhc_deferred() {
    // Pass 27C: Opt-in knob to skip arming `ring_wait_l2pf` when Pass 17B deferred mHC already fills AR window.
    // Note: `ds41_engine.cu` already runs Pass 17B `ar_overlap_fn` strictly before `ds41_ring_wait_*` on all paths.
    const char* v = std::getenv("DS41_RING_WAIT_L2PF_SKIP_WHEN_MHC_DEFERRED");
    if (!v || !*v) return false;
    return std::atoi(v) != 0;
}
inline bool env_dspark_graph()        { return env_flag_default_on("DS41_DSPARK_GRAPH"); }
inline bool env_dspark_ring_graph()   { return env_flag_default_on("DS41_DSPARK_RING_GRAPH"); }
inline bool env_decode_short_idx_skip() { return DecodeGraphGate::parse_short_idx_skip_env(); }
inline bool env_bv_gpu_merge()        { return env_flag_default_on("DS41_BV_GPU_MERGE"); }
inline bool env_sp_wo_a2a()           { return env_flag_default_on("DS41_SP_WO_A2A"); }
inline bool env_enc_cqsp64()          { return ds41::prefill_cqsp64::env_enc_cqsp64_enabled(); }
inline bool env_prefill_attn_opt()    { return env_flag_default_on("DS41_PREFILL_ATTN_OPT"); }
inline bool env_prefill_superbatch()  {
    static const bool s_v = env_flag_default_on("DS41_PREFILL_SUPERBATCH");
    return s_v;
}
inline bool env_prefill_mhc_p13e()    { return env_flag_default_on("DS41_PREFILL_MHC_P13E"); }
inline bool env_prefill_w2_p13e()     { return env_flag_default_on("DS41_PREFILL_W2_P13E"); }
inline int env_prefill_wob_persist2cta_mode() noexcept {
    // -1 = Auto (default: L2-hinted Persist2CTA at M_sp < 2048, Smem2S at M_sp >= 2048 — GB10 silicon optimal!)
    //  0 = Force Smem2S
    //  1 = Force Persist2CTA
    const char* v = std::getenv("DS41_WOB_PERSIST2CTA");
    if (!v || v[0] == '\0') return -1;
    return (std::atoi(v) != 0) ? 1 : 0;
}
inline bool env_prefill_mhc_skip_h4b()     { return env_flag_default_on("DS41_PREFILL_MHC_SKIP_H4B"); }
inline bool env_prefill_mhc_direct_moe_ag(){ return env_flag_default_on("DS41_PREFILL_MHC_DIRECT_MOE_AG"); }
inline bool env_prefill_moe_hybrid_w1w3()  { return env_flag_default_on("DS41_PREFILL_MOE_HYBRID_W1W3"); }
inline bool env_cqsp64_phys_cache()        { return ds41::prefill_cqsp64::env_cqsp64_phys_cache_enabled(); }
inline bool env_flag_with_alias(const char* primary, const char* alias, bool default_val) noexcept {
    const char* v = std::getenv(primary);
    if (v && v[0] != '\0') return std::atoi(v) != 0;
    if (alias) {
        const char* a = std::getenv(alias);
        if (a && a[0] != '\0') return std::atoi(a) != 0;
    }
    return default_val;
}
inline bool env_pp_fuse_p43b() noexcept {
    static const bool enabled = env_flag_with_alias("DS41_PP_FUSE_P43B", nullptr, true);
    return enabled;
}
inline bool env_prefill_w2_l2pin() noexcept {
    // Pass 15Q GB10 silicon receipt: isolated W2 saves -3.1 ms/20L at M=16384, but cross-layer
    // cudaLimitPersistingL2CacheSize=16 MiB starves Attention/mHC of 2/3 L2 (+201 ms/20L Wall4L)
    // and per-layer toggling costs +88 ms/20L. Wired & 0-ULP verified; default OFF (opt-in =1).
    return env_flag_with_alias("DS41_PREFILL_W2_L2PIN", nullptr, false);
}
inline bool env_prefill_w1w3_m96() noexcept {
    // Pass 15Q GB10 silicon receipt: M_TILE=96 splits 97..128-row experts (+33% cold DRAM reads
    // across 384 experts -> +2.0..+47.4 ms/20L). Wired & 0-ULP verified; default OFF (opt-in =1).
    return env_flag_with_alias("DS41_PREFILL_W1W3_M96", nullptr, false);
}
inline bool env_prefill_w1w3_p16a() noexcept {
    // Pass 16M real-weight GB10 silicon receipt (`rank0.ds41` L0..L16, real hybrid compressed scales
    // + real Zipf routing @ M=16384): `a4_opt` = 11.936 ms/L (97.2 TF) beats `p16a` = 13.737 ms/L
    // (84.4 TF) by -1.801 ms/L (-36.0 ms/20L)! Keep `p16a` 0-ULP verified & opt-in via =1.
    return env_flag_with_alias("DS41_PREFILL_W1W3_P16A", nullptr, false);
}
[[maybe_unused]] inline bool env_prefill_hybrid_16k_w1w3() noexcept {
    // Hybrid W1W3-vs-W2 Asymmetry schedule: Unified 16K W1W3 (1x cold weights!) +
    // Partitioned 8K+8K W2 (512-col L2-resident bands overlapping RS A). Default ON (=0 to disable).
    return env_flag_with_alias("DS41_PREFILL_HYBRID_16K_W1W3", nullptr, true);
}
inline bool env_prefill_discard_l2() noexcept {
    // Pass 15Q GB10 silicon receipt: p13e W2 already runs INPLACE_DST=true with L2::evict_first
    // on slot 5, so end-to-end 4L Wall costs +1.5..+2.3 ms/20L. Wired & 0-ULP verified; default OFF (opt-in =1).
    return env_flag_with_alias("DS41_PREFILL_DISCARD_L2", "DS41_PF_DISCARD_L2", false);
}
inline int env_strided_enc_indexer_mode() noexcept {
    // Pass 16E: Zero-Copy Fused Direct-MR 1-Hop A2A Strided Causal Encoder Indexer.
    //   - 0: force OFF, 1: force ON (>=4K c_len), unset (-1): auto ON only when zero-copy
    //     Direct-MR Ring A2A is active AND silicon-verified net-win regime holds!
    return ds41::csa2_prune::parse_env_tristate("DS41_STRIDED_ENC_INDEXER", "DS41_PF_IDX_STRIDE");
}
inline int env_strided_enc_indexer_min_clen() noexcept {
    const char* v = std::getenv("DS41_STRIDED_ENC_INDEXER_MIN_CLEN");
    if (v && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed >= 1024) return parsed;
    }
    return -1;
}
inline bool env_w2_zipf_interleave() noexcept {
    // Pass 15Q GB10 silicon receipt: front/back Zipf tile interleaving on zero-ticket W1W3 (with
    // canonical ascending-ei rebuild for ticket-ordered W2) wins -5.11 ms/20L @ 4K, -2.90 ms/20L
    // @ 8K, -11.50 ms/20L @ 16K cold-L2 MoE, 0 bit diffs! Default ON.
    // Live 4-Spark A/B proved Zipf W1W3-only re-ordering regresses PF_16K by +66 ms (W1W3->W2 L2 handoff).
    return env_flag_with_alias("DS41_W2_ZIPF_INTERLEAVE", "DS41_PF_ZIPF_TILE_ORDER", false);
}
inline bool env_wormhole_low_m() noexcept {
    // Live 4-Spark A/B: Low-M (M<=8) 4-wave 30KiB RDMA adds +0.7 ms vs single-shot Ring, while
    // High-M (M=9..96) Wormhole wins -1.4..-2.84 ms/step on C2/C8! Keep Low-M opt-in.
    const char* v = std::getenv("DS41_WORMHOLE_LOW_M");
    return (v && v[0] != '\0' && std::atoi(v) != 0);
}
inline bool env_decode_moe_opt()      { return env_flag_default_on("DS41_DECODE_MOE_OPT"); }
inline bool env_pdl_fused_epilogue()  { return env_flag_default_on("DS41_PDL_FUSED_EPILOGUE"); }
inline bool env_kv_write_side_stream(){ return env_flag_default_on("DS41_KV_WRITE_SIDE_STREAM"); }
inline bool env_dspark_body_opt()     { return env_flag_default_on("DS41_DSPARK_BODY_OPT"); }
inline bool env_ring_wait_l2pf()      { return env_flag_default_on("DS41_RING_WAIT_L2PF"); }
inline bool env_graph_ring_argmax()   { return env_flag_default_on("DS41_GRAPH_RING_ARGMAX"); }
inline bool env_defer_dspark_seed()   { return env_flag_default_on("DS41_DEFER_DSPARK_SEED"); }
inline bool env_l39_prefill_tail_trim(){ return env_flag_default_on("DS41_L39_PREFILL_TAIL_TRIM"); }
inline int env_sp_min_m() noexcept {
    const char* v = std::getenv("DS41_SP_MIN_M");
    if (!v || !*v) return 640;
    const int parsed = std::atoi(v);
    return (parsed >= 256) ? parsed : 256;
}
inline bool env_cert_int8_in_binv() noexcept {
    const char* v = std::getenv("DS41_CERT_INT8_IN_BINV");
    if (!v || v[0] == '\0') return true; // Pass 15M: default ON for M <= 16 (0-ULP batch-invariant across M=1..16; bypassed whenever keep_full_logits=true!)
    return std::atoi(v) != 0;
}
inline bool env_pb_cert_bv() noexcept {
    return env_flag_with_alias("DS41_PB_CERT_BV", nullptr, false); // Default OFF (opt-in =1; GB10 TP4 uses Shared-Gumbel gsample_top8/bayes16)
}

// Pass 15P: Strided DSpark-batched HFD key projection (100% CUDA-Graph capturable).
// Reads `d_prev_toks[bi]`, optional `mk_embed`, and strided `d_head_in[(bi * K + j) * H]`
// -> writes contiguous `d_keys_step[bi, :]` AND scatters into `d_keys_all[(b0 + bi) * K + j, :]`!
template <int R>
__global__ void rt_hfd_compute_keys_strided_kernel(
    const int32_t* __restrict__ d_prev_toks,   // [bc]
    const uint16_t* __restrict__ mk_embed,     // optional [mk_embed_rows, D_mk] BF16
    int32_t mk_embed_rows,
    int32_t D_mk,
    const uint16_t* __restrict__ d_head_in,    // optional [bc * K, H] BF16
    int32_t H,
    float* __restrict__ d_keys_step,           // [bc, R]
    float* __restrict__ d_keys_all,            // optional [keys_rows_cap, R]
    int32_t keys_rows_cap,
    int32_t b0,
    int32_t bc,
    int32_t K,
    int32_t j
) {
    const int bi = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (bi >= bc || lane >= 32) return;

    const int32_t ptok = d_prev_toks ? d_prev_toks[bi] : 0;
    const uint16_t* mk_row = (mk_embed && D_mk > 0 && ptok >= 0 && ptok < mk_embed_rows)
        ? (mk_embed + static_cast<size_t>(ptok) * static_cast<size_t>(D_mk))
        : nullptr;
    const uint16_t* ctx_row = (d_head_in && H > 0)
        ? (d_head_in + static_cast<size_t>(bi * K + j) * static_cast<size_t>(H))
        : nullptr;

    const float kv = ds41::hfd::hfd_project_key_warp<R>(ptok, mk_row, D_mk, ctx_row, H, lane);
    if (lane < R) {
        d_keys_step[static_cast<size_t>(bi) * static_cast<size_t>(R) + static_cast<size_t>(lane)] = kv;
        const int32_t dst_row = (b0 + bi) * K + j;
        if (d_keys_all && dst_row >= 0 && dst_row < keys_rows_cap) {
            d_keys_all[static_cast<size_t>(dst_row) * static_cast<size_t>(R) + static_cast<size_t>(lane)] = kv;
        }
    }
}

// Pass 15P: Zero-sync GPU bridge from certified `PB-Cert-BV` R1/Result -> `DeviceBlockVerifyR1Slot` / `Result`
// so `launch_hfd_update_from_block_verify_device` works identically whether PB-Cert-BV or full BF16 ran!
__global__ void rt_pbc_to_hfd_bv_bridge_kernel(
    const ds41::pb_cert::DevicePbCertR1Slot* __restrict__ pbc_r1,
    const ds41::pb_cert::DevicePbCertBvResult* __restrict__ pbc_res,
    ds41::bverify::DeviceBlockVerifyR1Slot* __restrict__ bv_r1,
    ds41::bverify::DeviceBlockVerifyResult* __restrict__ bv_res,
    int B
) {
    const int b = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (b >= B || lane >= 32) return;

    const auto& src_r1  = pbc_r1[b];
    const auto& src_res = pbc_res[b];
    auto& dst_r1  = bv_r1[b];
    auto& dst_res = bv_res[b];

    const int k_b = (src_r1.k_slot < 0) ? 0
        : ((src_r1.k_slot > ds41::bverify::kBvMaxK) ? ds41::bverify::kBvMaxK : src_r1.k_slot);

    if (lane == 0) {
        // Pass 19A (Fix 2c): Both certified AND bonus_only_uncert (1=primary bonus, 2=fork bonus)
        // have 100% certified primary draft rows 0..k_b-1 -> NEVER skip HFD update on bonus-only fallback!
        const bool primary_cert = (src_res.certified != 0) || (src_res.bonus_only_uncert != 0);
        dst_r1.k_slot = k_b;
        dst_res.accepted_count = primary_cert ? src_res.accepted_count : 0;
        dst_res.correction_or_bonus_tok = src_res.emitted_token;
        dst_res.proposed_count = primary_cert ? src_res.proposed_count : 0;
        dst_res.needs_fallback = primary_cert ? 0 : 1;
        dst_res.fork_sib_bonus_tok = src_res.fork_sib_bonus_tok;
        dst_res.pad0 = 0;
    }
    if (lane < k_b) {
        dst_r1.log_z_p[lane] = 0.5 * (src_r1.log_z_p_lo[lane] + src_r1.log_z_p_hi[lane]);
        dst_r1.log_z_q[lane] = src_r1.log_z_q[lane];
        dst_r1.log_p_x[lane] = 0.5 * (src_r1.log_p_x_lo[lane] + src_r1.log_p_x_hi[lane]);
        dst_r1.log_q_x[lane] = src_r1.log_q_x[lane];
        const double w_next = 0.5 * (src_r1.w_lo[lane + 1] + src_r1.w_hi[lane + 1]);
        dst_res.residual_mass[lane] = (w_next >= 0.0 && w_next <= 1.0) ? (1.0 - w_next) : 0.5;
    } else if (lane < ds41::bverify::kBvMaxK) {
        dst_res.residual_mass[lane] = 0.0;
    }
    if (lane <= k_b) {
        dst_r1.w[lane]     = 0.5 * (src_r1.w_lo[lane] + src_r1.w_hi[lane]);
        dst_r1.log_w[lane] = 0.5 * (src_r1.log_w_lo[lane] + src_r1.log_w_hi[lane]);
        dst_r1.u_acc[lane] = src_r1.u_acc[lane];
        dst_res.w[lane]    = dst_r1.w[lane];
        dst_res.log_w[lane]= dst_r1.log_w[lane];
    } else if (lane <= ds41::bverify::kBvMaxK) {
        dst_res.w[lane]     = 0.0;
        dst_res.log_w[lane] = -static_cast<double>(INFINITY);
    }
}

// Pass 25B: Tiny GPU helpers for causal per-depth SAM/TAGE soft-prior logit boost
// and per-slot OCO inv_tau proposal scale composition (0 extra RoCE hops, Graph-safe!).
__global__ void rt_p25b_sam_soft_prior_init_ctx_kernel(
    const ds41::p25b::DeviceSamSoftPriorTable* __restrict__ tbls,
    int32_t* __restrict__ d_ctx,
    int32_t* __restrict__ d_ctx_len,
    int bc
) {
    const int bi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (bi >= bc) return;
    const auto& tbl = tbls[bi];
    int32_t* ctx = d_ctx + bi * ds41::p25b::kSoftPriorCtxLen;
    int32_t len = tbl.init_ctx_len;
    if (len < 0) len = 0;
    if (len > ds41::p25b::kSoftPriorCtxLen) len = ds41::p25b::kSoftPriorCtxLen;
    for (int i = 0; i < ds41::p25b::kSoftPriorCtxLen; ++i) {
        ctx[i] = (i < len) ? tbl.init_ctx[i] : -1;
    }
    d_ctx_len[bi] = len;
}

__global__ void rt_p25b_sam_soft_prior_apply_kernel(
    const ds41::p25b::DeviceSamSoftPriorTable* __restrict__ tbls,
    int32_t* __restrict__ d_ctx,
    int32_t* __restrict__ d_ctx_len,
    const int32_t* __restrict__ d_prev_toks,
    float* __restrict__ d_logits_local,
    const float* __restrict__ d_bscale_vec,
    float bscale_scalar,
    int bc,
    int K,
    int j,
    int V_local,
    int vocab_off
) {
    const int bi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (bi >= bc) return;
    int32_t* ctx = d_ctx + bi * ds41::p25b::kSoftPriorCtxLen;
    int32_t len = d_ctx_len[bi];
    if (j > 0 && d_prev_toks != nullptr) {
        const int32_t pt = d_prev_toks[bi];
        if (pt >= 0) {
            ds41::p25b::soft_prior_push_ctx_tok(ctx, len, pt);
            d_ctx_len[bi] = len;
        }
    }
    int32_t tok = -1;
    float delta = 0.0f;
    if (!ds41::p25b::lookup_sam_soft_prior(tbls[bi], ctx, len, j, tok, delta)) {
        return;
    }
    if (tok < vocab_off || tok >= vocab_off + V_local) return;
    float bsc = (d_bscale_vec != nullptr) ? d_bscale_vec[bi] : bscale_scalar;
    if (!isfinite(bsc) || fabsf(bsc) < 1e-4f) bsc = 1.0f;
    const size_t idx = static_cast<size_t>(bi * K + j) * static_cast<size_t>(V_local) +
                       static_cast<size_t>(tok - vocab_off);
    const float cur = d_logits_local[idx];
    if (isfinite(cur)) {
        d_logits_local[idx] = cur + (delta / bsc);
    }
}

__global__ void rt_p25b_combine_scales_kernel(
    const float* __restrict__ in_cB,
    const float* __restrict__ in_cM,
    const float* __restrict__ in_inv_tau,
    float base_scalar,
    float mk_scalar,
    float* __restrict__ out_cB,
    float* __restrict__ out_cM,
    int bc
) {
    const int bi = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (bi >= bc) return;
    const float it = (in_inv_tau != nullptr && isfinite(in_inv_tau[bi])) ? in_inv_tau[bi] : 1.0f;
    const float cb = (in_cB != nullptr && isfinite(in_cB[bi])) ? in_cB[bi] : base_scalar;
    const float cm = (in_cM != nullptr && isfinite(in_cM[bi])) ? in_cM[bi] : mk_scalar;
    out_cB[bi] = cb * it;
    out_cM[bi] = cm * it;
}

inline int env_batch_invariant_exact() {
    if (g_tl_batch_invariant_exact_active) return g_tl_batch_invariant_exact_val;
    const char* v = std::getenv("DS41_BATCH_INVARIANT_EXACT");
    if (!v || !*v) return 1; // Pass 12H: default ON (0-ULP batch-invariant M=1..1024!)
    return std::atoi(v);
}
inline int env_w2_l2_budget_mib() {
    const char* v = std::getenv("DS41_W2_L2_BUDGET_MIB");
    if (!v || !*v) return 0; // Pass 13A: 4-band default (live 4-Spark A/B: +12.7% on PF_16K vs 10-band; set =16 to opt in)
    int mb = std::atoi(v);
    if (mb < 0) mb = 0;
    return mb;
}

inline float env_dspark_scale_default_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return 1.0f;
    char* end = nullptr;
    const float f = std::strtof(v, &end);
    if (end == v || !std::isfinite(f)) return 1.0f;
    return f;
}
inline float env_dspark_base_scale() noexcept { return env_dspark_scale_default_one("DS41_DSPARK_BASE_SCALE"); }
inline float env_dspark_mk_scale() noexcept   { return env_dspark_scale_default_one("DS41_DSPARK_MK_SCALE"); }

