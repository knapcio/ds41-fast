// src/runtime/37_early_work.cuh — DS41_EARLY_WORK: decode work started ahead of the critical path
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/37_early_work.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

namespace ew = ds41::early_work;
namespace r2 = ds41::tp3_rank2;
static_assert(r2::kL14Rows == kEngramKvOutDim && r2::kL14Cols == kEngramFlatDim);

// Copies the accepted rows' window KV (three layers) from the staging buffer into the window ring.
// One CTA per (row, layer), 128 threads x 8 bytes = one 512 x BF16 entry.
__global__ void rt_dspark_commit_staged_kernel(
    const __grid_constant__ ew::CommitRows c,
    const __nv_bfloat16* __restrict__ d_stage, // [layers, kSeedMaxRows, 512]
    __nv_bfloat16* __restrict__ d_win0,        // [slots, 128, 512]
    __nv_bfloat16* __restrict__ d_win1,
    __nv_bfloat16* __restrict__ d_win2
) {
    static_assert(kHeadDim * sizeof(__nv_bfloat16) == 128u * sizeof(uint64_t), "one entry per CTA");
    const int i = static_cast<int>(blockIdx.x), l = static_cast<int>(blockIdx.y);
    if (i >= c.n) return;
    __nv_bfloat16* win = (l == 0) ? d_win0 : ((l == 1) ? d_win1 : d_win2);
    const auto* src = reinterpret_cast<const uint64_t*>(
        d_stage + (static_cast<size_t>(l) * ew::kSeedMaxRows + c.row[i]) * kHeadDim);
    auto* dst = reinterpret_cast<uint64_t*>(
        win + (static_cast<size_t>(c.slot[i]) * kSwaWindow + c.ring[i]) * kHeadDim);
    dst[threadIdx.x] = src[threadIdx.x];
}

// Read-only L2 warm-up of up to three weight shards. Warp 0 polls the host's stop word (it holds the
// generation to stop); warps 1..7 issue the hints. Returns when done or stopped.
__global__ void rt_early_l2_prefetch_kernel(
    const __grid_constant__ ew::PfSpan s0,
    const __grid_constant__ ew::PfSpan s1,
    const __grid_constant__ ew::PfSpan s2,
    const volatile uint32_t* h_stop,
    uint32_t gen
) {
    __shared__ volatile uint32_t sm_stop;
    __shared__ uint32_t sm_done;
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) { sm_stop = 0u; sm_done = 0u; }
    __syncthreads();
    if (tid < 32u) {
        if (tid == 0u) {
            while (atomicAdd(&sm_done, 0u) < static_cast<uint32_t>(ew::kPfThreads) / 32u - 1u) {
                if (static_cast<int32_t>(*h_stop - gen) >= 0) { sm_stop = 1u; break; }
            }
        }
        return;
    }
    const uint32_t w = tid - 32u, W = static_cast<uint32_t>(ew::kPfThreads) - 32u;
    for (int k = 0; k < 3; ++k) {
        const ew::PfSpan& s = (k == 0) ? s0 : ((k == 1) ? s1 : s2);
        if (s.ptr == nullptr) continue;
        const uint32_t per_row = (s.head + 127u) >> 7;
        const uint32_t lines = s.rows * per_row;
        for (uint32_t i = w; i < lines; i += W) {
            if (sm_stop != 0u) { k = 3; break; }
            const uint8_t* p = s.ptr + static_cast<size_t>(i / per_row) * s.stride + (i % per_row) * 128u;
            asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p));
        }
    }
    __syncwarp();
    if ((tid & 31u) == 0u) atomicAdd(&sm_done, 1u);
}

bool Ds41Tp4Runtime::init_early_work(std::string* err_out) {
    const char* env = std::getenv("DS41_EARLY_WORK");
    early_mask_ = ew::mask();
    // With these non-default kernels a row's bits are not known to be independent of the batch size.
    if (!tc_decode_gemv_ || dspark_dense_fp4_want_)
        early_mask_ &= ~static_cast<unsigned>(ew::kDsparkSeed | ew::kSeedWide);
    if (!weights_->has_dspark())
        early_mask_ &= ~static_cast<unsigned>(ew::kDsparkSeed | ew::kSeedWide | ew::kSeamL2);
    early_init_mask_ = early_mask_;
    // DS41_TP3_RANK2_BALANCE. Every term is the same on all ranks: it decides an exchange. Without the
    // tensor-core GEMV the projection could take a kernel that depends on the number of rows. The early
    // projection runs only in split decode graphs, and those need a ring the GPU can drive.
    const int world = weights_->world_size(), l14 = ds41::kEngramLayers[1];
    tp3_l14_balance_ = r2::enabled(world) && (early_mask_ & ew::kEngramL14) && tc_decode_gemv_ && comm_.is_graph_capturable &&
                       weights_->has_layer(l14) && weights_->layer(l14).engram.wkv.valid() &&
                       weights_->layer(l14).engram.wkv.rows == r2::kL14Rows && static_cast<bool>(comm_.allgather_host_small);
    if (early_mask_ != 0u) {
        // These buffers are small (2.5 MB). Bits 1 and 2 move collectives, so a rank must not
        // continue without them: fail init instead of falling back on one rank only.
        const size_t rows = static_cast<size_t>(ew::kMaxRows);
        // Columns per rank in the host all-gather of layer 14: equal slots, as large as the largest share.
        const size_t l14_slot = static_cast<size_t>(tp3_l14_balance_
            ? r2::kL14SlotRows : ds41::sharded::row_shard(kEngramKvOutDim, weights_->rank(), world).slot);
        auto dev = [&](void** p, size_t n, const char* what) {
            return check_cuda(cudaMalloc(p, n), what, err_out) && check_cuda(cudaMemset(*p, 0, n), what, err_out);
        };
        auto host = [&](void** p, size_t n, const char* what) {
            if (!check_cuda(cudaHostAlloc(p, n, cudaHostAllocMapped), what, err_out)) return false;
            std::memset(*p, 0, n);
            return true;
        };
        // Least priority: the side work yields to whatever the main stream has ready.
        int least = 0, greatest = 0;
        (void)cudaDeviceGetStreamPriorityRange(&least, &greatest);
        const unsigned fwd_out_flags = ds41::sync_opt::decode_output_event_flags(
            decode_blocking_sync_, cudaEventDisableTiming, cudaEventBlockingSync);
        const bool ok =
            check_cuda(cudaStreamCreateWithPriority(&s_early_, cudaStreamNonBlocking, least), "s_early", err_out) &&
            check_cuda(cudaEventCreateWithFlags(&ev_early_fork_, cudaEventDisableTiming), "ev_early_fork", err_out) &&
            check_cuda(cudaEventCreateWithFlags(&ev_early_join_, cudaEventDisableTiming), "ev_early_join", err_out) &&
            check_cuda(cudaEventCreateWithFlags(&ev_early_out_, cudaEventDisableTiming), "ev_early_out", err_out) &&
            check_cuda(cudaEventCreateWithFlags(&ev_fwd_out_, fwd_out_flags), "ev_fwd_out", err_out) &&
            dev(reinterpret_cast<void**>(&d_early_act_fp8_), rows * kEngramFlatDim, "d_early_act_fp8") &&
            dev(reinterpret_cast<void**>(&d_early_act_sc_), rows * (kEngramFlatDim / 32), "d_early_act_sc") &&
            dev(reinterpret_cast<void**>(&d_engram_kv_l14_), rows * kEngramKvOutDim * sizeof(__nv_bfloat16), "d_engram_kv_l14") &&
            (ew::engram_in_wait_level(world, early_mask_, std::getenv("DS41_TP2_ENGRAM_IN_WAIT")) != 2 ||
             dev(reinterpret_cast<void**>(&d_engram_kv_l1_), rows * kEngramKvOutDim * sizeof(__nv_bfloat16), "d_engram_kv_l1")) &&
            dev(reinterpret_cast<void**>(&d_seed_stage_), kDsparkLayers * static_cast<size_t>(ew::kSeedMaxRows) * kHeadDim * sizeof(__nv_bfloat16), "d_seed_stage") &&
            host(reinterpret_cast<void**>(&h_early_tx_), rows * l14_slot * sizeof(__nv_bfloat16), "h_early_tx") &&
            host(reinterpret_cast<void**>(&h_early_rx_), rows * l14_slot * static_cast<size_t>(world) * sizeof(__nv_bfloat16), "h_early_rx") &&
            host(reinterpret_cast<void**>(&h_early_stop_), sizeof(uint32_t), "h_early_stop");
        if (!ok) return false;
    }
    std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_EARLY_WORK=%u (L14 Engram hoist=%d DSpark staged seed=%d "
                 "L1-gap L2PF=%d draft-verify seam L2PF=%d, up to %d rows, staged seed %d)%s\n",
                 weights_->rank(), early_mask_, (early_mask_ & ew::kEngramL14) ? 1 : 0,
                 (early_mask_ & ew::kDsparkSeed) ? 1 : 0, (early_mask_ & ew::kL1GapL2) ? 1 : 0,
                 (early_mask_ & ew::kSeamL2) ? 1 : 0, ew::kMaxRows, ew::seed_row_limit(early_mask_),
                 ew::recognised(env) ? "" : " WARNING: DS41_EARLY_WORK value not recognised, off");
    if (const char* b = std::getenv(r2::kEnv); b != nullptr && b[0] != '\0') {
        const int rank = weights_->rank();
        if (!r2::recognised(b)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: %s='%s' not recognised (expected 0 or 1), off\n", rank, r2::kEnv, b);
        } else if (r2::parse(b) && !r2::applies(world)) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: ignored, it is for three ranks\n", rank, r2::kEnv);
        } else if (r2::parse(b)) {
            const auto rows = r2::l14_rows(rank);
            std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: layer 14 Engram rows %d..%d of %d (%s), attention mHC sums %d..%d of %d (%s)\n",
                         rank, r2::kEnv, static_cast<int>(rows.begin()), static_cast<int>(rows.end()) - 1, r2::kL14Rows,
                         tp3_l14_balance_ ? "on" : (comm_.is_graph_capturable ? "off: needs DS41_EARLY_WORK bit 1 and DS41_TC_DECODE_GEMV=1"
                                                                              : "off: decode graphs need the GPU ring"),
                         ds41::mhc_sharded::tp3_first_sum(rank),
                         ds41::mhc_sharded::tp3_first_sum(rank) + ds41::mhc_sharded::tp3_sums(rank) - 1, ds41::mhc_sharded::kSums,
                         !comm_.decode_direct_mr_enabled ? "off: needs the GPU ring with DS41_DECODE_DIRECT_MR=1"
                         : tp3_mhc_balance_ ? "on" : "off: needs DS41_MHC_SHARDED=1 and DS41_MHC_BEHIND_AR=1");
        }
    }
    const char* wide = std::getenv("DS41_DSPARK_PREP_FAST");
    if (wide != nullptr && wide[0] != '\0' && std::strcmp(wide, "0") != 0) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d DS41_DSPARK_PREP_FAST=%s: DSpark staged seed up to %d rows%s\n",
                     weights_->rank(), wide, ew::seed_row_limit(early_mask_),
                     (early_mask_ & ew::kSeedWide) ? "" : " (not active: needs 1 and the staged seed of DS41_EARLY_WORK)");
    }
    return init_tp3_qtail(err_out);
}

// DS41_TP3_QTAIL_HEADS. It adds a ring op to every layer, so each condition has to be the same on all ranks.
// The startup agreement compares what is left on.
bool Ds41Tp4Runtime::init_tp3_qtail(std::string* err_out) {
    const char* env = std::getenv(r2::kQtailEnv);
    const int rank = weights_->rank(), world = weights_->world_size();
    const r2::QtailPolicy want = r2::qtail_from_env(world);
    tp3_qtail_ = {};
    if (!r2::qtail_recognised(env)) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: %s='%s' not recognised (expected 0, auto, 2, 4 or 6), off\n",
                     rank, r2::kQtailEnv, env);
        return true;
    }
    if (!want.on()) {
        if (env != nullptr && env[0] != '\0' && r2::parse_qtail(env).on()) {
            std::fprintf(stderr, "[ds41_tp4] rank=%d %s=%s: ignored, it is for three ranks\n", rank, r2::kQtailEnv, env);
        }
        return true;
    }
    const char* off = nullptr;
    if (!tp_policy_.direct_mr || !tp_policy_.sharded_qkv || !comm_.decode_direct_mr_enabled ||
        !ds41::decode_moe_lpt::decode_direct_mr_enabled() || comm_.direct_mr_ring_ctrl_dev == nullptr ||
        comm_.direct_mr_ring_dev_state == nullptr || !comm_.direct_mr_wait_allgather_bf16) {
        off = "needs the GPU ring with DS41_DECODE_DIRECT_MR=1";
    } else if (!tc_decode_gemv_ || !env_decode_fused()) {
        off = "needs DS41_TC_DECODE_GEMV=1 and DS41_DECODE_FUSED=1";
    } else if (!dspark_shard_qkv_ || dspark_shard_qkv_max_m_ < r2::kQtailMinM || sharded_max_m_ < r2::kQtailMinM) {
        off = "needs DS41_SHARD_QKV=1 and a QKV row limit >= 2";
    }
    for (int L = cfg_.start_layer; L < cfg_.end_layer && off == nullptr; ++L) {
        if (!weights_->has_layer(L)) continue;
        const auto& lw = weights_->layer(L);
        // Rank 2 reads rows of the others, so it needs all 64 heads.
        if (!lw.wq_b.valid() || lw.attn_sharded_in_pack || lw.wq_b.rows != kNumHeads * kHeadDim || lw.wq_b.cols != kQLoraRank ||
            (ds41::dense_one::bits(lw.wq_b.weight) & 15u) != 0u || lw.q_norm.dtype != ds41::pack::DTYPE_BF16) {
            off = "needs a pack with the whole wq_b on every rank";
        }
    }
    if (off == nullptr) {
        // On every rank, so that all report the same free memory. 393 KB.
        if (!check_cuda(cudaMalloc(&d_qtail_stage_, r2::kQtailStageElems * sizeof(__nv_bfloat16)), "d_qtail_stage", err_out) ||
            !check_cuda(cudaMemset(d_qtail_stage_, 0, r2::kQtailStageElems * sizeof(__nv_bfloat16)), "d_qtail_stage", err_out)) return false;
        tp3_qtail_ = want;
    }
    const char* env_disp = (env != nullptr && env[0] != '\0') ? env : "auto";
    std::fprintf(stderr, "[ds41_tp4] rank=%d %s=%s: rank 2 computes the last %d query heads of ranks 0 and 1 at %d..%d rows, "
                 "%d at %d..%d rows (%s)\n", rank, r2::kQtailEnv, env_disp, want.narrow, r2::kQtailMinM, r2::kQtailNarrowM, want.wide,
                 r2::kQtailNarrowM + 1, r2::kQtailMaxM, off == nullptr ? "on" : off);
    return true;
}

// DS41_TP3_ROUTER_RANK2. Decided once, because every pass that uses it has one more exchange per layer. The
// ranks compare the result (tp3_router_rank2_startup_tag), so one that decides differently stops the start.
bool Ds41Tp4Runtime::init_tp3_router_rank2(std::string* err_out) {
    tp3_router_rank2_rows_ = 0;
    const char* v = std::getenv(r2::kRouterEnv);
    const int rank = weights_->rank();
    if (!r2::router_recognised(v)) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: %s='%s' not recognised (expected 0, 1 or 2), off\n", rank, r2::kRouterEnv, v);
        return true;
    }
    const int max_rows = r2::parse_router_rows(v);
    if (max_rows == 0) return true;
    const char* const shown = (v != nullptr && v[0] != '\0')
        ? v
        : (max_rows == r2::kRouterMaxRows ? "2" : "1");
    if (!r2::applies(weights_->world_size())) {
        if (v != nullptr && v[0] != '\0') {
            std::fprintf(stderr, "[ds41_tp4] rank=%d %s=%s: ignored, it is for three ranks\n", rank, r2::kRouterEnv, shown);
        }
        return true;
    }
    const char* missing = nullptr;
    const auto need = [&](bool ok, const char* what) { if (!ok && missing == nullptr) missing = what; };
    const auto aligned = [](const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    need(comm_.allgather_decode_bytes && comm_.allgather_decode_bytes_graph_capturable, "the GPU ring");
    need(batch_invariant_exact_ > 0 && tc_decode_gemv_, "DS41_BATCH_INVARIANT_EXACT=1 and DS41_TC_DECODE_GEMV=1");
    need(env_decode_fused() && ds41::decode_fused::binv_cosched_router_shared_enabled(),
         "DS41_DECODE_FUSED=1 and DS41_BINV_COSCHED_ROUTER_SHARED=1");
    need(wide_sh_enabled_ && s_aux_ != nullptr, "DS41_WIDE_SH=1");
    need(aligned(d_x_norm_) && d_sh_p12_scratch_ != nullptr && d_sh_p12_ctr_ != nullptr && d_moe_work_ctr_ != nullptr,
         "the decode scratch buffers");
    for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
        if (!weights_->has_layer(L)) continue;
        const LayerWeights& lw = weights_->layer(L);
        need(lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 && lw.ffn_gate_weight.rows == kNumRoutedExperts &&
                 lw.ffn_gate_weight.cols == kHiddenSize && aligned(lw.ffn_gate_weight.data),
             "a bf16 router gate in every layer");
        need(!lw.shared_replicated && aligned(lw.shared_w1.weight) && aligned(lw.shared_w3.weight) &&
                 ds41::decode_fused::compute_binv_cosched_grid(max_rows, lw.shared_w1.rows, kHiddenSize).valid,
             "a sharded shared expert in every layer");
    }
    if (missing != nullptr) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d %s=%s: off, needs %s\n", rank, r2::kRouterEnv, shown, missing);
        return true;
    }
    const auto alloc = [&](uint8_t** p, size_t n, const char* what) {
        return check_cuda(cudaMalloc(reinterpret_cast<void**>(p), n), what, err_out) && check_cuda(cudaMemset(*p, 0, n), what, err_out);
    };
    if (!alloc(&d_router_r2_tx_, r2::router_tx_bytes(max_rows), "d_router_r2_tx") ||
        !alloc(&d_router_r2_rx_, r2::router_rx_bytes(max_rows), "d_router_r2_rx")) {
        return false;
    }
    tp3_router_rank2_rows_ = max_rows;
    std::fprintf(stderr, "[ds41_tp4] rank=%d %s=%s: on, rank %d routes for all ranks in decode passes up to %d rows (%s)\n",
                 rank, r2::kRouterEnv, shown, r2::kRouterRank, max_rows,
                 rank == r2::kRouterRank ? "this rank" : "this rank does not read the router gate there");
    return true;
}

// DS41_TP3_MOE_2WAVE_AR. Decided once, because it picks the ring op of the MoE all-reduce. The ranks compare the
// result (tp3_moe_2wave_startup_tag), so one that decides differently stops the start.
bool Ds41Tp4Runtime::init_tp3_moe_2wave(std::string* err_out) {
    namespace w2 = ds41::tp3_moe_2wave;
    namespace lpt = ds41::decode_moe_lpt;
    tp3_moe_2wave_ = false;
    const char* v = std::getenv(w2::kEnv);
    const int rank = weights_->rank();
    if (!w2::recognised(v)) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d WARNING: %s='%s' not recognised (expected 0 or 1), off\n", rank, w2::kEnv, v);
        return true;
    }
    if (!w2::parse(v)) return true;
    if (!w2::applies(weights_->world_size())) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: ignored, it is for three ranks\n", rank, w2::kEnv);
        return true;
    }
    const char* missing = nullptr;
    const auto need = [&](bool ok, const char* what) { if (!ok && missing == nullptr) missing = what; };
    need(comm_.mesh3_2wave_enabled && comm_.wormhole_2wave_finish_allreduce_f32 && comm_.direct_mr_ring_ctrl_dev != nullptr &&
             comm_.direct_mr_ring_dev_state != nullptr && lpt::decode_direct_mr_enabled(),
         "the GPU ring on direct cables with DS41_DECODE_DIRECT_MR=1");
    need(comm_.graph_max_allreduce_elems >= static_cast<size_t>(w2::kMaxM) * static_cast<size_t>(w2::kHidden),
         "DS41_RING_DIRECT_MAX_M of at least 64");
    bool width_ok = d_moe_lpt_state_ != nullptr && d_wormhole_wave_sync_ != nullptr;
    for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
        if (weights_->has_layer(L)) width_ok = width_ok && weights_->layer(L).experts.inter_per_rank == ds41::moe_w2::kTp3InterPerRank;
    }
    need(width_ok,
         "routed experts of width 768");
    need(lpt::decode_moe_lpt_env_default() &&
             lpt::select_decode_moe_lpt_width_mode(w2::kMinM, ds41::moe_w2::kTp3InterPerRank) == 0 &&
             lpt::select_decode_moe_lpt_width_mode(w2::kMaxM, ds41::moe_w2::kTp3InterPerRank) == 0,
         "the lock-free LPT tiles (DS41_DECODE_MOE_LPT, DS41_DECODE_MOE_LPT_MODE)");
    const auto c1_opts = ds41::c1::options();
    if (missing == nullptr && c1_moe_pdl_redasync_ && (c1_opts.redasync || c1_opts.redasync64)) {
        // A graph capture cannot prepare them.
        const cudaError_t e = lpt::prepare_mesh3_redasync_kernels();
        if (e == cudaErrorInvalidConfiguration) {
            (void)cudaGetLastError();
            need(false, "three CTAs per SM for its W2 kernel");
        } else if (!check_cuda(e, "prepare_mesh3_redasync_kernels", err_out)) {
            return false;
        }
        if (missing == nullptr && c1_opts.redasync_fast_m8 != 0u) {
            const cudaError_t e2 = lpt::prepare_mesh3_redasync_fast_m8_kernels(c1_opts.redasync_fast_m8);
            if (e2 == cudaErrorInvalidConfiguration) {
                (void)cudaGetLastError();
                std::fprintf(stderr,
                    "[ds41_tp4] rank=%d DS41_MOE_REDASYNC_FAST_M8: fallback to 0 on 2-wave (< 3 CTAs/SM); keeping 2-wave active\n",
                    rank);
            } else if (!check_cuda(e2, "prepare_mesh3_redasync_fast_m8_kernels", err_out)) {
                return false;
            }
        }
    }
    if (missing != nullptr) {
        std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: off, needs %s\n", rank, w2::kEnv, missing);
        return true;
    }
    tp3_moe_2wave_ = true;
    std::fprintf(stderr, "[ds41_tp4] rank=%d %s=1: on, the MoE all-reduce of %d..%d rows sends columns 0..%d while W2 computes the rest%s\n",
                 rank, w2::kEnv, w2::kMinM, w2::kMaxM, w2::kW0Cols - 1,
                 ds41::m32_fast::moe_two_wave64_on(ds41::m32_fast::mask(), w2::kMaxM) ? "" : " (up to 32 rows: DS41_DECODE_M64_FAST bit 8 is off)");
    return true;
}

// The staged rows stay valid: they are data on the device, and whether a commit may use them has to
// be the same on every rank, while this can run on one rank alone (a scratch buffer that grew).
void Ds41Tp4Runtime::clear_seed_graphs() noexcept {
    bool any = false;
    for (auto g : seed_graphs_) any = any || g != nullptr;
    // forward_tokens returns while the seed graph may still run.
    if (any && stream_ != nullptr) (void)cudaStreamSynchronize(stream_);
    for (auto& g : seed_graphs_) {
        if (g) (void)cudaGraphExecDestroy(g);
        g = nullptr;
    }
    seed_graph_pos_ = nullptr;
    seed_graph_failed_ = false;
}

void Ds41Tp4Runtime::destroy_early_work() noexcept {
    if (h_early_stop_) {
        __atomic_store_n(h_early_stop_, early_gen_, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }
    if (s_early_) { (void)cudaStreamSynchronize(s_early_); (void)cudaStreamDestroy(s_early_); s_early_ = nullptr; }
    clear_seed_graphs();
    staged_seed_.clear();
    for (cudaEvent_t* e : {&ev_early_fork_, &ev_early_join_, &ev_early_out_, &ev_fwd_out_}) {
        if (*e) (void)cudaEventDestroy(*e);
        *e = nullptr;
    }
    auto d = [](auto*& p) { if (p) (void)cudaFree(p); p = nullptr; };
    auto h = [](auto*& p) { if (p) (void)cudaFreeHost(p); p = nullptr; };
    d(d_early_act_fp8_); d(d_early_act_sc_); d(d_engram_kv_l14_); d(d_engram_kv_l1_); d(d_seed_stage_);
    d(d_router_r2_tx_); d(d_router_r2_rx_); d(d_qtail_stage_);
    tp3_qtail_ = {};
    h(h_early_tx_); h(h_early_rx_); h(h_early_stop_);
    early_mask_ = 0u;
    tp3_l14_balance_ = tp3_mhc_balance_ = false;
    tp3_router_rank2_rows_ = 0;
    tp3_moe_2wave_ = false;
}

// Starts a prefetch on the side stream once everything queued on the main stream so far is done.
bool Ds41Tp4Runtime::start_early_prefetch(const ew::PfSpan (&s)[3], std::string* err_out) {
    if (!s[0].ptr && !s[1].ptr && !s[2].ptr) return true;
    if (!check_cuda(cudaEventRecord(ev_early_fork_, stream_), "early L2PF fork", err_out) ||
        !check_cuda(cudaStreamWaitEvent(s_early_, ev_early_fork_, 0), "early L2PF wait", err_out)) return false;
    rt_early_l2_prefetch_kernel<<<1, ew::kPfThreads, 0, s_early_>>>(s[0], s[1], s[2], h_early_stop_, ++early_gen_);
    ++early_stats_.prefetches;
    return check_cuda(cudaGetLastError(), "early L2PF", err_out);
}

void Ds41Tp4Runtime::stop_early_prefetch() noexcept {
    if (h_early_stop_) {
        __atomic_store_n(h_early_stop_, early_gen_, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }
}

bool Ds41Tp4Runtime::join_early_work(std::string* err_out) {
    stop_early_prefetch();
    return (s_early_ == nullptr || check_cuda(cudaStreamSynchronize(s_early_), "join early work", err_out)) &&
           check_cuda(cudaStreamSynchronize(stream_), "join main stream", err_out);
}

bool Ds41Tp4Runtime::start_l1_gap_prefetch(std::string* err_out) {
    if (!(early_mask_ & ew::kL1GapL2)) return true;
    const auto& w = weights_->layer(ds41::kEngramLayers[0]).engram.wkv;
    if (!w.valid() || w.rows != kEngramKvOutDim) return true;
    // Without the BF16 all-gather a rank reads all of this projection.
    const auto rows = (tp_policy_.sharded_engram && d_sharded_ag_tx_ != nullptr)
        ? ds41::tp::engram_wkv_range(weights_->rank(), weights_->world_size()) : ds41::tp::Range{0, kEngramKvOutDim};
    const ew::PfSpan s[3] = {ew::pf_span(w.weight, static_cast<int>(rows.begin()), static_cast<int>(rows.size()), w.cols,
                                         ew::kL1GapBytes), {}, {}};
    return start_early_prefetch(s, err_out);
}

bool Ds41Tp4Runtime::start_seam_prefetch(std::string* err_out) {
    if (!(early_mask_ & ew::kSeamL2) || !tp_policy_.sharded_qkv || cfg_.start_layer != 0 || !weights_->has_layer(0))
        return true;
    const LayerWeights& lw = weights_->layer(0);
    const int R = weights_->rank(), W = weights_->world_size();
    const auto tp_shard = ds41::tp::attn_shard(R, W);
    const int rows_b = tp_shard.q_rows, off_b = tp_shard.wq_b_off(lw.attn_sharded_in_pack);
    auto shard_span = [](const Fp8WeightView& w, const ds41::tp::Range& r) {
        return ew::pf_span(w.weight, static_cast<int>(r.begin()), static_cast<int>(r.size()), w.cols, SIZE_MAX);
    };
    ew::PfSpan s[3];
    if (lw.wq_a.valid() && lw.wq_a.rows == kQLoraRank) s[0] = shard_span(lw.wq_a, ds41::tp::q_lora_range(R, W));
    if (lw.wkv.valid() && lw.wkv.rows == kHeadDim) s[1] = shard_span(lw.wkv, ds41::tp::kv_latent_range(R, W));
    const void* packed = nullptr;
    size_t packed_bytes = 0u;
    if (z2b_bridge_ && z2b_bridge_->wq_b_prefetch_span(0, 1, rows_b, kQLoraRank, off_b, packed, packed_bytes))
        s[2] = ew::pf_span(packed, 0, static_cast<int>(packed_bytes / 128u), 128, SIZE_MAX);
    else if (lw.wq_b.valid() && !lw.wq_b.packed_only && off_b + rows_b <= lw.wq_b.rows)
        s[2] = ew::pf_span(lw.wq_b.weight, off_b, rows_b, lw.wq_b.cols, SIZE_MAX);
    return start_early_prefetch(s, err_out);
}

bool Ds41Tp4Runtime::early_l14_active(int M, bool split_graph) const noexcept {
    const bool sharded = d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
        ds41::sharded::should_shard_engram_wkv(weights_->world_size(), M, kEngramKvOutDim,
            static_cast<bool>(comm_.allgather_bf16), comm_.ring_decode_ag_enabled, /*sp_active=*/false,
            m192_on(ds41::m192_fast::kEngramWkv, M, force_prefill_class_active_));
    // Without the Direct-MR ring the host links first wait for the main stream (drain_legacy_qp_gpu_reads),
    // which would hold layer 14 back instead of helping it. Three ranks never had those older GPU links.
    return ew::engram_l14_on(early_mask_, M, split_graph, sharded || tp3_l14_balance_,
                             (comm_.decode_direct_mr_enabled || tp3_l14_balance_) && static_cast<bool>(comm_.allgather_host_small));
}

// Layer 14 Engram projection beside L1..L13. `d_engram_rows_l14_` was filled on `s_early_`. The result
// (`d_engram_kv_l14_`) has the bits `run_engram_wkv_proj` would give: same quantiser, GEMV and shard.
bool Ds41Tp4Runtime::run_engram_l14_early(int M, bool in_wait, uint32_t before, std::string* err_out) {
    if (in_wait) {
        const bool two = tp_policy_.sharded_engram;
        const int start = wait_for_opened_layer(before, [two](uint32_t layer, uint32_t missing) {
            return two || ew::l14_starts_in(layer, missing); // at two ranks the proxy already selected the layer
        });
        if (two) {
            if (start < 0) ++early_stats_.l14_aborted;
            else if (start >= 11) ++early_stats_.l14_deadline;
            else ++early_stats_.l14_miss;
        }
    }
    const Fp8WeightView& wkv = weights_->layer(ds41::kEngramLayers[1]).engram.wkv;
    const bool sharded = d_sharded_ag_tx_ != nullptr && d_sharded_ag_buf_ != nullptr && M <= sharded_max_m_ &&
        ds41::sharded::should_shard_engram_wkv(weights_->world_size(), M, kEngramKvOutDim,
            static_cast<bool>(comm_.allgather_bf16), comm_.ring_decode_ag_enabled, /*sp_active=*/false,
            m192_on(ds41::m192_fast::kEngramWkv, M, force_prefill_class_active_));
    if (!sharded && !tp3_l14_balance_) {
        launch_linear_fp8(d_engram_rows_l14_, d_early_act_fp8_, d_early_act_sc_, wkv, d_engram_kv_l14_, true,
                          M, kEngramKvOutDim, kEngramFlatDim, 0, 0, s_early_);
    } else {
        const int W = weights_->world_size();
        auto rows = ds41::sharded::row_shard(kEngramKvOutDim, weights_->rank(), W);
        if (tp3_l14_balance_) {
            const auto own = r2::l14_rows(weights_->rank());
            rows = {static_cast<int>(own.begin()), static_cast<int>(own.size()), r2::kL14SlotRows};
        }
        launch_linear_fp8(d_engram_rows_l14_, d_early_act_fp8_, d_early_act_sc_, wkv, h_early_tx_, true,
                          M, rows.rows, kEngramFlatDim, rows.first, 0, s_early_);
        if (!check_cuda(cudaEventRecord(ev_early_out_, s_early_), "early L14 out", err_out) ||
            !check_cuda(cudaEventSynchronize(ev_early_out_), "early L14 sync", err_out)) return false;
        // Main thread, host links: same place in every rank's host-collective order (right after the
        // layer 14 row gather). The GPU ring sequence loses exactly one all-gather on every rank.
        const uint32_t seq = comm_seq_++;
        if (!comm_.allgather_host_small(h_early_tx_, h_early_rx_,
                static_cast<size_t>(M) * rows.slot * sizeof(__nv_bfloat16), seq)) {
            if (err_out) *err_out = "TP4 host all-gather of the layer 14 Engram projection failed";
            return false;
        }
        if (tp3_l14_balance_) {
            for (int r = 0; r < W; ++r) {
                const auto from = r2::l14_rows(r);
                const size_t width = static_cast<size_t>(from.size()) * sizeof(__nv_bfloat16);
                if (!check_cuda(cudaMemcpy2DAsync(d_engram_kv_l14_ + from.begin(), kEngramKvOutDim * sizeof(__nv_bfloat16),
                                                  h_early_rx_ + static_cast<size_t>(r) * M * rows.slot, width, width, M,
                                                  cudaMemcpyHostToDevice, s_early_), "early L14 H2D", err_out)) return false;
            }
        } else if (M == 1 && W == kWorldSize) {
            if (!check_cuda(cudaMemcpyAsync(d_engram_kv_l14_, h_early_rx_, kEngramKvOutDim * sizeof(__nv_bfloat16),
                                            cudaMemcpyHostToDevice, s_early_), "early L14 H2D", err_out)) return false;
        } else if (!check_cuda(ds41::sharded::launch_unpack_shards_bf16(
                       h_early_rx_, d_engram_kv_l14_, M, kEngramKvOutDim, W, s_early_), "early L14 unpack", err_out)) {
            return false;
        }
    }
    ++early_stats_.l14;
    return check_cuda(cudaGetLastError(), "run_engram_l14_early", err_out) &&
           check_cuda(cudaEventRecord(ev_early_join_, s_early_), "early L14 join", err_out) &&
           check_cuda(cudaStreamWaitEvent(stream_, ev_early_join_, 0), "early L14 join wait", err_out);
}

// The same for layer 1 on one rank, beside layer 0. `d_engram_rows_` was filled on `s_early_` too. Its output has memory of
// its own: `d_engram_kv_` shares its bytes with Q of the attention and with the experts, which layer 0 still uses.
bool Ds41Tp4Runtime::run_engram_l1_early(int M, std::string* err_out) {
    launch_linear_fp8(d_engram_rows_, d_early_act_fp8_, d_early_act_sc_, weights_->layer(ds41::kEngramLayers[0]).engram.wkv,
                      d_engram_kv_l1_, true, M, kEngramKvOutDim, kEngramFlatDim, 0, 0, s_early_, force_prefill_class_active_);
    return check_cuda(cudaGetLastError(), "run_engram_l1_early", err_out) &&
           check_cuda(cudaEventRecord(ev_early_out_, s_early_), "early L1 join", err_out) &&
           check_cuda(cudaStreamWaitEvent(stream_, ev_early_out_, 0), "early L1 join wait", err_out);
}

// Holds back the forward, which has nothing else to queue, until the proxy has opened a layer behind request `after_seq` that
// `starts` accepts. The proxy never waits for this thread. After 200 ms the work starts anyway: so it must be right at any
// time, beside everything the layers in between use.
template <class F>
int Ds41Tp4Runtime::wait_for_opened_layer(uint32_t after_seq, F starts) const noexcept {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (!tp2_proxy_.is_faulted() && std::chrono::steady_clock::now() < until) {
        const auto o = tp2_proxy_.opened_layer();
        if (static_cast<int32_t>(o.seq - after_seq) > 0 && starts(o.layer, o.missing)) return static_cast<int>(o.layer);
        for (int i = 0; i < 32; ++i) ds41::tp2::cpu_relax();
    }
    return -1;
}

// Window KV of every verify row into `d_seed_stage_`. Reads `d_batch_taps_` and the positions the
// forward just uploaded (`d_positions_`), both unchanged until the next forward is queued.
bool Ds41Tp4Runtime::run_seed_stage_body(int M, std::string* err_out) {
    if (!project_dspark_seed_main(d_batch_taps_, M, err_out)) return false;
    const auto& dsp = weights_->dspark();
    for (int m = 0; m < dsp.num_layers; ++m) {
        const DsparkLayerWeights& lw = dsp.layers[m];
        __nv_bfloat16* out = d_seed_stage_ + static_cast<size_t>(m) * ew::kSeedMaxRows * kHeadDim;
        launch_dspark_seed_wkv(m, M, out);
        rt_dspark_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, stream_>>>(
            out, lw.kv_norm.data, lw.kv_norm.dtype, d_positions_, d_rope_freqs_, nullptr, nullptr, M, kRmsNormEps);
    }
    return check_cuda(cudaGetLastError(), "run_seed_stage_body", err_out);
}

bool Ds41Tp4Runtime::stage_dspark_seed(const int32_t* positions, int M, std::string* err_out) {
    if (seed_graph_pos_ != d_positions_) { clear_seed_graphs(); seed_graph_pos_ = d_positions_; }
    cudaGraphExec_t& exec = seed_graphs_[static_cast<size_t>(M)];
    const bool ring_graph_mode = cuda_graph_enabled_ &&
        (weights_->world_size() == 1 || comm_.is_graph_capturable);
    const bool graph_ok = ring_graph_mode && !seed_graph_failed_;
    const uint32_t seq0 = comm_seq_;
    if (exec == nullptr && graph_ok &&
        cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        std::string cap_err;
        const bool body = run_seed_stage_body(M, &cap_err);
        // Captured GPU ring ops do not advance host comm_seq_ on replay; keep capture,
        // replay, and eager fallback in exact comm_seq_ parity across all ranks.
        comm_seq_ = seq0;
        cudaGraph_t g = nullptr;
        const bool end = cudaStreamEndCapture(stream_, &g) == cudaSuccess && g != nullptr;
        if (!(body && end && cudaGraphInstantiate(&exec, g, graph_instantiate_flags()) == cudaSuccess)) {
            exec = nullptr;
            seed_graph_failed_ = true; // this rank goes on eagerly: same kernels, same collective
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ds41_tp4] rank=%d staged DSpark seed: graph capture failed (%s), eager\n",
                         weights_->rank(), cap_err.c_str());
        }
        if (g) (void)cudaGraphDestroy(g);
    }
    if (exec != nullptr) {
        if (!check_cuda(cudaGraphLaunch(exec, stream_), "staged DSpark seed graph", err_out)) return false;
    } else {
        const bool eager_ok = run_seed_stage_body(M, err_out);
        if (ring_graph_mode) comm_seq_ = seq0;
        if (!eager_ok) return false;
    }
    staged_seed_.arm(positions, M);
    ++early_stats_.seeds;
    return true;
}

bool Ds41Tp4Runtime::commit_staged_seed(const int32_t* slots, const int32_t* rows, const int32_t* positions,
                                        int count, std::string* err_out) {
    static_assert(kDsparkLayers == 3, "rt_dspark_commit_staged_kernel takes three windows");
    const ew::CommitRows c = ew::make_commit(slots, rows, positions, count, kSwaWindow);
    rt_dspark_commit_staged_kernel<<<dim3(c.n, kDsparkLayers), 128, 0, stream_>>>(
        c, d_seed_stage_, d_dspark_win_kv_[0], d_dspark_win_kv_[1], d_dspark_win_kv_[2]);
    if (!check_cuda(cudaGetLastError(), "commit_staged_seed", err_out)) {
        return false;
    }
    for (int i = 0; i < count; ++i) record_dspark_win_pos(slots[i], positions[i]);
    mark_inflight_dspark_win_slots(slots, count);
    ++early_stats_.staged_commits;
    return true;
}
