// ============================================================================
// src/ds41_tp4_runtime.cu — Real, 100% Lossless, Full 40-Layer TP4 CUDA
//                           Forward Runtime for DeepSeek-V4.1-Flash-1214
//                           (Blackwell GB10 sm_121a)
//
// Matches `tools/golden_teacher_1214.py` and `pack/pack_model_1214.py`
// equation-for-equation across all 40 layers, Engram L1/L14, 4-stream mHC,
// CSA2 sliding-window + compressed-KV/indexer attention, exact-1214 MXFP4 MoE
// (`rw * a` BEFORE BF16 -> block-32 MXFP8 -> W2, ZERO post-W2 multiply),
// FP8 shared expert, TP4 AllReduce, and row-sharded LM head + Philox4x32!
// ============================================================================

#include "ds41_tp4_runtime.hpp"
#include "ds41_arm64_wfet.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_kv_search.cuh"
#include "ds41_tp3_qtail.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_tp2_split_moe.cuh"
#include "ds41_nvme_router_pred.cuh"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_prefill_w2_group.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_dense_persist.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_attn_shard_load.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_dspark_wait_l2pf.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_wide_csr.cuh"
#include "ds41_z2b_runtime_bridge.cuh"
#include "ds41_dense_one_copy.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(__linux__)
#include <cuda.h>
#endif
#include <cublasLt.h>
#include <math_constants.h>
#if defined(__linux__)
#include <dlfcn.h>
#include <malloc.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace ds41::runtime {

namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "runtime/01_device_primitives.cuh"
#include "runtime/02_env_flags.cuh"
#include "runtime/03_device_mem_mma.cuh"
#include "runtime/04_prefill_wire_philox.cuh"
#include "runtime/05_embed_mhc.cuh"
#include "runtime/05b_glp_fused.cuh"
#include "runtime/06_norm_rope_quant.cuh"
#include "runtime/07_linear_mxfp8.cuh"
#include "runtime/08_linear_bf16.cuh"
#include "runtime/09_engram_csa2_kv.cuh"
#include "runtime/10_csa2_indexer.cuh"
#include "runtime/11_csa2_flash_attn.cuh"
#include "runtime/12_moe_router_csr.cuh"
#include "runtime/13_moe_decode.cuh"
#include "runtime/14_moe_prefill.cuh"
#include "runtime/15_moe_exact_shared.cuh"
#include "runtime/16_lm_head.cuh"
#include "runtime/16b_lm_head_g16.cuh"
#include "runtime/16c_dspark_head_g16.cuh"
#include "runtime/16d_draft_vocab.cuh"
#include "runtime/17_eagle3_kernels.cuh"
#include "runtime/18_dspark_kernels.cuh"
} // namespace
#include "runtime/20_weights.cuh"
#include "runtime/21_kv_pool.cuh"
#include "runtime/21b_dense_one_copy.cuh"
#include "runtime/22_init_lifecycle.cuh"
#include "runtime/22b_embed_stage.cuh"
#include "runtime/23_cqsp_comm.cuh"
#include "runtime/24_engram_kv_write.cuh"
#include "runtime/25_attention.cuh"
#include "runtime/26_moe.cuh"
#include "runtime/26b_tp2_prefill_waves.cuh"
#include "runtime/26c_tp2_ws_loan.cuh"
#include "runtime/26d_tp2_idle_load.cuh"
#include "runtime/27_layer_forward.cuh"
#include "runtime/27b_prefill_slice.cuh"
#include "runtime/28_prefill_pingpong.cuh"
#include "runtime/28b_prefill_paired_32k.cuh"
#include "runtime/28c_tp1_layer_major.cuh"
#include "runtime/28d_shared_prefill.cuh"
#include "runtime/29_decode_forward.cuh"
#include "runtime/30_dspark_window.cuh"
#include "runtime/31_dspark_body.cuh"
#include "runtime/32_dspark_draft.cuh"
#include "runtime/33_verify.cuh"
#include "runtime/34_eagle3.cuh"
#include "runtime/35_slot_state.cuh"
#include "runtime/35b_l20_ckpt.cuh"
#include "runtime/36_debug.cuh"
#include "runtime/37_early_work.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace ds41::runtime
