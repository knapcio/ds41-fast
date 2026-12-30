// ============================================================================
// src/ds41_engine.cu — Production Blackwell GB10 (sm_121a) Engine Shared Library
//                      Implementing the Exact `ds41_fast.h` C ABI (`libds41_fast.so`)
//
// Wires together all live-verified lossless (0-ULP) subsystems:
//  - PackVmmLoader (64 KiB O_DIRECT streaming loader)
//  - Ds41ModelWeights + Ds41Tp4Runtime (full 40-layer TP4 CUDA runtime)
//  - DualRailRoceLink pairwise mesh (2-hop Direct-4 hypercube chunked AllReduce
//    + distributed FP64 Philox4x32 Gumbel-Max argmax) + Rank-0 TCP lockstep ctrl
//  - RawUringEngramReader + EngramApstKeepalive (bg-APST=7 ms) external NVMe
//    Engram provider for 4 KiB 15-row/page TP4 shards or raw model-00047/48
//  - CedKvStateMachine, SkeletonSamIndex, interleaved short prefill, and
//    GpuWorkspace bringup fallback (when pack_path is null/empty).
// ============================================================================

#include "ds41_fast.h"
#include "ds41_arm64_wfet.hpp"
#include "ds41_attn_shard_load.hpp"
#include "ds41_block_verify.hpp"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_config.h"
#include "ds41_dual_glp.hpp"
#include "ds41_grammar_mask.hpp"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_early_publish.hpp"
#include "ds41_down_line.hpp"
#include "ds41_first_token.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_engram_draft_lanes.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_engram_hash_exact.hpp"
#include "ds41_engram_prewarm.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_engram_read_rings.hpp"
#include "ds41_gb10_affinity.hpp"
#include "ds41_host_worker_pool.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_ring4_paired_rs.hpp"
#include "ds41_mesh3.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_cdfp16_ring_cuda.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_w2_reuse_policy.hpp"
#include "ds41_kv_state.hpp"
#include "ds41_kv_grow.hpp"
#include "ds41_kv_make_room.hpp"
#include "ds41_pdl_fused_epilogue.cuh"
#define DS41_DSPARK_P17F_ENGINE_ONLY 1
#include "ds41_dspark_fast_body.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_fork_wire.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_tp3_moe_2wave.cuh"
#include "ds41_wormhole_roce.cuh"
#include "ds41_rdma.hpp"
#include "ds41_ring4_opt.hpp"
#include "ds41_sparknet_transport.cuh"
#include "ds41_sampler.hpp"
#include "ds41_sched.hpp"
#include "ds41_engram_queue_lookahead.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_sharded_embed.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_c1_dinkelbach.hpp"
#include "ds41_c1_routing_tree.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_draft_end.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_spec_trace.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_spec.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_pre_think_ckpt.hpp"
static_assert(ds41::pre_think_ckpt::kCkptId == ds41::ParkedSlotPrefixManager::kCkptPreThink,
              "pre-think checkpoint id mismatch");
#include "ds41_reuse_cost.hpp"
#include "ds41_followup_pass.hpp"
#include "ds41_prefix_split.hpp"
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_limits.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_vision_tp.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_job.hpp"
#include "ds41_sync_opt.hpp"
#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_spec_memory.hpp"
#include "ds41_corpus_suffix.hpp"
#include "ds41_stochastic_sam.hpp"
#include "ds41_propcal.hpp"
#include "ds41_tage_ras.hpp"
#include "ds41_smdp_rls_control.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_request_spec_state.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_spec_tree_budget.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_prefill_ctrl.hpp"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_decode_share.hpp"
#include "ds41_decode_turns.hpp"
#include "ds41_tp4_runtime.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_vmm_loader.hpp"

#include "kernels/ds41_mxfp4_moe.cu"
#include "kernels/ds41_mxfp4_blackwell_mma.cu"
#include "kernels/ds41_mhc_norm.cu"
#include "kernels/ds41_dense_fp8.cu"
#include "kernels/ds41_csa2_attn.cu"
#include "kernels/ds41_layer_full.cu"
#include "kernels/ds41_drafter_svd_head.cu"
#include "kernels/ds41_comm_direct4.cu"
#include "ds41_glp.hpp"

#include <arpa/inet.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#ifdef __linux__
#include <dlfcn.h>
#include <sched.h>
#endif
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ds41::runtime {
extern thread_local bool (*prewarm_prefill_resources)(Ds41Tp4Runtime&, std::string*);
}
#define DS41_ENGINE_TU 1
#include "ds41_phase_stats.hpp"
#include "engine/01_request_state.cuh"
namespace {
#include "engine/02_comm_kernels.cuh"
#include "engine/03_host_runtime.cuh"
#include "engine/04_net_helpers.cuh"
#include "engine/05_ctrl_protocol.cuh"
#include "engine/06_cluster_mesh.cuh"
#include "engine/07_engram_store.cuh"
} // namespace
#include "engine/08_gpu_workspace.cuh"
#include "engine/08b_nvme_kv_state.cuh"
#include "engine/09_engine_state.cuh"
namespace {
#include "engine/10_step_common.cuh"
#include "engine/10b_nvme_kv.cuh"
#include "engine/10c_vision_async.cuh"
#include "engine/11_worker_step.cuh"
#include "engine/12_step_tp4.cuh"
#include "engine/13_step_bringup.cuh"
} // namespace
#include "engine/14_c_api.cuh"
#undef DS41_ENGINE_TU
