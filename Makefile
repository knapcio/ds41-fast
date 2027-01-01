CXX      := clang++
# Every host compile writes the headers it read to $@.d (included at the end of this file), so an edited
# header rebuilds all its users, also where the prerequisites below do not name it.
DEPFLAGS  = -MMD -MP -MT $@ -MF $@.d
CXXFLAGS  = -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude $(DEPFLAGS)
BUILD    := build

# Validation-only builds (make lib-cuda PREFIX_RESUME_VALIDATION=1, literal 1) compile the
# deliberately wrong DS41_PREFIX_RESUME_UNSAFE_SHIFT negative control into a SEPARATE object and
# library directory, so a production (incremental) build can never pick up validation objects.
# Any value other than 0 or 1 is an error.
PREFIX_RESUME_VALIDATION ?= 0
ifneq ($(filter-out 0 1,$(strip $(PREFIX_RESUME_VALIDATION))),)
  $(error PREFIX_RESUME_VALIDATION must be 0 or 1, got '$(PREFIX_RESUME_VALIDATION)')
endif
ifeq ($(strip $(PREFIX_RESUME_VALIDATION)),1)
  BUILD := build/prefix-resume-validation
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT := dylib
  SHLIB_FLG := -dynamiclib
else
  SHLIB_EXT := so
  SHLIB_FLG := -shared -fPIC
endif

.PHONY: all clean test-host test-pack test-sim test-front test-all cuda-check

all: $(BUILD)/libds41_mock.$(SHLIB_EXT)

$(BUILD):
	mkdir -p $(BUILD)

# Sources shared by several host binaries. A command with two sources would keep the header list of the
# last one only. -fPIC because the mock library links one of them.
$(BUILD)/host/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -fPIC -pthread -c $< -o $@

$(BUILD)/libds41_mock.$(SHLIB_EXT): src/mock_engine.cpp $(BUILD)/host/src/ds41_glp.o include/ds41_tp2_idle_load.hpp include/ds41_fast.h include/ds41_config.h include/ds41_glp.hpp include/ds41_dual_glp.hpp include/ds41_grammar_mask.hpp include/ds41_numeric_guard.hpp include/ds41_sampler.hpp include/ds41_spec_oracle.hpp include/ds41_kv_state.hpp include/ds41_kv_layout.hpp include/ds41_c1_decode.hpp include/ds41_moe_tetris.hpp include/ds41_predraft_compact.hpp include/ds41_spec.hpp include/ds41_sched.hpp include/ds41_vision_inject.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_vision_job.hpp include/ds41_vision_tp.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(SHLIB_FLG) src/mock_engine.cpp $(BUILD)/host/src/ds41_glp.o -o $@

$(BUILD)/test_core: tests/test_core.cpp $(BUILD)/host/src/cpu_ref_layer.o include/ds41_config.h include/ds41_sampler.hpp include/ds41_kv_state.hpp include/ds41_spec.hpp include/ds41_sched.hpp include/ds41_cpu_ref.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_core.cpp $(BUILD)/host/src/cpu_ref_layer.o -o $@

$(BUILD)/test_pack: tests/test_pack.cpp $(BUILD)/host/pack/pack_reader.o $(BUILD)/host/src/pack_vmm_loader.o $(BUILD)/host/src/cpu_ref_layer.o include/ds41_pack.h include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_cpu_ref.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_pack.cpp $(BUILD)/host/pack/pack_reader.o $(BUILD)/host/src/pack_vmm_loader.o $(BUILD)/host/src/cpu_ref_layer.o -o $@

$(BUILD)/test_engram_uring_host: tests/test_engram_uring_host.cpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_sched_fifo_guard.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_engram_uring_host.cpp -o $@

$(BUILD)/test_engram_read_rings_host: tests/test_engram_read_rings_host.cpp include/ds41_host_worker_pool.hpp include/ds41_engram_read_rings.hpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_sched_fifo_guard.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_engram_read_rings_host.cpp -o $@

DRAFT_LANES_DEPS := tests/test_engram_draft_lanes_host.cpp include/ds41_engram_draft_lanes.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_config.h
$(BUILD)/test_engram_draft_lanes_host: $(DRAFT_LANES_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

test-host: $(BUILD)/test_engram_draft_lanes_host

# The same threads under ThreadSanitizer. On Linux with io_uring the reads really overlap.
.PHONY: test-engram-draft-lanes-tsan
test-engram-draft-lanes-tsan: $(DRAFT_LANES_DEPS) | $(BUILD)
	$(CXX) -std=c++17 -O1 -g -fsanitize=thread -Wall -Wextra -Werror -Iinclude -pthread $< -o $(BUILD)/test_engram_draft_lanes_tsan
	./$(BUILD)/test_engram_draft_lanes_tsan

$(BUILD)/test_engram_stall_host: tests/test_engram_stall_host.cpp include/ds41_engram_stall_log.hpp include/ds41_engram_read_rings.hpp include/ds41_engram_uring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_engram_stall_host.cpp -o $@

test-host: $(BUILD)/test_engram_stall_host
.PHONY: test-engram-hot-cache-tsan
test-engram-hot-cache-tsan: tests/test_engram_hot_cache.cpp include/ds41_engram_hot_cache.hpp include/ds41_engram_rowcache_4way.hpp include/ds41_host_worker_pool.hpp | $(BUILD)
	$(CXX) -std=c++17 -O1 -g -fsanitize=thread -Wall -Wextra -Werror -Iinclude -pthread $< -o $(BUILD)/test_engram_hot_cache_tsan
	./$(BUILD)/test_engram_hot_cache_tsan

$(BUILD)/test_engram_hot_cache: tests/test_engram_hot_cache.cpp include/ds41_engram_hot_cache.hpp include/ds41_engram_rowcache_4way.hpp include/ds41_host_worker_pool.hpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_engram_hot_cache.cpp -o $@

$(BUILD)/test_glp_and_embed_host: tests/test_glp_and_embed_host.cpp $(BUILD)/host/src/ds41_glp.o include/ds41_glp.hpp include/ds41_sharded_embed.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_glp_and_embed_host.cpp $(BUILD)/host/src/ds41_glp.o -o $@

DUAL_GLP_HOST_DEPS := tests/test_dual_glp_host.cpp include/ds41_dual_glp.hpp include/ds41_fast.h include/ds41_glp.hpp include/ds41_decode_graph.hpp include/ds41_prefix_resume.hpp include/ds41_sched.hpp include/ds41_spec.hpp include/ds41_config.h
$(BUILD)/test_dual_glp_host: $(DUAL_GLP_HOST_DEPS) $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_dual_glp_host.cpp $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o -o $@
test-host: $(BUILD)/test_dual_glp_host

$(BUILD)/test_startup_agree_host: tests/test_startup_agree_host.cpp include/ds41_startup_agree.hpp include/ds41_decode_m32_fast.hpp include/ds41_decode_m192_fast.hpp include/ds41_c1_decode.hpp include/ds41_c1_opt_tree.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_conc_unify.hpp include/ds41_predraft_compact.hpp include/ds41_ced_w2_tiled.cuh include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_dspark_svd_head.cuh include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_pdl_fused_epilogue.cuh include/ds41_prefill_superbatch.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_startup_agree_host.cpp -o $@

$(BUILD)/test_spec_oracle_host: tests/test_spec_oracle_host.cpp include/ds41_config.h include/ds41_spec.hpp include/ds41_spec_oracle.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_spec_oracle_host.cpp -o $@

$(BUILD)/test_json_grammar_spec_host: tests/test_json_grammar_spec_host.cpp $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o include/ds41_fast.h include/ds41_config.h include/ds41_glp.hpp include/ds41_dual_glp.hpp include/ds41_grammar_mask.hpp include/ds41_numeric_guard.hpp include/ds41_sampler.hpp include/ds41_spec_oracle.hpp include/ds41_kv_state.hpp include/ds41_kv_layout.hpp include/ds41_c1_decode.hpp include/ds41_moe_tetris.hpp include/ds41_predraft_compact.hpp include/ds41_spec.hpp include/ds41_sched.hpp include/ds41_vision_inject.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_vision_job.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_json_grammar_spec_host.cpp $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o -o $@

test-host: $(BUILD)/test_json_grammar_spec_host

$(BUILD)/test_roce_bf16ag_exact: tests/test_roce_bf16ag_exact.cpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_roce_bf16ag_exact.cpp -o $@

$(BUILD)/test_spec_and_park: tests/test_spec_and_park.cpp include/ds41_block_verify.hpp include/ds41_spec.hpp include/ds41_fast.h include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_spec_and_park.cpp -o $@

$(BUILD)/test_tp_layout_host: tests/test_tp_layout_host.cpp include/ds41_l2pf_windows.hpp include/ds41_early_work.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_moe_w2_geom.hpp include/ds41_kv_layout.hpp include/ds41_tp_weight_check.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_ring3_host: tests/test_ring3_host.cpp tests/ring3_fabric.hpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_mesh3.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_ring3_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

# Four-rank wire trace against recorded digests. `--dump` prints it for a comparison of two trees.
$(BUILD)/test_ring_wire_trace_host: tests/test_ring_wire_trace_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_ring_wire_trace_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@
test-host: $(BUILD)/test_ring_wire_trace_host

# DS41_RING4_AG_*: threshold, waves and unpack order of the native ring4 all-gather on four real proxies.
$(BUILD)/test_ring4_ag_host: tests/test_ring4_ag_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_ring4_ag_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@
test-host: $(BUILD)/test_ring4_ag_host
# DS41_RING4_PAIRED_RS: bits, wire, launch orders and faults of the neighbour-paired prefill reduce-scatter.
RING4_PAIRED_RS_HOST_DEPS := tests/test_ring4_paired_rs_host.cpp include/ds41_ring4_paired_rs.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h
$(BUILD)/test_ring4_paired_rs_host: $(RING4_PAIRED_RS_HOST_DEPS) $(BUILD)/host/src/gpu_direct_ring.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@
test-host: $(BUILD)/test_ring4_paired_rs_host
# DS41_RING4_BF16_AG_MIN_BYTES and DS41_RING4_SPARSE_SWA: bytes, traffic, poison, mixes and faults on a simulated ring.
RING4_OPT_HOST_DEPS := tests/test_ring4_opt_host.cpp include/ds41_ring4_opt.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_cqsp64_enc.cuh src/runtime/28_prefill_pingpong.cuh src/runtime/28b_prefill_paired_32k.cuh src/engine/06_cluster_mesh.cuh src/engine/14_c_api.cuh include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h
$(BUILD)/test_ring4_opt_host: $(RING4_OPT_HOST_DEPS) $(BUILD)/host/src/gpu_direct_ring.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@
test-host: $(BUILD)/test_ring4_opt_host

$(BUILD)/test_moe_w2_geom_host: tests/test_moe_w2_geom_host.cpp include/ds41_moe_w2_geom.hpp include/ds41_tp_layout.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

TP3_ROUTING_HOST_DEPS := tests/test_tp3_routing_host.cpp include/ds41_moe_w2_geom.hpp include/ds41_decode_moe_lpt.cuh include/ds41_decode_moe_opt.cuh include/ds41_c1_decode.hpp include/ds41_decode_m32_fast.hpp include/ds41_decode_m192_fast.hpp include/ds41_decode_stage_telemetry.hpp include/ds41_gpu_direct_ring.hpp include/ds41_wormhole_roce.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_sharded_reads.cuh include/ds41_tp_layout.hpp include/ds41_conc_unify.hpp include/ds41_config.h include/ds41_pack.h
$(BUILD)/test_tp3_routing_host: $(TP3_ROUTING_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# Host half of tests/test_tp3_shard_oracle_gpu.cu: slices, pack reader, exact references, tolerance.
TP3_ORACLE_HOST_DEPS := tests/test_tp3_shard_oracle_host.cpp tests/tp3_shard_oracle.hpp include/ds41_tp_layout.hpp include/ds41_z2b_mxfp8.hpp include/ds41_pack.h include/ds41_config.h
$(BUILD)/test_tp3_shard_oracle_host: $(TP3_ORACLE_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
TP3_SPLIT_PREFILL_HOST_DEPS := tests/test_tp3_split_prefill_host.cpp include/ds41_gpu_direct_ring.hpp include/ds41_early_work.hpp include/ds41_rdma.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefill_w2_reuse_policy.hpp include/ds41_pack.h include/ds41_tp_layout.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_slice.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_mhc_direct_ag.cuh include/ds41_prefill_w1w3_tiled.cuh include/ds41_config.h
$(BUILD)/test_tp3_split_prefill_host: $(TP3_SPLIT_PREFILL_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
# DS41_TP3_RANK2_BALANCE: who computes which mHC sum and which layer 14 row, and that the bits stay.
# DS41_TP3_ROUTER_RANK2: switch, startup digest, the packet of routed experts, prefetch spans.
TP3_RANK2_HOST_DEPS := tests/test_tp3_rank2_host.cpp include/ds41_tp3_rank2.hpp include/ds41_l2pf_windows.hpp include/ds41_early_work.hpp include/ds41_mhc_sharded.hpp include/ds41_mhc_behind_ar.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_moe_w2_geom.hpp include/ds41_config.h
$(BUILD)/test_tp3_rank2_host: $(TP3_RANK2_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
# DS41_TP3_CYCLIC3_CED: rows, exchange, W2 plan and the whole L20..L39 tail on FP32 state, against block rows.
TP3_CYCLIC3_HOST_DEPS := tests/test_tp3_cyclic3_ced_host.cpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefill_superbatch.cuh include/ds41_prefill_cqsp64_enc.cuh include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_gpu_direct_ring.hpp include/ds41_vision_inject.hpp include/ds41_tp_layout.hpp include/ds41_config.h
$(BUILD)/test_tp3_cyclic3_ced_host: $(TP3_CYCLIC3_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
test-host: $(BUILD)/test_tp_layout_host $(BUILD)/test_ring3_host $(BUILD)/test_moe_w2_geom_host $(BUILD)/test_tp3_routing_host $(BUILD)/test_tp3_shard_oracle_host $(BUILD)/test_tp3_split_prefill_host $(BUILD)/test_tp3_rank2_host $(BUILD)/test_tp3_cyclic3_ced_host
# DS41_TP3_MOE_2WAVE_AR: layout, sum order, the ring op with late, lost and reordered waves.
TP3_MOE_2WAVE_HOST_DEPS := tests/test_tp3_moe_2wave_host.cpp tests/ring3_fabric.hpp include/ds41_tp3_moe_2wave.hpp include/ds41_moe_w2_geom.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h
$(BUILD)/test_tp3_moe_2wave_host: $(TP3_MOE_2WAVE_HOST_DEPS) $(BUILD)/host/src/gpu_direct_ring.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@
# DS41_TP3_VISION_ROCE and DS41_TP2_VISION_ROCE. Runs shipped code: ClusterMesh::ring_bcast_root0_bytes and its kernels, cut out of the CUDA sources.
TP3_VISION_ROCE_GEN := $(BUILD)/host/tp3_vision_roce
TP3_VISION_ROCE_INCS := $(addprefix $(TP3_VISION_ROCE_GEN)/,tp3_vision_mesh_methods.inc tp3_vision_ring_kernels.inc tp3_vision_rx_kernels.inc)
TP3_VISION_ROCE_HOST_DEPS := tests/test_tp3_vision_roce_host.cpp $(TP3_VISION_ROCE_INCS) tests/ring3_fabric.hpp include/ds41_vision_roce_bcast.hpp include/ds41_vision_inject.hpp include/ds41_tp3_moe_2wave.hpp include/ds41_tp_policy.hpp include/ds41_startup_agree.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h
$(TP3_VISION_ROCE_GEN)/tp3_vision_mesh_methods.inc: src/engine/06_cluster_mesh.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --launches $< $@ \
		'ds41::vision_roce::VisionTransportState vision_roce_transport_state() const' \
		'bool vision_roce_bcast_active() const' \
		'size_t vision_roce_chunk_cap_bytes() const' \
		'bool ring_bcast_root0_bytes('
$(TP3_VISION_ROCE_GEN)/tp3_vision_ring_kernels.inc: include/ds41_gpu_direct_ring.hpp tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ \
		'__device__ __forceinline__ void ds41_ring_release_prev_slot(' \
		'__device__ __forceinline__ uint64_t ds41_ring_signal_ready_device(' \
		'static __global__ void ds41_ring_signal_ready_kernel(' \
		'static __global__ void ds41_ring_root_release_kernel(' \
		'static __global__ void ds41_ring_stage_tx_bytes_kernel(' \
		'static __global__ void ds41_ring_unpack_bcast_root0_bytes_kernel('
$(TP3_VISION_ROCE_GEN)/tp3_vision_rx_kernels.inc: include/ds41_vision_roce_bcast.hpp tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ \
		'static __global__ void ds41_vision_rx_begin_kernel(' \
		'static __global__ void ds41_vision_rx_commit_kernel('
$(BUILD)/test_tp3_vision_roce_host: $(TP3_VISION_ROCE_HOST_DEPS) $(BUILD)/host/src/gpu_direct_ring.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(TP3_VISION_ROCE_GEN) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@
test-host: $(BUILD)/test_tp3_moe_2wave_host $(BUILD)/test_tp3_vision_roce_host

# TP3 (world_size 3) host tests only; test-host runs them too.
.PHONY: test-tp3
test-tp3: $(BUILD)/test_engram_p32k_double_buf_host $(BUILD)/test_tp3_moe_2wave_host $(BUILD)/test_tp3_vision_roce_host $(BUILD)/test_prefill_18k_host $(BUILD)/test_paired_32k_w1w3_host $(BUILD)/test_w2_prefill_host $(BUILD)/test_tp_layout_host $(BUILD)/test_ring3_host $(BUILD)/test_ring_wire_trace_host $(BUILD)/test_moe_w2_geom_host $(BUILD)/test_tp3_routing_host $(BUILD)/test_tp3_shard_oracle_host $(BUILD)/test_tp3_rank2_host $(BUILD)/test_tp3_cyclic3_ced_host $(BUILD)/test_scratch_arena_host $(BUILD)/test_ced_engram_hybrid_host $(BUILD)/test_cqsp64_enc_host $(BUILD)/test_ced_tail_layers_host $(BUILD)/test_tp3_split_prefill_host $(BUILD)/test_engram_sp_dedup_host $(BUILD)/test_vision_tp_host $(BUILD)/test_vision_vit_mma_host $(BUILD)/test_vision_async_host $(BUILD)/test_l2pf_windows_host $(BUILD)/test_engram_queue_lookahead_host $(BUILD)/test_l20_ckpt_host $(BUILD)/test_pre_think_ckpt_host $(BUILD)/test_staggered_c4_host $(BUILD)/test_prefix_micro_cont_host $(BUILD)/test_engram_draft_lanes_host
	./$(BUILD)/test_tp_layout_host
	./$(BUILD)/test_ring3_host
	./$(BUILD)/test_tp3_moe_2wave_host
	./$(BUILD)/test_tp3_vision_roce_host
	./$(BUILD)/test_ring_wire_trace_host
	./$(BUILD)/test_moe_w2_geom_host
	./$(BUILD)/test_tp3_routing_host
	python3 -B tests/test_tp3_offsets_host.py
	./$(BUILD)/test_tp3_shard_oracle_host
	./$(BUILD)/test_tp3_split_prefill_host
	./$(BUILD)/test_tp3_rank2_host
	./$(BUILD)/test_tp3_cyclic3_ced_host
	python3 -B tests/test_tp3_oracle_packs_host.py $(BUILD)/test_tp3_shard_oracle_host
	./$(BUILD)/test_prefill_18k_host
	./$(BUILD)/test_paired_32k_w1w3_host
	./$(BUILD)/test_engram_p32k_double_buf_host
	./$(BUILD)/test_w2_prefill_host
	./$(BUILD)/test_scratch_arena_host
	./$(BUILD)/test_ced_engram_hybrid_host
	./$(BUILD)/test_cqsp64_enc_host
	./$(BUILD)/test_ced_tail_layers_host
	./$(BUILD)/test_engram_sp_dedup_host
	./$(BUILD)/test_vision_tp_host
	./$(BUILD)/test_vision_vit_mma_host
	./$(BUILD)/test_vision_async_host
	./$(BUILD)/test_l2pf_windows_host
	./$(BUILD)/test_engram_queue_lookahead_host
	./$(BUILD)/test_l20_ckpt_host
	./$(BUILD)/test_pre_think_ckpt_host
	./$(BUILD)/test_staggered_c4_host
	./$(BUILD)/test_prefix_micro_cont_host
	./$(BUILD)/test_engram_draft_lanes_host

$(BUILD)/test_gpu_direct_ring_host: tests/test_gpu_direct_ring_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_sched_fifo_guard.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_gpu_direct_ring_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_c1_wake_kvsearch_host: tests/test_c1_wake_kvsearch_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_sched_fifo_guard.hpp include/ds41_longctx_decode.hpp include/ds41_decode_graph.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_c1_wake_kvsearch_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

test-host: $(BUILD)/test_c1_wake_kvsearch_host

$(BUILD)/test_direct_graph_host: tests/test_direct_graph_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_gpu_direct_ring.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_spec.hpp include/ds41_fast.h include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_direct_graph_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_sp_prefill_exact_host: tests/test_sp_prefill_exact_host.cpp include/ds41_rdma.hpp include/ds41_config.h include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_sp_prefill_exact_host.cpp -o $@

$(BUILD)/test_block_verify_exact: tests/test_block_verify_exact.cpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_block_verify_exact.cpp -o $@

$(BUILD)/test_superbatch_host: tests/test_superbatch_host.cpp include/ds41_prefill_superbatch.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_batch_prefill_host: tests/test_batch_prefill_host.cpp include/ds41_gpu_direct_ring.hpp include/ds41_sched.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_batch_prefill_host.cpp -o $@

$(BUILD)/test_ttft64_batch_sched_host: tests/test_ttft64_batch_sched_host.cpp include/ds41_sched.hpp include/ds41_early_publish.hpp include/ds41_startup_agree.hpp include/ds41_fast.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ttft64_batch_sched_host.cpp -o $@

$(BUILD)/test_ttft64_burst_pack_split_host: tests/test_ttft64_burst_pack_split_host.cpp include/ds41_tp_policy.hpp include/ds41_prefix_split.hpp include/ds41_followup_pass.hpp include/ds41_packed_short_prefill.hpp include/ds41_sched.hpp include/ds41_prefill_slice.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ttft64_burst_pack_split_host.cpp -o $@

$(BUILD)/test_prefill_sam_host: tests/test_prefill_sam_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_config.h include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_spec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_prefill_sam_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_prefix_resume_host: tests/test_prefix_resume_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_prefix_resume_host.cpp -o $@

$(BUILD)/test_prefill_thresholds_host: tests/test_prefill_thresholds_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefill_thresholds_host.cpp -o $@

$(BUILD)/test_prefix_image_host: tests/test_prefix_image_host.cpp include/ds41_glp.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefix_image_host.cpp -o $@

$(BUILD)/test_prefix_gate_host: tests/test_prefix_gate_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefix_gate_host.cpp -o $@

$(BUILD)/test_prefix_micro_cont_host: tests/test_prefix_micro_cont_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_image.hpp include/ds41_glp.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefix_micro_cont_host.cpp -o $@

$(BUILD)/test_cached_triple_trap_host: tests/test_cached_triple_trap_host.cpp include/ds41_decode_graph.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_image.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cached_triple_trap_host.cpp -o $@

$(BUILD)/test_l20_ckpt_host: tests/test_l20_ckpt_host.cpp include/ds41_l20_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_tp_layout.hpp include/ds41_prefill_pingpong.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_l20_ckpt_host.cpp -o $@

$(BUILD)/test_kept_end_host: tests/test_kept_end_host.cpp include/ds41_kept_end.hpp include/ds41_l20_ckpt.hpp include/ds41_pre_think_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_config.h src/runtime/28c_tp1_layer_major.cuh src/runtime/35c_kept_end.cuh src/engine/10_step_common.cuh src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_kept_end_host.cpp -o $@

$(BUILD)/test_pre_think_ckpt_host: tests/test_pre_think_ckpt_host.cpp include/ds41_pre_think_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_prefix_limits.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp include/ds41_sync_opt.hpp include/ds41_tp_layout.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_pre_think_ckpt_host.cpp -o $@

$(BUILD)/test_nvme_kv_host: tests/test_nvme_kv_host.cpp include/ds41_nvme_kv_tier.hpp include/ds41_nvme_kv_store.hpp include/ds41_kv_nvme_l2.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_nvme_kv_host.cpp -o $@

# Own line, apart from the other prefix tests, so that branches adding tests merge cleanly.
test-host: $(BUILD)/test_nvme_kv_host

KV_VMM_HOST_DEPS := tests/test_kv_vmm_host.cpp include/ds41_kv_vmm.hpp include/ds41_kv_grow.hpp include/ds41_kv_make_room.hpp include/ds41_sched.hpp include/ds41_engram_prewarm.hpp include/ds41_engram_hot_cache.hpp include/ds41_nvme_offload_spec.hpp src/engine/14_c_api.cuh src/engine/12_step_tp4.cuh src/engine/10_step_common.cuh src/engine/10b_nvme_kv.cuh include/ds41_ctrl_fastpath.hpp include/ds41_nvme_kv_tier.hpp include/ds41_nvme_kv_store.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_kv_nvme_l2.hpp include/ds41_spec.hpp include/ds41_moe_tetris.hpp include/ds41_predraft_compact.hpp include/ds41_kv_layout.hpp include/ds41_config.h

$(BUILD)/test_kv_vmm_host: $(KV_VMM_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
test-host: $(BUILD)/test_kv_vmm_host

# Reads the shard only, no GPU. ENGRAM_SHARD is a file on the NVMe drive, such as engram_L1_rank0.bin.
.PHONY: bench-engram-apst
$(BUILD)/bench_engram_uring_apst: tests/bench_engram_uring_apst.cpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/bench_engram_uring_apst.cpp -o $@

bench-engram-apst: $(BUILD)/bench_engram_uring_apst
	@test -n "$(ENGRAM_SHARD)" || { echo "usage: make bench-engram-apst ENGRAM_SHARD=<file>"; exit 2; }
	./$< $(ENGRAM_SHARD)

$(BUILD)/bench_nvme_kv_interference: tests/bench_nvme_kv_interference.cpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/bench_nvme_kv_interference.cpp -o $@

$(BUILD)/test_nvme_kv_gpu: tests/test_nvme_kv_gpu.cu include/ds41_kv_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_nvme_kv_store.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lpthread -o $@

$(BUILD)/gen/finish_request.inc: src/engine/12_step_tp4.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'ds41_status_t finish_request_tp4_locked('

$(BUILD)/gen/reap_ended.inc: src/engine/12_step_tp4.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'if (it->second.cancelled || it->second.faulted()) {'

$(BUILD)/gen/cancelled_pass.inc: src/engine/12_step_tp4.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --each $< $(@D) pass_was_suspended 'const bool pass_was_suspended =' cancelled_pass 'if (pass_was_suspended) {'

$(BUILD)/gen/chunk_done/complete_chunk.inc: src/engine/12_step_tp4.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --each $< $(@D) complete_chunk 'auto complete_chunk =' check_sampled_row 'inline bool check_sampled_row(' \
		note_state_fault 'const auto note_state_fault ='

$(BUILD)/gen/chunk_provenance.inc: src/engine/10_step_common.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'inline void note_chunk_provenance_locked('

$(BUILD)/gen/inflight_holds.inc: src/engine/10_step_common.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'inline bool has_numerical_fault(' 'inline bool fault_cleanup_pending_locked(' \
		'inline std::vector<uint64_t> cancelled_owners_to_end_locked(' 'inline bool resolve_inflight_holds_locked('

PREFIX_SHARE_DEPS := tests/test_prefix_share_host.cpp $(BUILD)/gen/finish_request.inc $(BUILD)/gen/inflight_holds.inc $(BUILD)/gen/reap_ended.inc $(BUILD)/gen/cancelled_pass.inc $(BUILD)/gen/chunk_done/complete_chunk.inc $(BUILD)/gen/chunk_provenance.inc include/ds41_prefix_image.hpp include/ds41_glp.hpp include/ds41_fast.h include/ds41_prefix_cancel_park.hpp include/ds41_prefix_limits.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_numeric_guard.hpp include/ds41_spec.hpp include/ds41_config.h

$(BUILD)/test_prefix_share_host: $(PREFIX_SHARE_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

$(BUILD)/gen/parked_limits.inc: src/engine/10_step_common.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'inline uint64_t ckpt_host_bytes_total(' 'inline void trim_idle_ckpt_buffers_locked(' \
		'inline bool enforce_parked_limits_locked('

$(BUILD)/gen/submit_notes/whole.inc: src/engine/14_c_api.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --each $< $(@D) begun_serial 'r.begun_serial =' whole 'r.share_link.whole ='

PREFIX_BRANCHES_DEPS := tests/test_prefix_branches_host.cpp $(BUILD)/gen/submit_notes/whole.inc tests/prefix_requests.inc include/ds41_prefix_cancel_park.hpp $(BUILD)/gen/parked_limits.inc include/ds41_prefix_limits.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_moe_w2_geom.hpp include/ds41_nvme_offload_spec.hpp include/ds41_config.h

$(BUILD)/test_prefix_branches_host: $(PREFIX_BRANCHES_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

PREFIX_INFLIGHT_HOST_DEPS := tests/test_prefix_inflight_host.cpp include/ds41_prefix_cancel_park.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_sched.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp include/ds41_kv_layout.hpp include/ds41_config.h
$(BUILD)/test_prefix_inflight_host: $(PREFIX_INFLIGHT_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_reuse_cost_host: tests/test_reuse_cost_host.cpp include/ds41_reuse_cost.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_shared_prefill.hpp include/ds41_sched.hpp include/ds41_tp1_layer_major.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_followup_pass_host: tests/test_followup_pass_host.cpp include/ds41_followup_pass.hpp include/ds41_dual_glp.hpp include/ds41_sched.hpp include/ds41_prefix_resume.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prefix_split_host: tests/test_prefix_split_host.cpp include/ds41_prefix_split.hpp include/ds41_prefill_forecast.hpp include/ds41_decode_share.hpp include/ds41_tp1_layer_major.hpp include/ds41_reuse_cost.hpp include/ds41_sched.hpp include/ds41_shared_prefill.hpp include/ds41_prefix_resume.hpp include/ds41_prefix_cancel_park.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prefix_cancel_park_host: tests/test_prefix_cancel_park_host.cpp include/ds41_prefix_cancel_park.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefix_cancel_park_host.cpp -o $@

$(BUILD)/test_spec_fork_exact: tests/test_spec_fork_exact.cpp include/ds41_spec_fork_exact.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_spec_fork_exact.cpp -o $@

$(BUILD)/test_sha256_host: tests/test_sha256_host.cpp $(BUILD)/host/src/ds41_glp.o include/ds41_sha256.hpp include/ds41_glp.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_sha256_host.cpp $(BUILD)/host/src/ds41_glp.o -o $@
test-host: $(BUILD)/test_sha256_host

$(BUILD)/test_kv_nvme_l2_host: tests/test_kv_nvme_l2_host.cpp include/ds41_kv_nvme_l2.hpp include/ds41_kv_state.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_kv_nvme_l2_host.cpp -o $@

$(BUILD)/test_spec_memory_host: tests/test_spec_memory_host.cpp include/ds41_spec_memory.hpp include/ds41_engram_prewarm.hpp include/ds41_engram_hot_cache.hpp include/ds41_block_verify.hpp include/ds41_nvme_offload_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_spec_memory_host.cpp -o $@

$(BUILD)/test_z2b_mxfp8_host: tests/test_z2b_mxfp8_host.cpp include/ds41_z2b_mxfp8.hpp include/ds41_z2b_mxfp8_cuda.cuh include/ds41_z2b_runtime_bridge.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_z2b_mxfp8_host.cpp -o $@

$(BUILD)/test_prefill_pingpong_host: tests/test_prefill_pingpong_host.cpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefill_pingpong_host.cpp -o $@

$(BUILD)/test_fp4_e2m1_midpoints_host: tests/test_fp4_e2m1_midpoints_host.cpp $(BUILD)/host/src/cpu_ref_layer.o include/ds41_fp4_e2m1.hpp include/ds41_cpu_ref.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_fp4_e2m1_midpoints_host.cpp $(BUILD)/host/src/cpu_ref_layer.o -o $@

$(BUILD)/test_c1_dinkelbach_host: tests/test_c1_dinkelbach_host.cpp include/ds41_c1_dinkelbach.hpp include/ds41_c1_decode.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c1_dinkelbach_host.cpp -o $@

$(BUILD)/test_c1_tree_cost_v2_host: tests/test_c1_tree_cost_v2_host.cpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_routing_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_decode.hpp include/ds41_tp3_cost_scale.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c1_tree_cost_v2_host.cpp -o $@
test-host: $(BUILD)/test_c1_tree_cost_v2_host

$(BUILD)/test_prompt_lookup_host: tests/test_prompt_lookup_host.cpp include/ds41_prompt_lookup.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prompt_lookup_host.cpp -o $@
test-host: $(BUILD)/test_prompt_lookup_host
$(BUILD)/test_edit_copy_host: tests/test_edit_copy_host.cpp tests/edit_copy_toy.hpp src/engine/14_c_api.cuh include/ds41_edit_copy.hpp include/ds41_kv_layout.hpp include/ds41_fast.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_edit_copy_host.cpp -o $@
test-host: $(BUILD)/test_edit_copy_host

$(BUILD)/test_editcopy_multisplit_dp_host: tests/test_editcopy_multisplit_dp_host.cpp tests/edit_copy_toy.hpp include/ds41_edit_copy_multisplit.hpp include/ds41_edit_copy.hpp include/ds41_profiled_budget.hpp include/ds41_kv_layout.hpp include/ds41_fast.h src/engine/12_step_tp4.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_editcopy_multisplit_dp_host.cpp -o $@
test-host: $(BUILD)/test_editcopy_multisplit_dp_host

$(BUILD)/test_c1_union_tree_host: tests/test_c1_union_tree_host.cpp tests/edit_copy_toy.hpp include/ds41_c1_union_tree.hpp include/ds41_copy_compete.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_edit_copy_multisplit.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_fork_wire.hpp include/ds41_kv_layout.hpp include/ds41_sampler.hpp src/engine/12_step_tp4.cuh src/engine/10_step_common.cuh src/engine/06_cluster_mesh.cuh src/runtime/21_kv_pool.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c1_union_tree_host.cpp -o $@
test-host: $(BUILD)/test_c1_union_tree_host

$(BUILD)/test_staged_swa_long_copy_host: tests/test_staged_swa_long_copy_host.cpp tests/edit_copy_toy.hpp include/ds41_staged_swa.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_decode_graph.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_staged_swa_long_copy_host.cpp -o $@
test-host: $(BUILD)/test_staged_swa_long_copy_host

$(BUILD)/test_cold_prefill_bundle_host: tests/test_cold_prefill_bundle_host.cpp include/ds41_cold_prefill_opt.hpp include/ds41_csa2_cert_tracker.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cold_prefill_bundle_host.cpp -o $@
test-host: $(BUILD)/test_cold_prefill_bundle_host

$(BUILD)/test_wide_verify_host: tests/test_wide_verify_host.cpp tests/edit_copy_toy.hpp include/ds41_wide_verify.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_ctrl_fastpath.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_wide_verify_host.cpp -o $@
test-host: $(BUILD)/test_wide_verify_host

$(BUILD)/test_wide_verify_gpu: tests/test_wide_verify_gpu.cu include/ds41_wide_verify.hpp include/ds41_wide_verify_cuda.cuh include/ds41_numeric_guard.hpp include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

.PHONY: test-wide-verify-gpu
test-wide-verify-gpu: $(BUILD)/test_wide_verify_gpu
	./$(BUILD)/test_wide_verify_gpu

$(BUILD)/test_copy_compete_host: tests/test_copy_compete_host.cpp tests/edit_copy_toy.hpp include/ds41_copy_compete.hpp include/ds41_edit_copy.hpp include/ds41_staged_swa.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_prompt_lookup.hpp include/ds41_spec.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_copy_compete_host.cpp -o $@
test-host: $(BUILD)/test_copy_compete_host

$(BUILD)/test_plan_before_draft_host: tests/test_plan_before_draft_host.cpp include/ds41_plan_before_draft.hpp include/ds41_dspark_tile.hpp include/ds41_profiled_budget.hpp include/ds41_predraft_compact.hpp include/ds41_conc_unify.hpp include/ds41_edit_copy.hpp include/ds41_staged_swa.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_plan_before_draft_host.cpp -o $@
test-host: $(BUILD)/test_plan_before_draft_host

# The lines of the step that give several chats copied drafts, one file each.
COPY_STEP_GEN := $(BUILD)/gen/copy_step
$(COPY_STEP_GEN)/read.inc: src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --each src/engine/12_step_tp4.cuh $(@D) \
		slot 'struct SpecDecodeSlot {' \
		chats 'const bool edit_copy_chats_step =' \
		may 'sds.offer_copy =' \
		rule 'const bool lookup_step =' \
		lookup 'if (!pld_c1_attempted && !sds.used_copy_draft &&' \
		offer 'if (sds.offer_copy && ' \
		plan 'const auto plan_rows =' \
		probe 'if (is_tp2_probe(dec_slots[i])) pruned_ks[i] =' \
		cut 'if (dec_slots[i].k_slot > 0 &&' \
		dead 'if (tp2_gov_step && engine->tp2_dynamic_k.dead_rows_cfg().enabled &&' \
		split 'sds.k_neural =' \
		tail 'for (size_t sds_idx = 0; sds_idx < dec_slots.size(); ++sds_idx) {\nauto& sds = dec_slots[sds_idx];\nif (sds.used_copy_draft || sds.neural_idx < 0 || sds.k_neural < 1) continue;' \
		live 'const int32_t slot_live        =' \
		accept 'if (is_fork_slot0 && used_fork_exact_fp64) {\naccepted_primary = fork_vr.accepted_primary;' \
		commit 'for (int j = 0; j < stream_count; ++j) {' \
		trace 'q.neural   =' \
		guard 'if (!ds41::numeric_guard::all_in_vocab(v_tokens.data(), total_verify_rows, ds41::kVocabSize)) {'
	python3 -B tests/extract_methods.py --each src/engine/14_c_api.cuh $(@D) read 'eng->copy_draft_max_chats ='

COPY_STEP_DEPS := tests/test_copy_step_host.cpp tests/edit_copy_toy.hpp $(COPY_STEP_GEN)/read.inc include/ds41_edit_copy.hpp include/ds41_edit_copy_multisplit.hpp include/ds41_staged_swa.hpp include/ds41_prompt_lookup.hpp include/ds41_profiled_budget.hpp include/ds41_dspark_adapt_blk.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_request_spec_state.hpp include/ds41_spec.hpp include/ds41_spec_memory.hpp include/ds41_spec_trace.hpp include/ds41_stochastic_sam.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_knapsack_k.hpp include/ds41_kv_layout.hpp include/ds41_corpus_suffix.hpp include/ds41_draft_end.hpp include/ds41_tp2_cold_shield.hpp include/ds41_block_verify.hpp include/ds41_numeric_guard.hpp include/ds41_fast.h
$(BUILD)/test_copy_step_host: $(COPY_STEP_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(COPY_STEP_GEN) $< -o $@
test-host: $(BUILD)/test_copy_step_host

$(BUILD)/test_draft_end_host: tests/test_draft_end_host.cpp src/engine/12_step_tp4.cuh include/ds41_draft_end.hpp include/ds41_tp2_cold_shield.hpp include/ds41_profiled_budget.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_draft_end_host.cpp -o $@
test-host: $(BUILD)/test_draft_end_host

$(BUILD)/test_spec_trace_host: tests/test_spec_trace_host.cpp include/ds41_spec_trace.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_spec_trace_host.cpp -o $@
test-host: $(BUILD)/test_spec_trace_host

$(BUILD)/test_c1_adaptive_depth_host: tests/test_c1_adaptive_depth_host.cpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_opt_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_decode.hpp include/ds41_tp3_cost_scale.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_block_verify.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c1_adaptive_depth_host.cpp -o $@
test-host: $(BUILD)/test_c1_adaptive_depth_host

$(BUILD)/test_stochastic_sam_host: tests/test_stochastic_sam_host.cpp include/ds41_stochastic_sam.hpp include/ds41_block_verify.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_stochastic_sam_host.cpp -o $@

$(BUILD)/test_cdfp16_rs_host: tests/test_cdfp16_rs_host.cpp include/ds41_cdfp16_rs.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cdfp16_rs_host.cpp -o $@

$(BUILD)/test_tage_ras_host: tests/test_tage_ras_host.cpp include/ds41_tage_ras.hpp include/ds41_stochastic_sam.hpp include/ds41_block_verify.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_tage_ras_host.cpp -o $@

$(BUILD)/test_hfd_fastweights_host: tests/test_hfd_fastweights_host.cpp include/ds41_hfd_fastweights.hpp include/ds41_block_verify.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_hfd_fastweights_host.cpp -o $@

$(BUILD)/test_cqsp64_enc_host: tests/test_cqsp64_enc_host.cpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cqsp64_enc_host.cpp -o $@

$(BUILD)/test_cdfp16_roce_wire_host: tests/test_cdfp16_roce_wire_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_cdfp16_rs.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_cdfp16_roce_wire_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_ot_fork_and_smdp_host: tests/test_ot_fork_and_smdp_host.cpp include/ds41_ot_fork_exact.hpp include/ds41_smdp_rls_control.hpp include/ds41_spec_fork_exact.hpp include/ds41_block_verify.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ot_fork_and_smdp_host.cpp -o $@

$(BUILD)/test_pb_cert_bv_host: tests/test_pb_cert_bv_host.cpp include/ds41_pb_cert_bv.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_pb_cert_bv_host.cpp -o $@

$(BUILD)/test_lossless_invariants_host: tests/test_lossless_invariants_host.cpp include/ds41_gumbel_top8_switch.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_startup_agree.hpp include/ds41_prefill_discard_stride.cuh include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_lossless_invariants_host.cpp -o $@

$(BUILD)/test_wormhole_roce_host: tests/test_wormhole_roce_host.cpp include/ds41_wormhole_roce.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_wormhole_roce_host.cpp -o $@

$(BUILD)/test_wide_csr_wormhole_host: tests/test_wide_csr_wormhole_host.cpp include/ds41_wide_csr.cuh include/ds41_wormhole_roce.hpp include/ds41_gpu_direct_ring.hpp include/ds41_mhc_behind_ar.hpp include/ds41_router_guard.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_wide_csr_wormhole_host.cpp -o $@

$(BUILD)/test_cyclic4_ced_host: tests/test_cyclic4_ced_host.cpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefill_superbatch.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cyclic4_ced_host.cpp -o $@

$(BUILD)/test_causal_refiner_host: tests/test_causal_refiner_host.cpp include/ds41_causal_refiner.cuh include/ds41_pack.h include/ds41_block_verify.hpp include/ds41_c1_dinkelbach.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_causal_refiner_host.cpp -o $@

$(BUILD)/test_straggler_sync_host: tests/test_straggler_sync_host.cpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_straggler_sync_host.cpp -o $@

$(BUILD)/test_profiled_budget_host: tests/test_profiled_budget_host.cpp include/ds41_profiled_budget.hpp include/ds41_tp3_cost_scale.hpp include/ds41_decode_m192_fast.hpp include/ds41_conc_unify.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_w2_direct_mr_host: tests/test_w2_direct_mr_host.cpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_w2_direct_mr_host.cpp -o $@

$(BUILD)/test_wave1_clairvoyant_host: tests/test_wave1_clairvoyant_host.cpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_spec_fork_exact.hpp include/ds41_spec.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_wave1_clairvoyant_host.cpp -o $@

$(BUILD)/test_lpt_moe_host: tests/test_lpt_moe_host.cpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_decode_m32_fast.hpp include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_lpt_moe_host.cpp -o $@

$(BUILD)/test_csa2_indexer_host: tests/test_csa2_indexer_host.cpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_csa2_indexer_host.cpp -o $@

$(BUILD)/test_asym_bayes_host: tests/test_asym_bayes_host.cpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_startup_agree.hpp include/ds41_spec.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_asym_bayes_host.cpp -o $@

$(BUILD)/test_tma_policy_host: tests/test_tma_policy_host.cpp include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_tma_policy_host.cpp -o $@

$(BUILD)/test_direct_mr_cdfp16_host: tests/test_direct_mr_cdfp16_host.cpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_cdfp16_rs.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_direct_mr_cdfp16_host.cpp -o $@

$(BUILD)/test_decode_latency_host: tests/test_decode_latency_host.cpp include/ds41_engram_draft_prefetch.hpp include/ds41_ctrl_fastpath.hpp include/ds41_gpu_direct_ring.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_decode_latency_host.cpp -o $@

$(BUILD)/test_f2_tree_host: tests/test_f2_tree_host.cpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_startup_agree.hpp include/ds41_spec.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_f2_tree_host.cpp -o $@

$(BUILD)/test_ced_tail_layers_host: tests/test_ced_tail_layers_host.cpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_sharded_reads.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ced_tail_layers_host.cpp -o $@

$(BUILD)/test_multiuser_host: tests/test_multiuser_host.cpp include/ds41_spec.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_multiuser_host.cpp -o $@

$(BUILD)/test_attn_swa_host: tests/test_attn_swa_host.cpp include/ds41_decode_attn_swa.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_attn_swa_host.cpp -o $@

$(BUILD)/test_binv_roush_host: tests/test_binv_roush_host.cpp include/ds41_decode_fused.cuh include/ds41_decode_m32_fast.hpp include/ds41_pdl_fused_epilogue.cuh src/engine/06_cluster_mesh.cuh src/engine/14_c_api.cuh include/ds41_decode_evict_first.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_wormhole_roce.hpp include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_binv_roush_host.cpp -o $@

$(BUILD)/test_mhc_host: tests/test_mhc_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_mhc_host.cpp -o $@

$(BUILD)/test_mhc_side_stream_host: tests/test_mhc_side_stream_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_mhc_side_stream_host.cpp -o $@

$(BUILD)/test_c1_tap_lpt_host: tests/test_c1_tap_lpt_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_decode_moe_lpt.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c1_tap_lpt_host.cpp -o $@

test-host: $(BUILD)/test_c1_tap_lpt_host

$(BUILD)/test_mhc_sharded_host: tests/test_mhc_sharded_host.cpp include/ds41_mhc_sharded.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_moe_w2_geom.hpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_mhc_sharded_host.cpp -o $@

$(BUILD)/test_oddm_host: tests/test_oddm_host.cpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_oddm_host.cpp -o $@

$(BUILD)/test_cert_head_host: tests/test_cert_head_host.cpp include/ds41_cert_head_tc.hpp include/ds41_pb_cert_bv.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cert_head_host.cpp -o $@

$(BUILD)/test_dspark_body_host: tests/test_dspark_body_host.cpp include/ds41_dspark_fast_body.cuh include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_dspark_body_host.cpp -o $@

$(BUILD)/test_direct_mr_lpt_host: tests/test_direct_mr_lpt_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_gpu_direct_ring.hpp include/ds41_wormhole_roce.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_direct_mr_lpt_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_ced_engram_hybrid_host: tests/test_ced_engram_hybrid_host.cpp include/ds41_ced_w2_slotbuf.cuh include/ds41_engram_hot_cache.hpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_ced_engram_hybrid_host.cpp -o $@

$(BUILD)/test_sparse_ot_fork_host: tests/test_sparse_ot_fork_host.cpp include/ds41_ot_fork_exact.hpp include/ds41_spec_fork_exact.hpp include/ds41_block_verify.hpp include/ds41_stochastic_sam.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_sparse_ot_fork_host.cpp -o $@

$(BUILD)/test_graph_snap_host: tests/test_graph_snap_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_graph_snap_host.cpp -o $@

$(BUILD)/test_pbcert_reqstate_host: tests/test_pbcert_reqstate_host.cpp include/ds41_pb_cert_bv.hpp include/ds41_request_spec_state.hpp include/ds41_stochastic_sam.hpp include/ds41_block_verify.hpp include/ds41_ot_fork_exact.hpp include/ds41_spec_fork_exact.hpp include/ds41_tage_ras.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_pbcert_reqstate_host.cpp -o $@

$(BUILD)/test_propcal_qmix_host: tests/test_propcal_qmix_host.cpp include/ds41_propcal.hpp include/ds41_stochastic_sam.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_propcal_qmix_host.cpp -o $@

$(BUILD)/test_moe_tma_policy_host: tests/test_moe_tma_policy_host.cpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_moe_tma_policy_host.cpp -o $@

$(BUILD)/test_cqsp64_policy_host: tests/test_cqsp64_policy_host.cpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_prefill_tma.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cqsp64_policy_host.cpp -o $@

$(BUILD)/test_res16_adapter_host: tests/test_res16_adapter_host.cpp include/ds41_res16_adapter.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_res16_adapter_host.cpp -o $@

$(BUILD)/gen/engram_compact_mesh.inc: src/engine/06_cluster_mesh.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(BUILD)/gen
	python3 -B tests/extract_methods.py src/engine/06_cluster_mesh.cuh $@ 'bool can_compact_engram_roce(' 'bool can_async_prefill_engram_roce(' 'bool hypercube_allgather_compact_268b('

$(BUILD)/gen/nvme_fault_vote.inc: src/engine/10_step_common.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(BUILD)/gen
	python3 -B tests/extract_methods.py src/engine/10_step_common.cuh $@ 'inline bool nvme_offload_fault_vote_locked('

$(BUILD)/gen/engram_bg_roce_state.inc: src/engine/07_engram_store.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(BUILD)/gen
	python3 -B tests/extract_methods.py src/engine/07_engram_store.cuh $@ 'bool has_bg_roce_pending_or_incomplete(' 'bool wait_bg_roce_done(' 'void arm_async_prefill_roce_locked(' 'void record_bg_roce_exit_locked(' 'bool bg_roce_pending_locked('

CED_ENGRAM_HOST_DEPS := tests/test_ced_engram_host.cpp $(BUILD)/gen/prefill_ctrl_async.inc $(BUILD)/gen/engram_compact_mesh.inc $(BUILD)/gen/engram_bg_roce_state.inc $(BUILD)/gen/nvme_fault_vote.inc include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_engram_hot_cache.hpp include/ds41_engram_p32k_double_buf.hpp include/ds41_engram_uring.hpp include/ds41_engram_stall_log.hpp include/ds41_config.h

$(BUILD)/test_ced_engram_host: $(CED_ENGRAM_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread tests/test_ced_engram_host.cpp -o $@

$(BUILD)/test_c16_cliff_host: tests/test_c16_cliff_host.cpp include/ds41_pdl_fused_epilogue.cuh include/ds41_decode_fused.cuh include/ds41_decode_evict_first.hpp include/ds41_z2b_runtime_bridge.cuh include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_c1_dinkelbach.hpp include/ds41_decode_graph.hpp include/ds41_profiled_budget.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_c16_cliff_host.cpp -o $@

$(BUILD)/test_dspark_diet_host: tests/test_dspark_diet_host.cpp include/ds41_dspark_diet.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_dspark_diet_host.cpp -o $@

$(BUILD)/test_dspark_m3_pdl_host: tests/test_dspark_m3_pdl_host.cpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_dspark_m3_pdl_host.cpp -o $@

$(BUILD)/test_mode4_w2_agb_host: tests/test_mode4_w2_agb_host.cpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_mode4_w2_agb_host.cpp -o $@

PREFILL_DENSE_PERSIST_HDRS := include/ds41_prefill_dense_persist.cuh include/ds41_prefill_dense_persist.hpp include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_pack.h include/ds41_config.h
$(BUILD)/test_prefill_dense_persist_host: tests/test_prefill_dense_persist_host.cpp $(PREFILL_DENSE_PERSIST_HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_prefill_dense_persist_host

$(BUILD)/test_prefill_mhc_host: tests/test_prefill_mhc_host.cpp include/ds41_prefill_mhc_direct_ag.cuh include/ds41_router_guard.cuh include/ds41_scratch_arena.hpp include/ds41_longctx_decode.hpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefill_mhc_host.cpp -o $@

$(BUILD)/test_l2pf_router_host: tests/test_l2pf_router_host.cpp include/ds41_router_l2_prefetch.hpp include/ds41_cert_head_tc.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_l2pf_router_host.cpp -o $@

$(BUILD)/test_pf4k_odd_host: tests/test_pf4k_odd_host.cpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_engram_hot_cache.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_pf4k_odd_host.cpp -o $@

$(BUILD)/test_tree_trc2_r16b_host: tests/test_tree_trc2_r16b_host.cpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_res16_adapter.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_tree_trc2_r16b_host.cpp -o $@

$(BUILD)/test_toprace_wpr2_host: tests/test_toprace_wpr2_host.cpp include/ds41_hybrid_toprace.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_startup_agree.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_toprace_wpr2_host.cpp -o $@

$(BUILD)/test_w2_prefill_host: tests/test_w2_prefill_host.cpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_w2_prefill_host.cpp -o $@

$(BUILD)/test_flashoverlap_w2_decoupled_host: tests/test_flashoverlap_w2_decoupled_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_flashoverlap_w2_decoupled_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_ced_tail_host: tests/test_ced_tail_host.cpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_mhc_behind_ar.hpp include/ds41_ced_w2_tiled.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ced_tail_host.cpp -o $@

$(BUILD)/test_prefill_opt_host: tests/test_prefill_opt_host.cpp include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_prefill_mhc_direct_ag.cuh include/ds41_prefill_cyclic4_ced.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_prefill_opt_host.cpp -o $@

$(BUILD)/test_oco_sam_hfd_host: tests/test_oco_sam_hfd_host.cpp include/ds41_oco_sam_hfd.hpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_hfd_fastweights.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_oco_sam_hfd_host.cpp -o $@

$(BUILD)/test_w1w3_engram_host: tests/test_w1w3_engram_host.cpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp include/ds41_engram_dedup.hpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_w1w3_engram_host.cpp -o $@

$(BUILD)/test_engram_sp_dedup_host: tests/test_engram_sp_dedup_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_engram_dedup.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_engram_sp_dedup_host.cpp -o $@
test-host: $(BUILD)/test_engram_sp_dedup_host

$(BUILD)/test_trc2_microcal_host: tests/test_trc2_microcal_host.cpp include/ds41_top16_bayes_weights.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_oco_sam_hfd.hpp include/ds41_request_spec_state.hpp include/ds41_res16_adapter.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_trc2_microcal_host.cpp -o $@

$(BUILD)/test_moe_tetris_host: tests/test_moe_tetris_host.cpp include/ds41_moe_tetris.hpp include/ds41_spec.hpp include/ds41_smdp_rls_control.hpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_moe_tetris_host.cpp -o $@

$(BUILD)/test_decode_z2b_moe_host: tests/test_decode_z2b_moe_host.cpp include/ds41_cert_head_tc.hpp \
    include/ds41_router_l2_prefetch.hpp include/ds41_decode_moe_opt.cuh \
    include/ds41_z2b_runtime_bridge.cuh include/ds41_z2b_mxfp8.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_predraft_ctrl_host: tests/test_predraft_ctrl_host.cpp include/ds41_predraft_compact.hpp include/ds41_dspark_tile.hpp include/ds41_ctrl_fastpath.hpp include/ds41_dspark_svd_head.cuh include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_predraft_ctrl_host.cpp -o $@

$(BUILD)/test_dspark_adapt_blk_host: tests/test_dspark_adapt_blk_host.cpp tests/dspark_accept_replay.inc include/ds41_dspark_adapt_blk.hpp include/ds41_dspark_tile.hpp include/ds41_plan_before_draft.hpp include/ds41_conc_unify.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_prompt_lookup.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_ytree_cont_host: tests/test_ytree_cont_host.cpp include/ds41_ytree_cont.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_ytree_cont_host.cpp -o $@

$(BUILD)/test_corpus_suffix_host: tests/test_corpus_suffix_host.cpp include/ds41_corpus_suffix.hpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_res16_adapter.hpp include/ds41_stochastic_sam.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_corpus_suffix_host.cpp -o $@

$(BUILD)/test_longctx_renewal_tree_host: tests/test_longctx_renewal_tree_host.cpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_gpu_direct_ring.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_ytree_cont.hpp include/ds41_corpus_suffix.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_parallel_rsag_host: tests/test_parallel_rsag_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_parallel_rsag_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_joint_survival_host: tests/test_joint_survival_host.cpp include/ds41_joint_survival.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_top16_bayes_weights.hpp include/ds41_ytree_cont.hpp include/ds41_request_spec_state.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_split_overlap_qgrp_host: tests/test_split_overlap_qgrp_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_wormhole_roce.hpp include/ds41_request_spec_state.hpp include/ds41_gumbel_top8_switch.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_pdl_moe_redasync_host: tests/test_pdl_moe_redasync_host.cpp include/ds41_config.h include/ds41_c1_decode.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_startup_agree.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_rescue_zerounpack_host: tests/test_rescue_zerounpack_host.cpp \
    include/ds41_decode_graph.hpp \
    include/ds41_ytree_cont.hpp include/ds41_oco_sam_hfd.hpp \
    include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_cdfp16_plan.hpp \
    include/ds41_prefill_pingpong.hpp include/ds41_prefill_mhc_direct_ag.cuh \
    include/ds41_prefill_moe_tma.cuh include/ds41_prefill_w1w3_tiled.cuh \
    include/ds41_gpu_direct_ring.hpp include/ds41_engram_dedup.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prefill_work_split_host: tests/test_prefill_work_split_host.cpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp \
    include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_predraft_compact.hpp \
    include/ds41_block_verify.hpp include/ds41_router_l2_prefetch.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

CSA2_GROUPS_HOST_DEPS := tests/test_csa2_groups_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_decode_attn_swa.hpp include/ds41_c1_decode.hpp include/ds41_longctx_decode.hpp include/ds41_kv_layout.hpp include/ds41_config.h
$(BUILD)/test_csa2_groups_host: $(CSA2_GROUPS_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
test-host: $(BUILD)/test_csa2_groups_host

PROP_IDX_CTA_HOST_DEPS := tests/test_prop_idx_cta_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_decode_attn_swa.hpp include/ds41_c1_decode.hpp include/ds41_longctx_decode.hpp include/ds41_kv_layout.hpp include/ds41_config.h
$(BUILD)/test_prop_idx_cta_host: $(PROP_IDX_CTA_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@
test-host: $(BUILD)/test_prop_idx_cta_host

$(BUILD)/test_c4c16_draft_graph_host: tests/test_c4c16_draft_graph_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_predraft_compact.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_dsbody_host: tests/test_dsbody_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_dsbody_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_packed_only_kv_host: tests/test_packed_only_kv_host.cpp include/ds41_kv_layout.hpp include/ds41_config.h include/ds41_engram_prewarm.hpp include/ds41_fp4_e2m1.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_b2_adapter_host: tests/test_b2_adapter_host.cpp tests/b2_adapter_reference.py include/ds41_dspark_b2_adapter.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_spec.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_b2_spec_cal_host: tests/test_b2_spec_cal_host.cpp include/ds41_spec_tree_budget.hpp include/ds41_dspark_b2_adapter.hpp include/ds41_c1_dinkelbach.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_request_spec_state.hpp include/ds41_res16_adapter.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_dual_mb_w2_host: tests/test_dual_mb_w2_host.cpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_longctx_shared_idx_host: tests/test_longctx_shared_idx_host.cpp include/ds41_longctx_decode.hpp include/ds41_kv_layout.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_idx_split_host: tests/test_idx_split_host.cpp include/ds41_decode_graph.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_longctx_radix_host: tests/test_longctx_radix_host.cpp include/ds41_longctx_radix_cand.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_c1_decode_host: tests/test_c1_decode_host.cpp include/ds41_c1_decode.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_moe_tetris.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prefill_overlap_host: tests/test_prefill_overlap_host.cpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_moe_tma.cuh include/ds41_ced_w2_tiled.cuh include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_c1_ttft_nonmoe_host: tests/test_c1_ttft_nonmoe_host.cpp include/ds41_prefill_cdfp16_gate.hpp include/ds41_c1_decode.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prefill_xray_host: tests/test_prefill_xray_host.cpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_c1_ttft_host: tests/test_c1_ttft_host.cpp include/ds41_decode_stage_telemetry.hpp include/ds41_c1_decode.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

P37B_HEADERS := include/ds41_prefill_compact_queues.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp include/ds41_ced_w2_tiled.cuh include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_cdfp16_rs.hpp

$(BUILD)/test_prefill_17k_host: tests/test_prefill_17k_host.cpp $(P37B_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_dense_dspark_host: tests/test_dense_dspark_host.cpp include/ds41_dspark_packed_head.hpp include/ds41_z2b_mxfp8.cuh include/ds41_z2b_mxfp8.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

$(BUILD)/test_decode_ar_wo_host: tests/test_decode_ar_wo_host.cpp include/ds41_decode_ar_overlap.hpp include/ds41_decode_stage_telemetry.hpp include/ds41_gpu_direct_ring.hpp include/ds41_mhc_behind_ar.hpp include/ds41_sharded_reads.cuh include/ds41_dspark_fast_body.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_prewarm_select_host: tests/test_prewarm_select_host.cpp include/ds41_gpu_direct_ring.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_prefill_pingpong.hpp include/ds41_sharded_reads.cuh include/ds41_z2b_runtime_bridge.cuh include/ds41_z2b_mxfp8.hpp include/ds41_config.h include/ds41_pack.h include/ds41_prefill_w2_reuse_policy.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

P41C_HEADERS := include/ds41_dspark_diet.hpp include/ds41_dspark_fast_body.cuh include/ds41_kv_layout.hpp include/ds41_config.h include/ds41_sampler.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_predraft_compact.hpp

$(BUILD)/test_engram_exact_host: tests/test_engram_exact_host.cpp include/ds41_engram_hash_exact.hpp include/ds41_engram_prewarm.hpp include/ds41_startup_agree.hpp $(P41C_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_pbc_expert_tree_host: tests/test_pbc_expert_tree_host.cpp $(BUILD)/host/src/cpu_ref_layer.o include/ds41_inline_w2_scales.hpp include/ds41_cpu_ref.hpp include/ds41_c1_decode.hpp include/ds41_c1_dinkelbach.hpp include/ds41_cert_head_tc.hpp include/ds41_pb_cert_bv.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/host/src/cpu_ref_layer.o -o $@

$(BUILD)/test_iso_c64_host: tests/test_iso_c64_host.cpp include/ds41_engram_hash_exact.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_sched.hpp include/ds41_kv_grow.hpp include/ds41_kv_vmm.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

P42E_HEADERS := $(P37B_HEADERS) include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h include/ds41_pack.h

$(BUILD)/test_prefill_launchers_host: tests/test_prefill_launchers_host.cpp $(P42E_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_prefill_launchers_host

$(BUILD)/test_paired_32k_w1w3_host: tests/test_paired_32k_w1w3_host.cpp include/ds41_prefill_w1w3_pipe.cuh include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_paired_32k_w1w3_host

$(BUILD)/test_w1w3_pipe_sched_host: tests/test_w1w3_pipe_sched_host.cpp include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_w1w3_pipe_sched_host

$(BUILD)/test_p2_tail_absorb_host: tests/test_p2_tail_absorb_host.cpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_group.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_prefill_pair_run.hpp include/ds41_engram_p32k_double_buf.hpp include/ds41_sched.hpp include/ds41_startup_agree.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_p2_tail_absorb_host

$(BUILD)/test_w2_quarters_host: tests/test_w2_quarters_host.cpp tests/w2_group_reference.hpp include/ds41_prefill_w2_group.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_w2_quarters_host

$(BUILD)/test_prefill_router_schedule_host: tests/test_prefill_router_schedule_host.cpp include/ds41_prefill_router_schedule.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_prefill_router_schedule_host

$(BUILD)/test_dspark_indexed_seed_host: tests/test_dspark_indexed_seed_host.cpp include/ds41_config.h include/ds41_packed_sp_gather.hpp src/runtime/30_dspark_window.cuh src/runtime/32_dspark_draft.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_dspark_indexed_seed_host

$(BUILD)/test_engram_p32k_double_buf_host: tests/test_engram_p32k_double_buf_host.cpp include/ds41_engram_p32k_double_buf.hpp include/ds41_engram_hot_cache.hpp include/ds41_tp1_layer_major.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

test-host: $(BUILD)/test_engram_p32k_double_buf_host

$(BUILD)/test_ced_w2_host: tests/test_ced_w2_host.cpp include/ds41_ced_w2_tiled.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefill_superbatch.cuh include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_ced_w2_host

$(BUILD)/test_prefill_18k_host: tests/test_prefill_18k_host.cpp $(P37B_HEADERS) include/ds41_prefill_csr_scan_ab.cuh include/ds41_prefill_moe_tma.cuh include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_resw2_host: tests/test_resw2_host.cpp include/ds41_prefill_w2_resw2.cuh include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_resw2_host

$(BUILD)/test_shortlist_cdfp16_host: tests/test_shortlist_cdfp16_host.cpp include/ds41_gumbel_top8_switch.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_cdfp16_rs.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_shortlist_cdfp16_host
test-host: $(BUILD)/test_prefill_18k_host
# Check the actual KV search predicates, startup digest and adjacent fields without CUDA.
$(BUILD)/gen/kv_search_agree.inc: src/runtime/22_init_lifecycle.cuh include/ds41_kv_search.cuh include/ds41_tp4_runtime.hpp
	@mkdir -p $(@D)
	sed -n '/^    int .* csa2_cert_max_pages_ /,/^    float\* .* d_tp4_idx_local_val_ /p' include/ds41_tp4_runtime.hpp > $(@D)/kv_search_layout.inc
	sed -n '/^inline constexpr bool is_index_source_layer(/,/^}/p' include/ds41_tp4_runtime.hpp > $(@D)/kv_search_front.inc
	sed -n '/^inline bool front_ok(/,/^}/p' include/ds41_kv_search.cuh >> $(@D)/kv_search_front.inc
	sed -n '/^    if (kv_search_mode_) {$$/,/^    }$$/p' $< > $@

$(BUILD)/test_dense_gemv_host: tests/test_dense_gemv_host.cpp $(BUILD)/gen/kv_search_agree.inc include/ds41_longctx_decode.hpp include/ds41_longctx_radix_cand.hpp include/ds41_kv_layout.hpp include/ds41_decode_fused.cuh include/ds41_decode_evict_first.hpp include/ds41_sharded_reads.cuh include/ds41_config.h include/ds41_decode_stage_telemetry.hpp include/ds41_pack.h include/ds41_wormhole_roce.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

test-host: $(BUILD)/test_dense_gemv_host
$(BUILD)/test_dspark_lmhead_host: tests/test_dspark_lmhead_host.cpp include/ds41_dspark_packed_head.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_dspark_lmhead_host
LMHEAD_G16_HEADERS := include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_conc_unify.hpp include/ds41_numeric_guard.hpp include/ds41_config.h include/ds41_cert_head_tc.hpp include/ds41_sampler.hpp
$(BUILD)/test_lmhead_g16_host: tests/test_lmhead_g16_host.cpp $(LMHEAD_G16_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_lmhead_g16_host
$(BUILD)/test_dspark_head_g16_host: tests/test_dspark_head_g16_host.cpp include/ds41_dspark_head_g16.hpp $(LMHEAD_G16_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_dspark_head_g16_host
DRAFT_VOCAB_HEADERS := include/ds41_draft_vocab.hpp include/ds41_draft_vocab_ids.hpp include/ds41_dspark_packed_head.hpp include/ds41_startup_agree.hpp include/ds41_z2b_runtime_bridge.cuh include/ds41_z2b_mxfp8.hpp $(LMHEAD_G16_HEADERS)
$(BUILD)/test_draft_vocab_host: tests/test_draft_vocab_host.cpp $(DRAFT_VOCAB_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_draft_vocab_host
$(BUILD)/test_l2pin_draftvocab_fix_host: tests/test_l2pin_draftvocab_fix_host.cpp include/ds41_prefill_w2_l2reuse_plan.hpp $(DRAFT_VOCAB_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_l2pin_draftvocab_fix_host
TOKEN_FILTER_HEADERS := include/ds41_sampler.hpp include/ds41_grammar_mask.hpp include/ds41_token_list.hpp include/ds41_numeric_guard.hpp include/ds41_tp_layout.hpp include/ds41_config.h
$(BUILD)/gen/decode_scratch.inc: src/engine/09_engine_state.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'struct DecodeHostScratch {'

TOKEN_FILTER_DEPS := tests/test_token_filter_host.cpp $(BUILD)/gen/decode_scratch.inc $(TOKEN_FILTER_HEADERS) include/ds41_predraft_compact.hpp
$(BUILD)/test_token_filter_host: $(TOKEN_FILTER_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

test-host: $(BUILD)/test_token_filter_host
TOKEN_LIST_DEPS := tests/test_token_list_host.cpp tests/token_list_model.hpp $(TOKEN_FILTER_HEADERS)
$(BUILD)/test_token_list_host: $(TOKEN_LIST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_token_list_host
# The engine and runtime functions that check the tokens of a pass, cut out of the CUDA unit, with a vocabulary of 608 tokens.
CHECKED_TOKENS_GEN := $(BUILD)/gen/checked_tokens
$(CHECKED_TOKENS_GEN)/checked_tokens_engine.inc: src/engine/12_step_tp4.cuh src/engine/01_request_state.cuh src/engine/06_cluster_mesh.cuh src/runtime/35_slot_state.cuh src/runtime/01_device_primitives.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@.tmp 'inline bool check_sampled_row(' 'inline bool draw_masked_locked(' 'inline const float* gather_logits_locked(' \
		'inline void log_redraw_test(' 'inline bool list_test_locked(' 'inline bool filter_test_locked(' 'inline bool redraw_test_locked(' 'inline bool check_tokens_locked(' 'inline void clear_checked_paths(' 'inline void add_checked_path(' \
		'inline bool check_first_token_locked('
	python3 -B tests/extract_methods.py src/engine/01_request_state.cuh $(@D)/checked_tokens_request.inc 'bool checks_tokens() const'
	python3 -B tests/extract_methods.py src/runtime/01_device_primitives.cuh $(@D)/checked_tokens_cuda.inc \
		'inline cudaError_t& ds41_tls_cublaslt_fatal(' 'inline cudaError_t ds41_consume_cublaslt_fatal(' 'inline bool check_cuda('
	python3 -B tests/extract_methods.py --launches src/runtime/35_slot_state.cuh $(@D)/runtime.tmp 'bool Ds41Tp4Runtime::stored_rows_ready(' \
		'bool Ds41Tp4Runtime::queue_stored_rows(' 'bool Ds41Tp4Runtime::run_stored_rows(' 'bool Ds41Tp4Runtime::sample_rows_masked(' \
		'bool Ds41Tp4Runtime::gather_row_logits(' 'bool Ds41Tp4Runtime::vote_all_ranks('
	python3 -B tests/extract_methods.py src/engine/06_cluster_mesh.cuh $(@D)/checked_tokens_mesh.inc 'bool vote_bool_all_ranks('
	sed 's/ds41::tp::vocab_range/small_range/g' $(@D)/runtime.tmp > $(@D)/checked_tokens_runtime.inc
	sed -e 's/ds41::kVocabSize/kVocabSize/g' -e 's/ds41::tp::vocab_range/small_range/g' $@.tmp > $@

CHECKED_TOKENS_DEPS := tests/test_checked_tokens_host.cpp tests/token_list_model.hpp $(CHECKED_TOKENS_GEN)/checked_tokens_engine.inc $(TOKEN_FILTER_HEADERS) include/ds41_numeric_guard.hpp include/ds41_sync_opt.hpp include/ds41_fast.h
$(BUILD)/test_checked_tokens_host: $(CHECKED_TOKENS_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread -I$(CHECKED_TOKENS_GEN) $< -o $@

test-host: $(BUILD)/test_checked_tokens_host

# Filtered speculative decoding unlock (forks, Y-tree, UnionTree, EditCopy, WPR-v2 under top_p/top_k/min_p)
FILTERED_SPEC_GEN := $(BUILD)/gen/filtered_spec
$(FILTERED_SPEC_GEN)/filtered_spec_engine.inc: src/engine/12_step_tp4.cuh src/engine/01_request_state.cuh src/runtime/35_slot_state.cuh src/runtime/01_device_primitives.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@.tmp 'inline bool check_sampled_row(' 'inline bool draw_masked_locked(' 'inline const float* gather_logits_locked(' \
		'inline ds41::SampleParams row_params(' 'inline void log_redraw_test(' 'inline bool list_test_locked(' 'inline bool filter_test_locked(' 'inline bool redraw_test_locked(' \
		'inline bool check_tokens_locked(' 'inline void clear_checked_paths(' 'inline void add_checked_path(' 'inline bool check_winning_fork_locked('
	python3 -B tests/extract_methods.py src/engine/01_request_state.cuh $(@D)/filtered_spec_request.inc 'bool checks_tokens() const'
	python3 -B tests/extract_methods.py src/runtime/01_device_primitives.cuh $(@D)/filtered_spec_cuda.inc \
		'inline cudaError_t& ds41_tls_cublaslt_fatal(' 'inline cudaError_t ds41_consume_cublaslt_fatal(' 'inline bool check_cuda('
	python3 -B tests/extract_methods.py --launches src/runtime/35_slot_state.cuh $(@D)/runtime.tmp 'bool Ds41Tp4Runtime::stored_rows_ready(' \
		'bool Ds41Tp4Runtime::queue_stored_rows(' 'bool Ds41Tp4Runtime::run_stored_rows(' 'bool Ds41Tp4Runtime::sample_rows_masked(' \
		'bool Ds41Tp4Runtime::gather_row_logits(' 'bool Ds41Tp4Runtime::vote_all_ranks('
	sed 's/ds41::tp::vocab_range/small_range/g' $(@D)/runtime.tmp > $(@D)/filtered_spec_runtime.inc
	sed -e 's/ds41::kVocabSize/kVocabSize/g' -e 's/ds41::kEosTokenId/kEos/g' -e 's/ds41::tp::vocab_range/small_range/g' $@.tmp > $@

FILTERED_SPEC_DEPS := tests/test_filtered_spec_unlock_host.cpp tests/token_list_model.hpp $(FILTERED_SPEC_GEN)/filtered_spec_engine.inc $(TOKEN_FILTER_HEADERS) include/ds41_numeric_guard.hpp include/ds41_fast.h include/ds41_gumbel_top8_switch.hpp include/ds41_hybrid_toprace.hpp include/ds41_tp2_cold_shield.hpp include/ds41_c1_adaptive_depth.hpp
$(BUILD)/test_filtered_spec_unlock_host: $(FILTERED_SPEC_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(FILTERED_SPEC_GEN) $< -o $@

test-host: $(BUILD)/test_filtered_spec_unlock_host
P41F_HEADERS := include/ds41_decode_attn_swa.hpp include/ds41_router_l2_prefetch.hpp include/ds41_decode_moe_lpt.cuh include/ds41_inline_w2_scales.hpp include/ds41_c1_decode.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h

$(BUILD)/test_attn_router_host: tests/test_attn_router_host.cpp $(P41F_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_attn_router_host
$(BUILD)/test_ring_wait_host: tests/test_ring_wait_host.cpp include/ds41_gpu_direct_ring.hpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_ring_wait_host
$(BUILD)/test_l2pf_windows_host: tests/test_l2pf_windows_host.cpp include/ds41_l2pf_windows.hpp include/ds41_dspark_wait_l2pf.hpp include/ds41_sharded_reads.cuh include/ds41_tp_policy.hpp include/ds41_early_work.hpp include/ds41_tp_layout.hpp include/ds41_router_l2_prefetch.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_l2pf_windows_host
$(BUILD)/test_page_kinds_host: tests/test_page_kinds_host.cpp include/ds41_page_kinds.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_page_kinds_host
$(BUILD)/test_m32_fast_host: tests/test_m32_fast_host.cpp include/ds41_decode_m32_fast.hpp include/ds41_c1_decode.hpp include/ds41_decode_fused.cuh include/ds41_decode_evict_first.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_sharded_reads.cuh include/ds41_config.h include/ds41_tp_layout.hpp src/runtime/25_attention.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_m32_fast_host
$(BUILD)/test_m192_fast_host: tests/test_m192_fast_host.cpp include/ds41_decode_m192_fast.hpp include/ds41_conc_unify.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_profiled_budget.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_m192_fast_host
$(BUILD)/test_decode_evict_first_host: tests/test_decode_evict_first_host.cpp include/ds41_decode_evict_first.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_decode_evict_first_host
$(BUILD)/test_b1_slab_engram_host: tests/test_b1_slab_engram_host.cpp include/ds41_decode_attn_swa.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_pinned_mlock.hpp include/ds41_config.h include/ds41_decode_graph.hpp include/ds41_tp2_cold_shield.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_b1_slab_engram_host
$(BUILD)/test_rdma_ro_host: tests/test_rdma_ro_host.cpp include/ds41_rdma_relaxed_ordering.hpp include/ds41_gpu_direct_ring.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_rdma_ro_host
$(BUILD)/test_force_prefill_fast_host: tests/test_force_prefill_fast_host.cpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_resume.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_csa2_cert_tracker.hpp include/ds41_config.h src/runtime/23_cqsp_comm.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_force_prefill_fast_host
$(BUILD)/test_early_publish_host: tests/test_early_publish_host.cpp include/ds41_early_publish.hpp include/ds41_fast.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_early_publish_host
$(BUILD)/test_down_line_host: tests/test_down_line_host.cpp include/ds41_down_line.hpp src/engine/14_c_api.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_down_line_host
$(BUILD)/test_small_switches_host: tests/test_small_switches_host.cpp include/ds41_small_switches.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_small_switches_host
$(BUILD)/test_first_token_host: tests/test_first_token_host.cpp include/ds41_first_token.hpp include/ds41_spec.hpp include/ds41_tp_policy.hpp src/engine/01_request_state.cuh src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_first_token_host

$(BUILD)/test_cached_ttft_fastpath_host: tests/test_cached_ttft_fastpath_host.cpp include/ds41_first_token.hpp include/ds41_prompt_lookup.hpp include/ds41_edit_copy.hpp include/ds41_spec.hpp include/ds41_config.h src/engine/01_request_state.cuh src/engine/14_c_api.cuh | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_cached_ttft_fastpath_host

PREFILL_SLICE_HOST_DEPS := \
	tests/test_prefill_slice_host.cpp \
	$(BUILD)/gen/next_chunk_host.inc \
	include/ds41_prefill_slice.hpp \
	include/ds41_config.h \
	include/ds41_prefill_pingpong.hpp \
	include/ds41_prefill_w2_direct_mr_plan.hpp \
	include/ds41_prefill_w2_l2reuse_plan.hpp \
	include/ds41_moe_w2_geom.hpp \
	include/ds41_prefill_w2_dual_mb_plan.hpp \
	include/ds41_prefill_w2_cdfp16_plan.hpp \
	include/ds41_cdfp16_rs.hpp \
	include/ds41_dspark_diet.hpp \
	include/ds41_fp4_e2m1.hpp \
	include/ds41_sched.hpp \
	include/ds41_kv_layout.hpp \
	include/ds41_c1_decode.hpp \
	include/ds41_startup_agree.hpp

# The look ahead of the scheduler, compiled against a stand-in for the engine.
$(BUILD)/gen/next_chunk_host.inc: src/engine/12_step_tp4.cuh
	@mkdir -p $(BUILD)/gen
	awk '/^    auto next_chunk = \[&\]\(\) -> psl::Chunk \{/ { on = 1 } on { print } on && /^    \};/ { exit }' $< > $@.tmp && grep -q 'plan_interleaved_prefill' $@.tmp && mv $@.tmp $@

$(BUILD)/test_prefill_slice_host: $(PREFILL_SLICE_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

test-host: $(BUILD)/test_prefill_slice_host

$(BUILD)/test_phase_stats_host: tests/test_phase_stats_host.cpp include/ds41_phase_stats.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

test-host: $(BUILD)/test_phase_stats_host

$(BUILD)/test_req_timing_table_host: tests/test_req_timing_table_host.cpp include/ds41_req_timing_table.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

test-host: $(BUILD)/test_req_timing_table_host

PREFILL_SRTF_HOST_DEPS := tests/test_prefill_srtf_host.cpp src/engine/12_step_tp4.cuh include/ds41_sched.hpp include/ds41_ultralong_isolation.hpp include/ds41_prefix_resume.hpp include/ds41_kv_layout.hpp include/ds41_prefill_slice.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_config.h

$(BUILD)/test_prefill_srtf_host: $(PREFILL_SRTF_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_prefill_srtf_host

ULTRALONG_ISOLATION_HOST_DEPS := tests/test_ultralong_isolation_host.cpp include/ds41_ultralong_isolation.hpp include/ds41_sched.hpp include/ds41_prefill_paired_32k.hpp include/ds41_kv_layout.hpp include/ds41_config.h

$(BUILD)/test_ultralong_isolation_host: $(ULTRALONG_ISOLATION_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_ultralong_isolation_host

STAGGERED_C4_HOST_DEPS := tests/test_staggered_c4_host.cpp $(filter include/%,$(PREFILL_SRTF_HOST_DEPS))

$(BUILD)/test_staggered_c4_host: $(STAGGERED_C4_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_staggered_c4_host

ENGRAM_QUEUE_LOOKAHEAD_HOST_DEPS := tests/test_engram_queue_lookahead_host.cpp include/ds41_engram_queue_lookahead.hpp include/ds41_sched.hpp include/ds41_kv_layout.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_config.h src/engine/12_step_tp4.cuh
$(BUILD)/test_engram_queue_lookahead_host: $(ENGRAM_QUEUE_LOOKAHEAD_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_engram_queue_lookahead_host

$(BUILD)/test_early_work_host: tests/test_early_work_host.cpp include/ds41_early_work.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_early_work_host
$(BUILD)/test_tree_budget_120_host: tests/test_tree_budget_120_host.cpp tests/trc2_trace_fixture.hpp include/ds41_c1_decode.hpp include/ds41_c1_dinkelbach.hpp tests/ytree_markov.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_res16_adapter.hpp include/ds41_ytree_cont.hpp include/ds41_top16_bayes_weights.hpp include/ds41_sampler.hpp include/ds41_block_verify.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_tree_budget_120_host
$(BUILD)/test_moe_cut_host: tests/test_moe_cut_host.cpp tests/trc2_trace_fixture.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_decode.hpp include/ds41_c1_dinkelbach.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_moe_tetris.hpp include/ds41_joint_survival.hpp include/ds41_res16_adapter.hpp include/ds41_ytree_cont.hpp include/ds41_top16_bayes_weights.hpp include/ds41_sampler.hpp include/ds41_block_verify.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_moe_cut_host

NUMERIC_GUARD_DEPS := tests/test_numeric_guard_host.cpp include/ds41_numeric_guard.hpp include/ds41_ot_fork_exact.hpp include/ds41_decode_stage_telemetry.hpp $(P41C_HEADERS)
$(BUILD)/test_numeric_guard_host: $(NUMERIC_GUARD_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_numeric_guard_host

WINNER_GUARD_DEPS := tests/test_winner_guard_host.cpp include/ds41_config.h include/ds41_numeric_guard.hpp include/ds41_tp_layout.hpp include/ds41_decode_stage_telemetry.hpp include/ds41_decode_graph.hpp include/ds41_mesh3.hpp include/ds41_gpu_direct_ring.hpp include/ds41_c1_decode.hpp
$(BUILD)/test_winner_guard_host: $(WINNER_GUARD_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_winner_guard_host

MAX_SLOTS_128_DEPS := tests/test_max_slots_128_host.cpp include/ds41_config.h include/ds41_fast.h include/ds41_router_guard.cuh include/ds41_kv_layout.hpp include/ds41_multislot_sync.hpp include/ds41_engram_stall_log.hpp include/ds41_tage_ras.hpp include/ds41_conc_unify.hpp include/ds41_hfd_fastweights.hpp include/ds41_startup_agree.hpp
$(BUILD)/test_max_slots_128_host: $(MAX_SLOTS_128_DEPS) $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_max_slots_128_host.cpp $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o -o $@

test-host: $(BUILD)/test_max_slots_128_host

COLD_CTRL_PP_DEPS := tests/test_cold_ctrl_pp_host.cpp include/ds41_config.h include/ds41_ctrl_fastpath.hpp include/ds41_prefill_ctrl.hpp include/ds41_prefill_pingpong.hpp include/ds41_sampler.hpp
$(BUILD)/test_cold_ctrl_pp_host: $(COLD_CTRL_PP_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_cold_ctrl_pp_host.cpp -o $@

test-host: $(BUILD)/test_cold_ctrl_pp_host
PACKED_AG_AUTOSEED_DEPS := tests/test_packed_ag_autoseed_host.cpp include/ds41_config.h include/ds41_fast.h include/ds41_packed_sp_gather.hpp include/ds41_startup_agree.hpp include/ds41_tp_layout.hpp
$(BUILD)/test_packed_ag_autoseed_host: $(PACKED_AG_AUTOSEED_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_packed_ag_autoseed_host.cpp -o $@

test-host: $(BUILD)/test_packed_ag_autoseed_host

ACTIVE128_WIRE_V2_DEPS := tests/test_active128_wire_v2_host.cpp include/ds41_config.h include/ds41_ctrl_fastpath.hpp include/ds41_dspark_tile.hpp include/ds41_startup_agree.hpp include/ds41_conc_unify.hpp include/ds41_fork_wire.hpp include/ds41_kv_layout.hpp include/ds41_oco_sam_hfd.hpp include/ds41_propcal.hpp include/ds41_sampler.hpp
$(BUILD)/test_active128_wire_v2_host: $(ACTIVE128_WIRE_V2_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_active128_wire_v2_host.cpp -o $@

test-host: $(BUILD)/test_active128_wire_v2_host

ACTIVE128_E2E_DEPS := tests/test_active128_e2e_host.cpp include/ds41_config.h include/ds41_conc_unify.hpp include/ds41_ctrl_fastpath.hpp include/ds41_decode_graph.hpp include/ds41_decode_m192_fast.hpp include/ds41_dspark_tile.hpp include/ds41_embed_nvme_cache.hpp include/ds41_gpu_direct_ring.hpp include/ds41_prefill_ctrl.hpp include/ds41_profiled_budget.hpp include/ds41_sampler.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp include/ds41_sync_opt.hpp include/ds41_wide_csr.cuh include/ds41_wide_decode.hpp include/ds41_wide_verify.hpp include/ds41_wormhole_roce.hpp
$(BUILD)/test_active128_e2e_host: $(ACTIVE128_E2E_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_active128_e2e_host.cpp -o $@

test-host: $(BUILD)/test_active128_e2e_host

ACTIVE128_GRAPH_DEPS := tests/test_active128_graph_host.cpp include/ds41_config.h include/ds41_decode_attn_swa.hpp include/ds41_decode_graph.hpp include/ds41_decode_m192_fast.hpp include/ds41_startup_agree.hpp include/ds41_wide_decode.hpp
$(BUILD)/test_active128_graph_host: $(ACTIVE128_GRAPH_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_active128_graph_host.cpp -o $@

test-host: $(BUILD)/test_active128_graph_host

WIDE_MOE_OVERLAP_DEPS := tests/test_wide_moe_overlap_host.cpp include/ds41_config.h include/ds41_decode_m192_fast.hpp include/ds41_scratch_arena.hpp include/ds41_wide_decode.hpp include/ds41_wide_csr.cuh src/runtime/26_moe.cuh
$(BUILD)/test_wide_moe_overlap_host: $(WIDE_MOE_OVERLAP_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_wide_moe_overlap_host.cpp -o $@

test-host: $(BUILD)/test_wide_moe_overlap_host

M193_WIDE_FAST_DEPS := tests/test_m193_wide_fast_host.cpp include/ds41_config.h include/ds41_decode_m192_fast.hpp include/ds41_scratch_arena.hpp include/ds41_sharded_reads.cuh include/ds41_tp_layout.hpp include/ds41_wide_decode.hpp src/runtime/22_init_lifecycle.cuh src/runtime/25_attention.cuh src/runtime/26_moe.cuh src/runtime/29_decode_forward.cuh
$(BUILD)/test_m193_wide_fast_host: $(M193_WIDE_FAST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_m193_wide_fast_host.cpp -o $@

test-host: $(BUILD)/test_m193_wide_fast_host

P5P6_SMALL_MOE_DEPS := tests/test_p5p6_small_moe_host.cpp include/ds41_config.h include/ds41_ced_w2_tiled.cuh include/ds41_prefill_compact_queues.hpp include/ds41_prefill_small_moe.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_w2_reuse_policy.hpp src/runtime/26_moe.cuh src/runtime/28b_prefill_paired_32k.cuh
$(BUILD)/test_p5p6_small_moe_host: $(P5P6_SMALL_MOE_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_p5p6_small_moe_host.cpp -o $@

test-host: $(BUILD)/test_p5p6_small_moe_host
$(BUILD)/test_f4_ytree_host: tests/test_f4_ytree_host.cpp $(P41C_HEADERS) include/ds41_fork_wire.hpp include/ds41_c1_decode.hpp include/ds41_ctrl_fastpath.hpp include/ds41_decode_attn_swa.hpp include/ds41_c1_dinkelbach.hpp include/ds41_top16_bayes_weights.hpp include/ds41_ytree_cont.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_vision_host: tests/test_vision_host.cpp $(BUILD)/host/vision/ds41_vision_loader.o $(BUILD)/host/src/pack_vmm_loader.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_engram_prewarm.hpp include/ds41_engram_dedup.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_vision_host.cpp $(BUILD)/host/vision/ds41_vision_loader.o $(BUILD)/host/src/pack_vmm_loader.o -lpthread -o $@

$(BUILD)/test_vision_tp_host: tests/test_vision_tp_host.cpp src/engine/04_net_helpers.cuh $(BUILD)/host/vision/ds41_vision_loader.o $(BUILD)/host/src/pack_vmm_loader.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_vision_roce_bcast.hpp include/ds41_gpu_direct_ring.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_engram_prewarm.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_vision_tp_host.cpp $(BUILD)/host/vision/ds41_vision_loader.o $(BUILD)/host/src/pack_vmm_loader.o -lpthread -o $@

$(BUILD)/test_vision_vit_mma_host: tests/test_vision_vit_mma_host.cpp include/ds41_fast.h include/ds41_vision_vit_mma.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_vision_vit_mma_host.cpp -o $@

$(BUILD)/test_vision_async_host: tests/test_vision_async_host.cpp src/engine/10c_vision_async.cuh src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh src/runtime/37_early_work.cuh $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_sched.hpp include/ds41_vision_job.hpp include/ds41_spec.hpp include/ds41_kv_make_room.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_startup_agree.hpp include/ds41_fast.h include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_vision_async_host.cpp $(BUILD)/host/src/mock_engine.o $(BUILD)/host/src/ds41_glp.o -lpthread -o $@

$(BUILD)/test_vision_dp_auto_host: tests/test_vision_dp_auto_host.cpp include/ds41_vision_dp.hpp include/ds41_vision_job.hpp include/ds41_vision_tp.hpp include/ds41_vision_inject.hpp include/ds41_tp_layout.hpp include/ds41_startup_agree.hpp include/ds41_fast.h include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_vision_dp_auto_host.cpp -o $@

$(BUILD)/test_vision_roce_bcast_host: tests/test_vision_roce_bcast_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_vision_roce_bcast.hpp include/ds41_ctrl_fastpath.hpp include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp include/ds41_vision_inject.hpp include/ds41_gb10_affinity.hpp include/ds41_rdma.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_vision_roce_bcast_host.cpp $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_sync_a4_a6_a7_a8_host: tests/test_sync_a4_a6_a7_a8_host.cpp src/engine/06_cluster_mesh.cuh src/runtime/35_slot_state.cuh include/ds41_sync_opt.hpp include/ds41_vision_roce_bcast.hpp include/ds41_ctrl_fastpath.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_sync_a4_a6_a7_a8_host.cpp -o $@

PARITY_HEADERS := include/ds41_wide_verify.hpp include/ds41_decode_evict_first.hpp include/ds41_prefill_dense_persist.hpp include/ds41_prefill_w1w3_pipe.cuh include/ds41_decode_m32_fast.hpp include/ds41_decode_m192_fast.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_profiled_budget.hpp include/ds41_conc_unify.hpp include/ds41_csa2_cert_tracker.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_decode_graph.hpp include/ds41_sched.hpp include/ds41_block_verify.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_decode.hpp include/ds41_c1_opt_tree.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_ced_w2_tiled.cuh include/ds41_decode_fused.cuh include/ds41_decode_moe_lpt.cuh include/ds41_dspark_packed_head.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_engram_hot_cache.hpp include/ds41_engram_p32k_double_buf.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_hybrid_toprace.hpp include/ds41_kv_layout.hpp include/ds41_l2pf_windows.hpp include/ds41_mhc_behind_ar.hpp include/ds41_mhc_sharded.hpp include/ds41_moe_tetris.hpp include/ds41_multislot_sync.hpp include/ds41_pdl_fused_epilogue.cuh include/ds41_predraft_compact.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prompt_lookup.hpp include/ds41_router_l2_prefetch.hpp include/ds41_spec.hpp include/ds41_ytree_cont.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_dspark_head_g16.hpp include/ds41_early_work.hpp include/ds41_wormhole_roce.hpp

$(BUILD)/test_wfet_gumbel_host: tests/test_wfet_gumbel_host.cpp include/ds41_arm64_wfet.hpp include/ds41_sampler.hpp include/ds41_block_verify.hpp include/ds41_cert_head_tc.hpp include/ds41_gumbel_top8_switch.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_wfet_gumbel_host.cpp -o $@

test-host: $(BUILD)/test_wfet_gumbel_host

$(BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ring4_paired_rs.hpp include/ds41_dense_one_copy.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp | $(BUILD)
$(BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ring4_opt.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp | $(BUILD)
$(BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ced_tail_rows.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_prefill_ctrl.hpp include/ds41_prefill_pair_run.hpp | $(BUILD)
$(BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ced_tail_rows.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_moe_w2_geom.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_prefill_ctrl.hpp include/ds41_tp3_moe_2wave.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_cold_shield.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread tests/test_shipped_defaults_host.cpp -o $@

test-host: $(BUILD)/test_shipped_defaults_host $(BUILD)/test_flashoverlap_w2_decoupled_host

$(BUILD)/test_w4_swa_boundary_host: tests/test_w4_swa_boundary_host.cpp include/ds41_prefill_swa_boundary.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_cdfp16_gate.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_w4_swa_boundary_host

$(BUILD)/test_default_flags_parity_host: tests/test_default_flags_parity_host.cpp $(PARITY_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

test-host: $(BUILD)/test_default_flags_parity_host

$(BUILD)/test_w4_wpr_dualconf_host: tests/test_w4_wpr_dualconf_host.cpp include/ds41_c1_routing_tree.hpp include/ds41_hybrid_toprace.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_w4_wpr_dualconf_host

$(BUILD)/test_c2t_calibrator_host: tests/test_c2t_calibrator_host.cpp include/ds41_c1_routing_tree.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_startup_agree.hpp include/ds41_sampler.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_c2t_calibrator_host

$(BUILD)/test_c1_opt_tree_host: tests/test_c1_opt_tree_host.cpp include/ds41_c1_opt_tree.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_prompt_lookup.hpp include/ds41_block_verify.hpp include/ds41_spec.hpp include/ds41_spec_fork_exact.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_c1_opt_tree_host

$(BUILD)/test_c1_margin_planner_host: tests/test_c1_margin_planner_host.cpp include/ds41_step_forecast.hpp include/ds41_c1_routing_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_c1_margin_planner_host

$(BUILD)/test_fork_evict_tailnorm_host: tests/test_fork_evict_tailnorm_host.cpp include/ds41_fork_slot_reserve.hpp include/ds41_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_fork_evict_tailnorm_host

$(BUILD)/test_greedy_tree_v2_host: tests/test_greedy_tree_v2_host.cpp include/ds41_c1_opt_tree.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_greedy_tree_v2_host
$(BUILD)/test_sparknet_config_host: tests/test_sparknet_config_host.cpp include/ds41_config.h include/ds41_sparknet_config.hpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# Runs shipped code: a copy of the sparknet transport, so that the stand-in headers of tests/stub_sparknet are
# found before include/, and the control methods of ClusterMesh, cut out because the class needs CUDA.
RING4_HARDENING_GEN := $(BUILD)/host/ring4_hardening
RING4_HARDENING_DEPS := tests/test_ring4_hardening_host.cpp $(RING4_HARDENING_GEN)/ds41_sparknet_transport.cuh $(RING4_HARDENING_GEN)/ring4_ctrl_methods.inc $(wildcard tests/stub_sparknet/*) src/engine/04_net_helpers.cuh src/engine/06_cluster_mesh.cuh include/ds41_sparknet_config.hpp include/ds41_ctrl_fastpath.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_rdma.hpp include/ds41_config.h
RING4_HARDENING_INC := -iquote $(RING4_HARDENING_GEN) -iquote tests/stub_sparknet -Itests/stub_sparknet -DDS41_HAS_SPARKNET=1

$(RING4_HARDENING_GEN)/ds41_sparknet_transport.cuh: include/ds41_sparknet_transport.cuh | $(BUILD)
	mkdir -p $(@D)
	cp $< $@

$(RING4_HARDENING_GEN)/ring4_ctrl_methods.inc: src/engine/06_cluster_mesh.cuh tests/extract_methods.py | $(BUILD)
	mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ \
		'bool rdma_ctrl_links_ready() const' \
		'ds41::ctrl::RdmaCtrlState rdma_ctrl_state() const' \
		'bool rdma_ctrl_active() const' \
		'void abort_after_rdma_ctrl_fault(' \
		'void log_ctrl_send_failure(' \
		'void note_collective_sync()' \
		'void note_commands_read()' \
		'void poison_and_abort_ctrl()' \
		'bool send_rdma_ctrl_message(' \
		'bool broadcast_ctrl_packet('

$(BUILD)/test_ring4_hardening_host: $(RING4_HARDENING_DEPS) $(BUILD)/host/src/gpu_direct_ring.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RING4_HARDENING_INC) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@

test-host: $(BUILD)/test_ring4_hardening_host
# Greeting, barrier and startup agreement of ClusterMesh, over loopback sockets.
$(BUILD)/gen/startup_mesh_methods.inc: src/engine/06_cluster_mesh.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ \
		'bool startup_recv(' \
		'bool startup_send(' \
		'bool connect_control_sockets(' \
		'bool control_ready_barrier()' \
		'bool agree_on_smallest(' \
		'bool enable_link_guard()' \
		'bool idle_control_ok(' \
		'bool exchange_and_verify_startup_agreement('

STARTUP_SOCKETS_DEPS := tests/test_startup_sockets_host.cpp $(BUILD)/gen/startup_mesh_methods.inc src/engine/04_net_helpers.cuh src/engine/05_ctrl_protocol.cuh include/ds41_startup_agree.hpp include/ds41_mesh3.hpp include/ds41_config.h

$(BUILD)/test_startup_sockets_host: $(STARTUP_SOCKETS_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< -o $@

test-host: $(BUILD)/test_startup_sockets_host
# DS41_ROCE_PREFILL_CTRL and DS41_PREFILL_MULTI_PAIR_CMD. The test runs the control-channel code of the engine, cut out of the CUDA unit.
$(BUILD)/gen/prefill_ctrl_%.inc: src/engine/06_cluster_mesh.cuh tests/cut_ctrl_mesh.awk
	@mkdir -p $(BUILD)/gen
	awk -v part=$* -f tests/cut_ctrl_mesh.awk $< > $@.tmp && mv $@.tmp $@

PREFILL_CTRL_STEP_INCS := $(addprefix $(BUILD)/gen/prefill_ctrl_,vote.inc rollback.inc)
PREFILL_CTRL_API_INCS := $(addprefix $(BUILD)/gen/prefill_ctrl_,slot.inc replies.inc encode.inc oom.inc)
$(PREFILL_CTRL_STEP_INCS): src/engine/10_step_common.cuh tests/cut_ctrl_mesh.awk
$(PREFILL_CTRL_API_INCS): src/engine/14_c_api.cuh tests/cut_ctrl_mesh.awk
$(PREFILL_CTRL_STEP_INCS) $(PREFILL_CTRL_API_INCS):
	@mkdir -p $(BUILD)/gen
	awk -v part=$(patsubst prefill_ctrl_%.inc,%,$(@F)) -f tests/cut_ctrl_mesh.awk $< > $@.tmp && mv $@.tmp $@

PREFILL_CTRL_HOST_DEPS := tests/test_prefill_ctrl_host.cpp $(BUILD)/gen/prefill_ctrl_methods.inc $(BUILD)/gen/prefill_ctrl_forward.inc $(BUILD)/gen/prefill_ctrl_masked.inc $(BUILD)/gen/prefill_ctrl_late.inc $(BUILD)/gen/prefill_ctrl_epoch.inc $(PREFILL_CTRL_STEP_INCS) $(PREFILL_CTRL_API_INCS) $(BUILD)/gen/prefill_ctrl_fault.inc $(BUILD)/gen/prefill_ctrl_acks.inc $(BUILD)/gen/prefill_ctrl_evict.inc include/ds41_fast.h include/ds41_kv_vmm.hpp include/ds41_gpu_direct_ring.hpp include/ds41_vision_dp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_vision_tp.hpp include/ds41_grammar_mask.hpp include/ds41_prefill_ctrl.hpp include/ds41_prefill_pair_run.hpp include/ds41_prefill_pingpong.hpp include/ds41_ctrl_fastpath.hpp include/ds41_fork_wire.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_startup_agree.hpp include/ds41_tp2_cold_shield.hpp include/ds41_tp1_layer_major.hpp include/ds41_tp_layout.hpp include/ds41_config.h src/engine/04_net_helpers.cuh src/engine/05_ctrl_protocol.cuh

$(BUILD)/test_prefill_ctrl_host: $(PREFILL_CTRL_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< -o $@

RING_FAULT_LATCH_HOST_DEPS := tests/test_ring_fault_latch_host.cpp $(BUILD)/gen/prefill_ctrl_fault.inc include/ds41_gpu_direct_ring.hpp include/ds41_rdma.hpp include/ds41_config.h
$(BUILD)/test_ring_fault_latch_host: $(RING_FAULT_LATCH_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< -o $@
test-host: $(BUILD)/test_ring_fault_latch_host

$(BUILD)/test_roce_gid_host: tests/test_roce_gid_host.cpp include/ds41_roce_gid.hpp include/ds41_rdma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
test-host: $(BUILD)/test_roce_gid_host

test-host: $(BUILD)/test_prefill_ctrl_host

$(BUILD)/test_scratch_arena_host: tests/test_scratch_arena_host.cpp include/ds41_scratch_arena.hpp include/ds41_moe_w2_geom.hpp include/ds41_tp_layout.hpp include/ds41_longctx_decode.hpp include/ds41_config.h include/ds41_engram_dedup.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

MULTISLOT_SYNC_HOST_HDRS := include/ds41_multislot_sync.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_dspark_fast_body.cuh include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_kv_layout.hpp include/ds41_config.h include/ds41_pack.h include/ds41_cuda_primitives.cuh include/ds41_gumbel_top8_switch.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_c1_dinkelbach.hpp include/ds41_c1_decode.hpp include/ds41_top16_bayes_weights.hpp include/ds41_ytree_cont.hpp include/ds41_joint_survival.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_dspark_b2_adapter.hpp include/ds41_dspark_packed_head.hpp

$(BUILD)/test_multislot_sync_a1_a3_host: tests/test_multislot_sync_a1_a3_host.cpp $(MULTISLOT_SYNC_HOST_HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

GRAPH_SEAM_OVERLAP_HOST_HDRS := include/ds41_graph_seam_overlap.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_kv_layout.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_decode.hpp include/ds41_decode_attn_swa.hpp include/ds41_vision_inject.hpp include/ds41_config.h include/ds41_longctx_decode.hpp include/ds41_tp2_cold_shield.hpp

$(BUILD)/test_graph_seam_overlap_host: tests/test_graph_seam_overlap_host.cpp $(GRAPH_SEAM_OVERLAP_HOST_HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@
test-host: $(BUILD)/test_graph_seam_overlap_host

$(BUILD)/test_dspark_k7_protect_host: tests/test_dspark_k7_protect_host.cpp $(P41C_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

test-host: $(BUILD)/test_dspark_k7_protect_host

$(BUILD)/test_conc_unify_host: tests/test_conc_unify_host.cpp include/ds41_conc_unify.hpp include/ds41_prompt_lookup.hpp include/ds41_profiled_budget.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_predraft_compact.hpp include/ds41_dspark_adapt_blk.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

TP1_HOST_BINS := $(BUILD)/test_tp1_kernels_and_pack_host $(BUILD)/test_waveD_embed_offload_host $(BUILD)/test_dspark_expert_store_host

TP2_HOST_BINS := \
	$(BUILD)/test_tp2_layout_host \
	$(BUILD)/test_attn_shard_load_host \
	$(BUILD)/test_dense_one_copy_host \
	$(BUILD)/test_tp2_ring_host \
	$(BUILD)/test_tp2_kernels_host \
	$(BUILD)/test_tp2_nvme_cache_host \
	$(BUILD)/test_tp2_budget_and_plan_host \
	$(BUILD)/test_tp2_stage_a_runtime_host \
	$(BUILD)/test_tp12_wave2_green_host \
	$(BUILD)/test_tp2_l5_rebal_host \
	$(BUILD)/test_tp2_stage_a_engine_host \
	$(BUILD)/test_tp2_w1_memory_host \
	$(BUILD)/test_tp2_w2_nvme_engram_host \
	$(BUILD)/test_tp2_w3_sched_spec_host \
	$(BUILD)/test_tp2_w4_kernels_roce_host \
	$(BUILD)/test_tp2_nvme_uring_host \
	$(BUILD)/test_tp2_uring_close_host \
	$(BUILD)/test_tp2_drive_memory_host \
	$(BUILD)/test_tp2_nvme_proxy_host \
	$(BUILD)/test_tp2_ws_loan_host \
	$(BUILD)/test_tp2_split_moe_host \
	$(BUILD)/test_tp2_compact_slot_host \
	$(BUILD)/test_tp2_lookahead_host \
	$(BUILD)/test_tp2_prefill_1sweep_host \
	$(BUILD)/test_tp2_prefill_waves_host \
	$(BUILD)/test_tp2_prefill_stream_host \
	$(BUILD)/test_tp2_early_fault_host \
	$(BUILD)/test_tp2_expert_cache_host \
	$(BUILD)/test_tp1_rotate_model_host \
	$(BUILD)/test_tp1_rotate_model_211_host \
	$(BUILD)/test_tp1_rotate_model_122_host \
	$(BUILD)/test_tp1_rotate_model_222_host \
	$(BUILD)/test_block_judge_host \
	$(BUILD)/test_tp1_drive_cells_host \
	$(BUILD)/test_tp1_rotate_proxy_host \
	$(BUILD)/test_tp2_dynamic_k_host

# Next-layer expert predictor, for both offload worlds. In the W=1 suite, where the predictor is on by default.
WAVED_ROUTER_PRED_HOST_DEPS := tests/test_waveD_router_pred_host.cpp include/ds41_nvme_router_pred.hpp include/ds41_guess_gate.hpp include/ds41_guess_mix.hpp include/ds41_nvme_offload_spec.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_compact_slot.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_cpu_ref.hpp include/ds41_config.h
TP1_HOST_BINS += $(BUILD)/test_waveD_router_pred_host $(BUILD)/test_tp1_layer_major_host $(BUILD)/test_shared_prefill_host $(BUILD)/test_decode_share_host $(BUILD)/test_decode_turns_host
TP1_HOST_BINS += $(BUILD)/test_tp1_block_w2_host
TP1_HOST_BINS += $(BUILD)/test_tp1_csr_first_host
TP1_HOST_BINS += $(BUILD)/test_router_tile_host
TP2_HOST_BINS += $(BUILD)/test_ced_tail_rows_host

$(BUILD)/test_waveD_router_pred_host: $(WAVED_ROUTER_PRED_HOST_DEPS) $(BUILD)/host/src/tp2_expert_offload.o $(BUILD)/host/src/cpu_ref_layer.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o $(BUILD)/host/src/cpu_ref_layer.o -o $@

$(BUILD)/test_router_tile_host: tests/test_router_tile_host.cpp include/ds41_nvme_router_pred.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_layout_host: tests/test_tp2_layout_host.cpp include/ds41_inline_w2_scales.hpp include/ds41_prefill_paired_32k.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_tp_weight_check.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_dense_one_copy_host: tests/test_dense_one_copy_host.cpp include/ds41_dense_one_copy.hpp include/ds41_host_pretouch.hpp include/ds41_attn_shard_load.hpp include/ds41_vmm_loader.hpp include/ds41_pack.h include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_pack_ahead_host: tests/test_pack_ahead_host.cpp tests/pack_ahead.hpp $(BUILD)/host/src/pack_vmm_loader.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/pack_vmm_loader.o -o $@

test-host: $(BUILD)/test_pack_ahead_host

$(BUILD)/test_attn_shard_load_host: tests/test_attn_shard_load_host.cpp $(BUILD)/host/src/pack_vmm_loader.o include/ds41_attn_shard_load.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_tp_layout.hpp include/ds41_tp_weight_check.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/host/src/pack_vmm_loader.o -o $@

$(BUILD)/test_tp2_ring_host: tests/test_tp2_ring_host.cpp $(BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/gpu_direct_ring.o -o $@

$(BUILD)/test_tp2_kernels_host: tests/test_tp2_kernels_host.cpp include/ds41_tp2_split_moe.cuh include/ds41_inline_w2_scales.hpp include/ds41_moe_w2_geom.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_dspark_head_g16.hpp include/ds41_mhc_sharded.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_nvme_cache_host: tests/test_tp2_nvme_cache_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_budget_and_plan_host: tests/test_tp2_budget_and_plan_host.cpp $(BUILD)/host/src/pack_vmm_loader.o include/ds41_tp2_memory_budget.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/pack_vmm_loader.o -o $@

$(BUILD)/test_tp2_stage_a_runtime_host: tests/test_tp2_stage_a_runtime_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp4_runtime.hpp include/ds41_startup_agree.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_memory_budget.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp12_wave2_green_host: tests/test_tp12_wave2_green_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp4_runtime.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp2_nvme_uring.hpp include/ds41_mhc_sharded.hpp include/ds41_early_work.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_l5_rebal_host: tests/test_tp2_l5_rebal_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_vision_rank1.hpp include/ds41_vision_job.hpp include/ds41_vision_dp.hpp include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_stage_a_engine_host: tests/test_tp2_stage_a_engine_host.cpp include/ds41_startup_agree.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_memory_budget.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_w1_memory_host: tests/test_tp2_w1_memory_host.cpp $(BUILD)/host/src/gb10_display_carveout.o $(BUILD)/host/src/vision_nvme_offload.o $(BUILD)/host/src/pack_vmm_loader.o include/ds41_gb10_display_carveout.hpp include/ds41_packed_bf16.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_memory_budget.hpp include/ds41_vision_nvme_offload.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/gb10_display_carveout.o $(BUILD)/host/src/vision_nvme_offload.o $(BUILD)/host/src/pack_vmm_loader.o -ldl -o $@

$(BUILD)/test_tp2_w2_nvme_engram_host: tests/test_tp2_w2_nvme_engram_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_engram_hot_cache.hpp include/ds41_engram_rowcache_4way.hpp include/ds41_engram_uring.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_split_moe.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_w3_sched_spec_host: tests/test_tp2_w3_sched_spec_host.cpp include/ds41_c1_dinkelbach.hpp include/ds41_packed_short_prefill.hpp include/ds41_prefill_slice.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_knapsack_k.hpp include/ds41_nvme_offload_spec.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_w4_kernels_roce_host: tests/test_tp2_w4_kernels_roce_host.cpp include/ds41_decode_graph.hpp include/ds41_ptx_l2_hints.cuh include/ds41_roce_td_verbs.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

$(BUILD)/test_tp2_nvme_uring_host: tests/test_tp2_nvme_uring_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_nvme_uring.hpp include/ds41_sched_fifo_guard.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_uring_close_host: tests/test_tp2_uring_close_host.cpp src/tp2_expert_offload.cpp include/ds41_tp2_nvme_uring.hpp include/ds41_sched_fifo_guard.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

$(BUILD)/test_tp2_drive_memory_host: tests/test_tp2_drive_memory_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_doorbell_abi.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_nvme_proxy_host: tests/test_tp2_nvme_proxy_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_doorbell_abi.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_ws_loan_host: tests/test_tp2_ws_loan_host.cpp tests/tp2_sim_pool.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_ws_loan.hpp include/ds41_scratch_arena.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

TP1_HOST_BINS += $(BUILD)/test_tp2_idle_load_host
$(BUILD)/test_tp2_idle_load_host: tests/test_tp2_idle_load_host.cpp tests/tp2_sim_pool.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_idle_load.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/gen/tp2_quiesce.inc: src/runtime/26_moe.cuh tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py $< $@ 'bool Ds41Tp4Runtime::tp2_quiesce_decode('

TP2_QUIESCE_DEPS := tests/tp2_quiesce.hpp $(BUILD)/gen/tp2_quiesce.inc
$(BUILD)/test_tp2_split_moe_host: tests/test_tp2_split_moe_host.cpp include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h $(TP2_QUIESCE_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< -o $@

# Draft rows that are cut to spare cold experts, for both offload worlds. In the W=1 suite, where it is on by default.
TP1_HOST_BINS += $(BUILD)/test_tp2_cold_shield_host
TP2_COLD_SHIELD_HOST_DEPS := tests/test_tp2_cold_shield_host.cpp include/ds41_tp2_cold_shield.hpp include/ds41_tp2_split_moe.cuh include/ds41_nvme_router_pred.hpp include/ds41_nvme_offload_spec.hpp include/ds41_decode_attn_swa.hpp include/ds41_sampler.hpp include/ds41_config.h
$(BUILD)/test_tp2_cold_shield_host: $(TP2_COLD_SHIELD_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_compact_slot_host: tests/test_tp2_compact_slot_host.cpp tests/tp2_sim_pool.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_compact_slot.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_lookahead_host: tests/test_tp2_lookahead_host.cpp tests/tp2_sim_pool.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_compact_slot.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_nvme_router_pred.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_prefill_1sweep_host: tests/test_tp2_prefill_1sweep_host.cpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_prefill_slice.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_prefill_stream_host: tests/test_tp2_prefill_stream_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_prefill_stream.hpp include/ds41_tp2_idle_load.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_compact_slot.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_split_moe.cuh include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

# The prefill sweep, its caller, the expert stream and the vote behind a pass, cut out of the CUDA unit for a drive that fails under the
# early W1/W3 work. sed puts in the faults that the test turns on with planted(k); every one of them must have found its place. The reader
# thread of the stream takes turns with the sweep here. With the thread next_wave() looks at failed_ after every turn, so it does here too.
EARLY_FAULT_GEN := $(BUILD)/gen/early_fault
EARLY_FAULT_CUT := src/runtime/26b_tp2_prefill_waves.cuh src/runtime/26_moe.cuh src/runtime/27_layer_forward.cuh src/runtime/35_slot_state.cuh src/runtime/01_device_primitives.cuh src/engine/10_step_common.cuh src/engine/06_cluster_mesh.cuh include/ds41_tp4_runtime.hpp include/ds41_tp2_prefill_tma.cuh include/ds41_tp2_prefill_stream.hpp
$(EARLY_FAULT_GEN)/runtime.inc: $(EARLY_FAULT_CUT) tests/extract_methods.py | $(BUILD)
	@mkdir -p $(@D)
	python3 -B tests/extract_methods.py --launches src/runtime/26b_tp2_prefill_waves.cuh $(@D)/sweep.tmp 'bool Ds41Tp4Runtime::drain_tp2_pf_prestream(' \
		'bool Ds41Tp4Runtime::finish_tp2_prefill_reads(' 'bool Ds41Tp4Runtime::tp2_start_bank_read(' 'std::array<bool, kNumRoutedExperts> Ds41Tp4Runtime::tp2_resident_mask(' \
		'bool Ds41Tp4Runtime::tp2_read_chunk_csr(' 'bool Ds41Tp4Runtime::tp2_bind_wave(' 'bool Ds41Tp4Runtime::tp2_launch_wave(' \
		'bool Ds41Tp4Runtime::tp2_seeds_from(' 'void Ds41Tp4Runtime::tp2_begin_seed_chunk(' 'bool Ds41Tp4Runtime::tp2_admit_seed(' \
		'void Ds41Tp4Runtime::tp2_stream_guess(' 'bool Ds41Tp4Runtime::run_tp2_prefill_wave_sweep('
	python3 -B tests/extract_methods.py src/runtime/26_moe.cuh $(@D)/poison.tmp 'void Ds41Tp4Runtime::poison_nvme_offload()'
	python3 -B tests/extract_methods.py src/runtime/26_moe.cuh $(@D)/sweep_caller.inc 'if (use_eid_wave) {'
	python3 -B tests/extract_methods.py src/runtime/27_layer_forward.cuh $(@D)/promo.inc 'bool Ds41Tp4Runtime::join_tp2_promo('
	python3 -B tests/extract_methods.py src/runtime/35_slot_state.cuh $(@D)/vote.inc 'bool Ds41Tp4Runtime::vote_all_ranks('
	python3 -B tests/extract_methods.py src/runtime/01_device_primitives.cuh $(@D)/cuda.inc \
		'inline cudaError_t& ds41_tls_cublaslt_fatal(' 'inline cudaError_t ds41_consume_cublaslt_fatal(' 'inline bool check_cuda('
	python3 -B tests/extract_methods.py src/engine/10_step_common.cuh $(@D)/step_vote.tmp 'inline bool nvme_offload_fault_vote_locked('
	python3 -B tests/extract_methods.py src/engine/06_cluster_mesh.cuh $(@D)/mesh_vote.inc 'bool vote_bool_all_ranks('
	python3 -B tests/extract_methods.py --each include/ds41_tp4_runtime.hpp $(@D) check_faulted 'inline bool check_tp2_faulted(' \
		chunk 'struct Tp2PrefillChunk {' is_faulted 'bool nvme_offload_is_faulted() const'
	python3 -B tests/extract_methods.py include/ds41_tp2_prefill_tma.cuh $(@D)/wave_launch.inc 'struct Tp2WaveLaunch {'
	python3 -B tests/extract_methods.py include/ds41_tp2_prefill_stream.hpp $(@D)/stream.tmp 'class PrefillStream {'
	sed -e 's/pump_locked(); \/\/ host tests/{ pump_locked(); if (failed_) continue; } \/\/ in turns, as with the thread/' -e 's/s\.wave <= done_)/s.wave <= (planted(4) ? launched_ : done_))/' -e 's/if (!r\.ok || fail_next_)/if ((!r.ok \&\& !planted(5)) || fail_next_)/' $(@D)/stream.tmp > $(@D)/stream.inc
	sed 's/if (comm_\.abort_transport) {/if (planted(3)) {\n    } else if (comm_.abort_transport) {/' $(@D)/poison.tmp > $(@D)/poison.inc
	sed 's/if (!vote_ok || !all_ok || /if ((!planted(6) \&\& (!vote_ok || !all_ok)) || /' $(@D)/step_vote.tmp > $(@D)/step_vote.inc
	sed -e 's/if (early && cudaStreamSync/if (early \&\& !planted(1) \&\& cudaStreamSync/' -e 's/if (n == 0u) return fail(/if (n == 0u \&\& planted(2)) break; else if (n == 0u) return fail(/' \
		-e 's/w13_map && !with_w2 ? h_tp2_pf_num_active_ :/w13_map \&\& !with_w2 ? (planted(7) ? h_tp2_pf_num_sub_ + kTp2MaxWaveLaunches * (bank ^ 1) : h_tp2_pf_num_active_) :/' $(@D)/sweep.tmp > $@.new
	@grep -q 'in turns, as with the thread' $(@D)/stream.inc || { echo "next_wave() has no line for host tests"; exit 1; }
	@for k in 1 2 3 4 5 6 7; do test "$$(cat $@.new $(@D)/stream.inc $(@D)/poison.inc $(@D)/step_vote.inc | grep -c "planted($$k)")" = 1 || { echo "planted fault $$k has no single place"; exit 1; }; done
	mv $@.new $@

EARLY_FAULT_DEPS := tests/test_tp2_early_fault_host.cpp $(EARLY_FAULT_GEN)/runtime.inc include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_group.hpp include/ds41_sync_opt.hpp include/ds41_tp2_compact_slot.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_idle_load.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_one_w2.hpp include/ds41_tp2_prefill_tma.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_tp2_ws_loan.hpp include/ds41_config.h
$(BUILD)/test_tp2_early_fault_host: $(EARLY_FAULT_DEPS) $(BUILD)/host/src/tp2_expert_offload.o | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread -I$(EARLY_FAULT_GEN) $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp2_prefill_waves_host: tests/test_tp2_prefill_waves_host.cpp tests/w2_group_reference.hpp include/ds41_prefill_w2_group.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_one_w2.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp2_prefill_tma.hpp include/ds41_tp2_compact_slot.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_prefill_stream.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp2_doorbell_abi.hpp include/ds41_prefix_resume.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp1_block_w2_host: tests/test_tp1_block_w2_host.cpp include/ds41_prefill_w2_staging.hpp include/ds41_tp2_prefill_tma.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp1_rotate_model_host: tests/test_tp1_rotate_model_host.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# The same model with more drive-writable slots, normal slots and read-ahead positions per layer.
$(BUILD)/test_tp1_rotate_model_211_host: MODEL_SIZE = -DMODEL_D=2 -DMODEL_C=1 -DMODEL_A=1
$(BUILD)/test_tp1_rotate_model_122_host: MODEL_SIZE = -DMODEL_D=1 -DMODEL_C=2 -DMODEL_A=2
$(BUILD)/test_tp1_rotate_model_222_host: MODEL_SIZE = -DMODEL_D=2 -DMODEL_C=2 -DMODEL_A=2
$(BUILD)/test_tp1_rotate_model_211_host $(BUILD)/test_tp1_rotate_model_122_host $(BUILD)/test_tp1_rotate_model_222_host: tests/test_tp1_rotate_model_host.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(MODEL_SIZE) $< -o $@

$(BUILD)/test_tp1_rotate_proxy_host: tests/test_tp1_rotate_proxy_host.cpp tests/tp2_sim_pool.hpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_compact_slot.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp1_drive_cells.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_nvme_router_pred.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp1_drive_cells_host: tests/test_tp1_drive_cells_host.cpp include/ds41_tp1_drive_cells.hpp include/ds41_tp2_expert_cache.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I. $< -o $@

$(BUILD)/test_block_judge_host: tests/test_block_judge_host.cpp tests/block_judge.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I. $< -o $@

$(BUILD)/test_tp2_expert_cache_host: tests/test_tp2_expert_cache_host.cpp include/ds41_tp2_expert_cache.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp2_dynamic_k_host: tests/test_tp2_dynamic_k_host.cpp include/ds41_dspark_adapt_blk.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_opt_tree.hpp include/ds41_offload_step_price.hpp include/ds41_profiled_budget.hpp include/ds41_tp2_knapsack_k.hpp include/ds41_tp3_cost_scale.hpp include/ds41_nvme_offload_spec.hpp include/ds41_config.h include/ds41_c1_routing_tree.hpp include/ds41_sampler.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_tp1_kernels_and_pack_host: tests/test_tp1_kernels_and_pack_host.cpp $(BUILD)/host/src/tp2_expert_offload.o include/ds41_nvme_offload_spec.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_moe_w2_geom.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h pack/pack_model_1214.py | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

# The runtime's staging code with its kernel launch rewritten to a plain call, for a CPU stand-in of the stream.
$(BUILD)/gen/embed_stage_host.inc: src/runtime/22b_embed_stage.cuh
	@mkdir -p $(BUILD)/gen
	sed 's/<<<\(.*\)>>>(/.launch(\1)(/' $< > $@.tmp && mv $@.tmp $@

# Writes one full-size table (1.3 GB) to $TMPDIR and removes it.
$(BUILD)/test_waveD_embed_offload_host: tests/test_waveD_embed_offload_host.cpp $(BUILD)/gen/embed_stage_host.inc $(BUILD)/host/src/pack_vmm_loader.o include/ds41_embed_nvme_cache.hpp include/ds41_engram_uring.hpp include/ds41_nvme_offload_spec.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< $(BUILD)/host/src/pack_vmm_loader.o -o $@

DSPARK_EXPERT_STORE_HEADERS := include/ds41_dspark_expert_cache.hpp include/ds41_dspark_expert_store.hpp include/ds41_embed_nvme_cache.hpp include/ds41_engram_uring.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_config.h
$(BUILD)/test_dspark_expert_store_host: tests/test_dspark_expert_store_host.cpp $(BUILD)/host/src/pack_vmm_loader.o $(BUILD)/host/src/tp2_expert_offload.o $(DSPARK_EXPERT_STORE_HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< $(BUILD)/host/src/pack_vmm_loader.o $(BUILD)/host/src/tp2_expert_offload.o -o $@

# The layer-major prefill of one rank, its runtime file compiled the same way.
$(BUILD)/gen/tp1_layer_major_host.inc: src/runtime/28c_tp1_layer_major.cuh
	@mkdir -p $(BUILD)/gen
	sed -e '/^#ifndef DS41_TP4_RUNTIME_TU/,/^#endif/d' -e 's/<<<\(.*\)>>>(/.launch(\1)(/' $< > $@.tmp && mv $@.tmp $@

$(BUILD)/test_tp1_layer_major_host: tests/test_tp1_layer_major_host.cpp include/ds41_prefill_mhc_direct_ag.cuh tests/tp2_sim_pool.hpp $(BUILD)/gen/tp1_layer_major_host.inc $(BUILD)/host/src/tp2_expert_offload.o include/ds41_tp1_layer_major.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_mhc_behind_ar.hpp include/ds41_prefix_resume.hpp include/ds41_tp4_runtime.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen -pthread $< $(BUILD)/host/src/tp2_expert_offload.o -o $@

$(BUILD)/test_tp1_csr_first_host: tests/test_tp1_csr_first_host.cpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp_policy.hpp include/ds41_config.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

SHARED_PREFILL_HOST_DEPS := tests/test_shared_prefill_host.cpp include/ds41_decode_share.hpp include/ds41_shared_prefill.hpp include/ds41_tp1_layer_major.hpp include/ds41_prefill_slice.hpp include/ds41_prefill_paired_32k.hpp include/ds41_tp2_expert_cache.hpp include/ds41_sched.hpp include/ds41_config.h
$(BUILD)/test_shared_prefill_host: $(SHARED_PREFILL_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

# The two tail functions of the runtime header, which needs CUDA as a whole.
$(BUILD)/gen/ced_tail_rows_host.inc: include/ds41_tp4_runtime.hpp
	@mkdir -p $(BUILD)/gen
	sed -n '/^inline constexpr int ced_exact_[a-z]*_tail_for_layer(/,/^}/p' $< > $@.tmp && test -s $@.tmp && mv $@.tmp $@

# The rows that each rank contributes to the gather behind a cut.
$(BUILD)/gen/ced_survivors_host.inc: src/runtime/29_decode_forward.cuh
	@mkdir -p $(BUILD)/gen
	awk '/^ *SpCedRange4 surv\{\};/ { on = 1 } on { print } on && /^            }/ { exit }' $< > $@.tmp && grep -q 'max_surv = surv' $@.tmp && mv $@.tmp $@

CED_TAIL_ROWS_HOST_DEPS := tests/test_ced_tail_rows_host.cpp $(BUILD)/gen/ced_tail_rows_host.inc $(BUILD)/gen/ced_survivors_host.inc include/ds41_ced_tail_rows.hpp include/ds41_tp_layout.hpp include/ds41_config.h
$(BUILD)/test_ced_tail_rows_host: $(CED_TAIL_ROWS_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

# The admission budget of the engine, compiled against a stand-in for the engine.
$(BUILD)/gen/kv_budget_host.inc: src/engine/10_step_common.cuh
	@mkdir -p $(dir $@)
	awk '/^inline void reserve_active_kv_budget_locked\(/ { on = 1 } on { print } on && /^}/ { exit }' $< > $@

# Who may join a pass with several prompts, in the same way.
$(BUILD)/gen/share_pass_host.inc: src/engine/10_step_common.cuh
	@mkdir -p $(dir $@)
	awk '/^inline [a-z0-9_:A-Z]+ (text_chunks|waits_for_prefill|can_share_pass)\(/ { on = 1 } on { print } /^}/ { on = 0 }' $< > $@

DECODE_SHARE_HOST_DEPS := tests/test_decode_share_host.cpp $(BUILD)/gen/kv_budget_host.inc $(BUILD)/gen/share_pass_host.inc include/ds41_decode_share.hpp include/ds41_shared_prefill.hpp include/ds41_tp1_layer_major.hpp include/ds41_prefill_slice.hpp include/ds41_sched.hpp include/ds41_kv_grow.hpp include/ds41_kv_vmm.hpp include/ds41_config.h
$(BUILD)/test_decode_share_host: $(DECODE_SHARE_HOST_DEPS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BUILD)/gen $< -o $@

$(BUILD)/test_decode_turns_host: tests/test_decode_turns_host.cpp include/ds41_decode_turns.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-tp1 test-tp2
test-tp1: $(TP1_HOST_BINS)
	@for bin in $(TP1_HOST_BINS); do echo "==> $$bin"; "$$bin" || exit 1; done

test-tp2: $(TP2_HOST_BINS)
	@for bin in $(TP2_HOST_BINS); do echo "==> $$bin"; "$$bin" || exit 1; done

test-host: $(BUILD)/test_conc_unify_host $(TP1_HOST_BINS) $(TP2_HOST_BINS)
test-host: $(BUILD)/test_sparknet_config_host $(BUILD)/test_dspark_m3_pdl_host $(BUILD)/test_scratch_arena_host $(BUILD)/test_multislot_sync_a1_a3_host
test-host: $(BUILD)/test_vision_host
test-host: $(BUILD)/test_vision_tp_host
test-host: $(BUILD)/test_vision_vit_mma_host
test-host: $(BUILD)/test_vision_async_host
test-host: $(BUILD)/test_vision_dp_auto_host
test-host: $(BUILD)/test_vision_roce_bcast_host
test-host: $(BUILD)/test_sync_a4_a6_a7_a8_host
test-host: $(BUILD)/test_f4_ytree_host
test-host: $(BUILD)/test_prewarm_select_host $(BUILD)/test_engram_exact_host $(BUILD)/test_pbc_expert_tree_host $(BUILD)/test_iso_c64_host
test-host: $(BUILD)/test_decode_ar_wo_host $(BUILD)/test_prefill_17k_host $(BUILD)/test_longctx_radix_host $(BUILD)/test_dense_dspark_host $(BUILD)/test_c1_ttft_host $(BUILD)/test_b2_spec_cal_host
test-host: $(BUILD)/test_c1_ttft_nonmoe_host $(BUILD)/test_prefill_xray_host
test-host: $(BUILD)/test_c1_decode_host $(BUILD)/test_prefill_overlap_host
test-host: $(BUILD)/test_dsbody_host $(BUILD)/test_packed_only_kv_host $(BUILD)/test_b2_adapter_host $(BUILD)/test_dual_mb_w2_host $(BUILD)/test_longctx_shared_idx_host $(BUILD)/test_idx_split_host
test-host: $(BUILD)/test_prefix_resume_host $(BUILD)/test_prefix_cancel_park_host $(BUILD)/test_reuse_cost_host $(BUILD)/test_prefix_split_host $(BUILD)/test_followup_pass_host $(BUILD)/test_prefix_share_host $(BUILD)/test_prefix_branches_host $(BUILD)/test_prefix_inflight_host $(BUILD)/test_prefix_gate_host $(BUILD)/test_prefix_micro_cont_host $(BUILD)/test_cached_triple_trap_host $(BUILD)/test_l20_ckpt_host $(BUILD)/test_kept_end_host $(BUILD)/test_pre_think_ckpt_host $(BUILD)/test_prefill_thresholds_host $(BUILD)/test_prefix_image_host
TEST_JOBS ?= 1
# Background-thread timer/scheduling tests from TP1_HOST_BINS / TP2_HOST_BINS
# run in SERIAL_HOST_TESTS after the parallel pool to avoid 4-core starvation.
SERIAL_TP_NAMES := test_tp2_w2_nvme_engram_host test_tp2_lookahead_host test_tp2_nvme_proxy_host test_tp2_nvme_uring_host test_tp2_prefill_stream_host test_dspark_expert_store_host test_tp1_rotate_proxy_host
HOST_TESTS = $(filter-out $(addprefix $(BUILD)/,$(SERIAL_TP_NAMES)),$(TP1_HOST_BINS) $(TP2_HOST_BINS))
HOST_TESTS += ./$(BUILD)/test_shortlist_cdfp16_host
HOST_TESTS += ./$(BUILD)/test_conc_unify_host
HOST_TESTS += 'python3 -B tests/test_doc_links_host.py'
HOST_TESTS += 'python3 -B tests/test_cluster_check_fw_host.py'
HOST_TESTS += 'python3 -B tests/test_early_reads_host.py'
HOST_TESTS += 'python3 -B tests/test_protocol_rev_host.py'
HOST_TESTS += 'python3 -B tests/test_vision_engram_order_host.py'
HOST_TESTS += 'sh tests/no_dev_switches.sh'
HOST_TESTS += 'bash tests/test_drive_memlock.sh'
HOST_TESTS += ./$(BUILD)/test_tp_layout_host
HOST_TESTS += ./$(BUILD)/test_tp3_moe_2wave_host
HOST_TESTS += ./$(BUILD)/test_tp3_vision_roce_host
HOST_TESTS += ./$(BUILD)/test_ring_wire_trace_host
HOST_TESTS += ./$(BUILD)/test_ring4_paired_rs_host
HOST_TESTS += ./$(BUILD)/test_moe_w2_geom_host
HOST_TESTS += ./$(BUILD)/test_tp3_routing_host
HOST_TESTS += 'python3 -B tests/test_tp3_offsets_host.py'
HOST_TESTS += ./$(BUILD)/test_tp3_shard_oracle_host
HOST_TESTS += ./$(BUILD)/test_tp3_split_prefill_host
HOST_TESTS += ./$(BUILD)/test_tp3_rank2_host
HOST_TESTS += ./$(BUILD)/test_tp3_cyclic3_ced_host
HOST_TESTS += 'python3 -B tests/test_tp3_oracle_packs_host.py $(BUILD)/test_tp3_shard_oracle_host'
HOST_TESTS += ./$(BUILD)/test_dspark_k7_protect_host
HOST_TESTS += ./$(BUILD)/test_core
HOST_TESTS += ./$(BUILD)/test_pack
HOST_TESTS += ./$(BUILD)/test_engram_read_rings_host
HOST_TESTS += ./$(BUILD)/test_engram_stall_host
HOST_TESTS += ./$(BUILD)/test_engram_draft_lanes_host
HOST_TESTS += ./$(BUILD)/test_engram_hot_cache
HOST_TESTS += ./$(BUILD)/test_glp_and_embed_host
HOST_TESTS += ./$(BUILD)/test_dual_glp_host
HOST_TESTS += ./$(BUILD)/test_startup_agree_host
HOST_TESTS += ./$(BUILD)/test_spec_oracle_host
HOST_TESTS += ./$(BUILD)/test_roce_bf16ag_exact
HOST_TESTS += ./$(BUILD)/test_spec_and_park
HOST_TESTS += ./$(BUILD)/test_ring4_ag_host
HOST_TESTS += ./$(BUILD)/test_direct_graph_host
HOST_TESTS += ./$(BUILD)/test_sp_prefill_exact_host
HOST_TESTS += ./$(BUILD)/test_block_verify_exact
HOST_TESTS += ./$(BUILD)/test_superbatch_host
HOST_TESTS += ./$(BUILD)/test_batch_prefill_host
HOST_TESTS += ./$(BUILD)/test_ttft64_batch_sched_host
HOST_TESTS += ./$(BUILD)/test_ttft64_burst_pack_split_host
HOST_TESTS += ./$(BUILD)/test_prefill_sam_host
HOST_TESTS += ./$(BUILD)/test_prefix_resume_host
HOST_TESTS += 'sh tests/test_prefix_resume_build.sh'
HOST_TESTS += ./$(BUILD)/test_prefix_cancel_park_host
HOST_TESTS += ./$(BUILD)/test_reuse_cost_host
HOST_TESTS += ./$(BUILD)/test_prefix_split_host
HOST_TESTS += ./$(BUILD)/test_followup_pass_host
HOST_TESTS += ./$(BUILD)/test_prefix_share_host
HOST_TESTS += ./$(BUILD)/test_prefix_branches_host
HOST_TESTS += ./$(BUILD)/test_prefix_inflight_host
HOST_TESTS += ./$(BUILD)/test_prefix_gate_host
HOST_TESTS += ./$(BUILD)/test_prefix_micro_cont_host
HOST_TESTS += ./$(BUILD)/test_cached_triple_trap_host
HOST_TESTS += ./$(BUILD)/test_l20_ckpt_host
HOST_TESTS += ./$(BUILD)/test_kept_end_host
HOST_TESTS += ./$(BUILD)/test_pre_think_ckpt_host
HOST_TESTS += ./$(BUILD)/test_prefill_slice_host
HOST_TESTS += ./$(BUILD)/test_phase_stats_host
HOST_TESTS += ./$(BUILD)/test_req_timing_table_host
HOST_TESTS += ./$(BUILD)/test_prefill_srtf_host
HOST_TESTS += ./$(BUILD)/test_ultralong_isolation_host
HOST_TESTS += ./$(BUILD)/test_staggered_c4_host
HOST_TESTS += ./$(BUILD)/test_engram_queue_lookahead_host
HOST_TESTS += ./$(BUILD)/test_prefill_thresholds_host
HOST_TESTS += ./$(BUILD)/test_prefix_image_host
HOST_TESTS += ./$(BUILD)/test_spec_fork_exact
HOST_TESTS += ./$(BUILD)/test_sha256_host
HOST_TESTS += ./$(BUILD)/test_kv_nvme_l2_host
HOST_TESTS += ./$(BUILD)/test_nvme_kv_host
HOST_TESTS += ./$(BUILD)/test_kv_vmm_host
HOST_TESTS += ./$(BUILD)/test_json_grammar_spec_host
HOST_TESTS += ./$(BUILD)/test_spec_memory_host
HOST_TESTS += ./$(BUILD)/test_z2b_mxfp8_host
HOST_TESTS += ./$(BUILD)/test_prefill_pingpong_host
HOST_TESTS += ./$(BUILD)/test_fp4_e2m1_midpoints_host
HOST_TESTS += ./$(BUILD)/test_c1_dinkelbach_host
HOST_TESTS += ./$(BUILD)/test_c1_tree_cost_v2_host
HOST_TESTS += ./$(BUILD)/test_prompt_lookup_host
HOST_TESTS += ./$(BUILD)/test_edit_copy_host
HOST_TESTS += ./$(BUILD)/test_editcopy_multisplit_dp_host
HOST_TESTS += ./$(BUILD)/test_c1_union_tree_host
HOST_TESTS += ./$(BUILD)/test_staged_swa_long_copy_host
HOST_TESTS += ./$(BUILD)/test_cold_prefill_bundle_host
HOST_TESTS += ./$(BUILD)/test_copy_compete_host
HOST_TESTS += ./$(BUILD)/test_plan_before_draft_host
HOST_TESTS += ./$(BUILD)/test_copy_step_host
HOST_TESTS += ./$(BUILD)/test_draft_end_host
HOST_TESTS += ./$(BUILD)/test_spec_trace_host
HOST_TESTS += ./$(BUILD)/test_c1_adaptive_depth_host
HOST_TESTS += ./$(BUILD)/test_stochastic_sam_host
HOST_TESTS += ./$(BUILD)/test_cdfp16_rs_host
HOST_TESTS += ./$(BUILD)/test_tage_ras_host
HOST_TESTS += ./$(BUILD)/test_hfd_fastweights_host
HOST_TESTS += ./$(BUILD)/test_cqsp64_enc_host
HOST_TESTS += ./$(BUILD)/test_cdfp16_roce_wire_host
HOST_TESTS += ./$(BUILD)/test_ot_fork_and_smdp_host
HOST_TESTS += ./$(BUILD)/test_pb_cert_bv_host
HOST_TESTS += ./$(BUILD)/test_lossless_invariants_host
HOST_TESTS += ./$(BUILD)/test_wormhole_roce_host
HOST_TESTS += ./$(BUILD)/test_wide_csr_wormhole_host
HOST_TESTS += ./$(BUILD)/test_cyclic4_ced_host
HOST_TESTS += ./$(BUILD)/test_causal_refiner_host
HOST_TESTS += ./$(BUILD)/test_straggler_sync_host
HOST_TESTS += ./$(BUILD)/test_profiled_budget_host
HOST_TESTS += ./$(BUILD)/test_w2_direct_mr_host
HOST_TESTS += ./$(BUILD)/test_wave1_clairvoyant_host
HOST_TESTS += ./$(BUILD)/test_lpt_moe_host
HOST_TESTS += ./$(BUILD)/test_csa2_indexer_host
HOST_TESTS += ./$(BUILD)/test_asym_bayes_host
HOST_TESTS += ./$(BUILD)/test_tma_policy_host
HOST_TESTS += ./$(BUILD)/test_direct_mr_cdfp16_host
HOST_TESTS += ./$(BUILD)/test_decode_latency_host
HOST_TESTS += ./$(BUILD)/test_f2_tree_host
HOST_TESTS += ./$(BUILD)/test_ced_tail_layers_host
HOST_TESTS += ./$(BUILD)/test_multiuser_host
HOST_TESTS += ./$(BUILD)/test_attn_swa_host
HOST_TESTS += ./$(BUILD)/test_binv_roush_host
HOST_TESTS += ./$(BUILD)/test_mhc_host
HOST_TESTS += ./$(BUILD)/test_mhc_side_stream_host
HOST_TESTS += ./$(BUILD)/test_c1_tap_lpt_host
HOST_TESTS += ./$(BUILD)/test_mhc_sharded_host
HOST_TESTS += ./$(BUILD)/test_oddm_host
HOST_TESTS += ./$(BUILD)/test_cert_head_host
HOST_TESTS += ./$(BUILD)/test_dspark_body_host
HOST_TESTS += ./$(BUILD)/test_direct_mr_lpt_host
HOST_TESTS += ./$(BUILD)/test_ced_engram_hybrid_host
HOST_TESTS += ./$(BUILD)/test_sparse_ot_fork_host
HOST_TESTS += ./$(BUILD)/test_graph_snap_host
HOST_TESTS += ./$(BUILD)/test_pbcert_reqstate_host
HOST_TESTS += ./$(BUILD)/test_propcal_qmix_host
HOST_TESTS += ./$(BUILD)/test_moe_tma_policy_host
HOST_TESTS += ./$(BUILD)/test_cqsp64_policy_host
HOST_TESTS += ./$(BUILD)/test_res16_adapter_host
HOST_TESTS += ./$(BUILD)/test_ced_engram_host
HOST_TESTS += ./$(BUILD)/test_c16_cliff_host
HOST_TESTS += ./$(BUILD)/test_dspark_diet_host
HOST_TESTS += ./$(BUILD)/test_dspark_m3_pdl_host
HOST_TESTS += ./$(BUILD)/test_mode4_w2_agb_host
HOST_TESTS += ./$(BUILD)/test_prefill_mhc_host
HOST_TESTS += ./$(BUILD)/test_prefill_dense_persist_host
HOST_TESTS += ./$(BUILD)/test_l2pf_router_host
HOST_TESTS += ./$(BUILD)/test_pf4k_odd_host
HOST_TESTS += ./$(BUILD)/test_tree_trc2_r16b_host
HOST_TESTS += ./$(BUILD)/test_toprace_wpr2_host
HOST_TESTS += ./$(BUILD)/test_w2_prefill_host
HOST_TESTS += ./$(BUILD)/test_ced_tail_host
HOST_TESTS += ./$(BUILD)/test_prefill_opt_host
HOST_TESTS += ./$(BUILD)/test_oco_sam_hfd_host
HOST_TESTS += ./$(BUILD)/test_w1w3_engram_host
HOST_TESTS += ./$(BUILD)/test_engram_sp_dedup_host
HOST_TESTS += ./$(BUILD)/test_trc2_microcal_host
HOST_TESTS += ./$(BUILD)/test_moe_tetris_host
HOST_TESTS += ./$(BUILD)/test_decode_z2b_moe_host
HOST_TESTS += ./$(BUILD)/test_predraft_ctrl_host
HOST_TESTS += ./$(BUILD)/test_dspark_adapt_blk_host
HOST_TESTS += ./$(BUILD)/test_ytree_cont_host
HOST_TESTS += ./$(BUILD)/test_corpus_suffix_host
HOST_TESTS += ./$(BUILD)/test_longctx_renewal_tree_host
HOST_TESTS += ./$(BUILD)/test_joint_survival_host
HOST_TESTS += ./$(BUILD)/test_split_overlap_qgrp_host
HOST_TESTS += ./$(BUILD)/test_pdl_moe_redasync_host
HOST_TESTS += ./$(BUILD)/test_rescue_zerounpack_host
HOST_TESTS += ./$(BUILD)/test_prefill_work_split_host
HOST_TESTS += ./$(BUILD)/test_c4c16_draft_graph_host
HOST_TESTS += ./$(BUILD)/test_csa2_groups_host
HOST_TESTS += ./$(BUILD)/test_prop_idx_cta_host
HOST_TESTS += ./$(BUILD)/test_dsbody_host
HOST_TESTS += ./$(BUILD)/test_packed_only_kv_host
HOST_TESTS += ./$(BUILD)/test_b2_adapter_host
HOST_TESTS += ./$(BUILD)/test_b2_spec_cal_host
HOST_TESTS += ./$(BUILD)/test_dual_mb_w2_host
HOST_TESTS += ./$(BUILD)/test_idx_split_host
HOST_TESTS += ./$(BUILD)/test_longctx_shared_idx_host
HOST_TESTS += ./$(BUILD)/test_longctx_radix_host
HOST_TESTS += ./$(BUILD)/test_c1_decode_host
HOST_TESTS += ./$(BUILD)/test_prefill_overlap_host
HOST_TESTS += ./$(BUILD)/test_c1_ttft_nonmoe_host
HOST_TESTS += ./$(BUILD)/test_c1_ttft_host
HOST_TESTS += ./$(BUILD)/test_prefill_xray_host
HOST_TESTS += ./$(BUILD)/test_prefill_17k_host
HOST_TESTS += ./$(BUILD)/test_dense_dspark_host
HOST_TESTS += ./$(BUILD)/test_decode_ar_wo_host
HOST_TESTS += ./$(BUILD)/test_prewarm_select_host
HOST_TESTS += 'python3 -B pack/export_engram_hash_1214.py --self-test --host-test ./$(BUILD)/test_engram_exact_host'
HOST_TESTS += ./$(BUILD)/test_pbc_expert_tree_host
HOST_TESTS += ./$(BUILD)/test_iso_c64_host
HOST_TESTS += ./$(BUILD)/test_resw2_host
HOST_TESTS += ./$(BUILD)/test_prefill_18k_host
HOST_TESTS += ./$(BUILD)/test_prefill_launchers_host
HOST_TESTS += ./$(BUILD)/test_paired_32k_w1w3_host
HOST_TESTS += ./$(BUILD)/test_w1w3_pipe_sched_host
HOST_TESTS += ./$(BUILD)/test_p2_tail_absorb_host
HOST_TESTS += ./$(BUILD)/test_w2_quarters_host
HOST_TESTS += ./$(BUILD)/test_prefill_router_schedule_host
HOST_TESTS += ./$(BUILD)/test_dspark_indexed_seed_host
HOST_TESTS += ./$(BUILD)/test_engram_p32k_double_buf_host
HOST_TESTS += ./$(BUILD)/test_ced_w2_host
HOST_TESTS += 'DS41_P41B_DENSE=0 ./$(BUILD)/test_dense_gemv_host'
HOST_TESTS += 'DS41_P41B_DENSE=1 ./$(BUILD)/test_dense_gemv_host'
HOST_TESTS += 'DS41_P41B_DENSE=2 ./$(BUILD)/test_dense_gemv_host'
HOST_TESTS += ./$(BUILD)/test_dspark_lmhead_host
HOST_TESTS += ./$(BUILD)/test_lmhead_g16_host
HOST_TESTS += ./$(BUILD)/test_dspark_head_g16_host
HOST_TESTS += ./$(BUILD)/test_draft_vocab_host
HOST_TESTS += ./$(BUILD)/test_l2pin_draftvocab_fix_host
HOST_TESTS += ./$(BUILD)/test_token_filter_host
HOST_TESTS += ./$(BUILD)/test_token_list_host
HOST_TESTS += ./$(BUILD)/test_checked_tokens_host
HOST_TESTS += ./$(BUILD)/test_filtered_spec_unlock_host
HOST_TESTS += ./$(BUILD)/test_attn_router_host
HOST_TESTS += ./$(BUILD)/test_ring_wait_host
HOST_TESTS += ./$(BUILD)/test_l2pf_windows_host
HOST_TESTS += ./$(BUILD)/test_page_kinds_host
HOST_TESTS += ./$(BUILD)/test_pack_ahead_host
HOST_TESTS += ./$(BUILD)/test_page_sort_host
HOST_TESTS += ./$(BUILD)/test_m32_fast_host
HOST_TESTS += ./$(BUILD)/test_m192_fast_host
HOST_TESTS += ./$(BUILD)/test_decode_evict_first_host
HOST_TESTS += ./$(BUILD)/test_b1_slab_engram_host
HOST_TESTS += ./$(BUILD)/test_rdma_ro_host
HOST_TESTS += ./$(BUILD)/test_force_prefill_fast_host
HOST_TESTS += ./$(BUILD)/test_early_publish_host
HOST_TESTS += ./$(BUILD)/test_down_line_host
HOST_TESTS += ./$(BUILD)/test_small_switches_host
HOST_TESTS += ./$(BUILD)/test_first_token_host
HOST_TESTS += ./$(BUILD)/test_cached_ttft_fastpath_host
HOST_TESTS += ./$(BUILD)/test_early_work_host
HOST_TESTS += ./$(BUILD)/test_tree_budget_120_host
HOST_TESTS += ./$(BUILD)/test_moe_cut_host
HOST_TESTS += ./$(BUILD)/test_numeric_guard_host
HOST_TESTS += ./$(BUILD)/test_winner_guard_host
HOST_TESTS += ./$(BUILD)/test_max_slots_128_host
HOST_TESTS += ./$(BUILD)/test_cold_ctrl_pp_host
HOST_TESTS += ./$(BUILD)/test_packed_ag_autoseed_host
HOST_TESTS += ./$(BUILD)/test_active128_wire_v2_host
HOST_TESTS += ./$(BUILD)/test_active128_e2e_host
HOST_TESTS += ./$(BUILD)/test_active128_graph_host
HOST_TESTS += ./$(BUILD)/test_wide_moe_overlap_host
HOST_TESTS += ./$(BUILD)/test_m193_wide_fast_host
HOST_TESTS += ./$(BUILD)/test_p5p6_small_moe_host
HOST_TESTS += ./$(BUILD)/test_f4_ytree_host
HOST_TESTS += ./$(BUILD)/test_vision_host
HOST_TESTS += ./$(BUILD)/test_vision_tp_host
HOST_TESTS += ./$(BUILD)/test_vision_vit_mma_host
HOST_TESTS += ./$(BUILD)/test_vision_async_host
HOST_TESTS += ./$(BUILD)/test_vision_dp_auto_host
HOST_TESTS += ./$(BUILD)/test_vision_roce_bcast_host
HOST_TESTS += ./$(BUILD)/test_sync_a4_a6_a7_a8_host
HOST_TESTS += ./$(BUILD)/test_default_flags_parity_host
HOST_TESTS += ./$(BUILD)/test_w4_wpr_dualconf_host
HOST_TESTS += ./$(BUILD)/test_c2t_calibrator_host
HOST_TESTS += ./$(BUILD)/test_c1_opt_tree_host
HOST_TESTS += ./$(BUILD)/test_c1_margin_planner_host
HOST_TESTS += ./$(BUILD)/test_fork_evict_tailnorm_host
HOST_TESTS += ./$(BUILD)/test_greedy_tree_v2_host
HOST_TESTS += ./$(BUILD)/test_shipped_defaults_host
HOST_TESTS += ./$(BUILD)/test_wide_verify_host
HOST_TESTS += ./$(BUILD)/test_w4_swa_boundary_host
HOST_TESTS += ./$(BUILD)/test_wfet_gumbel_host
HOST_TESTS += ./$(BUILD)/test_sparknet_config_host
HOST_TESTS += ./$(BUILD)/test_ring4_hardening_host
HOST_TESTS += ./$(BUILD)/test_ring_fault_latch_host
HOST_TESTS += ./$(BUILD)/test_roce_gid_host
HOST_TESTS += ./$(BUILD)/test_scratch_arena_host
HOST_TESTS += ./$(BUILD)/test_multislot_sync_a1_a3_host
HOST_TESTS += ./$(BUILD)/test_graph_seam_overlap_host
HOST_TESTS += 'python3 -B scripts/rebalance_engram_shards.py --self-test'
HOST_TESTS += 'for s in scripts/cluster*.sh; do bash -n "$$s" || exit 1; done'
HOST_TESTS += 'python3 -B scripts/test_cluster_4x.py'
HOST_TESTS += 'python3 -B scripts/test_fleet_doctor.py'
HOST_TESTS += 'python3 -B scripts/test_run_tests_parallel.py'

# Multi-thread real-time scheduling/timer tests and shell wrappers sharing a
# test binary run serially after the parallel pool to avoid CPU contention.
SERIAL_HOST_TESTS = $(filter $(addprefix $(BUILD)/,$(SERIAL_TP_NAMES)),$(TP1_HOST_BINS) $(TP2_HOST_BINS))
SERIAL_HOST_TESTS += ./$(BUILD)/test_gpu_direct_ring_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_c1_wake_kvsearch_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_parallel_rsag_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_ring3_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_ring4_opt_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_engram_uring_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_prefill_ctrl_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_startup_sockets_host
SERIAL_HOST_TESTS += ./$(BUILD)/test_flashoverlap_w2_decoupled_host
SERIAL_HOST_TESTS += './tests/test_nvme_kv_ctl.sh $(BUILD)/test_nvme_kv_host'

test-host: $(BUILD)/test_core $(BUILD)/test_superbatch_host $(BUILD)/test_dspark_adapt_blk_host $(BUILD)/test_pack $(BUILD)/test_engram_uring_host $(BUILD)/test_engram_read_rings_host $(BUILD)/test_engram_hot_cache $(BUILD)/test_glp_and_embed_host $(BUILD)/test_startup_agree_host $(BUILD)/test_spec_oracle_host $(BUILD)/test_roce_bf16ag_exact $(BUILD)/test_spec_and_park $(BUILD)/test_gpu_direct_ring_host $(BUILD)/test_direct_graph_host $(BUILD)/test_sp_prefill_exact_host $(BUILD)/test_block_verify_exact $(BUILD)/test_batch_prefill_host $(BUILD)/test_ttft64_batch_sched_host $(BUILD)/test_ttft64_burst_pack_split_host $(BUILD)/test_prefill_sam_host $(BUILD)/test_spec_fork_exact $(BUILD)/test_kv_nvme_l2_host $(BUILD)/test_spec_memory_host $(BUILD)/test_z2b_mxfp8_host $(BUILD)/test_prefill_pingpong_host $(BUILD)/test_fp4_e2m1_midpoints_host $(BUILD)/test_c1_dinkelbach_host $(BUILD)/test_stochastic_sam_host $(BUILD)/test_cdfp16_rs_host $(BUILD)/test_tage_ras_host $(BUILD)/test_hfd_fastweights_host $(BUILD)/test_cqsp64_enc_host $(BUILD)/test_cdfp16_roce_wire_host $(BUILD)/test_ot_fork_and_smdp_host $(BUILD)/test_pb_cert_bv_host $(BUILD)/test_lossless_invariants_host $(BUILD)/test_wormhole_roce_host $(BUILD)/test_wide_csr_wormhole_host $(BUILD)/test_cyclic4_ced_host $(BUILD)/test_causal_refiner_host $(BUILD)/test_straggler_sync_host $(BUILD)/test_profiled_budget_host $(BUILD)/test_w2_direct_mr_host $(BUILD)/test_wave1_clairvoyant_host $(BUILD)/test_lpt_moe_host $(BUILD)/test_csa2_indexer_host $(BUILD)/test_asym_bayes_host $(BUILD)/test_tma_policy_host $(BUILD)/test_direct_mr_cdfp16_host $(BUILD)/test_decode_latency_host $(BUILD)/test_f2_tree_host $(BUILD)/test_ced_tail_layers_host $(BUILD)/test_multiuser_host $(BUILD)/test_attn_swa_host $(BUILD)/test_binv_roush_host $(BUILD)/test_mhc_host $(BUILD)/test_mhc_side_stream_host $(BUILD)/test_mhc_sharded_host $(BUILD)/test_oddm_host $(BUILD)/test_cert_head_host $(BUILD)/test_dspark_body_host $(BUILD)/test_direct_mr_lpt_host $(BUILD)/test_ced_engram_hybrid_host $(BUILD)/test_sparse_ot_fork_host $(BUILD)/test_graph_snap_host $(BUILD)/test_pbcert_reqstate_host $(BUILD)/test_propcal_qmix_host $(BUILD)/test_moe_tma_policy_host $(BUILD)/test_cqsp64_policy_host $(BUILD)/test_res16_adapter_host $(BUILD)/test_ced_engram_host $(BUILD)/test_c16_cliff_host $(BUILD)/test_dspark_diet_host $(BUILD)/test_mode4_w2_agb_host $(BUILD)/test_prefill_mhc_host $(BUILD)/test_l2pf_router_host $(BUILD)/test_pf4k_odd_host $(BUILD)/test_tree_trc2_r16b_host $(BUILD)/test_toprace_wpr2_host $(BUILD)/test_w2_prefill_host $(BUILD)/test_ced_tail_host $(BUILD)/test_prefill_opt_host $(BUILD)/test_w1w3_engram_host $(BUILD)/test_oco_sam_hfd_host $(BUILD)/test_trc2_microcal_host $(BUILD)/test_moe_tetris_host $(BUILD)/test_decode_z2b_moe_host $(BUILD)/test_predraft_ctrl_host $(BUILD)/test_ytree_cont_host $(BUILD)/test_corpus_suffix_host $(BUILD)/test_longctx_renewal_tree_host $(BUILD)/test_parallel_rsag_host $(BUILD)/test_joint_survival_host $(BUILD)/test_split_overlap_qgrp_host $(BUILD)/test_pdl_moe_redasync_host $(BUILD)/test_rescue_zerounpack_host $(BUILD)/test_prefill_work_split_host $(BUILD)/test_c4c16_draft_graph_host $(BUILD)/libds41_mock.$(SHLIB_EXT)
	@python3 -B scripts/run_tests_parallel.py -j "$(TEST_JOBS)" $(HOST_TESTS)
	@python3 -B scripts/run_tests_parallel.py -j 1 $(SERIAL_HOST_TESTS)

test-pack: $(BUILD)/test_pack
	python3 -B pack/test_pack_roundtrip.py
	python3 -B pack/test_pack_vision_1214.py
	./$(BUILD)/test_pack

test-sim:
	python3 -B -m unittest discover -s sim/tests -v
	python3 -B -m sim.ds41sim calibrate
	python3 -B -m sim.ds41sim study

test-front: $(BUILD)/libds41_mock.$(SHLIB_EXT)
	(cd front && cargo test)

test-all: test-host test-pack test-sim test-front

ASAN_BUILD := $(BUILD)/asan
ASAN_FLAGS  = -std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Wall -Wextra -Werror -Iinclude $(DEPFLAGS)

$(ASAN_BUILD):
	mkdir -p $(ASAN_BUILD)

$(ASAN_BUILD)/host/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(ASAN_FLAGS) -pthread -c $< -o $@

$(ASAN_BUILD)/test_sha256_host: tests/test_sha256_host.cpp $(ASAN_BUILD)/host/src/ds41_glp.o include/ds41_sha256.hpp include/ds41_glp.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_sha256_host.cpp $(ASAN_BUILD)/host/src/ds41_glp.o -o $@

$(ASAN_BUILD)/test_kv_nvme_l2_host: tests/test_kv_nvme_l2_host.cpp include/ds41_kv_nvme_l2.hpp include/ds41_kv_state.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_kv_nvme_l2_host.cpp -o $@

$(ASAN_BUILD)/test_glp_and_embed_host: tests/test_glp_and_embed_host.cpp $(ASAN_BUILD)/host/src/ds41_glp.o include/ds41_glp.hpp include/ds41_sharded_embed.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_glp_and_embed_host.cpp $(ASAN_BUILD)/host/src/ds41_glp.o -o $@

$(ASAN_BUILD)/test_dual_glp_host: $(DUAL_GLP_HOST_DEPS) $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_dual_glp_host.cpp $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o -o $@

$(ASAN_BUILD)/test_vision_host: tests/test_vision_host.cpp $(ASAN_BUILD)/host/vision/ds41_vision_loader.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_engram_prewarm.hpp include/ds41_engram_dedup.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_vision_host.cpp $(ASAN_BUILD)/host/vision/ds41_vision_loader.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o -lpthread -o $@

$(ASAN_BUILD)/test_vision_tp_host: tests/test_vision_tp_host.cpp src/engine/04_net_helpers.cuh $(ASAN_BUILD)/host/vision/ds41_vision_loader.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_vision_roce_bcast.hpp include/ds41_gpu_direct_ring.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_pack.h include/ds41_engram_prewarm.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_vision_tp_host.cpp $(ASAN_BUILD)/host/vision/ds41_vision_loader.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o -lpthread -o $@

$(ASAN_BUILD)/test_vision_vit_mma_host: tests/test_vision_vit_mma_host.cpp include/ds41_fast.h include/ds41_vision_vit_mma.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_vision_vit_mma_host.cpp -o $@

$(ASAN_BUILD)/test_vision_async_host: tests/test_vision_async_host.cpp src/engine/10c_vision_async.cuh src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh src/runtime/37_early_work.cuh $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o vision/ds41_vision.hpp vision/ds41_vision_cpu_ref.hpp include/ds41_sched.hpp include/ds41_vision_job.hpp include/ds41_spec.hpp include/ds41_kv_make_room.hpp include/ds41_vision_inject.hpp include/ds41_vision_tp.hpp include/ds41_startup_agree.hpp include/ds41_fast.h include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_vision_async_host.cpp $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o -lpthread -o $@

$(ASAN_BUILD)/test_vision_dp_auto_host: tests/test_vision_dp_auto_host.cpp include/ds41_vision_dp.hpp include/ds41_vision_job.hpp include/ds41_vision_tp.hpp include/ds41_vision_inject.hpp include/ds41_tp_layout.hpp include/ds41_startup_agree.hpp include/ds41_fast.h include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_vision_dp_auto_host.cpp -o $@

$(ASAN_BUILD)/test_vision_roce_bcast_host: tests/test_vision_roce_bcast_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_vision_roce_bcast.hpp include/ds41_ctrl_fastpath.hpp include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp include/ds41_vision_inject.hpp include/ds41_gb10_affinity.hpp include/ds41_rdma.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_vision_roce_bcast_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_sync_a4_a6_a7_a8_host: tests/test_sync_a4_a6_a7_a8_host.cpp src/engine/06_cluster_mesh.cuh src/runtime/35_slot_state.cuh include/ds41_sync_opt.hpp include/ds41_vision_roce_bcast.hpp include/ds41_ctrl_fastpath.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_sync_a4_a6_a7_a8_host.cpp -o $@

$(ASAN_BUILD)/test_spec_oracle_host: tests/test_spec_oracle_host.cpp include/ds41_config.h include/ds41_spec.hpp include/ds41_spec_oracle.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_spec_oracle_host.cpp -o $@

$(ASAN_BUILD)/test_spec_fork_exact: tests/test_spec_fork_exact.cpp include/ds41_spec_fork_exact.hpp include/ds41_block_verify.hpp include/ds41_sampler.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_spec_fork_exact.cpp -o $@

$(ASAN_BUILD)/test_startup_agree_host: tests/test_startup_agree_host.cpp include/ds41_startup_agree.hpp include/ds41_decode_m32_fast.hpp include/ds41_decode_m192_fast.hpp include/ds41_c1_decode.hpp include/ds41_c1_opt_tree.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_conc_unify.hpp include/ds41_predraft_compact.hpp include/ds41_ced_w2_tiled.cuh include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_dspark_svd_head.cuh include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_pdl_fused_epilogue.cuh include/ds41_prefill_superbatch.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_startup_agree_host.cpp -o $@

$(ASAN_BUILD)/test_default_flags_parity_host: tests/test_default_flags_parity_host.cpp include/ds41_config.h $(PARITY_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_default_flags_parity_host.cpp -o $@

$(ASAN_BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ring4_paired_rs.hpp include/ds41_dense_one_copy.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp | $(ASAN_BUILD)
$(ASAN_BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ring4_opt.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp | $(ASAN_BUILD)
$(ASAN_BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ced_tail_rows.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_prefill_ctrl.hpp include/ds41_prefill_pair_run.hpp | $(ASAN_BUILD)
$(ASAN_BUILD)/test_shipped_defaults_host: tests/test_shipped_defaults_host.cpp include/ds41_ced_tail_rows.hpp include/ds41_first_token.hpp include/ds41_tp3_rank2.hpp include/ds41_prefill_cyclic4_ced.cuh include/ds41_dspark_wait_l2pf.hpp include/ds41_engram_queue_lookahead.hpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_sched.hpp include/ds41_config.h $(PARITY_HEADERS) include/ds41_arm64_wfet.hpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_early_publish.hpp include/ds41_gpu_direct_ring.hpp include/ds41_kv_vmm.hpp include/ds41_l20_ckpt.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_nvme_kv_tier.hpp include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_cancel_park.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_scratch_arena.hpp include/ds41_glp.hpp include/ds41_vision_roce_bcast.hpp include/ds41_sync_opt.hpp include/ds41_vision_tp.hpp include/ds41_vision_dp.hpp include/ds41_vision_vit_mma.hpp include/ds41_vision_job.hpp include/ds41_prefill_ctrl.hpp include/ds41_tp3_moe_2wave.hpp include/ds41_tp2_cross_layer_lookahead.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_shipped_defaults_host.cpp -o $@

$(ASAN_BUILD)/test_sparknet_config_host: tests/test_sparknet_config_host.cpp include/ds41_config.h include/ds41_sparknet_config.hpp include/ds41_rdma.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_sparknet_config_host.cpp -o $@

$(ASAN_BUILD)/test_ring4_hardening_host: $(RING4_HARDENING_DEPS) $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $(RING4_HARDENING_INC) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@
$(ASAN_BUILD)/test_startup_sockets_host: $(STARTUP_SOCKETS_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen -pthread $< -o $@
$(ASAN_BUILD)/test_prefill_ctrl_host: $(PREFILL_CTRL_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen -pthread $< -o $@
$(ASAN_BUILD)/test_ring_fault_latch_host: $(RING_FAULT_LATCH_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen -pthread $< -o $@

$(ASAN_BUILD)/test_roce_gid_host: tests/test_roce_gid_host.cpp include/ds41_roce_gid.hpp include/ds41_rdma.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@

$(ASAN_BUILD)/test_tp3_split_prefill_host: $(TP3_SPLIT_PREFILL_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_scratch_arena_host: tests/test_scratch_arena_host.cpp include/ds41_scratch_arena.hpp include/ds41_moe_w2_geom.hpp include/ds41_tp_layout.hpp include/ds41_longctx_decode.hpp include/ds41_config.h include/ds41_engram_dedup.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_scratch_arena_host.cpp -o $@

$(ASAN_BUILD)/test_engram_sp_dedup_host: tests/test_engram_sp_dedup_host.cpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_engram_dedup.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_engram_sp_dedup_host.cpp -o $@

$(ASAN_BUILD)/test_multislot_sync_a1_a3_host: tests/test_multislot_sync_a1_a3_host.cpp $(MULTISLOT_SYNC_HOST_HDRS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_multislot_sync_a1_a3_host.cpp -o $@

$(ASAN_BUILD)/test_graph_seam_overlap_host: tests/test_graph_seam_overlap_host.cpp $(GRAPH_SEAM_OVERLAP_HOST_HDRS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_graph_seam_overlap_host.cpp -o $@

$(ASAN_BUILD)/test_gpu_direct_ring_host: tests/test_gpu_direct_ring_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_arm64_wfet.hpp include/ds41_gpu_direct_ring.hpp include/ds41_sched_fifo_guard.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_gpu_direct_ring_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_c1_wake_kvsearch_host: tests/test_c1_wake_kvsearch_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_sched_fifo_guard.hpp include/ds41_longctx_decode.hpp include/ds41_decode_graph.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_c1_wake_kvsearch_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_ring4_ag_host: tests/test_ring4_ag_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_ring4_ag_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@
$(ASAN_BUILD)/test_ring4_paired_rs_host: $(RING4_PAIRED_RS_HOST_DEPS) $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_direct_mr_lpt_host: tests/test_direct_mr_lpt_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_wormhole_roce.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_direct_mr_lpt_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_prefix_resume_host: tests/test_prefix_resume_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_prefix_resume_host.cpp -o $@

$(ASAN_BUILD)/test_prefix_image_host: tests/test_prefix_image_host.cpp include/ds41_glp.hpp include/ds41_prefix_image.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_prefix_image_host.cpp -o $@

$(ASAN_BUILD)/test_prefix_gate_host: tests/test_prefix_gate_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_prefix_gate_host.cpp -o $@

$(ASAN_BUILD)/test_prefix_micro_cont_host: tests/test_prefix_micro_cont_host.cpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_image.hpp include/ds41_glp.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_prefix_micro_cont_host.cpp -o $@

$(ASAN_BUILD)/test_cached_triple_trap_host: tests/test_cached_triple_trap_host.cpp include/ds41_decode_graph.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_image.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_cached_triple_trap_host.cpp -o $@

$(ASAN_BUILD)/test_l20_ckpt_host: tests/test_l20_ckpt_host.cpp include/ds41_l20_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_tp_layout.hpp include/ds41_prefill_pingpong.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_l20_ckpt_host.cpp -o $@

$(ASAN_BUILD)/test_kept_end_host: tests/test_kept_end_host.cpp include/ds41_kept_end.hpp include/ds41_l20_ckpt.hpp include/ds41_pre_think_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_config.h src/runtime/35c_kept_end.cuh src/engine/10_step_common.cuh src/engine/12_step_tp4.cuh src/engine/14_c_api.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_kept_end_host.cpp -o $@

$(ASAN_BUILD)/test_pre_think_ckpt_host: tests/test_pre_think_ckpt_host.cpp include/ds41_pre_think_ckpt.hpp include/ds41_prefix_resume.hpp include/ds41_prefix_limits.hpp include/ds41_spec.hpp include/ds41_startup_agree.hpp include/ds41_sync_opt.hpp include/ds41_tp_layout.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_pre_think_ckpt_host.cpp -o $@

$(ASAN_BUILD)/test_nvme_kv_host: tests/test_nvme_kv_host.cpp include/ds41_nvme_kv_tier.hpp include/ds41_nvme_kv_store.hpp include/ds41_kv_nvme_l2.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_nvme_kv_host.cpp -o $@

$(ASAN_BUILD)/test_prefix_share_host: $(PREFIX_SHARE_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen $< -o $@

$(ASAN_BUILD)/test_prefix_branches_host: $(PREFIX_BRANCHES_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen $< -o $@

$(ASAN_BUILD)/test_prefix_inflight_host: $(PREFIX_INFLIGHT_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_followup_pass_host: tests/test_followup_pass_host.cpp include/ds41_followup_pass.hpp include/ds41_dual_glp.hpp include/ds41_sched.hpp include/ds41_prefix_resume.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_prefix_split_host: tests/test_prefix_split_host.cpp include/ds41_prefix_split.hpp include/ds41_prefill_forecast.hpp include/ds41_decode_share.hpp include/ds41_tp1_layer_major.hpp include/ds41_reuse_cost.hpp include/ds41_sched.hpp include/ds41_shared_prefill.hpp include/ds41_prefix_resume.hpp include/ds41_prefix_cancel_park.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_prefix_cancel_park_host: tests/test_prefix_cancel_park_host.cpp include/ds41_prefix_cancel_park.hpp include/ds41_prefix_resume.hpp include/ds41_force_prefill_fast.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_prefix_cancel_park_host.cpp -o $@

$(ASAN_BUILD)/test_spec_and_park: tests/test_spec_and_park.cpp include/ds41_block_verify.hpp include/ds41_spec.hpp include/ds41_fast.h include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_spec_and_park.cpp -o $@

$(ASAN_BUILD)/test_numeric_guard_host: $(NUMERIC_GUARD_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_winner_guard_host: $(WINNER_GUARD_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_max_slots_128_host: $(MAX_SLOTS_128_DEPS) $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_max_slots_128_host.cpp $(ASAN_BUILD)/host/src/mock_engine.o $(ASAN_BUILD)/host/src/ds41_glp.o -o $@

$(ASAN_BUILD)/test_cold_ctrl_pp_host: $(COLD_CTRL_PP_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_cold_ctrl_pp_host.cpp -o $@
$(ASAN_BUILD)/test_packed_ag_autoseed_host: $(PACKED_AG_AUTOSEED_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_packed_ag_autoseed_host.cpp -o $@

$(ASAN_BUILD)/test_active128_wire_v2_host: $(ACTIVE128_WIRE_V2_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_active128_wire_v2_host.cpp -o $@

$(ASAN_BUILD)/test_active128_e2e_host: $(ACTIVE128_E2E_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_active128_e2e_host.cpp -o $@

$(ASAN_BUILD)/test_active128_graph_host: $(ACTIVE128_GRAPH_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_active128_graph_host.cpp -o $@

$(ASAN_BUILD)/test_wide_moe_overlap_host: $(WIDE_MOE_OVERLAP_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_wide_moe_overlap_host.cpp -o $@

$(ASAN_BUILD)/test_m193_wide_fast_host: $(M193_WIDE_FAST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_m193_wide_fast_host.cpp -o $@

$(ASAN_BUILD)/test_p5p6_small_moe_host: $(P5P6_SMALL_MOE_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_p5p6_small_moe_host.cpp -o $@
$(ASAN_BUILD)/test_prefill_slice_host: $(PREFILL_SLICE_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen tests/test_prefill_slice_host.cpp -o $@

$(ASAN_BUILD)/test_prefill_srtf_host: $(PREFILL_SRTF_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_ultralong_isolation_host: $(ULTRALONG_ISOLATION_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_engram_queue_lookahead_host: $(ENGRAM_QUEUE_LOOKAHEAD_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_l2pf_windows_host: tests/test_l2pf_windows_host.cpp include/ds41_l2pf_windows.hpp include/ds41_dspark_wait_l2pf.hpp include/ds41_sharded_reads.cuh include/ds41_tp_policy.hpp include/ds41_early_work.hpp include/ds41_tp_layout.hpp include/ds41_router_l2_prefetch.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_l2pf_windows_host.cpp -o $@
$(ASAN_BUILD)/test_page_kinds_host: tests/test_page_kinds_host.cpp include/ds41_page_kinds.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_page_kinds_host.cpp -o $@
$(ASAN_BUILD)/test_m32_fast_host: tests/test_m32_fast_host.cpp include/ds41_decode_m32_fast.hpp include/ds41_c1_decode.hpp include/ds41_decode_fused.cuh include/ds41_decode_evict_first.hpp include/ds41_decode_moe_lpt.cuh include/ds41_moe_w2_geom.hpp include/ds41_sharded_reads.cuh include/ds41_config.h include/ds41_tp_layout.hpp src/runtime/25_attention.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_m32_fast_host.cpp -o $@
$(ASAN_BUILD)/test_engram_draft_lanes_host: $(DRAFT_LANES_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@
$(ASAN_BUILD)/test_decode_evict_first_host: tests/test_decode_evict_first_host.cpp include/ds41_decode_evict_first.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_b1_slab_engram_host: tests/test_b1_slab_engram_host.cpp include/ds41_decode_attn_swa.hpp include/ds41_engram_draft_prefetch.hpp include/ds41_pinned_mlock.hpp include/ds41_config.h include/ds41_decode_graph.hpp include/ds41_tp2_cold_shield.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_rdma_ro_host: tests/test_rdma_ro_host.cpp include/ds41_rdma_relaxed_ordering.hpp include/ds41_gpu_direct_ring.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_engram_stall_host: tests/test_engram_stall_host.cpp include/ds41_engram_stall_log.hpp include/ds41_engram_read_rings.hpp include/ds41_engram_uring.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_engram_stall_host.cpp -o $@

$(ASAN_BUILD)/test_m192_fast_host: tests/test_m192_fast_host.cpp include/ds41_decode_m192_fast.hpp include/ds41_conc_unify.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_tp_layout.hpp include/ds41_profiled_budget.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_m192_fast_host.cpp -o $@
$(ASAN_BUILD)/test_force_prefill_fast_host: tests/test_force_prefill_fast_host.cpp include/ds41_force_prefill_fast.hpp include/ds41_prefix_resume.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_csa2_cert_tracker.hpp include/ds41_config.h src/runtime/23_cqsp_comm.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_force_prefill_fast_host.cpp -o $@

$(ASAN_BUILD)/test_early_publish_host: tests/test_early_publish_host.cpp include/ds41_early_publish.hpp include/ds41_fast.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_early_publish_host.cpp -o $@

$(ASAN_BUILD)/test_first_token_host: tests/test_first_token_host.cpp include/ds41_first_token.hpp include/ds41_spec.hpp include/ds41_tp_policy.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_first_token_host.cpp -o $@

$(ASAN_BUILD)/test_cached_ttft_fastpath_host: tests/test_cached_ttft_fastpath_host.cpp include/ds41_first_token.hpp include/ds41_prompt_lookup.hpp include/ds41_edit_copy.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_cached_ttft_fastpath_host.cpp -o $@

$(ASAN_BUILD)/test_mhc_side_stream_host: tests/test_mhc_side_stream_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_mhc_side_stream_host.cpp -o $@

$(ASAN_BUILD)/test_c1_tap_lpt_host: tests/test_c1_tap_lpt_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_decode_moe_lpt.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_c1_tap_lpt_host.cpp -o $@

$(ASAN_BUILD)/test_mhc_sharded_host: tests/test_mhc_sharded_host.cpp include/ds41_mhc_sharded.hpp include/ds41_tp_policy.hpp include/ds41_tp_layout.hpp include/ds41_moe_w2_geom.hpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_mhc_sharded_host.cpp -o $@

$(ASAN_BUILD)/test_mhc_host: tests/test_mhc_host.cpp include/ds41_mhc_behind_ar.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_mhc_host.cpp -o $@

$(ASAN_BUILD)/test_c1_tree_cost_v2_host: tests/test_c1_tree_cost_v2_host.cpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_routing_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_decode.hpp include/ds41_tp3_cost_scale.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_c1_tree_cost_v2_host.cpp -o $@

$(ASAN_BUILD)/test_dspark_adapt_blk_host: tests/test_dspark_adapt_blk_host.cpp tests/dspark_accept_replay.inc include/ds41_dspark_adapt_blk.hpp include/ds41_dspark_tile.hpp include/ds41_plan_before_draft.hpp include/ds41_conc_unify.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_predraft_compact.hpp include/ds41_profiled_budget.hpp include/ds41_prompt_lookup.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_prompt_lookup_host: tests/test_prompt_lookup_host.cpp include/ds41_prompt_lookup.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_prompt_lookup_host.cpp -o $@
$(ASAN_BUILD)/test_edit_copy_host: tests/test_edit_copy_host.cpp tests/edit_copy_toy.hpp src/engine/14_c_api.cuh include/ds41_edit_copy.hpp include/ds41_kv_layout.hpp include/ds41_fast.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_edit_copy_host.cpp -o $@
$(ASAN_BUILD)/test_editcopy_multisplit_dp_host: tests/test_editcopy_multisplit_dp_host.cpp tests/edit_copy_toy.hpp include/ds41_edit_copy_multisplit.hpp include/ds41_edit_copy.hpp include/ds41_profiled_budget.hpp include/ds41_kv_layout.hpp include/ds41_fast.h src/engine/12_step_tp4.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_editcopy_multisplit_dp_host.cpp -o $@

$(ASAN_BUILD)/test_c1_union_tree_host: tests/test_c1_union_tree_host.cpp tests/edit_copy_toy.hpp include/ds41_c1_union_tree.hpp include/ds41_copy_compete.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_edit_copy_multisplit.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_fork_wire.hpp include/ds41_kv_layout.hpp include/ds41_sampler.hpp src/engine/12_step_tp4.cuh src/engine/10_step_common.cuh src/engine/06_cluster_mesh.cuh src/runtime/21_kv_pool.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_c1_union_tree_host.cpp -o $@
$(ASAN_BUILD)/test_staged_swa_long_copy_host: tests/test_staged_swa_long_copy_host.cpp tests/edit_copy_toy.hpp include/ds41_staged_swa.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_decode_graph.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_staged_swa_long_copy_host.cpp -o $@
$(ASAN_BUILD)/test_copy_compete_host: tests/test_copy_compete_host.cpp tests/edit_copy_toy.hpp include/ds41_copy_compete.hpp include/ds41_edit_copy.hpp include/ds41_staged_swa.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_prompt_lookup.hpp include/ds41_spec.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_copy_compete_host.cpp -o $@

$(ASAN_BUILD)/test_cold_prefill_bundle_host: tests/test_cold_prefill_bundle_host.cpp include/ds41_cold_prefill_opt.hpp include/ds41_csa2_cert_tracker.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_cold_prefill_bundle_host.cpp -o $@
$(ASAN_BUILD)/test_wide_verify_host: tests/test_wide_verify_host.cpp tests/edit_copy_toy.hpp include/ds41_wide_verify.hpp include/ds41_edit_copy.hpp include/ds41_prompt_lookup.hpp include/ds41_ctrl_fastpath.hpp include/ds41_kv_layout.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_wide_verify_host.cpp -o $@

$(ASAN_BUILD)/test_plan_before_draft_host: tests/test_plan_before_draft_host.cpp include/ds41_plan_before_draft.hpp include/ds41_dspark_tile.hpp include/ds41_profiled_budget.hpp include/ds41_predraft_compact.hpp include/ds41_conc_unify.hpp include/ds41_edit_copy.hpp include/ds41_staged_swa.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_plan_before_draft_host.cpp -o $@

$(ASAN_BUILD)/test_copy_step_host: $(COPY_STEP_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(COPY_STEP_GEN) $< -o $@

$(ASAN_BUILD)/test_c1_adaptive_depth_host: tests/test_c1_adaptive_depth_host.cpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_opt_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_decode.hpp include/ds41_tp3_cost_scale.hpp include/ds41_prompt_lookup.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_block_verify.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_c1_adaptive_depth_host.cpp -o $@

$(ASAN_BUILD)/test_dspark_m3_pdl_host: tests/test_dspark_m3_pdl_host.cpp include/ds41_dspark_moe_m3_pdl.hpp include/ds41_gpu_direct_ring.hpp include/ds41_startup_agree.hpp include/ds41_config.h include/ds41_pack.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_dspark_m3_pdl_host.cpp -o $@

$(ASAN_BUILD)/test_w1w3_engram_host: tests/test_w1w3_engram_host.cpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_engram_dedup.hpp include/ds41_prefill_moe_tma.cuh include/ds41_prefill_tma.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_w1w3_engram_host.cpp -o $@

$(ASAN_BUILD)/test_paired_32k_w1w3_host: tests/test_paired_32k_w1w3_host.cpp include/ds41_prefill_w1w3_pipe.cuh include/ds41_pp_profile_stages.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_w1w3_pipe_sched_host: tests/test_w1w3_pipe_sched_host.cpp include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_pingpong.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_p2_tail_absorb_host: tests/test_p2_tail_absorb_host.cpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_prefill_w2_group.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_prefill_pair_run.hpp include/ds41_engram_p32k_double_buf.hpp include/ds41_sched.hpp include/ds41_startup_agree.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_w2_quarters_host: tests/test_w2_quarters_host.cpp tests/w2_group_reference.hpp include/ds41_prefill_w2_group.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_prefill_router_schedule_host: tests/test_prefill_router_schedule_host.cpp include/ds41_prefill_router_schedule.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_dspark_indexed_seed_host: tests/test_dspark_indexed_seed_host.cpp include/ds41_config.h include/ds41_packed_sp_gather.hpp src/runtime/30_dspark_window.cuh src/runtime/32_dspark_draft.cuh | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_engram_p32k_double_buf_host: tests/test_engram_p32k_double_buf_host.cpp include/ds41_engram_p32k_double_buf.hpp include/ds41_engram_hot_cache.hpp include/ds41_tp1_layer_major.hpp include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_prefill_w2_direct_mr_plan.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@

$(ASAN_BUILD)/test_wfet_gumbel_host: tests/test_wfet_gumbel_host.cpp include/ds41_arm64_wfet.hpp include/ds41_sampler.hpp include/ds41_block_verify.hpp include/ds41_cert_head_tc.hpp include/ds41_gumbel_top8_switch.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_wfet_gumbel_host.cpp -o $@

$(ASAN_BUILD)/test_core: tests/test_core.cpp $(ASAN_BUILD)/host/src/cpu_ref_layer.o include/ds41_config.h include/ds41_sampler.hpp include/ds41_kv_state.hpp include/ds41_spec.hpp include/ds41_sched.hpp include/ds41_cpu_ref.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_core.cpp $(ASAN_BUILD)/host/src/cpu_ref_layer.o -o $@

$(ASAN_BUILD)/test_w4_wpr_dualconf_host: tests/test_w4_wpr_dualconf_host.cpp include/ds41_c1_routing_tree.hpp include/ds41_hybrid_toprace.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_sampler.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_w4_wpr_dualconf_host.cpp -o $@

$(ASAN_BUILD)/test_dspark_k7_protect_host: tests/test_dspark_k7_protect_host.cpp $(P41C_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_c2t_calibrator_host: tests/test_c2t_calibrator_host.cpp include/ds41_c1_routing_tree.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_gumbel_top8_switch.hpp include/ds41_startup_agree.hpp include/ds41_sampler.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) tests/test_c2t_calibrator_host.cpp -o $@

$(ASAN_BUILD)/test_c1_opt_tree_host: tests/test_c1_opt_tree_host.cpp include/ds41_c1_opt_tree.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_prompt_lookup.hpp include/ds41_block_verify.hpp include/ds41_spec.hpp include/ds41_spec_fork_exact.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_c1_margin_planner_host: tests/test_c1_margin_planner_host.cpp include/ds41_step_forecast.hpp include/ds41_c1_routing_tree.hpp include/ds41_request_spec_state.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_greedy_tree_v2_host: tests/test_greedy_tree_v2_host.cpp include/ds41_c1_opt_tree.hpp include/ds41_c1_routing_tree.hpp include/ds41_c1_adaptive_depth.hpp include/ds41_c1_tree_cost_v2.hpp include/ds41_c1_decode.hpp include/ds41_lmhead_g16.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_fork_evict_tailnorm_host: tests/test_fork_evict_tailnorm_host.cpp include/ds41_fork_slot_reserve.hpp include/ds41_spec.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_idx_split_host: tests/test_idx_split_host.cpp include/ds41_decode_graph.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_prefill_dense_persist_host: tests/test_prefill_dense_persist_host.cpp $(PREFILL_DENSE_PERSIST_HDRS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_w4_swa_boundary_host: tests/test_w4_swa_boundary_host.cpp include/ds41_prefill_swa_boundary.hpp include/ds41_tp_layout.hpp include/ds41_prefill_w2_dual_mb_plan.hpp include/ds41_prefill_cdfp16_gate.hpp include/ds41_prefill_w2_cdfp16_plan.hpp include/ds41_prefill_w2_reuse_policy.hpp include/ds41_startup_agree.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_csa2_indexer_host: tests/test_csa2_indexer_host.cpp include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_gpu_direct_ring.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_kv_vmm_host: $(KV_VMM_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@

$(ASAN_BUILD)/test_csa2_groups_host: $(CSA2_GROUPS_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_prop_idx_cta_host: $(PROP_IDX_CTA_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_lmhead_g16_host: tests/test_lmhead_g16_host.cpp $(LMHEAD_G16_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_dspark_head_g16_host: tests/test_dspark_head_g16_host.cpp include/ds41_dspark_head_g16.hpp $(LMHEAD_G16_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_draft_vocab_host: tests/test_draft_vocab_host.cpp $(DRAFT_VOCAB_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_l2pin_draftvocab_fix_host: tests/test_l2pin_draftvocab_fix_host.cpp include/ds41_prefill_w2_l2reuse_plan.hpp $(DRAFT_VOCAB_HEADERS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_token_filter_host: $(TOKEN_FILTER_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen $< -o $@

$(ASAN_BUILD)/test_filtered_spec_unlock_host: $(FILTERED_SPEC_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(FILTERED_SPEC_GEN) $< -o $@

$(ASAN_BUILD)/test_tp3_routing_host: $(TP3_ROUTING_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp3_shard_oracle_host: $(TP3_ORACLE_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@
$(ASAN_BUILD)/test_tp3_rank2_host: $(TP3_RANK2_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@
$(ASAN_BUILD)/test_tp3_cyclic3_ced_host: $(TP3_CYCLIC3_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_ring3_host: tests/test_ring3_host.cpp tests/ring3_fabric.hpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread tests/test_ring3_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_ring4_opt_host: $(RING4_OPT_HOST_DEPS) $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_tp3_moe_2wave_host: $(TP3_MOE_2WAVE_HOST_DEPS) $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@
$(ASAN_BUILD)/test_tp3_vision_roce_host: $(TP3_VISION_ROCE_HOST_DEPS) $(ASAN_BUILD)/host/src/gpu_direct_ring.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(TP3_VISION_ROCE_GEN) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_tp2_layout_host: tests/test_tp2_layout_host.cpp include/ds41_inline_w2_scales.hpp include/ds41_prefill_paired_32k.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_tp_weight_check.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp2_ring_host: tests/test_tp2_ring_host.cpp $(ASAN_BUILD)/host/src/gpu_direct_ring.o include/ds41_gpu_direct_ring.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/gpu_direct_ring.o -o $@

$(ASAN_BUILD)/test_tp2_kernels_host: tests/test_tp2_kernels_host.cpp include/ds41_tp2_split_moe.cuh include/ds41_inline_w2_scales.hpp include/ds41_moe_w2_geom.hpp include/ds41_lmhead_g16_rt.hpp include/ds41_dspark_head_g16.hpp include/ds41_mhc_sharded.hpp include/ds41_sharded_reads.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp2_nvme_cache_host: tests/test_tp2_nvme_cache_host.cpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp2_budget_and_plan_host: tests/test_tp2_budget_and_plan_host.cpp $(ASAN_BUILD)/host/src/pack_vmm_loader.o include/ds41_tp2_memory_budget.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/pack_vmm_loader.o -o $@

$(ASAN_BUILD)/test_tp2_stage_a_runtime_host: tests/test_tp2_stage_a_runtime_host.cpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp4_runtime.hpp include/ds41_startup_agree.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_memory_budget.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp12_wave2_green_host: tests/test_tp12_wave2_green_host.cpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp4_runtime.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp2_nvme_uring.hpp include/ds41_mhc_sharded.hpp include/ds41_early_work.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp2_l5_rebal_host: tests/test_tp2_l5_rebal_host.cpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_vision_rank1.hpp include/ds41_vision_job.hpp include/ds41_vision_dp.hpp include/ds41_tp4_runtime.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp2_stage_a_engine_host: tests/test_tp2_stage_a_engine_host.cpp include/ds41_startup_agree.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_memory_budget.hpp include/ds41_tp_layout.hpp include/ds41_tp_policy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp2_w1_memory_host: tests/test_tp2_w1_memory_host.cpp $(ASAN_BUILD)/host/src/gb10_display_carveout.o $(ASAN_BUILD)/host/src/vision_nvme_offload.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o include/ds41_gb10_display_carveout.hpp include/ds41_packed_bf16.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_memory_budget.hpp include/ds41_vision_nvme_offload.hpp include/ds41_vmm_loader.hpp include/ds41_page_kinds.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/gb10_display_carveout.o $(ASAN_BUILD)/host/src/vision_nvme_offload.o $(ASAN_BUILD)/host/src/pack_vmm_loader.o -ldl -o $@

$(ASAN_BUILD)/test_tp2_w2_nvme_engram_host: tests/test_tp2_w2_nvme_engram_host.cpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_engram_hot_cache.hpp include/ds41_engram_rowcache_4way.hpp include/ds41_engram_uring.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_tp2_split_moe.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_waveD_router_pred_host: $(WAVED_ROUTER_PRED_HOST_DEPS) $(ASAN_BUILD)/host/src/tp2_expert_offload.o $(ASAN_BUILD)/host/src/cpu_ref_layer.o | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o $(ASAN_BUILD)/host/src/cpu_ref_layer.o -o $@

$(ASAN_BUILD)/test_tp2_w3_sched_spec_host: tests/test_tp2_w3_sched_spec_host.cpp include/ds41_c1_dinkelbach.hpp include/ds41_packed_short_prefill.hpp include/ds41_prefill_slice.hpp include/ds41_tp2_dynamic_k.hpp include/ds41_tp2_knapsack_k.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp2_w4_kernels_roce_host: tests/test_tp2_w4_kernels_roce_host.cpp include/ds41_decode_graph.hpp include/ds41_ptx_l2_hints.cuh include/ds41_roce_td_verbs.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< -o $@

$(ASAN_BUILD)/test_tp2_cold_shield_host: $(TP2_COLD_SHIELD_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_tp2_compact_slot_host: tests/test_tp2_compact_slot_host.cpp tests/tp2_sim_pool.hpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_compact_slot.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp2_lookahead_host: tests/test_tp2_lookahead_host.cpp tests/tp2_sim_pool.hpp $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp2_compact_slot.hpp include/ds41_tp2_experts_format.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_cross_layer_lookahead.hpp include/ds41_tp2_nvme_uring.hpp include/ds41_nvme_router_pred.hpp include/ds41_tp2_split_moe.cuh include/ds41_tp4_runtime.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp1_layer_major_host: tests/test_tp1_layer_major_host.cpp include/ds41_prefill_mhc_direct_ag.cuh tests/tp2_sim_pool.hpp $(BUILD)/gen/tp1_layer_major_host.inc $(ASAN_BUILD)/host/src/tp2_expert_offload.o include/ds41_tp1_layer_major.hpp include/ds41_tp2_expert_cache.hpp include/ds41_tp2_nvme_proxy.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen -pthread $< $(ASAN_BUILD)/host/src/tp2_expert_offload.o -o $@

$(ASAN_BUILD)/test_tp1_csr_first_host: tests/test_tp1_csr_first_host.cpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp_policy.hpp include/ds41_config.h | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_shared_prefill_host: $(SHARED_PREFILL_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_ced_tail_rows_host: $(CED_TAIL_ROWS_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen $< -o $@

$(ASAN_BUILD)/test_decode_share_host: $(DECODE_SHARE_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen $< -o $@

$(ASAN_BUILD)/test_decode_turns_host: tests/test_decode_turns_host.cpp include/ds41_decode_turns.hpp | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) $< -o $@

$(ASAN_BUILD)/test_ced_engram_host: $(CED_ENGRAM_HOST_DEPS) | $(ASAN_BUILD)
	$(CXX) $(ASAN_FLAGS) -I$(BUILD)/gen -pthread tests/test_ced_engram_host.cpp -o $@

ASAN_BINS := \
	$(ASAN_BUILD)/test_ced_engram_host \
	$(ASAN_BUILD)/test_tp2_layout_host \
	$(ASAN_BUILD)/test_tp2_ring_host \
	$(ASAN_BUILD)/test_tp2_kernels_host \
	$(ASAN_BUILD)/test_tp2_nvme_cache_host \
	$(ASAN_BUILD)/test_tp2_budget_and_plan_host \
	$(ASAN_BUILD)/test_tp2_stage_a_runtime_host \
	$(ASAN_BUILD)/test_tp12_wave2_green_host \
	$(ASAN_BUILD)/test_tp2_l5_rebal_host \
	$(ASAN_BUILD)/test_tp2_stage_a_engine_host \
	$(ASAN_BUILD)/test_tp2_w1_memory_host \
	$(ASAN_BUILD)/test_tp2_w2_nvme_engram_host \
	$(ASAN_BUILD)/test_waveD_router_pred_host \
	$(ASAN_BUILD)/test_tp1_layer_major_host \
	$(ASAN_BUILD)/test_tp1_csr_first_host \
	$(ASAN_BUILD)/test_shared_prefill_host \
	$(ASAN_BUILD)/test_ced_tail_rows_host \
	$(ASAN_BUILD)/test_decode_share_host \
	$(ASAN_BUILD)/test_decode_turns_host \
	$(ASAN_BUILD)/test_tp2_w3_sched_spec_host \
	$(ASAN_BUILD)/test_tp2_w4_kernels_roce_host \
	$(ASAN_BUILD)/test_tp2_cold_shield_host \
	$(ASAN_BUILD)/test_tp2_compact_slot_host \
	$(ASAN_BUILD)/test_tp2_lookahead_host \
	$(ASAN_BUILD)/test_ring3_host \
	$(ASAN_BUILD)/test_tp3_moe_2wave_host \
	$(ASAN_BUILD)/test_tp3_vision_roce_host \
	$(ASAN_BUILD)/test_ring4_opt_host \
	$(ASAN_BUILD)/test_tp3_routing_host \
	$(ASAN_BUILD)/test_tp3_shard_oracle_host \
	$(ASAN_BUILD)/test_tp3_rank2_host \
	$(ASAN_BUILD)/test_tp3_cyclic3_ced_host \
	$(ASAN_BUILD)/test_lmhead_g16_host \
	$(ASAN_BUILD)/test_dspark_head_g16_host \
	$(ASAN_BUILD)/test_draft_vocab_host \
	$(ASAN_BUILD)/test_l2pin_draftvocab_fix_host \
	$(ASAN_BUILD)/test_token_filter_host \
	$(ASAN_BUILD)/test_filtered_spec_unlock_host \
	$(ASAN_BUILD)/test_sha256_host \
	$(ASAN_BUILD)/test_kv_nvme_l2_host \
	$(ASAN_BUILD)/test_glp_and_embed_host \
	$(ASAN_BUILD)/test_dual_glp_host \
	$(ASAN_BUILD)/test_vision_host \
	$(ASAN_BUILD)/test_vision_tp_host \
	$(ASAN_BUILD)/test_vision_vit_mma_host \
	$(ASAN_BUILD)/test_vision_async_host \
	$(ASAN_BUILD)/test_vision_dp_auto_host \
	$(ASAN_BUILD)/test_vision_roce_bcast_host \
	$(ASAN_BUILD)/test_sync_a4_a6_a7_a8_host \
	$(ASAN_BUILD)/test_spec_oracle_host \
	$(ASAN_BUILD)/test_spec_fork_exact \
	$(ASAN_BUILD)/test_startup_agree_host \
	$(ASAN_BUILD)/test_default_flags_parity_host \
	$(ASAN_BUILD)/test_shipped_defaults_host \
	$(ASAN_BUILD)/test_sparknet_config_host \
	$(ASAN_BUILD)/test_ring4_hardening_host \
	$(ASAN_BUILD)/test_startup_sockets_host \
	$(ASAN_BUILD)/test_prefill_ctrl_host \
	$(ASAN_BUILD)/test_ring_fault_latch_host \
	$(ASAN_BUILD)/test_roce_gid_host \
	$(ASAN_BUILD)/test_scratch_arena_host \
	$(ASAN_BUILD)/test_tp3_split_prefill_host \
	$(ASAN_BUILD)/test_engram_sp_dedup_host \
	$(ASAN_BUILD)/test_multislot_sync_a1_a3_host \
	$(ASAN_BUILD)/test_graph_seam_overlap_host \
	$(ASAN_BUILD)/test_gpu_direct_ring_host \
	$(ASAN_BUILD)/test_c1_wake_kvsearch_host \
	$(ASAN_BUILD)/test_ring4_ag_host \
	$(ASAN_BUILD)/test_ring4_paired_rs_host \
	$(ASAN_BUILD)/test_direct_mr_lpt_host \
	$(ASAN_BUILD)/test_prefix_resume_host \
	$(ASAN_BUILD)/test_prefix_cancel_park_host \
	$(ASAN_BUILD)/test_prefix_split_host \
	$(ASAN_BUILD)/test_followup_pass_host \
	$(ASAN_BUILD)/test_prefix_share_host \
	$(ASAN_BUILD)/test_prefix_branches_host \
	$(ASAN_BUILD)/test_prefix_inflight_host \
	$(ASAN_BUILD)/test_prefix_gate_host \
	$(ASAN_BUILD)/test_prefix_micro_cont_host \
	$(ASAN_BUILD)/test_cached_triple_trap_host \
	$(ASAN_BUILD)/test_l20_ckpt_host \
	$(ASAN_BUILD)/test_kept_end_host \
	$(ASAN_BUILD)/test_pre_think_ckpt_host \
	$(ASAN_BUILD)/test_prefix_image_host \
	$(ASAN_BUILD)/test_nvme_kv_host \
	$(ASAN_BUILD)/test_spec_and_park \
	$(ASAN_BUILD)/test_mhc_side_stream_host \
	$(ASAN_BUILD)/test_c1_tap_lpt_host \
	$(ASAN_BUILD)/test_mhc_sharded_host \
	$(ASAN_BUILD)/test_l2pf_windows_host \
	$(ASAN_BUILD)/test_page_kinds_host \
	$(ASAN_BUILD)/test_m32_fast_host \
	$(ASAN_BUILD)/test_m192_fast_host \
	$(ASAN_BUILD)/test_engram_stall_host \
	$(ASAN_BUILD)/test_engram_draft_lanes_host \
	$(ASAN_BUILD)/test_decode_evict_first_host \
	$(ASAN_BUILD)/test_b1_slab_engram_host \
	$(ASAN_BUILD)/test_rdma_ro_host \
	$(ASAN_BUILD)/test_force_prefill_fast_host \
	$(ASAN_BUILD)/test_early_publish_host \
	$(ASAN_BUILD)/test_first_token_host \
	$(ASAN_BUILD)/test_cached_ttft_fastpath_host \
	$(ASAN_BUILD)/test_numeric_guard_host \
	$(ASAN_BUILD)/test_winner_guard_host \
	$(ASAN_BUILD)/test_max_slots_128_host \
	$(ASAN_BUILD)/test_cold_ctrl_pp_host \
	$(ASAN_BUILD)/test_packed_ag_autoseed_host \
	$(ASAN_BUILD)/test_active128_wire_v2_host \
	$(ASAN_BUILD)/test_active128_e2e_host \
	$(ASAN_BUILD)/test_active128_graph_host \
	$(ASAN_BUILD)/test_wide_moe_overlap_host \
	$(ASAN_BUILD)/test_m193_wide_fast_host \
	$(ASAN_BUILD)/test_p5p6_small_moe_host \
	$(ASAN_BUILD)/test_prefill_slice_host \
	$(ASAN_BUILD)/test_engram_queue_lookahead_host \
	$(ASAN_BUILD)/test_prefill_srtf_host \
	$(ASAN_BUILD)/test_ultralong_isolation_host \
	$(ASAN_BUILD)/test_paired_32k_w1w3_host \
	$(ASAN_BUILD)/test_w1w3_pipe_sched_host \
	$(ASAN_BUILD)/test_p2_tail_absorb_host \
	$(ASAN_BUILD)/test_w2_quarters_host \
	$(ASAN_BUILD)/test_prefill_router_schedule_host \
	$(ASAN_BUILD)/test_dspark_indexed_seed_host \
	$(ASAN_BUILD)/test_engram_p32k_double_buf_host \
	$(ASAN_BUILD)/test_mhc_host \
	$(ASAN_BUILD)/test_c1_tree_cost_v2_host \
	$(ASAN_BUILD)/test_prompt_lookup_host \
	$(ASAN_BUILD)/test_edit_copy_host \
	$(ASAN_BUILD)/test_editcopy_multisplit_dp_host \
	$(ASAN_BUILD)/test_c1_union_tree_host \
	$(ASAN_BUILD)/test_staged_swa_long_copy_host \
	$(ASAN_BUILD)/test_cold_prefill_bundle_host \
	$(ASAN_BUILD)/test_wide_verify_host \
	$(ASAN_BUILD)/test_copy_compete_host \
	$(ASAN_BUILD)/test_plan_before_draft_host \
	$(ASAN_BUILD)/test_copy_step_host \
	$(ASAN_BUILD)/test_dspark_adapt_blk_host \
	$(ASAN_BUILD)/test_c1_adaptive_depth_host \
	$(ASAN_BUILD)/test_w4_wpr_dualconf_host \
	$(ASAN_BUILD)/test_dspark_m3_pdl_host \
	$(ASAN_BUILD)/test_c2t_calibrator_host \
	$(ASAN_BUILD)/test_c1_opt_tree_host \
	$(ASAN_BUILD)/test_c1_margin_planner_host \
	$(ASAN_BUILD)/test_fork_evict_tailnorm_host \
	$(ASAN_BUILD)/test_idx_split_host \
	$(ASAN_BUILD)/test_greedy_tree_v2_host \
	$(ASAN_BUILD)/test_dspark_k7_protect_host \
	$(ASAN_BUILD)/test_w1w3_engram_host \
	$(ASAN_BUILD)/test_w4_swa_boundary_host \
	$(ASAN_BUILD)/test_prefill_dense_persist_host \
	$(ASAN_BUILD)/test_wfet_gumbel_host \
	$(ASAN_BUILD)/test_core \
	$(ASAN_BUILD)/test_kv_vmm_host \
	$(ASAN_BUILD)/test_csa2_groups_host \
	$(ASAN_BUILD)/test_prop_idx_cta_host \
	$(ASAN_BUILD)/test_csa2_indexer_host

SERIAL_ASAN_NAMES := test_gpu_direct_ring_host test_tp2_w2_nvme_engram_host test_tp2_lookahead_host test_ring3_host test_ring4_opt_host test_prefill_ctrl_host test_startup_sockets_host
PARALLEL_ASAN_BINS = $(filter-out $(addprefix $(ASAN_BUILD)/,$(SERIAL_ASAN_NAMES)),$(ASAN_BINS))
SERIAL_ASAN_BINS   = $(filter $(addprefix $(ASAN_BUILD)/,$(SERIAL_ASAN_NAMES)),$(ASAN_BINS))

test-asan: $(ASAN_BINS)
	@python3 -B scripts/run_tests_parallel.py -j "$(TEST_JOBS)" $(PARALLEL_ASAN_BINS)
	@python3 -B scripts/run_tests_parallel.py -j 1 $(SERIAL_ASAN_BINS)

.PHONY: all clean test-host test-pack test-sim test-front test-all test-asan cuda-check cuda-toolchain-check lib-cuda

# Target for GB10 / spark-01 or spark-02 nvcc verification (CUDA 13+ sm_121a)
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
NVCC_FLAGS := -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude

cuda-toolchain-check:
	@ver="$$($(NVCC) --version)"; \
	printf '%s\n' "$$ver"; \
	printf '%s\n' "$$ver" | grep -qE 'release 13\.' || { echo "ERROR: expected CUDA 13.x nvcc, got: $$ver" >&2; exit 1; }; \
	printf '%s\n' "$(NVCC_FLAGS)" | grep -q 'code=sm_121a' || { echo "ERROR: NVCC_FLAGS must target native code=sm_121a" >&2; exit 1; }; \
	if [ -n "$(EXPECTED_NVCC)" ]; then \
	  printf '%s\n' "$$ver" | grep -qF "$(EXPECTED_NVCC)" || { echo "ERROR: expected nvcc $(EXPECTED_NVCC)" >&2; exit 1; }; \
	fi

$(BUILD)/test_b2_adapter_gpu: tests/test_b2_adapter_gpu.cu include/ds41_dspark_b2_adapter.hpp include/ds41_dspark_fast_body.cuh include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BUILD)/test_prefill_17k_gpu: tests/test_prefill_17k_gpu.cu tests/prefill_gpu_fixture.cuh tests/w2_gpu_fixture.cuh $(P37B_HEADERS) include/ds41_prefill_w2_direct_mr.cuh include/ds41_prefill_w2_l2reuse.cuh include/ds41_prefill_w2_cdfp16_cuda.cuh include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -lcuda -o $@

# W1/W3 pipe kernel against P24D (every byte, then 20 layers of captured routings at 32K) and
# the production FlashAttention stage. Exit code 0 = exact and faster, 1 = a byte differs, 3 = too slow.
$(BUILD)/bench_prefill_w1w3_fa_gpu: tests/bench_prefill_w1w3_fa_gpu.cu tests/w1w3_gpu_fixture.cuh tests/w2_gpu_fixture.cuh include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_paired_32k.hpp include/ds41_prefill_pingpong.hpp include/ds41_tp_layout.hpp $(P37B_HEADERS) include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -o $@

.PHONY: bench-prefill-w1w3-fa-gpu
bench-prefill-w1w3-fa-gpu: $(BUILD)/bench_prefill_w1w3_fa_gpu
	./$<

# The same kernel on one Mode 4 chunk of 10,240 to 16,384 rows (DS41_PREFILL_W1W3_PIPE_SINGLE). Same exit codes.
.PHONY: test-w1w3-pipe-single-gpu
test-w1w3-pipe-single-gpu: $(BUILD)/bench_prefill_w1w3_fa_gpu
	./$< --single

# P43A, both W1/W3 pipe forms and P24A against p13c, every output byte, on one GB10 (no network, no weights).
# Width 768 is one rank of world_size 3. Width 576 is the control: the kernels world_size 4 runs today.
$(BUILD)/test_prefill_moe_width_gpu_%: tests/test_prefill_moe_width_gpu.cu tests/w2_group_reference.hpp include/ds41_prefill_w2_group.cuh include/ds41_prefill_w2_group.hpp include/ds41_gpu_direct_ring.hpp include/ds41_ring4_paired_rs.hpp tests/w1w3_gpu_fixture.cuh tests/w2_gpu_fixture.cuh tests/shared_w2_reference.cuh include/ds41_decode_moe_opt.cuh include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w2_l2reuse.cuh include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_direct_mr.cuh $(P37B_HEADERS) include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_FIXTURE_INTER=$* -Xptxas=-v,--warn-on-spills $< -lcuda -o $@

# DS41_TP2_PREFILL_TMA: P43A + P24A on waves of resident and cold experts against the scalar slot kernels, every output
# byte, for one chunk and for up to six behind one set of waves. One GB10, no network, no weights. Width 1152 is one of
# two nodes, 2304 is the single node.
$(BUILD)/test_tp2_prefill_waves_gpu_1152 $(BUILD)/test_tp2_prefill_waves_gpu_2304: $(BUILD)/test_tp2_prefill_waves_gpu_%: tests/test_tp2_prefill_waves_gpu.cu tests/w1w3_gpu_fixture.cuh tests/w2_gpu_fixture.cuh include/ds41_prefill_w2_staging.hpp tests/shared_w2_reference.cuh include/ds41_tp1_layer_major.hpp include/ds41_tp2_one_w2.hpp include/ds41_tp2_prefill_tma.cuh include/ds41_tp2_prefill_tma.hpp include/ds41_tp2_compact_slot.hpp include/ds41_tp2_prefill_wave_lm.cuh include/ds41_tp2_split_moe.cuh include/ds41_tp2_doorbell_abi.hpp include/ds41_decode_moe_opt.cuh include/ds41_prefill_w1w3_pipe.cuh include/ds41_prefill_w2_l2reuse.cuh include/ds41_prefill_w2_l2reuse_plan.hpp include/ds41_prefill_w2_direct_mr.cuh $(P37B_HEADERS) include/ds41_cuda_primitives.cuh tests/w2_group_reference.hpp include/ds41_prefill_w2_group.cuh include/ds41_prefill_w2_group.hpp include/ds41_gpu_direct_ring.hpp src/runtime/01_device_primitives.cuh src/runtime/03_device_mem_mma.cuh src/runtime/12_moe_router_csr.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_FIXTURE_INTER=$* -Xptxas=-v,--warn-on-spills $< -lcuda -o $@

$(BUILD)/bench_tp1_super_csr_gpu: tests/bench_tp1_super_csr_gpu.cu tests/w1w3_gpu_fixture.cuh tests/w2_gpu_fixture.cuh include/ds41_tp2_prefill_tma.cuh include/ds41_tp2_prefill_tma.hpp include/ds41_prefill_w1w3_tiled.cuh include/ds41_prefill_w2_l2reuse.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@

.PHONY: test-tp1-block-w2-gpu
test-tp1-block-w2-gpu: $(BUILD)/test_tp2_prefill_waves_gpu_2304
	./$< --time-block 9

.PHONY: test-tp2-early-w13-gpu
test-tp2-early-w13-gpu: $(BUILD)/test_tp2_prefill_waves_gpu_1152
	./$(BUILD)/test_tp2_prefill_waves_gpu_1152 --early-w13

.PHONY: test-tp1-shared-copy-gpu
test-tp1-shared-copy-gpu: $(BUILD)/test_tp2_prefill_waves_gpu_2304
	./$< --shared-copy

.PHONY: test-tp2-prefill-waves-gpu check-tp2-prefill-waves-sass
# The W2 kernel of DS41_TP2_PREFILL_W2_HINTS, see check-decode-evict-first-sass.
check-tp2-prefill-waves-sass: $(BUILD)/test_tp2_prefill_waves_gpu_1152
	$(dir $(firstword $(NVCC)))cuobjdump -sass $< | awk -f tests/check_ldgsts.awk

test-tp2-prefill-waves-gpu: check-tp2-prefill-waves-sass $(BUILD)/test_tp2_prefill_waves_gpu_1152 $(BUILD)/test_tp2_prefill_waves_gpu_2304
	./$(BUILD)/test_tp2_prefill_waves_gpu_1152
	./$(BUILD)/test_tp2_prefill_waves_gpu_2304

# DS41_TP3_CYCLIC3_CED: the row kernels of the cyclic tail with three ranks and, as the control, four. One GB10, no
# network, a few seconds. Its W2 kernel is part of test-tp3-prefill-moe-gpu.
$(BUILD)/test_tp3_cyclic3_ced_gpu: tests/test_tp3_cyclic3_ced_gpu.cu include/ds41_prefill_cyclic4_ced.cuh include/ds41_prefill_cqsp64_enc.cuh include/ds41_prefill_sp_a2a_kernels.cuh include/ds41_prefill_attn_opt.cuh include/ds41_prefill_router_schedule.hpp include/ds41_cuda_primitives.cuh include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -o $@

.PHONY: test-tp3-cyclic3-gpu
test-tp3-cyclic3-gpu: $(BUILD)/test_tp3_cyclic3_ced_gpu
	./$<

.PHONY: test-tp3-prefill-moe-gpu
test-tp3-prefill-moe-gpu: $(BUILD)/test_prefill_moe_width_gpu_576 $(BUILD)/test_prefill_moe_width_gpu_768
	./$(BUILD)/test_prefill_moe_width_gpu_576
	./$(BUILD)/test_prefill_moe_width_gpu_768

$(BUILD)/test_w4_swa_boundary_gpu: tests/test_w4_swa_boundary_gpu.cu include/ds41_prefill_swa_boundary.hpp include/ds41_prefill_cqsp64_enc.cuh include/ds41_tp_layout.hpp include/ds41_cuda_primitives.cuh include/ds41_csa2_longctx.cuh include/ds41_config.h include/ds41_pack.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -o $@

.PHONY: test-w4-swa-boundary-gpu
test-w4-swa-boundary-gpu: $(BUILD)/test_w4_swa_boundary_gpu
	./$<

# Indexer checks on GB10. Part 4 compares DS41_PREFILL_INDEXER_Q8 with the Q4 kernels:
# exit code 1 = an index differs, 3 = exact but below the 1.40x speed gate.
$(BUILD)/test_csa2_indexer_gpu: tests/test_csa2_indexer_gpu.cu src/gpu_direct_ring.cpp include/ds41_arm64_wfet.hpp include/ds41_gb10_affinity.hpp include/ds41_early_work.hpp include/ds41_rdma.hpp include/ds41_force_prefill_fast.hpp include/ds41_csa2_longctx.cuh include/ds41_csa2_prefill_prune.cuh include/ds41_csa2_cert_tracker.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_gpu_direct_ring.hpp include/ds41_prefill_discard_stride.cuh include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 tests/test_csa2_indexer_gpu.cu src/gpu_direct_ring.cpp -lcuda -lpthread -o $@

.PHONY: test-prefill-indexer-q8-gpu
test-prefill-indexer-q8-gpu: $(BUILD)/test_csa2_indexer_gpu
	./$< 4

# Only the Q8 -> Q4 -> Q8 chunk sequences on one certificate workspace (no speed gate).
.PHONY: test-prefill-indexer-fallback-gpu
test-prefill-indexer-fallback-gpu: $(BUILD)/test_csa2_indexer_gpu
	./$< fallback

# A page with a NaN scale (UE8M0 = 255) must never be pruned.
.PHONY: test-prefill-indexer-nan-gpu
test-prefill-indexer-nan-gpu: $(BUILD)/test_csa2_indexer_gpu
	./$< nan

.PHONY: test-prefill-17k-gpu
test-prefill-17k-gpu: $(BUILD)/test_prefill_17k_gpu
	./$<

cuda-check: cuda-check-offload | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_mxfp4_moe.cu -o $(BUILD)/ds41_mxfp4_moe.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_mxfp4_blackwell_mma.cu -o $(BUILD)/ds41_mxfp4_blackwell_mma.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_mhc_norm.cu -o $(BUILD)/ds41_mhc_norm.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_dense_fp8.cu -o $(BUILD)/ds41_dense_fp8.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_csa2_attn.cu -o $(BUILD)/ds41_csa2_attn.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_layer_full.cu -o $(BUILD)/ds41_layer_full.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_drafter_svd_head.cu -o $(BUILD)/ds41_drafter_svd_head.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_cert_int8_lmhead.cu -o $(BUILD)/ds41_cert_int8_lmhead.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_comm_direct4.cu -o $(BUILD)/ds41_comm_direct4.o
	$(NVCC) $(NVCC_FLAGS) -c kernels/ds41_glp.cu -o $(BUILD)/kernel_ds41_glp.o
	$(NVCC) $(NVCC_FLAGS) -c vision/ds41_vision_kernels.cu -o $(BUILD)/ds41_vision_kernels.o

# Compile only, no GPU: the NVMe-offload MoE launchers and kernels for one and two ranks (expert widths 2304 and
# 1152). The host tests never see the __CUDACC__ half of ds41_tp2_split_moe.cuh.
.PHONY: cuda-check-offload
cuda-check-offload: tests/test_offload_cuda_smoke.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $(BUILD)/test_offload_cuda_smoke.o

# The next-layer expert guesses of the GPU against their host twin. No model needed.
.PHONY: test-offload-router-pred-gpu
$(BUILD)/test_offload_router_pred_gpu: tests/test_offload_router_pred_gpu.cu include/ds41_nvme_router_pred.cuh include/ds41_nvme_router_pred.hpp include/ds41_guess_gate.cuh include/ds41_guess_gate.hpp include/ds41_guess_mix.cuh include/ds41_guess_mix.hpp include/ds41_tp2_cold_shield.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_decode_fused.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-offload-router-pred-gpu: $(BUILD)/test_offload_router_pred_gpu
	./$(BUILD)/test_offload_router_pred_gpu

# DS41_TP2_EARLY_PROMOTE: the two halves of a promotion write the same bytes as one copy. No model needed.
.PHONY: test-tp1-rotate-idle-gpu
test-tp1-rotate-idle-gpu: $(BUILD)/test_tp2_early_promote_gpu
	./$(BUILD)/test_tp2_early_promote_gpu idle

.PHONY: test-tp2-early-promote-gpu test-tp2-sp-scratch-gpu
$(BUILD)/test_tp2_early_promote_gpu: tests/test_tp2_early_promote_gpu.cu include/ds41_tp2_split_moe.cuh include/ds41_tp2_compact_slot.hpp include/ds41_tp2_doorbell_abi.hpp include/ds41_tp2_ws_loan.hpp include/ds41_tp_layout.hpp $(TP2_QUIESCE_DEPS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -I$(BUILD)/gen $< -o $@

test-tp2-early-promote-gpu: $(BUILD)/test_tp2_early_promote_gpu
	./$(BUILD)/test_tp2_early_promote_gpu

.PHONY: test-offload-tail-price-gpu
$(BUILD)/test_offload_tail_price_gpu: tests/test_offload_tail_price_gpu.cu include/ds41_tp2_split_moe.cuh include/ds41_dspark_adapt_blk.hpp include/ds41_offload_step_price.hpp include/ds41_profiled_budget.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-offload-tail-price-gpu: $(BUILD)/test_offload_tail_price_gpu
	./$(BUILD)/test_offload_tail_price_gpu

test-tp2-sp-scratch-gpu: $(BUILD)/test_tp2_early_promote_gpu
	./$(BUILD)/test_tp2_early_promote_gpu --sp-scratch

# DS41_TP2_COMBINE_TX on one GB10: the bytes in the send buffer, the request for the ring, and the time of both paths.
.PHONY: test-tp2-combine-tx-gpu
$(BUILD)/test_tp2_combine_tx_gpu: tests/test_tp2_combine_tx_gpu.cu include/ds41_tp2_split_moe.cuh include/ds41_gpu_direct_ring.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-tp2-combine-tx-gpu: $(BUILD)/test_tp2_combine_tx_gpu
	./$(BUILD)/test_tp2_combine_tx_gpu

# Routed experts of one decode step at the widths of one and two ranks, from a pool larger than the L2: the bytes of every
# variant and the time of 40 layers. No model needed. SPLIT_MOE_ARGS="--width 2304 --rows 3 --experts 13".
.PHONY: bench-split-moe-decode-gpu
$(BUILD)/test_page_sort_host: tests/test_page_sort_host.cpp include/ds41_page_sort.hpp include/ds41_sort_take_policy.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

.PHONY: test-page-sort-host bench-page-sort-gpu
test-page-sort-host: $(BUILD)/test_page_sort_host
	./$(BUILD)/test_page_sort_host
test-host: test-page-sort-host

PAGE_SORT_HDRS := include/ds41_page_sort.hpp include/ds41_page_sort.cuh include/ds41_sort_memory.cuh include/ds41_sort_take_policy.hpp
$(BUILD)/bench_page_sort_gpu: tests/bench_page_sort_gpu.cu tests/page_sort_bench.cuh $(PAGE_SORT_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@

# Puts the free memory in order before a server starts, and what the next cudaMalloc calls get.
$(BUILD)/bench_memory_order_gpu: tests/bench_memory_order_gpu.cu tests/page_sort_bench.cuh $(PAGE_SORT_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@
$(BUILD)/test_sort_memory_gpu: tests/test_sort_memory_gpu.cu $(PAGE_SORT_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@
$(BUILD)/ds41_sort_memory: tools/ds41_sort_memory.cu $(PAGE_SORT_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@

bench-page-sort-gpu: $(BUILD)/bench_page_sort_gpu
	./$(BUILD)/bench_page_sort_gpu --gib 16 --slow 8

$(BUILD)/bench_packed_dense_gpu: tests/bench_packed_dense_gpu.cu include/ds41_z2b_mxfp8.cuh include/ds41_z2b_mxfp8.hpp include/ds41_z2b_mxfp8_cuda.cuh include/ds41_decode_fused.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -lpthread -ldl -o $@

$(BUILD)/bench_split_moe_decode_gpu: tests/bench_split_moe_decode_gpu.cu include/ds41_tp2_split_moe.cuh include/ds41_split_strips.cuh include/ds41_decode_fused.cuh include/ds41_tp2_compact_slot.hpp | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -lpthread -ldl -o $@

bench-split-moe-decode-gpu: $(BUILD)/bench_split_moe_decode_gpu
	./$(BUILD)/bench_split_moe_decode_gpu $(SPLIT_MOE_ARGS)

# Both CUDA and C++ objects depend on shared headers, including include/ds41_gpu_direct_ring.hpp.
LIB_CUDA_HDRS := $(wildcard include/*.hpp include/*.cuh include/*.h kernels/* vision/*.hpp) \
	include/ds41_sparknet_config.hpp include/ds41_sparknet_transport.cuh
.PHONY: test-shortlist-gpu
$(BUILD)/test_shortlist_gpu: tests/test_shortlist_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -o $@

test-shortlist-gpu: $(BUILD)/test_shortlist_gpu $(BUILD)/test_prefill_17k_gpu
	./$(BUILD)/test_shortlist_gpu
	./$(BUILD)/test_prefill_17k_gpu

$(BUILD)/test_dual_mb_w2_gpu: tests/test_dual_mb_w2_gpu.cu tests/w2_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) --ptxas-options=-v $< -o $@

.PHONY: test-dspark-m3-pdl-gpu
$(BUILD)/test_dspark_m3_pdl_gpu: tests/test_dspark_m3_pdl_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_RING_TEST_POLL_HOOK -Xptxas=-v,--warn-on-spills $< -lpthread -o $@

test-dspark-m3-pdl-gpu: $(BUILD)/test_dspark_m3_pdl_gpu
	./$<

$(BUILD)/test_dense_one_copy_gpu: tests/test_dense_one_copy_gpu.cu $(BUILD)/ds41_page_kinds.o $(LIB_CUDA_HDRS) $(wildcard src/runtime/*.cuh) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_CUDA_MALLOC_SLAB=1 $< $(BUILD)/ds41_page_kinds.o -lcuda -lpthread -ldl -o $@

LIB_CUDA_DEFS := -DDS41_CUDA_MALLOC_SLAB=1 -DDS41_USE_CUDART=1 -DDS41_ENABLE_CUDA_VMM=1
ifeq ($(strip $(PREFIX_RESUME_VALIDATION)),1)
  LIB_CUDA_DEFS += -DDS41_PREFIX_RESUME_VALIDATION=1
endif
LIB_CUDA_OBJS := $(BUILD)/ds41_engine.o $(BUILD)/ds41_tp4_runtime.o $(BUILD)/ds41_page_kinds.o $(BUILD)/pack_vmm_loader.o $(BUILD)/tp2_expert_offload.o $(BUILD)/gb10_display_carveout.o $(BUILD)/vision_nvme_offload.o $(BUILD)/ds41_glp.o $(BUILD)/rdma_direct4.o $(BUILD)/gpu_direct_ring.o $(BUILD)/ds41_vision_loader.o $(BUILD)/ds41_vision_kernels.o

# Optional dgx-spark-networking (sparknet) native C/CUDA transport (strict opt-in; pass SPARKNET_DIR=/path/to/dgx-spark-networking).
SPARKNET_DIR ?=
ifneq ($(strip $(SPARKNET_DIR)),)
  LIB_CUDA_DEFS += -DDS41_HAS_SPARKNET=1 -I$(SPARKNET_DIR)/include
  LIB_CUDA_OBJS += $(BUILD)/sparknet_roce_proxy.o
  LIB_CUDA_HDRS += $(SPARKNET_DIR)/include/sparknet_roce_proxy.h $(SPARKNET_DIR)/include/sparknet_roce_mesh.h $(SPARKNET_DIR)/include/sparknet_roce_device.cuh
endif

$(BUILD)/sparknet_roce_proxy.o: $(SPARKNET_DIR)/sparknet/oneshot/_roce_proxy.c | $(BUILD)
	$(CC) -O2 -std=gnu11 -Wall -Wextra -Werror -fPIC -c $< -o $@

$(BUILD)/%.o: src/%.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler -fPIC -c $< -o $@

$(BUILD)/ds41_tp4_runtime.o: $(wildcard src/runtime/*.cuh)
$(BUILD)/ds41_engine.o: $(wildcard src/engine/*.cuh) include/ds41_phase_stats.hpp

$(BUILD)/%.o: src/%.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler -fPIC -c $< -o $@

$(BUILD)/ds41_vision_loader.o: vision/ds41_vision_loader.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler -fPIC -c $< -o $@

$(BUILD)/ds41_vision_kernels.o: vision/ds41_vision_kernels.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler -fPIC -c $< -o $@

lib-cuda: $(LIB_CUDA_OBJS)
	$(NVCC) $(NVCC_FLAGS) --cudart=static --shared -Xlinker -z -Xlinker nodelete $(LIB_CUDA_OBJS) -libverbs -lcuda -lpthread -ldl -o $(BUILD)/libds41_fast.so

# Run it on every library before a release and after a change of the CUDA version: no kernel in the check's list may
# read its predecessor's output before its wait. What it cannot judge may not have grown since the last release.
.PHONY: check-lib-sass
check-lib-sass: lib-cuda
	$(dir $(firstword $(NVCC)))cuobjdump -sass $(BUILD)/libds41_fast.so | python3 -B tests/check_early_reads.py --all $$($(NVCC) --version | sed -n 's/.*release \(13\.[05]\),.*/\1/p')

$(BUILD)/test_prefix_branches_gpu: tests/test_prefix_branches_gpu.cu include/ds41_fast.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -L$(BUILD) -lds41_fast -o $@

# One Spark with the real weights: PREFIX_BRANCHES_PACK=<pack directory>.
.PHONY: test-prefix-branches-gpu
test-prefix-branches-gpu:
	$(if $(PREFIX_BRANCHES_PACK),,$(error set PREFIX_BRANCHES_PACK to the pack directory))
	$(MAKE) lib-cuda
	$(MAKE) $(BUILD)/test_prefix_branches_gpu
	LD_LIBRARY_PATH=$(BUILD) ./$(BUILD)/test_prefix_branches_gpu $(PREFIX_BRANCHES_PACK)/rank0.ds41

$(BUILD)/test_early_publish_gpu: tests/test_early_publish_gpu.cpp include/ds41_fast.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -ldl -o $@

.PHONY: test-early-publish-gpu
test-early-publish-gpu: $(BUILD)/test_early_publish_gpu lib-cuda
	./$< $(BUILD)/libds41_fast.so

$(BUILD)/test_pack_ahead_gpu: tests/test_pack_ahead_gpu.cu tests/pack_ahead.hpp $(BUILD)/pack_vmm_loader.o $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $< $(BUILD)/pack_vmm_loader.o -lpthread -ldl -o $@

# DS41_PACK_AHEAD
.PHONY: test-pack-ahead-gpu
test-pack-ahead-gpu: $(BUILD)/test_pack_ahead_gpu
	./$<

$(BUILD)/test_vision_gpu: tests/test_vision_gpu.cu vision/ds41_vision_loader.cpp vision/ds41_vision_kernels.cu src/pack_vmm_loader.cpp src/vision_nvme_offload.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) tests/test_vision_gpu.cu vision/ds41_vision_loader.cpp vision/ds41_vision_kernels.cu src/pack_vmm_loader.cpp src/vision_nvme_offload.cpp -lpthread -ldl -o $@

# With VISION_PACK=<pack_dir>/vision_1214.ds41 also the whole encoder on the real weights, in one piece, in slices and split.
.PHONY: test-vision-gpu
test-vision-gpu: $(BUILD)/test_vision_gpu
	./$< $(VISION_PACK)

.PHONY: test-vision-step-gpu
test-vision-step-gpu: $(BUILD)/test_vision_gpu
	test -n "$(VISION_PACK)"
	./$< --step "$(VISION_PACK)"

# DS41_VISION_VIT_MMA=1 against the scalar ViT attention on one GPU: parity (full, query ranges, 4 heads), then
# time per layer at 544x544, 756x756 and 1400x1400. VIT_MMA_ARGS="--reps 9 --check --grid 93x93", and
# "--pack <pack_dir>/vision_1214.ds41" for whole images on the real weights.
.PHONY: bench-vision-vit-mma-gpu
$(BUILD)/bench_vision_vit_mma_gpu: tests/bench_vision_vit_mma_gpu.cu vision/ds41_vision_loader.cpp vision/ds41_vision_kernels.cu vision/ds41_vision_cpu_ref.hpp src/pack_vmm_loader.cpp src/vision_nvme_offload.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills tests/bench_vision_vit_mma_gpu.cu vision/ds41_vision_loader.cpp vision/ds41_vision_kernels.cu src/pack_vmm_loader.cpp src/vision_nvme_offload.cpp -lpthread -ldl -o $@

bench-vision-vit-mma-gpu: $(BUILD)/bench_vision_vit_mma_gpu
	./$< $(VIT_MMA_ARGS)

clean:
	rm -rf $(BUILD)

.PHONY: test-longctx-gpu
$(BUILD)/test_longctx_gpu: tests/test_longctx_gpu.cu include/ds41_idx_split.cuh include/ds41_router_guard.cuh include/ds41_csa2_longctx.cuh include/ds41_longctx_decode.hpp include/ds41_decode_graph.hpp include/ds41_tp_layout.hpp include/ds41_cuda_primitives.cuh include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-longctx-gpu: $(BUILD)/test_longctx_gpu
	./$(BUILD)/test_longctx_gpu

.PHONY: test-indexer-select-gpu
$(BUILD)/test_indexer_select_gpu: tests/test_indexer_select_gpu.cu include/ds41_csa2_longctx.cuh include/ds41_longctx_radix_cand.hpp include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-indexer-select-gpu: $(BUILD)/test_indexer_select_gpu
	./$<

.PHONY: test-mhc-first-gpu
$(BUILD)/test_mhc_first_gpu: tests/test_mhc_first_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-mhc-first-gpu: $(BUILD)/test_mhc_first_gpu
	./$<

.PHONY: test-mhc-side-stream-gpu
$(BUILD)/test_prefill_slice_gpu: tests/test_prefill_slice_gpu.cu include/ds41_prefill_slice.hpp include/ds41_tp_layout.hpp include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
.PHONY: test-prefill-slice-gpu
test-prefill-slice-gpu: $(BUILD)/test_prefill_slice_gpu
	./$<

$(BUILD)/test_mhc_side_stream_gpu: tests/test_mhc_side_stream_gpu.cu tests/mhc_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-mhc-side-stream-gpu: $(BUILD)/test_mhc_side_stream_gpu
	./$<

$(BUILD)/test_mhc_sharded_gpu: tests/test_mhc_sharded_gpu.cu tests/mhc_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

.PHONY: test-mhc-sharded-gpu
test-mhc-sharded-gpu: $(BUILD)/test_mhc_sharded_gpu
	./$<

.PHONY: test-tp1-keep-guesses-gpu
$(BUILD)/test_tp1_keep_guesses_gpu: tests/test_tp1_keep_guesses_gpu.cu $(BUILD)/tp2_expert_offload.o $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< $(BUILD)/tp2_expert_offload.o -lcuda -lpthread -ldl -o $@

test-tp1-keep-guesses-gpu: $(BUILD)/test_tp1_keep_guesses_gpu
	./$(BUILD)/test_tp1_keep_guesses_gpu

# The drive writes over blocks that the GPU wrote before (DS41_TP1_ROTATE_SLOTS). One Spark with the experts file of one rank,
# which is only read, 11 GB of free memory, no model. DRIVE_OVER_GPU_ARGS="--seconds 240".
.PHONY: test-drive-over-gpu-write-gpu
$(BUILD)/test_drive_over_gpu_write_gpu: tests/test_drive_over_gpu_write_gpu.cu tests/block_judge.hpp $(BUILD)/tp2_expert_offload.o $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< $(BUILD)/tp2_expert_offload.o -lcuda -lpthread -ldl -o $@

test-drive-over-gpu-write-gpu: $(BUILD)/test_drive_over_gpu_write_gpu
	./$(BUILD)/test_drive_over_gpu_write_gpu $(DRIVE_OVER_GPU_ARGS)

.PHONY: test-kv-solo-prep-gpu
# Compiles the runtime itself, so it can run beside a build of the library in the same folder.
KV_SOLO_PREP_SRCS := src/ds41_tp4_runtime.cu src/ds41_page_kinds.cu src/tp2_expert_offload.cpp src/gb10_display_carveout.cpp src/pack_vmm_loader.cpp src/ds41_glp.cpp
$(BUILD)/test_kv_solo_prep_gpu: tests/test_kv_solo_prep_gpu.cu $(KV_SOLO_PREP_SRCS) $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $< $(KV_SOLO_PREP_SRCS) -lcuda -lpthread -ldl -o $@

test-kv-solo-prep-gpu: $(BUILD)/test_kv_solo_prep_gpu
	./$<

.PHONY: test-early-work-gpu
$(BUILD)/test_early_work_gpu: tests/test_early_work_gpu.cu $(BUILD)/ds41_tp4_runtime.o $(BUILD)/ds41_page_kinds.o $(BUILD)/tp2_expert_offload.o $(BUILD)/gb10_display_carveout.o $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) tests/test_early_work_gpu.cu $(BUILD)/ds41_tp4_runtime.o $(BUILD)/ds41_page_kinds.o $(BUILD)/tp2_expert_offload.o $(BUILD)/gb10_display_carveout.o src/pack_vmm_loader.cpp src/ds41_glp.cpp -lcuda -lpthread -ldl -o $@

# EARLY_WORK_PACK: a rank 0 pack with DSpark weights.
test-early-work-gpu: $(BUILD)/test_early_work_gpu
	./$< $(EARLY_WORK_PACK)

.PHONY: test-engram-in-wait-gpu
test-engram-in-wait-gpu: $(BUILD)/test_early_work_gpu
	DS41_EARLY_WORK=1 DS41_TP2_ENGRAM_IN_WAIT=1 ./$< l14_wait

.PHONY: test-l2pf-windows-gpu
$(BUILD)/test_l2pf_windows_gpu: tests/test_l2pf_windows_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-l2pf-windows-gpu: $(BUILD)/test_l2pf_windows_gpu
	./$<

# DS41_PAGE_KINDS on one GB10: bytes, speed of one kind against both, memory given back.
.PHONY: test-page-kinds-gpu test-page-kinds-postload-gpu
$(BUILD)/test_page_kinds_gpu: tests/test_page_kinds_gpu.cu $(BUILD)/ds41_page_kinds.o $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< $(BUILD)/ds41_page_kinds.o -lcuda -o $@

test-page-kinds-gpu: $(BUILD)/test_page_kinds_gpu
	./$<

test-page-kinds-postload-gpu: $(BUILD)/test_page_kinds_gpu
	@out=$$(./$< --postload 2>&1); rc=$$?; printf '%s\n' "$$out"; \
	test $$rc -eq 0 || exit $$rc; \
	echo "$$out" | grep -q 'postload=1 .*return order=0,2,1' || { echo 'INCONCLUSIVE: no change of order'; exit 3; }

# Compiles the runtime TU into the test; the other library objects satisfy its host references.
.PHONY: test-numeric-quarantine-gpu
QUARANTINE_GPU_OBJS := $(BUILD)/ds41_page_kinds.o $(BUILD)/pack_vmm_loader.o $(BUILD)/tp2_expert_offload.o $(BUILD)/gb10_display_carveout.o $(BUILD)/ds41_glp.o $(BUILD)/rdma_direct4.o $(BUILD)/gpu_direct_ring.o
$(BUILD)/test_numeric_quarantine_gpu: tests/test_numeric_quarantine_gpu.cu $(QUARANTINE_GPU_OBJS) $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $(QUARANTINE_GPU_DEFS) $< $(QUARANTINE_GPU_OBJS) -libverbs -lcuda -lpthread -ldl -o $@

test-numeric-quarantine-gpu: $(BUILD)/test_numeric_quarantine_gpu
	./$<

# The masked draw behind a pass against a mask inside the pass. Compiles the runtime TU into the test.
.PHONY: test-grammar-redraw-gpu
$(BUILD)/test_grammar_redraw_gpu: tests/test_grammar_redraw_gpu.cu $(QUARANTINE_GPU_OBJS) $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $< $(QUARANTINE_GPU_OBJS) -libverbs -lcuda -lpthread -ldl -o $@

test-grammar-redraw-gpu: $(BUILD)/test_grammar_redraw_gpu
	./$<

# Four in-process ranks with synthetic weights; needs a GB10 with about 95 GB of free memory.
# MINV_ARGS, MINV_PACK, MINV_TOKENS and MINV_GLP are described in the test.
.PHONY: test-prefill-m-invariance-gpu
MINV_ARGS ?= 26166,30243 24097,-20992,26166,30243
MINV_OBJS := $(BUILD)/ds41_tp4_runtime.o $(BUILD)/ds41_page_kinds.o $(BUILD)/pack_vmm_loader.o $(BUILD)/tp2_expert_offload.o $(BUILD)/gb10_display_carveout.o $(BUILD)/ds41_glp.o
$(BUILD)/test_prefill_m_invariance_gpu: tests/test_prefill_m_invariance_gpu.cu tests/test_ced_tail_gpu.cu tests/prefill_mock_agreement.hpp $(MINV_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -DDS41_TEST_HOOKS=1 -Itests $< $(MINV_OBJS) -lcuda -lpthread -ldl -o $@

.PHONY: test-short-prefill-gpu
test-short-prefill-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	DS41_SHORT_PREFILL=3 ./$< micro:16384,16640,16897,17296,17805,18444,19211 replay:24097,-20992,33168
	DS41_SHORT_PREFILL=7 ./$< micro:16384,16640,16897,17296,17805,18444,19211 replay:24097,-20992,33168
	DS41_FORCE_PREFILL_FAST=15 DS41_SP_MIN_M=640 ./$< short:255,256,383,400,509,510,639,640,641,768,769,1000,1017,1018,2000,2400,2560,2561 short:16384,256,400,640,767,1000,2000 short:65536,400,1000,2000
	MINV_GLP=1 DS41_FORCE_PREFILL_FAST=15 DS41_SP_MIN_M=640 ./$< short:257,639,642,1025,2033,2034
	DS41_PREFILL_MHC_ROWS=500 DS41_FORCE_PREFILL_FAST=15 DS41_SP_MIN_M=640 ./$< short:256,383,400,500

test-prefill-m-invariance-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	DS41_PF_SCRATCH=0 ./$< $(MINV_ARGS)
	DS41_PF_SCRATCH=1 ./$< $(MINV_ARGS)

# DS41_PREFIX_MICRO_CONT (default 1): continuations of 1..1,024 rows against a cold prefill, byte for
# byte, without and with GLP steering. Same rig and memory need as above.
.PHONY: test-prefix-micro-cont-gpu test-prefix-micro-cont-band-gpu
# Cold final chunk of at least 4,096 rows: forced prefill kernels.
MICRO_FORCED = $(foreach h,20480 24097,$(foreach n,1 16 64 128 129 270 512 1024,micro:$(h),$(shell expr $(h) + $(n))))
# Cold final chunk <= 1,024 rows, continued from its first row: the continuation is that chunk.
MICRO_SMALL = $(foreach n,1 16 64 128 129 270 512 1024,micro:16384,$(shell expr 16384 + $(n)))
# Across a cold chunk boundary, then several turns in a row.
MICRO_CHAIN = micro:32000,32868 micro:32500,32769 micro:32767,33038 micro:32498,32768 micro:32498,32768,33038 \
	micro:24097,24367,24637,25661 micro:32000,32270,32540,32810
# Cold final chunk <= 1,024 rows, continued from inside: kept and new rows ran in smaller chunks than
# the cold run's. Needs the unified BINV=1 prefill class of v0.12.0.
MICRO_INSIDE = $(foreach n,1 16 64 129 270 408,micro:17000,$(shell expr 17000 + $(n))) micro:16385,16386 micro:16400,17408 \
	micro:17100,17270 micro:500,770 micro:300,570,840,1110 micro:32500,32868,33138
MICRO_ARGS ?= $(MICRO_FORCED) $(MICRO_SMALL) $(MICRO_INSIDE) $(MICRO_CHAIN)
# Cold final chunks of 1,025..4,095 rows (DS41_PREFIX_CLASS_MIN_M=1025, the default): forced too. Even
# and odd starts, prompts below one chunk, several turns up to the 4,096-row kernel switch and past it.
MICRO_1025_ARGS ?= $(foreach n,1 16 128 129 270 1024,micro:17409,$(shell expr 17409 + $(n)) micro:18000,$(shell expr 18000 + $(n))) \
	micro:17679,17743 micro:17679,17949 micro:19000,19001 micro:19000,19270 micro:20100,20228 micro:20100,20612 \
	micro:19455,20479 micro:20479,20480 micro:20400,20670 micro:1500,1770 micro:3001,4025 \
	micro:18000,18270,18540,19564,20588 micro:17409,17679,17949 micro:17679,17949,18219,19243
test-prefix-micro-cont-gpu: $(BUILD)/test_prefill_m_invariance_gpu test-prefix-micro-cont-band-gpu
	DS41_PREFILL_CUBLASLT=0 ./$< $(MICRO_ARGS)
	DS41_PREFILL_CUBLASLT=0 MINV_GLP=1 ./$< $(MICRO_ARGS)
test-prefix-micro-cont-band-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	DS41_PREFILL_CUBLASLT=0 DS41_PREFIX_CLASS_MIN_M=1025 ./$< $(MICRO_1025_ARGS)
	DS41_PREFILL_CUBLASLT=0 DS41_PREFIX_CLASS_MIN_M=1025 MINV_GLP=1 ./$< $(MICRO_1025_ARGS)

# DS41_L20_CKPT: prompts that leave a cached prompt before its end, resumed from its Layer-20 checkpoint,
# against a cold prefill, byte for byte. Same rig and memory need as above. Arguments: see the test.
.PHONY: test-l20-ckpt-gpu bench-l20-ckpt-gpu
$(BUILD)/test_l20_ckpt_gpu: tests/test_l20_ckpt_gpu.cu tests/test_prefill_m_invariance_gpu.cu tests/test_ced_tail_gpu.cu tests/prefill_mock_agreement.hpp $(MINV_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Itests $< $(MINV_OBJS) -lcuda -lpthread -ldl -o $@
L20_ARGS ?= 20000:1,64,100,280,512,1024,1025,1645,2600,5000 20000@700:280,1100 20001:280 17000:280 2000:280 700:100 \
	33000:100,1024 24097:280 28000:512 chain:20000:300,300,300,300 chain:32600:100,280,512 replay:26000:280 sliced:20000:280 broken:20000:280,2600
L20_P32K_ARGS ?= p32k:28000:280 p32k:32768:100 p32k:36000:280
test-l20-ckpt-gpu: $(BUILD)/test_l20_ckpt_gpu
	MINV_REQUIRE_CUBLASLT=1 ./$< $(L20_ARGS)
	MINV_REQUIRE_CUBLASLT=1 MINV_GLP=1 ./$< $(L20_ARGS)
	./$< $(L20_P32K_ARGS)
	MINV_GLP=1 ./$< $(L20_P32K_ARGS)
L20_BENCH_ARGS ?= bench:20000:100,280,512,1024 bench:64000:100,280,512,1024 bench:128000:100,280,512,1024
bench-l20-ckpt-gpu: $(BUILD)/test_l20_ckpt_gpu
	./$< $(L20_BENCH_ARGS)

# The same with production's DS41_PREFILL_CUBLASLT=1. The continuation never uses cuBLASLt; the cold
# chunk that covers its rows does when a rank gets more than 1,024 rows at once, that is with 4,097 to
# 7,167 rows or more than 8,192. The target fails if cuBLASLt never ran (library missing).
.PHONY: test-prefix-micro-cont-cublaslt-gpu
# Cold final chunks of 8,225 and 13,859 rows, as the last turn's end and as its start.
MICRO_CLT_COLD = micro:24339,24609 micro:24609,24879 micro:29973,30243 \
	$(foreach n,1 16 128 129 270 1024,micro:30243,$(shell expr 30243 + $(n)))
# Other row counts per rank: 5,000, 10,007, 11,777, 12,289, 15,000 and 16,384 rows.
MICRO_CLT_SIZES = micro:21114,21384 micro:26121,26391 micro:27891,28161 micro:28403,28673 micro:31114,31384 micro:32498,32768
# Turns of 270 rows, also across the chunk boundary at 32,768 and several in a row.
MICRO_CLT_TURNS = micro:24097,24367 micro:32000,32270 micro:32498,32768,33038 micro:32000,32868 \
	micro:24097,24367,24637,25661 micro:32000,32270,32540,32810
# Cold final chunks of <= 1,024 rows, and later turns on top of rows from such a chunk: up to a cold
# chunk of 1,186 and 1,426 rows, past the next boundary, and a turn of 2,000 rows (ordinary rule).
MICRO_CLT_SMALL = micro:16384,16654 $(MICRO_INSIDE) micro:17300,17570 micro:17000,17270,17540,17810 \
	micro:32500,32868,33138,34162 micro:17000,19000 micro:17000,17270,19270
MICRO_CLT_ARGS ?= $(MICRO_CLT_COLD) $(MICRO_CLT_SIZES) $(MICRO_CLT_TURNS) $(MICRO_CLT_SMALL)
MICRO_CLT_ENV = DS41_PREFILL_CUBLASLT=1 MINV_REQUIRE_CUBLASLT=1 DS41_PREFIX_CLASS_MIN_M=1025
test-prefix-micro-cont-cublaslt-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	$(MICRO_CLT_ENV) ./$< $(MICRO_CLT_ARGS)
	$(MICRO_CLT_ENV) MINV_GLP=1 ./$< $(MICRO_CLT_ARGS)

# BINV=1 prefill class: prompts of 1..512 tokens alone against the same prompts in batches of 2..2,048
# rows, byte for byte, with the default DS41_PREFILL_CUBLASLT=1, without and with GLP steering. The
# batches of 640 rows and more run SP. Three batches of four prompts add about 5,000 rows of new text: two
# kernels that round differently change roughly one compressed KV entry in 1,000 rows, which a few
# short prompts can miss. Same rig and memory need as above.
.PHONY: test-prefill-multislot-binv-gpu
MULTI_ARGS ?= multi:1,1 multi:16,1 multi:16,50,126 multi:150,150,150,150 \
	multi:1,16,50,128,129,150,126 \
	multi:512,1,16,50,128,129,150,38 \
	multi:39,150,129,128,50,16,1,512 \
	multi:16,512,150,1,214,129,50,128 \
	multi:512,1,512,16,50,128,512,129,150,38 \
	multi:255,254,253,252 multi:511,510,509,508 multi:507,506,505,504 \
	multi:320,320 multi:320,319 multi:511,129 multi:400,16,300 multi:512,511
# Single prompts around the SP threshold (640 rows) and up to 1,024 rows: SP with the CED trapezoid
# against the same prompt without SP and in an SP batch. The rows of the trapezoid at layers 32 to 36
# are 1,017, 890, 763, 636 and 509. The old threshold (1,025) is covered from both sides.
SP_ARGS ?= sp:639,640,641,642,643,700,722,762,763,764,767,768,769 \
	sp:889,890,891,896,897,1000,1016,1017,1018,1021,1022,1023,1024,1025,1100
# Cached turns whose continuation, cold final chunk or both have 640..1,024 rows.
SP_TURN_ARGS ?= micro:300,1000 micro:384,1024 micro:500,700 micro:200,840,1024 micro:16384,17024 \
	micro:16384,17151 micro:17100,17300 micro:24097,24737 micro:24097,25000 micro:32500,33500
test-prefill-multislot-binv-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	DS41_PREFILL_CUBLASLT=1 ./$< $(MULTI_ARGS) $(SP_ARGS) $(SP_TURN_ARGS)
	DS41_PREFILL_CUBLASLT=1 MINV_GLP=1 ./$< $(MULTI_ARGS) $(SP_ARGS) $(SP_TURN_ARGS)

# DS41_FOLLOWUP_SHARED on one GB10: the follow-ups of cached chats (up to 64 chats / 4,096 rows), each alone against all in
# one pass, byte for byte, without and with GLP steering. Pairs of cached and new tokens. SHARED_ARGS: 4 to 1,024 rows in
# all, below and above the SP threshold (640), short and long chats, also with more than 16,384 index keys (32,768 tokens).
# SHARED_WIDE_ARGS: 1,025 to 2,048 rows, including 16 chats x 128 rows.
# SHARED_4K_ARGS: 2,049 to 4,096 rows (13x300 = 3,900, 4x1024 = 4,096, 16x256 = 4,096) with DS41_FOLLOWUP_SHARED=1.
.PHONY: test-followup-shared-gpu
SHARED_ARGS ?= shared:5000,250,5001,250,6000,250,7003,250 shared:15000,256,15200,256,9000,256,12001,256 \
	shared:5000,2,6001,2 shared:2000,100,3001,100,1500,100,8000,101 shared:600,60,901,61 shared:600,213,5000,213,900,213 \
	shared:5000,320,7001,320 shared:9000,320,7001,321 shared:5000,1020,600,4 shared:600,4,5001,1020 \
	shared:600,200,15200,300,2501,250,900,274 shared:15000,300,33000,300,1100,300 shared:33000,500,33101,500 \
	shared:32450,300,2000,120,14999,301 shared:600,333,33001,333
# Long chats in passes that no rank splits: below the SP threshold, and with the threshold above every pass.
SHARED_LONG_ARGS ?= shared:33000,150,1100,150,15000,150
SHARED_WIDE_ARGS ?= shared:15000,300,15200,300,9000,300,12001,300 shared:4000,300,4001,300,600,300,33000,300 \
	shared:5000,512,6001,512,7000,512,33000,512 shared:5000,1024,7001,1024 shared:600,1024,33000,1024 \
	shared:5000,1023,6001,2 shared:5000,513,6001,512 shared:600,2,900,2,33000,1024,7001,1000 \
	shared:600,128,701,128,802,128,903,128,1004,128,1105,128,1206,128,1307,128,1408,128,1509,128,1610,128,1711,128,1812,128,1913,128,2014,128,2115,128
SHARED_4K_ARGS ?= \
	shared:5000,300,5101,300,5202,300,5303,300,5404,300,5505,300,5606,300,5707,300,5808,300,5909,300,6010,300,6111,300,33000,300 \
	shared:5000,1024,6001,1024,7002,1024,33000,1024 \
	shared:600,256,701,256,802,256,903,256,1004,256,1105,256,1206,256,1307,256,1408,256,1509,256,1610,256,1711,256,1812,256,1913,256,2014,256,33000,256
test-followup-shared-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	./$< $(SHARED_ARGS)
	MINV_GLP=1 ./$< $(SHARED_ARGS)
	./$< $(SHARED_LONG_ARGS)
	MINV_GLP=1 ./$< $(SHARED_LONG_ARGS)
	DS41_SP_MIN_M=1025 ./$< $(SHARED_ARGS) $(SHARED_LONG_ARGS)
	./$< $(SHARED_WIDE_ARGS)
	MINV_GLP=1 ./$< $(SHARED_WIDE_ARGS)
	DS41_FOLLOWUP_SHARED=1 ./$< $(SHARED_4K_ARGS)
	DS41_FOLLOWUP_SHARED=1 MINV_GLP=1 ./$< $(SHARED_4K_ARGS)

# DS41_FORCE_PREFILL_FAST on one GB10. Prints times and fails on any different bit:
#   1. indexer: radix with page pruning against the four-query kernels, single node and TP4 lists, and
#      the page certificates that large and small chunks share;
#   2. mHC: split pre-mix, split-40 projection and Sinkhorn against the fused prefill kernel;
#   3. all 40 layers on four in-process ranks: every bit of the flag against 0, then with all bits on (31)
#      solo against batch (2 to 2,048 rows), SP from 256 rows, and cached turns against a cold prefill.
# The network is emulated in 3: the Wormhole start of W2 and the times of a real AllReduce need four
# nodes. Part 3 has the memory need of test-prefix-micro-cont-gpu.
.PHONY: test-micro-ttft-fast-gpu test-micro-ttft-fast-kernels-gpu test-micro-ttft-fast-layers-gpu
$(BUILD)/test_micro_ttft_fast_gpu: tests/test_micro_ttft_fast_gpu.cu src/runtime/01_device_primitives.cuh src/runtime/03_device_mem_mma.cuh src/runtime/05_embed_mhc.cuh src/ds41_glp.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills tests/test_micro_ttft_fast_gpu.cu src/ds41_glp.cpp -libverbs -lcuda -ldl -o $@

# The Engram projection with the real weights of layers 1 and 14: cuBLASLt, the K128 kernel and calls of up to
# 1,024 rows give the same bytes, and how fast each is. DS41_MODEL_DIR (or DS41_PACK_DIR) holds rank{0..3}.ds41.
.PHONY: test-engram-wkv-cublaslt-gpu
$(BUILD)/test_engram_wkv_cublaslt_gpu: tests/test_engram_wkv_cublaslt_gpu.cu $(wildcard src/runtime/*.cuh) src/ds41_glp.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) tests/test_engram_wkv_cublaslt_gpu.cu src/ds41_glp.cpp -libverbs -lcuda -lpthread -ldl -o $@

test-engram-wkv-cublaslt-gpu: $(BUILD)/test_engram_wkv_cublaslt_gpu
	./$< $(DS41_MODEL_DIR) $(ENGRAM_WKV_ARGS)

FPF_FAST_ARGS ?= fast:1,16,64,128,129,255,256,270,509,510,639,640,1024 fast:16384,16448,16718 fast:65536,65600,65870,65871
FPF_MULTI_ARGS = multi:128,127 multi:128,128 multi:255,1 multi:129,126,2 multi:64,64,64,64 multi:270,50 multi:1,2,3,253 \
	multi:200,200,109 multi:200,200,110 multi:320,319
FPF_SP_ARGS = sp:255,256,257,258,259,270,300,319,320,383,384,385,448,508,509,510,511,512,513,600,636,637,638
FPF_TURN_ARGS = micro:300,556 micro:300,570,840,1110 micro:16384,16640 micro:17100,17355,17611 micro:24097,24367,24637,25661 \
	micro:32500,32868,33138 micro:32500,32820
test-micro-ttft-fast-gpu: test-micro-ttft-fast-kernels-gpu test-micro-ttft-fast-layers-gpu
.PHONY: test-prefill-mhc-rows-gpu test-fork-tailnorm-gpu
test-prefill-mhc-rows-gpu: $(BUILD)/test_micro_ttft_fast_gpu
	./$<

$(BUILD)/test_fork_tailnorm_gpu: tests/test_fork_tailnorm_gpu.cu src/runtime/01_device_primitives.cuh src/runtime/03_device_mem_mma.cuh src/runtime/05_embed_mhc.cuh src/runtime/18_dspark_kernels.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) tests/test_fork_tailnorm_gpu.cu -o $@

test-fork-tailnorm-gpu: $(BUILD)/test_fork_tailnorm_gpu
	./$<

test-micro-ttft-fast-kernels-gpu: $(BUILD)/test_csa2_indexer_gpu $(BUILD)/test_micro_ttft_fast_gpu
	./$(BUILD)/test_csa2_indexer_gpu 5
	./$(BUILD)/test_micro_ttft_fast_gpu
test-micro-ttft-fast-layers-gpu: $(BUILD)/test_prefill_m_invariance_gpu
	DS41_PREFILL_CUBLASLT=1 ./$< $(FPF_FAST_ARGS)
	DS41_PREFILL_CUBLASLT=1 MINV_GLP=1 ./$< $(FPF_FAST_ARGS)
	DS41_FORCE_PREFILL_FAST=31 DS41_PREFILL_CUBLASLT=1 ./$< $(FPF_MULTI_ARGS) $(MULTI_ARGS) $(FPF_SP_ARGS) $(SP_ARGS) $(FPF_TURN_ARGS) $(SP_TURN_ARGS)
	DS41_FORCE_PREFILL_FAST=31 DS41_PREFILL_CUBLASLT=1 MINV_GLP=1 ./$< $(FPF_MULTI_ARGS) $(MULTI_ARGS) $(FPF_SP_ARGS) $(SP_ARGS) $(FPF_TURN_ARGS) $(SP_TURN_ARGS)

.PHONY: test-gpu-gate
test-gpu-gate: $(BUILD)/test_c1_decode_gpu $(BUILD)/test_dspark_m3_pdl_gpu $(BUILD)/test_w4_swa_boundary_gpu $(BUILD)/test_ced_w2_tp4 $(BUILD)/test_prefill_m_invariance_gpu
	./$(BUILD)/test_c1_decode_gpu
	./$(BUILD)/test_dspark_m3_pdl_gpu
	./$(BUILD)/test_w4_swa_boundary_gpu
	./$(BUILD)/test_ced_w2_tp4
	./$(BUILD)/test_ced_w2_tp4 --p42d
	./$(BUILD)/test_prefill_m_invariance_gpu pfscratch:26166,30243 swab:26166,30243 $(MINV_ARGS)
	DS41_PF_SCRATCH=1 DS41_W2_DECOUPLED_TX=1 DS41_P32K_W2_DECOUPLED_TX=1 DS41_W2_DIRECT_MR_TX=1 DS41_W2_P42A_RESW2=0 DS41_PREFILL_SWA_BOUNDARY_AG=1 ./$(BUILD)/test_prefill_m_invariance_gpu p32k:26166,30243
	DS41_PF_SCRATCH=1 DS41_W2_DECOUPLED_TX=2 DS41_P32K_W2_DECOUPLED_TX=1 DS41_W2_DIRECT_MR_TX=1 DS41_W2_P42A_RESW2=0 DS41_PREFILL_SWA_BOUNDARY_AG=1 ./$(BUILD)/test_prefill_m_invariance_gpu p32k:26166,30243 p32k:32768

# The same rig with a runtime that fills every buffer read by a numerical-fault check with NaN.
.PHONY: test-quarantine-poison-gpu
$(BUILD)/ds41_tp4_runtime_poison.o: src/ds41_tp4_runtime.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -DDS41_TEST_POISON -c $< -o $@
$(BUILD)/test_quarantine_poison_gpu: tests/test_quarantine_poison_gpu.cu tests/test_prefill_m_invariance_gpu.cu tests/test_ced_tail_gpu.cu tests/prefill_mock_agreement.hpp $(BUILD)/ds41_tp4_runtime_poison.o $(MINV_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -DDS41_TEST_POISON -Itests $< $(BUILD)/ds41_tp4_runtime_poison.o $(filter-out %/ds41_tp4_runtime.o,$(MINV_OBJS)) -lcuda -lpthread -ldl -o $@

test-quarantine-poison-gpu: $(BUILD)/test_quarantine_poison_gpu
	./$<


.PHONY: test-l2pf-post-gpu
$(BUILD)/test_l2pf_post_gpu: tests/test_l2pf_post_gpu.cu tests/mhc_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Itests $< -o $@

test-l2pf-post-gpu: $(BUILD)/test_l2pf_post_gpu
	./$<

# DS41_L2PF_W1_WQB_TAIL: us saved per layer at 3..8 rows, and at the LM head and Engram boundaries.
.PHONY: test-l2pf-w1-wqb-gpu
test-l2pf-w1-wqb-gpu: $(BUILD)/test_l2pf_post_gpu
	./$< w1

.PHONY: test-ring-wait-gpu
$(BUILD)/test_ring_wait_gpu: tests/test_ring_wait_host.cpp tests/mhc_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -x cu -Xptxas=-v $< -o $@

test-ring-wait-gpu: $(BUILD)/test_ring_wait_gpu
	./$<

# Narrow prefill tiles for chunks of up to 128 rows against the 128-row reference kernels, byte for byte
# for M = 1..128, and the time of both. Synthetic weights, one GPU. Arguments: seeds, timing repeats.
.PHONY: test-prefill-narrow-gpu
$(BUILD)/test_prefill_narrow_gpu: tests/test_prefill_narrow_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-prefill-narrow-gpu: $(BUILD)/test_prefill_narrow_gpu
	./$<

.PHONY: test-kernel-micro-gpu
$(BUILD)/test_kernel_micro_gpu: tests/test_kernel_micro_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-kernel-micro-gpu: $(BUILD)/test_kernel_micro_gpu
	./$<

# Two-stage 4-bit certified LM head against the INT8 one. Speed verdict only with
# LMHEAD_G16_ARGS="--head model-000NN.safetensors --hidden hidden.bf16".
.PHONY: bench-lmhead-g16-gpu
$(BUILD)/bench_lmhead_g16_2stage_gpu: tests/bench_lmhead_g16_2stage_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

bench-lmhead-g16-gpu: $(BUILD)/bench_lmhead_g16_2stage_gpu
	./$< $(LMHEAD_G16_ARGS)

# The same kernels with the head shards of three ranks (43,104, 43,104 and 43,072 tokens), narrow and wide passes.
# Both always run; 3 means exact but slower than the limit.
.PHONY: test-tp3-lmhead-g16-gpu
test-tp3-lmhead-g16-gpu: $(BUILD)/bench_lmhead_g16_2stage_gpu
	@rc=0; ./$< --ranks 3 $(LMHEAD_G16_ARGS) || rc=$$?; ./$< --ranks 3 --wide $(LMHEAD_G16_ARGS) || rc=$$?; exit $$rc

# DS41_LMHEAD_G16_MAX_M=64 and DS41_DECODE_M64_FAST=1 at M = 17, 24, 32, 36, 40, 48, 56, 64: exactness and
# time of the LM head (LMHEAD_G16_ARGS as above, synthetic weights without them), then of attention and MoE.
# Both always run. The head exits with 3 when it is exact but not faster everywhere.
.PHONY: test-m64-fast-g16-gpu
test-m64-fast-g16-gpu: $(BUILD)/bench_lmhead_g16_2stage_gpu $(BUILD)/test_m32_fast_gpu
	@rc=0; ./$(BUILD)/bench_lmhead_g16_2stage_gpu --wide $(LMHEAD_G16_ARGS) || rc=$$?; \
	./$(BUILD)/test_m32_fast_gpu --m64 $(M64_FAST_ARGS) || rc=$$?; exit $$rc

# DS41_DSPARK_PREP_FAST and DS41_DSPARK_HEAD_G16: bits and times of the runtime kernels on one GPU.
# Real head rows and hidden states: DSPARK_PREP_G16_ARGS="--head model-000NN.safetensors --hidden hidden.bf16".
.PHONY: test-dspark-prep-g16-gpu
$(BUILD)/test_dspark_prep_g16_gpu: tests/test_dspark_prep_g16_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-dspark-prep-g16-gpu: $(BUILD)/test_dspark_prep_g16_gpu
	./$< $(DSPARK_PREP_G16_ARGS)

# DS41_DSPARK_MK_L2_KEEP_MIB: bytes and time of the draft rollout over the vocabulary of one node. No model needed.
.PHONY: test-dspark-mk-l2-gpu
$(BUILD)/test_dspark_mk_l2_gpu: tests/test_dspark_mk_l2_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
test-dspark-mk-l2-gpu: $(BUILD)/test_dspark_mk_l2_gpu
	./$< $(DSPARK_MK_L2_ARGS)

# DS41_DRAFT_VOCAB: draft head and rollout over the kept rows against all rows, bytes and time. No model needed.
.PHONY: test-draft-vocab-gpu
$(BUILD)/test_draft_vocab_gpu: tests/test_draft_vocab_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
test-draft-vocab-gpu: $(BUILD)/test_draft_vocab_gpu
	./$< $(DRAFT_VOCAB_ARGS)

# One node: the experts of a draft layer, old path against DS41_TP1_DSPARK_FAST_MOE, bytes and time. Then the M3 chain
# with hybrid scales, NaN and ties at expert width 2304. No model needed, about 5 GB.
.PHONY: test-tp1-dspark-moe-gpu
$(BUILD)/test_tp1_dspark_moe_gpu: tests/test_tp1_dspark_moe_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@
$(BUILD)/test_dspark_m3_pdl_2304_gpu: tests/test_dspark_m3_pdl_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_TEST_INTER=2304 -DDS41_RING_TEST_POLL_HOOK -Xptxas=--warn-on-spills $< -lpthread -o $@
test-tp1-dspark-moe-gpu: $(BUILD)/test_tp1_dspark_moe_gpu $(BUILD)/test_dspark_m3_pdl_2304_gpu
	./$(BUILD)/test_tp1_dspark_moe_gpu $(TP1_DSPARK_MOE_ARGS)
	./$(BUILD)/test_dspark_m3_pdl_2304_gpu

# Experts of the draft model that are read from a file while the GPU waits. No model needed, 8 GB of memory, 0.4 GB in $TMPDIR.
.PHONY: test-dspark-expert-store-gpu
$(BUILD)/test_dspark_expert_store_gpu: tests/test_dspark_expert_store_gpu.cu $(BUILD)/tp2_expert_offload.o $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) $(DSPARK_EXPERT_STORE_HEADERS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< $(BUILD)/tp2_expert_offload.o -lcuda -lpthread -ldl -o $@
test-dspark-expert-store-gpu: $(BUILD)/test_dspark_expert_store_gpu
	./$(BUILD)/test_dspark_expert_store_gpu $(DSPARK_EXPERT_STORE_ARGS)

.PHONY: test-decode-ar-wo-gpu
$(BUILD)/test_decode_ar_wo_gpu: tests/test_decode_ar_wo_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-decode-ar-wo-gpu: $(BUILD)/test_decode_ar_wo_gpu
	./$(BUILD)/test_decode_ar_wo_gpu

.PHONY: test-c1-ttft-gpu
$(BUILD)/test_c1_ttft_gpu: tests/test_c1_ttft_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-c1-ttft-gpu: $(BUILD)/test_c1_ttft_gpu
	./$(BUILD)/test_c1_ttft_gpu

.PHONY: test-nonmoe-gpu
$(BUILD)/test_nonmoe_gpu: tests/test_nonmoe_gpu.cu tests/mhc_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

test-nonmoe-gpu: $(BUILD)/test_nonmoe_gpu
	./$(BUILD)/test_nonmoe_gpu

.PHONY: test-c1-decode-gpu
$(BUILD)/test_c1_decode_gpu: tests/test_c1_decode_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BUILD)/test_sincosf_nostack_gpu: tests/test_sincosf_nostack_gpu.cu include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -o $@

$(BUILD)/test_prefill_inv_rope_gpu: tests/test_prefill_inv_rope_gpu.cu $(LIB_CUDA_HDRS) $(wildcard src/runtime/*.cuh) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -o $@

# DS41_PREFILL_FA_FAST_START against the default kernels on one GB10.
# Exit code 0 = exact and layers 0-1 faster, 1 = a byte differs, 3 = exact but too slow.
$(BUILD)/test_prefill_fa_faststart_gpu: tests/test_prefill_fa_faststart_gpu.cu tests/w2_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -o $@

.PHONY: test-prefill-fa-faststart-gpu
test-prefill-fa-faststart-gpu: $(BUILD)/test_prefill_fa_faststart_gpu
	./$< $(ARGS)

# Flash attention of all 64 heads on one GB10: the 16-head blocks against the CQSP-64 kernels, every byte, then time.
$(BUILD)/bench_fa_64h_gpu: tests/bench_fa_64h_gpu.cu tests/w2_gpu_fixture.cuh $(LIB_CUDA_HDRS) $(wildcard src/runtime/0*.cuh) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -o $@

$(BUILD)/test_kv_forms_gpu: tests/test_kv_forms_gpu.cu tests/w2_gpu_fixture.cuh $(LIB_CUDA_HDRS) $(wildcard src/runtime/*.cuh) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@

# The compressed KV pool in the bytes of different writers: equal values, and equal results of every reader.
.PHONY: test-kv-forms-gpu
test-kv-forms-gpu: $(BUILD)/test_kv_forms_gpu
	./$< $(ARGS)

.PHONY: bench-fa-64h-gpu
bench-fa-64h-gpu: $(BUILD)/bench_fa_64h_gpu
	./$< $(ARGS)

.PHONY: test-prefill-inv-rope-gpu
test-prefill-inv-rope-gpu: $(BUILD)/test_prefill_inv_rope_gpu
	./$<

# DS41_PREFILL_DENSE_PERSIST on one GB10 without a running server: every bit against the production kernels for four
# and three ranks with 0, 2 and 4 SMs left free, then time per layer and how long a high-priority kernel waits.
# PREFILL_DENSE_PERSIST_ARGS: --parity-only, --quick, --reps N.
.PHONY: test-prefill-dense-persist-gpu
$(BUILD)/test_prefill_dense_persist_gpu: tests/test_prefill_dense_persist_gpu.cu $(LIB_CUDA_HDRS) $(wildcard src/runtime/0*.cuh) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -lcuda -ldl -o $@

test-prefill-dense-persist-gpu: $(BUILD)/test_prefill_dense_persist_gpu
	./$< $(PREFILL_DENSE_PERSIST_ARGS)

.PHONY: test-sincosf-nostack-gpu
test-sincosf-nostack-gpu: $(BUILD)/test_sincosf_nostack_gpu
	./$<

test-c1-decode-gpu: $(BUILD)/test_c1_decode_gpu
	./$(BUILD)/test_c1_decode_gpu

.PHONY: test-dspark-lmhead-gpu
$(BUILD)/test_dspark_lmhead_gpu: tests/test_dspark_lmhead_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler=-pthread $< -o $@

test-dspark-lmhead-gpu: $(BUILD)/test_dspark_lmhead_gpu
	./$(BUILD)/test_dspark_lmhead_gpu

.PHONY: test-dense-dspark-gpu
$(BUILD)/test_dense_dspark_gpu: tests/test_dense_dspark_gpu.cu include/ds41_dspark_packed_head.hpp include/ds41_z2b_mxfp8.cuh include/ds41_z2b_mxfp8_cuda.cuh include/ds41_z2b_mxfp8.hpp include/ds41_dspark_int8_head.cuh include/ds41_dspark_fast_body.cuh include/ds41_decode_fused.cuh include/ds41_decode_evict_first.hpp include/ds41_cuda_primitives.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xcompiler=-pthread $< -o $@

test-dense-dspark-gpu: $(BUILD)/test_dense_dspark_gpu
	./$(BUILD)/test_dense_dspark_gpu

.PHONY: test-dense-gemv-gpu check-dense-gemv-sass
$(BUILD)/test_dense_gemv_gpu: tests/test_dense_gemv_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -o $@

# CUDA 13.0 and 13.5 moved a read of the P12 kernel over its wait, see tests/check_early_reads.py.
check-dense-gemv-sass: $(BUILD)/test_dense_gemv_gpu
	$(dir $(firstword $(NVCC)))cuobjdump -sass $< | python3 -B tests/check_early_reads.py

test-dense-gemv-gpu: check-dense-gemv-sass
	./$(BUILD)/test_dense_gemv_gpu

# The search for the 512 old tokens in a decode step, on one GB10. 0.6 GB, no model.
.PHONY: test-kv-search-gpu
$(BUILD)/test_kv_search_gpu: tests/test_kv_search_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

test-kv-search-gpu: $(BUILD)/test_kv_search_gpu
	./$<

# DS41_DECODE_M32_FAST: old against new at M = 8, 9, 12, 16, 17, 24, 32 on one GB10.
.PHONY: test-m32-fast-gpu
$(BUILD)/test_m32_fast_gpu: tests/test_m32_fast_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

test-m32-fast-gpu: $(BUILD)/test_m32_fast_gpu
	./$<

# wo_a at 49..64 decode rows: the wide kernel of DS41_DECODE_M64_FAST bit 2 against the kernel that ran there
# before. Every byte, for the head groups of each rank of three and four, then the time of 40 layers. 1.3 GB.
.PHONY: test-woa-dispatch-gpu
$(BUILD)/test_woa_dispatch_gpu: tests/test_woa_dispatch_gpu.cu $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

test-woa-dispatch-gpu: $(BUILD)/test_woa_dispatch_gpu
	./$<

# The L2 prefetch beside the attention core with the shapes of one, two and four nodes: bytes of wo_a and wo_b against no
# prefetch, then the time for several sizes. 1.8 GB.
.PHONY: test-attn-core-l2pf-gpu
$(BUILD)/test_attn_core_l2pf_gpu: tests/test_attn_core_l2pf_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

test-attn-core-l2pf-gpu: $(BUILD)/test_attn_core_l2pf_gpu
	./$<

# DS41_DECODE_M192_FAST: every bit against 0 on one GB10. Bytes at M = 65, 80, 96, 128, 129, 144, 160,
# 191 and 192, time at 80, 96, 128, 144, 160 and 192.
# About 7 GB of synthetic weights. M192_FAST_ARGS: any of attn engram shared router w1w3 head step.
.PHONY: test-m192-fast-gpu
$(BUILD)/test_m192_fast_gpu: tests/test_m192_fast_gpu.cu $(QUARANTINE_GPU_OBJS) $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills $< $(QUARANTINE_GPU_OBJS) -libverbs -lcuda -lpthread -ldl -o $@

test-m192-fast-gpu: $(BUILD)/test_m192_fast_gpu
	./$< $(M192_FAST_ARGS)

.PHONY: test-mid-conc-gpu
test-mid-conc-gpu: $(BUILD)/test_m192_fast_gpu
	./$< mid

# Single-GPU GB10 (sm_121a) 0-ULP verification for TP=2 (I_rank=1152, W=2) decode/prefill MoE,
# Split-Dispatch Hybrid RAM + Cold Zero-Copy MoE, W=2 wo_b TMA kernels, and DSpark MoE.
.PHONY: test-tp2-shard-oracle-gpu check-tp2-sass
$(BUILD)/test_tp2_shard_oracle_gpu: tests/test_tp2_shard_oracle_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=-v,--warn-on-spills $< -lcuda -lpthread -ldl -o $@

check-tp2-sass: $(BUILD)/test_tp2_shard_oracle_gpu
	$(dir $(firstword $(NVCC)))cuobjdump -sass $< | awk -v allow_zero=1 -f tests/check_ldgsts.awk

test-tp2-shard-oracle-gpu: check-tp2-sass
	./$(BUILD)/test_tp2_shard_oracle_gpu $(TP2_ORACLE_ARGS)

# The three ranks of world_size 3 one after the other on one GB10, against world_size 1. No network, no
# engine, about 5 GB. TP3_ORACLE_ARGS="PACK_DIR [--layers 0,20] [--tp4-pack DIR]": real weights.
.PHONY: test-tp3-shard-oracle-gpu
$(BUILD)/test_tp3_shard_oracle_gpu: tests/test_tp3_shard_oracle_gpu.cu tests/tp3_shard_oracle.hpp $(wildcard src/runtime/*.cuh) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills $< -lpthread -ldl -o $@

test-tp3-shard-oracle-gpu: $(BUILD)/test_tp3_shard_oracle_gpu
	./$< $(TP3_ORACLE_ARGS)

# The Direct-MR ring of world_size 3 on one GB10: three slabs, proxies and streams, memcpy instead of a
# NIC. Reductions, all-gathers, GPU merges, block verify, fused mHC, graph replay, slow and dead ranks.
.PHONY: test-ring3-gpu
$(BUILD)/test_ring3_gpu: tests/test_ring3_gpu.cu src/gpu_direct_ring.cpp src/runtime/16a_argmax_merge.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills $< src/gpu_direct_ring.cpp -lcuda -lpthread -o $@

test-ring3-gpu: $(BUILD)/test_ring3_gpu
	./$<

# DS41_RING4_PAIRED_RS on one GB10: four slabs, proxies and streams, memcpy instead of a NIC. The launch chains of
# the prefill reduce-scatter, paired and unpaired, bit for bit against the host, and a missing rank.
.PHONY: test-ring4-paired-rs-gpu
$(BUILD)/test_ring4_paired_rs_gpu: tests/test_ring4_paired_rs_gpu.cu src/gpu_direct_ring.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xptxas=--warn-on-spills $< src/gpu_direct_ring.cpp -lcuda -lpthread -o $@

test-ring4-paired-rs-gpu: $(BUILD)/test_ring4_paired_rs_gpu
	./$<

# The decode kernels of three ranks on one GB10, bit for bit: split LPT, its overlap for one stream and for
# 9..64 rows, and the drafter's M3 chain at expert width 768 (the tests of width 576, compiled again), then
# the reads with uneven row shards. No network and no model pack, about 13 GB.
TP3_WIDTH_GPU := $(addprefix $(BUILD)/,test_lpt_moe_768_gpu test_c1_decode_768_gpu test_m32_fast_768_gpu test_dspark_m3_pdl_768_gpu)
.PHONY: test-tp3-width-gpu
$(TP3_WIDTH_GPU): $(BUILD)/%_768_gpu: tests/%_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DDS41_TEST_INTER=768 $(TP3_WIDTH_DEFS) -Xptxas=--warn-on-spills $< -lpthread -o $@
$(BUILD)/test_dspark_m3_pdl_768_gpu: TP3_WIDTH_DEFS := -DDS41_RING_TEST_POLL_HOOK
$(BUILD)/test_tp3_sharded_reads_gpu: tests/test_tp3_sharded_reads_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -lpthread -o $@

test-tp3-width-gpu: $(TP3_WIDTH_GPU) $(BUILD)/test_tp3_sharded_reads_gpu
	set -e; for t in $^; do ./$$t; done

# Kernels against a reference, bit for bit, on one GB10. No network and no model pack.
KERNEL_PARITY_GPU := $(addprefix $(BUILD)/,test_asym_bayes_gpu test_block_verify_gpu test_ced_w2_slots_gpu test_cqsp64_enc_gpu test_direct_mr_cdfp16_gpu test_direct_mr_lpt_gpu test_dspark_epilogue_gpu test_dspark_qmix_packets_gpu test_expert_tile_order_gpu test_kv_pair_carry_gpu test_moe_tma_gpu test_res16_adapter_gpu test_res16_recurrent_gpu test_tma_gemm_gpu)
.PHONY: test-kernel-parity-gpu
$(KERNEL_PARITY_GPU): $(BUILD)/%_gpu: tests/%_gpu.cu src/gpu_direct_ring.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $< src/gpu_direct_ring.cpp -lcublasLt -lcublas -libverbs -lcuda -lpthread -ldl -o $@

# These need the runtime.
RUNTIME_PARITY_GPU := $(addprefix $(BUILD)/,test_cert_head_gpu test_fused_router_gpu)
RUNTIME_PARITY_OBJS := $(filter-out $(BUILD)/ds41_engine.o,$(LIB_CUDA_OBJS))
$(RUNTIME_PARITY_GPU): $(BUILD)/%_gpu: tests/%_gpu.cu $(RUNTIME_PARITY_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) $< $(RUNTIME_PARITY_OBJS) -lcublasLt -lcublas -libverbs -lcuda -lpthread -ldl -o $@

test-kernel-parity-gpu: $(KERNEL_PARITY_GPU) $(RUNTIME_PARITY_GPU)
	set -e; for t in $^; do ./$$t; done

.PHONY: test-wide-csr-gpu
$(BUILD)/test_wide_csr_gpu: tests/test_wide_csr_gpu.cu include/ds41_wide_csr.cuh include/ds41_router_guard.cuh include/ds41_pack.h include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

test-wide-csr-gpu: $(BUILD)/test_wide_csr_gpu
	./$<

# Three ranks: `wo_b` cut by rows instead of columns, on one GB10. Prints PASS, PARTLY or STOP against 10 us
# per layer, runs for a few seconds. WOB_ROWS_ARGS="--wait-us 7 --reps 200 --rows 1,5,8"
.PHONY: bench-tp3-wob-rowslices-gpu
$(BUILD)/bench_tp3_wob_rowslices_gpu: tests/bench_tp3_wob_rowslices_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

bench-tp3-wob-rowslices-gpu: $(BUILD)/bench_tp3_wob_rowslices_gpu
	./$< $(WOB_ROWS_ARGS)

# Three ranks: the router + shared-expert grid of width 768 in one wave (DS41_TP3_ROUTER_ONE_WAVE), on one
# GB10. Compares every bit with the old grid, then times 40 layers with cold L2. Width 576 is the control.
# Also DS41_TP3_ROUTER_RANK2: router alone on rank 2, shared expert alone and the CSR from a packet on the others,
# with one verdict for =1 (up to 16 rows) and one for =2 (up to 32).
# ROUTER_SHARED_ARGS="--reps 60 --rows 1,8,32 [--gather-us 8] [--check]"
.PHONY: bench-tp3-router-shared-gpu
$(BUILD)/bench_tp3_router_shared_gpu: tests/bench_tp3_router_shared_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

bench-tp3-router-shared-gpu: $(BUILD)/bench_tp3_router_shared_gpu
	./$< $(ROUTER_SHARED_ARGS)

# Three ranks: `wq_b` with fewer heads on ranks 0 and 1 (DS41_TP3_QTAIL_HEADS), on one GB10. Compares every bit,
# then times 24 heads against 22, 20 and 18, and what rank 2 does instead. Prints PASS or STOP against 8 us per
# layer at 6 rows. QTAIL_ARGS="--reps 200 --rows 2,6,12,16,32 [--check]"
.PHONY: bench-tp3-qtail-gpu
$(BUILD)/bench_tp3_qtail_gpu: tests/bench_tp3_qtail_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

bench-tp3-qtail-gpu: $(BUILD)/bench_tp3_qtail_gpu
	./$< $(QTAIL_ARGS)

# DS41_DECODE_EVICT_FIRST: bytes of every hinted launcher against 0, then 40 layers beside a hot set, on
# one GB10. About 1 GB of synthetic weights. EVICT_FIRST_ARGS=--no-timing for the bytes only.
# The SASS check runs first. CUDA 13.0 can compile a hinted cp.async to LDGSTS with an odd uniform
# register as descriptor, an illegal instruction. Such a kernel would only fail when it is launched.
.PHONY: test-decode-evict-first-gpu check-decode-evict-first-sass
$(BUILD)/test_decode_evict_first_gpu: tests/test_decode_evict_first_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=--warn-on-spills $< -o $@

check-decode-evict-first-sass: $(BUILD)/test_decode_evict_first_gpu
	$(dir $(firstword $(NVCC)))cuobjdump -sass $< | awk -f tests/check_ldgsts.awk

test-decode-evict-first-gpu: check-decode-evict-first-sass
	./$(BUILD)/test_decode_evict_first_gpu $(EVICT_FIRST_ARGS)

.PHONY: test-attn-router-gpu
$(BUILD)/test_attn_router_gpu: tests/test_attn_router_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -o $@

test-attn-router-gpu: $(BUILD)/test_attn_router_gpu
	./$<

# Decode attention kernels against each other, 16 heads (four ranks) and 24 (ranks 0 and 1 of three).
.PHONY: test-attn-swa-gpu
$(BUILD)/test_attn_swa_gpu: tests/test_attn_swa_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v,--warn-on-spills $< -o $@

test-attn-swa-gpu: $(BUILD)/test_attn_swa_gpu
	./$<

.PHONY: test-ced-w2-gpu
$(BUILD)/test_ced_w2_gpu: tests/test_ced_w2_gpu.cu tests/shared_w2_reference.cuh tests/w2_gpu_fixture.cuh tests/prefill_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -lcuda -o $@

test-ced-w2-gpu: $(BUILD)/test_ced_w2_gpu
	./$<

.PHONY: test-ced-w2-tp4
$(BUILD)/test_ced_w2_tp4: tests/test_ced_tail_gpu.cu $(LIB_CUDA_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler=-pthread $< $(LIB_CUDA_OBJS) -libverbs -lcuda -ldl -o $@

test-ced-w2-tp4: $(BUILD)/test_ced_w2_tp4
	./$< --p42d

.PHONY: test-pf-glue-gpu bench-pf-glue-gpu
$(BUILD)/bench_pf_glue_gpu: tests/bench_pf_glue_gpu.cu $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@
$(BUILD)/test_ring_wide_copy_gpu: tests/test_ring_wide_copy_gpu.cu src/gpu_direct_ring.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $< -lcuda -o $@
test-pf-glue-gpu: $(BUILD)/bench_pf_glue_gpu $(BUILD)/test_ring_wide_copy_gpu
	./$(BUILD)/bench_pf_glue_gpu eq
	./$(BUILD)/test_ring_wide_copy_gpu
bench-pf-glue-gpu: $(BUILD)/bench_pf_glue_gpu $(BUILD)/test_ring_wide_copy_gpu
	./$(BUILD)/bench_pf_glue_gpu
	./$(BUILD)/test_ring_wide_copy_gpu bench

.PHONY: test-prefill-18k-gpu
$(BUILD)/test_prefill_18k_gpu: tests/test_prefill_18k_gpu.cu tests/w2_gpu_fixture.cuh tests/prefill_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -lcuda -o $@

test-prefill-18k-gpu: $(BUILD)/test_prefill_18k_gpu
	./$<

.PHONY: test-prefill-launchers-gpu
$(BUILD)/test_prefill_launchers_gpu: tests/test_prefill_launchers_gpu.cu tests/w2_gpu_fixture.cuh tests/prefill_gpu_fixture.cuh $(P42E_HEADERS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -lcuda -o $@

test-prefill-launchers-gpu: $(BUILD)/test_prefill_launchers_gpu
	./$<

.PHONY: test-resw2-gpu
$(BUILD)/test_resw2_gpu: tests/test_resw2_gpu.cu tests/w2_gpu_fixture.cuh $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -Xptxas=-v $< -o $@

test-resw2-gpu: $(BUILD)/test_resw2_gpu
	./$<

.PHONY: test-glp-gpu
$(BUILD)/test_glp_gpu: tests/test_glp_gpu.cu src/ds41_glp.cpp include/ds41_glp.hpp kernels/ds41_glp.cu include/ds41_config.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) tests/test_glp_gpu.cu src/ds41_glp.cpp -o $@

test-glp-gpu: $(BUILD)/test_glp_gpu
	./$<

.PHONY: test-glp-fused-gpu
$(BUILD)/test_glp_fused_gpu: tests/test_glp_fused_gpu.cu src/runtime/05b_glp_fused.cuh src/runtime/05_embed_mhc.cuh kernels/ds41_glp.cu src/ds41_glp.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) tests/test_glp_fused_gpu.cu src/ds41_glp.cpp -libverbs -lcuda -ldl -o $@

test-glp-fused-gpu: $(BUILD)/test_glp_fused_gpu
	./$<

.PHONY: test-glp-pingpong-gpu
$(BUILD)/test_glp_pingpong_gpu: tests/test_glp_pingpong_gpu.cu src/runtime/05b_glp_fused.cuh src/runtime/04_prefill_wire_philox.cuh kernels/ds41_glp.cu src/ds41_glp.cpp $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) tests/test_glp_pingpong_gpu.cu src/ds41_glp.cpp -libverbs -lcuda -ldl -o $@

test-glp-pingpong-gpu: $(BUILD)/test_glp_pingpong_gpu
	./$<

# Four in-process ranks, all layers. MINV_PACK / MINV_TOKENS select real weights and a real prompt.
$(BUILD)/test_glp_pingpong_runtime_gpu: tests/test_glp_pingpong_runtime_gpu.cu tests/test_prefill_m_invariance_gpu.cu tests/test_ced_tail_gpu.cu $(LIB_CUDA_OBJS) $(LIB_CUDA_HDRS) | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) $(LIB_CUDA_DEFS) -Xcompiler=-pthread $< $(LIB_CUDA_OBJS) -libverbs -lcuda -ldl -o $@

-include $(wildcard $(BUILD)/*.d $(BUILD)/host/*/*.d $(ASAN_BUILD)/*.d $(ASAN_BUILD)/host/*/*.d)
