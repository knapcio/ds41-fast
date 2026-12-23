// ============================================================================
// ds41_mhc_shard_tx_body.cuh: body of the attention mHC senders in ds41_mhc_sharded.cuh.
//
// Included inside each kernel, with `Shape` naming the splits of the rank. It is text and not a function
// because nvcc 13.5 compiles the four-rank kernel to other instructions when the body moves into one.
// No include guard: it is included more than once.
// ============================================================================
    namespace sh = ds41::mhc_sharded;
    const int n8_id    = static_cast<int>(blockIdx.x); // 0..2
    const int local_sk = static_cast<int>(blockIdx.z);
    if (n8_id >= sh::kOutBlocks || local_sk >= Shape::kSplitsLocal) return;

    __shared__ __align__(16) uint4 smA[2][16][8];
    __shared__ __align__(16) uint4 smB[2][3][8][8];

    const int sk = Shape::split_begin(rank) + local_sk;
    float s0 = 0.0f, s1 = 0.0f;
    dev_mhc_split40_single_f32_m8(h4, hc_fn_f32, M, H, n8_id, sk, smA, smB, s0, s1);

    const int tid  = static_cast<int>(threadIdx.x);
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int grp  = Shape::group_of(rank, local_sk);
    const int grp_cnt = Shape::group_splits(rank, grp);

    if (mw == 0) {
        const int row = lane >> 2;
        const int c0  = n8_id * 8 + (lane & 3) * 2;
        if (row < M) {
            __stcg(stage_splits + sh::local_stage_index<Shape::kSplitsLocal>(row, c0 + 0, local_sk), s0);
            __stcg(stage_splits + sh::local_stage_index<Shape::kSplitsLocal>(row, c0 + 1, local_sk), s1);
        }
        __threadfence();
        __syncwarp();
        bool is_grp_last = false;
        if (lane == 0) {
            is_grp_last = dev_mhc_group_last_arrival(grp_ctr + n8_id * Shape::kGroups + grp,
                                                     static_cast<uint32_t>(grp_cnt));
        }
        is_grp_last = (__shfl_sync(0xFFFFFFFFu, is_grp_last ? 1 : 0, 0) != 0);
        if (is_grp_last) {
            // Lane 0 performed atom.acq_rel.gpu; __shfl_sync carries no memory
            // ordering for lanes 1..31, so synchronize warp and fence GPU scope
            // before cooperative __ldcg reads of sibling CTAs' staged splits.
            __syncwarp();
            __threadfence();
            const uint64_t next_seq = dmr_ds->gpu_seq_counter + 1ull;
            const bool ok = ds41::comm::ds41_ring_wait_send_credit_multi_cta_warp_device(dmr_ctrl, dmr_ds, next_seq);
            if (ok) {
                const uint32_t sidx = ds41::comm::ring_slot_index(next_seq, dmr_ds->initial_seq);
                float* dst = reinterpret_cast<float*>(dmr_ds->tx_buf[sidx] + byte_off);
                const int local_beg = Shape::group_begin(rank, grp);
                dev_mhc_reduce_and_store_group_warp0<Shape>(
                    stage_splits, dst, M, n8_id, grp, local_beg, grp_cnt, lane);
                __threadfence_system();
            }
        }
        __syncwarp();
        if (lane == 0) {
            if (ds41::decode_fused::detail::last_arrival(&wave_sync->qkv_direct_mr_cta_done, total_wave_ctas)) {
                const uint64_t seq = ds41::comm::ds41_ring_signal_ready_device(
                    dmr_ctrl, ds41::comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP,
                    total_elems_u16, static_cast<uint32_t>(sizeof(uint16_t)), ring_flags,
                    dmr_ds, /*skip_ctrl_fault_check=*/true);
                if (seq_out != nullptr) *seq_out = seq;
            }
        }
    }
