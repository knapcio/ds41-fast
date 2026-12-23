#pragma once

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ds41::p38a {

// The switch is fixed before allocation and capture. The P36A prefix stays
// readable by the old reporter, including when detail is disabled.
inline bool detail() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("DS41_P38A_PROF");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t preload_hint(int rows, bool fused, bool pdl) {
    static const bool enabled = c1::opt_in(std::getenv("DS41_P38A_WAIT_PDL"));
    return mhc_behind_ar::can_overlap_wait_preload(rows, fused, pdl, enabled)
        ? comm::kRingLocalPdlConsumer : 0u;
}

inline bool split_prefetch(int rows) {
    static const bool enabled = c1::opt_in(std::getenv("DS41_P38A_QKV_PREFETCH"));
    return enabled && rows >= 1 && rows <= 8;
}

enum Mark {
    QReady, QDone, QNorm, QPath, WoA, WoB, WoPath, MoePath,
    AttnBegin, AttnEnd, AttnOp, MoeBegin, MoeEnd, MoeOp,
    AttnMhcStart, AttnMhcEnd, MoeMhcStart, MoeMhcEnd, QPoll, Stride
};
enum Path : unsigned {
    Sharded = 1, Direct = 2, Z2bQ = 4, Z2bA = 8, Z2bB = 16, Waves = 32, AgWait = 64
};
constexpr int offset(int layer, Mark mark) {
    return p36a::StampCount + layer * Stride + mark;
}
constexpr size_t Words = p36a::StampCount + kNumLayers * Stride;
inline size_t bytes() { return detail() ? Words * sizeof(uint64_t) : p36a::StampBytes; }

struct ArTimes {
    uint64_t before{}, poll{}, tail{}, other{};
    int one{}, rsag{}, direct{}, waves{}, missing{};
    void add(uint64_t start, uint64_t end, const uint64_t* w, uint64_t path) {
        direct += (path & Direct) != 0;
        waves += (path & Waves) != 0;
        const bool rs = w[2] == static_cast<uint32_t>(comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND);
        const bool hop = w[2] == static_cast<uint32_t>(comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP);
        // A combined CTA, alternate transport or stale record has no split.
        if (!(rs || hop) || w[0] < start || w[1] < w[0] || w[1] > end) {
            other += end - start;
            ++missing;
            return;
        }
        rsag += rs;
        one += hop;
        before += w[0] - start;
        poll += w[1] - w[0];
        tail += end - w[1];
    }
    // Counts a deferred mHC projection only if both its stamps fall inside this
    // AR window. With DS41_MHC_SIDE_STREAM != 0 (default 1) the stamps are
    // written from the side stream and the projection usually starts before the
    // window (mode 1: attention at the attention core, FFN at FFN entry), so
    // mhc_inclusive/deferred under-report (typically 0). Profile with
    // DS41_MHC_SIDE_STREAM=0 to measure the projection itself.
    uint64_t mhc{};
    int deferred{};
    void add_mhc(uint64_t start, uint64_t end, const uint64_t* pair) {
        if (pair[0] >= start && pair[1] >= pair[0] && pair[1] <= end) {
            mhc += pair[1] - pair[0];
            ++deferred;
        }
    }
    void print(int rank, const char* label) const {
        std::fprintf(stderr, "[ds41_prof] rank=%d P38A %s unit=us before_wait=%.2f wait=%.2f "
            "after_wait=%.2f unsplit=%.2f one=%d rsag=%d producer_dmr=%d waves=%d missing=%d "
            "mhc_inclusive=%.2f deferred=%d\n",
            rank, label, before*.001, poll*.001, tail*.001, other*.001, one, rsag, direct, waves, missing,
            mhc*.001, deferred);
    }
};

struct Trace {
    ArTimes attn{}, moe{};
    uint64_t qa{}, ag{}, norms{}, qb{}, wa{}, wb{}, q_other{}, wo_other{};
    uint64_t ag_poll{};
    int ag_samples{};
    int shard{}, direct{}, zq{}, za{}, zb{};
    void add(const uint64_t* stamps, int layer) {
        const auto* base = stamps + p36a::offset(layer, p36a::AttnMhc);
        const auto* row = stamps + offset(layer, QReady);
        const auto q = base[p36a::AttnQkv], ke = base[p36a::AttnKvIdxFlash];
        const auto w = base[p36a::AttnWoAr], f = base[p36a::FfnMhc];
        const auto m = base[p36a::MoeAr], end = base[p36a::LayerEnd];
        const auto qp = row[QPath], wp = row[WoPath];
        shard += (qp & Sharded) != 0;
        direct += (qp & Direct) != 0;
        zq += (qp & Z2bQ) != 0;
        za += (wp & Z2bA) != 0;
        zb += (wp & Z2bB) != 0;
        const auto done = qp & Sharded ? row[QDone] : row[QReady];
        if (q <= row[QReady] && row[QReady] <= done &&
            done <= row[QNorm] && row[QNorm] <= ke) {
            qa += row[QReady] - q;
            ag += done - row[QReady];
            if ((qp & AgWait) && row[QReady] <= row[QPoll] && row[QPoll] <= done) {
                ag_poll += done - row[QPoll];
                ++ag_samples;
            }
            norms += row[QNorm] - done;
            qb += ke - row[QNorm];
        } else q_other += ke - q;
        auto tx = row[WoB];
        if (w <= row[WoA] && row[WoA] <= tx && tx <= f) {
            wa += row[WoA] - w;
            wb += tx - row[WoA];
        } else {
            wo_other += f - w;
            tx = f;
        }
        attn.add(tx, f, row + AttnBegin, wp);
        moe.add(m, end, row + MoeBegin, row[MoePath]);
        attn.add_mhc(w, f, row + AttnMhcStart);
        moe.add_mhc(m, end, row + MoeMhcStart);
    }
    void print(int rank, int rows) const {
        std::fprintf(stderr, "[ds41_prof] rank=%d P38A M=%d unit=us q_a_kv=%.2f ag=%.2f norms=%.2f "
            "q_b=%.2f q_unsplit=%.2f wo_a=%.2f wo_b=%.2f wo_unsplit=%.2f "
            "sharded=%d ag_dmr=%d z2b_qb=%d z2b_woa=%d z2b_wob=%d ag_poll=%.2f ag_samples=%d\n",
            rank, rows, qa*.001, ag*.001, norms*.001, qb*.001, q_other*.001, wa*.001, wb*.001,
            wo_other*.001, shard, direct, zq, za, zb, ag_poll*.001, ag_samples);
        attn.print(rank, "attn");
        moe.print(rank, "moe");
    }
};

enum Prep { SeedDone, HfdDone, MissDone, GraphStart, ProjStart, AgStart, AgEnd, PrepCount };

struct PrepTimes {
    double us[PrepCount + 1]{};
    bool valid{};
};

// Optional prologue and AG nodes can be absent on a particular replay.
// Their previous timestamps must never be subtracted from the current step.
inline PrepTimes prep_times(uint64_t begin, uint64_t end, const uint64_t* marks) {
    PrepTimes result;
    if (!begin || end < begin || !marks) return result;
    auto prev = begin;
    for (int i = 0; i < PrepCount; ++i) {
        if (i >= ProjStart && marks[i] < begin) break;
        if (marks[i] < prev || marks[i] > end) return {};
        result.us[i] = (marks[i] - prev) * 0.001;
        prev = marks[i];
    }
    result.us[PrepCount] = (end - prev) * 0.001;
    result.valid = true;
    return result;
}

#ifdef __CUDACC__
static __global__ void mark_kernel(uint64_t* stamp, uint64_t* path, unsigned flags) {
    *stamp = comm::ring_timer_ns();
    if (path) *path = flags;
}

// Sample after post-norms to preserve the wait -> PDL consumer edge.
static __global__ void qkv_norm_done_kernel(uint64_t* row, const comm::GpuRingDevState* ds) {
    row[QNorm] = comm::ring_timer_ns();
    const bool match = ds && !ds->fault_cached && ds->profile_decode_wait &&
        ds->wait_seq == ds->gpu_seq_counter &&
        ds->slot_op[comm::ring_slot_index(ds->wait_seq, ds->initial_seq)] ==
            static_cast<uint32_t>(comm::GpuDirectRingOp::ALLGATHER_BF16_1HOP);
    row[QPoll] = match ? ds->wait_begin_ns : 0;
    row[QDone] = match ? ds->wait_end_ns : 0;
}

static __global__ void end_kernel(uint64_t* stamp, uint64_t* times, const comm::GpuRingDevState* ds) {
    *stamp = comm::ring_timer_ns();
    if (ds && !ds->fault_cached && ds->profile_decode_wait && ds->wait_seq == ds->gpu_seq_counter) {
        times[0] = ds->wait_begin_ns;
        times[1] = ds->wait_end_ns;
        times[2] = ds->slot_op[comm::ring_slot_index(ds->wait_seq, ds->initial_seq)];
    } else {
        times[0] = times[1] = times[2] = 0;
    }
}
#endif

} // namespace ds41::p38a
