// tests/test_early_work_gpu.cu — DS41_EARLY_WORK against the serial order, bit for bit, and its timing
//
// One rank of a TP4 world runs the single-stream loop (verify M rows, accept a prefix, commit, draft
// K=5) through the real runtime and its captured graphs. The collectives are mocks: they wait as long
// as the network would and give each "peer" slot the local bytes with its low bits changed, the same way
// on the GPU ring and on the host links, so a wrong slot, layout or carrier shows up in the bits.
// The numbers are not model output.
//
//   test_early_work_gpu PACK            every mask against mask 0 (exit 1 on any difference)
//   test_early_work_gpu PACK poison     only the checks that a rolled-back window entry is never read
//   test_early_work_gpu PACK spans [R]  verify DSpark wait L2PF rank-local spans for rank R (0..3)
//   EARLY_WORK_BREAK=1 ...              positive control: masks 1 and 15 must fail, the others pass
//   test_early_work_gpu PACK bench M LATE_US [REPS]   ms/step per mask only, interleaved A..F F..A
//
// PACK: a rank 0 pack with DSpark (`MINI` packs whose layers alias a few experts are enough).
#include "ds41_tp4_runtime.hpp"
#include "ds41_early_work.hpp"
#include "ds41_l2pf_windows.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ds41::runtime;
using Clock = std::chrono::steady_clock;

#define DIE(...) do { std::printf(__VA_ARGS__); std::printf("\n"); std::fflush(stdout); std::_Exit(2); } while (0)
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) DIE("%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(e_)); } while (0)

static double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }
static void spin_us(double us) { auto t = Clock::now(); while (us_since(t) < us) {} }
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

__device__ void wait_ns(unsigned ns) {
    unsigned long long a, b;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); } while (b - a < ns);
}
__global__ void net_wait_k(unsigned ns) { wait_ns(ns); }
// Sum of four "ranks": an exact scaling, so the residual stream stays in range.
__global__ void ar_k(float* d, size_t n) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) d[i] *= 2.0f;
}
__global__ void ag16_k(const uint16_t* in, uint16_t* out, size_t n, unsigned flip) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < 4 * n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = in[i % n] ^ (flip ? uint16_t(i / n) : uint16_t(0));
}

struct Step { // everything the engine can see after a step
    std::vector<int32_t> tok, draft;
    std::vector<double> score;
    std::vector<float> conf;
    uint64_t window = 0;
    // Bits: 1 tokens, 2 scores, 4 drafts, 8 draft confidences, 16 window KV.
    int diff(const Step& o) const {
        return (tok != o.tok) | (score.size() != o.score.size() || std::memcmp(score.data(), o.score.data(), score.size() * 8)) << 1 |
               (draft != o.draft) << 2 | (std::memcmp(conf.data(), o.conf.data(), conf.size() * 4) != 0) << 3 | (window != o.window) << 4;
    }
};

enum Event {
    kNone, kFinishAndPark, kCancelAfterVerify, kCancelBeforeVerify,
    kInvalidate, // the DSpark graphs are dropped while the seed graph runs, before the commit
    kFork,       // the last row is a fork sibling of row 1 (same position) and wins
    kRollback    // one committed row is taken back (a stop string)
};

struct Rig {
    ds41::pack::PackVmmLoader loader;
    Ds41ModelWeights w;
    Ds41Tp4Runtime rt;
    __nv_bfloat16* h_rows[2]{};
    cudaEvent_t ev[2]{};
    cudaStream_t l14_stream = nullptr;
    int host_gathers = 0, ring_gathers = 0, full_rollbacks = 0;
    int bound_rank = 0;
    uint32_t dspark_l2pf_sites_seen = 0u;
    int dspark_l2pf_calls = 0;
    int dspark_l2pf_errors = 0;
    struct DsparkObservedSpan {
        const void* p0 = nullptr;
        size_t      b0 = 0u;
        const void* p1 = nullptr;
        size_t      b1 = 0u;
        int         M  = 0;
    };
    DsparkObservedSpan dspark_site_spans[6]{};
    const bool broken = std::getenv("EARLY_WORK_BREAK") != nullptr; // positive control: one wrong peer slot
    int poison = 0; // before the draft after a rollback, overwrite: 1 the rolled-back row's ring entry, 2 a live one
                    // (12 positions back: the rows of this step are still pending in the off arm and would be written again)
    double l1_ready_us = 0, seam_accept_us = 0, seam_plan_us = 0;
    Clock::time_point fwd_t0;

    explicit Rig(const char* pack, int rank = 0) : bound_rank(rank) {
        std::string err;
        if (!loader.load_file(pack, true)) DIE("load %s", pack);
        if (!w.bind_from_pack(loader, rank, 4, true, &err)) DIE("bind: %s", err.c_str());
        for (int i = 0; i < 2; ++i) { CU(cudaHostAlloc(&h_rows[i], 64 * kEngramFlatDim * 2, 0)); CU(cudaEventCreate(&ev[i])); }
        EngramRuntimeProvider ep;
        ep.fetch_rows = [this](int layer, const int32_t*, const int32_t* tok, const int32_t* pos, int M, __nv_bfloat16* d, cudaStream_t s) {
            const int li = layer == ds41::kEngramLayers[0] ? 0 : 1;
            CU(cudaEventSynchronize(ev[li]));
            if (li == 1) l14_stream = s;
            for (int m = 0; m < M; ++m) {
                uint64_t x = layer * 99991ull + uint64_t(tok[m]) * 131ull + uint64_t(pos[m]) * 17ull + 1;
                for (int i = 0; i < kEngramFlatDim; i += 4) {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    for (int j = 0; j < 4; ++j) h_rows[li][size_t(m) * kEngramFlatDim + i + j] = __float2bfloat16((int((x >> (j * 12)) % 2001) - 1000) * 1e-3f);
                }
            }
            if (li == 0) while (us_since(fwd_t0) < l1_ready_us) {}
            CU(cudaMemcpyAsync(d, h_rows[li], size_t(M) * kEngramFlatDim * 2, cudaMemcpyHostToDevice, s));
            CU(cudaEventRecord(ev[li], s));
            return EngramFetchStatus::READY;
        };
        Tp4CommHooks h;
        auto ar = [](float* d, size_t n, cudaStream_t s, uint32_t) {
            net_wait_k<<<1, 1, 0, s>>>(8000 + unsigned(n / 5));  // about 12 us at M=4
            ar_k<<<32, 256, 0, s>>>(d, n);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allreduce_f32 = ar;
        h.allreduce_f32_bf16ag = ar;
        // Verify exact DSpark wait-window L2PF pointers and byte lengths for every
        // AR site on this rank, then decline fused execution so the normal mHC + AR
        // fallback produces every output bit for the early-work bit-exactness checks.
        h.allreduce_f32_dspark_fused_mhc = [this](const Tp4CommHooks::DsparkFusedRingMhcParams& fp,
                                                  cudaStream_t, uint32_t, bool* executed) {
            ++dspark_l2pf_calls;
            const auto& dsp = w.dspark();
            const int hint_mb = ds41::l2pf_windows::dspark_wait_mb();
            const size_t cap = hint_mb > 0 ? (static_cast<size_t>(hint_mb) << 20) : 0u;
            int site = -1;
            for (int m = 0; m < dsp.num_layers && m < 3; ++m) {
                if (fp.d_next_norm_w == dsp.layers[m].ffn_norm.data) {
                    site = 2 * m;
                    break;
                }
                if (m + 1 < dsp.num_layers && fp.d_next_norm_w == dsp.layers[m + 1].attn_norm.data) {
                    site = 2 * m + 1;
                    break;
                }
            }
            if (site < 0 && dsp.num_layers > 0 && fp.d_next_norm_w == dsp.final_norm.data) {
                site = 2 * (dsp.num_layers - 1) + 1;
            }
            if (site < 0 || site >= 6) {
                if (dspark_l2pf_errors++ < 8)
                    std::printf("FAIL dspark_l2pf: unrecognized site norm ptr=%p\n", fp.d_next_norm_w);
            } else {
                dspark_l2pf_sites_seen |= (1u << site);
                dspark_site_spans[site] = {fp.l2pf_ptr0, fp.l2pf_bytes0, fp.l2pf_ptr1, fp.l2pf_bytes1, fp.M};
                const int m = site / 2;
                const bool is_moe = (site & 1) != 0;
                const bool expect_on = (hint_mb > 0 && fp.M >= 1 && fp.M <= ds41::l2pf_windows::kDsparkWaitMaxM);
                // Compute expected pointers and byte lengths independently of the production planners.
                const void* want_p0 = nullptr;
                size_t want_b0 = 0u;
                const void* want_p1 = nullptr;
                size_t want_b1 = 0u;
                if (!is_moe) {
                    const auto& lw = dsp.layers[m];
                    const size_t gate_bytes = lw.ffn_gate_weight.nbytes
                        ? lw.ffn_gate_weight.nbytes
                        : ((lw.ffn_gate_weight.rows > 0 && lw.ffn_gate_weight.cols > 0)
                            ? (lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_F32 ? 4u : 2u) *
                              static_cast<size_t>(lw.ffn_gate_weight.rows) * static_cast<size_t>(lw.ffn_gate_weight.cols)
                            : 0u);
                    const bool run_shared = (!lw.shared_replicated) || (bound_rank == 0);
                    const size_t sw_bytes = (run_shared && lw.shared_w1.valid() && lw.shared_w1.rows > 0 && lw.shared_w1.cols > 0)
                        ? static_cast<size_t>(lw.shared_w1.rows) * static_cast<size_t>(lw.shared_w1.cols) : 0u;
                    if (expect_on && lw.ffn_gate_weight.data && gate_bytes > 0u) {
                        want_b0 = std::min(gate_bytes, cap);
                        want_p0 = lw.ffn_gate_weight.data;
                    }
                    if (expect_on && cap > want_b0 && sw_bytes > 0u) {
                        want_b1 = std::min(sw_bytes, cap - want_b0);
                        want_p1 = lw.shared_w1.weight;
                    }
                } else if (m + 1 < dsp.num_layers) {
                    const auto& nl = dsp.layers[m + 1];
                    const bool shard_qkv = ds41::sharded::should_shard_qkv(
                        4, fp.B * fp.blk, ds41::kQLoraRank, ds41::kHeadDim, true, true, false);
                    const size_t qa_slice = static_cast<size_t>(ds41::kQLoraRank / 4) * static_cast<size_t>(ds41::kHiddenSize);
                    const size_t kv_slice = static_cast<size_t>(ds41::kHeadDim / 4) * static_cast<size_t>(ds41::kHiddenSize);
                    if (expect_on && nl.wq_a.valid() && nl.wq_a.rows > 0 && nl.wq_a.cols > 0) {
                        const uint8_t* qa_ptr = shard_qkv
                            ? (nl.wq_a.weight + static_cast<size_t>(bound_rank) * qa_slice)
                            : nl.wq_a.weight;
                        const size_t qa_len = shard_qkv
                            ? qa_slice
                            : static_cast<size_t>(nl.wq_a.rows) * static_cast<size_t>(nl.wq_a.cols);
                        want_b0 = std::min(qa_len, cap);
                        want_p0 = want_b0 ? qa_ptr : nullptr;
                    }
                    if (expect_on && cap > want_b0 && nl.wkv.valid() && nl.wkv.rows > 0 && nl.wkv.cols > 0) {
                        const uint8_t* kv_ptr = shard_qkv
                            ? (nl.wkv.weight + static_cast<size_t>(bound_rank) * kv_slice)
                            : nl.wkv.weight;
                        const size_t kv_len = shard_qkv
                            ? kv_slice
                            : static_cast<size_t>(nl.wkv.rows) * static_cast<size_t>(nl.wkv.cols);
                        want_b1 = std::min(kv_len, cap - want_b0);
                        want_p1 = want_b1 ? kv_ptr : nullptr;
                    }
                } else {
                    // Final block MoE AR wait: assert exact live packed head pointer and clamped byte length.
                    const void* head_ptr = nullptr;
                    size_t head_bytes = 0u;
                    rt.debug_dspark_packed_head_span(head_ptr, head_bytes);
                    if (expect_on && head_ptr != nullptr && head_bytes > 0u) {
                        want_p0 = head_ptr;
                        want_b0 = std::min(head_bytes, cap);
                    }
                }
                if (fp.l2pf_ptr0 != want_p0 || fp.l2pf_bytes0 != want_b0 ||
                    fp.l2pf_ptr1 != want_p1 || fp.l2pf_bytes1 != want_b1) {
                    if (dspark_l2pf_errors++ < 8)
                        std::printf("FAIL dspark_l2pf rank=%d site=%d (b%d-%s): got (%p,%zu)/(%p,%zu) want (%p,%zu)/(%p,%zu)\n",
                                    bound_rank, site, m, is_moe ? "moe" : "attn",
                                    fp.l2pf_ptr0, fp.l2pf_bytes0, fp.l2pf_ptr1, fp.l2pf_bytes1,
                                    want_p0, want_b0, want_p1, want_b1);
                }
            }
            *executed = false;
            return true;
        };
        h.allgather_bf16 = [this](const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t s, uint32_t) {
            ++ring_gathers;
            net_wait_k<<<1, 1, 0, s>>>(4000 + unsigned(n / 4));
            ag16_k<<<32, 256, 0, s>>>(reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out), n, 1u);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allgather_host_small = [this](const void* in, void* out, size_t bytes, uint32_t) {
            ++host_gathers;
            for (int r = 0; r < 4; ++r)
                for (size_t i = 0; i < bytes / 2; ++i)
                    static_cast<uint16_t*>(out)[size_t(r) * (bytes / 2) + i] = static_cast<const uint16_t*>(in)[i] ^ uint16_t(broken && r == 3 ? 2 : r);
            spin_us(15);
            return true;
        };
        h.allgather_decode_bytes = [](const void* in, void* out, size_t bytes, cudaStream_t s) {
            net_wait_k<<<1, 1, 0, s>>>(5000);
            ag16_k<<<4, 256, 0, s>>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), bytes / 2, 0u);
            return cudaGetLastError() == cudaSuccess;
        };
        h.allgather_decode_bytes_graph_capturable = true;
        h.decode_direct_mr_enabled = true; // the flag only: without control pointers the Direct-MR kernels stay off
        h.allreduce_argmax = [](DistributedArgmaxCandidate*, int, uint32_t) { return true; };
        h.is_graph_capturable = true;
        h.graph_max_allreduce_elems = size_t(1) << 22;
        ForwardConfig cfg{};
        cfg.max_slots = 8; cfg.kv_pool_tokens = 16384; cfg.max_batch_tokens = 256;
        if (!rt.init(&w, cfg, h, ep, &err)) DIE("init: %s", err.c_str());
        if (!rt.has_dspark()) DIE("the pack has no DSpark weights");
    }

    // Decode steps after a 40-token prompt. rows[i] verify rows: up to 9 (K = 8) in slot 0, of which
    // acc[i] are kept, the rest in slot 1, of which about half are kept. Only slot 0 is drafted.
    std::vector<Step> run(unsigned mask, const std::vector<int>& rows, const std::vector<int>& acc, const std::vector<int>& events,
                          bool state, double* ms) {
        std::string err;
        rt.debug_set_early_work(mask);
        auto prefill = [&](int slot, int n, int salt) {
            std::vector<int32_t> s(n, slot), t(n), p(n);
            for (int i = 0; i < n; ++i) { t[i] = (i * 7919 + 13 + salt) % 120000; p[i] = i; }
            if (!rt.kv_pool().reset_slot(slot)) DIE("reset");
            rt.reset_dspark_window_slot(slot);
            ForwardOutput fo{};
            fo.lm_head_last_row_only = true;
            if (!rt.forward_tokens(s.data(), t.data(), p.data(), n, nullptr, &fo, nullptr, nullptr, &err, uint32_t(n))) DIE("prefill: %s", err.c_str());
        };
        // A slot reset leaves old entries in the window rings. The drafter never reads them, but the hash does.
        for (int l = 0; l < ds41::kDsparkLayers; ++l)
            CU(cudaMemset(const_cast<__nv_bfloat16*>(rt.d_dspark_win_kv(l)), 0, 2 * size_t(ds41::kSwaWindow) * ds41::kHeadDim * 2));
        prefill(1, 40, 0);
        prefill(0, 40, 0);
        int32_t last = 17, base = 40, base1 = 40;
        // Live window entries per slot, as Ds41Tp4Runtime counts them: the last `live` positions. A rolled-back
        // row leaves the window, and with it the 128 positions older entry its ring slot held before.
        int live = 40, live1 = 40;
        constexpr int K = 5;
        int32_t draft[16]{}; float conf[16]{};
        ds41::SampleParams sp{1234u, 0.0f, 1.0f, 0};
        auto do_draft = [&]() {
            const int32_t slot = 0, anchor = base - 1;
            if (!rt.draft_dspark_block(&slot, &last, &anchor, 1, K, &sp, 0.0, draft, &err, conf)) DIE("draft: %s", err.c_str());
        };
        auto observe = [&](const ForwardOutput& f) {
            Step st;
            for (auto& x : f.sampled) { st.tok.push_back(x.token_id); st.score.push_back(x.best_score); }
            st.draft.assign(draft, draft + K); st.conf.assign(conf, conf + K);
            CU(cudaDeviceSynchronize());
            constexpr int W = ds41::kSwaWindow, H = ds41::kHeadDim;
            std::vector<uint16_t> win(2 * size_t(W) * H); // slots 0 and 1
            for (int l = 0; l < ds41::kDsparkLayers; ++l) {
                CU(cudaMemcpy(win.data(), rt.d_dspark_win_kv(l), win.size() * 2, cudaMemcpyDeviceToHost));
                for (int slot = 0; slot < 2; ++slot)
                    for (int q = (slot ? base1 - live1 : base - live); q < (slot ? base1 : base); ++q)
                        st.window = fnv(win.data() + (size_t(slot) * W + q % W) * H, H * 2, st.window + 1);
            }
            return st;
        };
        do_draft();
        std::vector<Step> out;
        auto t0 = Clock::now();
        int timed = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            const int M = rows[i], m0 = std::min(M, 9), m1 = M - m0, keep = std::min(acc[i], m0), keep1 = (m1 + 1) / 2;
            if (ms && i == 2) { CU(cudaDeviceSynchronize()); t0 = Clock::now(); }
            if (ms && i >= 2) ++timed;
            std::vector<int32_t> vs(M, 0), vt(M), vp(M);
            std::vector<ds41::SampleParams> vsp(M, sp);
            for (int m = 0; m < M; ++m) {
                vs[m] = m < m0 ? 0 : 1;
                vp[m] = m < m0 ? base + m : base1 + m - m0;
                vt[m] = m == 0 ? last : (m <= std::min(K, m0 - 1) ? draft[m - 1] : (vp[m] * 31 + m * 977) % 120000);
            }
            const int ev = events.empty() ? kNone : events[i];
            if (ev == kCancelBeforeVerify) { // the draft is thrown away while its seam prefetch may still run
                prefill(0, 43, 5 + int(i));
                base = live = 43; last = 21;
                do_draft();
                for (int m = 0; m < m0; ++m) { vp[m] = base + m; vt[m] = m == 0 ? last : (m <= K ? draft[m - 1] : (vp[m] * 31 + m * 977) % 120000); }
            }
            const bool fork = ev == kFork && M >= 3 && M <= 9;
            if (fork) {
                const int fslot = 2, j = 0, len = 1;
                vs[M - 1] = fslot; vp[M - 1] = base + 1; vt[M - 1] = (vt[1] + 7) % 120000;
                if (!rt.kv_pool().prepare_fork_slots(0, 1, &fslot, base, &j, rt.stream(), &len)) DIE("prepare fork");
            }
            spin_us(seam_plan_us);
            if (!rt.kv_pool().snapshot_slot_for_spec(0, m0 - 1 - int(fork), rt.stream()) ||
                (m1 && !rt.kv_pool().snapshot_slot_for_spec(1, m1 - 1, rt.stream()))) DIE("snapshot");
            ForwardOutput f{};
            fwd_t0 = Clock::now();
            if (!rt.forward_tokens(vs.data(), vt.data(), vp.data(), M, vsp.data(), &f, nullptr, nullptr, &err)) DIE("verify M=%d: %s", M, err.c_str());
            if (ev == kInvalidate) rt.debug_invalidate_dspark_graphs();
            spin_us(seam_accept_us);
            if (fork) { // as exec_finish_fork_locked: primary row 0, then the sibling row
                if (!rt.kv_pool().finish_fork_slots(0, 0, rt.stream(), 1) || !rt.commit_slot_tap_from_batch(0, M - 1, &err)) DIE("finish fork: %s", err.c_str());
                rt.truncate_dspark_window_slot(0, base + 1);
                const int32_t fs[2] = {0, 0}, fr[2] = {0, M - 1}, fp[2] = {base, base + 1};
                if (!rt.commit_dspark_window_from_batch(fs, fr, fp, 2, &err, true)) DIE("fork commit: %s", err.c_str());
                rt.reset_dspark_window_slot(2);
                base += 2; live = std::min(live + 2, ds41::kSwaWindow);
                last = f.sampled[M - 1].token_id;
                do_draft();
                if (state) out.push_back(observe(f));
                continue;
            }
            if (ev == kCancelAfterVerify) { // nothing is committed: the staged seed must not leak into the next request
                prefill(0, 41, 9 + int(i));
                base = live = 41; last = 33;
                if (m1) prefill(1, 40, 3), base1 = live1 = 40;
                do_draft();
                if (state) out.push_back(observe(f));
                continue;
            }
            std::vector<int32_t> cr, cp, cs;
            auto finish = [&](int slot, int first, int b0, int n) {
                if (!rt.commit_slot_tap_from_batch(slot, first + n - 1, &err) || !rt.kv_pool().truncate_slot(slot, b0 + n, rt.stream()))
                    DIE("truncate: %s", err.c_str());
                rt.truncate_dspark_window_slot(slot, b0 + n);
                for (int k = 0; k < n; ++k) { cs.push_back(slot); cr.push_back(first + k); cp.push_back(b0 + k); }
            };
            finish(0, 0, base, keep);
            if (m1) finish(1, m0, base1, keep1);
            if (!rt.commit_dspark_window_from_batch(cs.data(), cr.data(), cp.data(), int(cs.size()), &err, true)) DIE("commit: %s", err.c_str());
            if (m1) base1 += keep1, live1 = std::min(live1 + keep1, ds41::kSwaWindow);
            base += keep; live = std::min(live + keep, ds41::kSwaWindow);
            last = f.sampled[keep - 1].token_id;
            if (ev == kRollback && keep >= 2) {
                if (!rt.commit_slot_tap_from_batch(0, keep - 2, &err) || !rt.kv_pool().truncate_slot(0, base - 1, rt.stream())) DIE("rollback: %s", err.c_str());
                rt.truncate_dspark_window_slot(0, base - 1);
                --base; --live;
                if (live == ds41::kSwaWindow - 1) ++full_rollbacks;
                if (poison) {
                    CU(cudaStreamSynchronize(rt.stream()));
                    for (int l = 0; l < ds41::kDsparkLayers; ++l)
                        CU(cudaMemset(const_cast<__nv_bfloat16*>(rt.d_dspark_win_kv(l)) + size_t((base - (poison == 2 ? 12 : 0)) % ds41::kSwaWindow) * ds41::kHeadDim, 0x45, ds41::kHeadDim * 2));
                }
                last = f.sampled[keep - 2].token_id;
            }
            if (ev == kFinishAndPark) { // the request ends here, is parked, and a follow-up restores it
                SlotStateCheckpoint snap;
                if (!rt.checkpoint_slot_state(0, snap, &err) || !rt.restore_slot_state(0, snap, &err)) DIE("park: %s", err.c_str());
            }
            do_draft();
            if (state) out.push_back(observe(f));
        }
        if (ms) { CU(cudaDeviceSynchronize()); *ms = us_since(t0) / 1000.0 / timed; }
        return out;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: %s PACK [poison | spans [R] | bench M LATE_US [REPS]]\n", argv[0]); return 2; }
    const bool spans_only = argc > 2 && !std::strcmp(argv[2], "spans");
    const int rank = (spans_only && argc > 3) ? std::atoi(argv[3]) : 0;
    Rig rig(argv[1], rank);
    int bad = 0;
    if (spans_only) {
        const std::vector<int> rows = {1}, acc = {1};
        (void)rig.run(0u, rows, acc, {}, false, nullptr);
        const bool ok = (rig.dspark_l2pf_calls >= 6 && rig.dspark_l2pf_sites_seen == 0x3Fu && rig.dspark_l2pf_errors == 0);
        std::printf("dspark_l2pf spans rank=%d mb=%d: calls=%d sites=0x%x errors=%d %s\n",
                    rank, ds41::l2pf_windows::dspark_wait_mb(), rig.dspark_l2pf_calls,
                    rig.dspark_l2pf_sites_seen, rig.dspark_l2pf_errors, ok ? "PASS" : "FAIL");
        for (int s = 0; s < 6; ++s) {
            const auto& o = rig.dspark_site_spans[s];
            std::printf("  site %d M=%d: span0=(%p, %zu) span1=(%p, %zu)\n", s, o.M, o.p0, o.b0, o.p1, o.b1);
        }
        std::fflush(stdout);
        std::_Exit(ok ? 0 : 1);
    }
    const bool bench = argc > 4 && !std::strcmp(argv[2], "bench");
    if (!bench) {
    const bool poison_only = argc > 2 && !std::strcmp(argv[2], "poison");
    // Every M = 1..16 with one row kept, about half, and all; then 17 and 18 (above the limit). The
    // other passes repeat it with one of the six events on every third step.
    std::vector<int> rows, acc, events;
    for (int pass = 0; pass < 4; ++pass)
        for (int M = 1; M <= 18; ++M)
            for (int k = 0; k < 3; ++k) {
                const int m0 = std::min(M, 9);
                rows.push_back(M); acc.push_back(k == 0 ? 1 : (k == 1 ? (m0 + 1) / 2 : m0));
                events.push_back(pass && k == (M + pass) % 3 ? 1 + (M + 2 * pass) % 6 : 0);
            }
    // Then one long request without a cancel: rollbacks with a full 128-entry window.
    rows.push_back(9); acc.push_back(9); events.push_back(kCancelAfterVerify);
    for (int i = 0; i < 60; ++i) { rows.push_back(3 + i % 7); acc.push_back(3 + i % 7); events.push_back(i % 3 == 2 ? kRollback : kNone); }
    const auto ref = rig.run(0u, rows, acc, events, true, nullptr);
    std::printf("%d rollbacks with a full window\n", rig.full_rollbacks);
    if (rig.full_rollbacks < 5) { std::printf("too few rollbacks with a full window\n"); ++bad; }
    for (int what : {1, 2}) {
        rig.poison = what;
        const auto got = rig.run(0u, rows, acc, events, true, nullptr);
        int n = 0; // scores, drafts and confidences only: the hash would see the overwritten live entry itself
        for (size_t i = 0; i < ref.size(); ++i) n += (got[i].diff(ref[i]) & 15) != 0;
        const bool ok = what == 1 ? n == 0 : n > 0;
        std::printf("mask 0, %s entry overwritten: output of %d of %zu steps differs, expected %s %s\n",
                    what == 1 ? "rolled-back" : "live", n, ref.size(), what == 1 ? "none" : "some", ok ? "ok" : "FAIL");
        bad += !ok;
    }
    rig.poison = 0;
    int finite = 0;
    for (auto& s : ref) for (double v : s.score) finite += std::isfinite(v);
    std::printf("reference: %zu steps, %d finite scores, tokens of step 5:", ref.size(), finite);
    for (int t : ref[5].tok) std::printf(" %d", t);
    std::printf("\n"); std::fflush(stdout);
    // Mask 0 comes first: it is the control. If it differs, the loop itself does not repeat.
    for (unsigned mask : {0u, 1u, 2u, 4u, 8u, 15u}) {
        if (poison_only) break;
        for (double late : {0.0, 900.0}) {
            rig.host_gathers = 0; rig.l1_ready_us = late;
            const auto s0 = rig.rt.early_work_stats();
            const auto got = rig.run(mask, rows, acc, events, true, nullptr);
            int diff = 0, first = -1, what = 0;
            for (size_t i = 0; i < ref.size(); ++i) if (const int d = got[i].diff(ref[i])) { if (!diff++) first = int(i); what |= d; }
            const auto& s1 = rig.rt.early_work_stats();
            uint64_t l14 = 0, seeds = 0, commits = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const bool in = rows[i] <= ds41::early_work::kMaxRows;
                l14 += (mask & 1u) && in;
                seeds += (mask & 2u) && in && rows[i] >= 2;
                commits += (mask & 2u) && in && rows[i] >= 2 && events[i] != kCancelAfterVerify;
            }
            const bool path = s1.l14 - s0.l14 >= l14 && s1.seeds - s0.seeds == seeds && s1.staged_commits - s0.staged_commits == commits &&
                              ((s1.prefetches != s0.prefetches) == ((mask & 12u) != 0u)) && (rig.host_gathers != 0) == ((mask & 1u) != 0u);
            std::printf("mask %2u, layer 1 rows at %4.0f us: %d of %zu steps differ%s | ran: L14 %llu/%llu, seeds %llu/%llu, staged commits %llu/%llu, prefetches %llu %s\n",
                        mask, late, diff, ref.size(),
                        diff ? (" (first " + std::to_string(first) + ", fields " + std::to_string(what) + ")").c_str() : "",
                        (unsigned long long)(s1.l14 - s0.l14), (unsigned long long)l14, (unsigned long long)(s1.seeds - s0.seeds), (unsigned long long)seeds,
                        (unsigned long long)(s1.staged_commits - s0.staged_commits), (unsigned long long)commits,
                        (unsigned long long)(s1.prefetches - s0.prefetches), (diff || !path) ? "FAIL" : "ok");
            std::fflush(stdout);
            bad += diff != 0 || !path;
        }
    }
    }
    if (bench) {
        const unsigned masks[] = {0, 1, 2, 4, 8, 15};
        constexpr size_t N = sizeof(masks) / sizeof(masks[0]);
        const int M = std::atoi(argv[3]), reps = argc > 5 ? std::atoi(argv[5]) : 8;
        rig.l1_ready_us = std::atof(argv[4]); rig.seam_accept_us = 60; rig.seam_plan_us = 60;
        const std::vector<int> r(40, M), a(40, std::max(1, M / 2));
        std::vector<std::vector<double>> v(N);
        for (int rep = 0; rep <= reps; ++rep)
            for (size_t k = 0; k < N; ++k) {
                const size_t j = rep & 1 ? N - 1 - k : k;
                double ms = 0; rig.run(masks[j], r, a, {}, false, &ms);
                if (rep) v[j].push_back(ms); // rep 0 captures the graphs
            }
        for (auto& x : v) std::sort(x.begin(), x.end());
        const double b = v[0][v[0].size() / 2];
        std::printf("M=%d layer 1 rows at %.0f us, %d reps of 38 steps\n", M, rig.l1_ready_us, reps);
        for (size_t j = 0; j < N; ++j) {
            const auto& x = v[j];
            std::printf("  mask %2u  %.3f ms  %+.3f  (iqr %.3f, min %.3f)\n", masks[j], x[x.size() / 2], x[x.size() / 2] - b,
                        x[x.size() * 3 / 4] - x[x.size() / 4], x[0]);
        }
        std::fflush(stdout);
        std::_Exit(0);
    }
    if (rig.dspark_l2pf_calls < 6 || rig.dspark_l2pf_sites_seen != 0x3Fu || rig.dspark_l2pf_errors != 0) {
        std::printf("FAIL dspark_l2pf spans: calls=%d sites=0x%x errors=%d\n",
                    rig.dspark_l2pf_calls, rig.dspark_l2pf_sites_seen, rig.dspark_l2pf_errors);
        ++bad;
    } else {
        std::printf("PASS dspark_l2pf spans verified: rank=%d mb=%d calls=%d sites=0x%x errors=0\n",
                    rig.bound_rank, ds41::l2pf_windows::dspark_wait_mb(),
                    rig.dspark_l2pf_calls, rig.dspark_l2pf_sites_seen);
    }
    std::printf("%s\n", bad ? "FAILED" : "PASSED: every mask gives the bits of the serial order");
    std::fflush(stdout);
    std::_Exit(bad ? 1 : 0);
}
