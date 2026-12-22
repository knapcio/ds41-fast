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
//   EARLY_WORK_BREAK=1 ...              positive control: masks 1 and 15 must fail, the others pass
//   test_early_work_gpu PACK bench M LATE_US [REPS]   ms/step per mask only, interleaved A..F F..A
//
// With DS41_DSPARK_PREP_FAST=1 the comparison also covers passes of 17 to 63 rows in up to seven slots,
// and `bench` times the wide staged seed (masks +16) as well.
//
// PACK: a rank 0 pack with DSpark (`MINI` packs whose layers alias a few experts are enough).
#include "ds41_tp4_runtime.hpp"
#include "ds41_early_work.hpp"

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
    const bool broken = std::getenv("EARLY_WORK_BREAK") != nullptr; // positive control: one wrong peer slot
    int poison = 0; // before the draft after a rollback, overwrite: 1 the rolled-back row's ring entry, 2 a live one
                    // (12 positions back: the rows of this step are still pending in the off arm and would be written again)
    double l1_ready_us = 0, seam_accept_us = 0, seam_plan_us = 0;
    Clock::time_point fwd_t0;

    explicit Rig(const char* pack) {
        std::string err;
        if (!loader.load_file(pack, true)) DIE("load %s", pack);
        if (!w.bind_from_pack(loader, 0, 4, true, &err)) DIE("bind: %s", err.c_str());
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
    // acc[i] are kept, the rest in the side slots, up to 9 each, of which about half are kept. Only
    // slot 0 is drafted. Slot 2 is left to the fork siblings.
    static constexpr int kSideSlots[6] = {1, 3, 4, 5, 6, 7};
    static constexpr int kMaxTestRows = 9 * 7;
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
        const int n_side = std::max(1, (*std::max_element(rows.begin(), rows.end()) - 9 + 8) / 9);
        if (n_side > 6) DIE("at most %d rows", kMaxTestRows);
        for (int i = 0; i < n_side; ++i) prefill(kSideSlots[i], 40, 0);
        prefill(0, 40, 0);
        int32_t last = 17, base = 40, base1[6] = {40, 40, 40, 40, 40, 40};
        // Live window entries per slot, as Ds41Tp4Runtime counts them: the last `live` positions. A rolled-back
        // row leaves the window, and with it the 128 positions older entry its ring slot held before.
        int live = 40, live1[6] = {40, 40, 40, 40, 40, 40};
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
            std::vector<uint16_t> win(8 * size_t(W) * H); // all slots
            for (int l = 0; l < ds41::kDsparkLayers; ++l) {
                CU(cudaMemcpy(win.data(), rt.d_dspark_win_kv(l), win.size() * 2, cudaMemcpyDeviceToHost));
                for (int i = -1; i < n_side; ++i) {
                    const int slot = i < 0 ? 0 : kSideSlots[i], end = i < 0 ? base : base1[i];
                    for (int q = end - (i < 0 ? live : live1[i]); q < end; ++q)
                        st.window = fnv(win.data() + (size_t(slot) * W + q % W) * H, H * 2, st.window + 1);
                }
            }
            return st;
        };
        do_draft();
        std::vector<Step> out;
        auto t0 = Clock::now();
        int timed = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            const int M = rows[i], m0 = std::min(M, 9), keep = std::min(acc[i], m0), n_used = (M - m0 + 8) / 9;
            const auto side_rows = [&](int j) { return std::min(9, M - m0 - 9 * j); }; // j < n_used
            if (ms && i == 2) { CU(cudaDeviceSynchronize()); t0 = Clock::now(); }
            if (ms && i >= 2) ++timed;
            std::vector<int32_t> vs(M, 0), vt(M), vp(M);
            std::vector<ds41::SampleParams> vsp(M, sp);
            for (int m = 0; m < M; ++m) {
                const int j = (m - m0) / 9;
                vs[m] = m < m0 ? 0 : kSideSlots[j];
                vp[m] = m < m0 ? base + m : base1[j] + (m - m0) % 9;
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
            if (!rt.kv_pool().snapshot_slot_for_spec(0, m0 - 1 - int(fork), rt.stream())) DIE("snapshot");
            for (int j = 0; j < n_used; ++j)
                if (!rt.kv_pool().snapshot_slot_for_spec(kSideSlots[j], side_rows(j) - 1, rt.stream())) DIE("snapshot");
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
                for (int j = 0; j < n_used; ++j) prefill(kSideSlots[j], 40, 3), base1[j] = live1[j] = 40;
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
            for (int j = 0; j < n_used; ++j) finish(kSideSlots[j], m0 + 9 * j, base1[j], (side_rows(j) + 1) / 2);
            if (!rt.commit_dspark_window_from_batch(cs.data(), cr.data(), cp.data(), int(cs.size()), &err, true)) DIE("commit: %s", err.c_str());
            for (int j = 0; j < n_used; ++j) {
                const int n = (side_rows(j) + 1) / 2;
                base1[j] += n; live1[j] = std::min(live1[j] + n, ds41::kSwaWindow);
            }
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
    if (argc < 2) { std::printf("usage: %s PACK [bench M LATE_US [REPS]]\n", argv[0]); return 2; }
    Rig rig(argv[1]);
    int bad = 0;
    const bool wide = (ds41::early_work::mask() & ds41::early_work::kSeedWide) != 0u; // DS41_DSPARK_PREP_FAST=1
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
    if (wide) { // every bucket of the draft prologue above 16 rows, with and without events
        int i = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int M : {17, 20, 24, 28, 31, 32, 33, 40, 48, 56, 63})
                for (int keep : {1, 5, 9}) {
                    rows.push_back(M); acc.push_back(keep);
                    events.push_back(pass && ++i % 3 == 0 ? (i % 2 ? kCancelAfterVerify : kInvalidate) : kNone);
                }
    }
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
    std::vector<unsigned> masks = {0u, 1u, 2u, 4u, 8u, 15u};
    if (wide) masks.insert(masks.end(), {18u, 31u});
    for (unsigned mask : masks) {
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
                const bool seed = rows[i] >= 2 && rows[i] <= ds41::early_work::seed_row_limit(mask);
                l14 += (mask & 1u) && rows[i] <= ds41::early_work::kMaxRows;
                seeds += seed;
                commits += seed && events[i] != kCancelAfterVerify;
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
        std::vector<unsigned> masks = {0, 1, 2, 4, 8, 15};
        if (wide) masks.insert(masks.end(), {18, 31});
        const size_t N = masks.size();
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
    std::printf("%s\n", bad ? "FAILED" : "PASSED: every mask gives the bits of the serial order");
    std::fflush(stdout);
    std::_Exit(bad ? 1 : 0);
}
