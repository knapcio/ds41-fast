// tests/test_tp2_early_promote_gpu.cu - DS41_TP2_EARLY_PROMOTE on one GB10, for the expert widths of one and two ranks.
//
// 1. Early kernel + promotion kernel write the bytes that the promotion kernel writes alone, into raw and compact slots,
//    and from staging slots of a compact experts file.
//    The W2 block of the staging slots and both completion words arrive only after the early kernel is done. The W2
//    part of the resident slots is checked in between.
// 2. Without the word of the proxy (`early_promo_seq`) the early kernel writes nothing and the promotion writes all.
// 3. A fault keeps both from publishing, also one that comes between the wait for W2 and the promotion.
// 4. The launchers refuse the copies without one of the words they read.
// 5. The copies take their orders from the wait kernels in front of them. A graph replays the four with other orders each
//    time: how many, which experts, from where and to which slots. Without a wait for this request nothing is copied, and
//    the fault word tells.
// Then the times of the two halves, per expert, for several grids.
//
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_split_moe.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace sp = ds41::tp2_split_moe;
using namespace ds41::tp2;

#define CHECK_CUDA(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

constexpr int kExperts = 5;
constexpr uint32_t kLayer = 7u;

enum class Form { kRaw, kCompactSlots, kCompactFile };

struct Rig {
    size_t           raw, slot, stride, off_w2; // raw blob, blob of the file, resident slot, second block of the blob
    CompactSlotLayout l;
    bool             compact, file;
    cudaStream_t     s{};
    uint8_t *        blobs{}, *stored{}, *staging{}, *resident{};
    Tp2DoorbellAbi*  db{};
    const uint8_t ** hot{}, **cold{};
    uint64_t*        d_req{};
    uint32_t *       d_wait{}, *d_fault{}, *d_ctr{};
    sp::PromoOrders* d_orders{};
    int32_t *        d_eids{}, *d_nc{};

    Rig(int inter, Form form) : compact(form != Form::kRaw), file(form == Form::kCompactFile) {
        const auto g = ds41::tp::make_offload_blob_offsets(inter);
        l      = compact_slot_layout(g);
        raw    = g.slot_bytes;
        slot   = file ? l.stride_bytes : raw;
        stride = compact ? l.stride_bytes : raw;
        off_w2 = file ? l.off_w2 : g.off_w2;
        CHECK_CUDA(cudaStreamCreate(&s));
        blobs = static_cast<uint8_t*>(std::malloc(kExperts * raw));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&staging), kExperts * slot, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&resident, kExperts * stride));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&db), sizeof(*db), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&hot), 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&cold), 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_req, 8));
        CHECK_CUDA(cudaMalloc(&d_wait, 4));
        CHECK_CUDA(cudaMalloc(&d_ctr, sp::kTp2PromoCtrWords * 4));
        CHECK_CUDA(cudaMalloc(&d_orders, sizeof(*d_orders)));
        CHECK_CUDA(cudaMemset(d_orders, 0, sizeof(*d_orders)));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&d_fault), 4, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_eids, 384 * 4));
        CHECK_CUDA(cudaMalloc(&d_nc, 4));
        CHECK_CUDA(cudaMemset(d_ctr, 0, sp::kTp2PromoCtrWords * 4));
        std::mt19937_64 rng(inter);
        for (size_t i = 0; i < kExperts * raw / 8; ++i) reinterpret_cast<uint64_t*>(blobs)[i] = rng();
        // As in the real weights: most scale rows span at most 3, one in 200 is wide.
        for (int e = 0; e < kExperts; ++e) {
            for (uint32_t r = 0; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                const bool wide = rng() % 200 == 0;
                const unsigned base = 100 + rng() % 20;
                for (uint32_t k = 0; k < at.blocks; ++k) blobs[e * raw + at.raw + k] = uint8_t(base + rng() % (wide ? 12 : 4));
            }
        }
        stored = blobs;
        if (!file) return;
        stored = static_cast<uint8_t*>(std::calloc(kExperts, slot));
        for (int e = 0; e < kExperts; ++e) {
            CHECK(write_resident_slot(make_slot_ref(stored + e * slot, true), blobs + e * raw, raw,
                                      [](uint8_t* d, const uint8_t* p, size_t n) { std::memcpy(d, p, n); return true; }));
        }
    }
    uint8_t* src(int e) { return make_slot_ref(staging + e * slot, file); }
    uint8_t* ref(int e) { return make_slot_ref(resident + e * stride, compact); }

    // Promotion `i` of a request names expert `eid(i)`, takes blob `from(i)` and writes slot `to(i)`. Every `turn` differs.
    int turn = 0;
    int eid(int i) const { return 40 + 8 * turn + i; }
    int from(int i) const { return (i + turn) % kExperts; }
    int to(int i) const { return (i + 3 * turn) % kExperts; }
    void arm(uint64_t seq, bool early_word, int n = kExperts) {
        db->reset();
        *d_fault = 0u;
        for (int e = 0; e < 384; ++e) hot[e] = cold[e] = nullptr;
        int32_t eids[kExperts];
        for (int i = 0; i < kExperts; ++i) {
            eids[i] = eid(i);
            cold[eid(i)] = src(from(i));
            db->out_promotions[i] = Tp2PromotionRecord{kLayer, uint16_t(eid(i)), int16_t(from(i)), to(i), -1, src(from(i)), ref(to(i))};
        }
        const uint32_t one = 1u;
        const int32_t  nc  = n;
        db->out_num_promotions = static_cast<uint32_t>(n);
        if (early_word) db->early_promo_seq = seq;
        db->w13_done_seq = seq; // W2 is still on its way, see w2_done()
        CHECK_CUDA(cudaMemcpy(d_req, &seq, 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wait, &one, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eids, eids, sizeof(eids), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(resident, 0xEE, kExperts * stride));
    }
    // The bytes of the first (W13) or second (W2) block of every staging slot arrive.
    void land(bool w2) {
        const size_t off = w2 ? off_w2 : 0, n = w2 ? slot - off_w2 : off_w2;
        for (int e = 0; e < kExperts; ++e) std::memcpy(staging + e * slot + off, stored + e * slot + off, n);
    }
    void w2_done(uint64_t seq) { db->out_promo_seq = db->done_seq = seq; }
    void early(int grid, bool wait = true) {
        if (wait) CHECK_CUDA(sp::launch_tp2_wait_cold_w13(db, d_req, d_wait, d_nc, d_fault, s, 1000u, nullptr, nullptr, nullptr, nullptr, d_orders));
        sp::rt_tp2_promote_w13_early_kernel<<<grid, 256, 0, s>>>(db, d_req, d_wait, d_orders, d_ctr, kLayer, slot);
        CHECK_CUDA(cudaGetLastError());
    }
    // The launchers refuse the copies without one of the words they need, before they launch anything.
    void check_launcher_refuses() {
        for (int missing = 0; missing < 6; ++missing) {
            const auto has = [&](int i, auto* p) { return i == missing ? nullptr : p; };
            CHECK(sp::launch_tp2_decode_phase_b_cold_pipelined(
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_nc, cold, nullptr, nullptr,
                      nullptr, nullptr, has(0, db), has(1, d_req), has(2, d_wait), has(3, d_fault), 1, 4096,
                      l.raw.inter_per_rank, 48, s, 1000u, nullptr, nullptr, nullptr,
                      {has(4, d_ctr), kLayer, slot, 16, has(5, d_orders)}) == cudaErrorInvalidValue);
            CHECK(cudaStreamQuery(s) == cudaSuccess);
        }
        CHECK(sp::launch_tp2_promote_staging_to_resident(db, d_req, d_wait, d_fault, hot, cold, d_ctr, kLayer, s, slot, 16) ==
              cudaErrorInvalidValue);
        CHECK(cudaStreamQuery(s) == cudaSuccess);
    }
    void wait_w2() {
        CHECK_CUDA(sp::launch_tp2_wait_cold(db, d_req, d_wait, d_nc, d_fault, s, 1000u, nullptr, nullptr, nullptr, nullptr, d_orders));
    }
    void promote(int grid, bool early_w13, uint32_t* fault = nullptr, bool wait = true) {
        if (wait) wait_w2();
        CHECK_CUDA(sp::launch_tp2_promote_staging_to_resident(db, d_req, d_wait, fault ? fault : d_fault, hot, cold, d_ctr, kLayer, s, slot,
                                                              grid, nullptr, nullptr, d_eids, d_nc, nullptr, 0, nullptr, 0, early_w13, d_orders));
    }
    std::vector<uint8_t> slots() {
        std::vector<uint8_t> v(kExperts * stride);
        CHECK_CUDA(cudaMemcpy(v.data(), resident, v.size(), cudaMemcpyDeviceToHost));
        return v;
    }
    bool counters_clear() {
        std::vector<uint32_t> v(sp::kTp2PromoCtrWords);
        CHECK_CUDA(cudaMemcpy(v.data(), d_ctr, v.size() * 4, cudaMemcpyDeviceToHost));
        for (uint32_t x : v) if (x != 0u) return false;
        return true;
    }
    bool published(uint64_t seq, int n = kExperts) {
        for (int i = 0; i < n; ++i) if (hot[eid(i)] != ref(to(i)) || cold[eid(i)] != nullptr) return false;
        if (std::count(hot, hot + 384, nullptr) != 384 - n) return false;
        return db->promo_done_seq == seq && db->fault == 0u;
    }
    // After the early half: W2 and its scales are as before the launch.
    void check_w2_untouched(const std::vector<uint8_t>& got) {
        const auto same = [](const uint8_t* p, size_t n) { for (size_t i = 0; i < n; ++i) if (p[i] != 0xEE) return false; return true; };
        for (int e = 0; e < kExperts; ++e) {
            const uint8_t* const g = got.data() + e * stride;
            if (!compact) { CHECK(same(g + l.raw.off_w2, slot - l.raw.off_w2)); continue; }
            CHECK(same(g + l.off_w2, l.raw.w2_bytes));
            if (file) continue; // the first block brings the packed scales of W2 along
            for (uint32_t r = 2u * l.rows_w13; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                CHECK(same(g + l.off_s1 + at.packed, 1u + (at.blocks + 3u) / 4u));
            }
        }
    }
    // Reads every scale row and weight back, so that the order in which wide rows took their place does not matter.
    void check_slots(const std::vector<uint8_t>& got, int n = kExperts) {
        for (int i = n; i < kExperts; ++i) for (size_t k = 0; k < stride; ++k) CHECK(got[to(i) * stride + k] == 0xEE);
        for (int i = 0; i < n; ++i) {
            const int            e = from(i);
            const uint8_t* const b = blobs + e * raw;
            const uint8_t* const g = got.data() + to(i) * stride;
            if (!compact || file) CHECK(std::memcmp(g, stored + e * slot, slot) == 0);
            if (!compact) continue;
            CHECK(std::memcmp(g, b, l.off_s1) == 0);
            CHECK(std::memcmp(g + l.off_w2, b + l.raw.off_w2, l.raw.w2_bytes) == 0);
            for (uint32_t r = 0; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                const uint8_t* row = g + l.off_s1 + at.packed;
                const uint8_t* wide = row[0] == 0xFFu && row[1] != 0u ? g + l.off_wide + 4u * (row[2] | (row[3] << 8)) : nullptr;
                for (uint32_t k = 0; k < at.blocks; ++k) {
                    const unsigned v = wide ? wide[k] : row[0] + ((row[1 + k / 4] >> (2 * (k % 4))) & 3u);
                    CHECK(v == b[at.raw + k]);
                }
            }
        }
    }
};

double ms(cudaEvent_t a, cudaEvent_t b) { float t = 0; CHECK_CUDA(cudaEventElapsedTime(&t, a, b)); return t; }
} // namespace

int main() {
    for (const int inter : {1152, 2304}) {
        for (const Form form : {Form::kRaw, Form::kCompactSlots, Form::kCompactFile}) {
            Rig r(inter, form);
            CHECK_CUDA(cudaStreamSynchronize(r.s));
            r.check_launcher_refuses();
            for (const int grid : {1, 16, 32, 48}) {
                // The whole slot in one go.
                r.arm(5, false); r.land(false); r.land(true); r.w2_done(5);
                r.promote(grid, false);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(5) && r.counters_clear());
                r.check_slots(r.slots());
                // In two halves. W2 of the staging slots is garbage while the early kernel runs.
                std::memset(r.staging, 0x5A, kExperts * r.slot);
                r.arm(6, true); r.land(false);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.db->promo_done_seq == 0u && r.hot[40] == nullptr && r.cold[40] != nullptr);
                r.check_w2_untouched(r.slots());
                // The second half must not read W13 again.
                for (int e = 0; e < kExperts; ++e) std::memset(r.staging + e * r.slot, 0xA5, r.off_w2);
                r.land(true); r.w2_done(6);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(6) && r.counters_clear());
                r.check_slots(r.slots());
                // The proxy did not announce the records: all of it stays with the promotion.
                r.arm(7, false); r.land(false); r.land(true);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                r.w2_done(7);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(7) && r.counters_clear());
                r.check_slots(r.slots());
                // A read error behind W13: nothing is published, the counters are ready for the next layer.
                r.arm(8, true);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                r.db->fault = kTp2FaultIoError;
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                // A fault of the GPU while the copy runs, after the kernel has read its orders: the fault word lies where the
                // copy writes the first weights of the last expert. Nothing is published.
                r.arm(10, false); r.land(false); r.land(true); r.w2_done(10);
                uint32_t* const under_copy = reinterpret_cast<uint32_t*>(r.resident + (kExperts - 1) * r.stride);
                CHECK_CUDA(cudaMemset(under_copy, 0, 4));
                CHECK(*reinterpret_cast<const uint32_t*>(r.stored + (kExperts - 1) * r.slot) != 0u);
                r.promote(grid, false, under_copy);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.db->fault == 0u && r.counters_clear());
                // The same word set before both halves: neither may overlook it.
                r.arm(9, true); r.land(false); r.land(true); r.w2_done(9);
                *r.d_fault = kTp2FaultTimeout;
                r.early(grid);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                // A fault behind the wait for W2: the bytes may go to the slots, which nobody sees.
                for (const bool gpu_word : {false, true}) {
                    r.arm(10, false); r.land(false); r.land(true); r.w2_done(10);
                    r.wait_w2();
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    (gpu_word ? *r.d_fault : r.db->fault) = kTp2FaultIoError;
                    r.promote(grid, false, nullptr, false);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                }
                // Orders of an older request.
                for (const bool early : {false, true}) {
                    r.arm(11, true); r.land(false); r.land(true); r.w2_done(11);
                    if (early) r.early(grid, false);
                    else       r.promote(grid, false, nullptr, false);
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.db->fault == kTp2FaultInvalid);
                    for (uint8_t b : r.slots()) CHECK(b == 0xEE);
                    CHECK(r.hot[40] == nullptr && r.db->promo_done_seq == 0u && r.counters_clear());
                }
                // A graph replays both copies with their waits.
                cudaGraph_t     graph;
                cudaGraphExec_t exec;
                CHECK_CUDA(cudaStreamBeginCapture(r.s, cudaStreamCaptureModeGlobal));
                r.early(grid);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamEndCapture(r.s, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, 0));
                uint64_t seq = 20;
                for (const int n : {kExperts, 2, 1, 3, kExperts, 1}) {
                    ++r.turn;
                    r.arm(++seq, seq % 3u != 0u, n); r.land(false); r.land(true); r.w2_done(seq);
                    CHECK_CUDA(cudaGraphLaunch(exec, r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    CHECK(r.published(seq, n) && r.counters_clear());
                    r.check_slots(r.slots(), n);
                }
                r.turn = 0;
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
            }
            for (const int grid : {16, 32, 48, 96}) {
                cudaEvent_t ev[4];
                for (auto& e : ev) CHECK_CUDA(cudaEventCreate(&e));
                double whole = 0, early = 0, late = 0;
                constexpr int kReps = 20;
                for (int i = -2; i < kReps; ++i) {
                    r.arm(9, false); r.w2_done(9);
                    CHECK_CUDA(cudaEventRecord(ev[0], r.s));
                    r.promote(grid, false);
                    CHECK_CUDA(cudaEventRecord(ev[1], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    if (i >= 0) whole += ms(ev[0], ev[1]);
                    r.arm(9, true); r.w2_done(9);
                    CHECK_CUDA(cudaEventRecord(ev[0], r.s));
                    r.early(grid);
                    CHECK_CUDA(cudaEventRecord(ev[1], r.s));
                    r.promote(grid, true);
                    CHECK_CUDA(cudaEventRecord(ev[2], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    if (i >= 0) { early += ms(ev[0], ev[1]); late += ms(ev[1], ev[2]); }
                }
                const double n = kReps * kExperts, gb = 2.0 * double(r.stride) / 1e6; // read + write
                std::printf("width %d %s grid %2d: whole %.4f ms per expert (%.0f GB/s), early %.4f, rest %.4f\n",
                            inter, form == Form::kRaw ? "raw         " : form == Form::kCompactSlots ? "compact     " : "compact file", grid, whole / n, gb / (whole / n), early / n, late / n);
            }
        }
    }
    std::printf("PASS test_tp2_early_promote_gpu\n");
    return 0;
}
