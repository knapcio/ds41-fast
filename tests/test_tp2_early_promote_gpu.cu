// tests/test_tp2_early_promote_gpu.cu - DS41_TP2_EARLY_PROMOTE on one GB10, for the expert widths of one and two ranks.
//
// 1. Early kernel + promotion kernel write the bytes that the promotion kernel writes alone, into raw and compact slots.
//    The W2 block of the staging slots arrives only after the early kernel is done, so a read of it would show.
// 2. Without the word of the proxy (`early_promo_seq`) the early kernel writes nothing and the promotion writes all.
// 3. A fault keeps both from publishing.
// Then the times of the two halves, per expert, for several grids.
//
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_split_moe.cuh"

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

struct Rig {
    size_t           slot, stride;
    CompactSlotLayout l;
    bool             compact;
    cudaStream_t     s{};
    uint8_t *        blobs{}, *staging{}, *resident{};
    Tp2DoorbellAbi*  db{};
    const uint8_t ** hot{}, **cold{};
    uint64_t*        d_req{};
    uint32_t *       d_wait{}, *d_fault{}, *d_ctr{};
    int32_t *        d_eids{}, *d_nc{};

    Rig(int inter, bool compact_) : compact(compact_) {
        const auto raw = ds41::tp::make_offload_blob_offsets(inter);
        l      = compact_slot_layout(raw);
        slot   = raw.slot_bytes;
        stride = compact ? l.stride_bytes : slot;
        CHECK_CUDA(cudaStreamCreate(&s));
        blobs = static_cast<uint8_t*>(std::malloc(kExperts * slot));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&staging), kExperts * slot, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&resident, kExperts * stride));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&db), sizeof(*db), cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&hot), 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&cold), 384 * 8, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_req, 8));
        CHECK_CUDA(cudaMalloc(&d_wait, 4));
        CHECK_CUDA(cudaMalloc(&d_ctr, sp::kTp2PromoCtrWords * 4));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&d_fault), 4, cudaHostAllocDefault));
        CHECK_CUDA(cudaMalloc(&d_eids, 384 * 4));
        CHECK_CUDA(cudaMalloc(&d_nc, 4));
        CHECK_CUDA(cudaMemset(d_ctr, 0, sp::kTp2PromoCtrWords * 4));
        std::mt19937_64 rng(inter);
        for (size_t i = 0; i < kExperts * slot / 8; ++i) reinterpret_cast<uint64_t*>(blobs)[i] = rng();
        // As in the real weights: most scale rows span at most 3, one in 200 is wide.
        for (int e = 0; e < kExperts; ++e) {
            for (uint32_t r = 0; r < l.scale_rows(); ++r) {
                const SlotScaleRow at = locate_slot_scale_row(l, r);
                const bool wide = rng() % 200 == 0;
                const unsigned base = 100 + rng() % 20;
                for (uint32_t k = 0; k < at.blocks; ++k) blobs[e * slot + at.raw + k] = uint8_t(base + rng() % (wide ? 12 : 4));
            }
        }
    }
    uint8_t* ref(int e) { return make_slot_ref(resident + e * stride, compact); }

    void arm(uint64_t seq, bool early_word) {
        db->reset();
        *d_fault = 0u;
        for (int e = 0; e < 384; ++e) hot[e] = cold[e] = nullptr;
        int32_t eids[kExperts];
        for (int e = 0; e < kExperts; ++e) {
            eids[e] = 40 + e;
            cold[40 + e] = staging + e * slot;
            db->out_promotions[e] = Tp2PromotionRecord{kLayer, uint16_t(40 + e), int16_t(e), e, -1, staging + e * slot, ref(e)};
        }
        const uint32_t one = 1u;
        const int32_t  nc  = kExperts;
        db->out_num_promotions = kExperts;
        if (early_word) db->early_promo_seq = seq;
        db->w13_done_seq = db->done_seq = db->out_promo_seq = seq;
        CHECK_CUDA(cudaMemcpy(d_req, &seq, 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wait, &one, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_eids, eids, sizeof(eids), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nc, &nc, 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(resident, 0xEE, kExperts * stride));
    }
    // The bytes of the first (W13) or second (W2) block of every staging slot arrive.
    void land(bool w2) {
        const size_t off_w2 = l.raw.off_w2, off = w2 ? off_w2 : 0, n = w2 ? slot - off_w2 : off_w2;
        for (int e = 0; e < kExperts; ++e) std::memcpy(staging + e * slot + off, blobs + e * slot + off, n);
    }
    void early(int grid) {
        sp::rt_tp2_promote_w13_early_kernel<<<grid, 256, 0, s>>>(db, d_req, d_wait, d_fault, d_ctr, kLayer, slot);
        CHECK_CUDA(cudaGetLastError());
    }
    void promote(int grid, bool early_w13) {
        CHECK_CUDA(sp::launch_tp2_promote_staging_to_resident(db, d_req, d_wait, d_fault, hot, cold, d_ctr, kLayer, s, slot,
                                                              grid, nullptr, nullptr, d_eids, d_nc, nullptr, 0, nullptr, 0, early_w13));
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
    bool published(uint64_t seq) {
        for (int e = 0; e < kExperts; ++e) if (hot[40 + e] != ref(e) || cold[40 + e] != nullptr) return false;
        return db->promo_done_seq == seq && db->fault == 0u;
    }
    // Reads every scale row and weight back, so that the order in which wide rows took their place does not matter.
    void check_slots(const std::vector<uint8_t>& got) {
        for (int e = 0; e < kExperts; ++e) {
            const uint8_t* const b = blobs + e * slot;
            const uint8_t* const g = got.data() + e * stride;
            if (!compact) { CHECK(std::memcmp(g, b, slot) == 0); continue; }
            CHECK(std::memcmp(g, b, l.off_w2) == 0);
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
        for (const bool compact : {false, true}) {
            Rig r(inter, compact);
            for (const int grid : {1, 16, 48}) {
                // The whole slot in one go.
                r.arm(5, false); r.land(false); r.land(true);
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
                std::memset(r.staging, 0xA5, r.l.raw.off_w2); // expert 0: the second half must not read W13 again
                r.land(true);
                r.promote(grid, true);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                CHECK(r.published(6) && r.counters_clear());
                r.check_slots(r.slots());
                // The proxy did not announce the records: all of it stays with the promotion.
                r.arm(7, false); r.land(false); r.land(true);
                r.early(grid);
                CHECK_CUDA(cudaStreamSynchronize(r.s));
                for (uint8_t b : r.slots()) CHECK(b == 0xEE);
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
            }
            for (const int grid : {16, 48, 96}) {
                cudaEvent_t ev[4];
                for (auto& e : ev) CHECK_CUDA(cudaEventCreate(&e));
                double whole = 0, early = 0, late = 0;
                constexpr int kReps = 20;
                for (int i = -2; i < kReps; ++i) {
                    r.arm(9, false);
                    CHECK_CUDA(cudaEventRecord(ev[0], r.s));
                    r.promote(grid, false);
                    CHECK_CUDA(cudaEventRecord(ev[1], r.s));
                    CHECK_CUDA(cudaStreamSynchronize(r.s));
                    if (i >= 0) whole += ms(ev[0], ev[1]);
                    r.arm(9, true);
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
                            inter, compact ? "compact" : "raw    ", grid, whole / n, gb / (whole / n), early / n, late / n);
            }
        }
    }
    std::printf("PASS test_tp2_early_promote_gpu\n");
    return 0;
}
