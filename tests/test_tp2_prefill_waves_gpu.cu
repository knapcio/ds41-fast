// tests/test_tp2_prefill_waves_gpu.cu - prefill MoE waves of two ranks (expert width 1152) or one (2304), on one GB10.
//
// P43A + P24A (launch_tp2_prefill_wave_tma, the launches of the runtime) against the scalar slot kernels that
// DS41_TP2_PREFILL_TMA=0 runs. The two share no kernel code. Both get the waves of the runtime's planner: resident
// experts at their slots, cold ones in two alternating banks, per-wave tables rewritten in place without a host sync.
//
//   1. One chunk: 1 wave (all resident) and many waves, output separate from the shared expert and aliased to it.
//      Every byte of the W1/W3 activations, also past the last pair, every float of the output, tickets back to zero.
//   2. Up to four chunks behind one set of waves (two of one prompt, or the tails of several): each output equals the
//      output of its chunk alone.
//   3. The queue of the runtime: cold experts are copied into bank slots by a second stream, so a slot holds another
//      expert every time its bank comes round, and the pinned tables, the tile list and the counts are rewritten while
//      the wave before is still running. The host waits only for the last use of the bank it overwrites. Same bytes
//      as in 1, where every expert has one slot.
//   4. 1 and 3 again with resident experts in compact slots (packed scales) next to raw cold ones, and with all
//      experts in compact slots, as a compact experts file gives them.
//   5. DS41_TP2_PREFILL_ONE_W2: the waves of 3 without their W2, copies of the W2 half of every cold expert but the last
//      ones, then one banded W2 pass over all experts with the shared expert in it. Same bytes as in 1. At width 1152
//      also with L2 hints (DS41_TP2_PREFILL_W2_HINTS).
//
// 1 to 5 run with W1/W3 in P43A and in the pipelined kernel (DS41_TP2_PREFILL_PIPE).
//
// Usage: test_tp2_prefill_waves_gpu_<width> [--time REPS | --time-w2 | --time-hints REPS | --time-rows REPS] [rows...]   (default: kRowsDefault)
//        --time: milliseconds of the two W1/W3 kernels instead, on captured routings. Run it from the repository root.
//        --time-w2: 3 with the shared expert in front against 5, in milliseconds.
//        --time-rows: a layer in the scalar and in the tensor-core kernels, in milliseconds, on captured routings.
//        --time-hints: 5 without and with L2 hints, in milliseconds, on captured routings (width 1152, repository root).
// Exit code: 0 = every byte equal, 1 = a difference or a CUDA error.
#ifndef DS41_FIXTURE_INTER
#define DS41_FIXTURE_INTER 1152 // 2304: the slots of one node
#endif
#include "w1w3_gpu_fixture.cuh"
#include "shared_w2_reference.cuh"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"

#include <chrono>
#include <memory>

namespace ds41::runtime {
#include "ds41_tp2_prefill_tma.cuh"
}

namespace {
namespace tma = ds41::tp2_prefill_tma;
namespace wl  = ds41::tp2_wave_lm;
namespace sp  = ds41::tp2_split_moe;
namespace ow  = ds41::tp2_one_w2;
using ds41::runtime::Tp2WaveLaunch;

// Also around the fewest rows of the single W2 pass.
constexpr int kRowsDefault[] = {129, 512, 1000, 2048, 3584, 4100, 8192, ow::kMinRowsDefault - 1, ow::kMinRowsDefault,
                                ow::kMinRowsDefault + 1, 16384};
constexpr int kSms = 48, kGuardPairs = 256;
constexpr auto kRaw = ds41::tp::make_offload_blob_offsets(kI);
constexpr size_t kSlot = kRaw.slot_bytes, kPacked = ds41::tp2::compact_slot_layout(kI).stride_bytes;
static_assert(kPacked != 0, "both offload widths have compact slots");
constexpr int kSlots = 96; // physical slots. Experts share them, no two neighbours the same.
constexpr int kBank = 24;
constexpr int kAllSlots = kSlots + 2 * kBank; // the two banks of queued_sweep() lie behind the others
constexpr int kCopySlots = 5; // fewer than a wave has cold experts, so that it reads from both places

int g_max_m = 0;

int slot_of(int e) { return (e * 37 + e / kSlots) % kSlots; }

// Random MXFP4 weights and raw UE8M0 scales in the slot layout of the expert file, and the shared slots once more in
// the compact layout.
struct Slots {
    Buf<uint8_t> mem{kAllSlots * kSlot}, packed{kAllSlots * kPacked};
    Buf<uint8_t> copy{kCopySlots * kSlot}, copy_packed{kCopySlots * kPacked}; // DS41_PREFILL_COPY_COLD
    tma::SlotIndex index;
    std::vector<tma::TensorMapBytes> maps, pipe_maps;

    // One scale row in `wide_one_in` is wide: 100 in the byte tests, 2,300 as in the real weights to measure time.
    explicit Slots(unsigned wide_one_in = 100) {
        pattern<<<768, 256>>>(mem.p, mem.n, 77, 255);
        std::mt19937 rng(78);
        std::vector<uint8_t> s(size_t(kH) * kI / 32);
        for (int i = 0; i < kAllSlots; ++i) {
            for (const size_t off : {size_t(kRaw.off_s1), size_t(kRaw.off_s3), size_t(kRaw.off_s2)}) {
                // As in the real weights, most rows span at most 3.
                const size_t blocks = off == kRaw.off_s2 ? kI / 32 : kH / 32;
                for (size_t at = 0; at < s.size(); at += blocks) {
                    const bool wide = rng() % wide_one_in == 0;
                    const unsigned base = 112 + (wide ? 0 : rng() % 9), span = wide ? 12 : 4;
                    for (size_t k = 0; k < blocks; ++k) s[at + k] = uint8_t(base + rng() % span);
                }
                CHECK_CUDA(cudaMemcpy(mem.p + i * kSlot + off, s.data(), s.size(), cudaMemcpyHostToDevice));
            }
        }
        std::vector<uint8_t> blob(kSlot);
        for (int i = 0; i < kAllSlots; ++i) {
            CHECK_CUDA(cudaMemcpy(blob.data(), mem.p + i * kSlot, kSlot, cudaMemcpyDeviceToHost));
            const bool fits = ds41::tp2::write_resident_slot(
                ds41::tp2::make_slot_ref(packed.p + i * kPacked, true), blob.data(), blob.size(),
                [](uint8_t* dst, const uint8_t* src, size_t n) {
                    return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            CHECK_TRUE(fits, "compact slot");
        }
        index.clear(kRaw);
        CHECK_TRUE(index.add_slab(mem.p, kAllSlots) && index.add_slab(packed.p, kAllSlots, /*compact=*/true) &&
                   index.add_slab(copy.p, kCopySlots) && index.add_slab(copy_packed.p, kCopySlots, /*compact=*/true), "slabs");
        maps.resize(2 * size_t(index.size()));
        pipe_maps.resize(maps.size());
        CHECK_TRUE(index.for_each([&](int32_t i, const uint8_t* slot) {
            for (int k = 0; k < 2; ++k) {
                CUtensorMap m{};
                if (!ds41::prefill_moe_tma::encode_tma_2d_u8_raw(m, slot + (k ? kRaw.off_w3 : kRaw.off_w1), kH / 2, kI,
                        kH / 2, 64u, tma::kW1w3Rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
                std::memcpy(maps[size_t(2 * i + k)].bytes, &m, sizeof(m));
                if (!ds41::prefill_moe_tma::encode_tma_2d_u8_raw(m, slot + (k ? kRaw.off_w3 : kRaw.off_w1), kH / 2, kI,
                        kH / 2, 32u, tma::kW1w3Rows, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
                std::memcpy(pipe_maps[size_t(2 * i + k)].bytes, &m, sizeof(m));
            }
            return true;
        }), "tensor maps");
    }

    // The slot reference of expert `e`.
    const uint8_t* ref(int e, bool compact) const {
        const size_t i = size_t(slot_of(e));
        return compact ? ds41::tp2::make_slot_ref(packed.p + i * kPacked, true) : mem.p + i * kSlot;
    }
    uint8_t* copy_ref(int i, bool compact) const {
        return compact ? ds41::tp2::make_slot_ref(copy_packed.p + size_t(i) * kPacked, true) : copy.p + size_t(i) * kSlot;
    }
};

enum class Form { kRaw, kCompactResidents, kCompactFile };

struct Chunk {
    Csr csr;
    std::vector<int32_t> act;
    Buf<uint8_t> x, xs, sh_x, sh_xs; // input of the routed experts and of the W2 of the shared one
    Buf<float> shared, rw, out;

    Chunk(const Tokens& tok, unsigned seed)
        : csr(tok), x(tok.size() * kH), xs(tok.size() * kKb), sh_x(tok.size() * kI), sh_xs(tok.size() * kKBlks),
          shared(tok.size() * kH), rw(tok.size() * 6), out(tok.size() * kH) {
        std::vector<bool> on(kE);
        for (const auto& r : tok) for (int e : r) on[size_t(e)] = true;
        for (int e = 0; e < kE; ++e) if (on[size_t(e)]) act.push_back(e);
        pattern<<<768, 256>>>(x.p, x.n, seed, 0xbf);
        std::mt19937 rng(seed);
        std::vector<uint8_t> s(xs.n);
        for (auto& v : s) v = uint8_t(118 + rng() % 8);
        xs.put(s.data());
        std::vector<float> f(rw.n);
        for (auto& v : f) v = float(1 + rng() % 4096) / 4096.f;
        rw.put(f.data());
        pattern<<<768, 256>>>(sh_x.p, sh_x.n, seed + 1, 0xbf);
        s.resize(sh_xs.n);
        for (auto& v : s) v = uint8_t(118 + rng() % 8);
        sh_xs.put(s.data());
        shared_w2();
    }
    // The output of the shared expert, as the runtime computes it in front of the waves.
    void shared_w2(cudaStream_t stream = nullptr) {
        ds41::runtime::ref_shared_w2_band_kernel<<<dim3(kH / 128, (M() + 63) / 64), 256, 0, stream>>>(
            sh_x.p, sh_xs.p, weights().w.p, weights().s.p, shared.p, M(), kH, 0, kH);
        CHECK_CUDA(cudaGetLastError());
    }
    struct SharedWeights {
        Buf<uint8_t> w{size_t(kH) * kI}, s{size_t(kKb) * kKBlks};
        SharedWeights() {
            pattern<<<768, 256>>>(w.p, w.n, 4711, 0xbf);
            std::mt19937 rng(4712);
            std::vector<uint8_t> h(s.n);
            for (auto& v : h) v = uint8_t(112 + rng() % 8);
            s.put(h.data());
        }
    };
    static const SharedWeights& weights() {
        static const SharedWeights* const w = new SharedWeights;
        return *w;
    }
    int M() const { return csr.m; }
};

// Host memory that queued copies read.
template <class T>
struct Pinned {
    T* p = nullptr;
    explicit Pinned(size_t n) { CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&p), n * sizeof(T), cudaHostAllocDefault)); }
    Pinned(const Pinned&) = delete;
    ~Pinned() { cudaFreeHost(p); }
};

struct Rig {
    const Slots& slots;
    size_t pairs;
    Buf<uint8_t> inter, inter_sc;
    Buf<float> band;
    Buf<uint32_t> ticket, ctr;
    Buf<w::P24dWorkItem> items{size_t(kCap)};
    Buf<int32_t> jobs{1}, tile_ei{size_t(tma::kTileCap)}, tile_moff{size_t(tma::kTileCap)};
    Buf<const uint8_t*> table{2 * size_t(kE)};
    Buf<tma::WaveTable> maps{2};
    // queued_sweep(): one set of pinned tables per bank, one tile list on the device for all waves. joined_sweep(): one set
    // per launch.
    struct WaveHost {
        tma::WaveTable table;
        int32_t experts, tiles;
        int32_t ei[tma::kTileCap], moff[tma::kTileCap];
    };
    static constexpr int kMaxLaunches = 64;
    Pinned<WaveHost> wave_host{kMaxLaunches};
    Buf<int32_t> wave_experts{2}, wave_tiles{2};
    cudaStream_t compute{}, disk{};
    cudaEvent_t loaded[2]{}, used[2]{}, from{}, w2_from{}, to{};
    std::vector<cudaEvent_t> copy_marks; // before and behind every copy of W2 halves
    size_t copy_marks_used = 0;
    int w2_tiles = 0; // 0: as many as the plan says
    cudaEvent_t copy_mark() {
        if (copy_marks_used == copy_marks.size()) CHECK_CUDA(cudaEventCreate(&copy_marks.emplace_back()));
        return copy_marks[copy_marks_used++];
    }
    // queued_sweep(one_w2): copies of the W2 halves and where W2 finds every expert.
    Buf<uint8_t> stash;
    Pinned<const uint8_t*> w2_host{2 * size_t(kE)};
    bool one_fence = true; // DS41_W2_ONE_FENCE of the next tensor-core sweeps
    bool w2_hints = false; // DS41_TP2_PREFILL_W2_HINTS of the next single W2 pass
    bool pipe = false; // W1/W3 in the pipelined kernel
    int copy_cold = 0; // slots for copies of cold experts in a joined sweep
    int copied = 0;
    int overlapped = 0; // waves of joined sweeps that were queued behind a running one
    Buf<uint32_t> copy_words{2}; // pool counter and fault of the copy

    // `rows`: of the largest chunk, `all_rows`: of the chunks behind one set of waves.
    explicit Rig(const Slots& s, int rows, int all_rows)
        : slots(s), pairs(size_t(rows) * 6 + kGuardPairs), inter(pairs * kI), inter_sc(pairs * kKBlks),
          band(size_t(rows) * 1024), ticket(size_t(all_rows) * tma::kW2Bands), ctr(4),
          stash(size_t(kE) * ow::w2_part(kRaw, false).stride) {
        for (cudaEvent_t* e : {&from, &w2_from, &to}) CHECK_CUDA(cudaEventCreate(e));
        for (cudaStream_t* s : {&compute, &disk}) CHECK_CUDA(cudaStreamCreate(s));
        for (int b = 0; b < 2; ++b) for (cudaEvent_t* e : {&loaded[b], &used[b]}) CHECK_CUDA(cudaEventCreate(e));
    }

    // Clears what a sweep writes and plans its waves.
    wl::AscendingEidWavePlan begin(const std::vector<Chunk*>& chunks, const std::array<bool, kE>& resident, bool alias) {
        std::array<bool, kE> active{};
        for (Chunk* c : chunks) {
            for (int32_t e : c->act) active[size_t(e)] = true;
            if (alias) CHECK_CUDA(cudaMemcpyAsync(c->out.p, c->shared.p, c->out.bytes(), cudaMemcpyDeviceToDevice, nullptr));
            else c->out.fill(0x55);
        }
        auto plan = wl::plan_ascending_eid_waves(resident, active, kBank, /*bulk=*/true);
        CHECK_TRUE(plan.valid, "wave plan");
        inter.fill(0x55); inter_sc.fill(0x55); ticket.fill(0);
        return plan;
    }
    void check_tickets() {
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto left = ticket.get();
        CHECK_TRUE(std::all_of(left.begin(), left.end(), [](uint32_t v) { return v == 0u; }), "tickets left behind");
    }

    static bool is_compact(Form f, bool resident) { return f == Form::kCompactFile || (f == Form::kCompactResidents && resident); }

    // One pass over the experts for all chunks, as Ds41Tp4Runtime::run_tp2_prefill_wave_sweep does it.
    int sweep(const std::vector<Chunk*>& chunks, const std::array<bool, kE>& resident, bool use_tma, bool alias,
              Form form = Form::kRaw) {
        const auto plan = begin(chunks, resident, alias);
        // Host copies live until the sweep is over: the tables on the device change without a host sync.
        std::vector<std::unique_ptr<tma::WaveTable>> host_maps;
        std::vector<std::unique_ptr<std::array<const uint8_t*, kE>>> host_table;
        std::vector<std::unique_ptr<Buf<int32_t>>> dev;
        const auto num = [&](int v) { dev.push_back(std::make_unique<Buf<int32_t>>(1)); dev.back()->put(&v); return dev.back()->p; };
        for (size_t wi = 0; wi < plan.waves.size(); ++wi) {
            const auto& wave = plan.waves[wi];
            const size_t bank = wi & 1u;
            host_table.push_back(std::make_unique<std::array<const uint8_t*, kE>>());
            auto& bases = *host_table.back();
            bases.fill(nullptr);
            for (uint16_t e : wave.active_eids) bases[e] = slots.ref(e, is_compact(form, resident[e]));
            if (use_tma) {
                host_maps.push_back(std::make_unique<tma::WaveTable>());
                CHECK_TRUE(tma::fill_wave_table(bases.data(), slots.index, pipe ? slots.pipe_maps : slots.maps, *host_maps.back()), "wave table");
                CHECK_CUDA(cudaMemcpyAsync(maps.p + bank, host_maps.back().get(), sizeof(tma::WaveTable), cudaMemcpyHostToDevice, nullptr));
            } else {
                CHECK_CUDA(cudaMemcpyAsync(table.p + bank * kE, bases.data(), sizeof(bases), cudaMemcpyHostToDevice, nullptr));
            }
            int first_row = 0;
            for (Chunk* c : chunks) {
                const auto part = wl::find_wave_csr_slice(c->act.data(), int(c->act.size()), wave.e_lo, wave.e_hi);
                CHECK_TRUE(part.valid, "wave slice");
                if (part.ei_count > 0) {
                    ctr.fill(0);
                    launch(*c, part.ei_begin, part.ei_count, bank, first_row, use_tma, alias, plan.waves.size() == 1,
                           num(part.ei_count), num);
                }
                first_row += c->M();
            }
        }
        check_tickets();
        return int(plan.waves.size());
    }

    // Reads the cold experts of wave `wi` into its bank on the `disk` stream, behind the last use of the bank, and lets
    // `compute` wait for them. The position of an expert changes from round to round. Returns how many bank slots got
    // another expert than before.
    std::array<int, 2 * kBank> holds{};
    int read_bank(const wl::AscendingEidWave& wave, size_t wi, Form form, std::array<const uint8_t*, kE>& bases) {
        const size_t bank = wi & 1u;
        int reassigned = 0;
        CHECK_TRUE(wave.cold_eids.size() <= size_t(kBank), "bank size");
        for (size_t i = 0; i < wave.cold_eids.size(); ++i) {
            const int e = wave.cold_eids[i], home = slot_of(e);
            const size_t at = bank * kBank + (i + wi) % kBank;
            const bool packed  = form == Form::kCompactFile;
            uint8_t* const mem = packed ? slots.packed.p : slots.mem.p;
            const size_t bytes = packed ? kPacked : kSlot;
            uint8_t* const slot = mem + (kSlots + at) * bytes;
            CHECK_CUDA(cudaMemcpyAsync(slot, mem + size_t(home) * bytes, bytes, cudaMemcpyDeviceToDevice, disk));
            reassigned += holds[at] >= 0 && holds[at] != home;
            holds[at] = home;
            if (bases[size_t(e)]) bases[size_t(e)] = ds41::tp2::make_slot_ref(slot, packed);
        }
        CHECK_CUDA(cudaEventRecord(loaded[bank], disk));
        CHECK_CUDA(cudaStreamWaitEvent(compute, loaded[bank], 0));
        return reassigned;
    }

    // The same pass with one CSR over all chunks (DS41_PREFILL_JOIN_CHUNKS), launches of at most `cap` pairs. Returns the
    // number of launches. `queued`: nothing waits for the GPU between the waves, as in the runtime. Bank slots and copy
    // slots then get new experts while earlier waves are still running. Otherwise every launch ends before the next one.
    int joined_sweep(const std::vector<Chunk*>& chunks, const std::array<bool, kE>& resident, bool alias, Form form, int cap,
                     bool queued) {
        struct Tables {
            int M = 0, n_act = 0;
            std::array<int32_t, kE> active_exp{};
            std::array<int32_t, kE + 1> expert_offs{};
        };
        const auto plan = begin(chunks, resident, alias);
        std::vector<Tables> of(chunks.size());
        size_t all = 0;
        for (size_t s = 0; s < chunks.size(); ++s) {
            const Chunk& c = *chunks[s];
            of[s].M = c.M();
            of[s].n_act = int(c.act.size());
            std::copy(c.act.begin(), c.act.end(), of[s].active_exp.begin());
            std::copy_n(c.csr.h_offs.begin(), c.act.size() + 1, of[s].expert_offs.begin());
            all += size_t(c.M()) * 6;
        }
        Tables j;
        tma::JoinFirst first{};
        CHECK_TRUE(size_t(cap) <= pairs, "room for the activations");
        CHECK_TRUE(tma::plan_join(of.data(), int(of.size()), cap, j, first), "join plan");
        CHECK_TRUE(size_t(j.expert_offs[size_t(j.n_act)]) == all, "pairs of the join plan");
        Buf<int32_t> act(kE), offs(kE + 1), to(sizeof(first) / 4), j_rows(all);
        Buf<float> j_rw(all);
        Buf<uint8_t> j_slot(all);
        act.put(j.active_exp.data()); offs.put(j.expert_offs.data()); to.put(first[0].data());
        j_rows.fill(0xff); j_rw.fill(0x55); j_slot.fill(0x55);
        tma::JoinedRows of_chunk{};
        size_t row = 0;
        for (size_t s = 0; s < chunks.size(); ++s) {
            const Chunk& c = *chunks[s];
            of_chunk.act[s] = c.x.p; of_chunk.scale[s] = c.xs.p; of_chunk.shared[s] = alias ? c.out.p : c.shared.p; of_chunk.out[s] = c.out.p;
            of_chunk.ticket[s] = ticket.p + row * tma::kW2Bands;
            row += size_t(c.M());
            ds41::runtime::rt_tp2_join_csr_kernel<<<kSms, 512>>>(c.csr.offs, c.csr.rows, c.rw.p, c.csr.slot, of[s].n_act,
                of[s].expert_offs[size_t(of[s].n_act)], int(s), to.p + s * kE, j_rows.p, j_rw.p, j_slot.p);
        }
        std::array<const uint8_t*, kE> bases{};
        std::array<int, kE> pairs_of{};
        for (int i = 0; i < j.n_act; ++i) pairs_of[size_t(j.active_exp[size_t(i)])] = j.expert_offs[size_t(i + 1)] - j.expert_offs[size_t(i)];
        copy_words.fill(0);
        CHECK_CUDA(cudaDeviceSynchronize()); // the setup ran on the default stream
        holds.fill(-1);
        int launches = 0, copy_waves = 0;
        for (size_t wi = 0; wi < plan.waves.size(); ++wi) {
            const auto& wave = plan.waves[wi];
            const size_t bank = wi & 1u;
            CHECK_CUDA(cudaEventSynchronize(used[bank]));
            bases.fill(nullptr);
            for (uint16_t e : wave.active_eids) bases[e] = slots.ref(e, is_compact(form, resident[e]));
            if (queued) (void)read_bank(wave, wi, form, bases);
            // As tp2_copy_cold() does it, for every expert with rows. All waves use the same few slots.
            uint16_t eids[kE];
            const int n_copies = tma::plan_copies(wave.active_cold_eids, pairs_of, copy_cold, eids, /*min_rows=*/1);
            for (int i = 0; i < n_copies; ++i, ++copied) {
                uint8_t* const to = slots.copy_ref(i, form != Form::kRaw);
                CHECK_CUDA(sp::launch_tp2_fill_resident_slot(to, bases[eids[i]], form == Form::kCompactFile ? kPacked : kSlot,
                                                             copy_words.p, copy_words.p + 1, kSms, compute));
                bases[eids[i]] = to;
            }
            copy_waves += n_copies > 0; // all of them use copy slot 0
            const auto part = wl::find_wave_csr_slice(j.active_exp.data(), j.n_act, wave.e_lo, wave.e_hi);
            CHECK_TRUE(part.valid, "wave slice");
            for (int at = part.ei_begin, end = at + part.ei_count; at < end; ++launches) {
                const int n = tma::join_experts(j.expert_offs.data(), at, end, cap), p0 = j.expert_offs[size_t(at)];
                CHECK_TRUE(launches < kMaxLaunches, "pinned tables of a launch");
                WaveHost& h = wave_host.p[launches];
                h.experts = n;
                h.tiles   = tiles(j.expert_offs.data(), at, n, h.ei, h.moff);
                const auto push = [&](auto* dst, const auto* src, size_t len) {
                    CHECK_CUDA(cudaMemcpyAsync(dst, src, len * sizeof(*src), cudaMemcpyHostToDevice, compute));
                };
                if (at == part.ei_begin) {
                    CHECK_TRUE(tma::fill_wave_table(bases.data(), slots.index, slots.maps, h.table), "wave table");
                    push(maps.p + bank, &h.table, 1);
                }
                push(wave_experts.p, &h.experts, 1);
                push(wave_tiles.p, &h.tiles, 1);
                push(tile_ei.p, h.ei, size_t(h.tiles));
                push(tile_moff.p, h.moff, size_t(h.tiles));
                CHECK_CUDA(cudaMemsetAsync(ctr.p, 0, ctr.bytes(), compute));
                Tp2WaveLaunch l{};
                l.shared = of_chunk.shared[0]; l.M = std::min(int(row), w::kP43aMaxM); l.inter = kI;
                l.expert_rows = j_rows.p; l.pair_rw = j_rw.p; l.pair_slot = j_slot.p;
                l.expert_offs = offs.p + at; l.active_exp = act.p + at; l.num_active = wave_experts.p; l.experts = n;
                l.pairs = j.expert_offs[size_t(at + n)] - p0;
                CHECK_TRUE(l.pairs <= cap, "pairs of a launch");
                l.table = maps.p + bank;
                l.tile_ei = tile_ei.p; l.tile_moff = tile_moff.p; l.num_tiles = wave_tiles.p;
                l.work_items = items.p; l.num_work = jobs.p; l.work_cap = kCap;
                l.inter_fp8 = inter.p - size_t(p0) * kI; l.inter_scale = inter_sc.p - size_t(p0) * kKBlks;
                l.w2_ctr = ctr.p; l.sm_count = kSms; l.one_fence = one_fence; l.joined = &of_chunk;
                CHECK_CUDA(ds41::runtime::launch_tp2_prefill_wave_tma(l, compute));
                if (!queued) CHECK_CUDA(cudaDeviceSynchronize());
                at += n;
            }
            CHECK_CUDA(cudaEventRecord(used[bank], compute));
            overlapped += wi > 0 && cudaEventQuery(used[bank ^ 1u]) == cudaErrorNotReady;
        }
        check_tickets();
        CHECK_TRUE(copy_cold == 0 || copy_waves >= 3, "the copy slots were not used by three waves");
        CHECK_TRUE(copy_words.get()[1] == 0u, "fault of a copy");
        return launches;
    }

    // The tensor-core sweep of one chunk with moving experts and without a device-wide sync between the waves.
    // `one_w2`: the waves stop behind W1/W3, and W2 is one pass behind all of them, see banded_w2().
    int queued_sweep(Chunk& c, const std::array<bool, kE>& resident, bool alias, Form form, bool one_w2 = false, bool time = false) {
        const auto plan = begin({&c}, resident, alias);
        const ow::Stash room = ow::plan_stash(stash.p, stash.p, int(stash.n / (size_t(kH) * 4)), 0,
                                              ow::w2_part(kRaw, form == Form::kCompactFile).stride);
        int copied = 0;
        std::fill_n(w2_host.p, 2 * kE, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize()); // the setup ran on the default stream
        copy_marks_used = 0;
        CHECK_CUDA(cudaEventRecord(from, compute));
        if (time && !one_w2) {
            c.shared_w2(compute);
            CHECK_CUDA(cudaEventRecord(w2_from, compute)); // here: the end of the shared expert
        }
        holds.fill(-1);
        int reassigned = 0, overlapped = 0;
        for (size_t wi = 0; wi < plan.waves.size(); ++wi) {
            const auto& wave = plan.waves[wi];
            const size_t bank = wi & 1u;
            CHECK_CUDA(cudaEventSynchronize(used[bank]));
            WaveHost& h = wave_host.p[bank];
            std::array<const uint8_t*, kE> bases{};
            for (uint16_t e : wave.active_eids) bases[e] = slots.ref(e, is_compact(form, resident[e]));
            reassigned += read_bank(wave, wi, form, bases);

            const auto part = wl::find_wave_csr_slice(c.act.data(), int(c.act.size()), wave.e_lo, wave.e_hi);
            CHECK_TRUE(part.valid, "wave slice");
            if (part.ei_count > 0) {
                CHECK_TRUE(tma::fill_wave_table(bases.data(), slots.index, pipe ? slots.pipe_maps : slots.maps, h.table), "wave table");
                h.experts = part.ei_count;
                h.tiles = tiles(c, part.ei_begin, part.ei_count, h.ei, h.moff);
                const auto push = [&](auto* dst, const auto* src, size_t n) {
                    CHECK_CUDA(cudaMemcpyAsync(dst, src, n * sizeof(*src), cudaMemcpyHostToDevice, compute));
                };
                push(maps.p + bank, &h.table, 1);
                push(wave_experts.p + bank, &h.experts, 1);
                push(wave_tiles.p + bank, &h.tiles, 1);
                push(tile_ei.p, h.ei, size_t(h.tiles));
                push(tile_moff.p, h.moff, size_t(h.tiles));
                CHECK_CUDA(cudaMemsetAsync(ctr.p, 0, ctr.bytes(), compute));
                const auto l = wave_launch(c, part.ei_begin, part.ei_count, bank, 0, alias, plan.waves.size() == 1,
                                           wave_experts.p + bank, wave_tiles.p + bank);
                CHECK_CUDA(one_w2 ? ds41::runtime::launch_tp2_wave_w1w3(l, compute) : ds41::runtime::launch_tp2_prefill_wave_tma(l, compute));
            }
            if (one_w2) {
                ds41::runtime::Tp2W2Copies copies{};
                for (uint16_t e : wave.active_eids) {
                    ow::W2Refs at = ow::refs_in_slot(bases[e], kRaw);
                    if (!resident[e] && wi + 1 < plan.waves.size()) { // the last wave keeps its slots
                        const auto p = ow::w2_part(kRaw, ds41::tp2::slot_ref_is_compact(bases[e]));
                        uint8_t* const dst = room.at(copied++);
                        CHECK_TRUE(dst && copies.n < copies.kMax, "room for the copies");
                        copies.src[copies.n] = ds41::tp2::slot_ref_address(bases[e]) + p.from;
                        copies.dst[copies.n++] = dst;
                        copies.bytes = p.bytes;
                        at = ow::refs_in_copy(dst, bases[e], kRaw);
                    }
                    w2_host.p[e] = at.w2;
                    w2_host.p[kE + e] = at.s2;
                }
                if (time) CHECK_CUDA(cudaEventRecord(copy_mark(), compute));
                CHECK_CUDA(ds41::runtime::launch_tp2_copy_w2(copies, kSms, compute));
                if (time) CHECK_CUDA(cudaEventRecord(copy_mark(), compute));
            }
            CHECK_CUDA(cudaEventRecord(used[bank], compute));
            overlapped += wi > 0 && cudaEventQuery(used[bank ^ 1u]) == cudaErrorNotReady;
        }
        if (one_w2) {
            CHECK_CUDA(cudaEventRecord(w2_from, compute));
            banded_w2(c);
        }
        CHECK_CUDA(cudaEventRecord(to, compute));
        check_tickets();
        if (time) return int(plan.waves.size());
        // Otherwise this sweep has shown nothing that sweep() does not.
        CHECK_TRUE(reassigned > 0, "no bank slot changed its expert");
        CHECK_TRUE(overlapped > 0, "no wave was queued behind a running one");
        return int(plan.waves.size());
    }

    // W2 over all experts of the chunk, as the band loop of run_moe_sublayer() does it on one rank of two. There the
    // half of the other rank goes into the ring, here the whole output into `out`. With `half` it does as there.
    struct Half {
        int         rank; // of two
        Buf<float>  own, wire;
        Half(int r, size_t elems) : rank(r), own(elems), wire(elems) { own.fill(0x55); wire.fill(0x55); }
    };
    Buf<ds41::comm::GpuRingDevState> ring{1};
    void reserve(const Half& h, int band, size_t q_elems) {
        ds41::comm::GpuRingDirectTxSlot d{};
        d.tx_base   = h.wire.p + size_t(band) * q_elems;
        d.self_rank = uint32_t(h.rank);
        d.ok        = 1u;
        CHECK_CUDA(cudaMemcpyAsync(&ring.p->direct_tx_slot[band % ds41::comm::kGpuDirectRingSlots], &d, sizeof(d), cudaMemcpyHostToDevice, compute));
    }
    // What this rank keeps and sends is the same from the W2 kernel and from the finished rows of the same chunk.
    int send_halves(Chunk& c, const std::string& what) {
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(c.M(), kH, 12u << 20, 0, 0, 0, -1, 2);
        for (int rank = 0; rank < 2; ++rank) {
            Half w2(rank, plan.q_elems * size_t(plan.num_bands)), rows(rank, w2.own.n);
            banded_w2(c, &w2);
            for (int b = 0; b < plan.num_bands; ++b) {
                reserve(rows, b, plan.q_elems);
                for (int nt = 0; nt < plan.tiles_per_band; nt += plan.sub_nt) {
                    CHECK_CUDA(ds41::runtime::launch_tp2_rows_to_band(
                        {c.out.p, c.M(), b * plan.band_cols + nt * 256, std::min(plan.sub_nt, plan.tiles_per_band - nt) * 256, nt * 256,
                         plan.band_cols, plan.q_rows, ring.p, uint32_t(b), rows.own.p + size_t(b) * plan.q_elems}, kSms, compute));
                }
            }
            check_tickets();
            const std::string how = what + ", rank " + std::to_string(rank);
            rows.own.compare(w2.own.get(), (how + ": own half").c_str());
            rows.wire.compare(w2.wire.get(), (how + ": sent half").c_str());
        }
        return 4;
    }
    void banded_w2(Chunk& c, const Half* half = nullptr) {
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(c.M(), kH, 12u << 20, 0, 0, 0, -1, 2);
        CHECK_TRUE(plan.valid, "band plan of two ranks");
        CHECK_CUDA(cudaMemcpyAsync(table.p, w2_host.p, table.bytes(), cudaMemcpyHostToDevice, compute));
        std::vector<int32_t> ei(tma::kTileCap), moff(tma::kTileCap);
        const int n = tiles(c, 0, int(c.act.size()), ei.data(), moff.data());
        // Pageable copies: the runtime makes this list on the GPU.
        CHECK_CUDA(cudaMemcpyAsync(tile_ei.p, ei.data(), size_t(n) * 4, cudaMemcpyHostToDevice, compute));
        CHECK_CUDA(cudaMemcpyAsync(tile_moff.p, moff.data(), size_t(n) * 4, cudaMemcpyHostToDevice, compute));
        CHECK_CUDA(cudaMemcpyAsync(wave_tiles.p, &n, sizeof(n), cudaMemcpyHostToDevice, compute));
        using namespace ds41::runtime;
        const int step = w2_tiles > 0 ? w2_tiles : plan.sub_nt;
        CHECK_TRUE(ticket.n >= size_t(c.M()) * size_t(step), "ticket table"); // W2 would wait for a ticket outside of it for ever
        // The band stays in the L2 cache as in production, see StreamL2PolicyGuard.
        cudaDeviceProp dev{};
        CHECK_CUDA(cudaGetDeviceProperties(&dev, 0));
        const auto pin = ds41::prefill_p24a::plan_p24a_l2_pin(size_t(c.M()) * step * 256 * 4, dev.persistingL2CacheMaxSize,
                                                              dev.accessPolicyMaxWindowSize, ds41::prefill_p24a::env_w2_p24a_l2pin_mb());
        cudaStreamAttrValue attr{};
        if (pin.active) {
            CHECK_CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin.pin_bytes));
            attr.accessPolicyWindow = {band.p, pin.win_bytes, pin.hit_ratio, cudaAccessPropertyPersisting, cudaAccessPropertyStreaming};
            CHECK_CUDA(cudaStreamSetAttribute(compute, cudaStreamAttributeAccessPolicyWindow, &attr));
        }
        const int band_tiles = half ? plan.tiles_per_band : tma::kW2Bands;
        for (int from_nt = 0; from_nt < tma::kW2Bands; from_nt += band_tiles)
        for (int nt = from_nt; nt < from_nt + band_tiles; nt += step) {
            const int b = from_nt / band_tiles, tiles_now = half ? std::min(step, from_nt + band_tiles - nt) : step;
            if (half && nt == from_nt) reserve(*half, b, plan.q_elems);
            CHECK_CUDA(cudaMemsetAsync(ctr.p, 0, ctr.bytes(), compute));
            const auto launch = [&](auto fence, auto hints) {
                rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, decltype(fence)::value, false, kI, decltype(hints)::value>
                    <<<kSms, 512, 65536, compute>>>(
                    inter.p, inter_sc.p, c.csr.rows, c.csr.slot, c.csr.offs, c.csr.act, tile_ei.p, tile_moff.p, wave_tiles.p,
                    table.p, table.p + kE, nullptr, nullptr, band.p, ticket.p,
                    half ? half->own.p + size_t(b) * plan.q_elems : c.out.p, ctr.p, kH, nt, tiles_now,
                    half ? plan.band_cols : kH, half ? b * plan.band_cols : 0, false, tiles_now,
                    half ? ring.p : nullptr, half ? uint32_t(b) : 0u, half ? plan.q_rows : c.M(), 0, 0, 0, nullptr, 0, c.M(), -1, 0,
                    c.sh_x.p, c.sh_xs.p,
                    Chunk::weights().w.p, Chunk::weights().s.p, c.M(), 0, false);
            };
            if constexpr (ds41::runtime::tp2_w2_hints_v<true, true, false, kI>) {
                if (w2_hints) launch(std::true_type{}, std::true_type{});
            }
            if (w2_hints) CHECK_TRUE(one_fence && (ds41::runtime::tp2_w2_hints_v<true, true, false, kI>), "the runtime has no such kernel");
            else if (one_fence) launch(std::true_type{}, std::false_type{});
            else launch(std::false_type{}, std::false_type{});
            CHECK_CUDA(cudaGetLastError());
        }
        attr.accessPolicyWindow = {};
        if (pin.active) CHECK_CUDA(cudaStreamSetAttribute(compute, cudaStreamAttributeAccessPolicyWindow, &attr));
    }
    // Total, W2 (with one_w2) or shared expert (without), and the copies of W2 halves.
    std::array<float, 3> milliseconds(bool one_w2) const {
        const auto between = [](cudaEvent_t a, cudaEvent_t b) {
            float ms = 0.f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
            return ms;
        };
        std::array<float, 3> t{between(from, to), one_w2 ? between(w2_from, to) : between(from, w2_from), 0.f};
        for (size_t i = 0; i + 1 < copy_marks_used; i += 2) t[2] += between(copy_marks[i], copy_marks[i + 1]);
        return t;
    }

    // The M128 tiles of the experts [lo, lo + count).
    static int tiles(const Chunk& c, int lo, int count, int32_t* ei, int32_t* moff) {
        return tiles(c.csr.h_offs.data(), lo, count, ei, moff);
    }
    static int tiles(const int32_t* offs, int lo, int count, int32_t* ei, int32_t* moff) {
        int n = 0;
        for (int i = 0; i < count; ++i) {
            const int rows = offs[lo + i + 1] - offs[lo + i];
            for (int j = 0; j < rows; j += tma::kTileRows, ++n) {
                CHECK_TRUE(n < tma::kTileCap, "tile table");
                ei[n] = i; moff[n] = j;
            }
        }
        return n;
    }

    Tp2WaveLaunch wave_launch(const Chunk& c, int lo, int count, size_t bank, int first_row, bool alias, bool only,
                              const int32_t* d_count, const int32_t* d_tiles) {
        Tp2WaveLaunch l{};
        l.act_fp8 = c.x.p; l.act_scale = c.xs.p; l.shared = alias ? c.out.p : c.shared.p; l.out = c.out.p; l.M = c.M(); l.inter = kI;
        l.expert_rows = c.csr.rows; l.pair_rw = c.rw.p; l.pair_slot = c.csr.slot;
        l.expert_offs = c.csr.offs + lo; l.active_exp = c.csr.act + lo; l.num_active = d_count; l.experts = count;
        l.pairs = c.csr.h_offs[size_t(lo + count)] - c.csr.h_offs[size_t(lo)];
        l.only = only; l.table = maps.p + bank;
        l.tile_ei = tile_ei.p; l.tile_moff = tile_moff.p; l.num_tiles = d_tiles;
        l.work_items = items.p; l.num_work = jobs.p; l.work_cap = kCap;
        l.inter_fp8 = inter.p; l.inter_scale = inter_sc.p; l.band = band.p;
        l.ticket = ticket.p + size_t(first_row) * tma::kW2Bands; l.w2_ctr = ctr.p; l.sm_count = kSms; l.pipe = pipe;
        l.one_fence = one_fence;
        return l;
    }

    template <class Num>
    void launch(const Chunk& c, int lo, int count, size_t bank, int first_row, bool use_tma, bool alias, bool only,
                const int32_t* d_count, Num num) {
        const float* const shared = alias ? c.out.p : c.shared.p;
        const int32_t *offs = c.csr.offs + lo, *act = c.csr.act + lo;
        if (!use_tma) {
            const uint8_t* const* const t = table.p + bank * kE;
            CHECK_CUDA(sp::launch_tp2_prefill_w1w3_slots(c.x.p, c.xs.p, c.csr.rows, c.rw.p, offs, act, nullptr, d_count, t,
                inter.p, inter_sc.p, ctr.p, c.M(), kH, kI, kSms, nullptr, true, true, nullptr));
            CHECK_CUDA(sp::launch_tp2_prefill_w2_wave_accum_slots(inter.p, inter_sc.p, offs, act, count, t, c.csr.rows,
                c.csr.slot, shared, c.out.p, c.M(), kH, kI, kSms, nullptr, true, true, nullptr));
            return;
        }
        std::vector<int32_t> ei(tma::kTileCap), moff(tma::kTileCap);
        const int n_tiles = tiles(c, lo, count, ei.data(), moff.data());
        CHECK_CUDA(cudaMemcpy(tile_ei.p, ei.data(), size_t(n_tiles) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(tile_moff.p, moff.data(), size_t(n_tiles) * 4, cudaMemcpyHostToDevice));
        const auto l = wave_launch(c, lo, count, bank, first_row, alias, only, d_count, num(n_tiles));
        CHECK_CUDA(ds41::runtime::launch_tp2_prefill_wave_tma(l, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize()); // the host tiles of the next wave overwrite these
    }
};

std::array<bool, kE> residents(int count, uint32_t seed) {
    std::vector<int> e(kE);
    std::iota(e.begin(), e.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(e.begin(), e.end(), rng);
    std::array<bool, kE> on{};
    for (int i = 0; i < count; ++i) on[size_t(e[size_t(i)])] = true;
    return on;
}

int one_chunk(Rig& rig, Chunk& c, const char* route) {
    int checks = 0;
    std::vector<float> first;
    for (const int resident : {kE, 252}) {
        for (const bool alias : {false, true}) {
            const auto on = residents(resident, 5);
            const std::string what = std::string(route) + ", M=" + std::to_string(c.M()) + ", resident=" +
                                     std::to_string(resident) + (alias ? ", aliased" : "");
            const int waves = rig.sweep({&c}, on, false, alias);
            CHECK_TRUE((waves == 1) == (resident == kE), "wave count");
            const auto out = c.out.get();
            const auto fp8 = rig.inter.get(), sc = rig.inter_sc.get();
            // Residency, aliasing and the number of waves do not change a bit either.
            if (first.empty()) first = out;
            c.out.compare(first, (what + ": output against the first sweep").c_str());
            ++checks;
            const auto same = [&](const std::string& how) {
                rig.inter.compare(fp8, (how + ": W1/W3 FP8").c_str());
                rig.inter_sc.compare(sc, (how + ": W1/W3 UE8M0").c_str());
                c.out.compare(out, (how + ": output").c_str());
                checks += 3;
            };
            for (const Form form : {Form::kCompactResidents, Form::kCompactFile}) {
                CHECK_TRUE(rig.sweep({&c}, on, false, alias, form) == waves, "wave count");
                same(what + (form == Form::kCompactFile ? ", scalar, compact file" : ", scalar, compact"));
            }
            for (const bool pipe : {false, true}) for (const Form form : {Form::kRaw, Form::kCompactResidents, Form::kCompactFile}) {
                for (const bool one_fence : {false, true}) {
                    rig.pipe = pipe; rig.one_fence = one_fence;
                    const std::string how = what + (pipe ? ", pipe" : "") +
                        (form == Form::kRaw ? "" : form == Form::kCompactResidents ? ", compact" : ", compact file") +
                        (one_fence ? ", one fence" : ", two fences");
                    CHECK_TRUE(rig.sweep({&c}, on, true, alias, form) == waves, "wave count");
                    same(how);
                    if (waves < 3) continue;
                    CHECK_TRUE(rig.queued_sweep(c, on, alias, form) == waves, "wave count");
                    same(how + ", queued");
                    if (alias || c.M() < ow::kMinRowsFloor) continue;
                    for (const bool hints : {false, true}) {
                        if (hints && !(one_fence && ds41::runtime::tp2_w2_hints_v<true, true, false, kI>)) continue;
                        rig.w2_hints = hints;
                        const std::string pass = how + ", one W2 pass" + (hints ? " with hints" : "");
                        CHECK_TRUE(rig.queued_sweep(c, on, alias, form, /*one_w2=*/true) == waves, "wave count");
                        same(pass);
                        // The kernel of one node has nobody to send to.
                        if (ds41::prefill_moe::tile_kernel_world(kI) == 2 && form == Form::kRaw && !pipe) checks += rig.send_halves(c, pass);
                    }
                    rig.w2_hints = false;
                }
            }
        }
    }
    return checks;
}

// Both ways in turn, the median of nine.
void time_one_w2(Rig& rig, Chunk& c, const char* route) {
    for (const int resident : {int(kE), 330, 290, 252}) {
        const auto on = residents(resident, 5);
        const int plan_tiles = ds41::prefill_p16b::plan_w2_direct_mr_bands(c.M(), kH, 12u << 20, 0, 0, 0, -1, 2).sub_nt;
        std::vector<std::array<float, 3>> ms[3]; // per wave, one pass, one pass with bands twice as wide
        int waves = 0;
        for (int i = 0; i < 27; ++i) {
            rig.w2_tiles = i % 3 == 2 ? std::min(4, 2 * plan_tiles) : 0;
            waves = rig.queued_sweep(c, on, false, Form::kCompactFile, i % 3 != 0, true);
            ms[i % 3].push_back(rig.milliseconds(i % 3 != 0));
        }
        for (auto& v : ms) std::sort(v.begin(), v.end());
        std::printf("M=%5d %-10s resident=%d waves=%d: W2 per wave %.2f ms (%.2f..%.2f), shared %.2f | one W2 pass %.2f ms "
                    "(%.2f..%.2f), W2 %.2f, copies %.2f | %d tiles %.2f ms, W2 %.2f\n",
                    c.M(), route, resident, waves, ms[0][4][0], ms[0].front()[0], ms[0].back()[0], ms[0][4][1], ms[1][4][0],
                    ms[1].front()[0], ms[1].back()[0], ms[1][4][1], ms[1][4][2], std::min(4, 2 * plan_tiles), ms[2][4][0], ms[2][4][1]);
    }
    rig.w2_tiles = 0;
}

// `joined_only`: without the sweeps of all chunks that have a launch per chunk.
int several_chunks(Rig& rig, const std::vector<Chunk*>& chunks, bool joined_only = false) {
    const auto on = residents(252, 6);
    std::vector<std::vector<float>> solo;
    rig.one_fence = true;
    for (Chunk* c : chunks) {
        rig.sweep({c}, on, c->M() >= tma::kMinRowsFloor, false); // the runtime takes the scalar kernels below
        solo.push_back(c->out.get());
    }
    int checks = 0;
    const auto same = [&](const std::string& how) {
        for (size_t i = 0; i < chunks.size(); ++i, ++checks) {
            chunks[i]->out.compare(solo[i], (std::to_string(chunks.size()) + " chunks" + how + ", chunk " + std::to_string(i)).c_str());
        }
    };
    for (const int way : {0, 1, 2}) { // P43A, pipelined, scalar
        if (joined_only) break;
        rig.pipe = way == 1;
        rig.sweep(chunks, on, way != 2, false);
        same(way == 0 ? "" : way == 1 ? ", pipe" : ", scalar");
    }
    rig.pipe = false; // a joined launch never uses it
    // One CSR over all of them, with room for all pairs of a wave and with as little as the largest expert needs.
    std::array<int, kE> rows{};
    int all = 0;
    for (const Chunk* c : chunks) {
        for (size_t i = 0; i < c->act.size(); ++i) rows[size_t(c->act[i])] += c->csr.h_offs[i + 1] - c->csr.h_offs[i];
        all += c->M() * 6;
    }
    const int most = *std::max_element(rows.begin(), rows.end()), room = std::min(all, int(rig.pairs));
    if (most > room) return checks;
    int launches[2]{};
    for (const int cap : {room, most}) {
        for (const Form form : {Form::kRaw, Form::kCompactResidents, Form::kCompactFile}) for (const bool one_fence : {false, true}) {
            const bool alias = form == Form::kCompactResidents;
            rig.one_fence = one_fence;
            for (const int copies : {0, kCopySlots}) {
                rig.copy_cold = copies;
                const bool queued = one_fence; // both as in the runtime, or neither
                launches[cap == most] = rig.joined_sweep(chunks, on, alias, form, cap, queued);
                same(", joined, cap " + std::to_string(cap) + (queued ? ", one fence, queued" : ", two fences") + (copies ? ", copied" : ""));
            }
        }
    }
    CHECK_TRUE(rig.copied > 0, "no expert was copied");
    CHECK_TRUE(rig.overlapped > 0, "no joined wave was queued behind a running one");
    CHECK_TRUE(most == room || launches[1] > launches[0], "the smaller cap split no wave");
    std::printf("%zu chunks, %d pairs: %d and %d joined launches equal to one chunk at a time, %d copies of cold experts, "
                "%d waves queued behind a running one\n",
                chunks.size(), all, launches[0], launches[1], std::exchange(rig.copied, 0), std::exchange(rig.overlapped, 0));
    return checks;
}

// Milliseconds of W1/W3 alone with captured routings, one wave of all experts: P43A, then the pipelined kernel. The order
// alternates. `saved` is the median of the paired differences.
void time_w1w3(const std::string& path, int reps, const std::vector<int>& rows) {
    const Slots slots(2300);
    Rig rig(slots, *std::max_element(rows.begin(), rows.end()), 256);
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    const auto routes = load_routes(path);
    for (const int m : rows) for (const bool compact : {true, false}) {
        double ms[2]{}, saved = 0;
        int slower = 0;
        for (const auto& r : routes) {
            Chunk c(realize_counts(m, scale_counts(r.cnt, m), 77u + r.layer), 7000u + r.layer);
            std::array<const uint8_t*, kE> bases{};
            for (int e : c.act) bases[size_t(e)] = slots.ref(e, compact);
            for (int k = 0; k < 2; ++k) {
                CHECK_TRUE(tma::fill_wave_table(bases.data(), slots.index, k ? slots.pipe_maps : slots.maps, rig.wave_host.p[0].table), "wave table");
                CHECK_CUDA(cudaMemcpy(rig.maps.p + k, &rig.wave_host.p[0].table, sizeof(tma::WaveTable), cudaMemcpyHostToDevice));
            }
            const auto run = [&](int k) {
                rig.pipe = k;
                const auto l = rig.wave_launch(c, 0, c.csr.active, size_t(k), 0, false, true, c.csr.n, nullptr);
                CHECK_CUDA(cudaEventRecord(a, rig.compute));
                CHECK_CUDA(ds41::runtime::launch_tp2_wave_w1w3(l, rig.compute));
                CHECK_CUDA(cudaEventRecord(b, rig.compute));
                return event_ms(a, b);
            };
            std::vector<uint8_t> fp8, sc;
            for (int k = 0; k < 2; ++k) { // warm-up, and the byte check
                rig.inter.fill(0x55); rig.inter_sc.fill(0x55);
                CHECK_CUDA(cudaDeviceSynchronize());
                run(k);
                if (!k) { fp8 = rig.inter.get(); sc = rig.inter_sc.get(); continue; }
                rig.inter.compare(fp8, "timed W1/W3 FP8");
                rig.inter_sc.compare(sc, "timed W1/W3 UE8M0");
            }
            std::vector<double> t[2], d;
            for (int i = 0; i < reps; ++i) {
                double v[2];
                for (int k = 0; k < 2; ++k) v[k ^ (i & 1)] = run(k ^ (i & 1));
                for (int k = 0; k < 2; ++k) t[k].push_back(v[k]);
                d.push_back(v[0] - v[1]);
            }
            for (int k = 0; k < 2; ++k) ms[k] += median(t[k]) / double(routes.size());
            saved += median(d) / double(routes.size());
            slower += median(d) <= 0;
        }
        std::printf("W1/W3 I=%d M=%5d %-7s slots, ms per layer: P43A %.2f, pipe %.2f, saved %.2f (%.1f %%), slower in %d of %zu\n",
                    kI, m, compact ? "compact" : "raw", ms[0], ms[1], saved, 100 * saved / ms[0], slower, routes.size());
    }
}

// DS41_TP2_PREFILL_TMA_ROWS: W1/W3 and W2 of a layer in the scalar and in the tensor-core kernels in turn, on the captured
// routings. One wave with every expert, then the waves of a node that holds about as many experts as in service. The bytes
// of both are compared first.
void time_rows(int reps, const std::vector<int>& rows) {
    constexpr int kMostWaves = kE / kBank + 1;
    const Slots slots(2300);
    const int most = *std::max_element(rows.begin(), rows.end());
    Rig rig(slots, most, most);
    Buf<tma::WaveTable> maps{size_t(kMostWaves)};
    Buf<const uint8_t*> table{size_t(kMostWaves) * kE};
    Buf<int32_t> tile_ei{size_t(kMostWaves) * tma::kTileCap}, tile_moff{size_t(kMostWaves) * tma::kTileCap};
    Buf<int32_t> tiles{size_t(kMostWaves)}, counts{size_t(kMostWaves)};
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    const auto routes = load_routes("tests/w1w3_routes_32k.txt");
    for (const int m : rows) for (const int resident : {int(kE), kI == tma::kInter ? 290 : 130}) {
        const auto on = residents(resident, 5);
        double ms[2]{}, saved = 0, least = 1e9, waves = 0;
        int slower = 0;
        for (const auto& r : routes) {
            Chunk c(realize_counts(m, scale_counts(r.cnt, m), 77u + r.layer), 7000u + r.layer);
            const auto plan = rig.begin({&c}, on, false);
            const int n = int(plan.waves.size());
            CHECK_TRUE(n <= kMostWaves, "waves");
            std::vector<wl::WaveCsrSlice> parts;
            for (int i = 0; i < n; ++i) {
                const auto& wave = plan.waves[size_t(i)];
                auto& h = rig.wave_host.p[i];
                std::array<const uint8_t*, kE> bases{};
                for (const uint16_t e : wave.active_eids) bases[e] = slots.ref(e, true);
                CHECK_TRUE(tma::fill_wave_table(bases.data(), slots.index, slots.maps, h.table), "wave table");
                const auto part = wl::find_wave_csr_slice(c.act.data(), int(c.act.size()), wave.e_lo, wave.e_hi);
                parts.push_back(part);
                h.experts = part.ei_count;
                h.tiles = Rig::tiles(c, part.ei_begin, part.ei_count, h.ei, h.moff);
                const auto up = [](auto* to, const void* from, size_t bytes) { CHECK_CUDA(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice)); };
                up(maps.p + i, &h.table, sizeof(h.table));
                up(table.p + i * kE, bases.data(), sizeof(bases));
                up(tile_ei.p + i * tma::kTileCap, h.ei, size_t(h.tiles) * 4);
                up(tile_moff.p + i * tma::kTileCap, h.moff, size_t(h.tiles) * 4);
                up(tiles.p + i, &h.tiles, 4);
                up(counts.p + i, &h.experts, 4);
            }
            const auto run = [&](bool use_tma) {
                CHECK_CUDA(cudaEventRecord(a, rig.compute));
                for (int i = 0; i < n; ++i) {
                    const auto& p = parts[size_t(i)];
                    if (p.ei_count == 0) continue;
                    CHECK_CUDA(cudaMemsetAsync(rig.ctr.p, 0, rig.ctr.bytes(), rig.compute));
                    if (use_tma) {
                        auto l = rig.wave_launch(c, p.ei_begin, p.ei_count, 0, 0, false, n == 1, counts.p + i, tiles.p + i);
                        l.table = maps.p + i;
                        l.tile_ei = tile_ei.p + i * tma::kTileCap;
                        l.tile_moff = tile_moff.p + i * tma::kTileCap;
                        CHECK_CUDA(ds41::runtime::launch_tp2_prefill_wave_tma(l, rig.compute));
                        continue;
                    }
                    const int32_t *offs = c.csr.offs + p.ei_begin, *act = c.csr.act + p.ei_begin;
                    const uint8_t* const* const t = table.p + i * kE;
                    const bool cold = !plan.waves[size_t(i)].active_cold_eids.empty();
                    CHECK_CUDA(sp::launch_tp2_prefill_w1w3_slots(c.x.p, c.xs.p, c.csr.rows, c.rw.p, offs, act, nullptr, counts.p + i, t,
                        rig.inter.p, rig.inter_sc.p, rig.ctr.p, c.M(), kH, kI, kSms, rig.compute, true, cold, nullptr));
                    CHECK_CUDA(sp::launch_tp2_prefill_w2_wave_accum_slots(rig.inter.p, rig.inter_sc.p, offs, act, p.ei_count, t,
                        c.csr.rows, c.csr.slot, c.shared.p, c.out.p, c.M(), kH, kI, kSms, rig.compute, true, cold, nullptr));
                }
                CHECK_CUDA(cudaEventRecord(b, rig.compute));
                return event_ms(a, b);
            };
            std::vector<uint8_t> fp8, sc;
            std::vector<float> out;
            for (const bool use_tma : {false, true}) { // warm-up, and the byte check
                rig.inter.fill(0x55); rig.inter_sc.fill(0x55); c.out.fill(0x55);
                CHECK_CUDA(cudaDeviceSynchronize());
                run(use_tma);
                rig.check_tickets();
                if (!use_tma) { fp8 = rig.inter.get(); sc = rig.inter_sc.get(); out = c.out.get(); continue; }
                rig.inter.compare(fp8, "timed wave: W1/W3 FP8");
                rig.inter_sc.compare(sc, "timed wave: W1/W3 UE8M0");
                c.out.compare(out, "timed wave: output");
            }
            std::vector<double> t[2], d;
            for (int i = 0; i < reps; ++i) {
                double v[2];
                for (int k = 0; k < 2; ++k) v[k ^ (i & 1)] = run((k ^ (i & 1)) != 0);
                for (int k = 0; k < 2; ++k) t[k].push_back(v[k]);
                d.push_back(v[0] - v[1]);
            }
            const double s = median(d);
            for (int k = 0; k < 2; ++k) ms[k] += median(t[k]) / double(routes.size());
            saved += s / double(routes.size());
            waves += double(n) / double(routes.size());
            least = std::min(least, s);
            slower += s <= 0;
        }
        std::printf("rows I=%d M=%5d resident=%d (%.1f waves), ms per layer: scalar %.2f, tensor-core %.2f, saved %.2f (%.1f %%), least %.2f, slower in %d of %zu\n",
                    kI, m, resident, waves, ms[0], ms[1], saved, 100 * saved / ms[0], least, slower, routes.size());
    }
}

// DS41_TP2_PREFILL_W2_HINTS: 0 and 1 in turn, on the captured routings. W1/W3 and W2 of a layer, W2 in it, and W2 as the
// runtime launches it, with the half of the other node in the send buffer. The bytes of both are compared first.
void time_hints(int reps, const std::vector<int>& rows) {
    const Slots slots;
    const int most = *std::max_element(rows.begin(), rows.end());
    Rig rig(slots, most, most);
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    const auto routes = load_routes("tests/w1w3_routes_32k.txt");
    const char* const what[3] = {"W1/W3 + W2", "W2", "W2 with send half"};
    for (const int m : rows) for (const int resident : {int(kE), 290}) {
        const auto plan = ds41::prefill_p16b::plan_w2_direct_mr_bands(m, kH, 12u << 20, 0, 0, 0, -1, 2);
        const auto on = residents(resident, 5);
        rig.pipe = m >= tma::pipe_min_rows(kI);
        double ms[2][3]{}, saved[3]{}, least[3]{1e9, 1e9, 1e9};
        int slower[3]{};
        for (const auto& r : routes) {
            Chunk c(realize_counts(m, scale_counts(r.cnt, m), 77u + r.layer), 7000u + r.layer);
            Rig::Half half(0, plan.q_elems * size_t(plan.num_bands));
            const auto run = [&](bool hints) {
                rig.w2_hints = hints;
                rig.queued_sweep(c, on, false, Form::kCompactFile, /*one_w2=*/true, /*time=*/true);
                const auto t = rig.milliseconds(true);
                CHECK_CUDA(cudaEventRecord(a, rig.compute));
                rig.banded_w2(c, &half);
                CHECK_CUDA(cudaEventRecord(b, rig.compute));
                return std::array<double, 3>{t[0], t[1], event_ms(a, b)};
            };
            std::vector<float> out, own, wire;
            for (const bool hints : {false, true}) { // warm-up, and the byte check
                for (auto* b : {&c.out, &half.own, &half.wire}) b->fill(0x55); // no result of the other run is left
                run(hints);
                CHECK_CUDA(cudaDeviceSynchronize());
                if (!hints) { out = c.out.get(); own = half.own.get(); wire = half.wire.get(); continue; }
                c.out.compare(out, "timed W2 with hints: output");
                half.own.compare(own, "timed W2 with hints: own half");
                half.wire.compare(wire, "timed W2 with hints: sent half");
            }
            std::vector<double> t[2][3], d[3];
            for (int i = 0; i < reps; ++i) {
                std::array<double, 3> v[2];
                for (int k = 0; k < 2; ++k) v[k ^ (i & 1)] = run((k ^ (i & 1)) != 0);
                for (int x = 0; x < 3; ++x) {
                    for (int k = 0; k < 2; ++k) t[k][x].push_back(v[k][size_t(x)]);
                    d[x].push_back(v[0][size_t(x)] - v[1][size_t(x)]);
                }
            }
            for (int x = 0; x < 3; ++x) {
                for (int k = 0; k < 2; ++k) ms[k][x] += median(t[k][x]) / double(routes.size());
                const double s = median(d[x]);
                saved[x] += s / double(routes.size());
                least[x] = std::min(least[x], s);
                slower[x] += s <= 0;
            }
        }
        for (int x = 0; x < 3; ++x) {
            std::printf("hints I=%d M=%5d resident=%d, %-17s ms per layer: without %.2f, with %.2f, saved %.2f (%.1f %%), least %.2f, slower in %d of %zu\n",
                        kI, m, resident, what[x], ms[0][x], ms[1][x], saved[x], 100 * saved[x] / ms[0][x], least[x], slower[x], routes.size());
        }
    }
}

// Only a print: what the second fence costs. All waves of a chunk, W1/W3 and the copies of the test included.
void time_fences(Rig& rig, Chunk& c) {
    double ms[2] = {1e30, 1e30};
    const auto on = residents(252, 7);
    for (int i = 0; i < 12; ++i) {
        rig.one_fence = (i & 1) != 0;
        const auto t0 = std::chrono::steady_clock::now();
        rig.queued_sweep(c, on, false, Form::kCompactFile);
        const std::chrono::duration<double, std::milli> t = std::chrono::steady_clock::now() - t0;
        ms[i & 1] = std::min(ms[i & 1], t.count());
    }
    std::printf("M=%5d: sweep with two fences %.2f ms, with one %.2f ms (best of 6)\n", c.M(), ms[0], ms[1]);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<int> rows(std::begin(kRowsDefault), std::end(kRowsDefault));
    int reps = 0;
    if (argc > 2 && std::strcmp(argv[1], "--time") == 0) { reps = std::atoi(argv[2]); argc -= 2; argv += 2; }
    const bool time = argc > 1 && std::strcmp(argv[1], "--time-w2") == 0;
    if (time) { --argc; ++argv; }
    int hint_reps = 0;
    if (argc > 2 && std::strcmp(argv[1], "--time-hints") == 0) { hint_reps = std::atoi(argv[2]); argc -= 2; argv += 2; }
    int row_reps = 0;
    if (argc > 2 && std::strcmp(argv[1], "--time-rows") == 0) { row_reps = std::atoi(argv[2]); argc -= 2; argv += 2; }
    if (argc > 1) {
        rows.clear();
        for (int i = 1; i < argc; ++i) rows.push_back(std::atoi(argv[i]));
    }
    for (int m : rows) {
        CHECK_TRUE(m >= tma::kMinRowsFloor && m <= 16384, "rows must be 129..16384");
        g_max_m = std::max(g_max_m, m);
    }
    CHECK_CUDA(cudaSetDevice(0));
    int sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK_TRUE(sms == kSms, "this test is for GB10 (48 SMs)");
    CHECK_TRUE(w::init_prefill_w1w3_p24d_kernel_attributes(), "P24D shared memory");
    CHECK_CUDA(w::init_prefill_w1w3_pipe_kernel_attributes(kI));
    using namespace ds41::runtime;
    CHECK_CUDA(init_tp2_wave_w2(kI));
    CHECK_CUDA(init_tp2_join_kernels(kI));
    for (const cudaError_t e : { // the bands of banded_w2()
             cudaFuncSetAttribute((rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, false, false, kI>),
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536),
             cudaFuncSetAttribute((rt_prefill_moe_w2_p24a_kernel<true, true, false, false, P24aRawTx, false, true, false, kI>),
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)}) {
        CHECK_CUDA(e);
    }
    CHECK_CUDA(init_tp2_w2_hints());

    if (hint_reps > 0) {
        CHECK_TRUE((tp2_w2_hints_v<true, true, false, kI>), "only width 1152 has a W2 kernel with hints");
        time_hints(hint_reps, rows);
        return 0;
    }
    if (row_reps > 0) {
        time_rows(row_reps, rows);
        return 0;
    }
    if (reps > 0) {
        time_w1w3("tests/w1w3_routes_32k.txt", reps, rows);
        return 0;
    }
    const Slots slots;
    const int short_rows[2] = {std::min(g_max_m, 700), 129};
    Rig rig(slots, g_max_m, 4 * g_max_m);
    int checks = 0;
    unsigned seed = 1100;
    for (const int m : rows) {
        const std::pair<const char*, Tokens> routes[] = {
            {"uniform", sample_weights(m, std::vector<double>(kE, 1.0), ++seed)}, {"zipf 1.2", zipf(m, 1.2, ++seed)},
            {"six + single rows", hot_six(m, 130)}};
        for (const auto& [name, tok] : routes) {
            Chunk c(tok, ++seed);
            if (time) time_one_w2(rig, c, name);
            else checks += one_chunk(rig, c, name);
        }
        if (time) continue;
        std::printf("M=%5d: P43A + P24A equal to the scalar kernels on %zu routings\n", m, std::size(routes));
    }
    if (time) return 0;
    // Two chunks of the largest size, then four that fit in the same tickets.
    const int m0 = w::kP43aMinM;
    Chunk a(zipf(g_max_m, 1.1, ++seed), ++seed), b(zipf(g_max_m, 1.1, ++seed), ++seed);
    checks += several_chunks(rig, {&a, &b});
    time_fences(rig, a);
    // Small chunks: the last one of a prompt, or several short prompts.
    Chunk x(zipf(g_max_m, 1.0, ++seed), ++seed), y(zipf(short_rows[0], 1.1, ++seed), ++seed), z(hot_six(short_rows[1], 40), ++seed);
    checks += several_chunks(rig, {&x, &y, &z});
    if (2 * g_max_m > 4 * m0) {
        Chunk p(zipf(m0, 1.2, ++seed), ++seed), q(zipf(m0 + 1, 0.8, ++seed), ++seed), r(hot_six(m0, 7), ++seed),
              t(sample_weights(m0, std::vector<double>(kE, 1.0), ++seed), ++seed);
        checks += several_chunks(rig, {&p, &q, &r, &t});
    }
    // Four full chunks, the largest sweep of one node, and three with the shortest rest that goes along.
    {
        Chunk c(sample_weights(g_max_m, std::vector<double>(kE, 1.0), ++seed), ++seed), d(zipf(g_max_m, 0.9, ++seed), ++seed);
        Chunk two(zipf(2, 1.0, ++seed), ++seed);
        checks += several_chunks(rig, {&a, &b, &c, &d}, /*joined_only=*/true);
        checks += several_chunks(rig, {&a, &c, &d, &two}, /*joined_only=*/true);
    }
    std::printf("PASS test_tp2_prefill_waves_gpu, width %d: %d comparisons, 0 ULP\n", kI, checks);
    return 0;
}
