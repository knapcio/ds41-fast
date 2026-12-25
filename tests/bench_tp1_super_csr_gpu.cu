// tests/bench_tp1_super_csr_gpu.cu - one CSR over the rows of four 16K chunks against one pass per chunk, width 2304.
// Usage: bench_tp1_super_csr_gpu <routing file> [cold experts per wave] [chunks] [least rows of a copied expert]. A line of the file: name, 384 residency digits,
// 384 pair counts. The counts are the drawing weights of the routing.
// With "reads" instead of a file: cold experts only, all with the same number of rows, in every kind of memory.
#ifndef DS41_FIXTURE_INTER
#define DS41_FIXTURE_INTER 2304
#endif
#include "w1w3_gpu_fixture.cuh"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"

#include <fstream>
#include <memory>
#include <sstream>
#include <sys/mman.h>

namespace ds41::runtime {
#include "ds41_tp2_prefill_tma.cuh"
}

namespace {
namespace tma = ds41::tp2_prefill_tma;
constexpr auto kRaw = ds41::tp::make_offload_blob_offsets(kI);
constexpr size_t kSlot = kRaw.slot_bytes, kPacked = ds41::tp2::compact_slot_layout(kI).stride_bytes;
constexpr int kSlots = 96, kSms = 48, kChunk = 16384, kPairCap = 98304;
int g_chunks = 4, g_copy_rows = 1; // an expert with fewer rows in all chunks is not copied

int slot_of(int e) { return (e * 37 + e / kSlots) % kSlots; }

// The memory of the cold banks: cuMemCreate(HOST_NUMA), as Tp2HostNumaSlab has it.
uint8_t* host_numa(size_t bytes) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    size_t gran = 0;
    CHECK_TRUE(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS, "granularity");
    bytes = (bytes + gran - 1) / gran * gran;
    CUdeviceptr p = 0;
    CUmemGenericAllocationHandle h = 0;
    CUmemAccessDesc access[2]{};
    access[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
    access[0].flags = access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult r1 = cuMemAddressReserve(&p, bytes, gran, 0, 0), r2 = cuMemCreate(&h, bytes, &prop, 0);
    const CUresult r3 = cuMemMap(p, bytes, 0, h, 0), r4 = cuMemSetAccess(p, bytes, access, 2);
    if (r1 || r2 || r3 || r4) std::printf("reserve %d create %d map %d access %d, %zu bytes, granularity %zu\n", r1, r2, r3, r4, bytes, gran);
    CHECK_TRUE(!r1 && !r2 && !r3 && !r4, "HOST_NUMA slab");
    return reinterpret_cast<uint8_t*>(p);
}
struct ColdMem {
    size_t   n = size_t(kSlots) * kSlot;
    uint8_t* p = host_numa(n);
};
// Ordinary memory in huge pages. The GPU keeps it in its L2 cache, as device memory.
struct PagedMem {
    size_t   n = size_t(kSlots) * kSlot;
    uint8_t* p = nullptr;
    PagedMem() {
        constexpr size_t huge = size_t(2) << 20;
        void* at = mmap(nullptr, n + huge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK_TRUE(at != MAP_FAILED, "mmap");
        p = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(at) + huge - 1) / huge * huge);
        madvise(p, n, MADV_HUGEPAGE);
        std::memset(p, 0, n);
    }
};
constexpr int kStage = 48;

struct Slots {
    ColdMem mem;
    PagedMem paged;
    Buf<uint8_t> packed{kSlots * kPacked}, stage{kStage * kSlot}, hot{kSlots * kSlot};
    tma::SlotIndex index;
    std::vector<tma::TensorMapBytes> maps;
    Slots() {
        pattern<<<768, 256>>>(mem.p, mem.n, 77, 255);
        std::mt19937 rng(78);
        std::vector<uint8_t> s(size_t(kH) * kI / 32);
        for (int i = 0; i < kSlots; ++i) {
            for (const size_t off : {size_t(kRaw.off_s1), size_t(kRaw.off_s3), size_t(kRaw.off_s2)}) {
                const size_t blocks = off == kRaw.off_s2 ? kI / 32 : kH / 32;
                for (size_t at = 0; at < s.size(); at += blocks) {
                    const bool wide = rng() % 100 == 0;
                    const unsigned base = 112 + (wide ? 0 : rng() % 9), span = wide ? 12 : 4;
                    for (size_t k = 0; k < blocks; ++k) s[at + k] = uint8_t(base + rng() % span);
                }
                CHECK_CUDA(cudaMemcpy(mem.p + i * kSlot + off, s.data(), s.size(), cudaMemcpyHostToDevice));
            }
        }
        std::vector<uint8_t> blob(kSlot);
        for (int i = 0; i < kSlots; ++i) {
            CHECK_CUDA(cudaMemcpy(blob.data(), mem.p + i * kSlot, kSlot, cudaMemcpyDeviceToHost));
            CHECK_TRUE(ds41::tp2::write_resident_slot(ds41::tp2::make_slot_ref(packed.p + i * kPacked, true), blob.data(), blob.size(),
                [](uint8_t* dst, const uint8_t* src, size_t n) { return cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice) == cudaSuccess; }), "compact slot");
        }
        CHECK_CUDA(cudaMemcpy(hot.p, mem.p, mem.n, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(paged.p, mem.p, mem.n, cudaMemcpyDeviceToDevice));
        index.clear(kRaw);
        CHECK_TRUE(index.add_slab(stage.p, kStage) && index.add_slab(hot.p, kSlots) && index.add_slab(mem.p, kSlots) && index.add_slab(paged.p, kSlots) && index.add_slab(packed.p, kSlots, true), "slabs");
        maps.resize(2 * size_t(index.size()));
        CHECK_TRUE(index.for_each([&](int32_t i, const uint8_t* slot) {
            for (int k = 0; k < 2; ++k) {
                CUtensorMap m{};
                if (!ds41::prefill_moe_tma::encode_tma_2d_u8_raw(m, slot + (k ? kRaw.off_w3 : kRaw.off_w1), kH / 2, kI,
                        kH / 2, 64u, tma::kW1w3Rows, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
                std::memcpy(maps[size_t(2 * i + k)].bytes, &m, sizeof(m));
            }
            return true;
        }), "tensor maps");
    }
    // The slot of a cold expert: in the bank, in a stage slot, in huge pages, or in device memory all the time.
    enum Where { kBank, kStaged, kPaged, kDevice };
    const uint8_t* cold(int e, Where w, int i) const {
        return w == kStaged ? stage.p + size_t(i) * kSlot : (w == kBank ? mem.p : w == kPaged ? paged.p : hot.p) + size_t(slot_of(e)) * kSlot;
    }
    const uint8_t* ref(int e, bool compact) const {
        const size_t i = size_t(slot_of(e));
        return compact ? ds41::tp2::make_slot_ref(packed.p + i * kPacked, true) : mem.p + i * kSlot;
    }
};

struct Launch {
    ds41::runtime::Tp2WaveLaunch l;
    std::vector<std::shared_ptr<void>> keep;
    std::vector<std::pair<uint8_t*, const uint8_t*>> copies; // before it
};
template <class T> const T* dev(Launch& k, const std::vector<T>& v) {
    auto b = std::make_shared<Buf<T>>(std::max<size_t>(1, v.size()));
    if (!v.empty()) b->put(v.data());
    const T* p = b->p;
    k.keep.push_back(b);
    return p;
}

struct Bench {
    const Slots& slots;
    int M;
    Buf<uint8_t> x, xs, inter, inter_sc;
    Buf<float> out, band;
    Buf<uint32_t> ticket, ctr{4}, used{2};
    Buf<w::P24dWorkItem> items{size_t(kCap)};
    Buf<int32_t> jobs{1};
    explicit Bench(const Slots& s, int rows)
        : slots(s), M(rows), x(size_t(rows) * kH), xs(size_t(rows) * kKb), inter(size_t(kPairCap) * kI), inter_sc(size_t(kPairCap) * kKBlks),
          out(size_t(rows) * kH), band(size_t(kChunk) * 1024), ticket(size_t(rows) * tma::kW2Bands) {
        pattern<<<768, 256>>>(x.p, x.n, 5, 0xbf);
        std::mt19937 rng(6);
        std::vector<uint8_t> sc(xs.n);
        for (auto& v : sc) v = uint8_t(118 + rng() % 8);
        xs.put(sc.data());
        ticket.fill(0);
    }

    // One launch: experts [lo, lo + count) of a CSR whose row 0 is row `first` of all rows.
    void add(std::vector<Launch>& to, const Csr& c, const float* rw, int first, int lo, int count, const tma::WaveTable* table) {
        Launch k{};
        std::vector<int32_t> ei, moff;
        for (int i = 0; i < count; ++i)
            for (int j = 0, n = c.h_offs[size_t(lo + i + 1)] - c.h_offs[size_t(lo + i)]; j < n; j += tma::kTileRows) { ei.push_back(i); moff.push_back(j); }
        const size_t p0 = size_t(c.h_offs[size_t(lo)]);
        auto& l = k.l;
        l.act_fp8 = x.p + size_t(first) * kH; l.act_scale = xs.p + size_t(first) * kKb;
        l.out = out.p + size_t(first) * kH; l.shared = l.out; l.M = c.m; l.inter = kI;
        l.expert_rows = c.rows; l.pair_rw = rw; l.pair_slot = c.slot;
        l.expert_offs = c.offs + lo; l.active_exp = c.act + lo; l.num_active = dev(k, std::vector<int32_t>{count}); l.experts = count;
        l.pairs = c.h_offs[size_t(lo + count)] - c.h_offs[size_t(lo)];
        CHECK_TRUE(l.pairs <= kPairCap && ei.size() <= size_t(tma::kTileCap), "too many pairs");
        l.only = false; l.table = table;
        l.tile_ei = dev(k, ei); l.tile_moff = dev(k, moff); l.num_tiles = dev(k, std::vector<int32_t>{int32_t(ei.size())});
        l.work_items = items.p; l.num_work = jobs.p; l.work_cap = kCap;
        l.inter_fp8 = inter.p - p0 * kI; l.inter_scale = inter_sc.p - p0 * kKBlks; l.band = band.p;
        l.ticket = ticket.p + size_t(first) * tma::kW2Bands; l.w2_ctr = ctr.p; l.sm_count = kSms; l.one_fence = true;
        to.push_back(std::move(k));
    }

    void w13(const ds41::runtime::Tp2WaveLaunch& l) {
        const uint8_t none[128]{};
        w::launch_prefill_moe_w1w3_p24d(l.act_fp8, l.act_scale, l.expert_rows, l.pair_rw, l.expert_offs, l.active_exp, l.num_active,
            l.work_items, l.num_work, l.work_cap, std::min(l.M, 32768), l.table->w1, l.table->s1, nullptr, l.table->w3, l.table->s3, nullptr,
            none, none, false, l.inter_fp8, l.inter_scale, kH, kI, nullptr, nullptr, 0, 0, -2, false, false, -1, false, true,
            tma::w1w3_blocks(l.pairs, l.experts, kI));
    }
    double run(std::vector<Launch>& v, int what) {
        cudaEvent_t a, b;
        CHECK_CUDA(cudaEventCreate(&a)); CHECK_CUDA(cudaEventCreate(&b));
        CHECK_CUDA(cudaEventRecord(a));
        for (auto& k : v) {
            for (auto& [to, from] : k.copies) CHECK_CUDA(ds41::tp2_split_moe::launch_tp2_fill_resident_slot(to, from, kSlot, used.p, used.p + 1, kSms, nullptr));
            if (what & 1) w13(k.l);
            if (what & 2) {
                CHECK_CUDA(cudaMemsetAsync(ctr.p, 0, ctr.bytes()));
                ds41::runtime::launch_tp2_wave_w2<true, false, true, kI>(k.l, k.l.out, tma::kW2Bands, nullptr);
            }
        }
        CHECK_CUDA(cudaEventRecord(b)); CHECK_CUDA(cudaEventSynchronize(b)); CHECK_CUDA(cudaGetLastError());
        float ms = 0; CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
        cudaEventDestroy(a); cudaEventDestroy(b);
        return ms;
    }
    std::vector<float> bits(std::vector<Launch>& v) {
        std::vector<float> f(out.n);
        for (size_t i = 0; i < f.size(); ++i) f[i] = (int((i * 2654435761u) >> 12 & 2047) - 1000) * 0.0137f;
        out.put(f.data());
        ticket.fill(0);
        run(v, 3);
        CHECK_CUDA(cudaDeviceSynchronize());
        const auto left = ticket.get();
        CHECK_TRUE(std::all_of(left.begin(), left.end(), [](uint32_t t) { return t == 0u; }), "tickets left behind");
        return out.get();
    }
};

// The routing weight of every pair in the order of the CSR, the same for a row in both forms.
std::vector<float> pair_weights(const Csr& c, const std::vector<int32_t>& act, int first) {
    std::vector<float> f(c.h_rows.size());
    for (size_t i = 0; i + 1 < c.h_offs.size(); ++i)
        for (int j = c.h_offs[i]; j < c.h_offs[i + 1]; ++j)
            f[size_t(j)] = float(1 + (uint32_t((c.h_rows[size_t(j)] + first) * 384 + act[i]) * 2654435761u >> 20)) / 4096.f;
    return f;
}


void routing(Bench& b, const std::string& name, const std::array<bool, kE>& resident, const std::vector<double>& weights, int bank, bool check) {
    const int N = g_chunks, M = N * kChunk;
    const Tokens tok = sample_weights(M, weights, 99);
    const Csr all(tok);
    std::vector<std::unique_ptr<Csr>> part;
    for (int s = 0; s < N; ++s) part.push_back(std::make_unique<Csr>(Tokens(tok.begin() + s * kChunk, tok.begin() + (s + 1) * kChunk)));
    // Waves of `bank` cold experts, as the planner cuts them.
    std::vector<std::pair<int, int>> waves;
    for (int lo = 0, n = 0, e = 0; e <= kE; ++e) {
        if (e == kE) { waves.push_back({lo, kE}); break; }
        if (!resident[size_t(e)] && n++ == bank) { waves.push_back({lo, e}); lo = e; n = 1; }
    }
    const auto slice = [](const Csr& c, const std::vector<int32_t>& act, int lo, int hi) {
        const int a = int(std::lower_bound(act.begin(), act.end(), lo) - act.begin()), z = int(std::lower_bound(act.begin(), act.end(), hi) - act.begin());
        (void)c; return std::pair<int, int>{a, z - a};
    };
    const auto active = [](const Csr& c) { std::vector<int32_t> a(size_t(c.active)); CHECK_CUDA(cudaMemcpy(a.data(), c.act, a.size() * 4, cudaMemcpyDeviceToHost)); return a; };
    const auto act_all = active(all);
    std::vector<std::vector<int32_t>> act;
    for (auto& p : part) act.push_back(active(*p));
    const auto w_all = pair_weights(all, act_all, 0);
    Buf<float> rw_all(w_all.size());
    rw_all.put(w_all.data());
    std::vector<std::unique_ptr<Buf<float>>> rw;
    for (int s = 0; s < N; ++s) {
        const auto f = pair_weights(*part[size_t(s)], act[size_t(s)], s * kChunk);
        rw.push_back(std::make_unique<Buf<float>>(f.size()));
        rw.back()->put(f.data());
    }
    using W = Slots::Where;
    std::vector<std::unique_ptr<Buf<tma::WaveTable>>> tables;
    auto host = std::make_unique<tma::WaveTable>();
    const auto build = [&](bool merged, W where) {
        std::vector<Launch> to;
        for (const auto& [lo, hi] : waves) {
            std::array<const uint8_t*, kE> bases{};
            std::vector<std::pair<uint8_t*, const uint8_t*>> copies;
            int cold = 0;
            for (int e = lo; e < hi; ++e) {
                if (resident[size_t(e)]) { bases[size_t(e)] = b.slots.ref(e, true); continue; }
                const auto it = std::lower_bound(act_all.begin(), act_all.end(), e);
                const auto i  = size_t(it - act_all.begin());
                const int  n  = it != act_all.end() && *it == e ? all.h_offs[i + 1] - all.h_offs[i] : 0;
                const W from  = where == W::kStaged && n < g_copy_rows ? W::kBank : where;
                bases[size_t(e)] = b.slots.cold(e, from, cold++);
                if (from == W::kStaged) copies.push_back({const_cast<uint8_t*>(bases[size_t(e)]), b.slots.cold(e, W::kBank, 0)});
            }
            CHECK_TRUE(cold <= kStage, "stage slots");
            CHECK_TRUE(tma::fill_wave_table(bases.data(), b.slots.index, b.slots.maps, *host), "wave table");
            tables.push_back(std::make_unique<Buf<tma::WaveTable>>(1));
            tables.back()->put(host.get());
            const size_t at = to.size();
            for (int s = 0; !merged && s < N; ++s) {
                const auto [a, n] = slice(*part[size_t(s)], act[size_t(s)], lo, hi);
                if (n) b.add(to, *part[size_t(s)], rw[size_t(s)]->p, s * kChunk, a, n, tables.back()->p);
            }
            auto [a, n] = slice(all, act_all, lo, hi);
            for (const int end = a + n; merged && a < end;) { // at most kPairCap pairs per launch
                int z = a + 1;
                while (z < end && all.h_offs[size_t(z + 1)] - all.h_offs[size_t(a)] <= kPairCap) ++z;
                b.add(to, all, rw_all.p, 0, a, z - a, tables.back()->p);
                a = z;
            }
            if (to.size() > at) to[at].copies = std::move(copies);
        }
        return to;
    };
    constexpr int kArms = 8;
    std::vector<Launch> arms[kArms] = {build(false, W::kBank), build(true, W::kBank), build(false, W::kStaged), build(true, W::kStaged), build(false, W::kPaged), build(true, W::kPaged), build(false, W::kDevice), build(true, W::kDevice)};
    auto &A = arms[0], &B = arms[1];
    if (check) {
        const auto want = b.bits(A);
        for (int i : {1, 2, 3, 4, 5}) CHECK_TRUE(b.bits(arms[i]) == want, "the output changes");
    }
    int small = 0, tiles_a = 0, tiles_b = 0;
    for (int i = 0; i < all.active; ++i) { const int r = all.h_offs[size_t(i + 1)] - all.h_offs[size_t(i)]; tiles_b += (r + 95) / 96; }
    for (auto& p : part) for (int i = 0; i < p->active; ++i) { const int r = p->h_offs[size_t(i + 1)] - p->h_offs[size_t(i)]; tiles_a += (r + 95) / 96; small += r <= 96; }
    std::printf("%-14s bank %2d waves %2zu launches %3zu -> %3zu, experts %d, per chunk %.0f, <=96 rows %.0f, tiles %d -> %d%s\n", name.c_str(), bank, waves.size(),
                A.size(), B.size(), all.active, double(std::accumulate(act.begin(), act.end(), size_t(0), [](size_t s, auto& a) { return s + a.size(); })) / N, double(small) / N,
                tiles_a, tiles_b, check ? ", same bits" : "");
    const char* names[] = {"", "W1/W3", "W2", "both"};
    for (int what : {1, 2, 3}) {
        std::vector<double> t[kArms];
        for (int i = 0; i < 6; ++i)
            for (auto& v : t) { const double ms = b.run(arms[&v - t], what); if (i) v.push_back(ms); }
        std::printf("    %-6s", names[what]);
        for (int k = 0; k < kArms; ++k) std::printf("%s %7.1f %7.1f", k == 0 ? "bank:" : k == 2 ? " | copied first:" : k == 4 ? " | huge pages:" : k == 6 ? " | device:" : "", median(t[k]), median(t[k + 1])), ++k;
        std::printf("   (ms, per chunk and merged)\n");
    }
}
// `experts` cold experts with exactly `rows` rows each, in waves of 24.
void same_rows(Bench& b, int experts, int rows) {
    Tokens tok(size_t(experts * rows / 6));
    for (size_t t = 0; t < tok.size(); ++t) for (int k = 0; k < 6; ++k) tok[t][size_t(k)] = (int(t) * 6 + k) % experts;
    for (auto& r : tok) std::sort(r.begin(), r.end());
    const Csr c(tok);
    CHECK_TRUE(c.active == experts && c.h_offs[1] == rows, "routing");
    std::vector<int32_t> act(static_cast<size_t>(experts));
    std::iota(act.begin(), act.end(), 0);
    const auto w = pair_weights(c, act, 0);
    Buf<float> rw(w.size());
    rw.put(w.data());
    using W = Slots::Where;
    std::vector<std::unique_ptr<Buf<tma::WaveTable>>> tables;
    std::vector<Launch> arms[4];
    auto host = std::make_unique<tma::WaveTable>();
    for (const W where : {W::kBank, W::kPaged, W::kDevice, W::kStaged}) {
        auto& to = arms[where == W::kBank ? 0 : where == W::kPaged ? 1 : where == W::kDevice ? 2 : 3];
        for (int lo = 0; lo < experts; lo += 24) {
            const int n = std::min(24, experts - lo);
            std::array<const uint8_t*, kE> bases{};
            for (int i = 0; i < n; ++i) bases[size_t(lo + i)] = b.slots.cold(lo + i, where, i);
            CHECK_TRUE(tma::fill_wave_table(bases.data(), b.slots.index, b.slots.maps, *host), "wave table");
            tables.push_back(std::make_unique<Buf<tma::WaveTable>>(1));
            tables.back()->put(host.get());
            b.add(to, c, rw.p, 0, lo, n, tables.back()->p);
            for (int i = 0; where == W::kStaged && i < n; ++i) to.back().copies.push_back({const_cast<uint8_t*>(bases[size_t(lo + i)]), b.slots.cold(lo + i, W::kBank, 0)});
        }
    }
    const auto want = b.bits(arms[0]);
    for (int i : {1, 2, 3}) CHECK_TRUE(b.bits(arms[i]) == want, "the output changes");
    std::printf("%4d rows, %2d tiles of W1/W3 and %2d of W2:", rows, (rows + 95) / 96, (rows + 127) / 128);
    for (int what : {1, 2, 3}) {
        std::vector<double> t[4];
        for (int i = 0; i < 10; ++i) for (auto& v : t) { const double ms = b.run(arms[&v - t], what); if (i) v.push_back(ms / experts * 1000); }
        std::printf(" | %s pinned %5.0f huge pages %5.0f device %5.0f", what == 1 ? "W1/W3" : what == 2 ? "W2" : "both", median(t[0]), median(t[1]), median(t[2]));
        if (what == 3) std::printf(" copied %5.0f (%+5.1f %%)", median(t[3]), (median(t[3]) / median(t[0]) - 1) * 100);
    }
    std::printf("   us per expert\n");
}
} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    CHECK_TRUE(argc > 1, "routing file");
    if (argc > 3) g_chunks = std::atoi(argv[3]);
    if (argc > 4) g_copy_rows = std::atoi(argv[4]);
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_TRUE(w::init_prefill_w1w3_p24d_kernel_attributes(), "P24D shared memory");
    CHECK_CUDA(ds41::runtime::init_tp2_wave_w2(kI));
    CHECK_CUDA(ds41::runtime::init_tp2_join_kernels(kI));
    const Slots slots;
    Bench b(slots, g_chunks * kChunk);
    if (std::string(argv[1]) == "reads") {
        for (const int rows : {8, 32, 64, 96, 128, 192, 256, 288, 384, 576, 768, 1024}) same_rows(b, 96, rows);
        return 0;
    }
    std::ifstream in(argv[1]);
    bool first = true;
    for (std::string line; std::getline(in, line);) {
        std::istringstream s(line);
        std::string name, res;
        s >> name >> res;
        std::array<bool, kE> resident{};
        std::vector<double> p(kE);
        for (int e = 0; e < kE; ++e) { double v; s >> v; p[size_t(e)] = std::max(v, 1e-9); resident[size_t(e)] = res[size_t(e)] == '1'; }
        std::istringstream banks(argc > 2 ? argv[2] : "24");
        for (std::string k; std::getline(banks, k, ',');) { routing(b, name, resident, p, std::atoi(k.c_str()), first); first = false; }
    }
}
