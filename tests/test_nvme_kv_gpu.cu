// tests/test_nvme_kv_gpu.cu — NVMe tier with real device pages: spill from one set of pool pages,
// restore into another, compare on the device side, and time it. Single GPU, no model, no network.
// Usage: test_nvme_kv_gpu DIR [tokens=100000] [fragment_percent=0]
#include "ds41_kv_layout.hpp"
#include "ds41_nvme_kv_tier.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace ds41::nvme_kv;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define CU(c) CHECK((c) == cudaSuccess)

__global__ void fill(uint64_t* p, size_t n, uint64_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint64_t h = (i + seed) * 0x9E3779B97F4A7C15ULL;
        p[i] = (h ^ (h >> 31)) * 0xD6E8FEB86659FD93ULL;
    }
}
static double ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

int main(int argc, char** argv) {
    CHECK(argc >= 2);
    const int32_t U = (argc > 2 ? std::atoi(argv[2]) : 100000);
    const int frag = argc > 3 ? std::atoi(argv[3]) : 0;
    constexpr size_t kv_page = 64u * ds41::kKvEntryBytes, idx_page = sizeof(ds41::longctx::PackedIndexPage);
    int need = 0;
    for (int r : ds41::kKvCompressRatios) need += ds41::kv_layout::kv_pages_for_entries(static_cast<size_t>(U / r));
    const int total = 2 * need + 8;
    uint8_t *kv = nullptr, *idx = nullptr;
    CU(cudaMalloc(&kv, total * kv_page));
    CU(cudaMalloc(&idx, total * idx_page));
    fill<<<1024, 256>>>(reinterpret_cast<uint64_t*>(kv), total * kv_page / 8, 1);
    fill<<<1024, 256>>>(reinterpret_cast<uint64_t*>(idx), total * idx_page / 8, 2);
    CU(cudaDeviceSynchronize());
    std::vector<int> ids(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) ids[static_cast<size_t>(i)] = i;
    std::mt19937 rng(7);
    for (int i = total - 1; i > 0; --i) if (static_cast<int>(rng() % 100) < frag) std::swap(ids[static_cast<size_t>(i)], ids[rng() % static_cast<size_t>(i + 1)]);

    std::vector<int32_t> tok(static_cast<size_t>(U)), tok2(tok.size());
    for (auto& t : tok) t = static_cast<int32_t>(rng() % 129000);
    auto chain = token_chain(tok.data(), tok.size());
    std::vector<uint64_t> chain2(chain.size());
    std::vector<uint8_t> snap(5430000), snap2(snap.size());
    for (auto& b : snap) b = static_cast<uint8_t>(rng());
    auto build = [&](std::vector<uint64_t>& c, std::vector<int32_t>& t, std::vector<uint8_t>& s, int first) {
        SegmentList l;
        l.add(c.data(), c.size() * 8, false);
        l.add(t.data(), t.size() * 4, false);
        l.add(s.data(), s.size(), false);
        int at = first;
        for (int r : ds41::kKvCompressRatios) {
            const int n = ds41::kv_layout::kv_pages_for_entries(static_cast<size_t>(U / r));
            for (int i = 0; i < n; ++i) l.add(kv + ids[static_cast<size_t>(at + i)] * kv_page, kv_page, true);
            for (int i = 0; i < n; ++i) l.add(idx + ids[static_cast<size_t>(at + i)] * idx_page, idx_page, true);
            at += n;
        }
        return l;
    };
    const SegmentList src = build(chain, tok, snap, 0), dst = build(chain2, tok2, snap2, need);

    uint8_t* host = nullptr;
    CU(cudaHostAlloc(&host, Reader::kStagingBytes + kBlockBytes, cudaHostAllocDefault));
    cudaStream_t ss, rs;
    cudaEvent_t ev[2];
    CU(cudaStreamCreate(&ss)); CU(cudaStreamCreate(&rs)); CU(cudaEventCreate(&ev[0])); CU(cudaEventCreate(&ev[1]));
    auto store = std::make_shared<Store>();
    StoreConfig sc;
    sc.dir = argv[1];
    sc.file_bytes = kDataOffset + (src.bytes() / kBlockBytes + 4) * kBlockBytes;
    sc.min_free_bytes = 1ULL << 30;
    Digest id{};
    std::string err;
    if (!store->open(sc, id, &err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    TierConfig tc;
    tc.write_mbps = 1e6;
    Writer w;
    Reader r;
    w.start(store, tc, host + Reader::kStagingBytes, [] { (void)cudaSetDevice(0); });
    r.start(store, host, 4);
    SpillJob j;
    RecordMeta m{};
    m.uid = 1; m.len = U; m.payload_bytes = src.bytes(); m.created_unix = static_cast<int64_t>(std::time(nullptr));
    CHECK(store->reserve(m, &j.rec));
    j.slot = 0;
    j.read = [&](uint64_t off, size_t n, uint8_t* d) {
        const bool ok = src.for_range(off, n, [&](uint8_t* p, size_t at, size_t b, bool dev) {
            if (!dev) { std::memcpy(d + at, p, b); return true; }
            return cudaMemcpyAsync(d + at, p, b, cudaMemcpyDeviceToHost, ss) == cudaSuccess;
        });
        return cudaStreamSynchronize(ss) == cudaSuccess && ok;
    };
    auto t = Clock::now();
    w.submit(std::move(j));
    CHECK(w.drain(60000, false));
    const double spill_ms = ms(t);
    Record rec;
    CHECK(store->find(1, &rec));
    double best = 1e9, sum = 0;
    for (int it = 0; it < 5; ++it) {
        t = Clock::now();
        const bool ok = r.read(rec, t + std::chrono::seconds(10),
            [&](int half, uint64_t off, size_t n, const uint8_t* p) {
                return dst.for_range(off, n, [&](uint8_t* d, size_t at, size_t b, bool dev) {
                    if (!dev) { std::memcpy(d, p + at, b); return true; }
                    return cudaMemcpyAsync(d, p + at, b, cudaMemcpyHostToDevice, rs) == cudaSuccess;
                }) && cudaEventRecord(ev[half], rs) == cudaSuccess;
            },
            [&](int half) { return cudaEventSynchronize(ev[half]) == cudaSuccess; }, &err);
        CU(cudaStreamSynchronize(rs));
        CHECK(ok);
        const double x = ms(t);
        best = std::min(best, x); sum += x;
    }
    // Bit-identical: host parts directly, device pages through a readback of both sides.
    CHECK(tok == tok2 && chain == chain2 && snap == snap2);
    std::vector<uint8_t> a(kBlockBytes), b(kBlockBytes);
    for (uint64_t off = 0; off < src.bytes(); off += kBlockBytes) {
        for (int side = 0; side < 2; ++side) {
            CHECK((side ? dst : src).for_range(off, kBlockBytes, [&](uint8_t* p, size_t at, size_t n, bool dev) {
                auto& o = side ? b : a;
                if (!dev) { std::memcpy(o.data() + at, p, n); return true; }
                return cudaMemcpy(o.data() + at, p, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }));
        }
        CHECK(a == b);
    }
    std::printf("tokens=%d frag=%d%% blocks=%u copies=%zu spill_ms=%.1f restore_ms best=%.1f mean=%.1f (%.2f GB/s) bit-identical\n",
                U, frag, rec.m.n_blocks, dst.count(), spill_ms, best, sum / 5, src.bytes() / (sum / 5) / 1e6);
    (void)w.stop(); (void)r.stop();
    store->close();
    (void)::unlink(Store::file_path(sc.dir, 0).c_str());
    return 0;
}
