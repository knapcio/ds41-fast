// tests/test_tp3_sharded_reads_gpu.cu — reads that the ranks compute in row shards, on one GB10
// (no NIC, no model pack). Part of make test-tp3-width-gpu.
//
// Three ranks have uneven shards: 448/416/416 rows of wq_a, 192/160/160 of wkv, 1728/1696/1696 of
// main_proj and 8544/8544/8512 of the Engram wkv. Each publishes the widest shard and leaves the end of
// its payload unused. The shards of all ranks run one after the other into the layout of the all-gather.
// The result must have the bits of the same projection on one rank, for three ranks and for four:
//   1. wq_a + wkv of a target layer (MXFP8) and of the drafter (MXFP4), every load path, with and
//      without PDL. Unused elements are NaN before and must be NaN after.
//   2. The q/kv norms from the gather buffer, and from the ring slots as each of the ranks.
//   3. The Direct-MR sink, which must publish the same element count on every rank.
//   4. main_proj (MXFP4), and the unpack of main_proj and Engram wkv, 16-byte aligned or not. A payload
//      packed without the unused ends must not pass.
#include "ds41_decode_fused.cuh"
#include "ds41_dspark_diet_cuda.cuh"
#include "ds41_sharded_reads.cuh"
#include "ds41_wormhole_roce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {
using namespace ds41;
using decode_fused::DenseLoad;
using BF = __nv_bfloat16;
using Words = std::vector<uint16_t>;
constexpr int H = kHiddenSize, Q = kQLoraRank, D = kHeadDim, Mmax = 128;
constexpr int TapDim = 3 * H, EngramWkv = tp::kEngramWkvRows;
constexpr uint16_t Unused = 0xffff; // NaN, which no projection of finite inputs returns

struct Case { const char* what; int world, m, variant; };
void require(bool ok, const Case& c, const char* why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s: %s (world=%d M=%d variant=%d)\n", c.what, why, c.world, c.m, c.variant);
    std::exit(1);
}

struct Arena {
    std::vector<void*> all;
    template<class T> T* alloc(size_t n) {
        void* p{};
        GPU(cudaMalloc(&p, n * sizeof(T)));
        all.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (void* p : all) cudaFree(p); }
};

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

// kind 0: any byte (FP4 pairs). 1: finite E4M3. 2: UE8M0 near one.
__global__ void fill(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 0 ? uint8_t(x >> 9) : kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127)) : uint8_t(119 + x % 9);
    }
}

struct Fixture {
    Arena mem;
    cudaStream_t stream{};
    uint8_t* bytes(size_t n, uint32_t seed, int kind) {
        uint8_t* p = mem.alloc<uint8_t>(n);
        fill<<<2048, 256>>>(p, n, seed, kind);
        GPU(cudaGetLastError());
        return p;
    }
    dspark_diet_p20a::DsparkMxfp4WeightView fp4(int rows, int cols, uint32_t seed) {
        return {bytes(size_t(rows) * cols / 2, seed, 0), bytes(size_t(rows) * cols / 32, seed + 1, 2), rows, cols};
    }

    uint8_t* a = bytes(size_t(Mmax) * TapDim, 41, 1);
    uint8_t* sa = bytes(size_t(Mmax) * TapDim / 32, 53, 2);
    uint8_t* q8 = bytes(size_t(Q) * H, 17, 1);
    uint8_t* sq8 = bytes(size_t(Q) * H / 1024, 29, 2);
    uint8_t* kv8 = bytes(size_t(D) * H, 19, 1);
    uint8_t* skv8 = bytes(size_t(D) * H / 1024, 31, 2);
    dspark_diet_p20a::DsparkMxfp4WeightView q4 = fp4(Q, H, 61), kv4 = fp4(D, H, 71), main4 = fp4(H, TapDim, 81);

    BF* whole = mem.alloc<BF>(size_t(Mmax) * (Q + D));
    BF* ag = mem.alloc<BF>(size_t(Mmax) * (EngramWkv + 4 * 32));
    BF* out = mem.alloc<BF>(size_t(Mmax) * EngramWkv + 8);
    BF* qr = mem.alloc<BF>(size_t(Mmax) * Q);
    BF* kv = mem.alloc<BF>(size_t(Mmax) * D);
    BF* spare = mem.alloc<BF>(size_t(Mmax) * (Q + D));
    uint8_t* qa = mem.alloc<uint8_t>(size_t(Mmax) * Q);
    uint8_t* qs = mem.alloc<uint8_t>(size_t(Mmax) * Q / 32);
    comm::GpuRingDevState* rds = mem.alloc<comm::GpuRingDevState>(1);
    comm::GpuDirectRingControl* ctrl = mem.alloc<comm::GpuDirectRingControl>(1);
    wormhole::WormholeSharedWaveSync* wave = mem.alloc<wormhole::WormholeSharedWaveSync>(1);
    BF *qw{}, *kw{};
    int32_t* pos{};
    float* freq{};

    Fixture() {
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::vector<BF> q(Q), k(D);
        for (int j = 0; j < Q; ++j) q[j] = __float2bfloat16((j % 97 - 43) / 32.f);
        for (int j = 0; j < D; ++j) k[j] = __float2bfloat16((j % 89 - 40) / 32.f);
        std::vector<int32_t> p(Mmax);
        std::vector<float> f(32);
        for (int m = 0; m < Mmax; ++m) p[m] = 16384 + 7 * m;
        for (int j = 0; j < 32; ++j) f[j] = std::pow(10000.f, -2.f * j / 64.f);
        qw = mem.upload(q);
        kw = mem.upload(k);
        pos = mem.upload(p);
        freq = mem.upload(f);
        GPU(cudaDeviceSynchronize());
    }
    ~Fixture() { cudaStreamDestroy(stream); }

    template<class T> Words host(const T* p, size_t n) {
        Words w((n * sizeof(T) + 1) / 2);
        GPU(cudaStreamSynchronize(stream));
        GPU(cudaMemcpy(w.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return w;
    }
    void wipe(void* p, size_t bytes) { GPU(cudaMemsetAsync(p, 0xff, bytes, stream)); }

    // The rows of one rank, or all of them. fp4: the weights of the drafter.
    void project(bool fp4, BF* dst, int m, sharded::RowShard q, sharded::RowShard k, int pdl, DenseLoad load,
                 decode_fused::QkvDirectMrSink sink = {}) {
        if (fp4) {
            dspark_diet_p20a::cuda::launch_fused_qkv_shard_mxfp4_p20a(
                a, sa, q4, kv4, dst, m, q.rows, k.rows, H, q.first, k.first, stream, sink);
            GPU(cudaGetLastError());
        } else {
            GPU(decode_fused::launch_fused_qkv_shard_mxfp8_p12(a, sa, q8, sq8, kv8, skv8, dst, m, q.rows, k.rows, H,
                                                               q.first, k.first, stream, pdl, sink, load));
        }
    }
    void norms(const BF* gathered, const comm::GpuRingDevState* ring, int world, int m, int pdl, DenseLoad load) {
        wipe(qr, size_t(m) * Q * 2); wipe(kv, size_t(m) * D * 2);
        wipe(qa, size_t(m) * Q); wipe(qs, size_t(m) * Q / 32);
        GPU(decode_fused::launch_fused_qkv_post_norms_p12(gathered, qr, kv, qw, pack::DTYPE_BF16, kw, pack::DTYPE_BF16,
            pos, freq, qa, qs, m, kRmsNormEps, stream, pdl, nullptr, ring, load, m32_fast::mask(), world));
    }
    Words normed(int m) {
        Words all;
        for (const auto& w : {host(qr, size_t(m) * Q), host(kv, size_t(m) * D), host(qa, size_t(m) * Q),
                              host(qs, size_t(m) * Q / 32)})
            all.insert(all.end(), w.begin(), w.end());
        return all;
    }
};

// The unused end of each payload, `used(rank)` elements into its `payload`.
template<class Used>
bool ends_unused(const Words& ag, int world, size_t payload, Used used) {
    for (int r = 0; r < world; ++r)
        for (size_t i = used(r); i < payload; ++i) if (ag[r * payload + i] != Unused) return false;
    return true;
}

void check_qkv(Fixture& f, bool fp4) {
    for (int m : {1, 2, 5, 8, 9, 16, 17, 32, 33, 64, 65, 96, 128}) {
        for (int variant = 0; variant < (fp4 ? 1 : 6); ++variant) { // the FP4 kernel has one load path and no PDL
            const int pdl = variant & 1;
            const auto load = static_cast<DenseLoad>(variant / 2);
            f.wipe(f.whole, size_t(m) * (Q + D) * 2);
            f.project(fp4, f.whole, m, {0, Q, Q}, {0, D, D}, pdl, load);
            const Words want_q = f.host(f.whole, size_t(m) * Q), want_kv = f.host(f.whole + size_t(m) * Q, size_t(m) * D);
            Words want_norms;
            for (int world : {4, 3}) {
                const Case c{fp4 ? "drafter QKV" : "QKV", world, m, variant};
                require(std::count(want_q.begin(), want_q.end(), Unused) == 0 &&
                        std::count(want_kv.begin(), want_kv.end(), Unused) == 0, c, "NaN in the reference");
                const size_t payload = size_t(m) * sharded::qkv_shard(0, world).slot();
                auto used = [&](int r) {
                    const auto s = sharded::qkv_shard(r, world);
                    return size_t(m) * (s.q.rows + s.kv.rows);
                };
                f.wipe(f.ag, world * payload * 2);
                for (int r = 0; r < world; ++r) {
                    const auto s = sharded::qkv_shard(r, world);
                    f.project(fp4, f.ag + r * payload, m, s.q, s.kv, pdl, load);
                }
                f.wipe(f.qr, size_t(m) * Q * 2);
                f.wipe(f.kv, size_t(m) * D * 2);
                GPU(sharded::launch_unpack_qkv_shards_bf16(f.ag, f.qr, f.kv, m, Q, D, world, f.stream));
                const Words gathered = f.host(f.ag, world * payload);
                require(f.host(f.qr, want_q.size()) == want_q, c, "wq_a differs from one rank");
                require(f.host(f.kv, want_kv.size()) == want_kv, c, "wkv differs from one rank");
                require(ends_unused(gathered, world, payload, used), c, "a shard wrote past its rows");

                f.norms(f.ag, nullptr, world, m, pdl, load);
                const Words got = f.normed(m);
                if (world == 4) want_norms = got;
                require(got == want_norms, c, "norms of the gather buffer differ from four ranks");

                // The same step as each rank with Direct-MR: its shard goes to the send slot, the peers' are
                // in the receive slots.
                for (int self = 0; self < world; ++self) {
                    comm::GpuRingDevState st{};
                    comm::GpuDirectRingControl ct{};
                    st.self_rank = self;
                    st.direct_mr_enabled = ct.direct_mr_enabled = 1;
                    st.direct_mr_credit_seq = 1;
                    const auto slot = comm::ring_slot_index(1);
                    auto packet = [&](int r) { return reinterpret_cast<uint8_t*>(f.ag + r * payload); };
                    st.tx_buf[slot] = packet(self);
                    for (int j = 0; j + 1 < world; ++j) st.rx_buf[slot][j] = packet(comm::ring_peer_rank(self, j, world));
                    GPU(cudaMemcpy(f.rds, &st, sizeof(st), cudaMemcpyHostToDevice));
                    GPU(cudaMemcpy(f.ctrl, &ct, sizeof(ct), cudaMemcpyHostToDevice));
                    GPU(cudaMemset(f.wave, 0, sizeof(*f.wave)));
                    GPU(cudaDeviceSynchronize());
                    f.wipe(packet(self), payload * 2);
                    decode_fused::QkvDirectMrSink sink{f.ctrl, f.rds, f.wave, comm::kRingFlagDefault};
                    if (world != 4) sink.elem_count_override = payload;
                    const auto s = sharded::qkv_shard(self, world);
                    f.project(fp4, f.spare, m, s.q, s.kv, pdl, load, sink);
                    f.norms(nullptr, f.rds, world, m, pdl, load);
                    require(f.normed(m) == want_norms, c, "norms of the ring slots differ");
                    require(f.host(f.ag, world * payload) == gathered, c, "the send slot differs from the gather buffer");
                    GPU(cudaMemcpy(&st, f.rds, sizeof(st), cudaMemcpyDeviceToHost));
                    GPU(cudaMemcpy(&ct, f.ctrl, sizeof(ct), cudaMemcpyDeviceToHost));
                    require(st.gpu_seq_counter == 1 && !st.fault_cached && !ct.fault &&
                            ct.slots[slot].gpu_ready_seq == 1, c, "Direct-MR publication");
                    require(ct.slots[slot].elem_count == payload, c, "the ranks publish different element counts");
                }
            }
        }
    }
    std::printf("PASS %s: shards, norms and Direct-MR of 3 and 4 ranks match one rank, M=1..128\n",
                fp4 ? "drafter QKV (MXFP4)" : "QKV (MXFP8)");
}

void check_main_proj(Fixture& f) {
    for (int m : {1, 4, 8, 16, 17, 64, 128}) {
        auto run = [&](BF* dst, sharded::RowShard s) {
            dspark_diet_p20a::cuda::launch_linear_mxfp4_bf16_p20a(f.a, f.sa, f.main4, dst, m, s.rows, TapDim, s.first, 0,
                                                                  f.stream);
            GPU(cudaGetLastError());
        };
        f.wipe(f.out, size_t(m) * H * 2);
        run(f.out, {0, H, H});
        const Words want = f.host(f.out, size_t(m) * H);
        for (int world : {3, 4}) {
            const Case c{"main_proj", world, m, 0};
            require(std::count(want.begin(), want.end(), Unused) == 0, c, "NaN in the reference");
            const size_t payload = size_t(m) * sharded::row_shard(H, 0, world).slot;
            f.wipe(f.ag, world * payload * 2);
            for (int r = 0; r < world; ++r) run(f.ag + r * payload, sharded::row_shard(H, r, world));
            f.wipe(f.out, size_t(m) * H * 2);
            GPU(sharded::launch_unpack_shards_bf16(f.ag, f.out, m, H, world, f.stream));
            require(f.host(f.out, want.size()) == want, c, "differs from one rank");
            require(ends_unused(f.host(f.ag, world * payload), world, payload,
                                [&](int r) { return size_t(m) * sharded::row_shard(H, r, world).rows; }),
                    c, "a shard wrote past its rows");
        }
    }
    std::puts("PASS main_proj (MXFP4): shards of 3 and 4 ranks match one rank, M=1..128");
}

// The payloads are packed here on the host, and neighbouring elements differ.
void check_unpack(Fixture& f, const char* what, int dim) {
    for (int m : {1, 3, 16, 100, 128}) for (int world : {3, 4}) {
        Words want(size_t(m) * dim);
        for (size_t i = 0; i < want.size(); ++i) want[i] = mix(uint32_t(i)) & 0x7f7f;
        for (int variant = 0; variant < 3; ++variant) { // 1: output not 16-byte aligned. 2: no unused ends.
            const Case c{what, world, m, variant};
            const bool dense = variant == 2;
            if (dense && sharded::row_shard(dim, 1, world).rows == sharded::row_shard(dim, 0, world).rows)
                continue; // the last rank then starts at the same element
            const size_t payload = size_t(m) * sharded::row_shard(dim, 0, world).slot;
            Words packed(world * payload, Unused);
            size_t at = 0;
            for (int r = 0; r < world; ++r) {
                const auto s = sharded::row_shard(dim, r, world);
                if (!dense) at = r * payload;
                for (int row = 0; row < m; ++row, at += s.rows)
                    std::copy_n(want.begin() + size_t(row) * dim + s.first, s.rows, packed.begin() + at);
            }
            GPU(cudaMemcpy(f.ag, packed.data(), packed.size() * 2, cudaMemcpyHostToDevice));
            BF* dst = f.out + (variant == 1 ? 1 : 0);
            f.wipe(dst, want.size() * 2);
            GPU(sharded::launch_unpack_shards_bf16(f.ag, dst, m, dim, world, f.stream));
            require((f.host(dst, want.size()) == want) != dense, c, dense ? "a wrong layout passed" : "wrong order");
        }
    }
    std::printf("PASS unpack of %s: 3 and 4 ranks, output aligned or not\n", what);
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) {
        std::fprintf(stderr, "GB10 (sm_121a) required\n");
        return 2;
    }
    Fixture f;
    check_qkv(f, false);
    check_qkv(f, true);
    check_main_proj(f);
    check_unpack(f, "main_proj", H);
    check_unpack(f, "Engram wkv", EngramWkv);
    std::puts("test_tp3_sharded_reads_gpu: ALL PASSED");
}
