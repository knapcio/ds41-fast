// tests/test_engram_wkv_cublaslt_gpu.cu: byte check and timing of the Engram projection
// (`engram.wkv`, 6,144 -> 25,600, FP8 in, BF16 out) on one GB10 with the real weights of layers 1 and 14.
//
// Three routes through the production dispatcher (launch_linear_fp8_prequant):
//   small  calls of up to 1,024 rows, the BINV=1 kernel. This is the reference.
//   k128   rt_prefill_linear_mxfp8_64x128_k128_kernel, what every larger call ran before the prewarm
//   clt    cuBLASLt with the prewarmed copy of the weight scales
//
//   1. Before the scale copy exists, a large call takes k128 and stays exact. After the prewarm it takes clt.
//   2. Bytes: k128 and clt against small at 1,440 / 1,792 / 2,048 / 2,304 rows, at every row count boot
//      warms, and at a sweep of others (dedup and odd chunk tails give arbitrary row counts).
//   3. Time: ms and TFLOPS per call, cost of the first call at a row count, and the projection time of
//      every rank for a 32K prompt with the 2,048-row grid and with the rank-aligned grid.
//
// Input rows are Engram table rows when engram_L{1,14}_rank{r}.bin is beside the pack, plus synthetic
// rows with zeros and a wide range of block scales.
//
// Run: make test-engram-wkv-cublaslt-gpu DS41_MODEL_DIR=<directory with rank0.ds41>
//      build/test_engram_wkv_cublaslt_gpu [directory or pack file] [all]    all: every row count above 1,024
// Exit code: 0 pass, 1 a byte differs, 2 setup (no weights, no cuBLASLt, wrong flags), 3 exact but cuBLASLt
// is below the 147 TFLOPS that make the change worth it.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_graph.hpp"
#include "ds41_engram_dedup.hpp"
#include "ds41_glp.hpp"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pack.h"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefix_resume.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// Only the fragments that hold these kernels: the whole prelude takes many minutes to compile.
namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/02_env_flags.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
// As in 04_prefill_wire_philox.cuh, which would add the MoE and mHC kernels.
inline bool prefill_cublaslt_allowed() {
    return !g_tl_prefill_cublaslt_blocked && env_prefill_cublaslt_enabled();
}
#include "src/runtime/06_norm_rope_quant.cuh"
#include "src/runtime/07_linear_mxfp8.cuh"
#undef DS41_TP4_RUNTIME_TU

namespace dd = ds41::engram_dedup_p24d;
namespace sb = ds41::prefill_sb;

constexpr int K = kEngramFlatDim, N = kEngramKvOutDim, kRows = dd::kMaxEngramDedupChunk;
constexpr int kSmall = 1024;
constexpr double kGateTf = 147.0;
static_assert(K == 6144 && N == 25600 && kRows == 2304);

#define CUDA(call) do { const cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(2); } } while (0)
#define SETUP(ok, ...) do { if (!(ok)) { std::fprintf(stderr, "SETUP: " __VA_ARGS__); std::fputc('\n', stderr); std::exit(2); } } while (0)

cudaStream_t S;
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template <class T> T* dev(size_t n) {
    void* p = nullptr;
    CUDA(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
double tflop(int rows) { return 2.0 * rows * N * K * 1e-12; }

// ------------------------------------------------------------------------------------ weights and rows
struct Pack {
    int fd = -1, rank = 0;
    std::string path;
    std::vector<ds41::pack::TensorEntry> table;

    bool read_at(void* dst, size_t n, uint64_t off) const {
        auto* p = static_cast<uint8_t*>(dst);
        while (n > 0) {
            const ssize_t got = ::pread(fd, p, std::min<size_t>(n, size_t(64) << 20), static_cast<off_t>(off));
            if (got <= 0) return false;
            p += got; n -= static_cast<size_t>(got); off += static_cast<uint64_t>(got);
        }
        return true;
    }
    // Reads the header and the tensor table only. PackVmmLoader would map the whole pack.
    bool open(const std::string& file) {
        struct stat st{};
        if (::stat(file.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false; // a directory opens too
        fd = ::open(file.c_str(), O_RDONLY);
        if (fd < 0) return false;
        ds41::pack::PackHeader h{};
        SETUP(read_at(&h, sizeof(h), 0) && std::memcmp(h.magic, ds41::pack::kPackMagic, 8) == 0 &&
              h.version == ds41::pack::kPackVersion && h.num_tensors > 0 && h.num_tensors < 1000000, "%s is not a pack", file.c_str());
        table.resize(h.num_tensors);
        SETUP(read_at(table.data(), table.size() * sizeof(table[0]), h.table_offset), "%s: short tensor table", file.c_str());
        rank = static_cast<int>(h.rank);
        path = file;
        return true;
    }
    std::vector<uint8_t> tensor(const std::string& name, uint32_t* dtype, int rows, int cols) const {
        for (const auto& t : table) {
            if (std::strncmp(t.name, name.c_str(), sizeof(t.name)) != 0) continue;
            SETUP(t.ndim == 2 && t.shape[0] == static_cast<uint64_t>(rows) && t.shape[1] == static_cast<uint64_t>(cols),
                  "%s: unexpected shape", name.c_str());
            std::vector<uint8_t> v(t.data_nbytes);
            SETUP(read_at(v.data(), v.size(), t.data_offset), "%s: short read", name.c_str());
            *dtype = t.dtype;
            return v;
        }
        SETUP(false, "%s not found in %s", name.c_str(), path.c_str());
        return {};
    }
};

// Rows of DTYPE_SCALE_HYB: a mode byte, then raw scales, or a base scale plus 1 or 2 bits per block.
std::vector<uint8_t> decode_scales(const std::vector<uint8_t>& in, int rows, int cols) {
    std::vector<uint8_t> out;
    out.reserve(static_cast<size_t>(rows) * cols);
    size_t at = 0;
    for (int r = 0; r < rows; ++r) {
        SETUP(at < in.size(), "scale stream ends early");
        const uint8_t mode = in[at++];
        SETUP(mode == ds41::pack::kScaleRowRaw || mode == ds41::pack::kScaleRow1Bit || mode == ds41::pack::kScaleRow2Bit, "scale row mode %d", mode);
        const int bits = mode == ds41::pack::kScaleRowRaw ? 8 : (mode == ds41::pack::kScaleRow1Bit ? 1 : 2);
        const size_t need = (static_cast<size_t>(cols) * bits + 7) / 8 + (bits < 8 ? 1 : 0);
        SETUP(in.size() - at >= need, "scale stream ends early");
        const int base = bits < 8 ? in[at] : 0;
        const uint8_t* q = in.data() + at + (bits < 8 ? 1 : 0);
        for (int c = 0; c < cols; ++c) {
            const int per = 8 / bits;
            out.push_back(static_cast<uint8_t>(base + ((q[c / per] >> (c % per * bits)) & ((1 << bits) - 1))));
        }
        at += need;
    }
    SETUP(at == in.size(), "scale stream has %zu bytes left", in.size() - at);
    return out;
}

struct Layer {
    int id = 0;
    Fp8WeightView w{};
    std::vector<std::pair<std::string, __nv_bfloat16*>> inputs; // name, [kRows, K]
};

float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return 0.0f; // NaN code: never written by the packer
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
    return (b & 0x80) ? -v : v;
}
uint16_t bf16_bits(float f) { // exact for the values made here, else towards zero
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}
struct Rng {
    uint64_t s;
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    float uni() { return static_cast<float>(next() >> 40) / 16777216.0f; }
    float gauss() { float a = 0; for (int i = 0; i < 6; ++i) a += uni() - 0.5f; return a * 1.4142f; }
};

// Rows of the Engram table: 4 KiB pages of 15 rows, each 256 E4M3 codes and 8 UE8M0 scales. Read in runs
// of 64 pages at random places. A token needs 24 such rows.
bool table_rows(const std::string& file, uint64_t seed, std::vector<uint16_t>& out) {
    const int fd = ::open(file.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    constexpr uint64_t kPage = 4096, kRun = 64;
    const uint64_t pages = ::fstat(fd, &st) == 0 ? static_cast<uint64_t>(st.st_size) / kPage : 0;
    SETUP(pages > 4 * kRun, "%s is too small", file.c_str());
    Rng r{seed};
    std::vector<uint8_t> buf(kPage * kRun);
    out.assign(static_cast<size_t>(kRows) * K, 0);
    const size_t want = out.size() / 256;
    size_t row = 0;
    while (row < want) {
        const uint64_t first = 1 + r.next() % (pages - kRun - 2); // page 0 can be a header, the last page partial
        SETUP(::pread(fd, buf.data(), buf.size(), static_cast<off_t>(first * kPage)) == static_cast<ssize_t>(buf.size()), "%s: short read", file.c_str());
        for (uint64_t p = 0; p < kRun; ++p) for (int k = 0; k < 15 && row < want; ++k, ++row) {
            const uint8_t* q = buf.data() + p * kPage + k * 264;
            for (int j = 0; j < 256; ++j) out[row * 256 + j] = bf16_bits(e4m3(q[j]) * std::ldexp(1.0f, static_cast<int>(q[256 + j / 32]) - 127));
        }
    }
    ::close(fd);
    return true;
}
std::vector<uint16_t> synthetic_rows(uint64_t seed) {
    Rng r{seed};
    std::vector<uint16_t> out(static_cast<size_t>(kRows) * K);
    for (int m = 0; m < kRows; ++m) for (int b = 0; b < K / 32; ++b) {
        const uint64_t kind = r.next() % 32;
        const float scale = std::ldexp(1.0f, kind == 0 ? static_cast<int>(r.next() % 60) - 40 : static_cast<int>(r.next() % 5) - 4);
        for (int j = 0; j < 32; ++j) {
            const float v = r.gauss() * scale;
            out[(static_cast<size_t>(m) * K) + b * 32 + j] = bf16_bits(kind == 1 || m % 97 == 5 ? 0.0f : v);
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------ compare on the GPU
__global__ void count_diff_kernel(const uint16_t* a, const uint16_t* b, size_t n, unsigned long long* out) {
    // out[0]: differing elements, out[1]: smallest differing index
    unsigned long long bad = 0, first = ~0ull;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        if (a[i] != b[i]) { ++bad; if (i < first) first = i; }
    }
    if (bad) { atomicAdd(&out[0], bad); atomicMin(&out[1], first); }
}
unsigned long long* g_diff; // device, two values
size_t g_checks = 0, g_bad_checks = 0;

// Compares `rows` rows. Prints the first difference with both bit patterns.
bool same(const __nv_bfloat16* got, const __nv_bfloat16* ref, int rows, const char* what) {
    unsigned long long d[2] = {0, ~0ull};
    CUDA(cudaMemcpy(g_diff, d, sizeof(d), cudaMemcpyHostToDevice));
    count_diff_kernel<<<4096, 256, 0, S>>>(reinterpret_cast<const uint16_t*>(got), reinterpret_cast<const uint16_t*>(ref),
                                           static_cast<size_t>(rows) * N, g_diff);
    CUDA(cudaGetLastError());
    CUDA(cudaStreamSynchronize(S));
    CUDA(cudaMemcpy(d, g_diff, sizeof(d), cudaMemcpyDeviceToHost));
    ++g_checks;
    if (d[0] == 0) return true;
    ++g_bad_checks;
    uint16_t x = 0, y = 0;
    CUDA(cudaMemcpy(&x, got + d[1], 2, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&y, ref + d[1], 2, cudaMemcpyDeviceToHost));
    std::printf("DIFF %s: %llu of %llu values, first at row %llu col %llu: %04x, reference %04x\n", what, d[0],
                static_cast<unsigned long long>(rows) * N, d[1] / N, d[1] % N, x, y);
    return false;
}

// ------------------------------------------------------------------------------------ the three routes
uint8_t *g_fp8, *g_sc;
enum Route { kSmallCalls, kK128, kClt };
const char* route_name(Route r) { return r == kSmallCalls ? "small" : (r == kK128 ? "k128" : "clt"); }

// Rows [off, off + rows) of the quantised input into `out`, as run_engram_wkv_proj does it. Returns
// true when cuBLASLt ran.
bool project(const Fp8WeightView& w, int off, int rows, __nv_bfloat16* out, bool allow_clt) {
    PrefillCublasLtBlockGuard block(!allow_clt);
    const uint32_t before = g_tl_prefill_cublaslt_gemms;
    CUDA(launch_linear_fp8_prequant(g_fp8 + static_cast<size_t>(off) * K, g_sc + static_cast<size_t>(off) * (K / 32), w, out, true,
                                    rows, N, K, 0, 0, S, 1, 0, 0, 0, 0, 0, nullptr, nullptr, false, /*force_prefill_kernels=*/true));
    return g_tl_prefill_cublaslt_gemms != before;
}
void project_small(const Fp8WeightView& w, int rows, int step, __nv_bfloat16* out) {
    for (int at = 0; at < rows; at += step)
        SETUP(!project(w, at, std::min(step, rows - at), out + static_cast<size_t>(at) * N, true), "a call of %d rows ran cuBLASLt", step);
}
double timed(const Fp8WeightView& w, int rows, __nv_bfloat16* out, Route r) {
    static cudaEvent_t a = nullptr, b = nullptr;
    if (!a) { CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b)); }
    CUDA(cudaEventRecord(a, S));
    const bool clt = project(w, 0, rows, out, r == kClt);
    CUDA(cudaEventRecord(b, S));
    CUDA(cudaEventSynchronize(b));
    SETUP(clt == (r == kClt), "%d rows took the wrong route", rows);
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

const sb::SuperbatchCublasLtState::CachedPlan* plan_of(int rows) {
    auto& st = sb::sb_cublaslt_state();
    const auto ctx = st.stream_ctx.find(S);
    if (ctx == st.stream_ctx.end()) return nullptr;
    const auto it = ctx->second.plan_cache.find({rows, N, K, 1, 0});
    return it == ctx->second.plan_cache.end() ? nullptr : &it->second;
}

int run(int argc, char** argv) {
    const double t_start = now_ms();
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string where;
    bool all_rows = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "all") all_rows = true;
        else where = argv[i];
    }
    for (const char* v : {"DS41_MODEL_DIR", "DS41_PACK_DIR"}) if (where.empty() && std::getenv(v)) where = std::getenv(v);
    if (where.empty() && std::getenv("HOME")) where = std::string(std::getenv("HOME")) + "/models/ds41-pack-tp4";
    SETUP(env_prefill_cublaslt_enabled() && env_prefill_superbatch() && env_prefill_opt_enabled(), "unset DS41_PREFILL_*: this test needs the shipped defaults");
    SETUP(env_batch_invariant_exact() == 1, "unset DS41_BATCH_INVARIANT_EXACT: this test needs the shipped default");

    Pack pack;
    if (!pack.open(where)) for (int r = 0; r < 4 && pack.fd < 0; ++r) (void)pack.open(where + "/rank" + std::to_string(r) + ".ds41");
    SETUP(pack.fd >= 0 && !pack.table.empty(), "no rank{0..3}.ds41 in '%s' (set DS41_MODEL_DIR)", where.c_str());
    const std::string dir = pack.path.substr(0, pack.path.find_last_of('/') + 1);

    CUDA(cudaStreamCreate(&S));
    g_diff = dev<unsigned long long>(2);
    g_fp8 = dev<uint8_t>(static_cast<size_t>(kRows) * K);
    g_sc = dev<uint8_t>(static_cast<size_t>(kRows) * (K / 32));
    auto* ref = dev<__nv_bfloat16>(static_cast<size_t>(kRows) * N);
    auto* out = dev<__nv_bfloat16>(static_cast<size_t>(kRows) * N);

    std::vector<Layer> layers;
    for (const int id : ds41::kEngramLayers) {
        Layer l;
        l.id = id;
        const std::string p = "layers." + std::to_string(id) + ".engram.wkv.";
        uint32_t wt = 0, st = 0;
        const auto w = pack.tensor(p + "weight", &wt, N, K);
        auto s = pack.tensor(p + "scale", &st, N / 32, K / 32);
        if (st == ds41::pack::DTYPE_SCALE_HYB) s = decode_scales(s, N / 32, K / 32);
        SETUP(wt == ds41::pack::DTYPE_F8_E4M3 && w.size() == static_cast<size_t>(N) * K && s.size() == static_cast<size_t>(N / 32) * (K / 32),
              "%s: unexpected type or size", p.c_str());
        auto* dw = dev<uint8_t>(w.size());
        auto* ds = dev<uint8_t>(s.size());
        CUDA(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(ds, s.data(), s.size(), cudaMemcpyHostToDevice));
        l.w.weight = dw; l.w.scale = ds; l.w.rows = N; l.w.cols = K;
        std::vector<uint16_t> x;
        auto add = [&](const char* name) {
            auto* d = dev<__nv_bfloat16>(x.size());
            CUDA(cudaMemcpy(d, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
            l.inputs.push_back({name, d});
        };
        if (table_rows(dir + "engram_L" + std::to_string(id) + "_rank" + std::to_string(pack.rank) + ".bin", 0x9E3779B97F4A7C15ull + id, x)) add("table");
        x = synthetic_rows(0xD1B54A32D192ED03ull + id);
        add("synthetic");
        layers.push_back(std::move(l));
    }
    std::printf("weights: %s, inputs: %s, loaded in %.1f s\n", pack.path.c_str(), layers[0].inputs.size() == 2 ? "Engram table rows and synthetic" : "synthetic only (no engram_L1_rank*.bin beside the pack)",
                (now_ms() - t_start) / 1e3);

    auto quantise = [&](const __nv_bfloat16* x) { launch_act_quant_mxfp8(x, g_fp8, g_sc, kRows, K, S); CUDA(cudaGetLastError()); };
    const Fp8WeightView &w1 = layers[0].w, &w14 = layers[1].w;
    quantise(layers[1].inputs[0].second);

    // 1. Routing. With the library loaded and only layer 1 prewarmed, layer 14 is where every Engram call
    // was before: its scale copy is missing, a live call may not allocate, k128 runs.
    const sb::WarmShapeEntry entry[2] = {{w1.weight, w1.scale, N, K, 0, true}, {w14.weight, w14.scale, N, K, 0, true}};
    bool warmed = false;
    double t0 = now_ms();
    CUDA(sb::prewarm_superbatch_cublaslt(entry, 1, g_fp8, g_sc, out, 16384, S, &warmed));
    SETUP(warmed && sb::sb_cublaslt_state().ready, "cuBLASLt is not available");
    std::printf("cuBLASLt %zu, prewarm of one layer %.1f ms\n", sb::sb_cublaslt_state().cublaslt_version, now_ms() - t0);
    project_small(w14, kRows, kSmall, ref);
    SETUP(!project(w14, 0, kRows, out, true), "cuBLASLt ran without a scale copy");
    same(out, ref, kRows, "L14 without a scale copy (k128)");
    CUDA(sb::prewarm_superbatch_cublaslt(entry, 2, g_fp8, g_sc, out, 16384, S, &warmed));
    SETUP(warmed, "prewarm failed");
    for (const int world : {4, 3}) { // the boot loop of prewarm_prefill_cublaslt
    std::printf("%d ranks, first call, host + GPU ms, then the same call again:", world);
    for (const int rows : engram_wkv_warm_rows(world)) {
        double ms[2];
        for (double& v : ms) {
            t0 = now_ms();
            SETUP(project(w14, 0, rows, out, true), "%d rows: cuBLASLt did not run", rows);
            CUDA(cudaStreamSynchronize(S));
            v = now_ms() - t0;
        }
        std::printf("  %d: %.2f / %.2f", rows, ms[0], ms[1]);
    }
    std::printf("\n");
    }

    // 2. Bytes.
    std::vector<int> sweep = {1440, 1792, 2048, 2304};
    for (const int world : {4, 3}) {
        const auto warm = engram_wkv_warm_rows(world);
        sweep.insert(sweep.end(), warm.begin(), warm.end());
    }
    for (const int m : {1025, 1056, 1250, 1344, 1415, 1666, 1728, 1919, 2001, 2047, 2049, 2176, 2303}) sweep.push_back(m);
    for (int m = kSmall + 1; m <= kRows; m += all_rows ? 1 : 13) sweep.push_back(m);
    std::sort(sweep.begin(), sweep.end());
    sweep.erase(std::unique(sweep.begin(), sweep.end()), sweep.end());
    std::vector<double> cold; // host ms to launch at a row count without a plan
    for (const auto& l : layers) for (const auto& in : l.inputs) {
        const size_t bad0 = g_bad_checks, n0 = g_checks;
        char what[96];
        quantise(in.second);
        project_small(l.w, kRows, kSmall, ref);
        for (const int step : {768, 512, 256, 1000}) {
            project_small(l.w, kRows, step, out);
            std::snprintf(what, sizeof(what), "L%d %s small calls of %d rows", l.id, in.first.c_str(), step);
            same(out, ref, kRows, what);
        }
        for (const int m : sweep) for (const Route r : {kK128, kClt}) {
            const int off = m % 2 ? kRows - m : 0; // odd row counts also move the rows against the tiles
            const bool fresh = r == kClt && plan_of(m) == nullptr;
            t0 = now_ms();
            const bool clt = project(l.w, off, m, out, r == kClt);
            if (fresh) cold.push_back(now_ms() - t0);
            SETUP(clt == (r == kClt), "%d rows took the wrong route", m);
            std::snprintf(what, sizeof(what), "L%d %s %s %d rows at %d", l.id, in.first.c_str(), route_name(r), m, off);
            same(out, ref + static_cast<size_t>(off) * N, m, what);
            if (g_bad_checks - bad0 > 20) { std::printf("L%d %s: more than 20 differences, rest skipped\n", l.id, in.first.c_str()); goto next_input; }
        }
    next_input:
        std::printf("L%d %-9s %zu of %zu comparisons equal (%zu row counts from %d to %d)\n", l.id, in.first.c_str(),
                    (g_checks - n0) - (g_bad_checks - bad0), g_checks - n0, sweep.size(), sweep.front(), sweep.back());
    }
    if (!cold.empty()) std::printf("launch at a row count without a plan: median %.2f ms, max %.2f ms of host time (%zu)\n", median(cold), *std::max_element(cold.begin(), cold.end()), cold.size());
    std::printf("cuBLASLt algorithm/tile:");
    for (size_t i = 0, from = 0; i < sweep.size(); ++i) {
        const auto *p = plan_of(sweep[i]), *q = i + 1 < sweep.size() ? plan_of(sweep[i + 1]) : nullptr;
        if (p && q && p->algo_id == q->algo_id && p->tile_id == q->tile_id) continue;
        if (p) std::printf("  %d..%d: %d/%d", sweep[from], sweep[i], p->algo_id, p->tile_id);
        from = i + 1;
    }
    std::printf("\n");

    // 3. Time. Routes alternate, so clock and temperature drift hits both.
    const int timed_rows[] = {256, 512, 768, 1024, 1280, 1440, 1536, 1792, 2048, 2304};
    constexpr int kReps = 15;
    std::map<std::pair<int, int>, double> ms; // (route, rows) -> median ms, mean of both layers
    for (const auto& l : layers) {
        quantise(l.inputs[0].second);
        std::map<std::pair<int, int>, std::vector<double>> t;
        for (int rep = -2; rep < kReps; ++rep) for (const int m : timed_rows) for (const Route r : {kSmallCalls, kK128, kClt}) {
            if ((r == kSmallCalls) != (m <= kSmall)) continue;
            const double v = timed(l.w, m, out, r);
            if (rep >= 0) t[{r, m}].push_back(v);
        }
        for (const auto& [key, v] : t) ms[key] += median(v) / 2;
    }
    std::printf("\nmedian of %d calls, mean of layers 1 and 14\n rows      small                k128                 clt\n", kReps);
    for (const int m : timed_rows) {
        std::printf("%5d", m);
        for (const Route r : {kSmallCalls, kK128, kClt}) {
            const auto it = ms.find({r, m});
            if (it == ms.end()) std::printf("          -         ");
            else std::printf("  %6.3f ms %6.1f TF", it->second, tflop(m) / it->second * 1e3);
        }
        std::printf("\n");
    }

    // A 32K prompt: two chunks of 9,216 + 7,168 rows, two layers. Dedup would lower the row counts.
    std::printf("\nEngram projection per 32K prompt, ms          rank 0   rank 1   rank 2   rank 3   slowest\n");
    struct Setup { const char* name; bool aligned; Route big; } setups[] = {
        {"2,048-row grid, k128 (before)", false, kK128}, {"2,048-row grid, clt (DS41_ENGRAM_SP_GRID=0)", false, kClt}, {"rank-aligned grid, clt", true, kClt}};
    double slowest[3] = {};
    for (int i = 0; i < 3; ++i) {
        std::printf("%-44s", setups[i].name);
        for (int rank = 0; rank < 4; ++rank) {
            double sum = 0;
            for (const int M : {9216, 7168}) {
                const int stride = (M + 3) / 4;
                for (int m0 = 0, mc = 0; m0 < M; m0 += mc) {
                    mc = engram_block_rows(m0, M, kRows, setups[i].aligned);
                    const auto p = plan_sp_engram_chunk(m0, mc, true, rank * stride, std::min(stride, M - rank * stride));
                    if (p.skip) continue;
                    const auto it = ms.find({p.proj_m <= kSmall ? kSmallCalls : setups[i].big, p.proj_m});
                    SETUP(it != ms.end(), "no time for %d rows", p.proj_m);
                    sum += 4 * it->second; // two chunks, two layers
                }
            }
            slowest[i] = std::max(slowest[i], sum);
            std::printf("%9.2f", sum);
        }
        std::printf("%9.2f\n", slowest[i]);
    }
    const double tf = (tflop(2304) + tflop(1792)) / (ms[{kClt, 2304}] + ms[{kClt, 1792}]) * 1e3;
    std::printf("slowest rank: %.2f ms less per 32K prompt (%.2f from the prewarm, %.2f from the grid)\n", slowest[0] - slowest[2], slowest[0] - slowest[1], slowest[1] - slowest[2]);
    std::printf("cuBLASLt at 2,304 + 1,792 rows: %.1f TF (gate %.0f)\n", tf, kGateTf);

    const int rc = g_bad_checks ? 1 : (tf < kGateTf ? 3 : 0);
    std::printf("%s: %zu of %zu comparisons byte-equal, %.1f s\n", rc == 0 ? "PASS" : (rc == 1 ? "FAIL, bytes differ" : "EXACT, BUT BELOW THE SPEED GATE"),
                g_checks - g_bad_checks, g_checks, (now_ms() - t_start) / 1e3);
    return rc;
}

} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::run(argc, argv); }
