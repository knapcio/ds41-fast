#pragma once
// tests/page_sort_bench.cuh: what bench_page_sort_gpu and bench_memory_order_gpu have in common
#include "ds41_page_sort.cuh"

#include <cuda.h>

#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(2); } } while (0)
#define CU(x) do { const CUresult e_ = (x); if (e_ != CUDA_SUCCESS) { std::fprintf(stderr, "CUDA driver error %d at line %d\n", static_cast<int>(e_), __LINE__); std::exit(2); } } while (0)

namespace ps = ds41::page_sort;
constexpr int kSet = 128;

// The GPU failed or does not answer: end at once, nothing may be unmapped or freed any more, not even by a destructor.
[[noreturn]] inline void give_up(const char* why) { std::printf("%s\nFAIL\n", why); std::fflush(nullptr); std::_Exit(2); }
// Ends the use of a reader before its results count.
inline void finish(ps::GpuReader& reader) { reader.close(); if (reader.error() != cudaSuccess || reader.broken()) give_up(cudaGetErrorString(reader.error())); }

// Reads `units` (a power of two) pages, 4 KiB rows in mixed order over all of them. at: address / 2 MiB.
// Independent verification kernel (run via `make bench-page-sort-gpu`): not the kernel of the sorting, so it can judge it.
__global__ void read_units(const uint32_t* at, uint32_t units, uint32_t* sink) {
    const uint32_t rows = units * 512u;
    uint32_t x = 0u;
    for (uint32_t i = blockIdx.x; i < rows; i += 4u * gridDim.x) {
        uint4 v[4];
        #pragma unroll
        for (uint32_t u = 0; u < 4u; ++u) {
            const uint32_t j = i + u * gridDim.x, r = (j * 0x9E3Bu) & (rows - 1u);
            v[u] = j < rows ? __ldg(reinterpret_cast<const uint4*>(static_cast<size_t>(at[r >> 9]) * ps::kPageBytes + static_cast<size_t>(r & 511u) * 4096) + threadIdx.x) : uint4{0u, 0u, 0u, 0u};
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (x == 0x9E3779B9u) atomicExch(&sink[threadIdx.x & 63], x);
}

inline double since(std::chrono::steady_clock::time_point t) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); }
inline double quant(std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5)]; }

// GB/s of sets of kSet pages, one after the other. pages: address / 2 MiB.
class SetSpeed {
public:
    SetSpeed() {
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, 0)); blocks_ = 2 * prop.multiProcessorCount;
        CK(cudaStreamCreate(&st_)); CK(cudaMalloc(&sink_, 256));
    }
    ~SetSpeed() { if (at_) (void)cudaFree(at_); (void)cudaFree(sink_); (void)cudaStreamDestroy(st_); }
    SetSpeed(const SetSpeed&) = delete;
    SetSpeed& operator=(const SetSpeed&) = delete;

    std::vector<double> operator()(const std::vector<uint32_t>& pages) {
        const size_t count = pages.size() / kSet;
        std::vector<double> gbps;
        if (count == 0) return gbps;
        if (pages.size() > room_) { if (at_) CK(cudaFree(at_)); CK(cudaMalloc(&at_, pages.size() * 4)); room_ = pages.size(); }
        CK(cudaMemcpy(at_, pages.data(), count * kSet * 4, cudaMemcpyHostToDevice));
        std::vector<cudaEvent_t> ev(count + 1);
        for (auto& e : ev) CK(cudaEventCreate(&e));
        read_units<<<blocks_, 256, 0, st_>>>(at_ + (count - 1) * kSet, kSet, sink_);
        CK(cudaEventRecord(ev[0], st_));
        for (size_t l = 0; l < count; ++l) { read_units<<<blocks_, 256, 0, st_>>>(at_ + l * kSet, kSet, sink_); CK(cudaEventRecord(ev[l + 1], st_)); }
        CK(cudaGetLastError()); CK(cudaStreamSynchronize(st_));
        for (size_t l = 0; l < count; ++l) { float ms; CK(cudaEventElapsedTime(&ms, ev[l], ev[l + 1])); gbps.push_back(kSet * ps::kPageBytes / (ms * 1e6)); }
        for (auto& e : ev) CK(cudaEventDestroy(e));
        return gbps;
    }

private:
    int          blocks_ = 0;
    size_t       room_ = 0;
    cudaStream_t st_ = nullptr;
    uint32_t    *at_ = nullptr, *sink_ = nullptr;
};
