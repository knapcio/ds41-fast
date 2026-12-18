// Single-GPU smoke test of the suspend mechanism (not of the TP4 forward): a kernel chain runs inside
// prefill_slice::Coroutine, parks its live buffer at every cut, and the "decode" side clobbers the
// shared scratch, captures a CUDA graph on the same stream and replays it. Result must be bitwise
// equal to the uninterrupted chain. The TP4 exactness evidence is slice_test.py on four nodes.
#include "ds41_prefill_slice.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, cudaGetErrorString(r_)); std::exit(1); } } while (0)

namespace ps = ds41::prefill_slice;
constexpr int kN = 1 << 22;

static __global__ void layer_kernel(float* x, float* tmp, int n, int layer) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        tmp[i] = fmaf(x[i], 1.0009765625f, 0.001f * float(layer + (i & 7)));
        x[i] = tmp[i] * 0.99951171875f;
    }
}
static __global__ void clobber_kernel(float* x, int n, float v) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = v;
}

int main() {
    float *x = nullptr, *tmp = nullptr, *park = nullptr;
    cudaStream_t s;
    OK(cudaMalloc(&x, kN * 4)); OK(cudaMalloc(&tmp, kN * 4)); OK(cudaMalloc(&park, kN * 4));
    OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::vector<float> ref(kN), out(kN);
    int suspensions = 0;
    auto run = [&](uint32_t cuts, std::vector<float>& dst) {
        ps::Coroutine co;
        auto st = co.start([&]() -> bool {
            for (int i = 0; i < kN; ++i) dst[size_t(i)] = float(i % 1000) * 0.001f;
            OK(cudaMemcpyAsync(x, dst.data(), kN * 4, cudaMemcpyHostToDevice, s));
            for (int l = 0; l < 40; ++l) {
                if (ps::cut_before(cuts, l)) {
                    OK(cudaMemcpyAsync(park, x, kN * 4, cudaMemcpyDeviceToDevice, s));
                    OK(cudaStreamSynchronize(s));
                    if (!co.yield()) return false;
                    OK(cudaMemcpyAsync(x, park, kN * 4, cudaMemcpyDeviceToDevice, s));
                }
                layer_kernel<<<64, 256, 0, s>>>(x, tmp, kN, l);
            }
            OK(cudaMemcpyAsync(dst.data(), x, kN * 4, cudaMemcpyDeviceToHost, s));
            OK(cudaStreamSynchronize(s));
            return cudaGetLastError() == cudaSuccess;
        });
        while (st == ps::Coroutine::State::Suspended) {
            ++suspensions;
            cudaGraph_t g;
            cudaGraphExec_t e;
            OK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            clobber_kernel<<<64, 256, 0, s>>>(x, kN, 3.0f);
            clobber_kernel<<<64, 256, 0, s>>>(tmp, kN, -7.0f);
            OK(cudaStreamEndCapture(s, &g));
            OK(cudaGraphInstantiate(&e, g, 0));
            OK(cudaGraphLaunch(e, s));
            OK(cudaStreamSynchronize(s));
            OK(cudaGraphExecDestroy(e));
            OK(cudaGraphDestroy(g));
            st = co.resume();
        }
        if (!co.result()) { std::puts("FAIL body"); std::exit(1); }
    };
    run(0u, ref);
    for (uint32_t cuts : {1u << 2, 0x49248u, ps::kCutMaskAll}) {
        run(cuts, out);
        if (std::memcmp(ref.data(), out.data(), kN * 4) != 0) { std::puts("FAIL bits differ"); return 1; }
    }
    std::printf("PASS prefill slice gpu, %d suspensions\n", suspensions);
    return 0;
}
