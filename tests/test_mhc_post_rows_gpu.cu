// Run with make test-mhc-post-rows-gpu on GB10.
#include "ds41_decode_fused.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>

namespace {

using Bf16 = __nv_bfloat16;
constexpr int H = ds41::kHiddenSize;

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template<class T>
struct Buffer {
    T* data;
    size_t size;

    explicit Buffer(size_t count) : size(count) {
        check(cudaMallocManaged(&data, count * sizeof(T)));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(data)); }

    void compare(const Buffer& other, int m, int pdl, const char* channel) const {
        if (std::memcmp(data, other.data, size * sizeof(T)) != 0) {
            for (size_t i = 0; i < size; ++i) {
                if (std::memcmp(data + i, other.data + i, sizeof(T)) == 0) continue;
                std::fprintf(stderr, "M=%d PDL=%d mismatch at %s[%zu]\n", m, pdl, channel, i);
                std::exit(2);
            }
        }
    }
};

struct Result {
    Buffer<Bf16> hidden, norm;
    Buffer<float> rsqrt;
    Buffer<uint8_t> act, scales;

    explicit Result(int m)
        : hidden(m * 4 * H), norm(m * H), rsqrt(m), act(m * H), scales(m * H / 32) {}

    void compare(const Result& other, int m, int pdl) const {
        hidden.compare(other.hidden, m, pdl, "hidden");
        norm.compare(other.norm, m, pdl, "norm");
        rsqrt.compare(other.rsqrt, m, pdl, "rsqrt");
        act.compare(other.act, m, pdl, "act");
        scales.compare(other.scales, m, pdl, "scales");
    }
};

void test(int m, int pdl, bool extreme) {
    Buffer<Bf16> input(m * 4 * H), norm(H);
    Buffer<float> sub(m * H), post(m * 4), comb(m * 16), mix(m * 4);
    std::mt19937 rng(4512 + m);
    std::normal_distribution<float> sample(0, 0.25f);
    auto fill = [&](auto& buffer, bool broad) {
        for (size_t i = 0; i < buffer.size; ++i) {
            const int exponent = broad ? static_cast<int>(rng() % 91) - 45 : 0;
            buffer.data[i] = std::ldexp(sample(rng), exponent);
        }
    };
    Result reference(m), candidate(m);
    // Opposite fills expose any output left unwritten by both paths.
    auto poison = [](Result& out, int pattern) {
        auto fill_bytes = [pattern](auto& buf) {
            std::memset(buf.data, pattern, buf.size * sizeof(*buf.data));
        };
        fill_bytes(out.hidden);
        fill_bytes(out.norm);
        fill_bytes(out.rsqrt);
        fill_bytes(out.act);
        fill_bytes(out.scales);
    };
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    struct Scratch {
        Buffer<Bf16> raw;
        Buffer<double> sq_h4, sq_x;
        int rows;

        explicit Scratch(int capacity)
            : raw(capacity * H), sq_h4(capacity * 8), sq_x(capacity * 8), rows(capacity) {}

        void reset(int pattern) {
            std::memset(raw.data, pattern, raw.size * sizeof(Bf16));
            std::memset(sq_h4.data, pattern, sq_h4.size * sizeof(double));
            std::memset(sq_x.data, pattern, sq_x.size * sizeof(double));
        }
    };
    auto capture = [&](Result& out, Scratch& scratch) {
        const int capacity = scratch.rows;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        check(ds41::decode_fused::launch_mhc_post_update_rsqrt_premix_p12<false>(
            input.data, sub.data, post.data, comb.data, mix.data, norm.data,
            out.hidden.data, out.rsqrt.data, out.norm.data, out.act.data, out.scales.data,
            scratch.raw.data, scratch.sq_h4.data, scratch.sq_x.data,
            m, H, ds41::kRmsNormEps, stream, pdl, capacity));
        cudaGraph_t graph;
        check(cudaStreamEndCapture(stream, &graph));
        size_t count = 0;
        check(cudaGraphGetNodes(graph, nullptr, &count));
        const size_t expected = m <= capacity && m <= 30 ? 2 : 1;
        if (count != expected) {
            std::fprintf(stderr, "M=%d PDL=%d capacity=%d nodes=%zu expected=%zu\n",
                         m, pdl, capacity, count, expected);
            std::exit(3);
        }
        cudaGraphExec_t executable;
        check(cudaGraphInstantiate(&executable, graph, 0));
        check(cudaGraphDestroy(graph));
        return executable;
    };
    Scratch small(ds41::decode_fused::kMhcPostDefaultRows);
    Scratch wide(ds41::decode_fused::kMhcPostWideRows);
    auto baseline = capture(reference, small);
    auto opt_in = capture(candidate, wide);
    for (int i = 0; i < 3; ++i) {
        fill(input, extreme);
        fill(norm, false);
        fill(sub, extreme);
        fill(post, false);
        fill(comb, false);
        fill(mix, false);
        poison(reference, 0x55);
        poison(candidate, 0xaa);
        small.reset(0x33);
        wide.reset(0xcc);
        check(cudaGraphLaunch(baseline, stream));
        check(cudaGraphLaunch(opt_in, stream));
        check(cudaStreamSynchronize(stream));
        reference.compare(candidate, m, pdl);
    }
    check(cudaGraphExecDestroy(baseline));
    check(cudaGraphExecDestroy(opt_in));
    check(cudaStreamDestroy(stream));
}

}  // namespace

int main() {
    int passed = 0;
    for (int m = 1; m <= 31; ++m) {
        for (int pdl : {0, 1}) {
            if (m > 16 && pdl) continue;  // PDL is capped at M=16.
            for (bool extreme : {false, true}) {
                test(m, pdl, extreme);
                passed += 3;
            }
        }
    }
    std::printf("PASS %d mHC graph replay comparisons\n", passed);
}
