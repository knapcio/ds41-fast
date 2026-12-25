#pragma once
// Switches and host-side plan of the persistent prefill attention projections (host only; the
// kernels are in ds41_prefill_dense_persist.cuh).
#include <algorithm>
#include <cstdlib>
#include <string>

namespace ds41::prefill_dense_p {

// DS41_PREFILL_DENSE_PERSIST: 0 = off, 1 = every stage, otherwise a sum of the stage bits below.
// Scheduling only: every kernel is bit-identical to the one it replaces, so ranks may differ and the
// value is not part of the startup agreement.
enum Stage : int {
    kQkv   = 2,    // wq_a + wkv
    kWqb   = 4,    // wq_b; the forward RoPE of Q moves into the flash attention kernel
    kWoa   = 8,    // grouped wo_a + FP8 quantization (8 groups, or this rank's 2 to 4)
    kWob   = 16,   // wo_b: the sums of two, three or four ranks, or one rank's FP32 partial
    kNorms = 32,   // q_norm and kv_norm, one warp per row
    kAll   = 62
};

// On with one rank, all but wq_a + wkv, which is faster there with a launch per tile. No ring has kernels that would
// wait for these blocks. Off with three and four ranks, where servers got slower, and with two, where none has run yet.
inline constexpr int default_stages(int world) noexcept { return world == 1 ? kAll & ~kQkv : 0; }
// With one or two ranks the kernels also run in a chunk that every rank computes whole.
inline constexpr bool whole_chunks(int world) noexcept { return world <= 2; }

inline bool known_stages(const char* v) noexcept {
    if (!v || !v[0]) return false;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return !*end && n >= 0 && n <= 63;
}
inline int parse_stages(const char* v, int world) noexcept {
    if (!known_stages(v)) return default_stages(world);
    const int n = std::atoi(v);
    return (n & 1) ? kAll : n;
}
inline int g_test_stages = -1;               // tests and benchmarks only: overrides the environment
inline int env_stages(int world) noexcept {
    static const int s = parse_stages(std::getenv("DS41_PREFILL_DENSE_PERSIST"), world);   // one world per process
    return g_test_stages >= 0 ? g_test_stages : s;
}

// DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS: SMs the persistent kernels leave free, 0..8.
// One block takes every register of its SM until its last tile, so with a block on each SM the
// ring's wait, copy and W2 kernels cannot start before the whole projection ends. A normal kernel
// frees an SM after every tile. One rank has no ring.
inline constexpr int default_reserve_sms(int world) noexcept { return world == 1 ? 0 : 2; }
inline constexpr int kMaxReserveSms = 8;
inline int parse_reserve_sms(const char* v, int world) noexcept {
    if (!v || !v[0]) return default_reserve_sms(world);
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return (*end || n < 0 || n > kMaxReserveSms) ? default_reserve_sms(world) : static_cast<int>(n);
}
inline int env_reserve_sms(int world) noexcept {
    static const int s = parse_reserve_sms(std::getenv("DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS"), world);
    return s;
}
inline constexpr int max_ctas(int sm_count, int reserve_sms) noexcept {
    return std::max(1, sm_count - std::max(0, reserve_sms));
}

// What one forward pass needs to launch the kernels. `ctr`: kCounterBytes of zeroed device memory.
// Every launch leaves it zero, so all launches of one stream share it; two streams may not.
struct Ctx {
    int* ctr    = nullptr;
    int  ctas   = 0;       // most blocks per launch, at most one per SM
    int  stages = 0;
    bool on(Stage s) const noexcept { return (stages & s) != 0; }
};
inline Ctx make_ctx(int* ctr, int sm_count, int world) noexcept {
    if (ctr == nullptr) return {};
    return {ctr, max_ctas(sm_count, env_reserve_sms(world)), env_stages(world)};
}

// One line for the server log. Empty when the kernels are off and nobody asked for something else.
inline std::string startup_line(const char* stages_env, const char* reserve_env, int sm_count, int world) {
    const int s = parse_stages(stages_env, world);
    std::string line;
    if (stages_env && stages_env[0] && !known_stages(stages_env)) {
        line = "DS41_PREFILL_DENSE_PERSIST=" + std::string(stages_env).substr(0, 32) + " is not a value it knows";
        if (s == 0) return line + ": off";
        line += "; ";
    }
    if (s == 0) return line;
    const int r = parse_reserve_sms(reserve_env, world);
    line += "persistent prefill projections on: stages " + std::to_string(s) + ", at most " +
            std::to_string(max_ctas(sm_count, r)) + " blocks on " + std::to_string(sm_count) + " SMs";
    if (reserve_env && reserve_env[0] && std::to_string(r) != reserve_env) {
        line += " (DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS is not 0..8, using " + std::to_string(r) + ")";
    }
    return line;
}

// Row tiles per block. The tiles of one block share the activations in L2 while the weight columns
// pass by, so a block may not outgrow the cache: `cap` tiles at most, in blocks of about equal size.
inline constexpr int block_tiles(int M, int tile_rows, int cap) noexcept {
    const int tiles = (M + tile_rows - 1) / tile_rows;
    if (tiles <= cap) return std::max(1, tiles);
    const int blocks = (tiles + cap - 1) / cap;
    return (tiles + blocks - 1) / blocks;
}

}  // namespace ds41::prefill_dense_p
