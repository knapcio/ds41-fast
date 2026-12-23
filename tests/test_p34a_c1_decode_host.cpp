#include "ds41_c1_decode.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_moe_tetris.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace ds41;

static void policy() {
    assert(!c1::opt_in(nullptr) && !c1::opt_in("") && !c1::opt_in("10") && !c1::opt_in("0"));
    assert(c1::opt_in("1"));
    for (int m = 0; m <= 96; ++m) {
        for (int mode = 0; mode < 6; ++mode) {
            for (int sink = 0; sink < 3; ++sink) {
                const bool expected = m >= 1 && m <= 8 && mode == 0 && sink < 2;
                assert(c1::supports(m, 5120, 576, true, mode, sink) == expected);
                assert(!c1::supports(m, 5120, 576, false, mode, sink));
                assert(c1::supports(m, 5120, 768, true, mode, sink) == expected);
                assert(!c1::supports(m, 5120, 768, false, mode, sink));
                assert(!c1::supports(m, 5120, 1152, true, mode, sink));
                assert(!c1::supports(m, 5120, 512, true, mode, sink));
                assert(!c1::supports(m, 4096, 576, true, mode, sink));
            }
        }
    }
}

static void telemetry() {
    assert(!c1::profile_enabled(nullptr, "1", 0));
    assert(!c1::profile_enabled("0", "1", 0));
    assert(!c1::profile_enabled("1", nullptr, 0));
    assert(!c1::profile_enabled("1", "0", 0));
    assert(!c1::profile_enabled("1", "1", 1));
    assert(c1::profile_enabled("1", "1", 0));
    constexpr size_t taps = moe_tetris::kTetrisBufBytes;
    static_assert(taps % alignof(int32_t) == 0 && c1::kCountBytes == 160);
    static_assert(c1::kExpertWeightBytes == 4423680);
    for (bool copy_taps : {false, true}) {
        for (bool counts : {false, true}) {
            const auto dma = c1::transfer(taps, copy_taps, counts);
            std::array<unsigned char, taps + 160> device{}, host{};
            device.fill(0x55);
            std::array<int32_t, kNumLayers> values{};
            for (int step = 0; step < 3; ++step) {
                host.fill(0);
                for (int l = 0; l < kNumLayers; ++l) values[l] = 6 + step + l;
                std::memcpy(device.data() + taps, values.data(), 160);
                assert(dma.offset + dma.bytes <= host.size());
                std::memcpy(host.data() + dma.offset, device.data() + dma.offset, dma.bytes);
                for (size_t i = 0; i < taps; ++i) assert(host[i] == (copy_taps ? 0x55 : 0));
                std::array<int32_t, kNumLayers> received{};
                std::memcpy(received.data(), host.data() + taps, 160);
                const auto stats = c1::summarize(received.data(), 0, 40, 8);
                assert(stats.layers == (counts ? 40 : 0));
                if (!counts) continue;
                assert(received == values && stats.mean() == 25.5 + step);
                assert(std::abs(stats.weight_ms_245() - stats.mean() * 40 * 4423680 / 245e6) < 1e-12);
                assert(c1::summarize(received.data(), 3, 5, 6).mean() == 9.5 + step);
                assert(!c1::summarize(received.data(), 0, 40, 6).layers);
            }
        }
    }
}

// Compare addresses supplied by lanes for the two 8x8 b16 matrices to
// both copies in the old x4 load. Cover W1/W3 and the final two W2 blocks.
static void fragments(int rows) {
    for (int blocks : {32, 18}) {
        for (int kb = 0; kb < blocks; ++kb) {
            for (int lane = 0; lane < 32; ++lane) {
                const int row = lane & 7;
                if (row >= rows) continue;
                const int old_col = (kb * 2 + (lane >> 4)) ^ row;
                const int provider = row + 8 * (lane >> 4);
                const int new_col = (kb * 2 + c1::a_half(provider)) ^ row;
                assert(old_col == new_col && new_col < (blocks == 32 ? 64 : 40));
            }
        }
    }
}

// Model both the old smOut gather and the new vector stores for every
// token count. Encode distinct FP32 bits for every lane and component.
static void pair_stores(int rows) {
    std::array<uint32_t, 8 * 64> old{}, direct{};
    for (int half = 0; half < 2; ++half) {
        uint32_t sm[8][36]{};
        for (int tid = 0; tid < 128; ++tid) {
            const int g = (tid % 32) / 4;
            if (g >= rows) continue;
            const int old_col = (tid / 32) * 8 + (tid % 4) * 2;
            for (int j = 0; j < 2; ++j) {
                const auto bits = 1u + 256u * half + 2u * tid + j;
                sm[g][old_col + j] = bits;
                const int col = c1::pair_col(tid) + j;
                assert(col >= 0 && col < 32);
                auto& slot = direct[g * 64 + half * 32 + col];
                assert(slot == 0);
                slot = bits;
            }
        }
        for (int r = 0; r < rows; ++r)
            for (int col = 0; col < 32; ++col)
                old[r * 64 + half * 32 + col] = sm[r][col];
    }
    assert(old == direct);
}

int main() {
    policy();
    telemetry();
    for (int rows = 1; rows <= 8; ++rows) {
        fragments(rows);
        pair_stores(rows);
    }
    std::puts("Pass 34A C1 policy, graph telemetry, x2 mapping and W2 stores passed");
}
