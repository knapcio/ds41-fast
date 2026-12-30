// GB10 / CUDA 13. Run with make test-longctx-gpu.
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::longctx;
namespace {
void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
        std::abort();
    }
}
#define CUDA(expr) check((expr), __LINE__)

constexpr int rows = 8, stride = kMaxCtx / 64;
struct Fixture {
    std::vector<void*> allocations;
    template<class T> T* buffer(size_t n) {
        T* p = nullptr;
        CUDA(cudaMallocManaged(&p, sizeof(T) * n));
        std::memset(p, 0, sizeof(T) * n);
        allocations.push_back(p);
        return p;
    }
    PackedIndexQuery* q = buffer<PackedIndexQuery>(rows);
    PackedIndexPage* pages = buffer<PackedIndexPage>(stride + 2);
    int* table = buffer<int>(3 * kNumKvSources * stride);
    float* weights = buffer<float>(rows * kIndexHeads);
    int* slots = buffer<int>(rows);
    int* pos = buffer<int>(rows);
    int* top = buffer<int>(rows * kDecodeSeedKeys);
    int* count = buffer<int>(rows);
    int* candidates = buffer<int>(rows * kCandidateTopKBlocks);
    int* blocks = buffer<int>(rows);
    LctxDecodeIndexerWorkspace ws{};
    cudaStream_t stream{};
    Fixture() {
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        ws.max_M = rows;
        ws.max_c_len = kMaxCtx;
        ws.d_ord_scores = buffer<uint32_t>(rows * kMaxCtx);
        ws.d_hist0 = buffer<uint32_t>(rows * kLctxRadixBins0);
        ws.d_hist1 = buffer<uint32_t>(rows * kLctxRadixBins1);
        ws.d_piv_ord = buffer<uint32_t>(rows * kLctxMaxPivCand);
        ws.d_piv_idx = buffer<int>(rows * kLctxMaxPivCand);
        ws.d_out_cnt = buffer<int>(rows);
        ws.d_piv_cnt = buffer<int>(rows);
        ws.d_blk_max = buffer<uint32_t>(rows * (kMaxCtx / kCandidateBlockSize));
        std::mt19937 rng(33);
        for (int p = 0; p < stride + 2; ++p) {
            for (auto& key : pages[p].values) for (auto& v : key) v = rng();
            for (auto& key : pages[p].scales) for (auto& v : key) v = 124 + rng() % 7;
        }
        for (int r = 0; r < rows; ++r) {
            for (auto& h : q[r].values) for (auto& v : h) v = rng();
            for (auto& h : q[r].scales) for (auto& v : h) v = 125 + rng() % 5;
            for (int h = 0; h < kIndexHeads; ++h)
                weights[r * kIndexHeads + h] = (int(rng() % 2001) - 1000) * 0.0007f;
        }
    }
    ~Fixture() {
        for (void* p : allocations) CUDA(cudaFree(p));
        CUDA(cudaStreamDestroy(stream));
    }

    // Reference the teacher's independent max-pool, without using the
    // selector's block_score helper or its top-512 output.
    void check_block_row(int r, int len) {
        if (len < 16384) {
            assert(blocks[r] == 0);
            return;
        }
        const int last = (len - 1) / 8;
        auto* sc = ws.d_ord_scores + r * kMaxCtx;
        std::vector<uint32_t> maxima(last + 1);
        for (int i = 0; i < len; ++i) maxima[i / 8] = std::max(maxima[i / 8], sc[i]);
        maxima.back() = UINT32_MAX;
        std::vector<int> order(last + 1);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 2048, order.end(), [&](int a, int b) {
            return maxima[a] != maxima[b] ? maxima[a] > maxima[b] : a < b;
        });
        order.resize(2048);
        while (maxima[order.back()] <= 0x007fffffu) order.pop_back(); // ordered -inf
        std::sort(order.begin(), order.end());
        assert(blocks[r] == int(order.size()));
        assert(std::equal(order.begin(), order.end(), candidates + r * kCandidateTopKBlocks));
    }

    void check_l20() {
        constexpr int lengths[rows] = {16384, 16385, 65536, 131072, 262144, 524288, 1048544, kMaxCtx};
        auto exec = capture([&] {
            launch_l20_blocks(ws, pos, candidates, blocks, rows, kCandidateSourceLayer, 1, stream);
        });
        for (int mode = 0; mode < 3; ++mode) {
            for (int r = 0; r < rows; ++r) {
                pos[r] = lengths[r] - 1;
                uint32_t* sc = ws.d_ord_scores + r * kMaxCtx;
                std::fill_n(sc, kMaxCtx, UINT32_MAX);
                for (int i = 0; i <= pos[r]; ++i) {
                    const float score = mode == 0 ? -float(i) : (mode == 1 ? 0.f : -INFINITY);
                    uint32_t bits;
                    std::memcpy(&bits, &score, sizeof(bits));
                    sc[i] = cand::ordinal(bits);
                }
            }
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < rows; ++r) {
                check_block_row(r, lengths[r]);
                assert(blocks[r] == (mode == 2 ? 1 : 2048));
                const int* ids = candidates + r * kCandidateTopKBlocks;
                for (int i = 0; i < blocks[r] - 1; ++i) assert(ids[i] == i);
                assert(ids[blocks[r] - 1] == pos[r] / 8);
            }
        }
        CUDA(cudaGraphExecDestroy(exec));

        auto* proj = buffer<float>(kIndexHeads);
        proj[0] = 1.f + 1.f / 512.f;
        proj[1] = 1.f;
        proj[2] = 1.f + 3.f / 256.f;
        launch_scale_index_weights(proj, 1, stream);
        CUDA(cudaStreamSynchronize(stream));
        assert(proj[0] * 1024.f == 16.f && proj[1] * 1025.f == 16.015625f);
        assert(proj[2] == (1.f + 1.f / 64.f) / 64.f);
    }

    void check_prefill_l20() {
        constexpr int len[rows] = {512, 16383, 16384, 16385, 65536, 65537, 131072, 131073};
        std::iota(table + 3 * stride, table + 4 * stride, 0);
        std::fill_n(slots, rows, 0);
        for (int i = 0; i < rows; ++i) pos[i] = len[i] - 1;
        launch<kIndexTopK>(rows, 1, false, false);
        CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < rows; ++i) check_block_row(i, len[i]);
        std::vector<int> keys(top, top + rows * kIndexTopK);
        std::vector<int> ids(candidates, candidates + rows * kCandidateTopKBlocks);
        std::vector<int> sizes(blocks, blocks + rows);
        auto verify = [&] {
            CUDA(cudaStreamSynchronize(stream));
            assert(std::equal(keys.begin(), keys.end(), top));
            assert(std::equal(sizes.begin(), sizes.end(), blocks));
            for (int i = 0; i < rows; ++i) {
                const int start = i * kCandidateTopKBlocks;
                assert(std::equal(ids.begin() + start, ids.begin() + start + sizes[i], candidates + start));
            }
        };
        // Force scratch reuse across chunks with different causal tails.
        auto small = ws;
        small.max_M = 3;
        std::fill_n(blocks, rows, -1);
        launch_prefill_indexer_mxf4_chunked_radix(
            q, weights, slots, pos, table, pages, small, top, count, candidates, blocks,
            rows, len[rows - 1], kCandidateSourceLayer, 3, 1, stride, stream);
        verify();
        // Empty certificate storage is deliberate. L20 must bypass screening.
        std::fill_n(blocks, rows, -1);
        std::fill_n(candidates, rows * kCandidateTopKBlocks, -1);
        ds41::csa2_prune::Csa2PrefillCertWorkspace empty{};
        CUDA(ds41::csa2_prune::launch_prefill_indexer_mxf4_csa2_pruned(
            q, weights, slots, pos, table, pages, empty, top, count, candidates, blocks,
            rows, 0, len[rows - 1], kCandidateSourceLayer, 3, 1, stride, stream));
        verify();
    }

    // DS41_CSA2_SHARED_BIGM: one captured graph per row count, replayed for several splits of the rows
    // between slots, against an exhaustive scan with one query per CTA. The groups change in device
    // memory only. Short rows, copied pages, ragged tails and scores (bit for bit) are included.
    void check_grouped_decode() {
        using ds41::runtime::LctxQueryGroups;
        constexpr int max_m = kMaxVerifyRows, cap = 16; // the tile of a server above 131,072 positions
        auto* query = buffer<PackedIndexQuery>(max_m);
        auto* iw = buffer<float>(max_m * kIndexHeads);
        auto* ids = buffer<int>(max_m);
        auto* positions = buffer<int>(max_m);
        auto* result = buffer<int>(max_m * kIndexTopK);
        auto* sizes = buffer<int>(max_m);
        auto* cand_ids = buffer<int>(max_m * kCandidateTopKBlocks);
        auto* cand_sizes = buffer<int>(max_m);
        auto* groups = buffer<LctxQueryGroups>(ds41::runtime::kLctxMaxTiles);
        LctxDecodeIndexerWorkspace wide{};
        wide.max_M = cap;
        wide.max_c_len = kMaxCtx;
        wide.d_ord_scores = buffer<uint32_t>(size_t(cap) * kMaxCtx);
        wide.d_hist0 = buffer<uint32_t>(cap * kLctxRadixBins0);
        wide.d_hist1 = buffer<uint32_t>(cap * kLctxRadixBins1);
        wide.d_piv_ord = buffer<uint32_t>(cap * kLctxMaxPivCand);
        wide.d_piv_idx = buffer<int>(cap * kLctxMaxPivCand);
        wide.d_out_cnt = buffer<int>(cap);
        wide.d_piv_cnt = buffer<int>(cap);
        wide.d_blk_max = buffer<uint32_t>(size_t(cap) * (kMaxCtx / kCandidateBlockSize));
        for (int i = 0; i < max_m; ++i) {
            query[i] = q[i % rows];
            std::copy_n(weights + (i % rows) * kIndexHeads, kIndexHeads, iw + i * kIndexHeads);
        }
        auto slot_of = [](int layout, int i) {
            switch (layout) {
                case 0:  return 0;                        // one slot, groups of eight
                case 1:  return i % 3;                    // no neighbours to share with
                case 2:  return i / 6 % 3;                // four streams of six rows
                case 3:  return i < 32 ? i / 8 % 3 : (i / 3 + i / 11) % 3;
                case 4:  return i % 16 < 9 ? 1 : i % 3;   // a run of nine, then single rows
                default: return i < 4 ? 0 : (i % 2 == 0 ? 1 : 2); // skewed long slot 0 + short slots 1 & 2
            }
        };
        for (int layer : {2, 8, 14, kCandidateSourceLayer}) {
            const int src = layer == 2 ? 0 : layer == 8 ? 1 : layer == 14 ? 2 : 3;
            const int ratio = layer == kCandidateSourceLayer ? 1 : 2;
            for (int s = 0; s < 3; ++s) {
                int* pt = table + (s * kNumKvSources + src) * stride;
                for (int pg = 0; pg < stride; ++pg) pt[pg] = (pg + s * (pg % 5 == 0)) % stride;
            }
            for (int m : {9, 24, 45, max_m}) {
                auto run = [&](bool grouped) {
                    ds41::runtime::for_each_lctx_group_tile(m, cap, [&](int tile, int first, int n) {
                        launch_decode_indexer_mxf4_radix(
                            query + first, iw + first * kIndexHeads, ids + first, positions + first,
                            table, pages, wide, result + first * kIndexTopK, sizes + first,
                            cand_ids + first * kCandidateTopKBlocks, cand_sizes + first,
                            n, kMaxCtx, layer, src, ratio, stride, 0, 1, nullptr, nullptr,
                            stream, grouped, true, grouped ? 0 : 1, false, grouped, grouped ? groups + tile : nullptr);
                    });
                };
                auto exec = capture([&] { run(true); });
                for (int layout = 0; layout < 6; ++layout) {
                    for (int i = 0; i < m; ++i) {
                        ids[i] = (slot_of(layout, i) + (layout < 5 ? layout : 0)) % 3;
                        if (layout == 5) {
                            // Extreme mixed-context skew: slot 0 at ~128K (or kMaxCtx), slot 1 at 4K, slot 2 at 511.
                            const int c_long = std::min(131072 / ratio, kMaxCtx - 64);
                            const int c_len  = (ids[i] == 0) ? (c_long - i) : ((ids[i] == 1) ? (4096 / ratio) : 511);
                            positions[i] = c_len * ratio - 1;
                        } else {
                            positions[i] = (i % 13 == 0 ? 511 : 16385 + 64 * layout + i) * ratio - 1;
                        }
                    }
                    assert(ds41::runtime::pack_lctx_query_groups(
                               ids, m, cap, groups, ds41::runtime::kLctxMaxTiles, positions) ==
                           (m + cap - 1) / cap);
                    run(false);
                    CUDA(cudaStreamSynchronize(stream));
                    std::vector<int> ref(result, result + m * kIndexTopK), counts(sizes, sizes + m);
                    std::vector<int> ref_cand(cand_ids, cand_ids + m * kCandidateTopKBlocks);
                    std::vector<int> ref_sizes(cand_sizes, cand_sizes + m);
                    // The workspace keeps the scores of the last tile.
                    const int last = (m - 1) / cap * cap;
                    std::vector<std::vector<uint32_t>> scores;
                    for (int i = last; i < m; ++i) {
                        const uint32_t* sc = wide.d_ord_scores + size_t(i - last) * kMaxCtx;
                        scores.emplace_back(sc, sc + (positions[i] + 1) / ratio);
                    }
                    std::fill_n(result, m * kIndexTopK, -1);
                    std::fill_n(sizes, m, -1);
                    std::fill_n(cand_ids, m * kCandidateTopKBlocks, -1);
                    std::fill_n(cand_sizes, m, -1);
                    std::fill_n(wide.d_ord_scores, size_t(cap) * kMaxCtx, 0xdeadbeefu);
                    CUDA(cudaGraphLaunch(exec, stream));
                    CUDA(cudaStreamSynchronize(stream));
                    for (int i = 0; i < m; ++i) {
                        const int len = (positions[i] + 1) / ratio;
                        assert(sizes[i] == counts[i] && sizes[i] == std::min(kIndexTopK, len));
                        int off = i * kIndexTopK;
                        assert(std::equal(ref.data() + off, ref.data() + off + sizes[i], result + off));
                        if (layer == kCandidateSourceLayer) {
                            assert(cand_sizes[i] == ref_sizes[i] && cand_sizes[i] >= 0 && cand_sizes[i] <= kCandidateTopKBlocks);
                            off = i * kCandidateTopKBlocks;
                            assert(std::equal(ref_cand.data() + off, ref_cand.data() + off + cand_sizes[i], cand_ids + off));
                        }
                        if (i < last || len <= kIndexTopK) continue;
                        // Only rows with neighbours of their slot, on certified layers, may skip a
                        // page. A skipped key holds ordinal zero.
                        const LctxQueryGroups& tile = groups[last / cap];
                        int g = 0;
                        while (tile.first[g + 1] <= i - last) ++g;
                        const bool prunes = layer != kCandidateSourceLayer &&
                            ds41::runtime::lctx_group_prunes(tile.first[g + 1] - tile.first[g]);
                        const uint32_t* sc = wide.d_ord_scores + size_t(i - last) * kMaxCtx;
                        const auto& want = scores[i - last];
                        for (int k = 0; k < len; ++k)
                            assert(sc[k] == want[k] || (prunes && k >= kDecodeSeedKeys && sc[k] == 0u));
                    }
                }
                CUDA(cudaGraphExecDestroy(exec));
            }
        }
        // Launch cost per step for four streams of six rows, and for 64 rows that share nothing.
        for (int m : {24, 64}) {
            for (int i = 0; i < m; ++i) {
                ids[i] = m == 24 ? i / 6 % 3 : i % 3;
                positions[i] = 100000 + i;
            }
            ds41::runtime::pack_lctx_query_groups(ids, m, cap, groups, ds41::runtime::kLctxMaxTiles, positions);
            float ms[2]{};
            for (int grouped = 0; grouped < 2; ++grouped) {
                auto exec = capture([&] {
                    ds41::runtime::for_each_lctx_group_tile(m, cap, [&](int tile, int first, int n) {
                        launch_decode_indexer_mxf4_radix(
                            query + first, iw + first * kIndexHeads, ids + first, positions + first,
                            table, pages, wide, result + first * kIndexTopK, sizes + first,
                            cand_ids + first * kCandidateTopKBlocks, cand_sizes + first,
                            n, kMaxCtx / 2, 2, 0, 2, stride, 0, 1, nullptr, nullptr, stream, grouped != 0, true,
                            grouped ? 0 : 1, false, grouped != 0, grouped ? groups + tile : nullptr);
                    });
                });
                ms[grouped] = replay_ms(exec);
                CUDA(cudaGraphExecDestroy(exec));
            }
            std::printf("M%d L2 100K positions, ms/replay: per row %.6f grouped %.6f saved %+.6f\n",
                        m, ms[0], ms[1], ms[0] - ms[1]);
        }
    }

    void check_mixed_chunks() {
        constexpr int n = cand::radix_rows + 1;
        auto* query = buffer<PackedIndexQuery>(n);
        auto* iw = buffer<float>(n * kIndexHeads);
        auto* slot = buffer<int>(n);
        auto* position = buffer<int>(n);
        auto* ids = buffer<int>(n * kCandidateTopKBlocks);
        auto* num = buffer<int>(n);
        auto* result = buffer<int>(n * kIndexTopK);
        auto* size = buffer<int>(n);
        auto* scratch = buffer<int>(2 * cand::plane_words + 4);
        std::iota(table + 3 * stride, table + 4 * stride, 0);
        for (int i = 0; i < n; ++i) {
            query[i] = q[0];
            position[i] = i % 3 == 0 ? 65535 : (i % 3 == 1 ? 62 : 16382);
            if (i % 3 == 0) {
                num[i] = 2048;
                int* row = ids + i * kCandidateTopKBlocks;
                for (int b = 0; b < 2047; ++b) row[b] = b * 3;
                row[2047] = position[i] / 8;
            }
        }
        launch_cand_indexer_mxf4(query, iw, slot, position, table, pages, ids, num,
            nullptr, scratch + 2, nullptr, scratch + 2 + cand::plane_words,
            result, size, n, 3, 1, stride, stream);
        CUDA(cudaStreamSynchronize(stream));
        assert(!scratch[0] && !scratch[1] && !scratch[2 * cand::plane_words + 2] &&
               !scratch[2 * cand::plane_words + 3]);
        for (int i = 0; i < n; ++i) {
            assert(size[i] == std::min(position[i] + 1, kIndexTopK));
            for (int j = 0; j < size[i]; ++j)
                assert(result[i * kIndexTopK + j] == (num[i] ? (j / 8) * 24 + j % 8 : j));
        }
    }

    template<int K> void launch(int m, int ratio, bool shared, bool prune) {
        launch_decode_indexer_mxf4_radix<K>(
            q, weights, slots, pos, table, pages, ws, top, count, candidates, blocks,
            m, kMaxCtx, ratio == 1 ? kCandidateSourceLayer : 2, ratio == 1 ? 3 : 0,
            ratio, stride, 0, 1, nullptr, nullptr, stream, shared, true, 0, shared, prune);
    }

    template<class Launch> cudaGraphExec_t capture(Launch launch_graph) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch_graph();
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiate(&exec, graph, 0));
        CUDA(cudaGraphDestroy(graph));
        return exec;
    }

    float replay_ms(cudaGraphExec_t exec) {
        constexpr int iters = 100;
        cudaEvent_t start{}, stop{};
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
        for (int i = 0; i < 5; ++i) CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < iters; ++i) CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaEventRecord(stop, stream));
        CUDA(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        CUDA(cudaEventDestroy(start));
        CUDA(cudaEventDestroy(stop));
        return ms / iters;
    }

    // Same physical prefix, distinct writable tails. Compare outputs on
    // the timed data as well as on the changing-length replay suite.
    void benchmark(int n, bool skew) {
        constexpr int m = 6;
        for (int r = 0; r < m; ++r) {
            slots[r] = r % 3;
            pos[r] = n - m + r;
            int* pt = table + (slots[r] * kNumKvSources + 3) * stride;
            std::iota(pt, pt + n / 64, 0);
            if (slots[r]) pt[n / 64 - 1] = stride + slots[r] - 1;
        }
        if (skew) {
            uniform_queries(1.f);
            for (int pg = 0; pg < n / 64; ++pg) {
                std::memset(pages[pg].values, pg >= 8 && pg < 32 ? 0 : 0x22, sizeof(pages[pg].values));
                std::memset(pages[pg].scales, pg < 32 ? 127 : 104, sizeof(pages[pg].scales));
            }
        }
        float ms[3]{};
        std::vector<int> ref;
        for (int mode = 0; mode < 3; ++mode) {
            auto exec = capture([&] { launch<kIndexTopK>(m, 1, mode != 0, mode == 2); });
            ms[mode] = replay_ms(exec);
            if (!mode) ref.assign(top, top + m * kIndexTopK);
            else assert(std::equal(ref.begin(), ref.end(), top));
            CUDA(cudaGraphExecDestroy(exec));
        }
        int skipped = 0;
        for (int r = 0; r < m; ++r) {
            auto* p = ws.d_ord_scores + r * kMaxCtx;
            skipped += std::count(p, p + pos[r] + 1, 0u);
        }
        assert(skipped == 0); // L20 must never use the key-only pruning certificate.
        std::printf("M6 %s %d keys, skipped %d keys, ms/replay: independent %.6f shared %.6f "
                    "cert %.6f shared-minus-cert %+.6f\n", skew ? "mixed seeds" : "random",
                    n, skipped, ms[0], ms[1], ms[2], ms[1] - ms[2]);
    }

    // Compare every visible candidate score with an independent full
    // QG=1 scan, then compare the canonical outputs with the original tree.
    void check_candidates(int m, bool ties) {
        const int splits = std::min(8, 48 / m);
        const int na = m * splits * kIndexTopK, nb = m * ((splits + 1) / 2) * kIndexTopK;
        auto *va = buffer<float>(na), *vb = buffer<float>(nb);
        auto *ia = buffer<int>(m * cand::stride_a), *ib = buffer<int>(m * cand::stride_b);
        if (ties) uniform_queries(0.f);
        auto tree = capture([&] {
            lctx_csa2_indexer_cand_mxf4_kernel<false><<<dim3(splits, m), 256, 0, stream>>>(
                q, weights, slots, pos, table, pages, candidates, blocks, va, ia, top, count,
                m, 3, 1, stride, splits);
            launch_split_tree_merge_top512(va, ia, vb, ib, pos, top, count, nullptr, nullptr,
                                           m, 24, 1, splits, stream);
        });
        auto radix = capture([&] {
            launch_cand_indexer_mxf4(q, weights, slots, pos, table, pages, candidates, blocks,
                va, ia, vb, ib, top, count, m, 3, 1, stride, stream);
        });
        for (int n : {16385, 131072, 65536}) {
            for (int r = 0; r < m; ++r) {
                slots[r] = r % 3;
                pos[r] = n == 16385 ? n + r - 1 : n - 1 - r;
                int* pt = table + (slots[r] * kNumKvSources + 3) * stride;
                for (int pg = 0; pg <= pos[r] / 64; ++pg) pt[pg] = (pg + slots[r] * 19) % stride;
            }
            launch<kIndexTopK>(m, 1, false, false);
            CUDA(cudaStreamSynchronize(stream));
            for (int r = 0; r < m; ++r) {
                check_block_row(r, pos[r] + 1);
                assert(blocks[r] == 2048);
            }
            CUDA(cudaGraphLaunch(tree, stream));
            CUDA(cudaStreamSynchronize(stream));
            std::vector<int> ref(top, top + m * kIndexTopK);
            std::fill_n(top, m * kIndexTopK, -1);
            std::fill_n(count, m, -1);
            CUDA(cudaGraphLaunch(radix, stream));
            CUDA(cudaStreamSynchronize(stream));
            assert(std::equal(ref.begin(), ref.end(), top));
            for (int r = 0; r < m; ++r) {
                assert(count[r] == kIndexTopK);
                const int* row = candidates + r * kCandidateTopKBlocks;
                std::vector<int> order;
                auto* sc = ws.d_ord_scores + r * kMaxCtx;
                for (int i = 0; i < blocks[r] * 8; ++i) {
                    const int key = row[i / 8] * 8 + i % 8;
                    if (key > pos[r]) continue;
                    order.push_back(key);
                    if (cand::visible(blocks[r], pos[r] + 1) > kIndexTopK) {
                        const uint32_t ord = i < cand::stride_a ? ia[r * cand::stride_a + i]
                            : ib[r * cand::stride_b + i - cand::stride_a];
                        assert(ord == sc[key]);
                    }
                }
                std::partial_sort(order.begin(), order.begin() + kIndexTopK, order.end(), [&](int x, int y) {
                    return sc[x] == sc[y] ? x < y : sc[x] > sc[y];
                });
                order.resize(kIndexTopK);
                std::sort(order.begin(), order.end());
                assert(std::equal(order.begin(), order.end(), top + r * kIndexTopK));
            }
        }
        const float baseline = replay_ms(tree);
        const float optimized = replay_ms(radix);
        std::printf("M%d 64K candidates %s, ms/replay: tree %.6f radix %.6f saved %+.6f\n",
                    m, ties ? "ties" : "random", baseline, optimized, baseline - optimized);
        CUDA(cudaGraphExecDestroy(tree));
        CUDA(cudaGraphExecDestroy(radix));
    }

    // Run the previous load schedule and the public BINV dispatch with
    // identical operands. Compare FP32 state before rounding as well.
    void check_attention() {
        constexpr int h = kHeadsPerRank, splits = 3, dim = kHeadDim;
        constexpr int elements = rows * h * dim;
        auto* query = buffer<__nv_bfloat16>(elements);
        auto* ring = buffer<__nv_bfloat16>(kSwaWindow * dim);
        auto* cur = buffer<__nv_bfloat16>(rows * dim);
        auto* prev = buffer<int>(rows * kSwaWindow);
        auto* sink = buffer<float>(h);
        auto* freq = buffer<float>(32);
        auto* phys = buffer<int>(rows * kIndexTopK);
        auto* kv = buffer<uint8_t>(65536 * kKvEntryBytes);
        auto* out = buffer<uint8_t>(elements);
        auto* scales = buffer<uint8_t>(elements / 32);
        auto* so = buffer<float>(elements * splits);
        auto* ml = buffer<float>(rows * h * splits * 2);
        std::mt19937 rng(37);
        auto fill = [&](auto* p, int n) {
            for (int i = 0; i < n; ++i) p[i] = __float2bfloat16_rn((int(rng() % 129) - 64) / 128.f);
        };
        fill(query, elements);
        fill(ring, kSwaWindow * dim);
        fill(cur, rows * dim);
        for (int i = 0; i < 32; ++i) freq[i] = 0.0001f * (i + 1);
        for (int i = 0; i < 65536; ++i) {
            auto* p = kv + i * kKvEntryBytes;
            for (int j = 0; j < 256; ++j) p[j] = rng();
            for (int j = 256; j < kKvEntryBytes; ++j) p[j] = 24 + rng() % 24;
        }
        for (int i = 0; i < 1024; ++i) table[3 * stride + i] = (i * 73) % 1024;
        for (int m = 4; m <= rows; ++m) for (int n : {16384, 65536}) {
            for (int r = 0; r < m; ++r) {
                slots[r] = 0;
                pos[r] = n - m + r;
                count[r] = kIndexTopK - r;
                for (int i = 0; i < kSwaWindow; ++i)
                    prev[r * kSwaWindow + i] = r + i - (kSwaWindow - 1);
                for (int j = 0; j < kIndexTopK; ++j) {
                    const int i = r * kIndexTopK + j;
                    const int key = j * (n / kIndexTopK);
                    top[i] = key;
                    phys[i] = table[3 * stride + (key >> 6)] * 64 + (key & 63);
                }
            }
            const int hpc = m == 4 ? 4 : 8;
            for (bool resolved : {false, true}) {
                const int* ids = resolved ? phys : nullptr;
                auto old = [&](auto heads) {
                    constexpr int hp = decltype(heads)::value;
                    constexpr size_t smem = p17g::decode_attn_smem_bytes(hp);
                    lctx_csa2_flash_decode_cqsp_splitk_kernel<false, hp, false>
                        <<<dim3(splits, h / hp, m), 128, smem, stream>>>(
                            query, cur, ring, prev, kv, nullptr, table, top, count, ids, slots, pos,
                            sink, pack::DTYPE_F32, freq, nullptr, out, scales, so, ml, 0.04419417f,
                            m, h, 0, 0, 1, 3, 1, stride, splits);
                    lctx_csa2_flash_split_merge_kernel<<<dim3(h, m), 128, 0, stream>>>(
                        so, ml, nullptr, m, h, splits, pos, freq, out, scales);
                };
                auto base = capture([&] {
                    if (hpc == 4) old(std::integral_constant<int, 4>{});
                    else old(std::integral_constant<int, 8>{});
                });
                auto opt = capture([&] {
                    launch_flash_decode_cqsp_splitk<false>(
                        query, cur, ring, prev, kv, nullptr, table, top, count, ids, slots, pos,
                        sink, pack::DTYPE_F32, freq, nullptr, out, scales, so, ml, 0.04419417f,
                        m, h, 0, 0, 1, 3, 1, stride, n - 1, splits, stream, -1, nullptr, hpc);
                });
                const float t0 = replay_ms(base);
                const int size = m * h * dim;
                std::vector<float> state(so, so + size * splits), stats(ml, ml + m * h * splits * 2);
                std::vector<uint8_t> values(out, out + size), factors(scales, scales + size / 32);
                std::memset(so, 0xff, state.size() * sizeof(float));
                std::memset(ml, 0xff, stats.size() * sizeof(float));
                std::memset(out, 0xff, size);
                std::memset(scales, 0xff, size / 32);
                const float t1 = replay_ms(opt);
                assert(!std::memcmp(state.data(), so, state.size() * sizeof(float)));
                assert(!std::memcmp(stats.data(), ml, stats.size() * sizeof(float)));
                assert(!std::memcmp(values.data(), out, size));
                assert(!std::memcmp(factors.data(), scales, size / 32));
                std::printf("M%d %d BINV attention resolved=%d ms/replay: old %.6f warp %.6f saved %+.6f\n",
                            m, n, int(resolved), t0, t1, t0 - t1);
                CUDA(cudaGraphExecDestroy(base));
                CUDA(cudaGraphExecDestroy(opt));
            }
        }
    }

    void uniform_queries(float weight) {
        for (int r = 0; r < rows; ++r) {
            std::memset(q[r].values, 0x22, sizeof(q[r].values));
            std::memset(q[r].scales, 127, sizeof(q[r].scales));
        }
        std::fill_n(weights, rows * kIndexHeads, weight);
    }

    // The eager TP4 path must seed and index scores relative to each
    // rank's origin. Exercise the local sorted (score, index) pairs before
    // the unchanged all-gather and merge.
    void check_ranks() {
        constexpr int m = 6, n = 65536, local = n / 4;
        uniform_queries(1.f);
        auto* values = buffer<float>(m * kIndexTopK);
        std::iota(table + 3 * stride, table + 4 * stride, 0);
        std::fill_n(slots, m, 0);
        for (int r = 0; r < m; ++r) pos[r] = n - m + r;
        for (int rank = 0; rank < 4; ++rank) {
            for (int i = 0; i < local / 64; ++i) {
                auto& page = pages[rank * (local / 64) + i];
                std::memset(page.scales, i < kDecodeSeedKeys / 64 ? 127 : 104, sizeof(page.scales));
                std::memset(page.values, 0x22, sizeof(page.values));
            }
            auto score = [&](int layer, bool shared, bool prune) {
                launch_decode_indexer_mxf4_radix(
                    q, weights, slots, pos, table, pages, ws, nullptr, nullptr, nullptr, nullptr,
                    m, n, layer, 3, 1, stride, rank, 4, values, top, stream,
                    shared, false, 0, false, prune);
                CUDA(cudaStreamSynchronize(stream));
            };
            score(kCandidateSourceLayer, false, false);
            const std::vector<int> ref(top, top + m * kIndexTopK);
            const std::vector<float> scores(values, values + m * kIndexTopK);
            for (bool shared : {true, false}) {
                for (int layer : {14, kCandidateSourceLayer}) {
                    score(layer, shared, true);
                    assert(std::equal(ref.begin(), ref.end(), top));
                    assert(std::memcmp(scores.data(), values, scores.size() * sizeof(float)) == 0);
                    assert((ws.d_ord_scores[kDecodeSeedKeys] == 0) == (layer != kCandidateSourceLayer));
                }
                for (int i = 0; i < kIndexTopK; ++i) assert(top[i] == rank * local + i);
            }
        }
    }

    // Reuse a single pair of graphs over changes to lengths, slot layout,
    // COW destinations and data. Compare against both QG=1 and a CPU sort
    // of the exhaustive GPU scores, including the canonical index order.
    template<int K> void replay(int m, int ratio, bool synthetic) {
        cudaGraphExec_t exec[2]{};
        for (int mode = 0; mode < 2; ++mode) {
            cudaGraph_t graph{};
            CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch<K>(m, ratio, true, mode == 1);
            CUDA(cudaStreamEndCapture(stream, &graph));
            CUDA(cudaGraphInstantiate(&exec[mode], graph, 0));
            CUDA(cudaGraphDestroy(graph));
        }
        auto run = [&](int n, int layout, int scenario) {
            for (int slot = 0; slot < 3; ++slot) {
                int* pt = table + (slot * kNumKvSources + (ratio == 1 ? 3 : 0)) * stride;
                for (int pg = 0; pg < stride; ++pg) {
                    const bool cow = pg == (n - 1) / 64 || pg % 17 == 3;
                    pt[pg] = !slot || !cow ? pg : stride + slot - 1;
                    if (layout == 2) pt[pg] = (pg + slot) % stride;
                }
            }
            for (int r = 0; r < m; ++r) {
                slots[r] = layout ? r % 3 : 0;
                const int len = layout && r == 3 ? 63 : std::min(n + r, kMaxCtx);
                pos[r] = len * ratio - 1;
            }
            if (synthetic) {
                for (int pg = 0; pg < (n + m + 62) / 64; ++pg) {
                    auto& page = pages[pg];
                    std::memset(page.values, 0x22, sizeof(page.values));
                    if (scenario == 4 && pg >= 8 && pg < 32)
                        std::memset(page.values, 0, sizeof(page.values));
                    const bool cold = (scenario == 1 || scenario == 4) && pg >= 32;
                    std::memset(page.scales, cold ? 104 : 127, sizeof(page.scales));
                    if (scenario == 1 && pg == 33) page.scales[63][3] = 132;
                    // Same first radix bin, exactly K scores in the winning bin.
                    if (scenario == 3 && pg < K / 64)
                        for (auto& key : page.values) key[0] = 0x23;
                }
                uniform_queries(scenario == 2 ? -1.f : 1.f);
                // Private pages stay hot even when the shared prefix is cold.
                for (int id : {stride, stride + 1}) {
                    std::memset(pages[id].values, 0x44, sizeof(pages[id].values));
                    std::memset(pages[id].scales, 127, sizeof(pages[id].scales));
                }
            }
            const int width = std::min(n + m + 16, kMaxCtx);
            auto clear = [&]() {
                for (int r = 0; r < m; ++r)
                    std::fill_n(ws.d_ord_scores + r * kMaxCtx, width, UINT32_MAX);
                std::fill_n(top, m * K, -1);
                std::fill_n(count, m, -1);
                std::fill_n(blocks, m, -1);
                std::fill_n(candidates, m * kCandidateTopKBlocks, -1);
            };
            clear();
            launch<K>(m, ratio, false, false);
            CUDA(cudaStreamSynchronize(stream));
            std::vector<uint32_t> ref(m * width);
            std::vector<int> result(top, top + m * K), cand(candidates, candidates + m * kCandidateTopKBlocks);
            std::vector<int> num(blocks, blocks + m);
            for (int r = 0; r < m; ++r) {
                const int len = (pos[r] + 1) / ratio;
                if (ratio == 1) check_block_row(r, len);
                auto* sc = ws.d_ord_scores + r * kMaxCtx;
                std::copy_n(sc, width, ref.data() + r * width);
                assert(count[r] == std::min(len, K));
                std::vector<int> order(len);
                std::iota(order.begin(), order.end(), 0);
                if (len > K) {
                    std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) {
                        return sc[a] != sc[b] ? sc[a] > sc[b] : a < b;
                    });
                    order.resize(K);
                    std::sort(order.begin(), order.end());
                }
                assert(std::equal(order.begin(), order.end(), result.begin() + r * K));
            }
            for (int mode = 0; mode < 2; ++mode) {
                clear();
                CUDA(cudaGraphLaunch(exec[mode], stream));
                CUDA(cudaStreamSynchronize(stream));
                assert(std::equal(result.begin(), result.end(), top));
                assert(std::equal(num.begin(), num.end(), blocks));
                assert(std::equal(cand.begin(), cand.end(), candidates));
                int skipped = 0;
                for (int r = 0; r < m; ++r) {
                    const int len = (pos[r] + 1) / ratio;
                    assert(count[r] == std::min(len, K));
                    const uint32_t* sc = ws.d_ord_scores + r * kMaxCtx;
                    for (int i = 0; i < width; ++i) {
                        if (i >= len || len <= K) assert(sc[i] == UINT32_MAX);
                        if (mode && sc[i] == 0) {
                            assert(ratio != 1);
                            assert(i >= kDecodeSeedKeys && i / 64 < len / 64);
                            ++skipped;
                        } else assert(sc[i] == ref[r * width + i]);
                    }
                    for (int j = 0; j < count[r]; ++j) {
                        const int key = top[r * K + j];
                        assert(sc[key] == ref[r * width + key]);
                    }
                }
                if (synthetic) {
                    const bool can_skip = ratio != 1 && (scenario == 1 || (scenario == 4 && K == kIndexTopK));
                    assert((skipped > 0) == (mode == 1 && can_skip));
                }
            }
        };
        if (synthetic) {
            for (int scenario : {1, 2, 3, 0}) run(16384, 0, scenario);
            run(16384, 1, 1);
            for (int n : {65536, 131072}) {
                run(n, 1, 1);
                run(n, 0, 4);
                run(n, 0, 0);
            }
        } else {
            for (int n : {63,64,65,511,512,513,2047,2048,2049,16384,16385,65536,131072})
                for (int layout : {0, 1, 2}) run(n, layout, 0);
            if (m == rows && ratio == 1) run(kMaxCtx, 1, 0);
        }
        for (auto e : exec) CUDA(cudaGraphExecDestroy(e));
    }
};
} // namespace

int main() {
    Fixture f;
    f.check_grouped_decode();
    f.check_l20();
    f.check_prefill_l20();
    f.check_mixed_chunks();
    for (int m = 1; m <= rows; ++m) {
        for (int ratio : {1, 2}) {
            f.replay<kIndexTopK>(m, ratio, false);
            f.replay<kDecodeSeedKeys>(m, ratio, false);
        }
    }
    for (int n : {16384, 65536, 131072}) f.benchmark(n, false);
    for (bool ties : {false, true}) for (int m = 4; m <= 8; ++m) f.check_candidates(m, ties);
    for (int n : {16384, 65536, 131072}) f.benchmark(n, true);
    for (int m : {1, 6, 8}) {
        f.replay<kIndexTopK>(m, 1, true);
        f.replay<kIndexTopK>(m, 2, true);
        f.replay<kDecodeSeedKeys>(m, 1, true);
    }
    f.check_ranks();
    f.check_attention();
    std::puts("P33D/P37C MXFP4 graph replay, top-512/2048 and BINV attention parity PASS");
}
