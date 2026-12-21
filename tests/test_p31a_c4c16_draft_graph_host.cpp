#include "ds41_decode_graph.hpp"
#include "ds41_predraft_compact.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>

namespace {
using namespace ds41::runtime;
using namespace ds41::predraft_p27d;
struct Destroy {
    void operator()(int handle) const { assert(handle > 0); }
};
using Decode = SpeculativeDecodeGraphCacheT<int, Destroy>;
using Draft = DsparkFullGraphCacheT<DsparkFullGraphKey, DsparkFullGraphKeyHash, int, Destroy>;

void grouped_decode_tiles() {
    static_assert(!csa2_shared_decode(true, false, 8));
    static_assert(!csa2_shared_decode(false, false, 192));
    static_assert(!csa2_shared_decode(true, true, 192));
    static_assert(!csa2_shared_decode(true, false, 193));
    static_assert(csa2_cert_layer(2) && csa2_cert_layer(8) && csa2_cert_layer(14));
    static_assert(!csa2_cert_layer(20) && !csa2_cert_layer(24));
    for (int m = 9; m <= 192; ++m) {
        assert(csa2_shared_decode(true, false, m));
        for (int pattern = 0; pattern < 5; ++pattern) {
            std::vector<int32_t> slots(m);
            for (int i = 0; i < m; ++i)
                slots[i] = pattern == 0 ? 1 : pattern == 1 ? i % 3 :
                           pattern == 2 ? i / 3 : pattern == 3 ? (i / 9) % 4 : (i / 5 + i / 7) % 16;
            for (int cap : {1, 8, 16, 32, 64}) {
                int next = 0, groups_seen = 0;
                for_each_lctx_grouped_tile(slots.data(), m, cap, [&](int first, int n, LctxQueryGroups g) {
                    assert(first == next && n > 0 && n <= cap && n <= 32);
                    assert(g.count > 0 && g.count <= n && g.offsets[g.count] == n);
                    assert(g.width == 1 || g.width == 2 || g.width == 4 || g.width == 8);
                    for (int j = 0; j < g.count; ++j) {
                        ++groups_seen;
                        int lo = first + g.offsets[j], hi = first + g.offsets[j+1];
                        assert(lo == next && lo < hi && hi - lo <= g.width && hi <= m);
                        while (next < hi) {
                            assert(slots[next] == slots[lo]);
                            ++next;
                        }
                    }
                });
                assert(next == m);
                if (cap >= 8 && pattern == 2) assert(groups_seen == (m + 2) / 3);
            }
        }
    }

    // Same physical IDs can have different run layouts on graph replay.
    // Changes in any mask word must distinguish captures even in segment C.
    std::vector<int32_t> slots(192, 0);
    DecodeGraphKey key{};
    key.M = 192;
    key.longctx_flags = 7;
    for (int boundary : {1, 63, 64, 127, 128, 191}) {
        std::fill(slots.begin(), slots.end(), 0);
        std::fill(slots.begin() + boundary, slots.end(), 1);
        auto other = key;
        other.lctx_runs = lctx_run_mask(slots.data(), key.M);
        assert(other.lctx_runs[boundary/64] == (uint64_t{1} << (boundary%64)));
        assert(!(key == other));
        for (auto& s : slots) s += 4;
        assert(other.lctx_runs == lctx_run_mask(slots.data(), key.M));
        assert(make_decode_graph_segment_key(key, kDecodeGraphSegmentA, 0) ==
               make_decode_graph_segment_key(other, kDecodeGraphSegmentA, 0));
        assert(!(make_decode_graph_segment_key(key, kDecodeGraphSegmentC, 0) ==
                 make_decode_graph_segment_key(other, kDecodeGraphSegmentC, 0)));
    }
}

void decode_windows() {
    Decode cache;
    struct Window { int batch, low, high; };
    for (Window w : {Window{4,9,12}, Window{8,16,20}, Window{16,29,40}}) {
        for (int pos : {256, 768, 1300}) {
            for (int pass = 0; pass < 2; ++pass) {
                const auto before = cache.stats();
                for (int step = 0; step < 16; ++step) {
                    const int m = w.low + step % (w.high - w.low + 1);
                    std::vector<int32_t> slots;
                    for (int b = 0; b < w.batch; ++b) {
                        const int count = m / w.batch + ((b + step + pass) % w.batch < m % w.batch);
                        slots.insert(slots.end(), count, (b + pass) % w.batch);
                    }
                    assert(static_cast<int>(slots.size()) == m);
                    for (int cap : {16,32}) {
                        int covered = 0;
                        for_each_lctx_decode_launch(slots.data(), m, cap,
                            use_independent_lctx_queries(true, false), [&](int first, int n, int group) {
                                assert(first == covered && group == 1 && n == std::min(cap, m-first));
                                covered += n;
                            });
                        assert(covered == m);
                    }
                    DecodeGraphKey k{};
                    k.M = m;
                    k.generation = cache.generation();
                    k.has_spec_snapshot = 1;
                    k.short_idx_skip = decode_short_idx_skip_mask(pos, true);
                    k.lctx_runs = lctx_decode_graph_mask(true, false, k.short_idx_skip);
                    k.do_head = k.keep_full_logits = 1;
                    for (int seg = 1; seg <= 3; ++seg) {
                        const auto key = make_decode_graph_segment_key(k, seg, 3);
                        assert(key.lctx_runs[0] == ((seg == 3 && pos > 511) || (seg == 2 && pos > 1024)));
                        int exec = 0;
                        if (cache.find(key, exec)) assert(exec == m * 10 + seg);
                        else if (cache.should_capture_on_miss(key)) cache.insert(key, m * 10 + seg);
                        else cache.record_eager_fallback();
                    }
                }
                const auto after = cache.stats();
                assert(after.eager_fallbacks == 0 && after.evictions == 0);
                if (pass) assert(after.hits == before.hits + 48 && after.captures == before.captures);
            }
        }
    }
    assert(cache.stats().cached_entries == 21 * (1 + 2 + 3));
    assert(!use_independent_lctx_queries(true, true) && !use_independent_lctx_queries(false, false));
    int32_t slots[] = {7,7,9,9,9};
    int calls = 0;
    for_each_lctx_decode_launch(slots, 5, 16, false, [&](int first, int rows, int group) {
        assert((first == 0 && rows == 2 && group == 2) || (first == 2 && rows == 3 && group == 4));
        ++calls;
    });
    assert(calls == 2);
}

void eviction() {
    Decode cache({}, 2);
    DecodeGraphKey k{};
    k.M = 35;
    k.generation = cache.generation();
    k.has_spec_snapshot = 1;
    auto drain = k;
    drain.has_spec_snapshot = 0;
    auto fork = k;
    fork.has_spec_snapshot = 2;
    DecodeGraphCacheT<int, Destroy> canonical;
    for (int step = 0; step < 2; ++step) {
        for (int seg = 1; seg <= 3; ++seg) {
            assert(!canonical.should_capture_on_miss(make_decode_graph_segment_key(k, seg, 3)));
            canonical.record_eager_fallback();
        }
    }
    assert(canonical.stats().eager_fallbacks == 6);
    cache.set_strict_buckets(true);
    assert(!cache.should_capture_on_miss(k));
    cache.set_strict_buckets(false);
    assert(cache.should_capture_on_miss(k));
    cache.insert(k, 1);
    assert(!cache.should_capture_on_miss(drain) && !cache.should_capture_on_miss(drain));
    assert(cache.should_capture_on_miss(drain));
    cache.insert(drain, 2);
    assert(cache.should_capture_on_miss(fork));
    cache.insert(fork, 3);
    int h = 0;
    assert(!cache.find(drain, h) && cache.find(k, h) && h == 1 && cache.find(fork, h) && h == 3);
    cache.invalidate_all();
    assert(!cache.find(k, h) && !cache.should_capture_on_miss(k));
}

void draft_shapes() {
    Draft cache({}, Draft::kCompactCapacity, Draft::kCompactBatchLimit);
    DsparkFullGraphKey key{};
    key.has_conf = key.use_int8 = key.ring_mode = 1;
    int h = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int b = 1; b <= 16; ++b) {
            for (int k = 1; k <= 8; ++k) {
                key.B = b;
                key.K = k;
                key.blk = resolve_dspark_body_blk(b, k, false, 0, 2048);
                if (pass) assert(cache.find(key, h) && h == b * 10 + k);
                else {
                    assert(!cache.find(key, h) && cache.should_capture_on_miss(key, b));
                    cache.insert(key, b, b * 10 + k);
                }
            }
        }
    }
    assert(cache.hits() == 128 && cache.evictions() == 0);
    for (int i = 0; i < 4; ++i) {
        auto changed = key;
        if (i == 0) ++changed.blk;
        if (i == 1) changed.commit_bucket = 8;
        if (i == 2) changed.has_conf = 0;
        if (i == 3) ++changed.scratch_gen;
        assert(!cache.find(changed, h));
    }
    auto failed = key;
    failed.commit_bucket = 16;
    cache.record_capture_failure(failed);
    assert(!cache.should_capture_on_miss(failed, failed.B));
    assert(cache.find(key, h));
    auto other = failed;
    --other.B;
    assert(cache.should_capture_on_miss(other, other.B));
    cache.clear();
    assert(cache.should_capture_on_miss(failed, failed.B));
    DsparkFullGraphCacheT<uint64_t, std::hash<uint64_t>, int, Destroy> body({}, 32, 16);
    for (int i = 1; i <= 40; ++i) {
        assert(body.should_capture_on_miss(i, 7));
        body.insert(i, 7, i);
    }
    assert(body.evictions() == 8 && !body.find(8, h) && body.find(40, h) && h == 40);
    DsparkStepProfile p{};
    const uint64_t ns[] = {10,1000010,4000010,6000010,7000010};
    p.add_chunk(ns, true);
    p.add_chunk(ns, false);
    assert(p.chunks == 2 && p.prep_ms == 1 && p.body_ms == 3 && p.head_ms == 4 && p.roll_ms == 2);
}

void binv() {
    // Change the peer with the largest K without recapturing. The packed
    // length must preserve all 128 SWA rows and exactly the solo draft keys.
    for (int batch_k = 1; batch_k <= 8; ++batch_k) {
        const int blk = resolve_dspark_body_blk(8, batch_k, false, 0, 2048);
        for (int count = 0; count <= 128; ++count) {
            assert(unpack_dspark_window(count, blk).extent == blk);
            for (int own_k = 1; own_k <= batch_k; ++own_k) {
                const auto win = unpack_dspark_window(pack_dspark_window(count, blk, own_k), blk);
                assert(win.count == count);
                assert(win.extent == resolve_dspark_body_blk(1, own_k, false, 0, 2048));
                assert(unpack_dspark_window(pack_dspark_window(count, 5, own_k), 5).extent == 5);
            }
        }
    }
    for (int b : {4,8,16}) {
        std::vector<PreDraftSlotInput> slots(b);
        std::vector<DsparkArgmaxPackHost> gathered(4*b);
        for (int i = 0; i < b; ++i) {
            auto& s = slots[i];
            s.next_pos = 32;
            s.max_model_len = 4096;
            s.remaining_tokens = i == 0 ? 1 : 8*i;
            s.max_tokens = 128;
            s.base_k_cap = 1 + i % 5;
            for (int r = 0; r < 4; ++r)
                gathered[r*b+i] = {i + 0.125, 100*i + 3-r, (r+i)*0.125f};
        }
        PreDraftCompactionPlan group;
        compute_predraft_compaction_plan(slots.data(), b, 5, true, true, true, 2, {}, group);
        assert(group.eligible_slots == b-1 && group.dspark_rows_after == (b-1)*5);
        for (int i = 0; i < b; ++i) {
            PreDraftCompactionPlan solo;
            compute_predraft_compaction_plan(&slots[i], 1, 5, true, true, true, 2, {}, solo);
            assert(group.effective_k_cap[i] == solo.effective_k_cap[0]);
            DsparkArgmaxPackHost one[4];
            for (int r = 0; r < 4; ++r) one[r] = gathered[r*b+i];
            for (int r = 0; r < 4; ++r) {
                const auto a = dspark_reduce4_argmax_host(one, 1, 0, r);
                const auto c = dspark_reduce4_argmax_host(gathered.data(), b, i, r);
                assert(a.token_id == 100*i && std::memcmp(&a, &c, sizeof(a)) == 0);
            }
        }
    }
}
} // namespace

int main() {
    grouped_decode_tiles();
    decode_windows();
    eviction();
    draft_shapes();
    binv();
    std::puts("Pass 31A draft and decode graph host tests passed");
}
