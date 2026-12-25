#include "ds41_dspark_gumbel_1ag.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_tp_policy.hpp"

#include <cassert>
#include <cstdio>
#include <random>

using namespace ds41;
namespace sl = gumbel_1ag;
namespace gt = gumbel_top8;
namespace wire = prefill_p16l;
constexpr int V = kVocabSize / kWorldSize;

static void gates() {
    unsetenv("DS41_DSPARK_GUMBEL_1AG");
    assert(!sl::enabled());
    setenv("DS41_DSPARK_GUMBEL_1AG", "1", 1);
    assert(sl::enabled());
    setenv("DS41_DSPARK_GUMBEL_1AG", "0", 1);
    assert(!sl::enabled());
    static_assert(sl::rank_bytes(5, V) == 87040 && sl::rank_bytes(5, 2*V) == 2*87040);
    // Whole shards only: four ranks, two ranks, and neither three ranks nor one.
    for (int w = 1; w <= 4; ++w) {
        const int vocab = kVocabSize / w;
        assert(sl::shards_per_rank(vocab) == (w == 4 ? 1 : w == 2 ? 2 : 0));
        assert(sl::eligible(true,true,false,true,true,false,false,false,false,1,5,256,vocab) == (w == 2 || w == 4));
        // The gate of the runtime and the table agree on where the exchange runs.
        assert(tp::tp_feature_policy(w).gumbel_1ag == (sl::shards_per_rank(vocab) > 0));
    }
    assert(!sl::shards_per_rank(0) && !sl::shards_per_rank(-V) && !sl::shards_per_rank(V + 1) && !sl::shards_per_rank(3*V));
    for (int i = -1; i < 9; ++i) {
        assert(sl::eligible(i != 0, i != 1, i == 2, i != 3, i != 4, i == 5,
                            i == 6, i == 7, i == 8, 1, 5, 256, V) == (i == -1));
    }
    for (int k = 0; k <= 9; ++k)
        for (int b : {1, 2})
            for (int d : {128, 256})
                assert(sl::eligible(true,true,false,true,true,false,false,false,false,b,k,d,V)
                       == (b == 1 && d == 256 && k >= 2 && k <= 8));
}

static void shortlist() {
    assert(!sl::key(NAN, 1) && !sl::key(INFINITY, 2) && !sl::key(-INFINITY, 3));
    assert(sl::key(0.f, 4) == sl::key(-0.f, 4));
    assert(sl::key(-1.f, 4) > sl::key(-1.f, 5));
    std::vector<uint64_t> all;
    std::mt19937 rng(42);
    for (int r = 0; r < 4; ++r) {
        std::vector<float> logits(V);
        for (auto& f : logits) f = (int(rng() % 1001) - 500) / 100.f;
        // A single thread stripe holds every winner. Include ties and a partial tile.
        for (int i = 0; i < 65; ++i) logits[V - 1 - 256*i] = 9.f + r;
        std::vector<uint64_t> partial;
        for (int t = 0; t < sl::kTiles; ++t) {
            std::vector<uint64_t> tile;
            for (int v = t * sl::kTileSize; v < (t+1) * sl::kTileSize; ++v)
                tile.push_back(v < V ? sl::key(logits[v], v) : 0);
            std::sort(tile.rbegin(), tile.rend());
            partial.insert(partial.end(), tile.begin(), tile.begin() + sl::kLocal);
        }
        std::sort(partial.rbegin(), partial.rend());
        for (int i = 0; i < sl::kLocal; ++i) {
            const int v = sl::token(partial[i]);
            assert(v == V - 1 - 256 * (64 - i) && sl::value(partial[i]) == logits[v]);
            all.push_back(sl::key(logits[v], r * V + v));
        }
    }
    std::sort(all.rbegin(), all.rend());
    // The excluded 65th tied base logit can win after even a small Markov shift.
    const int omitted = kVocabSize - 1;
    assert(sl::key(12.f + 0.125f, omitted) > all.front());
    for (auto k : all) assert(sl::token(k) != omitted);
    gt::RankTop12LseCand ranks[4];
    float mx = -INFINITY, sum = 0;
    for (size_t i = 16; i < all.size(); ++i) gt::lse_accum_scaled(mx, sum, sl::value(all[i]));
    for (int r = 0; r < 4; ++r) ranks[r] = sl::packet(all.data(), r, 1.f, mx, sum);
    gt::Top8Cand merged[16];
    double tail;
    assert(gt::gather_top16_lse_from_asym_ranks(ranks, 4, merged, tail, 1.) == 16);
    for (int i = 0; i < 16; ++i) assert(merged[i].id == sl::token(all[i]));
    assert(std::abs(tail - (mx + std::log(sum))) < 1e-5);

    std::vector<float> target(3 * kVocabSize, -100.f);
    target[kVocabSize + omitted] = 10.f;
    for (const SampleParams sp : {SampleParams{4,1.f,1.f,0}, SampleParams{5,1.f,.9f,8},
                                  SampleParams{6,0.f,1.f,0}}) {
        const int draft[] = {gt::pick_top16_lse(ranks,4,sp.seed,79,sp).primary_id,
                             gt::pick_top16_lse(ranks,4,sp.seed,80,sp).primary_id};
        assert(draft[0] >= 0 && draft[1] >= 0 && draft[1] != omitted);
        target[draft[0]] = 10.f;
        const auto res = gt::verify_shared_gumbel_exact(target.data(), draft, 2, kVocabSize, 79, sp, 4);
        assert(res.accepted_drafts == 1 && res.emitted_count == 2 && res.emitted_tokens[1] == omitted);
        for (int j = 0; j < 2; ++j)
            assert(res.emitted_tokens[j] == sample_token_exact(target.data() + j*kVocabSize, kVocabSize, 79+j, sp));
        target[draft[0]] = -100.f;
    }
}

static void patches() {
    constexpr size_t cap = 12u << 20;
    const auto plan = wire::plan_w2_direct_mr_cdfp16(16384, 5120, cap, wire::workspace_q_elems(cap), 9344, 7040);
    assert(plan.valid && plan.q_elems == 1048576 && plan.cdfp16_bands == 18);
    assert(plan.max_slice_bytes == 8519808 && plan.r1_payload_bytes == 2129920);
    const auto pin = prefill_p24a::plan_p24a_l2_pin(
        size_t(16384)*plan.sub_nt*256*sizeof(float), 13u<<20, 32u<<20, 13);
    assert(pin.active && pin.win_bytes == (16u<<20) && pin.hit_ratio == 13.f/16);
    // Exercise partial and full exponent groups with all three scans live.
    for (size_t q : {size_t(256), size_t(91392), plan.q_elems}) {
        constexpr unsigned warps = 16 * 8;
        std::vector<unsigned> seen(q/32);
        for (unsigned w = 0; w < warps; ++w) {
            for (size_t step = 0; ; ++step) {
                const auto base = (w + (step >> 5) * warps) * 32;
                const auto blk = base + (step & 31u);
                if (blk >= seen.size()) break;
                ++seen[blk];
            }
        }
        for (auto n : seen) assert(n == 1);
        const auto end = wire::patch_offsets(3, q);
        std::vector<unsigned> idx(end.index), scan(end.scan), scalars(end.scalar);
        for (int p = 0; p < 3; ++p) {
            auto a = wire::patch_offsets(p, q);
            for (size_t i = 0; i < q; ++i)
                if (i % (p+1) == 0) idx[a.index + scalars[a.scalar]++] = i;
            scan[a.scan + 255] = scalars[a.scalar];
            scalars[a.scalar + 12] = p+1;
        }
        for (int p = 0; p < 3; ++p) {
            auto a = wire::patch_offsets(p, cdfp16::bitmap_words(q)*32);
            assert(scan[a.scan + 255] == (q+p)/(p+1) && scalars[a.scalar+12] == unsigned(p+1));
            for (unsigned u = 0; u < scalars[a.scalar]; ++u) assert(idx[a.index+u] == u*(p+1));
        }
    }
    // Real 20-band wire, split outputs, odd B padding, escapes and cancellation.
    constexpr int m = 259, h = 5120, a = 128;
    const auto cfg = wire::plan_w2_direct_mr_cdfp16(m,h,cap,wire::workspace_q_elems(cap),a,m-a,20);
    assert(cfg.valid);
    std::vector<float> data(4*m*h);
    std::mt19937 rng(142);
    for (auto& x : data) x = float(int(rng()%2049)-1024)/8192.f;
    for (size_t i = 0; i < data.size(); i += 97) data[i] = cdfp16::u32_to_f32(1u);
    for (size_t i = 1; i < data.size(); i += 257) data[i] = INFINITY;
    std::vector<uint16_t> out(4*cfg.q_rows*h);
    const float* in[4];
    uint16_t *oa[4], *ob[4];
    for (int r = 0; r < 4; ++r) {
        in[r] = data.data()+r*m*h;
        oa[r] = out.data()+r*cfg.q_rows*h;
        ob[r] = oa[r]+cfg.split_ma_sp*h;
    }
    wire::P16lSimStats st;
    assert(wire::simulate_p16l_piggyback_4rank_host(in,m,h,cfg,oa,ob,&st));
    assert(st.total_uncert_elems && st.total_uncert_elems < st.total_cdfp16_elems && st.total_extra_entries);
    for (int i = 0; i < m*h; ++i) {
        const auto dst = prefill_p16b::w2_direct_mr_map_token(i/h,0,cfg.q_rows,h,i%h,a,cfg.split_ma_sp,cfg.split_mb_sp);
        const auto want = cdfp16::reduce4_exact_bf16_bits(in[0][i],in[1][i],in[2][i],in[3][i]);
        assert(oa[dst.peer_k+1][dst.elem_off] == want);
    }
}
int main() {
    gates();
    shortlist();
    patches();
    std::puts("PASS P42F Top-64, Shared-Gumbel rejection, peer scratch and split CDFP16 0 ULP");
}
