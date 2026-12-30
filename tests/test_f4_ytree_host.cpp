#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_fork_wire.hpp"

#include <cassert>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace ds41;
using namespace ds41::c1_pipe;
using ctrl::WireForkCmd;

static_assert(ctrl::kMaxWireForkBranches == 4 && kv_layout::kMaxForkBranches == 4);
static_assert(kMaxForks == 4 && gumbel_top8::kC1TreeMaxForksCap == 4);
static_assert(sizeof(WireForkCmd) == 112 && offsetof(WireForkCmd, cont_tok) == 100);
static_assert(sizeof(p17g::DecodeMetaForkPod) == 64 && offsetof(p17g::DecodeMetaForkPod, j_star) == 28);

void wire(int n) {
    WireForkCmd cmd{};
    cmd.src_slot = 0;
    cmd.base_pos = 126;
    cmd.num_forks = n;
    cmd.winner_idx = n - 1;
    cmd.fork_len[0] = 3;
    cmd.cont_tok[0] = 33;
    cmd.cont_tok[1] = 34;
    int32_t map[5];
    p17g::init_slot_swa_src(map, 5);
    for (int f = 0; f < n; ++f) {
        assert(cmd.fork_slot[f] == -1 && cmd.fork_len[f] == (f ? 1 : 3));
        cmd.fork_slot[f] = f + 1;
        cmd.alt_tok[f] = 20 + f;
        cmd.j_star[f] = f / 2;
        cmd.sib_batch_row[f] = f ? 5 + f : 3;
    }
    p17g::apply_fork_slot_swa_src(map, 5, 0, n, cmd.fork_slot);
    for (int f = 1; f <= 4; ++f) assert(map[f] == (f <= n ? 0 : f));
    p17g::clear_fork_slot_swa_src(map, 5, n, cmd.fork_slot);
    for (int f = 1; f <= 4; ++f) assert(map[f] == f);

    using Trailer = ctrl::CoalescedTruncateState<int32_t, WireForkCmd>;
    Trailer t;
    int32_t item = 987;
    assert(t.stage(&item, 1, &cmd));
    uint8_t bytes[120]{};
    assert(t.inline_payload_bytes() == sizeof(bytes));
    assert(t.write_inline_trailer(bytes) == sizeof(bytes));
    for (size_t size : {sizeof(bytes)-1, sizeof(bytes)}) {
        ctrl::SliceByteReader reader(bytes, size);
        WireForkCmd got{};
        bool has = false;
        std::vector<int32_t> items;
        const bool ok = Trailer::read_inline_trailer(reader, items, has, got, 1);
        assert(ok == (size == sizeof(bytes)));
        if (ok) {
            assert(has && !reader.remaining() && items.size() == 1 && items[0] == item);
            assert(std::memcmp(&cmd, &got, sizeof(cmd)) == 0);
        }
    }
    // Regression: reject unknown trailer flag bits fail-closed.
    {
        uint8_t bad_bytes[120];
        std::memcpy(bad_bytes, bytes, sizeof(bad_bytes));
        bad_bytes[2] |= 0x02u; // InlineTruncateWireHdr::flags high bit
        ctrl::SliceByteReader bad_reader(bad_bytes, sizeof(bad_bytes));
        WireForkCmd got{};
        bool has = false;
        std::vector<int32_t> items;
        assert(!Trailer::read_inline_trailer(bad_reader, items, has, got, 1));
    }
}

void invalid_plans() {
    Plan p{};
    int32_t slots[]{0,0,1,2,3,4,5}, tokens[]{0,1,2,3,4,5,6};
    int32_t positions[]{128,129,129,129,129,129,129};
    auto valid = [&](int n) {
        return p.build(flags(5, 6), slots, tokens, positions, n, 128, {});
    };
    assert(!valid(7)); // fifth fork
    slots[4] = 1;
    assert(!valid(5)); // noncontiguous reuse
    slots[4] = 2;
    positions[4] = 130;
    assert(!valid(5)); // continuation outside branch zero
    for (int i = 3; i <= 5; ++i) {
        slots[i] = 1;
        positions[i] = positions[i-1]+1;
    }
    assert(valid(5) && !valid(6)); // at most three rows
}

void planning() {
    using namespace gumbel_top8;
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    assert(env_c1_tree_max_forks() == 1 && env_c1_tree_max_forks(false) == 1);
    setenv("DS41_C1_TREE_GLOBAL_TPS", "100", 1);
    setenv("DS41_YTREE_FORK_ROW_MS", "1.20", 1);
    setenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS", ".08", 1);
    C1BayesRenewalTreeController ctrl;
    ctrl.configure_priors(23.5f, 2.f, .84f);
    assert(ctrl.hurdle.cost_us == 1000000);
    const double p[]{.5, .4, 0.}, q[]{.3, .31, 0.}, r[]{.2, .29, 0.}, pc[]{1., 1.};
    const auto price = c1_dink::ProseCost::prices(1200);
    for (int n = 1; n <= 4; ++n) {
        setenv("DS41_C1_TREE_MAX_FORKS", std::to_string(n).c_str(), 1);
        assert(env_c1_tree_max_forks() == n && env_c1_tree_max_forks(true, 2) == std::min(n, 2));
        assert(ctrl.plan_ytree(2, p, q, r, 0, 1, pc, nullptr, n, 8, 2, .84f, 1.2f).F == n);
        for (int global = 0; global <= 1; ++global) {
            ctrl.hurdle = global ? ytree_p28a::global_rate() : top16_bayes::RenewalRate{};
            auto plain = ctrl.plan(2, p, q, r, nullptr, n, 8, 2, .84f, &price);
            auto y = ctrl.plan_ytree(2, p, q, r, 0, 1, pc, nullptr, n, 8, 2, .84f, 1.2f, &price, true);
            assert(plain.F == n && y.F == n && y.K == 2 && y.total_m == 4+n && y.fork_len[0] == 2);
            for (int f = 0; f < n; ++f) {
                assert(plain.fork_depth[f] == f/2 && plain.fork_rank[f] == 1+f%2);
                assert(y.fork_depth[f] == f/2 && y.fork_rank[f] == 1+f%2);
                assert(y.fork_len[f] == (f ? 1 : 2));
            }
        }
    }
    ctrl.hurdle = top16_bayes::RenewalRate::from(200.f, 1000000);
    assert(ctrl.plan(2, p, q, r, nullptr, 4, 8, 2, .84f, &price).F == 2);
    unsetenv("DS41_DSPARK_INGRAPH_YCONT");
    unsetenv("DS41_YTREE_FORK_CONT");
    unsetenv("DS41_YTREE_FORK_MAX_LEN");
    const auto on = parse_top8_switch_config_env();
    setenv("DS41_DSPARK_INGRAPH_YCONT", "0", 1);
    const auto off = parse_top8_switch_config_env();
    assert(!off.ingraph_ycont && on.ingraph_ycont == 2);
    setenv("DS41_DSPARK_INGRAPH_YCONT", "1", 1);
    setenv("DS41_YTREE_FORK_MAX_LEN", "2", 1);
    assert(parse_top8_switch_config_env().ingraph_ycont == 1);
    setenv("DS41_DSPARK_INGRAPH_YCONT", "0", 1);
    assert(parse_top8_switch_config_env().ingraph_ycont == 0);
    assert(top8_switch_config_digest_u64(on) != top8_switch_config_digest_u64(off));
    GraphYContinuation cache{};
    cache.root = 12;
    cache.count = 2;
    cache.rows[0].primary_id = 17;
    cache.rows[1].primary_id = 23;
    cache.rows[1].p_top1 = .75f;
    int32_t tokens[2]{};
    double probs[2]{};
    assert(!cache.get(1, 12, 1, tokens, probs) && !cache.get(0, 13, 1, tokens, probs));
    assert(!cache.get(0, 12, 3, tokens, probs) && cache.get(0, 12, 2, tokens, probs));
    assert(tokens[0] == 17 && tokens[1] == 23 && probs[1] == .75);

    // Greedy B=1 (T <= 0 or non-finite) must suppress in-graph Y-tree paired continuation;
    // sampled B=1 (finite T > 0) keeps it enabled, and DsparkFullGraphKey::p17f_fast bit 2
    // cleanly distinguishes the two graph variants.
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(0.0f));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-0.0f));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-1.0f));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(std::numeric_limits<float>::quiet_NaN()));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(std::numeric_limits<float>::infinity()));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-std::numeric_limits<float>::infinity()));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(1e-6f));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(0.6f));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(1.0f));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(2.0f));

    for (uint8_t base_mode : {uint8_t{1u}, uint8_t{2u}}) {
        runtime::DsparkFullGraphKey greedy_key{};
        greedy_key.B = 1;
        greedy_key.K = 5;
        greedy_key.blk = 5;
        greedy_key.use_gumbel_top8 = 1u;
        greedy_key.p17f_fast = base_mode;
        runtime::DsparkFullGraphKey sampled_key = greedy_key;
        sampled_key.p17f_fast = static_cast<uint8_t>(base_mode | 4u);
        assert(!(greedy_key == sampled_key));
        assert(runtime::DsparkFullGraphKeyHash{}(greedy_key) != runtime::DsparkFullGraphKeyHash{}(sampled_key));
    }
}

struct Winner { double score; int32_t token_id; };
struct Tree {
    Plan p{};
    Winner w[kMaxRows]{};
    int32_t pos[kMaxRows]{};
    int32_t alt[4]{2,3,2,3}, cont[2]{1,2};
    Tree(int n, int len, int base, int remaining) {
        int32_t slots[kMaxRows]{}, input[kMaxRows]{0,1,1};
        for (int i = 0; i < 3; ++i) pos[i] = base+i;
        int m = 3;
        for (int f = 0; f < n; ++f) {
            for (int j = 0; j < (f ? 1 : len); ++j) {
                slots[m] = f+1;
                input[m] = j ? cont[j-1] : alt[f];
                pos[m++] = base+1+f/2+j;
            }
        }
        assert(p.build(flags(4, remaining), slots, input, pos, m, base, {}));
        assert(p.forks == n && p.fork_len[0] == len && p.span == std::max(3, len+1));
        for (int f = 0; f < n; ++f) {
            assert(p.fork_slot[f] == f+1 && p.depth[f] == f/2);
            assert(p.fork_row[f] == (f ? 2+len+f : 3));
        }
    }
    Packet check() const {
        int32_t sampled[kMaxRows]{};
        for (int i = 0; i < p.rows; ++i) sampled[i] = w[i].token_id;
        const auto ref = ytree_p28a::verify_ytree_step_from_sampled(sampled, p.rows, p.base, 2,
            p.input+1, p.forks, p.depth, alt, p.fork_len, p.fork_row, cont, p.remaining, kEosTokenId);
        auto out = verify(p, w);
        assert(out.emitted == ref.emitted_count && out.kv_len == ref.final_kv_len);
        assert(out.accepted_primary == ref.accepted_primary && out.committed_fork() == ref.hit_fork_idx);
        assert(out.committed_rows() == ref.win_fork_kv_len && out.tap_rows[out.emitted-1] == ref.final_tap_row);
        assert(std::equal(out.tokens, out.tokens + out.emitted, ref.emitted_tokens));
        Slab slab{};
        seed(p, out, 5, kDsparkNoiseTokenId, slab);
        for (int i = 0; i < out.emitted; ++i) {
            assert(slab.commit_rows[i] == (i <= out.accepted_primary ? i :
                   p.fork_row[out.hit]+i-out.accepted_primary-1));
            assert(slab.commit_pos[i] == p.base+i);
        }
        return out;
    }
};

// Distinct page IDs on both sides of each 64-entry boundary. Source slot
// zero owns pages 0..11. Every private page and SWA row has a unique pattern.
struct Image {
    static constexpr int stride = 3, pages = 5*kNumKvSources*stride;
    uint16_t ring[5*kSwaWindow*kHeadDim], snap[kv_layout::kMaxSpecSnapRing*kHeadDim];
    float ckv[15*kHeadDim], score[15*kHeadDim];
    float even[15*kv_layout::kMaxSpecEvenSlots*kHeadDim], gate[15*kv_layout::kMaxSpecEvenSlots*kHeadDim];
    int32_t pos[15], epos[15*kv_layout::kMaxSpecEvenSlots], table[pages];
    uint8_t fp4[pages*64*kKvEntryBytes];
    longctx::PackedIndexPage packed[pages];
    uint16_t mla[pages*64*kHeadDim], index[pages*64*kIndexHeadDim];

    void prepare(const Plan& p) {
        for (int i = 0; i < pages; ++i) table[i] = i;
        for (int slot = 0; slot <= p.forks; ++slot) {
            const int start = slot ? p.base+p.depth[slot-1]+1 : p.base;
            const int len = slot ? p.fork_len[slot-1] : p.primary;
            for (int s = slot*3; s < slot*3+3; ++s) {
                pos[s] = (start+len)%2 ? start+len-1 : -1;
                for (int j = 0; j < len; ++j)
                    if ((start+j)%2 == 0) epos[s*kv_layout::kMaxSpecEvenSlots+j/2] = start+j;
            }
        }
    }

    void reference(const Plan& p, const Packet& r, bool shadow) {
        const int slot = r.committed_fork()+1;
        const int start = r.kv_len-r.committed_rows();
        if (start == p.base+p.primary) return;
        for (int i = start; i < std::max(p.base+p.primary, r.kv_len); ++i) {
            const int off = (i%kSwaWindow)*kHeadDim;
            const auto* src = i < r.kv_len ? ring+slot*kSwaWindow*kHeadDim+off : snap+(i-p.base)*kHeadDim;
            std::copy_n(src, kHeadDim, ring+off);
        }
        auto restore = [&](int dst, int src, int at, int base) {
            const int ix = src*kv_layout::kMaxSpecEvenSlots+(at-base)/2;
            std::copy_n(even+ix*kHeadDim, kHeadDim, ckv+dst*kHeadDim);
            std::copy_n(gate+ix*kHeadDim, kHeadDim, score+dst*kHeadDim);
        };
        for (int s = 0; s < 3; ++s) {
            if (start%2) restore(s, s, start-1, p.base);
            pos[s] = r.kv_len%2 ? r.kv_len-1 : -1;
            if (slot && r.kv_len%2) {
                const int src = slot*3+s;
                if (r.committed_rows() == p.fork_len[slot-1]) {
                    std::copy_n(ckv+src*kHeadDim, kHeadDim, ckv+s*kHeadDim);
                    std::copy_n(score+src*kHeadDim, kHeadDim, score+s*kHeadDim);
                } else restore(s, src, r.kv_len-1, start);
            }
        }
        for (int s = 0; s < kNumKvSources; ++s) {
            const int ratio = kKvCompressRatios[s];
            for (int i = start/ratio; i < r.kv_len/ratio; ++i) {
                const int b = s*stride*64+i, a = b+slot*kNumKvSources*stride*64;
                std::copy_n(fp4+a*kKvEntryBytes, kKvEntryBytes, fp4+b*kKvEntryBytes);
                std::copy_n(packed[a/64].values[a%64],64,packed[b/64].values[b%64]);
                std::copy_n(packed[a/64].scales[a%64],4,packed[b/64].scales[b%64]);
                if (shadow) {
                    std::copy_n(mla+a*kHeadDim,kHeadDim,mla+b*kHeadDim);
                    std::copy_n(index+a*kIndexHeadDim,kIndexHeadDim,index+b*kIndexHeadDim);
                }
            }
        }
    }
};

void rollback_cases() {
    static Image got{}, expected{};
    std::mt19937 rng(42);
    auto* bytes = reinterpret_cast<unsigned char*>(&got);
    for (size_t i = 0; i < sizeof(got); ++i) bytes[i] = rng()%127;
    expected = got;
    for (int n = 1; n <= 4; ++n) for (int len = 1; len <= 3; ++len)
    for (int base : {125,126,127,128}) for (int hit = -1; hit < n; ++hit)
    for (int cap = 1; cap <= 5; ++cap) {
        Tree t(n,len,base,cap);
        auto& p = t.p;
        if (hit >= 0) {
            if (p.depth[hit]) t.w[0].token_id = 1;
            t.w[p.depth[hit]].token_id = t.alt[hit];
            for (int j = 1; j < len; ++j) t.w[2+j].token_id = t.cont[j-1];
        }
        const Packet r = t.check();
        assert(r.hit == hit);
        if (hit >= 0) {
            t.w[p.fork_row[hit]].token_id = kEosTokenId;
            t.check();
        }
        const bool shadow = (base+cap)%2;
        got.prepare(p);
        expected.prepare(p);
        KvView<uint16_t> kv{got.ring,got.snap,1,got.ckv,got.score,got.even,got.gate,got.pos,got.epos,
            got.table,Image::stride,shadow ? got.mla : nullptr,shadow ? got.index : nullptr,got.fp4,got.packed};
        for (int b = 0; b < p.span+3+kNumKvSources; ++b)
            for (int tid = 0; tid < 256; ++tid) assert(kv.apply(p,r,b,tid));
        expected.reference(p,r,shadow);
        assert(!std::memcmp(&got,&expected,sizeof(got)));
    }
}

// Compare every emitted token against an independently advanced target
// prefix using the identical position-keyed Philox draw.
void target_parity() {
    int hist[2][4]{}, hits[4]{};
    for (int n = 1; n <= 4; ++n) for (uint64_t seed = 0; seed < 4096; ++seed) {
        Tree t(n, 1+seed%3, 125, 5);
        auto draw = [&](int token, int pos) {
            float logits[4]{};
            logits[(token+1)%4] = .5f;
            return sample_token_exact(logits, 4, pos, {seed,1.f,1.f,0});
        };
        for (int i = 0; i < t.p.rows; ++i) {
            t.w[i].token_id = draw(t.p.input[i], t.pos[i]);
        }
        const auto r = t.check();
        if (r.hit >= 0) ++hits[r.hit];
        int prev = 0;
        for (int i = 0; i < r.emitted; ++i) {
            prev = draw(prev,125+i);
            assert(prev == r.tokens[i]);
            ++hist[0][prev];
            ++hist[1][r.tokens[i]];
        }
    }
    int diff = 0, total = 0;
    for (int i = 0; i < 4; ++i) {
        assert(hits[i]);
        diff += std::abs(hist[0][i]-hist[1][i]);
        total += hist[0][i];
    }
    const double tvd = diff/(2.*total);
    assert(tvd == 0.);
    std::printf("P42B F=1..4, L=1..3, %d target tokens, empirical TVD=%.1f\n",total,tvd);
}
} // namespace

int main() {
    setenv("DS41_C1_GPU_PIPELINE","1",1);
    for (int n = 1; n <= 4; ++n) wire(n);
    invalid_plans();
    planning();
    rollback_cases();
    target_parity();
}
