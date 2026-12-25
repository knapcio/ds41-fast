// Flags, SM reserve, alignment gate and tile order of the persistent prefill projections
// (DS41_PREFILL_DENSE_PERSIST, DS41_PREFILL_DENSE_PERSIST_RESERVE_SMS).
#include "ds41_prefill_dense_persist.cuh"

#include <cstdio>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace pd = ds41::prefill_dense_p;
namespace tp = ds41::tp;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d failed: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main() {
    // On with one rank, else off unless asked for. An unknown value keeps the default.
    for (int world = 1; world <= 4; ++world) {
        const int unset = world == 1 ? 60 : 0;
        for (const char* v : {static_cast<const char*>(nullptr), "", "on", "-1", "64", "100", "4x", "1 "}) REQUIRE(pd::parse_stages(v, world) == unset);
        REQUIRE(pd::parse_stages("0", world) == 0);
        REQUIRE(pd::parse_stages("1", world) == pd::kAll && pd::parse_stages("63", world) == pd::kAll && pd::parse_stages("62", world) == pd::kAll);
        REQUIRE(pd::parse_stages("4", world) == pd::kWqb && pd::parse_stages("24", world) == (pd::kWoa | pd::kWob) && pd::parse_stages("60", world) == (pd::kAll & ~pd::kQkv));
        REQUIRE(pd::whole_chunks(world) == (world <= 2));
    }
    REQUIRE((pd::kQkv | pd::kWqb | pd::kWoa | pd::kWob | pd::kNorms) == pd::kAll);

    // Two SMs stay free for the ring by default, none with one rank; 0..8 are allowed, anything else is the default.
    for (int world = 1; world <= 4; ++world) {
        for (const char* v : {static_cast<const char*>(nullptr), "", "9", "-1", "two", "2x", "48"}) REQUIRE(pd::parse_reserve_sms(v, world) == (world == 1 ? 0 : 2));
        for (int r = 0; r <= 8; ++r) REQUIRE(pd::parse_reserve_sms(std::to_string(r).c_str(), world) == r);
    }
    REQUIRE(pd::max_ctas(48, 0) == 48 && pd::max_ctas(48, 2) == 46 && pd::max_ctas(48, 4) == 44 && pd::max_ctas(48, 8) == 40);
    REQUIRE(pd::max_ctas(4, 8) == 1 && pd::max_ctas(48, -3) == 48);

    // No counter buffer, no persistent kernel. The buffer exists only when a stage is on.
    int counter[2] = {};
    pd::g_test_stages = pd::kWob;
    REQUIRE(!pd::make_ctx(nullptr, 48, 4).on(pd::kWob));
    const pd::Ctx cx = pd::make_ctx(counter, 48, 4);
    REQUIRE(cx.ctr == counter && cx.on(pd::kWob) && !cx.on(pd::kWoa) && cx.ctas == 48 - pd::env_reserve_sms(4));
    pd::g_test_stages = 0;
    REQUIRE(!pd::make_ctx(counter, 48, 4).on(pd::kWob));
    pd::g_test_stages = -1;

    // Startup log: silent when off, loud about a value it cannot use.
    REQUIRE(pd::startup_line(nullptr, "4", 48, 4).empty() && pd::startup_line("", nullptr, 48, 2).empty() && pd::startup_line("0", nullptr, 48, 1).empty());
    REQUIRE(pd::startup_line("60", nullptr, 48, 4).find("stages 60, at most 46 blocks on 48 SMs") != std::string::npos);
    REQUIRE(pd::startup_line(nullptr, nullptr, 48, 1).find("stages 60, at most 48 blocks on 48 SMs") != std::string::npos);
    REQUIRE(pd::startup_line("on", nullptr, 48, 1).find("not a value it knows; persistent prefill projections on: stages 60") != std::string::npos);
    REQUIRE(pd::startup_line("60", nullptr, 48, 1).find("stages 60, at most 48 blocks on 48 SMs") != std::string::npos);
    REQUIRE(pd::startup_line("1", "0", 48, 4).find("stages 62, at most 48 blocks") != std::string::npos);
    REQUIRE(pd::startup_line("60", "9", 48, 4).find("using 2") != std::string::npos && pd::startup_line("60", "4", 48, 4).find("using") == std::string::npos);
    REQUIRE(pd::startup_line("on", nullptr, 48, 4).find("off") != std::string::npos);

    alignas(16) static unsigned char buf[32];
    REQUIRE(pd::aligned(15, {buf, buf + 16}) && !pd::aligned(15, {buf, buf + 4}));
    REQUIRE(pd::aligned(3, {buf + 4}) && !pd::aligned(3, {buf, buf + 2}));

    // Row blocks: never above the cap, never a small remainder, and the halves of four ranks stay in one block,
    // the order that was measured on a GB10.
    for (int cap : {12, 18, 48}) for (int MT : {128, 192}) for (int M = 1; M <= 16384; M += 97) {
        const int gm = pd::block_tiles(M, MT, cap), tiles = (M + MT - 1) / MT, blocks = (tiles + gm - 1) / gm;
        REQUIRE(gm >= 1 && gm <= cap && (tiles > cap || gm == tiles));
        REQUIRE(blocks == (tiles + cap - 1) / cap);
    }
    REQUIRE(pd::block_tiles(2304, 128, 18) == 18 && pd::block_tiles(1792, 128, 18) == 14 && pd::block_tiles(2304, 192, 12) == 12);
    REQUIRE(pd::block_tiles(4096, 128, 18) == 16 && pd::block_tiles(5462, 128, 18) == 15 && pd::block_tiles(5462, 128, 48) == 43);

    // The shapes a head shard passes: multiples of the 256-column tile of wq_b and wo_a and of the 128-column
    // steps of wo_b, for 64 heads, 32, 16 and for 24, 24 and 16.
    for (int world : {1, 2, 3, 4}) for (int r = 0; r < world; ++r) {
        const tp::AttnShard a = tp::attn_shard(r, world);
        REQUIRE(a.q_rows % 256 == 0 && a.q_first % 32 == 0 && a.o_mid == a.groups * 1024 && a.o_mid_first % 128 == 0 && a.o_mid % 128 == 0);
    }
    const int k1 = static_cast<int>(tp::o_mid_range(0, 3).size()) / 128;      // slices of wo_b with three ranks
    REQUIRE(tp::o_mid_range(0, 2).size() * 2 == static_cast<size_t>(tp::kOMidDim) && tp::o_mid_range(0, 2).size() % 128 == 0);   // and with two
    REQUIRE(k1 == 24 && tp::kOMidDim / 128 - 2 * k1 == static_cast<int>(tp::o_mid_range(2, 3).size()) / 128);
    REQUIRE(tp::sp_rows(16384, 0, 3).size() == 5462 && tp::sp_rows(16384, 2, 3).size() == 5460 && tp::sp_rows(16384, 0, 4).size() == 4096);

    // Every (group, row tile, column tile) exactly once, and a short last row tile never ahead of
    // the full tiles that share its weight columns.
    int orders = 0;
    // One rank: the four launches on all rows of a chunk, with the blocking of the launchers.
    struct Shape { int MT, nn, groups, cap, gn; };
    for (const Shape& c : {Shape{192, 14, 1, 12, 14}, {128, 128, 1, 48, 4}, {128, 4, 8, 12, 4}, {128, 20, 1, 12, 2}})
        for (int M : {16384, 16383, 8193, 1025, 513}) {
            const int nm = (M + c.MT - 1) / c.MT, total = nm * c.nn * c.groups;
            const int gm = c.MT == 128 && c.cap == 12 ? c.cap : pd::block_tiles(M, c.MT, c.cap);   // wo_a, wo_b: fixed
            std::vector<char> seen(static_cast<size_t>(total), 0);
            for (int i = 0; i < total; ++i) {
                const pd::Tile t = pd::tile_at(i, M, c.MT, c.nn, gm, c.gn);
                REQUIRE(t.m >= 0 && t.m < nm && t.n >= 0 && t.n < c.nn && t.g >= 0 && t.g < c.groups);
                char& one = seen[static_cast<size_t>((t.g * nm + t.m) * c.nn + t.n)];
                REQUIRE(!one);
                one = 1;
            }
            ++orders;
        }
    for (int MT : {128, 192})
        for (int M : {512, 1024, 1025, 1152, 1760, 1761, 2304, 2336, 2390, 3072, 4096, 5460, 5462, 16384})
            for (int nn : {4, 7, 14, 32, 40, 48, 128})
                for (int groups : {1, 2, 3, 8})
                    for (int gm : {1, 7, 12, pd::block_tiles(M, MT, 12), pd::block_tiles(M, MT, 18), pd::block_tiles(M, MT, 48)})
                        for (int gn : {1, 3, 4, 14}) {
                            const int nm = (M + MT - 1) / MT, total = nm * nn * groups;
                            if (total > 6000) continue;
                            std::set<std::tuple<int, int, int>> seen;
                            std::set<std::pair<int, int>> tail;
                            for (int i = 0; i < total; ++i) {
                                const pd::Tile t = pd::tile_at(i, M, MT, nn, gm, gn);
                                REQUIRE(t.idx == i && t.m >= 0 && t.m < nm && t.n >= 0 && t.n < nn && t.g >= 0 && t.g < groups);
                                REQUIRE(seen.emplace(t.g, t.m, t.n).second);
                                if (M % MT && t.m == nm - 1) tail.emplace(t.g, t.n);
                                else if (M % MT && t.m / gm == (nm - 1) / gm) REQUIRE(!tail.count({t.g, t.n}));
                            }
                            REQUIRE(static_cast<int>(seen.size()) == total);
                            ++orders;
                        }
    std::printf("[PASS] test_prefill_dense_persist_host (%d tile orders)\n", orders);
}
