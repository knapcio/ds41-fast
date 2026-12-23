// DS41_TP3_RANK2_BALANCE: rank 2 of three takes 4 of the 10 attention mHC sums and most of the layer 14
// Engram projection. Every split and every row has exactly one owner, and the result keeps its bits.
// DS41_TP3_QTAIL_HEADS: rank 2 computes the last query heads of ranks 0 and 1.
#include "ds41_mhc_sharded.hpp"
#include "ds41_tp3_rank2.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41;
namespace r2 = ds41::tp3_rank2;
namespace sh = ds41::mhc_sharded;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static void test_flag() {
    CHECK(!r2::parse(nullptr) && !r2::parse("") && !r2::parse("0") && r2::parse("1"));
    for (const char* v : {"2", "1 ", " 1", "on", "true", "-1", "10"}) CHECK(!r2::parse(v) && !r2::recognised(v));
    CHECK(r2::recognised(nullptr) && r2::recognised("") && r2::recognised("0") && r2::recognised("1"));

    ::unsetenv(r2::kEnv);
    for (int w = 0; w <= 5; ++w) CHECK(!r2::enabled(w));
    ::setenv(r2::kEnv, "1", 1);
    for (int w = 0; w <= 5; ++w) CHECK(r2::enabled(w) == (w == 3));
    ::unsetenv(r2::kEnv);

    // The ranks compare the parts that run. Off changes nothing in the digest.
    CHECK(r2::startup_tag(false, false) == 0u);
    const uint64_t a = r2::startup_tag(true, false), b = r2::startup_tag(false, true), c = r2::startup_tag(true, true);
    CHECK(a != 0u && b != 0u && c != 0u && a != b && a != c && b != c);
    std::printf("[PASS] flag: only \"1\", only three ranks, off leaves the startup digest alone\n");
}

// DS41_TP3_QTAIL_HEADS: values, rows, and the startup digest.
static void test_qtail_flag() {
    using P = r2::QtailPolicy;
    for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) CHECK(!r2::parse_qtail(v).on() && r2::qtail_recognised(v));
    for (const char* v : {"1", "3", "5", "8", "-2", "2 ", " 2", "04", "24", "on", "AUTO", "aut", "auto ", "autos"})
        CHECK(!r2::parse_qtail(v).on() && !r2::qtail_recognised(v));
    CHECK((r2::parse_qtail("auto") == P{6, 4}) && (r2::parse_qtail("2") == P{2, 2}) && (r2::parse_qtail("4") == P{4, 4}) &&
          (r2::parse_qtail("6") == P{6, 6}));
    for (int M = -1; M <= 200; ++M) {
        CHECK(P{}.heads(M) == 0);
        CHECK(r2::parse_qtail("auto").heads(M) == (M < 2 || M > 32 ? 0 : M <= 12 ? 6 : 4));
        CHECK(r2::parse_qtail("2").heads(M) == (M < 2 || M > 32 ? 0 : 2));
    }

    ::unsetenv(r2::kQtailEnv);
    for (int w = 0; w <= 5; ++w) CHECK(!r2::qtail_from_env(w).on());
    ::setenv(r2::kQtailEnv, "auto", 1);
    for (int w = 0; w <= 5; ++w) CHECK(r2::qtail_from_env(w).on() == (w == 3)); // four ranks ignore it
    ::unsetenv(r2::kQtailEnv);

    // Off leaves the digest alone, and any two settings that differ do not start together.
    CHECK(r2::qtail_startup_tag(P{}) == 0u);
    std::vector<uint64_t> tags{r2::startup_tag(true, false), r2::startup_tag(false, true), r2::startup_tag(true, true)};
    for (const char* v : {"auto", "2", "4", "6"}) tags.push_back(r2::qtail_startup_tag(r2::parse_qtail(v)));
    for (size_t i = 0; i < tags.size(); ++i) {
        CHECK(tags[i] != 0u);
        for (size_t j = 0; j < i; ++j) CHECK(tags[i] != tags[j]);
    }
    std::printf("[PASS] query heads: 0, auto, 2, 4 and 6, 2..32 rows, three ranks only, off leaves the startup digest alone\n");
}

// Every row of wq_b is computed once, lands in the query buffer of its owner, and is read ahead.
static void test_qtail_rows() {
    constexpr int kD = kHeadDim, kRows = kNumHeads * kHeadDim;
    CHECK(r2::qtail_own_rows(0, 0) == tp::wq_b_rows(0, 3) && r2::qtail_own_rows(1, 0) == tp::wq_b_rows(1, 3));
    for (int x : {2, 4, 6}) {
        std::vector<int> computed(kRows, 0), owner_col(kRows, -1);
        const auto put = [&](const tp::Range& rows, int owner, int first_col) {
            CHECK(rows.size() > 0 && rows.first % 32 == 0 && rows.size() % 32 == 0 && rows.first % kD == 0); // whole heads, whole CTAs
            for (int64_t i = rows.first; i < rows.last; ++i) {
                ++computed[static_cast<size_t>(i)];
                owner_col[static_cast<size_t>(i)] = owner * kRows + first_col + static_cast<int>(i - rows.first);
            }
        };
        for (int r = 0; r < 3; ++r) put(r2::qtail_own_rows(r, x), r, 0);
        for (int o = 0; o < 2; ++o) put(r2::qtail_foreign_rows(o, x), o, tp::attn_shard(o, 3).q_rows - x * kD);
        for (int r = 0; r < 3; ++r) {
            const auto s = tp::attn_shard(r, 3);
            for (int c = 0; c < s.q_rows; ++c) CHECK(owner_col[static_cast<size_t>(s.q_first + c)] == r * kRows + c);
        }
        for (int n : computed) CHECK(n == 1);
        CHECK(r2::qtail_own_rows(0, x).size() == (24 - x) * kD && r2::qtail_own_rows(2, x).size() == 16 * kD);

        // Prefetch: exactly what the rank computes, in the order it does.
        for (int r = 0; r < 3; ++r) {
            const auto reads = r2::qtail_reads(r, x);
            if (r < 2) {
                CHECK(reads.first == r2::qtail_own_rows(r, x) && reads.rest.size() == 0);
            } else {
                CHECK(reads.first == r2::qtail_foreign_rows(0, x) && reads.rest.size() == (x + 16) * kD);
                CHECK(reads.rest.first == r2::qtail_foreign_rows(1, x).first && reads.rest.last == kRows);
            }
        }
        CHECK(static_cast<size_t>(2 * x * kD * r2::kQtailMaxM) <= r2::kQtailStageElems);
    }
    std::printf("[PASS] query heads: every row of wq_b computed once and in the buffer of its owner\n");
}

// Every split of a rank belongs to one sum, and the sums are whole and in order.
template <class Shape>
static void mark(int rank, std::vector<int>& owner, std::vector<int>& sums) {
    for (int g = 0; g < Shape::kGroups; ++g) {
        const int first = Shape::split_begin(rank) + Shape::group_begin(rank, g);
        for (int i = 0; i < Shape::group_splits(rank, g); ++i) {
            CHECK(Shape::group_of(rank, Shape::group_begin(rank, g) + i) == g);
            CHECK(first + i < sh::kSplits);
            ++owner[static_cast<size_t>(first + i)];
        }
        CHECK(Shape::group_splits(rank, g) == 4 && first % 4 == 0); // not cut
        sums.push_back(first / 4);
    }
}

static void test_mhc_cover() {
    std::vector<int> owner(sh::kSplits, 0), sums;
    mark<sh::WholeSumShape<3>>(0, owner, sums);
    mark<sh::WholeSumShape<3>>(1, owner, sums);
    mark<sh::WholeSumShape<4>>(2, owner, sums);
    for (int n : owner) CHECK(n == 1);
    CHECK(sums.size() == 10u);
    for (int k = 0; k < 10; ++k) CHECK(sums[static_cast<size_t>(k)] == k); // ascending over the ranks
    CHECK(sh::tp3_sums(0) == 3 && sh::tp3_sums(1) == 3 && sh::tp3_sums(2) == 4);
    CHECK(sh::WholeSumShape<3>::kGroups == sh::tp3_sums(0) && sh::WholeSumShape<4>::kGroups == sh::tp3_sums(2));

    // The four-rank shape is the old set of functions.
    using F = sh::FourRankShape;
    CHECK(F::kSplitsLocal == 10 && F::kGroups == 3);
    for (int r = 0; r < 4; ++r) {
        CHECK(F::split_begin(r) == sh::rank_split_begin(r));
        for (int s = 0; s < 10; ++s) CHECK(F::group_of(r, s) == sh::rank_group_for_local_split(r, s));
        for (int g = 0; g < 3; ++g)
            CHECK(F::group_begin(r, g) == sh::rank_group_local_begin(r, g) && F::group_splits(r, g) == sh::rank_group_split_count(r, g));
    }
    CHECK(sh::shard_ctas(4, 0) == 30 && sh::shard_ctas(4, 3) == 30);
    CHECK(sh::shard_ctas(3, 0) == 36 && sh::shard_ctas(3, 1) == 36 && sh::shard_ctas(3, 2) == 48);
    CHECK(sh::shard_slot_elems(4, 5, 5u * 448u) == 5u * (448u + 144u));
    // The sums start right behind the QKV columns the sender puts in its slot: q 448/416/416, kv 192/160/160.
    CHECK(sh::tp3_qkv_cols(0) == 448 + 192 && sh::tp3_qkv_cols(1) == 416 + 160 && sh::tp3_qkv_cols(2) == 416 + 160);
    CHECK(sh::tp3_qkv_cols(0) + sh::tp3_qkv_cols(1) + sh::tp3_qkv_cols(2) == kQLoraRank + kHeadDim);
    for (int M = 1; M <= sh::kMaxRows; ++M) {
        CHECK(sh::shard_slot_elems(3, M, 0) == static_cast<size_t>(M) * 784u);
        for (int r = 0; r < 3; ++r) {
            // Aligned like the QKV columns in front, and inside the slot all ranks share.
            const size_t off = sh::tp3_payload_byte_off(r, M), end = off + static_cast<size_t>(M) * sh::tp3_sums(r) * 24u * 4u;
            CHECK(off % 32 == 0 && end <= static_cast<size_t>(M) * sh::kTp3SlotU16PerRow * 2u);
        }
    }
    std::printf("[PASS] mHC: 40 splits have one owner each, 3 + 3 + 4 whole sums, four-rank shape unchanged\n");
}

// Sender: stage the splits, add each sum, store it. Receiver: read the three slots, add ten values.
template <class Shape>
static void send(int rank, int M, const std::vector<float>& split, std::vector<float>& slot) {
    std::vector<float> stage(static_cast<size_t>(M) * 24u * Shape::kSplitsLocal);
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < 24; ++c)
            for (int s = 0; s < Shape::kSplitsLocal; ++s)
                stage[sh::local_stage_index<Shape::kSplitsLocal>(m, c, s)] =
                    split[(static_cast<size_t>(m) * 24u + c) * 40u + Shape::split_begin(rank) + s];
    std::vector<int> stored(static_cast<size_t>(M) * 24u * Shape::kGroups, 0);
    const size_t at = sh::tp3_payload_byte_off(rank, M) / sizeof(float);
    for (int m = 0; m < M; ++m)
        for (int g = 0; g < Shape::kGroups; ++g)
            for (int c = 0; c < 24; ++c) {
                const float* p = &stage[sh::local_stage_index<Shape::kSplitsLocal>(m, c, Shape::group_begin(rank, g))];
                const size_t i = sh::payload_index<Shape::kGroups>(m, g, c);
                ++stored.at(i);
                slot.at(at + i) = (p[0] + p[1]) + (p[2] + p[3]);
            }
    for (int n : stored) CHECK(n == 1);
}

static void test_mhc_bits() {
    std::mt19937 rng(20261222u);
    std::uniform_real_distribution<float> mant(-2.0f, 2.0f);
    std::uniform_int_distribution<int> expo(-20, 20);
    long long values = 0, cut_differs = 0;
    for (int M = 1; M <= sh::kMaxRows; ++M) {
        for (int trial = 0; trial < 40; ++trial) {
            std::vector<float> split(static_cast<size_t>(M) * 24u * 40u);
            for (size_t i = 0; i < split.size(); ++i) {
                // Mixed magnitudes, cancelling neighbours and signed zeros: any other order of the additions shows.
                split[i] = std::ldexp(mant(rng), trial % 4 == 0 ? 0 : expo(rng));
                if (trial % 5 == 1 && i % 3 == 1) split[i] = -split[i - 1];
                if (trial == 2) split[i] = (i & 1) ? -0.0f : 0.0f;
            }
            std::vector<std::vector<float>> slot(3, std::vector<float>(static_cast<size_t>(M) * sh::kTp3SlotU16PerRow / 2u, 1e30f));
            send<sh::WholeSumShape<3>>(0, M, split, slot[0]);
            send<sh::WholeSumShape<3>>(1, M, split, slot[1]);
            send<sh::WholeSumShape<4>>(2, M, split, slot[2]);
            const float* rp[3];
            for (int r = 0; r < 3; ++r) rp[r] = slot[static_cast<size_t>(r)].data() + sh::tp3_payload_byte_off(r, M) / sizeof(float);
            for (int m = 0; m < M; ++m)
                for (int c = 0; c < 24; ++c) {
                    const float* s = &split[(static_cast<size_t>(m) * 24u + c) * 40u];
                    float want = 0.0f;
                    for (int k = 0; k < 10; ++k) want += (s[4 * k] + s[4 * k + 1]) + (s[4 * k + 2] + s[4 * k + 3]);
                    float a[3], b[3], d[4];
                    for (int g = 0; g < 3; ++g) {
                        a[g] = rp[0][sh::payload_index<3>(m, g, c)];
                        b[g] = rp[1][sh::payload_index<3>(m, g, c)];
                    }
                    for (int g = 0; g < 4; ++g) d[g] = rp[2][sh::payload_index<4>(m, g, c)];
                    CHECK(bits(sh::reduce_three_ranks_to_f32(a, b, d)) == bits(want));
                    ++values;
                    // Control: one partial result per rank instead of the single sums is not the same number.
                    const float per_rank = ((a[0] + a[1]) + a[2]) + ((b[0] + b[1]) + b[2]) + (((d[0] + d[1]) + d[2]) + d[3]);
                    cut_differs += bits(per_rank) != bits(want);
                }
        }
    }
    CHECK(cut_differs > values / 10); // the inputs can tell the two orders apart
    std::printf("[PASS] mHC: %lld outputs rebuilt from three slots, 0 bit differences (one partial per rank: %lld differ)\n", values,
                cut_differs);
}

static void test_l14_cover() {
    CHECK(r2::kL14Rows == 5 * kHiddenSize && r2::kL14Cols == (kEngramMaxNgram - 1) * kEngramHeads * kEngramHeadDim);
    std::vector<int> owner(r2::kL14Rows, 0);
    int64_t end = 0;
    for (int r = 0; r < 3; ++r) {
        const auto rows = r2::l14_rows(r);
        CHECK(rows.begin() == end && rows.begin() % r2::kL14Block == 0 && rows.size() % r2::kL14Block == 0);
        CHECK(rows.size() > r2::kL14SameKernelAbove && rows.size() <= r2::kL14SlotRows);
        for (int64_t i = rows.begin(); i < rows.end(); ++i) ++owner[static_cast<size_t>(i)];
        end = rows.end();
    }
    CHECK(end == r2::kL14Rows);
    for (int n : owner) CHECK(n == 1);
    CHECK(r2::l14_rows(3).size() == 0 && r2::l14_rows(-1).size() == 0);

    // Rank 2 gets no more than the heads it lacks leave room for: with them it reads at most as much as the others.
    const int64_t extra = (r2::l14_rows(2).size() - r2::l14_rows(0).size()) * r2::kL14Cols;
    CHECK(extra > 0 && extra - 3 * int64_t{r2::kL14Block} * r2::kL14Cols <= r2::kL14GapLayers * r2::kHeadGroupBytes);
    std::printf("[PASS] layer 14: 25600 rows have one owner each (%d, %d, %d), same kernel as the full projection\n",
                static_cast<int>(r2::l14_rows(0).size()), static_cast<int>(r2::l14_rows(1).size()), static_cast<int>(r2::l14_rows(2).size()));
}

// The path of the values: rank r writes its rows densely, equal slots are gathered, three 2D copies unpack them.
static void test_l14_gather() {
    for (int M = 1; M <= 16; ++M) {
        const size_t slot = static_cast<size_t>(M) * r2::kL14SlotRows;
        std::vector<uint32_t> rx(3 * slot, 0xDEADBEEFu), out(static_cast<size_t>(M) * r2::kL14Rows, 0xDEADBEEFu);
        for (int r = 0; r < 3; ++r) {
            const auto rows = r2::l14_rows(r);
            for (int m = 0; m < M; ++m)
                for (int64_t i = 0; i < rows.size(); ++i)
                    rx[static_cast<size_t>(r) * slot + static_cast<size_t>(m) * rows.size() + i] =
                        static_cast<uint32_t>(m * r2::kL14Rows + rows.begin() + i);
        }
        for (int r = 0; r < 3; ++r) {
            const auto rows = r2::l14_rows(r);
            const size_t width = static_cast<size_t>(rows.size());
            for (int m = 0; m < M; ++m)
                std::memcpy(out.data() + rows.begin() + static_cast<size_t>(m) * r2::kL14Rows,
                            rx.data() + static_cast<size_t>(r) * slot + static_cast<size_t>(m) * width, width * sizeof(uint32_t));
        }
        for (size_t i = 0; i < out.size(); ++i) CHECK(out[i] == i);
    }
    std::printf("[PASS] layer 14: gather and unpack put every value of 1..16 rows in its place\n");
}

static void test_policy() {
    sh::ShardPolicyInput in{};
    in.enabled = in.binv = in.deferred = in.onthefly_f32 = in.paired = in.transport_ok = true;
    in.rows = 2;
    in.hidden = kHiddenSize;
    for (int w = 1; w <= 4; ++w) {
        for (bool balance : {false, true}) {
            in.world = w;
            in.rank2_balance = balance;
            // Three ranks need the switch and a policy that has the Direct-MR ring and sharded QKV.
            const bool want = w == 4 || (w == 3 && balance && tp::tp_feature_policy(3).sharded_mhc);
            CHECK(sh::can_shard(in) == want);
        }
    }
    std::printf("[PASS] policy: four ranks as before, three only with the switch\n");
}

int main() {
    test_flag();
    test_qtail_flag();
    test_qtail_rows();
    test_mhc_cover();
    test_mhc_bits();
    test_l14_cover();
    test_l14_gather();
    test_policy();
    std::printf("[ALL PASS] test_tp3_rank2_host\n");
    return 0;
}
