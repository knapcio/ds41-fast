#pragma once
// Prefill workspace that serves as expert slots during decode (DS41_TP2_WS_LOAN, one and two offloading ranks).
//
// The scratch buffers of a forward pass have room for a chunk of 16K rows. Decode, draft and slot work use at most the
// first prefill_slice::kForeignRows rows of each. The memory behind these heads holds additional resident expert slots
// ("loan slots" of Tp2LayerDirectory) while the server decodes.
//
// The memory has one owner at a time. A pass with more rows takes all of it back before it starts: the coldest experts
// of each layer leave the cache, and the others move into its base slots. Decode steps give the memory out again, empty.
// Nothing is allocated or freed after start-up, so the free RAM never changes.
//
// Plain C++17: src/runtime/26c_tp2_ws_loan.cuh and the host tests run the same plan.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ds41::tp2_ws {

inline constexpr int kHeadRows = 640;     // prefill_slice::kForeignRows. A pass with more rows needs the whole workspace
// One node can make the heads longer (DS41_TP2_WS_LOAN_ROWS): prompts with a few more rows then leave the loan alone, and
// there are fewer slots to lend. Do not raise the maximum before you have read what the passes up to there write.
inline constexpr int kMaxHeadRows = 1152;
inline constexpr int kPadRows  = 16;      // the scratch buffers have a few rows more than the pass
inline constexpr int kAllRows  = 1 << 30; // for work that needs it whatever its rows are
// Forward passes with few rows in a row before the experts get the memory. Between two chunks there may be one.
inline constexpr int kSmallStreak  = 2;
inline constexpr size_t kSlotAlign = 4096u;

// Check is a test mode: before every pass the loan slots must hold the bytes of the pass before.
enum class Mode : uint8_t { Off, On, Check };
inline constexpr Mode kModeDefault = Mode::On; // without NVMe expert offload it is Off

inline bool parse_mode(const char* v, Mode& out) noexcept {
    out = kModeDefault;
    if (!v || v[0] == '\0') return true;
    out = Mode::Off;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '2') return false;
    out = static_cast<Mode>(v[0] - '0');
    return true;
}

inline bool parse_head_rows(const char* v, int& out) noexcept {
    out = kHeadRows;
    if (!v || v[0] == '\0') return true;
    int n = 0;
    for (; *v >= '0' && *v <= '9' && n <= kMaxHeadRows; ++v) n = n * 10 + (*v - '0');
    if (*v != '\0' || n < kHeadRows || n > kMaxHeadRows) return false;
    out = n;
    return true;
}

struct Span {
    size_t begin = 0u;
    size_t end   = 0u;
};

// What `keep` leaves of [0, bytes).
inline std::vector<Span> gaps(size_t bytes, std::vector<Span> keep) {
    std::vector<Span> out;
    std::sort(keep.begin(), keep.end(), [](const Span& a, const Span& b) { return a.begin < b.begin; });
    size_t at = 0u;
    for (const Span& k : keep) {
        if (k.end <= k.begin) continue;
        if (k.begin > at) out.push_back({at, std::min(k.begin, bytes)});
        at = std::max(at, k.end);
        if (at >= bytes) return out;
    }
    if (at < bytes) out.push_back({at, bytes});
    return out;
}

// What is behind the head of a buffer with `rows` rows of `row_bytes` at address `at`.
inline void add_tail(std::vector<Span>& tails, uintptr_t at, size_t rows, size_t row_bytes, int head_rows) {
    const size_t keep = static_cast<size_t>(head_rows + kPadRows);
    if (rows > keep) tails.push_back({at + keep * row_bytes, at + rows * row_bytes});
}

struct Region { // a run of slots
    uintptr_t first = 0u;
    uint32_t  slots = 0u;
};

// The slots of [lo, hi), as far back as possible. A slot is never divided, so the start of the range stays unused.
inline Region slots_in(uintptr_t lo, uintptr_t hi, uint64_t stride) noexcept {
    lo = (lo + kSlotAlign - 1u) & ~static_cast<uintptr_t>(kSlotAlign - 1u);
    Region r;
    r.slots = stride == 0ULL || hi <= lo ? 0u : static_cast<uint32_t>((hi - lo) / stride);
    r.first = (hi - r.slots * stride) & ~static_cast<uintptr_t>(kSlotAlign - 1u);
    return r;
}

inline std::vector<Region> cut_slots(const std::vector<Span>& tails, uint64_t stride) {
    std::vector<Region> out;
    for (const Span& t : tails) {
        const Region r = slots_in(t.begin, t.end, stride);
        if (r.slots > 0u) out.push_back(r);
    }
    return out;
}

inline uint32_t count_slots(const std::vector<Region>& regions) noexcept {
    uint32_t n = 0u;
    for (const Region& r : regions) n += r.slots;
    return n;
}

// The start-up vote of a rank on its resident slots. Bit 0: they can be compact here (compact_slots_agreed). Bit 1: it
// measures its slot budget (DS41_TP2_AVG_CAP=auto). Bit 2: it has room for the large prefill banks of two nodes. Then how
// many loan slots the rank has if they are compact, and if they are raw.
inline constexpr uint64_t kVoteAutoCap    = 2ULL;
inline constexpr uint64_t kVoteLargeBanks = 4ULL;
inline uint64_t slot_vote(bool compact, uint32_t loan_compact, uint32_t loan_raw, bool auto_cap = false, bool large_banks = false) noexcept {
    return (compact ? 1ULL : 0ULL) | (auto_cap ? kVoteAutoCap : 0ULL) | (large_banks ? kVoteLargeBanks : 0ULL) |
           uint64_t{std::min(loan_compact, 0xFFFFu)} << 16 | uint64_t{std::min(loan_raw, 0xFFFFu)} << 32;
}

// The ranks compare the size of their banks at the start, so the default is the large one only if all of them have room.
inline bool large_banks_agreed(int world_size, const uint64_t* votes) noexcept {
    return votes != nullptr && std::all_of(votes, votes + world_size, [](uint64_t v) { return (v & kVoteLargeBanks) != 0ULL; });
}

// With `auto` the ranks exchange their budgets next, so all of them have to do it or none.
inline bool auto_cap_agreed(uint64_t own, int world_size, const uint64_t* votes) noexcept {
    for (int r = 0; votes != nullptr && r < world_size; ++r) {
        if (((votes[r] ^ own) & kVoteAutoCap) != 0ULL) return false;
    }
    return true;
}

// All ranks lend the same number of slots, and none if one of them has none. `votes` is null without a collective.
inline uint32_t loan_slots_agreed(bool compact, uint64_t own, int world_size, const uint64_t* votes) noexcept {
    const auto slots = [compact](uint64_t vote) { return static_cast<uint32_t>(vote >> (compact ? 16 : 32)) & 0xFFFFu; };
    if (world_size <= 1) return slots(own);
    uint32_t n = votes != nullptr ? slots(own) : 0u;
    for (int r = 0; votes != nullptr && r < world_size; ++r) n = std::min(n, slots(votes[r]));
    return n;
}

// Shares `loan` slots among the layers: up to the caps that a larger budget would give (`target`), the rest in turn.
template <size_t L>
std::array<uint32_t, L> split_loan(const std::array<uint32_t, L>& base, const std::array<uint32_t, L>& target,
                                   uint32_t loan, uint32_t max_cap) {
    std::array<uint32_t, L> out{};
    uint32_t left = loan;
    for (size_t l = 0u; l < L; ++l) {
        out[l] = std::min(left, target[l] > base[l] ? target[l] - base[l] : 0u);
        left -= out[l];
    }
    for (bool more = true; left > 0u && more;) {
        more = false;
        for (size_t l = 0u; l < L && left > 0u; ++l) {
            if (base[l] + out[l] >= max_cap) continue;
            ++out[l];
            --left;
            more = true;
        }
    }
    return out;
}

// What a forward pass asks for. Split prefill places the parts of the ranks by the capacity of a buffer, and a sliced one
// parks its state behind the heads, so both need all of it whatever their rows are.
inline constexpr int claim_rows(int rows, bool split, bool sliced) noexcept { return split || sliced ? kAllRows : rows; }

// Adds the shares of the layers to the residency digest that two ranks compare at start. The base slots alone do not show
// every difference: with the smallest total, two DS41_TP2_CAP_PROFILE values give the same ones and lend differently.
template <size_t L>
uint64_t fold_split(uint64_t digest, const std::array<uint32_t, L>& loan) noexcept {
    if (std::all_of(loan.begin(), loan.end(), [](uint32_t n) { return n == 0u; })) return digest;
    for (const uint32_t n : loan) digest = (digest ^ n) * 1099511628211ULL;
    return digest;
}

// Who has the memory, for the forward pass that starts now.
enum class Step : uint8_t { Keep, Lend, TakeBack };

struct Owner {
    bool lent   = false;
    int  large  = 0; // passes that need the whole workspace and are running
    int  streak = 0; // passes with few rows since then
    int  head_rows = kHeadRows; // a pass with more needs the whole workspace

    // `parked`: a sliced prefill waits between two decode steps, with its state behind the heads.
    Step next(int rows, bool parked) noexcept {
        if (rows > head_rows) {
            streak = 0;
            return std::exchange(lent, false) ? Step::TakeBack : Step::Keep;
        }
        if (lent || large > 0 || parked || ++streak < kSmallStreak) return Step::Keep;
        lent = true;
        return Step::Lend;
    }
};

} // namespace ds41::tp2_ws
