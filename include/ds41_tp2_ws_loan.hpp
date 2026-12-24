#pragma once
// Prefill workspace that serves as expert slots during decode (DS41_TP2_WS_LOAN, one and two offloading ranks).
//
// The scratch buffers of a forward pass have room for a chunk of 16K rows. A decode step uses at most a few hundred
// rows, which lie at the start of each buffer. The memory behind these heads holds additional resident expert slots
// ("loan slots" of Tp2LayerDirectory) while the server decodes.
//
// The memory has one owner at a time. A forward pass takes back what its rows need, and the slots behind them stay: a
// turn with 1,000 new tokens leaves most of them in place, a chunk of 16K rows none. The coldest experts of each layer
// leave the cache and the others move into the slots that remain. Decode steps give the memory out again, empty.
// Nothing is allocated or freed after start-up, so the free RAM never changes.
//
// Plain C++17: src/runtime/26c_tp2_ws_loan.cuh and the host tests run the same plan.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::tp2_ws {

// Rows that a pass can have and still leave the slots of that level in place. The first level is more than any decode
// or draft pass has.
inline constexpr size_t kLevels = 5u;
inline constexpr std::array<int, kLevels> kLevelRows{512, 1024, 2048, 4096, 8192};
inline constexpr int kPadRows = 16;          // the scratch buffers have a few rows more than the pass
inline constexpr int kAllRows = 1 << 30;     // for a pass that uses the whole workspace
// Forward passes with few rows in a row before the experts get the memory. Between two chunks there may be one.
inline constexpr int kSmallStreak     = 2;
inline constexpr size_t kSlotAlign    = 4096u;

// Check is a test mode: before every decode step the loan slots must hold the bytes of the step before.
enum class Mode : uint8_t { Off, On, Check };

inline bool parse_mode(const char* v, Mode& out) noexcept {
    out = Mode::Off;
    if (!v || v[0] == '\0') return true;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '2') return false;
    out = static_cast<Mode>(v[0] - '0');
    return true;
}

// DS41_TP2_WS_LOAN_KEEP_ROWS: a pass with more rows takes back everything. Rounded down to a level.
inline int keep_rows(const char* v) noexcept {
    const long n = v && v[0] ? std::strtol(v, nullptr, 10) : kLevelRows.back();
    int out = kLevelRows.front();
    for (int r : kLevelRows) out = n >= r ? r : out;
    return out;
}

// The first level that has room for `rows`, kLevels if none has.
inline size_t level_of(int rows, int keep) noexcept {
    size_t k = 0u;
    while (k < kLevels && rows > kLevelRows[k]) ++k;
    return k > 0u && rows > keep ? kLevels : k;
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

// Slots in [lo, hi), as far back as possible. A slot is never divided, so the start of the range stays unused.
inline uint32_t slots_in(uintptr_t lo, uintptr_t hi, uint64_t stride, uintptr_t& first) noexcept {
    lo = (lo + kSlotAlign - 1u) & ~static_cast<uintptr_t>(kSlotAlign - 1u);
    const uint32_t n = stride == 0ULL || hi <= lo ? 0u : static_cast<uint32_t>((hi - lo) / stride);
    first = (hi - n * stride) & ~static_cast<uintptr_t>(kSlotAlign - 1u);
    return n;
}

// What each buffer keeps for a pass with the rows of a level, and what is behind the first level. Addresses.
struct Plan {
    std::array<std::vector<Span>, kLevels> keep;
    std::vector<Span> tails;

    // A buffer with `rows` rows of `row_bytes`.
    void add_rows(uintptr_t at, size_t rows, size_t row_bytes) {
        std::array<size_t, kLevels> used{};
        for (size_t k = 0u; k < kLevels; ++k) used[k] = std::min(rows, static_cast<size_t>(kLevelRows[k] + kPadRows)) * row_bytes;
        for (size_t k = 0u; k < kLevels; ++k) keep[k].push_back({at, at + used[k]});
        if (used[0] < rows * row_bytes) tails.push_back({at + used[0], at + rows * row_bytes});
    }
};

struct Region { // a run of slots
    uintptr_t first = 0u;
    uint32_t  slots = 0u;
};

struct LoanSlot {
    uintptr_t at    = 0u;
    size_t    level = 0u; // a pass up to this level does not touch it
};

// All slots, those that stay longest first.
inline std::vector<LoanSlot> cut_slots(const Plan& plan, uint64_t stride, std::vector<Region>& regions) {
    std::vector<LoanSlot> out;
    regions.clear();
    for (const Span& t : plan.tails) {
        Region r;
        r.slots = slots_in(t.begin, t.end, stride, r.first);
        if (r.slots == 0u) continue;
        regions.push_back(r);
        for (uint32_t i = 0u; i < r.slots; ++i) {
            const uintptr_t a = r.first + i * stride, b = a + stride;
            size_t level = 0u;
            const auto free_at = [&](size_t k) {
                return std::none_of(plan.keep[k].begin(), plan.keep[k].end(), [&](const Span& s) { return a < s.end && s.begin < b; });
            };
            while (level + 1u < kLevels && free_at(level + 1u)) ++level;
            out.push_back({a, level});
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const LoanSlot& x, const LoanSlot& y) { return x.level > y.level; });
    return out;
}

// Slots per level, that level or a higher one.
using LevelCounts = std::array<uint32_t, kLevels>;
inline LevelCounts count_levels(const std::vector<LoanSlot>& slots) noexcept {
    LevelCounts n{};
    for (const LoanSlot& s : slots) {
        for (size_t k = 0u; k <= s.level; ++k) ++n[k];
    }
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

// Who has the memory, for the forward pass that starts now.
enum class Step : uint8_t { Keep, Lend, TakeBack };

struct Owner {
    size_t held = kLevels; // the workspace has the slots below this level: 0 none, kLevels all of them
    int  large  = 0;       // passes above the first level that are running
    int  streak = 0;       // passes of the first level since then

    bool lent() const noexcept { return held < kLevels; }

    // `parked`: a sliced prefill waits between two decode steps, with its state behind the heads.
    Step next(size_t level, bool parked) noexcept {
        if (level > 0u) {
            streak = 0;
            if (level <= held) return Step::Keep;
            held = level;
            return Step::TakeBack;
        }
        if (held == 0u || large > 0 || parked || ++streak < kSmallStreak) return Step::Keep;
        held = 0u;
        return Step::Lend;
    }
};

} // namespace ds41::tp2_ws
