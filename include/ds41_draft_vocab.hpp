#pragma once

// ============================================================================
// include/ds41_draft_vocab.hpp - smaller vocabulary for the DSpark drafter (DS41_DRAFT_VOCAB).
//
// The drafter reads the 4-bit plane of the LM head once per draft and the INT8 Markov table once per draft token. 38 %
// of these rows are tokens of scripts that a text in Latin letters never uses. Each rank builds its plane with the other
// rows in front and copies their Markov rows. While no request of a draft batch writes in another script, the drafter
// reads these rows only: the same kernels, fewer rows. The target reads the whole plane and maps its rows back. Which ids
// are kept follows from the tokenizer and Unicode (tools/make_draft_vocab.py).
//
// Three and four nodes: on by default with four, not measured with three. There the drafter has its own copies of the head
// (Packed5 and Packed7 up to 8 rows, INT8 above) and the target falls back to Packed7, so neither they nor the 4-bit plane
// change their order. The kept rows get copies of their own instead, see PackedTables: about 285 MB per rank on four nodes.
//
// What changes. A draft never proposes a dropped token, and the drop leaves its small share of the probability to the
// others. Drafts only guess: with Shared-Gumbel verification every output token comes from the scan of the target over
// the whole vocabulary, so the text has the same bits. Exact Token and Block verification keep the full drafter.
//
// Back to all rows. Every rank remembers per request where it last fed a dropped token. For kWindow tokens behind it
// drafts use the whole vocabulary. The choice may differ between ranks: the exchanged packets have the same size, and
// all ranks merge the same gathered bytes.
//
// No CUDA types: tests/test_draft_vocab_host.cpp covers all of it. Kernels: src/runtime/16d_draft_vocab.cuh.
// ============================================================================

#include "ds41_draft_vocab_ids.hpp"
#include "ds41_dspark_packed_head.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace ds41::draft_vocab {

inline constexpr int kIds    = static_cast<int>(sizeof(kKeptBits) / sizeof(kKeptBits[0])) * 32;
inline constexpr int kWindow = 256; // tokens behind a dropped one that are drafted from the whole vocabulary
inline constexpr int kTile   = 8;   // rows per tile of the 4-bit plane
inline constexpr int kHeadTile = 64; // rows per CTA of the INT8 head above 8 draft rows
static_assert(kIds == 129280);

// Unknown ids count as kept: they are not evidence of another script.
inline constexpr bool kept(int32_t id) noexcept {
    return id < 0 || id >= kIds || (kKeptBits[id >> 5] >> (id & 31) & 1u) != 0u;
}

// Pick: a comparison inside one server. The lowest two bits of the seed of a request choose: 0 and 1 take turns in blocks
// of 64 positions (1 swaps the blocks), 2 is the smaller vocabulary, 3 the whole one.
enum class Mode : uint8_t { Off, On, Pick };
inline constexpr int kBlockLog2 = 6;

// On by default, but three nodes need "1": it was not measured there. Three and four nodes keep more copies of the rows.
inline constexpr Mode parse_mode(const char* v, int world_size) noexcept {
    if (world_size < 1 || world_size > 4) return Mode::Off;
    if (v == nullptr || v[0] == '\0') return world_size == 3 ? Mode::Off : Mode::On;
    return v[1] != '\0' ? Mode::Off : v[0] == '1' ? Mode::On : v[0] == '2' ? Mode::Pick : Mode::Off;
}
inline Mode env_mode(int world_size) noexcept { return parse_mode(std::getenv("DS41_DRAFT_VOCAB"), world_size); }

// Where the kept rows of the draft head come from. Plane: the first rows of the 4-bit plane of the target, which then has
// another order. Packed: copies of the drafter's own head. A 4-bit draft head that refines from Packed7 has neither, and
// none has it on four nodes: the 4-bit kernels for that shard size read the plane in the order of the ids only.
enum class Form : uint8_t { None, Plane, Packed };
inline constexpr Form form_of(Mode mode, int world_size, bool draft_head_g16, bool refine_from_bf16) noexcept {
    if (mode == Mode::Off) return Form::None;
    if (world_size <= 2 || (world_size == 3 && draft_head_g16 && refine_from_bf16)) return Form::Plane;
    return draft_head_g16 ? Form::None : Form::Packed;
}

// Free memory that the tables need when they are built: up to 290 MB stay, about 400 MB more are needed for a moment on four
// nodes. On three nodes, where the shards are longer, it is about 840 MB in all; kLaterMib covers the rest. Later parts of
// the start take memory too, so this much must be left above the floor (DS41_MIN_FREE_MIB): the last check of the start stops
// all ranks. A rank with less reads all rows.
inline constexpr uint64_t kBuildMib = 700, kLaterMib = 4096;
inline std::string no_room_text(uint64_t avail_mib, uint64_t floor_mib) {
    return "no memory for its tables: " + std::to_string(avail_mib) + " MiB free, it needs " + std::to_string(kBuildMib + kLaterMib) +
           " MiB above the " + std::to_string(floor_mib) + " MiB of DS41_MIN_FREE_MIB";
}

// Startup agreement, so that all ranks have the same setting. Off leaves the digest unchanged. A rank without memory for
// its copies still starts: it reads all rows, and the packets do not change.
inline constexpr uint64_t fold_startup_agreement(uint64_t digest, Mode mode) noexcept {
    if (mode == Mode::Off) return digest;
    return (digest ^ (0x4456434200000000ULL | static_cast<uint64_t>(mode))) * 1099511628211ULL; // "DVCB", mode
}

// Names the setting in the message when the ranks differ. No bit: the rank has the default.
inline constexpr uint32_t startup_settings(int world_size, Mode mode) noexcept {
    if (mode == parse_mode(nullptr, world_size)) return 0u;
    return mode == Mode::Pick ? STARTUP_SETTING_DRAFT_VOCAB_PICK : STARTUP_SETTING_DRAFT_VOCAB;
}

inline constexpr bool in_turn(Mode mode, int32_t position, uint64_t seed) noexcept {
    const uint64_t block = (seed & 2u) != 0u ? 0u : static_cast<uint64_t>(position) >> kBlockLog2;
    return mode == Mode::On || (mode == Mode::Pick && ((block ^ seed) & 1u) == 0u);
}

// Order of the rows of a shard in its 4-bit plane: first the kept rows, then the dropped ones, both ascending, so that
// equal scores keep their order. Whole tiles of kept rows: the last one is filled up with the last dropped rows, which are
// rare tokens. Empty if the shard is not part of this vocabulary or has nothing to drop. PackedTables takes the first part
// of this order only, in tiles of kHeadTile.
inline std::vector<int32_t> shard_order(int first_id, int rows, int& kept_rows, int tile = kTile) {
    std::vector<int32_t> out;
    kept_rows = 0;
    if (first_id < 0 || rows <= 0 || rows % kTile != 0 || first_id > kIds - rows) return out;
    std::vector<uint8_t> in(static_cast<size_t>(rows));
    for (int v = 0; v < rows; ++v) kept_rows += in[static_cast<size_t>(v)] = kept(first_id + v);
    for (int v = rows - 1; v >= 0 && kept_rows % tile != 0; --v) if (!in[static_cast<size_t>(v)]) { in[static_cast<size_t>(v)] = 1; ++kept_rows; }
    if (kept_rows == 0 || kept_rows == rows) { kept_rows = 0; return out; }
    out.reserve(in.size());
    for (const uint8_t want : {1, 0}) for (int v = 0; v < rows; ++v) if (in[static_cast<size_t>(v)] == want) out.push_back(v);
    return out;
}

// Copies of the small tables for the kept rows of one rank, in device memory. The 4-bit plane needs none: its first rows
// are the kept ones, see LmHeadG16View::row_ids.
struct Tables {
    uint8_t*      block = nullptr;     // owns all of the memory below
    const int8_t* mk_w = nullptr;      // [rows, D_mk] INT8 Markov table
    const float*  mk_sc = nullptr;     // [rows]
    const float*  row_scale = nullptr; // [rows] of the INT8 LM head
    int           rows = 0;            // 0: not active

    static constexpr size_t bytes(int rows, int D_mk) noexcept {
        return static_cast<size_t>(rows) * (static_cast<size_t>(D_mk) + 2 * sizeof(float));
    }
};

// Form::Packed: the kept rows of the drafter's own head, in device memory. Row p of all of them is row row_ids[p] of the
// shard. The originals stay as they are, for the target and for drafts from the whole vocabulary. The last four members are
// the ones that dspark_p17f::prepare_packed7() fills.
struct PackedTables {
    int32_t*           row_ids = nullptr; // [Tables::rows]
    int8_t*            w_int8 = nullptr;  // [Tables::rows, hidden], for more than 8 draft rows
    p37d::ProposalHead packed7;           // Packed5 and Packed7, up to 8 draft rows
    const float*       packed_scale = nullptr;
    size_t             packed7_bytes = 0, draft5_bytes = 0;

    bool valid() const noexcept { return row_ids != nullptr && w_int8 != nullptr && packed7.tiles != nullptr; }
};

// Per slot: the position of the last dropped token among the rows it fed to the target.
class Follow {
public:
    void reset(int slots) { last_.assign(static_cast<size_t>(std::max(slots, 0)), Last{}); }

    // `epoch_of(slot)` counts the requests of a slot. No tokens (a forward pass over embeddings): nothing to learn.
    template <class EpochOf>
    void note(const int32_t* slots, const int32_t* tokens, const int32_t* positions, int rows, EpochOf&& epoch_of) noexcept {
        if (last_.empty() || slots == nullptr || tokens == nullptr || positions == nullptr) return;
        for (int m = 0; m < rows; ++m) {
            if (kept(tokens[m]) || slots[m] < 0 || static_cast<size_t>(slots[m]) >= last_.size()) continue;
            const uint64_t ep = epoch_of(slots[m]);
            Last& cur = last_[static_cast<size_t>(slots[m])];
            if (!cur.any || cur.epoch != ep || positions[m] >= cur.position) {
                cur = {ep, positions[m], true};
            }
        }
    }

    // Rewind after speculative rollback/truncation to `new_len` committed tokens in `tokens[0..new_len)`.
    // Zero-cost when no dropped token lies in the rolled-back tail `[new_len, ...)`.
    void rewind(int32_t slot, const int32_t* tokens, size_t new_len, uint64_t epoch) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= last_.size()) return;
        const Last& l = last_[static_cast<size_t>(slot)];
        if (!l.any || l.epoch != epoch || static_cast<int64_t>(l.position) < static_cast<int64_t>(new_len)) return;
        follow(slot, tokens, new_len, epoch);
    }

    // The text of a slot now is these tokens, for example from the prefix cache: nobody fed them in this slot.
    void follow(int32_t slot, const int32_t* tokens, size_t count, uint64_t epoch) noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= last_.size()) return;
        Last& l = last_[static_cast<size_t>(slot)];
        l = Last{};
        for (size_t back = 1; back <= count && back <= static_cast<size_t>(kWindow); ++back) {
            if (!kept(tokens[count - back])) { l = {epoch, static_cast<int32_t>(count - back), true}; return; }
        }
    }

    // `position`: of the last known token. Rejected drafts were fed too, so the remembered position can lie ahead of it.
    // Far away on either side it belongs to another part of the text.
    bool small_ok(int32_t slot, int32_t position, uint64_t epoch) const noexcept {
        if (slot < 0 || static_cast<size_t>(slot) >= last_.size()) return false;
        const Last& l = last_[static_cast<size_t>(slot)];
        const int64_t back = static_cast<int64_t>(position) - l.position;
        return !l.any || l.epoch != epoch || back <= -kWindow || back >= kWindow;
    }

private:
    struct Last { uint64_t epoch = 0; int32_t position = 0; bool any = false; };
    std::vector<Last> last_;
};

} // namespace ds41::draft_vocab
