// include/ds41_prefill_pair_run.hpp — all 32K pairs of a long prompt from one command (DS41_PREFILL_MULTI_PAIR_CMD)
//
// Rank 0 runs a long prompt as pairs of 16K chunks and sent each pair to the workers as a CMD_FORWARD of its own:
// 32,768 rows of slot, token, position and sampling parameters plus 16,384 lookahead tokens, 1.25 MB per worker.
// That is more than an RDMA control slot holds, so it went over TCP on the management network while all GPUs were
// idle. DS41_PREFILL_MULTI_PAIR_CMD=1 (default 1 since v0.18.0, 0 disables; same value on all ranks) sends the token ids of the prompt once:
//
//   first pair    head, sampling parameters, the token ids of this pair and of the pairs after it
//   later pairs   head, sampling parameters. About 100 bytes, one RDMA control slot.
//
// Workers keep the token ids and rebuild the rows and the lookahead of every pair from them, inside the parser.
// What the parser hands out is byte for byte what the long form gives, so nothing behind it knows about this.
//
// Rank 0 still decides about every pair on its own, after the one before: a short prompt, a cancel or a decoding
// stream ends the run by not being followed by another pair. Nothing has to be taken back on the workers.
//
// A prompt can be longer than one command should be. So a command carries the token ids that its own pair needs
// and the workers do not have yet, and as many of the following ones as fit into the path it takes anyway: one
// control slot, one burst of slots (DS41_ROCE_PREFILL_CTRL), or TCP with at most kMaxTokensPerCmd. The first TCP
// command is therefore never longer than the command of a single pair was.
#ifndef DS41_PREFILL_PAIR_RUN_HPP
#define DS41_PREFILL_PAIR_RUN_HPP

#include "ds41_config.h"
#include "ds41_prefill_paired_32k.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace ds41::prefill_run {

inline constexpr bool parse_env(const char* raw) noexcept { return ds41::parse_bool_with_default(raw, true); }
inline bool enabled_from_env() noexcept { return parse_env(std::getenv("DS41_PREFILL_MULTI_PAIR_CMD")); }

// Startup agreement: unchanged while off. The tag digit is the revision of the wire format below.
inline uint64_t fold_startup_agreement(uint64_t digest, bool enabled) noexcept {
    if (!enabled) return digest;
    for (const uint8_t b : {uint8_t('M'), uint8_t('P'), uint8_t('C'), uint8_t('1')}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

// Token ids in one command at most: 1 MiB, less than the 1,179,676 bytes of a single pair in the long form.
inline constexpr int32_t kMaxTokensPerCmd = 262144;

// Wire: RunHead, one WireSpT if the command has sampling parameters, tok_count token ids. A lookahead sends only
// its header. The other trailers of CMD_FORWARD follow unchanged.
struct RunHead {
    uint32_t generation = 0u; // identifies the run, never 0. A new one starts with tok_from == pos0.
    int32_t  slot       = -1;
    int32_t  pos0       = -1; // first position of this pair
    int32_t  tok_from   = -1; // position of the first token id in this command
    int32_t  tok_count  = 0;
};
static_assert(sizeof(RunHead) == 20u && std::is_trivially_copyable<RunHead>::value);

inline constexpr uint32_t next_generation(uint32_t g) noexcept { return g + 1u != 0u ? g + 1u : 1u; }

// Position up to which the pairs that can follow a pair ending at `pair_end` need token ids, including the
// lookahead of the last one. Same split as plan_paired_32k().
inline constexpr int32_t run_end(int32_t pair_end, int32_t prompt_len) noexcept {
    using namespace ds41::paired_32k;
    int32_t p = pair_end;
    while (prompt_len - p >= kFullChunkTokens + kMinSecondChunkTokens) p += std::min(prompt_len - p, kMaxPairedTokens);
    return p + std::min(std::max(prompt_len - p, 0), kFullChunkTokens);
}

// The prompt of a request. `key` tells admissions apart, because request ids and slots are used again.
struct Source {
    uint64_t       key        = 0u;
    const int32_t* prompt     = nullptr;
    int32_t        prompt_len = 0;
};

// True if these rows and this lookahead are what a worker rebuilds from the prompt.
inline bool matches_prompt(const Source& src, int32_t pos0, const int32_t* tokens, int rows, int32_t la_pos0,
                           const int32_t* la_tokens, int la_rows) noexcept {
    const auto part = [&](int64_t pos, const int32_t* t, int n) {
        return pos >= 0 && n >= 0 && pos + n <= src.prompt_len &&
               (n == 0 || (t != nullptr && std::memcmp(src.prompt + pos, t, static_cast<size_t>(n) * sizeof(*t)) == 0));
    };
    return src.prompt != nullptr && rows > 0 && part(pos0, tokens, rows) &&
           (la_rows == 0 || la_pos0 == pos0 + rows) && part(static_cast<int64_t>(pos0) + rows, la_tokens, la_rows);
}

// Bytes that a command may have on each path, 0 if the path is closed for it. `fixed`: all bytes but token ids.
struct PathLimits {
    size_t fixed = 0u;
    size_t slot  = 0u; // one RDMA control message
    size_t burst = 0u; // consecutive control messages
};

struct TxPlan {
    uint32_t generation = 0u;
    int32_t  tok_from   = 0;
    int32_t  tok_count  = 0;
};

// Rank 0: what the workers already have.
class Sender {
public:
    void reset() noexcept { *this = Sender{}; }

    // Does not change anything: call commit() once the command is out.
    TxPlan plan(const Source& src, int32_t slot, int32_t pos0, int rows, int la_rows, const PathLimits& lim) const noexcept {
        const int32_t pair_end = pos0 + rows;
        const bool same = generation_ != 0u && key_ == src.key && slot_ == slot && prompt_len_ == src.prompt_len &&
                          pos0 >= next_pos_ && pos0 <= end_;
        TxPlan out{same ? generation_ : next_generation(generation_), same ? end_ : pos0, 0};
        const int32_t need = std::max(pair_end + la_rows - out.tok_from, 0);
        if (need == 0) return out;
        const int32_t want = std::max(need, run_end(pair_end, src.prompt_len) - out.tok_from);
        for (const size_t bytes : {lim.slot, lim.burst}) {
            const size_t room = bytes > lim.fixed ? (bytes - lim.fixed) / sizeof(int32_t) : 0u;
            if (room >= static_cast<size_t>(need)) {
                out.tok_count = static_cast<int32_t>(
                    std::min({static_cast<size_t>(want), room, static_cast<size_t>(kMaxTokensPerCmd)}));
                return out;
            }
        }
        out.tok_count = std::max(need, std::min(want, kMaxTokensPerCmd));
        return out;
    }

    void commit(const Source& src, int32_t slot, int32_t pair_end, const TxPlan& sent) noexcept {
        generation_ = sent.generation;
        key_        = src.key;
        slot_       = slot;
        prompt_len_ = src.prompt_len;
        next_pos_   = pair_end;
        end_        = sent.tok_from + sent.tok_count;
    }

private:
    uint32_t generation_ = 0u;
    uint64_t key_        = 0u;
    int32_t  slot_       = -1;
    int32_t  prompt_len_ = 0;
    int32_t  next_pos_   = 0;
    int32_t  end_        = 0; // the workers have the token ids before this position
};

// Workers: the token ids of the current run. Every field has one legal value or range that follows from what came
// before, so anything else is refused. After a refusal the caller must poison the mesh.
class Receiver {
public:
    void reset() noexcept {
        generation_ = 0u;
        slot_ = -1;
        prompt_len_ = base_ = next_pos_ = 0;
        tokens_.clear();
    }

    // Fills the vectors that the long form fills. `rows` was checked against the row limit.
    template <typename WireSpT, typename SpT, typename ReaderT>
    bool read_rows(ReaderT& reader, uint32_t rows, bool has_sp, uint32_t prompt_total_len, std::vector<int32_t>& slots,
                   std::vector<int32_t>& tokens, std::vector<int32_t>& positions, std::vector<SpT>& sps) {
        RunHead h{};
        WireSpT w{};
        sps.clear();
        if (!reader.read_exact(&h, sizeof(h)) || (has_sp && !reader.read_exact(&w, sizeof(w))) || !accept(h, rows, prompt_total_len)) {
            return false;
        }
        if (h.tok_count > 0) {
            // Token ids of another run, or before this pair, are not needed again.
            const size_t drop = h.generation != generation_ ? tokens_.size() : static_cast<size_t>(h.pos0 - base_);
            tokens_.erase(tokens_.begin(), tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
            base_ = h.pos0;
            const size_t have = tokens_.size();
            tokens_.resize(have + static_cast<size_t>(h.tok_count));
            if (!reader.read_exact(tokens_.data() + have, static_cast<size_t>(h.tok_count) * sizeof(int32_t))) return false;
        }
        generation_ = h.generation;
        slot_       = h.slot;
        prompt_len_ = static_cast<int32_t>(prompt_total_len);
        next_pos_   = h.pos0 + static_cast<int32_t>(rows);
        if (!copy(h.pos0, static_cast<int32_t>(rows), tokens)) return false;
        slots.assign(rows, h.slot);
        positions.resize(rows);
        for (uint32_t i = 0u; i < rows; ++i) positions[i] = h.pos0 + static_cast<int32_t>(i);
        if (has_sp) sps.assign(rows, SpT{w.seed, w.temperature, w.top_p, w.top_k});
        return true;
    }

    // Token ids of positions [pos, pos + n). False if this rank does not have them all.
    bool copy(int32_t pos, int32_t n, std::vector<int32_t>& out) const {
        if (pos < base_ || n <= 0 || static_cast<int64_t>(pos) + n > end()) return false;
        const auto first = tokens_.begin() + (pos - base_);
        out.assign(first, first + n);
        return true;
    }

    size_t held() const noexcept { return tokens_.size(); }

private:
    int64_t end() const noexcept { return static_cast<int64_t>(base_) + static_cast<int64_t>(tokens_.size()); }

    bool accept(const RunHead& h, uint32_t rows, uint32_t prompt_total_len) const noexcept {
        const int64_t len = prompt_total_len;
        if (h.generation == 0u || h.slot < 0 || h.pos0 < 0 || h.tok_count < 0 || h.tok_count > kMaxTokensPerCmd || rows == 0u ||
            len > std::numeric_limits<int32_t>::max() || static_cast<int64_t>(h.pos0) + rows > len ||
            static_cast<int64_t>(h.tok_from) + h.tok_count > len) {
            return false;
        }
        if (h.generation != generation_) { // a new run brings at least its first pair
            return h.generation == next_generation(generation_) && h.tok_from == h.pos0 &&
                   static_cast<int64_t>(h.tok_count) >= static_cast<int64_t>(rows);
        }
        return h.slot == slot_ && len == prompt_len_ && h.pos0 >= next_pos_ && h.pos0 <= end() && h.tok_from == end();
    }

    uint32_t generation_ = 0u;
    int32_t  slot_       = -1;
    int32_t  prompt_len_ = 0;
    int32_t  base_       = 0; // position of tokens_[0]
    int32_t  next_pos_   = 0; // pairs only move forward
    std::vector<int32_t> tokens_;
};

// DS41_PREFILL_PAIR_TIMES (measurement only, default 0): where the time between two pairs of a prompt goes, on
// every rank. `between`: from the end of the last kernel of the pair before to the call of this one (step loop and
// command). `prepare`: to the launch of its first kernel (votes, checks, uploads). In both the GPU has nothing to do.
inline bool pair_times_from_env() noexcept {
    const char* raw = std::getenv("DS41_PREFILL_PAIR_TIMES");
    return raw && raw[0] == '1' && raw[1] == '\0';
}

class PairClock {
public:
    using Clock = std::chrono::steady_clock;
    struct Times {
        double between_ms = -1.0; // below 0: not the pair right after the one before
        double prepare_ms = 0.0;
        double run_ms     = 0.0;
    };

    void enter(Clock::time_point t) noexcept { enter_ = launch_ = t; }
    void launch(Clock::time_point t) noexcept { launch_ = t; }
    Times done(Clock::time_point t, int32_t slot, int32_t pos0, int32_t rows) noexcept {
        Times out{};
        if (slot == slot_ && pos0 == next_pos_) out.between_ms = ms(done_, enter_);
        out.prepare_ms = ms(enter_, launch_);
        out.run_ms     = ms(launch_, t);
        done_ = t;
        slot_ = slot;
        next_pos_ = pos0 + rows;
        return out;
    }

private:
    static double ms(Clock::time_point a, Clock::time_point b) noexcept {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    Clock::time_point enter_{}, launch_{}, done_{};
    int32_t slot_ = -1;
    int32_t next_pos_ = -1;
};

} // namespace ds41::prefill_run

#endif // DS41_PREFILL_PAIR_RUN_HPP
