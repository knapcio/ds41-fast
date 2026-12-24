#pragma once

// ============================================================================
// include/ds41_embed_nvme_cache.hpp — exact host cache for an embed.weight that stays on NVMe (W <= 2)
//
// embed.weight is [129280, 5120] BF16: 1,262.5 MiB that a step reads only a few rows of. With
// DS41_OFFLOAD_EMBED the pack loader does not place it in the weight slab. This cache keeps 16,384 rows
// (160 MiB) in host RAM and reads every other row from the tensor's own bytes in rank{r}.ds41, so the pack
// needs no change and a row is always the bytes of the checkpoint.
//
//   boot    PackVmmLoader streams the tensor through absorb() while it checks the tensor's SHA-256. That fills
//           rows 0..16383 without extra I/O and keeps a 64-bit checksum of every row (1 MiB).
//   lookup  fetch_rows_bf16() copies hits and reads all misses of a call in batches (O_DIRECT, io_uring). A row
//           enters the cache only after its checksum matched. Replacement is LRU: the low token ids alone cover
//           about 80% of real text, the LRU set 93-99%.
//   errors  a short read, a changed row or a token outside the vocabulary fails the call. Nothing is guessed.
//
// Host only, no CUDA dependency.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_uring.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_pack.h"
#include "ds41_vmm_loader.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace ds41::embed_offload {

inline constexpr char     kTensorName[] = "embed.weight";
inline constexpr uint32_t kHotRows      = 16384u; // 160 MiB
inline constexpr int      kStageRows    = 256;    // distinct rows of one staged GPU batch, 2.5 MiB
inline constexpr int      kStageTokens  = 4096;   // tokens of one staged GPU batch

static_assert(kStageRows >= kMaxVerifyRows, "a whole decode batch must fit into one staged batch");

struct Geometry {
    uint32_t vocab    = static_cast<uint32_t>(kVocabSize);
    uint32_t cols     = static_cast<uint32_t>(kHiddenSize);
    uint32_t hot_rows = kHotRows;

    constexpr uint64_t row_bytes() const noexcept { return static_cast<uint64_t>(cols) * 2u; }
    constexpr uint64_t table_bytes() const noexcept { return row_bytes() * vocab; }
    constexpr uint64_t hot_bytes() const noexcept { return row_bytes() * hot_rows; }
    constexpr bool valid() const noexcept {
        return cols > 0u && hot_rows > 0u && hot_rows < 0x8000u && hot_rows <= vocab && vocab <= (1u << 24);
    }
};

static_assert(Geometry{}.valid());
static_assert(Geometry{}.table_bytes() == 1323827200ULL && Geometry{}.hot_bytes() == (160ULL << 20));
static_assert(Geometry{}.table_bytes() - Geometry{}.hot_bytes() == 1156055040ULL, "1,102.5 MiB");

// ---- Policy ----------------------------------------------------------------------------------------------
struct Decision {
    bool        offload = false;
    bool        fatal   = false;   // the user asked for two things that exclude each other
    const char* note    = nullptr; // why the answer differs from what the setting or the default says
};

// `env` is DS41_OFFLOAD_EMBED. `ids_on_gpu`: a feature is on that picks token ids on the GPU and embeds them in
// the same graph, so the host cannot stage their rows.
inline constexpr Decision decide(int world_size, const char* env, bool ids_on_gpu) noexcept {
    const auto spec = tp::NvmeOffloadSpec::for_world(world_size);
    const bool want = parse_bool_with_default(env, spec.default_offload_embed);
    if (!spec.active) {
        return {false, false, want ? "DS41_OFFLOAD_EMBED applies to one and two nodes only" : nullptr};
    }
    if (!want) return {};
    if (!ids_on_gpu) return {true, false, nullptr};
    return {false, env_is_explicitly_set(env),
            "DS41_C1_GPU_PIPELINE and the causal refiner embed token ids that only the GPU knows"};
}

// ---- Row checksum ----------------------------------------------------------------------------------------
// Four multiply-rotate lanes. Every step is a bijection of its lane, so a change inside one 64-bit word always
// changes the result.
inline uint64_t row_checksum(const uint8_t* p, size_t n) noexcept {
    constexpr uint64_t kA = 0x9E3779B185EBCA87ULL, kB = 0xC2B2AE3D27D4EB4FULL, kC = 0x165667B19E3779F9ULL;
    const auto rotl = [](uint64_t v, int r) noexcept { return (v << r) | (v >> (64 - r)); };
    uint64_t lane[4] = {kA + kB, kB, 0u, 0u - kA};
    size_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        uint64_t w[4];
        std::memcpy(w, p + i, sizeof(w));
        for (int k = 0; k < 4; ++k) lane[k] = rotl(lane[k] + w[k] * kB, 31) * kA;
    }
    uint64_t h = rotl(lane[0], 1) + rotl(lane[1], 7) + rotl(lane[2], 12) + rotl(lane[3], 18) + n;
    for (; i < n; i += 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, std::min<size_t>(8u, n - i));
        h = rotl(h ^ (w * kB), 27) * kA + kC;
    }
    h = (h ^ (h >> 33)) * kB;
    h = (h ^ (h >> 29)) * kC;
    return h ^ (h >> 32);
}

// ---- Staged batches --------------------------------------------------------------------------------------
struct StageBatch {
    int tokens = 0; // leading tokens of the input that the batch covers
    int rows   = 0; // distinct rows it needs
};

// Longest prefix of `token_ids` with at most kStageRows distinct ids and kStageTokens tokens. Writes the
// distinct ids in order of first use, and for every token the index of its row. For any M > 0 at least one
// token is taken.
inline StageBatch plan_stage_batch(const int32_t* token_ids, int M, int32_t* unique_ids, int32_t* row_of) noexcept {
    constexpr uint32_t kTable = 1024u; // power of two, 4 * kStageRows
    static_assert(kTable >= 4u * static_cast<uint32_t>(kStageRows));
    std::array<int16_t, kTable> table;
    table.fill(-1);
    StageBatch b{};
    const int limit = std::min(M, kStageTokens);
    for (; b.tokens < limit; ++b.tokens) {
        const int32_t id = token_ids[b.tokens];
        uint32_t h = (static_cast<uint32_t>(id) * 2654435761u) >> 22;
        while (table[h] >= 0 && unique_ids[table[h]] != id) h = (h + 1u) & (kTable - 1u);
        if (table[h] < 0) {
            if (b.rows == kStageRows) break;
            table[h] = static_cast<int16_t>(b.rows);
            unique_ids[b.rows++] = id;
        }
        row_of[b.tokens] = table[h];
    }
    return b;
}

// ---- Cache -----------------------------------------------------------------------------------------------
// Where the tensor lives: its bytes in the pack file and the SHA-256 that the loader checked at boot.
struct Source {
    std::string             path;
    uint64_t                offset = 0u;
    uint64_t                nbytes = 0u;
    std::array<uint8_t, 32> sha256{};
};

struct Stats {
    uint64_t rows      = 0u; // rows returned
    uint64_t nvme_rows = 0u; // rows read from NVMe
    uint64_t batches   = 0u; // NVMe batches
};

class EmbedNvmeCache final : public ds41::pack::ExternalTensorSink {
public:
    explicit EmbedNvmeCache(Geometry g = Geometry{}) : g_(g) {}

    const Geometry& geometry() const noexcept { return g_; }
    const Source& source() const noexcept { return src_; }
    bool ready() const noexcept { return ready_; }

    // ---- boot: called by PackVmmLoader ----
    // Any other shape or type stays an ordinary resident tensor.
    bool wants(const ds41::pack::TensorEntry& e) const noexcept override {
        return g_.valid() && !ready_ && std::strncmp(e.name, kTensorName, sizeof(e.name)) == 0 &&
               e.dtype == ds41::pack::DTYPE_BF16 && e.ndim == 2u && e.shape[0] == g_.vocab && e.shape[1] == g_.cols &&
               e.data_nbytes == g_.table_bytes();
    }

    // Consecutive bytes of the tensor, in order. The content counts only once open() has succeeded, which the
    // engine calls after the loader has accepted the SHA-256 of the whole tensor.
    bool absorb(const ds41::pack::TensorEntry& e, uint64_t off, const uint8_t* src, size_t n) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!wants(e) || !src) return false;
        if (off == 0u && !allocate_locked()) return false;
        if (sums_.empty() || off != absorbed_ || n > g_.table_bytes() - off) return false;
        absorbed_ += n;
        const size_t rb = static_cast<size_t>(g_.row_bytes());
        size_t have = static_cast<size_t>(off % rb); // bytes of an unfinished row from the call before
        while (n > 0u) {
            const uint64_t row = (absorbed_ - n) / rb;
            const uint8_t* p = src;
            const size_t take = std::min(n, rb - have);
            if (take < rb) {
                std::memcpy(carry_.data() + have, src, take);
                p = carry_.data();
            }
            if (have + take == rb) {
                sums_[row] = row_checksum(p, rb);
                if (row < g_.hot_rows) std::memcpy(hot_.data() + row * rb, p, rb);
            }
            have = (have + take) % rb;
            src += take;
            n -= take;
        }
        return true;
    }

    // Starts serving. `e` is the tensor's entry in the pack at `path`.
    bool open(const std::string& path, const ds41::pack::TensorEntry& e, std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!wants(e) || absorbed_ != g_.table_bytes()) return fail(err_out, "the pack loader did not stream it completely");
        ds41::engram::ReaderOptions opts{};
        opts.slab_bytes = window_bytes() * kReadBatch;
        if (!reader_.open(path, opts)) return fail(err_out, "cannot open '" + path + "'");
        if (reader_.file_size() < e.data_offset + e.data_nbytes) {
            reader_.close();
            return fail(err_out, "'" + path + "' is shorter than its tensor table says");
        }
        src_.path   = path;
        src_.offset = e.data_offset;
        src_.nbytes = e.data_nbytes;
        std::memcpy(src_.sha256.data(), e.sha256, src_.sha256.size());
        carry_ = {};
        // Slot s holds row s. The lowest ids are the most frequent ones, so they are evicted last.
        const uint32_t n = g_.hot_rows;
        slot_of_.assign(g_.vocab, kNone);
        row_in_.resize(n);
        prev_.resize(n);
        next_.resize(n);
        for (uint32_t s = 0u; s < n; ++s) {
            slot_of_[s] = static_cast<uint16_t>(s);
            row_in_[s]  = static_cast<int32_t>(s);
            prev_[s]    = s == 0u ? kNone : static_cast<uint16_t>(s - 1u);
            next_[s]    = s + 1u == n ? kNone : static_cast<uint16_t>(s + 1u);
        }
        head_  = 0u;
        tail_  = static_cast<uint16_t>(n - 1u);
        ready_ = true;
        return true;
    }

    // ---- lookup ----
    // Writes the M rows of `token_ids`, M * row_bytes() bytes, to `dst_pinned`. On false the content of
    // `dst_pinned` is undefined and the cache is unchanged except for rows that did arrive intact.
    bool fetch_rows_bf16(const int32_t* token_ids, int M, uint16_t* dst_pinned, std::string* err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready_) return fail(err_out, "the row cache is not open");
        if (M == 0) return true;
        if (M < 0 || !token_ids || !dst_pinned) return fail(err_out, "invalid row request");
        for (int m = 0; m < M; ++m) {
            if (token_ids[m] < 0 || static_cast<uint32_t>(token_ids[m]) >= g_.vocab) {
                return fail(err_out, "token id " + std::to_string(token_ids[m]) + " is outside the vocabulary");
            }
        }
        const size_t rb = static_cast<size_t>(g_.row_bytes());
        auto* dst = reinterpret_cast<uint8_t*>(dst_pinned);
        pending_.clear();
        repeats_.clear();
        for (int m = 0; m < M; ++m) {
            const int32_t row = token_ids[m];
            const uint16_t s = slot_of_[row];
            if (s == kNone) {
                slot_of_[row] = static_cast<uint16_t>(kPending | pending_.size());
                pending_.push_back({row, m});
                if (pending_.size() == kReadBatch && !read_pending_locked(dst, err_out)) return false;
            } else if (s & kPending) {
                repeats_.push_back({pending_[s & ~kPending].m, m});
            } else {
                std::memcpy(dst + static_cast<size_t>(m) * rb, hot_.data() + static_cast<size_t>(s) * rb, rb);
                touch_locked(s);
            }
        }
        if (!pending_.empty() && !read_pending_locked(dst, err_out)) return false;
        stats_.rows += static_cast<uint64_t>(M);
        return true;
    }

    bool is_hot(int32_t row) const {
        std::lock_guard<std::mutex> lk(mu_);
        return ready_ && row >= 0 && static_cast<uint32_t>(row) < g_.vocab && slot_of_[row] != kNone;
    }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }
    // Host RAM of the cache: hot rows, checksums, tables and the read buffer.
    uint64_t host_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return hot_.size() + sums_.size() * sizeof(uint64_t) + slot_of_.size() * sizeof(uint16_t) +
               row_in_.size() * sizeof(int32_t) + (prev_.size() + next_.size()) * sizeof(uint16_t) + reader_.slab_bytes();
    }

private:
    struct Pending { int32_t row; int m; };
    struct Repeat  { int from; int to; };

    static constexpr uint16_t kNone      = 0xFFFFu;
    static constexpr uint16_t kPending   = 0x8000u; // | index into pending_: the row is part of the next read
    static constexpr size_t   kReadBatch = 256u;    // rows per NVMe batch, one ring of the reader

    // A row at any byte offset lies in this many bytes of whole 4 KiB pages.
    size_t window_bytes() const noexcept {
        constexpr size_t kPage = ds41::engram::kPageBytes;
        return (static_cast<size_t>(g_.row_bytes()) + 2u * kPage - 2u) / kPage * kPage;
    }

    static bool fail(std::string* err_out, const std::string& why) {
        if (err_out) *err_out = std::string(kTensorName) + " offload: " + why;
        return false;
    }

    bool allocate_locked() {
        absorbed_ = 0u;
        hot_.resize(static_cast<size_t>(g_.hot_bytes()));
        sums_.resize(g_.vocab);
        carry_.resize(static_cast<size_t>(g_.row_bytes()));
        pending_.reserve(kReadBatch);
        return true;
    }

    void unlink_locked(uint16_t s) noexcept {
        (prev_[s] == kNone ? head_ : next_[prev_[s]]) = next_[s];
        (next_[s] == kNone ? tail_ : prev_[next_[s]]) = prev_[s];
    }
    void touch_locked(uint16_t s) noexcept {
        if (s == head_) return;
        unlink_locked(s);
        prev_[s] = kNone;
        next_[s] = head_;
        prev_[head_] = s;
        head_ = s;
    }

    // Reads all pending rows, checks them, and only then hands them out and caches them.
    bool read_pending_locked(uint8_t* dst, std::string* err_out) {
        constexpr uint64_t kPage = ds41::engram::kPageBytes;
        const size_t rb  = static_cast<size_t>(g_.row_bytes());
        const size_t win = window_bytes();
        const auto lease = reader_.acquire_slab_lease();
        const auto give_up = [&](const std::string& why) {
            for (const auto& p : pending_) slot_of_[p.row] = kNone;
            pending_.clear();
            repeats_.clear();
            return fail(err_out, why);
        };
        std::array<ds41::engram::ReadRequest, kReadBatch> reqs;
        for (size_t k = 0; k < pending_.size(); ++k) {
            const uint64_t first = src_.offset + static_cast<uint64_t>(pending_[k].row) * rb;
            const uint64_t lo    = first / kPage * kPage;
            const uint64_t hi    = (first + rb + kPage - 1u) / kPage * kPage;
            void* buf = lease.slice(k * win, win);
            if (!buf) return give_up("the read buffer is gone");
            reqs[k] = {lo, buf, static_cast<uint32_t>(hi - lo)};
        }
        if (!reader_.read_batch(reqs.data(), static_cast<uint32_t>(pending_.size()))) {
            return give_up("cannot read " + std::to_string(pending_.size()) + " rows from '" + src_.path + "'");
        }
        const auto row_ptr = [&](size_t k) {
            const uint64_t first = src_.offset + static_cast<uint64_t>(pending_[k].row) * rb;
            return static_cast<const uint8_t*>(reqs[k].dst_buf) + (first - reqs[k].file_offset);
        };
        for (size_t k = 0; k < pending_.size(); ++k) {
            const int32_t row = pending_[k].row;
            if (row_checksum(row_ptr(k), rb) != sums_[static_cast<size_t>(row)]) {
                return give_up("row " + std::to_string(row) + " in '" + src_.path + "' changed since boot");
            }
        }
        for (size_t k = 0; k < pending_.size(); ++k) {
            const uint16_t s = tail_;
            slot_of_[row_in_[s]] = kNone;
            row_in_[s] = pending_[k].row;
            slot_of_[pending_[k].row] = s;
            std::memcpy(hot_.data() + static_cast<size_t>(s) * rb, row_ptr(k), rb);
            std::memcpy(dst + static_cast<size_t>(pending_[k].m) * rb, row_ptr(k), rb);
            touch_locked(s);
        }
        for (const auto& r : repeats_) {
            std::memcpy(dst + static_cast<size_t>(r.to) * rb, dst + static_cast<size_t>(r.from) * rb, rb);
        }
        stats_.nvme_rows += pending_.size();
        ++stats_.batches;
        pending_.clear();
        repeats_.clear();
        return true;
    }

    Geometry              g_{};
    mutable std::mutex    mu_;
    bool                  ready_    = false;
    uint64_t              absorbed_ = 0u;
    Source                src_{};
    std::vector<uint8_t>  hot_;     // [hot_rows][row_bytes]
    std::vector<uint64_t> sums_;    // [vocab]
    std::vector<uint8_t>  carry_;   // one row that crosses two absorb() calls
    std::vector<uint16_t> slot_of_; // [vocab] slot, kNone, or kPending | index
    std::vector<int32_t>  row_in_;  // [hot_rows]
    std::vector<uint16_t> prev_, next_; // LRU list, head_ is the most recent
    uint16_t              head_ = kNone;
    uint16_t              tail_ = kNone;
    std::vector<Pending>  pending_;
    std::vector<Repeat>   repeats_;
    ds41::engram::RawUringEngramReader reader_;
    Stats                 stats_{};
};

} // namespace ds41::embed_offload
