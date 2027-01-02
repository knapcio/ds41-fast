#pragma once

#include "ds41_config.h"
#include "ds41_c1_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#define DS41_KV_INLINE __host__ __device__ __forceinline__
#else
#define DS41_KV_INLINE inline
#endif

namespace ds41::longctx {

// Exact SoA 68-byte/key packed index page (64 keys = 4,352 bytes, 3.76x smaller than 16,384B BF16 page!)
// Layout allows 256 threads to load an ENTIRE 64-key page in ONE coalesced uint4 + ONE uint8_t per thread!
struct alignas(128) PackedIndexPage {
    uint8_t values[64][64]; // [key 0..63][byte 0..63]: 2x FP4 E2M1 nibbles/byte (low=even d, high=odd d)
    uint8_t scales[64][4];  // [key 0..63][blk 0..3]:   UE8M0 block-32 scale
};
static_assert(sizeof(PackedIndexPage) == 4352, "PackedIndexPage must be 4,352 bytes (exact 68B * 64)");
static_assert(sizeof(PackedIndexPage) == 64 * kIndexKeyBytes);

DS41_KV_INLINE uint8_t lctx_ue8m0_from_amax_fp4(float amax) {
    const float min_val = 6.0f * 0x1p-126f;
    float raw = fmaxf(amax, min_val) * (1.0f / 6.0f);
#if defined(__CUDA_ARCH__)
    uint32_t bits = __float_as_uint(raw);
#else
    uint32_t bits;
    std::memcpy(&bits, &raw, sizeof(bits));
#endif
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

DS41_KV_INLINE uint8_t lctx_encode_fp4_e2m1_nibble(float scaled) {
    float s = fmaxf(-6.0f, fminf(6.0f, scaled));
    uint8_t sign = (s < 0.0f) ? 8u : 0u;
    float mag = fabsf(s);
    uint8_t code;
    if (mag <= 0.25f)      code = 0u; // 0.0
    else if (mag < 0.75f)  code = 1u; // 0.5
    else if (mag <= 1.25f) code = 2u; // 1.0
    else if (mag < 1.75f)  code = 3u; // 1.5
    else if (mag <= 2.5f)  code = 4u; // 2.0
    else if (mag < 3.5f)   code = 5u; // 3.0
    else if (mag <= 5.0f)  code = 6u; // 4.0
    else                   code = 7u; // 6.0
    return static_cast<uint8_t>(sign | code);
}

DS41_KV_INLINE float lctx_decode_fp4_e2m1_nibble(uint8_t nib) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
}

} // namespace ds41::longctx

namespace ds41::kv_layout {

inline constexpr int   kMaxForkBranches        = c1::TreeBudget::max_forks;
inline constexpr int   kKvPageTokens           = 64;
inline constexpr int   kMaxSpecK               = 8;    // Max draft tokens K per decode step (DS41_SPEC_K in 1..8)
inline constexpr int   kMaxCopyK               = 15;   // The same for a copy, which needs no drafter (DS41_EDIT_COPY)
inline constexpr int   kMaxForkBranchLen       = kMaxCopyK; // Max rows on fork branch 0 (<= 2*kMaxSpecEvenSlots - 1)
inline constexpr int   kMaxSpecSnapRing        = kMaxCopyK + 1; // ring slots snapshotted per slot before verify
inline constexpr int   kMaxSpecEvenSlots       = (kMaxCopyK + 1) / 2; // even positions recorded per verify pass
static_assert(kMaxCopyK % 2 == 1 && kMaxCopyK >= kMaxSpecK);
static_assert(kMaxForkBranchLen <= 2 * kMaxSpecEvenSlots - 1);

DS41_KV_INLINE void store_index_lane(longctx::PackedIndexPage& page, int row, int d,
                                     uint32_t nib, uint32_t odd, uint8_t sc) {
    if ((d & 1) == 0) page.values[row][d >> 1] = static_cast<uint8_t>(nib | (odd << 4));
    if ((d & 31) == 0) page.scales[row][d >> 5] = sc;
}

DS41_KV_INLINE float unpack_fp4(const uint8_t* values, int d, float scale) {
    const uint8_t nib = (values[d >> 1] >> ((d & 1) * 4)) & 15u;
    return longctx::lctx_decode_fp4_e2m1_nibble(nib) * scale;
}

// Which bytes a chunk of unsharded rows writes to the compressed KV pools. The writers store equal values in different
// bytes, see run_kv_source_write_impl.
struct KvWriteForm {
    bool eight_rows;    // rt_prefill_csa2_write_compressed_pool_opt_kernel if the rows are one run of one slot, else row by row
    bool keep_neg_zero; // row by row: the bytes of a sharded chunk
    bool rescale_index; // row by row: the bytes of the kernel for eight rows
};
// One node has no sharded chunks. It always writes the bytes of the kernel for eight rows: they depend on the values
// alone, so equal states have equal bytes however the rows were cut into chunks and decode steps. That matters beyond a
// hash of the pool: the 4-bit matrix instruction can round two forms of one key differently.
constexpr KvWriteForm kv_write_form(int world, int rows, bool prefill_class, bool active_fork) noexcept {
    const bool one_node = world == 1;
    const bool as_sharded_chunk = prefill_class && !one_node;
    // The copy to active forks runs after the kernel for single rows only.
    const bool row_by_row = as_sharded_chunk || (prefill_class && active_fork);
    return {rows >= 129 && !row_by_row, as_sharded_chunk, one_node};
}

// Spread of the four block scales of an index key or query (PackedIndexPage, PackedIndexQuery) in powers of two, without
// blocks of zeros. Taken from the largest value of each block, so that it is the same for every form of the key.
template<class Rows>
inline int index_scale_spread(const Rows& page, int row) noexcept {
    int low = 512, high = -512;
    for (int b = 0; b < 4; ++b) {
        int top = 0; // code of the largest value: 0.5, 1, 1.5, 2, 3, 4, 6
        for (int i = 0; i < 16; ++i) {
            const int v = page.values[row][b * 16 + i];
            top = (v & 7) > top ? v & 7 : top;
            top = (v >> 4 & 7) > top ? v >> 4 & 7 : top;
        }
        if (top == 0) continue;
        const int e = page.scales[row][b] + (top >> 1);
        low = e < low ? e : low;
        high = e > high ? e : high;
    }
    return high > low ? high - low : 0;
}

inline bool kv_packed_only_from_env() noexcept {
    const char* value = std::getenv("DS41_KV_PACKED_ONLY");
    return !value || std::strcmp(value, "0") != 0;
}

constexpr int kv_pages_for_entries(size_t entries) noexcept {
    const size_t pages = entries / kKvPageTokens + (entries % kKvPageTokens != 0);
    return pages <= INT32_MAX ? static_cast<int>(pages) : -1;
}

// The largest physical ID is ((pages - 1) << 6) | 63. Test the count
// without forming a signed shift or multiplying arbitrary caller input.
constexpr bool kv_physical_rows_fit(uint64_t pages) noexcept {
    return pages > 0 && pages <= (uint64_t{INT32_MAX} + 1) / kKvPageTokens;
}

constexpr bool kv_valid_capacity(uint64_t slots, uint64_t tokens, uint64_t max_len) noexcept {
    if (!slots || slots > kMaxSlots || !tokens || tokens > INT32_MAX ||
        !max_len || max_len > kMaxCtx || sizeof(size_t) < 8) return false;
    // Bounds above make the products safe before any narrowing to runtime int.
    const uint64_t sources = slots * kNumKvSources;
    const uint64_t pages = kv_pages_for_entries((5 * tokens + 1) / 2) + sources;
    return kv_physical_rows_fit(pages) && sources * kv_pages_for_entries(max_len) <= INT32_MAX;
}

// A fork can share only complete committed pages. The partially filled
// page, if any, belongs to the writable tail.
struct KvForkPages {
    int shared, needed;
    bool copy_tail;
};

constexpr KvForkPages kv_fork_pages(int base, int end, int ratio, int available) noexcept {
    const int full = (base / ratio) / kKvPageTokens;
    const int shared = available < full ? available : full;
    const int pages = kv_pages_for_entries(end / ratio);
    return {shared, pages < shared ? shared : pages,
            (base / ratio) % kKvPageTokens != 0 && shared < available && shared < pages};
}

// The page table of a fork: `plan.shared` pages of the source, then own ones from `pop`. `shared` is set first. If `pop` has
// no page left, kv_release_fork_table() then gives back the own ones and leaves those of the source alone.
template<class Pop>
bool kv_build_fork_table(std::vector<int32_t>& dst, const std::vector<int32_t>& src, const KvForkPages& plan, int& shared, Pop pop) {
    shared = plan.shared;
    dst.clear();
    for (int p = 0; p < plan.shared; ++p) dst.push_back(src[static_cast<size_t>(p)]);
    for (int p = plan.shared; p < plan.needed; ++p) {
        const int32_t page = pop();
        if (page < 0) return false;
        dst.push_back(page);
    }
    return true;
}

template<class Push>
void kv_release_fork_table(std::vector<int32_t>& table, int shared, Push push) {
    for (int p = static_cast<int>(table.size()) - 1; p >= shared; --p) {
        if (table[static_cast<size_t>(p)] >= 0) push(table[static_cast<size_t>(p)]);
    }
    table.clear();
}

// Rollback never rewrites the surviving partial page. The next append
// replaces its rejected rows, and only whole pages return to the free list.
inline void kv_release_tail(std::vector<int32_t>& table, std::vector<int32_t>& free_pages,
                            int keep_pages) {
    while (static_cast<int>(table.size()) > keep_pages) {
        if (table.back() >= 0) free_pages.push_back(table.back());
        table.pop_back();
    }
}

// All live slot lengths, including parked prefixes. Extra page references are
// shared entries, not extra data. As in kv_pool_layout, 5 entries represent
// 2 tokens across the four sources. No page walk or GPU synchronization.
template <class Pool>
inline uint32_t resident_tokens(const Pool& pool) noexcept {
    int64_t tokens = 0, refs = 0;
    for (int slot = 0; slot < pool.max_slots(); ++slot) {
        tokens += pool.slot_seq_len(slot);
        for (int src = 0; src < kNumKvSources; ++src)
            refs += static_cast<int64_t>(pool.slot_page_table(slot, src).size());
    }
    const int64_t shared = std::max<int64_t>(0, refs - pool.used_pages());
    tokens -= shared * kKvPageTokens * 2 / 5;
    return static_cast<uint32_t>(std::clamp<int64_t>(tokens, 0, pool.kv_pool_tokens()));
}

// Device allocations only. Host page tables and the pinned SWA source mirror
// are outside Ds41KvPool::allocated_bytes().
struct KvPoolLayout {
    int pages, pages_per_slot;
    size_t win, comp, comp_fp4, idx, idx_packed, tables;
    size_t carry, carry_pos, snap_win, slot_int, spec_even, spec_even_pos;

    constexpr size_t bytes() const noexcept {
        return win + comp + comp_fp4 + idx + idx_packed + tables +
               4 * carry + 2 * carry_pos + snap_win + 2 * slot_int +
               2 * spec_even + spec_even_pos;
    }
};

constexpr KvPoolLayout kv_pool_layout(size_t slots, size_t tokens, size_t layers,
                                      size_t max_len, bool packed_only) noexcept {
    const int pages = kv_pages_for_entries((5 * tokens + 1) / 2) +
                      static_cast<int>(slots * kNumKvSources);
    const int per_slot = kv_pages_for_entries(max_len);
    const size_t entries = static_cast<size_t>(pages) * kKvPageTokens;
    const size_t carry = slots * 3 * kHeadDim * sizeof(float);
    const size_t pos = slots * 3 * sizeof(int32_t);
    const size_t row = slots * layers * kHeadDim * sizeof(uint16_t);
    return {pages, per_slot, row * kSwaWindow,
            packed_only ? 0 : entries * kHeadDim * sizeof(uint16_t),
            entries * kKvEntryBytes,
            packed_only ? 0 : entries * kIndexHeadDim * sizeof(uint16_t),
            static_cast<size_t>(pages) * sizeof(longctx::PackedIndexPage),
            slots * kNumKvSources * per_slot * sizeof(int32_t),
            carry, pos, row * kMaxSpecSnapRing, slots * sizeof(int32_t),
            carry * kMaxSpecEvenSlots, pos * kMaxSpecEvenSlots};
}

// Check effective (default-resolved) config before int conversion and CUDA
// allocation. At most 2^31 physical entries, 128 slots, 40 layers and 1M
// context keep even the sum of all BF16 shadow allocations below 2^43 bytes.
[[nodiscard]] constexpr bool kv_pool_layout_checked(
    uint64_t slots, uint64_t tokens, uint64_t layers, uint64_t max_len,
    bool packed_only, KvPoolLayout& out) noexcept {
    out = {};
    if (!kv_valid_capacity(slots, tokens, max_len) || !layers || layers > kNumLayers)
        return false;
    out = kv_pool_layout(slots, tokens, layers, max_len, packed_only);
    return true;
}

// Copy one writable tail page. Never form offsets into a missing shadow.
template<class Bf16, class Copy>
bool kv_copy_page(Bf16* mla, uint8_t* fp4, Bf16* idx, longctx::PackedIndexPage* packed,
                  size_t dst, size_t src, Copy copy) {
    auto transfer = [&](auto* pool, size_t count) {
        return copy(pool + dst * count, pool + src * count, count * sizeof(*pool));
    };
    return (!mla || transfer(mla, kKvPageTokens * kHeadDim)) &&
           (!idx || transfer(idx, kKvPageTokens * kIndexHeadDim)) &&
           transfer(fp4, kKvPageTokens * kKvEntryBytes) && transfer(packed, 1);
}

// One 256-thread CTA synchronizes a single emitted row of a speculative fork.
template<class Bf16>
DS41_KV_INLINE void kv_copy_entry(Bf16* mla, uint8_t* fp4, Bf16* idx,
                                  longctx::PackedIndexPage* packed,
                                  size_t dst, size_t src, int off, int tid) {
    const size_t d = dst * kKvPageTokens + off;
    const size_t s = src * kKvPageTokens + off;
    if (mla) {
        for (int i = tid; i < kHeadDim; i += 256)
            mla[d * kHeadDim + i] = mla[s * kHeadDim + i];
    }
    if (idx && tid < kIndexHeadDim)
        idx[d * kIndexHeadDim + tid] = idx[s * kIndexHeadDim + tid];
    for (int i = tid; i < kKvEntryBytes; i += 256)
        fp4[d * kKvEntryBytes + i] = fp4[s * kKvEntryBytes + i];
    if (tid < 64) packed[dst].values[off][tid] = packed[src].values[off][tid];
    if (tid < 4) packed[dst].scales[off][tid] = packed[src].scales[off][tid];
}

} // namespace ds41::kv_layout

#undef DS41_KV_INLINE
