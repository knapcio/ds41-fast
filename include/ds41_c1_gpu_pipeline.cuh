#pragma once

#include "ds41_dspark_fast_body.cuh"
#include "ds41_kv_layout.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_sampler.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace ds41::c1_pipe {

// One canonical P17F projection tile. Longer paths use the ordinary verifier.
constexpr int kTile = 8;
constexpr int kMaxForks = c1::TreeBudget::max_forks;
constexpr int kMaxRows = kTile + kMaxForks + ytree_p28a::kMaxContSteps;
constexpr int kMaxDraft = 8;
using Slab = dspark_p17f::DsparkCoalescedMetaSlab;
using Top8 = gumbel_top8::DsparkTop8Out;

// CMD_FORWARD bits 0..11 are already assigned. Rank zero alone selects
// this path. Never make a collective conditional on a local graph-cache hit.
constexpr uint32_t kCommandMask = 0xffu << 12;
inline bool enabled() {
    // Opt-in. With the pipeline a queued K5 draft blocks the K5->K7 promotion
    // after a fully accepted step, and each step pays its extra kernels.
    const char* opt = std::getenv("DS41_C1_GPU_PIPELINE");
    return opt && std::strcmp(opt, "1") == 0;
}
inline bool allow_dyn_k() {
    const char* opt = std::getenv("DS41_C1_PIPE_ALLOW_DYNK");
    return opt && std::strcmp(opt, "1") == 0;
}
inline bool bypass_hfd(bool pipeline, int batch, bool save_logits, bool top8) {
    return pipeline && batch == 1 && !save_logits && top8;
}
inline uint32_t flags(int depth, int remaining) {
    if (!enabled() || depth < 1 || depth > kMaxDraft || remaining <= 0) return 0;
    // A ninth token distinguishes a nonterminal full tile from max_tokens.
    return (uint32_t(depth) << 12) | (uint32_t(std::min(remaining, kTile + 1)) << 16);
}

struct Plan {
    int32_t slot, base, remaining, draft_k, valid_window;
    int32_t primary, rows, input[kMaxRows], top_k;
    int32_t forks, span;
    int32_t depth[kMaxForks], fork_slot[kMaxForks], fork_row[kMaxForks], fork_len[kMaxForks];
    uint64_t seed;
    float temperature, top_p;

    // Rows are root, primary drafts, then consecutive runs by fork slot.
    // The target input is authoritative, including any host WPR substitutions.
    bool build(uint32_t cmd, const int32_t* slots, const int32_t* tokens,
               const int32_t* pos, int m, int valid, const SampleParams& sp) {
        draft_k = (cmd >> 12) & 15;
        remaining = (cmd >> 16) & 15;
        if (draft_k < 1 || draft_k > kMaxDraft || remaining < 1 || remaining > kTile + 1 || m < 2 ||
            m > kMaxRows || valid < 1 || valid > kSwaWindow || !slots || !tokens || !pos)
            return false;
        slot = slots[0];
        base = pos[0];
        if (slot < 0 || base < valid || base > kMaxCtx - kTile - kMaxDraft) return false;
        valid_window = valid;
        rows = m;
        primary = forks = span = 0;
        seed = sp.seed;
        temperature = sp.temperature;
        top_p = sp.top_p;
        top_k = sp.top_k;
        for (int i = 0; i < m; ++i) {
            if (slots[i] < 0 || slots[i] >= kMaxSlots) return false;
            input[i] = tokens[i];
            if (slots[i] == slot) {
                if (primary != i || i >= kTile || pos[i] != base + i) return false;
                span = ++primary;
            } else if (forks && slots[i] == slots[i-1]) {
                if (forks != 1 || fork_len[0] >= ytree_p28a::kMaxForkLen ||
                    pos[i] != pos[i-1] + 1 || pos[i] >= base + kTile) return false;
                ++fork_len[0];
                span = std::max(span, pos[i] - base + 1);
            } else {
                if (forks >= kMaxForks || pos[i] <= base || pos[i] >= base + primary) return false;
                for (int f = 0; f < forks; ++f)
                    if (slots[i] == fork_slot[f]) return false;
                depth[forks] = pos[i] - base - 1;
                fork_slot[forks] = slots[i];
                fork_row[forks] = i;
                fork_len[forks++] = 1;
            }
        }
        return primary >= 2;
    }
};

#ifdef __CUDACC__
#define DS41_C1_HD __host__ __device__
#else
#define DS41_C1_HD
#endif

struct Packet {
    // Preserve untrimmed acceptance for proposal calibration and copy metrics.
    int32_t accepted_primary, hit, count, emitted, reason, kv_len;
    int32_t tokens[kTile], tap_rows[kTile];
    int32_t winners[kMaxRows]; // stale rows are needed for wrong-path reuse
    double scores[kMaxRows];

    DS41_C1_HD int committed_rows() const {
        return emitted > accepted_primary + 1 ? emitted - accepted_primary - 1 : 0;
    }
    DS41_C1_HD int committed_fork() const { return committed_rows() ? hit : -1; }
};

// The distributed target has already sampled with the canonical Philox
// coordinate. No floating point comparison, RNG replay or resampling here.
template<class Winner>
DS41_C1_HD inline Packet verify(const Plan& p, const Winner* w) {
    Packet r{};
    r.hit = -1;
    for (int i = 0; i < p.rows; ++i) {
        r.winners[i] = w[i].token_id;
        r.scores[i] = w[i].score;
    }
    int a = 0;
    while (a + 1 < p.primary && r.winners[a] == p.input[a+1]) ++a;
    r.accepted_primary = a;
    r.count = a + 1;
    for (int i = 0; i <= a; ++i) {
        r.tokens[i] = r.winners[i];
        r.tap_rows[i] = i;
    }
    for (int f = 0; f < p.forks; ++f) {
        const int first = p.fork_row[f];
        if (p.depth[f] != a || p.input[first] != r.tokens[a]) continue;
        r.hit = f;
        for (int i = first; i < first + p.fork_len[f]; ++i) {
            if (p.input[i] != r.tokens[r.count-1]) break;
            r.tap_rows[r.count] = i;
            r.tokens[r.count++] = r.winners[i];
        }
        break;
    }
    while (r.emitted < r.count && !r.reason) {
        const int tok = r.tokens[r.emitted++];
        r.reason = tok == kEosTokenId ? 1 : (r.emitted >= p.remaining ? 2 : 0);
    }
    r.kv_len = p.base + r.emitted;
    return r;
}

// The last emitted token is the *input* to the next draft. Its KV is
// uncomputed. The last committed tap is the row that predicted this token.
DS41_C1_HD inline void seed(const Plan& p, const Packet& r, int blk, int noise, Slab& s,
                            bool protect = false) {
    const int token = r.tokens[r.emitted-1];
    const int valid = p.valid_window + r.emitted;
    s.slot_ids[0] = p.slot;
    s.win_count[0] = predraft_p27d::pack_dspark_window(valid < kSwaWindow ? valid : kSwaWindow, blk, 0, protect);
    s.win_start[0] = (valid >= kSwaWindow || valid == r.kv_len)
        ? 0 : (r.kv_len - valid) & (kSwaWindow - 1);
    s.prev_toks[0] = s.dedup_ids[0] = token;
    s.dedup_ids[1] = noise;
    s.seeds[0] = p.seed;
    s.spos[0] = r.kv_len;
    s.temps[0] = p.temperature;
    s.top_ps[0] = p.top_p;
    for (int i = 0; i < blk; ++i) {
        s.draft_ids[i] = i ? noise : token;
        s.draft_pos[i] = r.kv_len + i;
    }
    for (int i = 0; i < kTile; ++i) {
        s.commit_rows[i] = i < r.emitted ? r.tap_rows[i] : 0;
        s.commit_slots[i] = i < r.emitted ? p.slot : -1;
        s.commit_pos[i] = i < r.emitted ? p.base + i : 0;
    }
}
// Keep the P17F graph ABI. The graph reads the slab at offset zero, while
// rollback and publication use the device packet without reading mapped RAM.
struct Device {
    Slab slab;
    Packet packet;
    int fault;
    dspark_p17f::DraftPublication publication;
};
static_assert(offsetof(Device, slab) == 0);

// One CTA per (row, layer), carry source, or compressed source. All page
// ownership stays with the host, which reserves the longest possible path.
template<class T>
struct KvView {
    T *ring, *snapshot;
    int layers;
    float *ckv, *score, *even_ckv, *even_score;
    int32_t *carry_pos, *even_pos;
    int32_t* pages;
    int stride;
    T *mla, *index;
    uint8_t* fp4;
    longctx::PackedIndexPage* packed;

    DS41_C1_HD bool apply(const Plan& p, const Packet& r, int block, int tid) const {
        const int fork = r.committed_fork();
        const int sibling = fork < 0 ? -1 : p.fork_slot[fork];
        const int row = block / layers;
        const int prefix = r.emitted - r.committed_rows();
        if (row < p.span) {
            if (row < prefix) return true;
            const bool replace = row < r.emitted;
            // Only primary rows overwrote the original ring.
            if (!replace && row >= p.primary) return true;
            const int layer = block % layers;
            const int lane = (p.base + row) & (kSwaWindow - 1);
            const int dst = p.slot * layers + layer;
            const T* src = replace
                ? ring + (size_t(sibling * layers + layer) * kSwaWindow + lane) * kHeadDim
                : snapshot + (size_t(dst) * kv_layout::kMaxSpecSnapRing + row) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += 256)
                ring[(size_t(dst) * kSwaWindow + lane) * kHeadDim + d] = src[d];
            return true;
        }
        const int source = block - p.span * layers;
        if (source < 3) {
            if (sibling < 0 && r.emitted == p.primary) return true;
            const int dst = p.slot * 3 + source;
            // Match truncate(prefix) followed by finish_fork, including
            // inactive carry bytes when the winning path ends on a pair.
            const bool use_fork = sibling >= 0 && (r.kv_len & 1);
            const int start = p.base + prefix;
            const int len = use_fork ? r.kv_len : start;
            if (!(len & 1)) {
                if (!tid) carry_pos[dst] = -1;
                return true;
            }
            const bool live = use_fork && r.committed_rows() == p.fork_len[fork];
            int from = use_fork ? sibling * 3 + source : dst;
            if (live) {
                if (carry_pos[from] != len - 1) return false;
            } else {
                // Partial fork acceptance needs the recorded even row on
                // the fork slot, relative to its own snapshot base.
                const int base = use_fork ? start : p.base;
                from = from * kv_layout::kMaxSpecEvenSlots + ((len - 1 - base) >> 1);
                if (even_pos[from] != len - 1) return false;
            }
            for (int d = tid; d < kHeadDim; d += 256) {
                ckv[dst*kHeadDim+d] = (live ? ckv : even_ckv)[from*kHeadDim+d];
                score[dst*kHeadDim+d] = (live ? score : even_score)[from*kHeadDim+d];
            }
            if (!tid) carry_pos[dst] = (r.kv_len & 1) ? r.kv_len - 1 : -1;
            return true;
        }
        if (sibling < 0) return true;
        const int src = source - 3;
        static_assert(kNumKvSources == 4 && kKvCompressRatios[0] == 2 &&
                      kKvCompressRatios[1] == 2 && kKvCompressRatios[2] == 2 && kKvCompressRatios[3] == 1);
        const int ratio = src == 3 ? 1 : 2;
        for (int entry = (p.base + prefix) / ratio; entry < r.kv_len / ratio; ++entry) {
            const int page = entry / kv_layout::kKvPageTokens;
            if (page >= stride) return false;
            const int a = pages[(sibling*kNumKvSources+src)*stride+page];
            const int b = pages[(p.slot*kNumKvSources+src)*stride+page];
            if (a < 0 || b < 0 || a == b) return false;
            kv_layout::kv_copy_entry(mla, fp4, index, packed, b, a,
                                     entry % kv_layout::kKvPageTokens, tid);
        }
        return true;
    }
};
#undef DS41_C1_HD

// Each proposal becomes immutable at its depth marker. The separate drafted
// fence also covers graph epilogues and is required before reusing scratch.
struct alignas(64) Slot {
    Packet packet;
    int fault;
    alignas(64) uint64_t verified;
    alignas(64) Top8 proposals[kMaxDraft + ytree_p28a::kMaxContSteps];
    alignas(64) uint64_t drafted_steps;
    alignas(64) uint64_t drafted;

    int published_depth(uint64_t seq) const {
        const uint64_t word = __atomic_load_n(&drafted_steps, __ATOMIC_ACQUIRE);
        return (word >> 4) == seq ? int(word & 15) : 0;
    }
};
static_assert(kMaxDraft < 16 && kMaxDraft <= engram_dpf::kMaxDraftDepth);

// Only the L1 prefetch thread writes this mailbox. L14 consumes its released
// prefix. Snapshot the slot and sequence, never the mutable State::current().
struct DraftStream {
    const Slot* slot;
    uint64_t sequence;
    engram_dpf::DsparkStreamMailbox* mailbox;

    void pump() const {
        const int count = slot->published_depth(sequence);
        if (!count || count > kMaxDraft || count > mailbox->K) return;
        for (int j = int(mailbox->load_published_acquire()); j < count; ++j) {
            const auto& o = slot->proposals[j];
            mailbox->tokens[j] = o.primary_id;
            mailbox->alt_tokens[j] = o.fork_alt_id;
            mailbox->alt2_tokens[j] = o.fork2_alt_id;
            __atomic_store_n(&mailbox->published_steps, uint32_t(j + 1), __ATOMIC_RELEASE);
        }
    }
};

// The host has not finished fork promotion yet. Use the actual committed
// input row for each of the last three positions, including a winning sibling.
inline int32_t history_token(const Plan& p, const Packet& r, int pos, int32_t prior) {
    return pos >= p.base && pos < r.kv_len ? p.input[r.tap_rows[pos - p.base]] : prior;
}

struct State {
    uint32_t command;
    double gcouple;
    uint64_t sequence, epoch;
    Plan plan;
    int eligible_k;
    bool queueing, verified, awaiting_commit, reusable, reused, prefetch_started;
    Slot ring[2];

    Slot& current() { return ring[sequence & 1]; }
    void discard() { reusable = awaiting_commit = verified = false; }

    // Rank zero consumes the result locally. Workers may only learn of
    // the commit in the inline truncate trailer of the following command.
    bool begin_forward() {
        const bool queued = reused || reusable;
        command = 0;
        reused = prefetch_started = false;
        discard();
        return queued;
    }

    void begin_fresh_draft(int eligible) {
        discard();
        reused = false;
        eligible_k = eligible;
    }

    bool matches_commit(const int32_t* slots, const int32_t* rows, const int32_t* pos, int n) {
        const auto& r = current().packet;
        if (!awaiting_commit || n != r.emitted) return false;
        for (int i = 0; i < n; ++i)
            if (slots[i] != plan.slot || rows[i] != r.tap_rows[i] || pos[i] != plan.base + i)
                return false;
        return true;
    }

    bool matches_draft(int slot, int token, int anchor, int k, uint64_t generation,
                       const SampleParams& sp, double coupling, int window) {
        const auto& r = current().packet;
        return reusable && epoch == generation && slot == plan.slot && k == plan.draft_k &&
            anchor == r.kv_len - 1 && token == r.tokens[r.emitted-1] &&
            sp.seed == plan.seed && sp.temperature == plan.temperature &&
            sp.top_p == plan.top_p && sp.top_k == plan.top_k && coupling == gcouple &&
            window == std::min(kSwaWindow, plan.valid_window + r.emitted);
    }
};

inline void arm(State* s, uint32_t cmd, double gcouple) {
    if (!s) return;
    s->command = cmd & kCommandMask;
    if (s->command) s->gcouple = gcouple;
}

#ifdef __CUDACC__
template<class Winner>
__global__ void verify_and_seed(Plan p, const Winner* winners, int blk, int noise,
                                bool protect, Device* dev) {
    static_assert(sizeof(Winner) == 16 && offsetof(Winner, token_id) == 8);
    if (blockIdx.x || threadIdx.x) return;
    const Packet r = verify(p, winners);
    seed(p, r, blk, noise, dev->slab, protect);
    dev->packet = r;
    dev->fault = 0;
}

template<class T>
__global__ void rollback(Plan p, Device* dev, KvView<T> kv) {
    if (!kv.apply(p, dev->packet, blockIdx.x, threadIdx.x) && threadIdx.x == 0)
        atomicExch(&dev->fault, 1);
}

template<int = 0>
__global__ void publish_verified(Device* dev, Slot* out, uint64_t seq) {
    if (blockIdx.x || threadIdx.x) return;
    dev->publication = {out->proposals, &out->drafted_steps, seq};
    out->packet = dev->packet;
    out->fault = dev->fault;
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&out->verified), "l"(seq) : "memory");
}

template<int = 0>
__global__ void publish_draft(const Top8* src, int start, int total, Slot* out, uint64_t seq) {
    if (blockIdx.x || threadIdx.x) return;
    for (int i = start; i < total; ++i) out->proposals[i] = src[i];
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&out->drafted), "l"(seq) : "memory");
}

inline cudaError_t poll(const uint64_t& word, uint64_t seq, cudaStream_t stream) {
    unsigned spins = 0;
    while (__atomic_load_n(&word, __ATOMIC_ACQUIRE) != seq) {
        if ((++spins & 1023u) != 0) continue;
        const auto status = cudaStreamQuery(stream);
        if (status != cudaErrorNotReady) {
            if (status != cudaSuccess) return status;
            return __atomic_load_n(&word, __ATOMIC_ACQUIRE) == seq ? cudaSuccess : cudaErrorUnknown;
        }
        std::this_thread::yield();
    }
    return cudaSuccess;
}
#endif
} // namespace ds41::c1_pipe
