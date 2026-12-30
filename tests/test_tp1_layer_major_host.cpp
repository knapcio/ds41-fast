// ============================================================================
// tests/test_tp1_layer_major_host.cpp: layer-major prefill of one offloading rank (DS41_TP1_LAYER_MAJOR) and of two
// (DS41_TP2_LAYER_MAJOR)
//   1. Switches, grouping of a prompt, and the slots that the frames borrow
//   2. Lending resident slots: the directory, the cache and the running NVMe proxy
//   3. The runtime code itself, src/runtime/28c_tp1_layer_major.cuh with its kernel launches rewritten to calls,
//      over a small model: every bit of the KV state and the output equals the run chunk by chunk
//   4. Fallbacks and failures
//   5. The same with two ranks, one thread each: a rank computes the attention of its rows alone, the experts of all
//      rows with its half, and the ranks agree on every group
//
// The stand-in runtime below keeps what can go wrong here. Its stream runs nothing before a synchronize, so a host
// buffer that dies too early or a missing wait changes the result. Every per-chunk buffer that the layers share is
// really shared. Resident slots are mapped without access while they are not lent, so a late kernel or a stale
// pointer crashes the test. Routed experts are added in FP32, in the order of the real wave plan.
// The model itself is made of hashes: it proves order and buffers, not the kernels, which this path does not change.
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp1_layer_major.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_pack.h"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_sampler.hpp"
#include "tp2_sim_pool.hpp"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

using namespace tp2_sim;
namespace lm = ds41::tp1_lm;

// ---------------------------------------------------------------------------------------------------------------------
// CUDA stand-in: a stream is a queue that runs when the host waits for it.

struct __nv_bfloat16 { uint16_t bits; };
struct dim3 { int x, y; dim3(int a, int b = 1) : x(a), y(b) {} };
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToDevice };

struct Stream {
    std::deque<std::function<void()>> work;
    bool broken = false;
};
using cudaStream_t = Stream*;

template <class F>
static void enqueue(cudaStream_t s, F&& f) { s->work.emplace_back(std::forward<F>(f)); }

static cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    if (s->broken) return 1;
    while (!s->work.empty()) {
        const auto f = std::move(s->work.front());
        s->work.pop_front();
        f();
    }
    return cudaSuccess;
}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t s) {
    enqueue(s, [=] { std::memcpy(dst, src, n); });
    return cudaSuccess;
}
static cudaError_t cudaStreamWaitEvent(cudaStream_t, const void*, unsigned) { return cudaSuccess; }
static cudaError_t cudaGetLastError() { return cudaSuccess; }

// Anonymous pages: only what the model touches takes memory.
template <class T>
static T* pages(size_t n) {
    void* p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(p != MAP_FAILED);
    return static_cast<T*>(p);
}

// ---------------------------------------------------------------------------------------------------------------------
// The model

namespace {

constexpr int kChunk = 2688; // more than the decoder tail, and quick
constexpr int kTotalMax = 40000;
constexpr int kPromptSlot = 3; // not 0, which is what fresh memory holds
constexpr int H = ds41::kHiddenSize;
constexpr std::array<int, 12> kCols{0, 1, 31, 32, 63, 1023, 1024, 2559, 2560, 4095, 5088, 5119};

uint32_t mix(uint32_t a, uint32_t b) {
    uint32_t h = (a ^ (b * 0x9E3779B1u)) * 0x85EBCA77u;
    h ^= h >> 13;
    h *= 0xC2B2AE3Du;
    return h ^ (h >> 16);
}
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// A finite float of either sign over 2^-12..2^3, so that a sum depends on its order.
float real(uint32_t h) {
    const float m = 1.0f + static_cast<float>(h & 0x7FFFFFu) / 8388608.0f;
    return std::ldexp((h >> 31) ? -m : m, static_cast<int>((h >> 23) & 15u) - 12);
}
// The rows that carry state. The routed experts of every row still go through the CSR.
bool probed(int row, int rows) { return row < 2 || row % 96 == 0 || row >= rows - 2; }
template <class F>
void each_probe(int rows, F f) {
    for (int r = 0; r < rows; ++r) if (probed(r, rows)) f(r);
}

// Two ranks that wait for each other. Each one sees the pointer of the other until both are done with it.
class Link {
public:
    template <class F>
    void exchange(int rank, uint64_t what, const void* mine, F&& use) {
        meet([&] { ptr_[rank] = mine, what_[rank] = what; });
        CHECK(what_[0] == what_[1]); // the ranks run the same collective
        use(ptr_[1 - rank]);
        meet([] {});
    }
    template <class T>
    void allgather(int rank, uint64_t what, T* all, size_t stride) {
        const std::vector<T> own(all + size_t(rank) * stride, all + size_t(rank + 1) * stride);
        exchange(rank, what, own.data(), [&](const void* p) {
            std::copy_n(static_cast<const T*>(p), stride, all + size_t(1 - rank) * stride);
        });
    }
private:
    template <class F>
    void meet(F&& set) {
        std::unique_lock<std::mutex> lk(mu_);
        set();
        const uint64_t turn = turn_;
        if (++here_ == 2) {
            here_ = 0;
            ++turn_;
            cv_.notify_all();
        } else {
            CHECK(cv_.wait_for(lk, std::chrono::seconds(120), [&] { return turn_ != turn; }));
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    int here_ = 0;
    uint64_t turn_ = 0;
    std::array<const void*, 2> ptr_{};
    std::array<uint64_t, 2> what_{};
};

struct EvictSpan { uint8_t* base; size_t bytes; };

} // namespace

namespace ds41::cyclic4_ced { static bool g_inline_win = true; static bool env_inline_win_prev() { return g_inline_win; } }
namespace ds41::prefill_p15o {
static void launch_p15o_discard_l2_range(const void* p, size_t n, cudaStream_t s) {
    // The kernel drops cache lines of the range. Here the content is lost, which nothing may notice.
    float* const f = static_cast<float*>(const_cast<void*>(p));
    const int rows = static_cast<int>(n / (H * sizeof(float)));
    enqueue(s, [=] { each_probe(rows, [&](int r) { for (int c : kCols) f[size_t(r) * H + c] = -1.0f; }); });
}
}

namespace ds41::runtime {

using ds41::kNumLayers;

static bool check_cuda(cudaError_t e, const char* what, std::string* err) {
    if (e == cudaSuccess) return true;
    if (err) *err = what;
    return false;
}
static bool env_flag_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || std::atoi(v) != 0;
}
static bool env_prefill_discard_l2() { return true; }
constexpr int ced_exact_win_tail_for_layer(int l) { return kSwaWindow + (kSwaWindow - 1) * (kNumLayers - 1 - l); }
constexpr int kCsrParallelBlocks = 48;
struct TcDecodeGemvScopeGuard { TcDecodeGemvScopeGuard(bool, bool, int) {} ~TcDecodeGemvScopeGuard() {} };

struct EngramSeriesChunk {
    const int32_t *slot_ids, *token_ids, *positions;
    int            M;
    uint8_t*       d_raw;
};
struct ForwardOutput {
    bool  lm_head_last_row_only = false, skip_lm_head = false, keep_full_logits = false;
    float* h_local_logits_out = nullptr;
    __nv_bfloat16 *h_final_hidden_bf16_out = nullptr, *h_streams4_bf16_out = nullptr;
    std::vector<uint32_t> sampled;
};
struct DenseTensorView { uint32_t dtype; bool valid() const { return true; } };
struct LayerWeights {
    DenseTensorView hc_attn_fn{pack::DTYPE_F32}, attn_norm{pack::DTYPE_BF16}, hc_ffn_fn{pack::DTYPE_F32}, ffn_norm{pack::DTYPE_BF16};
    bool shared_replicated = true;
};
struct FaultSink { uint32_t current_fault_seq = 0; uint32_t slot_fault[kMaxActiveRequests] = {}; };

// Kernels that 28c launches itself.
inline uint32_t bits(__nv_bfloat16 v) { return v.bits; }
using ::bits;
template <class Sub>
struct PostUpdate {
    auto launch(dim3 grid, int, int, cudaStream_t s) const {
        return [=](const __nv_bfloat16* h4_b, const Sub* sub, const float* post, const float* comb, __nv_bfloat16* h4_a,
                   int M, int h) {
            CHECK(grid.x == (H / 8 + 255) / 256 && grid.y == M && h == H);
            enqueue(s, [=] { apply(h4_b, sub, post, comb, h4_a, M, 0u); });
        };
    }
    static void apply(const __nv_bfloat16* h4_b, const Sub* sub, const float* post, const float* comb,
                      __nv_bfloat16* h4_a, int M, uint32_t tag) {
        each_probe(M, [&](int r) {
            for (int k = 0; k < kHcMult; ++k) {
                for (int c : kCols) {
                    const size_t i = (size_t(r) * kHcMult + k) * H + c;
                    uint32_t h = mix(h4_b[i].bits, bits(sub[size_t(r) * H + c]));
                    h = mix(h, bits(post[r * kHcMult + k]));
                    h = mix(h, bits(comb[r * 16 + 5 * k]) ^ tag);
                    h4_a[i].bits = static_cast<uint16_t>(h);
                }
            }
        });
    }
};
template <bool kSp> constexpr PostUpdate<std::conditional_t<kSp, __nv_bfloat16, float>> rt_mhc_post_update_kernel{};

struct CsrHist {
    auto launch(int blocks, int, int, cudaStream_t s) const {
        CHECK(blocks == kCsrParallelBlocks);
        return [=](const int32_t* eids, int pairs, int32_t* hist) {
            enqueue(s, [=] {
                std::memset(hist, 0, sizeof(int32_t) * kNumRoutedExperts);
                for (int p = 0; p < pairs; ++p) ++hist[eids[p]];
            });
        };
    }
};
struct CsrScan {
    auto launch(int, int, int, cudaStream_t s) const {
        return [=](int32_t* hist, int32_t* active, int32_t* offs, int32_t* n_act, int, std::nullptr_t, std::nullptr_t,
                   std::nullptr_t) {
            enqueue(s, [=] {
                int n = 0, at = 0;
                for (int e = 0; e < kNumRoutedExperts; ++e) {
                    const int count = hist[e];
                    hist[e] = at;
                    if (count == 0) continue;
                    active[n] = e;
                    offs[n++] = at;
                    at += count;
                }
                offs[n] = at;
                *n_act  = n;
            });
        };
    }
};
struct CsrScatter {
    auto launch(int, int, int, cudaStream_t s) const {
        return [=](const int32_t* eids, const float* rw, int pairs, int32_t* next, int32_t* rows, float* pair_rw,
                   int32_t* tok_to_pairs, int32_t* pair_slot) {
            enqueue(s, [=] {
                for (int p = 0; p < pairs; ++p) {
                    const int q = next[eids[p]]++;
                    rows[q]         = p / kTopK;
                    pair_rw[q]      = rw[p];
                    pair_slot[q]    = p % kTopK;
                    tok_to_pairs[p] = q;
                }
            });
        };
    }
};
constexpr CsrHist    rt_moe_pack_csr_hist_kernel{};
constexpr CsrScan    rt_moe_pack_csr_scan_kernel{};
constexpr CsrScatter rt_moe_pack_csr_scatter_kernel{};

// What a run leaves behind, and what the next chunk reads.
struct KvState {
    std::array<uint32_t, kNumLayers>                      window{}; // fold over all rows that ran the layer
    std::array<std::vector<uint32_t>, kNumKvSources>      latent, index_key;
    bool operator==(const KvState& o) const { return window == o.window && latent == o.latent && index_key == o.index_key; }
};

class Ds41Tp4Runtime {
public:
    static constexpr uint64_t kSlot = 18ull << 20;
    // Residents of L35..L39 at W=1 with an average of 130 slots per layer.
    static constexpr std::array<uint32_t, 5> kLenderCaps{122, 125, 127, 129, 133};

    struct Tp2PrefillChunk {
        const uint8_t *act_fp8 = nullptr, *act_scale = nullptr;
        const float* shared = nullptr;
        float* out = nullptr;
        int M = 0, first_row = 0, n_act = 0;
        std::array<int32_t, kNumRoutedExperts>     active_exp{};
        std::array<int32_t, kNumRoutedExperts + 1> expert_offs{};
    };
    struct Tp1LmFrame {
        __nv_bfloat16* h4_b = nullptr;
        float*   moe_out = nullptr;
        uint8_t *engram = nullptr;
        uint8_t *act_fp8 = nullptr, *act_scale = nullptr;
        int32_t *topk = nullptr, *topk_n = nullptr, *eids = nullptr;
        float   *rw = nullptr, *hc_post = nullptr, *hc_comb = nullptr, *pre_mix = nullptr;
        int32_t *slot_ids = nullptr, *positions = nullptr;
    };
    struct FfnToNextRows {
        const __nv_bfloat16* h4_b;
        const float *post, *comb, *pre_mix;
        __nv_bfloat16* h4_out;
        float* mixes;
        __nv_bfloat16* x_norm;
        float* rsqrt;
        uint8_t *act_fp8, *act_scale;
        int rows, class_rows;
        float *next_pre = nullptr, *next_post = nullptr, *next_comb = nullptr;
    };
    struct Tp1LmBind;
    struct Tp1LmOps;

    // `link`: the other rank of two. The slots keep the size of one rank, only their number matters here.
    explicit Ds41Tp4Runtime(int subs, int rank = 0, Link* link = nullptr) : link_(link), tp1_lm_subs_(subs) {
        own_weights_.world = link ? 2 : 1;
        own_weights_.own   = rank;
        sp_world           = link != nullptr;
        tp2_pool_backing_.mode       = tp2::PoolBackingMode::HybridCudaMallocHostNuma;
        tp2_pool_backing_.slot_bytes = kSlot;
        tp2::Tp2ExpertCacheConfig cfg{};
        cfg.world_size = 1u;
        cfg.expert_slot_bytes = kSlot;
        cfg.has_explicit_layer_caps = true;
        cfg.explicit_layer_caps.fill(130u);
        for (int i = 0; i < 5; ++i) cfg.explicit_layer_caps[size_t(35 + i)] = kLenderCaps[size_t(i)];
        CHECK(tp2_cache_dir_.init(cfg));
        for (int l = 0; l < kNumLayers; ++l) {
            // Every layer has an address. Only the lenders are ever made accessible.
            tp2_resident_cuda_ptrs_[size_t(l)] = tp2_pool_backing_.resident_layer_bases[size_t(l)] = map_slots(l);
            LayerWeights w{};
            layers_.push_back(w);
        }
        for (int s = 0; s < kNumKvSources; ++s) {
            kv.latent[size_t(s)].assign(size_t(kTotalMax / kKvCompressRatios[s] + 1), 0u);
            kv.index_key[size_t(s)] = kv.latent[size_t(s)];
        }
    }
    ~Ds41Tp4Runtime() {
        for (int l = 0; l < kNumLayers; ++l) munmap(tp2_resident_cuda_ptrs_[size_t(l)], cap(l) * kSlot);
        for (const auto& [p, n] : buffers_) munmap(p, n);
    }

    std::array<uint32_t, kNumLayers> tp1_lm_lendable(int first_lender = ds41::tp1_lm::kLowestLender) const noexcept;
    int  tp1_layer_major_subchunks(int chunk_rows) const;
    const char* tp1_lm_reject_reason(const int32_t*, const int32_t*, const tp1_lm::Group&, const ForwardOutput*, uint32_t) const;
    bool tp1_lm_keep_expert_input(const uint8_t*, const uint8_t*, int, bool, std::string*);
    bool tp1_lm_split() const noexcept { return weights_->world_size() > 1; }
    bool tp1_lm_has_shared(int layer) const noexcept;
    bool tp1_lm_one_pass(int layer, int rows) const noexcept;
    bool mhc_w1(int mode, int rows) const noexcept { // as in 27_layer_forward.cuh
        return (mhc_mask & mode) != 0 && rows >= prefill_p21b::kMhcW1MinRows && weights_->world_size() == 1;
    }
    bool forward_tokens_tp1_layer_major(const int32_t*, const int32_t*, const int32_t*, const tp1_lm::Group&,
                                        const SampleParams*, ForwardOutput*, std::string*, uint32_t);
    // Has its own test (test_shared_prefill_host). Here only: which chunks it gets.
    struct SharedPrefillPart {
        const int32_t *slot_ids = nullptr, *token_ids = nullptr, *positions = nullptr;
        int                 M             = 0;
        const SampleParams* sample_params = nullptr;
        ForwardOutput*      out           = nullptr;
        uint32_t            prompt_total_len = 0;
    };
    std::vector<int> shared_rows;
    bool forward_tokens_shared(const std::vector<SharedPrefillPart>& parts, std::string* err_out) {
        for (size_t s = 0; s < parts.size(); ++s) {
            const auto& p = parts[s];
            CHECK(p.out->skip_lm_head == (s + 1 < parts.size()) && p.out->lm_head_last_row_only == (s + 1 == parts.size()));
            shared_rows.push_back(p.M);
            if (!forward_tokens(p.slot_ids, p.token_ids, p.positions, p.M, p.sample_params, p.out, nullptr, nullptr, err_out,
                                p.prompt_total_len)) {
                return false;
            }
        }
        return true;
    }

    // ----- two ranks -----
    int  sp_stride(int rows) const { return int(tp::sp_stride(rows, link_ ? 2 : 1)); }
    int  sp_first(int rows) const { return weights_->rank() * sp_stride(rows); }
    int  sp_count(int rows) const { return std::max(0, std::min(sp_stride(rows), rows - sp_first(rows))); }
    int  sp_pad(int rows) const { return link_ ? 2 * sp_stride(rows) : rows; }
    bool sp_prefill_eligible_for_rows(int rows) const { return link_ && rows >= 1024; }
    bool tp2_lm_cqsp64_on() const { return cqsp64; }
    bool tp2_lm_layers_ready() const { return true; }
    // The rows of each rank start with rows that carry state, as the rows of a chunk do.
    bool probed_sp(int r, int M) const {
        const int s = link_ ? sp_stride(M) : M, block = r / s;
        return probed(r - block * s, std::min(s, M - block * s));
    }
    template <class F> void each_probe_sp(int M, F f) const { for (int r = 0; r < M; ++r) if (probed_sp(r, M)) f(r); }
    struct Vote { bool accepted, transport_ok; };
    Vote cluster_vote_ranks(bool ok, uint64_t tag) {
        ++votes;
        if (vote_breaks) return {false, false};
        const uint64_t mine = ok ? tag : 0u;
        uint64_t other = 0u;
        link_->exchange(weights_->rank(), 1u, &mine, [&](const void* p) { other = *static_cast<const uint64_t*>(p); });
        return {ok && other == mine, true};
    }
    // One rank sums into every element that both computed, and each keeps its block.
    bool run_sp_block_moe_reducescatter(float* moe_out, __nv_bfloat16* out, int M, std::string*) {
        CHECK(link_ != nullptr);
        enqueue(stream_, [=] {
            std::fill_n(moe_out + size_t(M) * H, size_t(sp_pad(M) - M) * H, 0.0f);
            const int first = sp_first(M);
            link_->exchange(weights_->rank(), 2u, moe_out, [&](const void* p) {
                const float* const peer = static_cast<const float*>(p);
                const float* const r0 = weights_->rank() == 0 ? moe_out : peer;
                const float* const r1 = weights_->rank() == 0 ? peer : moe_out;
                each_probe(sp_count(M), [&](int r) {
                    for (int c : kCols) {
                        const size_t i = size_t(first + r) * H + c;
                        const uint32_t b = bits(r0[i] + r1[i]);
                        out[size_t(r) * H + c].bits = uint16_t(b >> 16 ^ b);
                    }
                });
            });
        });
        return true;
    }

    // ----- the parts of the runtime that 28c calls -----
    bool launch_embed_mhc_init(const int32_t* h_tokens, const int32_t* d_tokens, __nv_bfloat16* h4, float* pre_mix, int M,
                               int32_t* topk_n, int32_t* cand, std::string*) {
        CHECK(h_tokens && cand == d_cand_count_);
        enqueue(stream_, [=] {
            std::memset(topk_n, 0, size_t(M) * 4u);
            each_probe_sp(M, [&](int r) {
                for (int k = 0; k < kHcMult; ++k) {
                    for (int c : kCols) h4[(size_t(r) * kHcMult + k) * H + c].bits = uint16_t(mix(uint32_t(d_tokens[r]), uint32_t(k * H + c)));
                    pre_mix[r * kHcMult + k] = real(mix(uint32_t(d_tokens[r]), uint32_t(k)));
                }
            });
        });
        return true;
    }

    // With DS41_PREFILL_MHC_W1 the coefficients come with it. In one pass h4 is not stored: d_h4_a_ gets junk instead, and
    // so do the mixes that nobody may read any more.
    template <class Sub>
    bool launch_ffn_to_next(int layer, const LayerWeights& next, const Sub* sub, const FfnToNextRows& v) {
        CHECK(&next == &weights_->layer(layer + 1) && v.rows > 0 && v.class_rows >= v.rows &&
              (!forward_is_prefill_ || v.class_rows >= 1024)); // a group has no other kernel class
        const auto at = size_t(v.rsqrt - d_mhc_rsqrt_);
        CHECK(v.x_norm == d_x_norm_ + at * H && v.act_fp8 == d_act_fp8_ + at * H && v.act_scale == d_act_scale_ + at * (H / 32) &&
              v.mixes == d_hc_mixes_ + at * 24u && (v.h4_out == d_h4_a_ + at * kHcMult * H || (v.h4_out == nullptr && at == 0u)));
        const bool done = v.next_pre != nullptr;
        CHECK((done || v.h4_out != nullptr) && done == (v.next_post != nullptr && v.next_comb != nullptr && v.next_pre == d_pre_mix_b_));
        enqueue(stream_, [=] {
            // The tag stands for the other kernel: a fusion that the run chunk by chunk does not have shows.
            __nv_bfloat16* const h4 = v.h4_out ? v.h4_out : d_h4_tmp_;
            PostUpdate<Sub>::apply(v.h4_b, sub, v.post, v.comb, h4, v.rows, kFused);
            project(layer + 1, h4, v.pre_mix, int(at), v.rows);
            if (!done) return;
            each_probe(v.rows, [&](int r) {
                float* const mixes = d_hc_mixes_ + (at + size_t(r)) * 24u;
                for (int k = 0; k < kHcMult; ++k) v.next_post[r * kHcMult + k] = std::exchange(mixes[k], NAN);
                for (int k = 0; k < 16; ++k) v.next_comb[r * 16 + k] = NAN; // this model has its coefficients in next_post
                if (v.h4_out == nullptr) for (int c : kCols) d_h4_a_[size_t(r) * kHcMult * H + c].bits = 0xDEADu;
            });
        });
        return done;
    }

    bool forward_single_layer_impl(int layer, const int32_t* h_slots, const int32_t* h_tokens, const int32_t* h_pos, int M,
                                   __nv_bfloat16* h4, float* pre_mix, mhc_behind_ar::MhcLayerCarryState carry,
                                   const LayerWeights* next_lw_for_fusion, mhc_behind_ar::MhcLayerCarryState* carry_out,
                                   std::string* err, bool kv_written = false, bool sp = false) {
        CHECK(!kv_written && sp == (link_ != nullptr));
        const int lo = sp ? sp_first(M) : 0, own = sp ? sp_count(M) : M;
        const bool has_shared = !weights_->layer(layer).shared_replicated || weights_->rank() == 0;
        CHECK(inline_win_p0_ == h_pos[0]);
        CHECK(topk_phys_resolved_src_ == -1 || topk_owner_ == h_pos[0]); // no block table of another chunk
        CHECK(carry.attn_input_ready == carry.attn_mhc_coeff_ready && !(carry.attn_input_ready && is_engram_layer(layer)));
        const int src = layer < 2 ? -1 : layer < 8 ? 0 : layer < 14 ? 1 : layer < 20 ? 2 : 3;
        const int ratio = src < 0 ? 0 : kKvCompressRatios[src];
        if (src >= 0) topk_phys_resolved_src_ = src, topk_owner_ = h_pos[0];
        const std::vector<int32_t> want_slots(h_slots, h_slots + M);
        std::vector<uint32_t> engram;
        if (is_engram_layer(layer)) {
            // A chunk of a group finds its rows in the prefetch buffers, never on the path without a prefetch.
            if (tp1_lm_frame_ != nullptr && !engram_series.empty()) {
                use_engram_series(layer, h_pos[0], M);
            } else if (tp1_lm_frame_ != nullptr && engram_.start_prefetch_layer) {
                CHECK(engram_ahead == (std::array<int, 3>{layer, h_pos[0], M}));
                engram_ahead = {};
            }
            for (int r = 0; r < M; ++r) engram.push_back(mix(uint32_t(h_tokens[r]), uint32_t(h_pos[r] * 64 + layer)));
        }
        // DS41_PREFILL_MHC_W1, as step 2 of 27_layer_forward.cuh: the update behind the last experts may still be due, the
        // coefficients of the experts then go where the ones it needs came from, and their input goes into the frame.
        const bool one_pass = tp1_lm_one_pass_, direct = tp1_lm_frame_ != nullptr && mhc_w1(prefill_p21b::kMhcW1Frame, M);
        CHECK(!one_pass || (tp1_lm_frame_ != nullptr && carry.attn_mhc_sinkhorn_done));
        const Tp1LmFrame f = tp1_lm_frame_ ? *tp1_lm_frame_ : Tp1LmFrame{};
        uint8_t* const act_fp8   = direct ? f.act_fp8 : d_act_fp8_;
        uint8_t* const act_scale = direct ? f.act_scale : d_act_scale_;
        one_passes += one_pass;
        directs    += direct;
        enqueue(stream_, [=, h4_b = d_h4_b_, topk = d_comp_topk_, topk_n = d_comp_topk_n_, eids = d_router_eids_,
                          rw = d_router_rw_, post = d_hc_post_, comb = d_hc_comb_, slots = d_slot_ids_, pos = d_positions_,
                          shared = d_shared_out_] {
            CHECK(std::equal(want_slots.begin(), want_slots.end(), slots)); // the ids of this chunk were uploaded
            if (!engram.empty()) {
                each_probe(own, [&](int i) { h4[size_t(lo + i) * kHcMult * H].bits ^= uint16_t(engram[size_t(lo + i)]); });
            }
            if (!carry.attn_input_ready) project(layer, h4 + size_t(lo) * kHcMult * H, pre_mix + size_t(lo) * kHcMult, lo, own);
            if (sp) link_->allgather(weights_->rank(), 3u, d_x_norm_.p, size_t(sp_stride(M))); // for the window and the keys
            if (layer == 2 || layer == 8 || layer == 14) write_kv(src, ratio, pos, M);
            const __nv_bfloat16* in = h4;
            if (one_pass && !stale_h4) {
                PostUpdate<float>::apply(h4_b, f.moe_out, f.hc_post, f.hc_comb, d_h4_tmp_, M, kFused);
                in = d_h4_tmp_;
            }
            float* const ffn_post = one_pass ? f.hc_post : post;
            float* const ffn_comb = one_pass ? f.hc_comb : comb;
            uint32_t win = kv.window[size_t(layer)];
            std::vector<uint32_t> xs(size_t(sp_pad(M)));
            each_probe_sp(M, [&](int r) {
                uint32_t att = win = mix(win, mix(d_x_norm_[r], uint32_t(pos[r])));
                if (src >= 0) {
                    const int len = (pos[r] + 1) / ratio; // causal: entries of later chunks may be there already
                    if (layer == 2 || layer == 8 || layer == 14) {
                        topk_n[r] = std::min(len, 3);
                        for (int j = 0; j < topk_n[r]; ++j) {
                            uint32_t q = mix(att, uint32_t(j));
                            for (int e = len - 1; e >= 0; e = e * 3 / 4 - 1) q = mix(q, kv.index_key[size_t(src)][size_t(e)]);
                            topk[size_t(r) * kIndexTopK + j * 200] = int32_t(q % uint32_t(len));
                        }
                    }
                    att = mix(att, uint32_t(topk_n[r]));
                    for (int j = 0; j < topk_n[r]; ++j) {
                        att = mix(att, kv.latent[size_t(src)][size_t(topk[size_t(r) * kIndexTopK + j * 200])]);
                    }
                }
                if (r < lo || r >= lo + own) return; // the streams of the other rank
                for (int k = 0; k < kHcMult; ++k) {
                    const float coeff = carry.attn_mhc_sinkhorn_done ? post[r * kHcMult + k] : d_hc_mixes_[size_t(r) * 24u + k];
                    for (int c : kCols) {
                        const size_t i = (size_t(r) * kHcMult + k) * H + c;
                        h4_b[i].bits = uint16_t(mix(mix(in[i].bits, att), uint32_t(c) ^ bits(coeff)));
                    }
                }
                const uint32_t x = xs[size_t(r)] = mix(att, h4_b[(size_t(r) * kHcMult + 1) * H + 31].bits);
                for (int k = 0; k < kHcMult; ++k) {
                    pre_mix[r * kHcMult + k] = real(mix(x, uint32_t(k)));
                    ffn_post[r * kHcMult + k] = real(mix(x, uint32_t(k + 10)));
                }
                for (int k = 0; k < 16; ++k) ffn_comb[r * 16 + k] = real(mix(x, uint32_t(k + 20)));
            });
            if (sp) link_->allgather(weights_->rank(), 4u, xs.data(), size_t(sp_stride(M))); // the experts take all rows
            each_probe_sp(M, [&](int r) {
                const uint32_t x = xs[size_t(r)];
                for (int c : kCols) {
                    if (direct) d_act_fp8_[size_t(r) * H + c] = d_act_scale_[size_t(r) * H / 32 + c / 32] = 0xEEu; // stale
                    act_fp8[size_t(r) * H + c]                = uint8_t(mix(x, uint32_t(c)));
                    act_scale[size_t(r) * H / 32 + c / 32]    = uint8_t(mix(x, uint32_t(c / 32 + 7000)));
                    shared[size_t(r) * H + c]              = has_shared ? real(mix(x, uint32_t(c + 9000 + weights_->rank()))) : NAN;
                }
            });
            kv.window[size_t(layer)] = win;
            // Router: ascending experts, of every row.
            for (int r = 0; r < M; ++r) {
                const uint32_t x = probed_sp(r, M) ? mix(win, act_fp8[size_t(r) * H]) : mix(uint32_t(pos[r]), uint32_t(layer));
                for (int k = 0; k < kTopK; ++k) {
                    constexpr int span = kNumRoutedExperts / kTopK;
                    const uint32_t h = mix(x, uint32_t(k));
                    eids[r * kTopK + k] = k * span + int32_t((h % span) * ((h >> 8) % 4u) / 3u); // some experts are popular
                    rw[r * kTopK + k]   = real(h);
                }
            }
        });
        if (tp1_lm_frame_ != nullptr) return tp1_lm_keep_expert_input(act_fp8, act_scale, M, has_shared, err);

        Tp2PrefillChunk c{};
        c.act_fp8 = d_act_fp8_; c.act_scale = d_act_scale_; c.shared = has_shared ? d_shared_out_ : nullptr; c.out = d_moe_out_; c.M = M;
        const auto csr = [&](int) {
            auto* const hist = reinterpret_cast<int32_t*>(d_moe_out_band_);
            rt_moe_pack_csr_hist_kernel.launch(kCsrParallelBlocks, 256, 0, stream_)(d_router_eids_, M * kTopK, hist);
            rt_moe_pack_csr_scan_kernel.launch(1, 1, 0, stream_)(hist, d_active_exp_, d_expert_offs_, d_num_active_, 0, nullptr, nullptr, nullptr);
            rt_moe_pack_csr_scatter_kernel.launch(1, 1, 0, stream_)(d_router_eids_, d_router_rw_, M * kTopK, hist, d_expert_rows_,
                                                                   d_pair_rw_, d_tok_to_pairs_, d_pair_slot_);
            return true;
        };
        if (!csr(0) || !tp2_read_chunk_csr(d_num_active_, c, err) ||
            !run_tp2_prefill_wave_sweep(layer, tp2_prestream_after(layer, M), false, &c, 1, csr, err)) return false;
        d_sub_out_ = d_moe_out_;
        if (sp && !run_sp_block_moe_reducescatter(d_moe_out_, d_sub_out_bf16_, M, err)) return false;
        const auto o = size_t(lo);
        const FfnToNextRows v{d_h4_b_ + o * kHcMult * H, d_hc_post_ + o * kHcMult, d_hc_comb_ + o * 16u, pre_mix + o * kHcMult,
                              h4 + o * kHcMult * H, d_hc_mixes_ + o * 24u, d_x_norm_ + o * H, d_mhc_rsqrt_ + o,
                              d_act_fp8_ + o * H, d_act_scale_ + o * (H / 32), own, sp ? sp_stride(M) : M};
        const auto finish = [&](const auto* sub) {
            if (next_lw_for_fusion != nullptr) {
                launch_ffn_to_next(layer, *next_lw_for_fusion, sub, v);
            } else {
                PostUpdate<std::remove_cv_t<std::remove_pointer_t<decltype(sub)>>>{}.launch(
                    dim3((H / 8 + 255) / 256, own), 256, 0, stream_)(v.h4_b, sub, v.post, v.comb, v.h4_out, own, H);
            }
        };
        if (sp) finish(static_cast<const __nv_bfloat16*>(d_sub_out_bf16_));
        else    finish(static_cast<const float*>(d_sub_out_));
        *carry_out = next_lw_for_fusion != nullptr ? mhc_behind_ar::MhcLayerCarryState::fully_precomputed()
                                                   : mhc_behind_ar::MhcLayerCarryState::none();
        return true;
    }

    bool tp2_read_chunk_csr(const int32_t* n_act, Tp2PrefillChunk& c, std::string* err) {
        if (!check_cuda(cudaStreamSynchronize(stream_), "csr", err)) return false;
        c.n_act = *n_act;
        std::copy_n(d_active_exp_, c.n_act, c.active_exp.begin());
        std::copy_n(d_expert_offs_, c.n_act + 1, c.expert_offs.begin());
        return true;
    }

    int  tp2_prestream_after(int layer, int) const noexcept { return layer + 1 < tp2_pf_end_layer_ ? layer + 1 : -1; }
    bool tp2_bulk_cold(int, int) const noexcept { return false; }
    void tp2_trace(char, int, int, int, int, bool) noexcept {}
    void tp2_trace_flush() noexcept {}
    bool tp2_start_prestream(int layer, int bank, std::string*) {
        CHECK(!prestream_valid && (bank == 0 || bank == 1));
        if (layer >= 0) prestream_valid = true, prestream_layer = layer;
        return true;
    }
    bool drain_tp2_pf_prestream(std::string* = nullptr) {
        wasted_prestreams += prestream_valid;
        prestream_valid = false;
        return true;
    }
    int tp2_sweep_max_rows() const noexcept { return std::max(2, tp1_lm_subs_) * cfg_.max_batch_tokens; }

    // The rules of the real sweep: checks, residency, wave plan, a CSR per chunk and wave, sums in place.
    bool run_tp2_prefill_wave_sweep(int layer, int prestream_layer_next, bool bulk, Tp2PrefillChunk* chunks, int n,
                                    const std::function<bool(int)>& bind_csr, std::string* err) {
        CHECK(n >= 1 && n <= tp1_lm::kMaxSubchunks && (n == 1 || bind_csr));
        if (layer == fail_at_layer) {
            nvme_faulted = true;
            if (err) *err = "injected";
            return false;
        }
        ++sweeps[size_t(layer)];
        // The copies of cold experts may fill the slots lent for them. Slots that are not lent fault, and a write into a
        // frame changes the result.
        CHECK(tp2_copy_refs_.empty() || (layer < tp1_lm::kEncoderLayers && tp2_copy_refs_.size() == size_t(tp2_copy_slots_)));
        for (uint8_t* const to : tp2_copy_refs_) {
            enqueue(stream_, [=] { for (size_t at = 0; at < kSlot; at += 4096u) std::memset(to + at, 0xA5, 4096u); });
            ++copy_writes;
        }
        std::array<bool, kNumRoutedExperts> resident{}, active{};
        const auto& dir = tp2_cache_dir_.layer(uint32_t(layer));
        for (int e = 0; e < kNumRoutedExperts; ++e) resident[size_t(e)] = dir.is_resident(uint16_t(e));
        int rows = 0;
        for (int s = 0; s < n; ++s) {
            chunks[s].first_row = rows;
            rows += chunks[s].M;
            for (int i = 0; i < chunks[s].n_act; ++i) active[size_t(chunks[s].active_exp[size_t(i)])] = true;
        }
        CHECK(rows <= tp2_sweep_max_rows());
        // Without a bank the real runtime runs a single chunk another way, which gives the same sums.
        CHECK(n == 1 || tp2_prefill_bank_slots_ > 0u);
        const int  bank = tp2_prefill_bank_slots_ > 0u ? int(tp2_prefill_bank_slots_) : 24;
        const auto plan = tp2_wave_lm::plan_ascending_eid_waves(resident, active, bank, bulk);
        CHECK(plan.valid);
        cold_reads[size_t(layer)] += plan.total_cold_to_fetch;
        if (prestream_valid && prestream_layer == layer) prestream_valid = false;
        CHECK(drain_tp2_pf_prestream());
        for (const auto& w : plan.waves) {
            for (int s = 0; s < n; ++s) {
                if (!bind_csr(s)) return false;
                const Tp2PrefillChunk c = chunks[s];
                enqueue(stream_, [=, lo = w.e_lo, hi = w.e_hi, first = &w == &plan.waves.front()] {
                    // A rank without the shared expert starts from zero.
                    if (c.shared == nullptr && first) each_probe_sp(c.M, [&](int r) { for (int col : kCols) c.out[size_t(r) * H + col] = 0.0f; });
                    for (int a = 0; a < *d_num_active_; ++a) {
                        const int e = d_active_exp_[a];
                        CHECK(e == c.active_exp[size_t(a)]); // the CSR on the device is the one of this chunk
                        if (e < lo || e >= hi) continue;
                        for (int q = d_expert_offs_[a]; q < d_expert_offs_[a + 1]; ++q) {
                            const int r = d_expert_rows_[q];
                            if (!probed_sp(r, c.M)) continue;
                            for (int col : kCols) {
                                const size_t i = size_t(r) * H + col;
                                const float base = d_pair_slot_[q] == 0 && c.shared ? c.shared[i] : c.out[i];
                                volatile float sum = base + d_pair_rw_[q] * real(mix(mix(c.act_fp8[i], c.act_scale[i / 32]),
                                                                                     uint32_t(e + 1000 * weights_->rank())));
                                c.out[i] = sum;
                            }
                        }
                    }
                });
            }
        }
        return tp2_start_prestream(prestream_layer_next, 0, err);
    }

    // Chunk by chunk, with the fusion rule of the real forward_tokens() above 1,024 rows.
    bool forward_tokens(const int32_t* slots, const int32_t* tokens, const int32_t* positions, int M, const SampleParams*,
                        ForwardOutput* out, std::nullptr_t, std::nullptr_t, std::string* err, uint32_t prompt_total_len) {
        const bool handoff = std::exchange(tp2_lm_handoff_l20_active_, false);
        ++forwards;
        for (int l = 35; l < 40; ++l) CHECK(!handoff || lends(l) == 0u || !out || out->skip_lm_head);
        CHECK(forward_is_prefill_ == handoff && inline_win_p0_ == -1 && tp1_lm_frame_ == nullptr);
        const std::vector<int32_t> s(slots, slots + M), t(tokens, tokens + M), p(positions, positions + M);
        enqueue(stream_, [=] {
            std::copy(s.begin(), s.end(), d_slot_ids_);
            std::copy(p.begin(), p.end(), d_positions_);
            std::copy(t.begin(), t.end(), d_token_ids_);
        });
        const bool reaches_tail = p.back() >= int32_t(prompt_total_len) - ced_exact_win_tail_for_layer(kNumEncoderLayers);
        if (!handoff) {
            if (!launch_embed_mhc_init(tokens, d_token_ids_, d_h4_a_, d_pre_mix_a_, M, d_comp_topk_n_, d_cand_count_, err)) return false;
            tp2_pf_end_layer_ = reaches_tail ? kNumLayers : kNumEncoderLayers;
            auto carry = mhc_behind_ar::MhcLayerCarryState::none();
            for (int l = 0; l < kNumEncoderLayers; ++l) {
                inline_win_p0_ = p[0];
                topk_phys_resolved_src_ = -1;
                const bool fuse = l != kNumEncoderLayers - 1 && !is_engram_layer(l + 1);
                auto next = mhc_behind_ar::MhcLayerCarryState::none();
                if (!forward_single_layer_impl(l, slots, tokens, positions, M, d_h4_a_, d_pre_mix_a_, carry,
                                               fuse ? &weights_->layer(l + 1) : nullptr, &next, err, false,
                                               link_ != nullptr)) return false;
                carry = next;
            }
            inline_win_p0_ = -1;
        }
        // Layer 20 stores compressed KV of all rows. The decoder keeps the tail of the prompt.
        CHECK(prestream_valid == reaches_tail && (!prestream_valid || prestream_layer == kNumEncoderLayers));
        prestream_valid = false;
        const int cut = int(prompt_total_len) - ced_exact_win_tail_for_layer(kNumEncoderLayers);
        auto digest = std::make_shared<uint32_t>(0u);
        enqueue(stream_, [=] {
            const int lo = link_ ? sp_first(M) : 0;
            project(kNumEncoderLayers, d_h4_a_ + size_t(lo) * kHcMult * H, d_pre_mix_a_ + size_t(lo) * kHcMult, lo, link_ ? sp_count(M) : M);
            if (link_) link_->allgather(weights_->rank(), 5u, d_x_norm_.p, size_t(sp_stride(M)));
            write_kv(3, 1, d_positions_, M);
            for (int l = kNumEncoderLayers; l < kNumLayers; ++l) {
                each_probe_sp(M, [&](int r) {
                    if (d_positions_[r] < cut) return;
                    kv.window[size_t(l)] = *digest = mix(kv.window[size_t(l)], mix(d_x_norm_[r], uint32_t(d_positions_[r])));
                });
            }
        });
        if (out == nullptr || out->skip_lm_head) return check_cuda(cudaSuccess, "", err);
        if (!check_cuda(cudaStreamSynchronize(stream_), "head", err)) return false;
        CHECK(reaches_tail && *digest != 0u);
        out->sampled = {*digest};
        return true;
    }

    // ----- small helpers -----
    bool rejoin_aux_stream_checked(std::string* err, const char* what) { return check_cuda(cudaStreamSynchronize(s_aux_), what, err); }
    bool tp2_quiesce_decode(std::string*) { ++quiesced; return true; }
    bool tp2_ws_claim(int rows, std::string*) { claimed = rows; return true; } // DS41_TP2_WS_LOAN
    struct Tp2WsPass { Tp2WsPass(Ds41Tp4Runtime&, int) {} };
    int claimed = 0;
    bool nvme_offload_is_faulted() const { return nvme_faulted; }
    void poison_nvme_offload() { nvme_faulted = true; }
    void mark_teardown_quarantined() { quarantined = true; }
    bool teardown_quarantined() const { return quarantined; }
    bool sp_world_ok() const { return sp_world; }
    bool glp_post_layer_active(int l) const { return l == glp_layer; }
    bool glp_hc_fold_layer_active(int) const { return false; }
    bool finish_pending_async_checkpoint(std::string*) { return true; }
    bool freeze_tc_decode_gemv() const { return true; }
    bool has_pending_dspark_seed() const { return false; }
    bool flush_pending_dspark_seed(std::string*) { return true; }
    void log_new_faults() {}
    void tp2_begin_seed_chunk(const int32_t*, const int32_t*, int) noexcept {}
    uint32_t lends(int l) const { return tp2_cache_dir_.layer(uint32_t(l)).lent_cap(); }

    struct { int max_batch_tokens = kChunk, max_slots = 4, max_model_len = kTotalMax, start_layer = 0, end_layer = kNumLayers;
             bool run_embed = true; } cfg_;
    struct Weights {
        std::vector<LayerWeights>& layers;
        int world = 1, own = 0;
        const LayerWeights& layer(int l) const { return layers[size_t(l)]; }
        int world_size() const { return world; }
        int rank() const { return own; }
    };
    std::vector<LayerWeights> layers_;
    Weights  own_weights_{layers_};
    Weights* weights_ = &own_weights_;
    struct {
        bool fork = false; int armed = 0; int resets = 0;
        bool has_active_fork() const { return fork; }
        int  resume_redirects_armed() const { return armed; }
        bool reset_slot(int) { ++resets; return true; }
    } kv_pool_;
    struct {
        std::function<void(const int32_t*, int, bool)> stall_pass;
        std::function<bool(int, const int32_t*, const int32_t*, const int32_t*, int)> start_prefetch_layer;
        std::function<bool(const EngramSeriesChunk*, int)> start_prefetch_series;
        std::function<void(bool, bool, bool)> arm_async_prefill_roce;
        std::function<void()> finish_prefetch;
    } engram_;
    // The reader of all chunks: layer 1 lies in the memory of every chunk but the last, then layer 14.
    std::vector<EngramSeriesChunk> engram_series;
    int engram_series_uses = 0;
    static uint8_t engram_byte(int layer, int pos, size_t i) { return uint8_t(mix(uint32_t(pos * 64 + layer), uint32_t(i >> 12))); }
    void fill_engram(int layer, const EngramSeriesChunk& c, int pos0) {
        enqueue(stream_, [=] {
            for (size_t i = 0; i < size_t(c.M) * tp1_lm::kEngramRawTokenBytes; i += 4096u) c.d_raw[i] = engram_byte(layer, pos0, i);
        });
    }
    void use_engram_series(int layer, int pos0, int M) {
        const size_t s = size_t(engram_series_uses++) % engram_series.size();
        const EngramSeriesChunk c = engram_series[s];
        CHECK(c.positions[0] == pos0 && c.M == M && (c.d_raw == nullptr) == (s + 1u == engram_series.size()));
        if (c.d_raw == nullptr) return;
        enqueue(stream_, [=] {
            for (size_t i = 0; i < size_t(M) * tp1_lm::kEngramRawTokenBytes; i += 4096u) CHECK(c.d_raw[i] == engram_byte(layer, pos0, i));
        });
        if (layer == kEngramLayers[0]) fill_engram(kEngramLayers[1], c, pos0);
    }
    // The proxy without its thread. The real one is tested below.
    struct Proxy {
        Ds41Tp4Runtime& rt;
        int loans = 0;
        bool lend_resident_slots(const std::array<uint32_t, kNumLayers>& slots) {
            std::vector<tp2::EvictedLoanSlot> evicted;
            if (rt.refuse_loan || !rt.tp2_cache_dir_.lend_slots(slots, evicted)) return false;
            ++loans;
            for (int l = 0; l < kNumLayers; ++l) rt.protect(l, PROT_READ | PROT_WRITE);
            return true;
        }
        void return_resident_slots() {
            for (int l = 0; l < kNumLayers; ++l) rt.protect(l, PROT_NONE);
            rt.tp2_cache_dir_.return_slots();
        }
    } tp2_proxy_{*this};

    Link* link_ = nullptr;
    int   votes = 0;
    bool  vote_breaks = false, cqsp64 = true, enc_cqsp64_needs_lazy_gather_ = false;

    KvState kv;
    std::array<int, kNumLayers> sweeps{}, cold_reads{};
    std::array<int, 3> engram_ahead{}; // layer, first position and rows of the Engram rows in the prefetch buffers
    int  forwards = 0, quiesced = 0, wasted_prestreams = 0, fail_at_layer = -1, glp_layer = -1, prestream_layer = -1, topk_owner_ = -1;
    int  mhc_mask = 0, one_passes = 0, directs = 0; // DS41_PREFILL_MHC_W1
    bool mhc_onthefly_fp32_ = true, tp1_lm_one_pass_ = false, stale_h4 = false;
    static constexpr uint32_t kFused = 0x5A5Au;
    bool prestream_valid = false, nvme_faulted = false, quarantined = false, sp_world = false, refuse_loan = false;

    Stream main_, aux_;
    cudaStream_t stream_ = &main_, s_aux_ = &aux_, s_mhc_ = nullptr, s_early_ = nullptr, s_promo_ = nullptr, s_w2_ = nullptr, comm_stream_ = nullptr;
    void* ev_hfd_upd_done_ = nullptr;
    bool initialized_ = true, nvme_offload_active_ = true, c1_moe_pdl_redasync_fatal_ = false, mhc_recovery_fatal_ = false,
         aux_stream_drain_failed_ = false, async_ckpt_faulted_ = false, hfd_upd_pending_ = false, forward_is_prefill_ = false,
         tc_decode_gemv_ = false, vision_enabled_ = false, pending_vision_class_ = false, pending_force_prefill_class_ = false,
         tp2_lm_handoff_l20_active_ = false, tp1_lm_logged_ = false;
    int  batch_invariant_exact_ = 1, tp2_pf_end_layer_ = kNumLayers, inline_win_p0_ = -1;
    int  topk_phys_resolved_src_ = 0, cqsp64_phys_resolved_src_ = 0, p15k_phys_resolved_src_ = 0; // left by an earlier step
    const void* p15k_phys_topk_ptr_ = nullptr;
    struct { bool active = false; } async_ckpt_fsm_;
    struct { uint32_t num_embeds = 0; } pending_vision_inject_;
    const int*      op_prof_ = nullptr;
    const uint32_t* prefill_slice_cuts_ = nullptr;
    FaultSink       sink_;
    FaultSink*      h_fault_sink_ = &sink_;
    uint32_t        fault_seq_ = 0;
    void record_host_slot_fault(int slot_id) noexcept {
        if (h_fault_sink_ != nullptr && slot_id >= 0 && slot_id < kMaxActiveRequests) {
            ++fault_seq_;
            __atomic_store_n(h_fault_sink_->slot_fault + slot_id, fault_seq_, __ATOMIC_RELEASE);
        }
    }
    tp2::PrefillRoutingHistogram tp2_prefill_hist_{};
    tp2::Tp2ExpertCacheDir       tp2_cache_dir_{};
    tp2::Tp2PoolBacking          tp2_pool_backing_{};
    std::array<uint8_t*, kNumLayers> tp2_resident_cuda_ptrs_{};
    std::array<bool, kNumLayers>     tp2_resident_from_carveout_{};
    uint32_t          tp2_prefill_bank_slots_ = 24;
    const Tp1LmFrame* tp1_lm_frame_ = nullptr;
    int               tp1_lm_layer_ = 0;
    int               tp1_lm_subs_;
    uint64_t          tp1_lm_fallbacks_ = 0;
    bool              tp2_alone_ = false;
    bool                  tp2_join_on_ = true; // DS41_PREFILL_JOIN_CHUNKS
    int                   tp2_copy_slots_ = 0; // DS41_PREFILL_COPY_COLD
    std::vector<uint8_t*> tp2_copy_refs_;
    int                   copy_writes = 0;
    bool                  pre_think_ckpt_enabled_ = false; // DS41_PRE_THINK_CKPT
    static inline int     pre_think_rows = 0;
    void arm_pre_think_capture(const int32_t*, const int32_t*, const int32_t*, int M, uint32_t, const ForwardOutput*) { pre_think_rows += M; }

private:
    std::vector<std::pair<void*, size_t>> buffers_;
    template <class T> T* buf(size_t per_row) {
        const size_t n = per_row * size_t(kChunk + 4);
        T* const p = pages<T>(n);
        buffers_.emplace_back(p, n * sizeof(T));
        return p;
    }

public:
    __nv_bfloat16 *d_h4_a_ = buf<__nv_bfloat16>(4 * H), *d_h4_b_ = buf<__nv_bfloat16>(4 * H);
    float *d_shared_out_ = buf<float>(H), *d_moe_out_ = buf<float>(H), *d_sub_out_ = d_moe_out_, *d_moe_out_band_ = buf<float>(H);
    uint8_t *d_act_fp8_ = buf<uint8_t>(H), *d_act_scale_ = buf<uint8_t>(H / 32);
    __nv_bfloat16* d_sub_out_bf16_ = buf<__nv_bfloat16>(H);
    float* d_mhc_rsqrt_ = buf<float>(1);
    // One word per row, at the start of the row. The real buffer has the BF16 row there.
    struct NormRows {
        uint32_t* p;
        uint32_t& operator[](int r) const { return p[r]; }
        operator uint32_t*() const { return p; }
        __nv_bfloat16* operator+(size_t n) const { return reinterpret_cast<__nv_bfloat16*>(uintptr_t(1) << 40) + n; } // never read
    } d_x_norm_{buf<uint32_t>(1)};
    float *d_hc_mixes_ = buf<float>(24), *d_hc_post_ = buf<float>(4), *d_hc_comb_ = buf<float>(16), *d_pre_mix_a_ = buf<float>(4);
    float *d_pre_mix_b_ = buf<float>(4);
    __nv_bfloat16* d_h4_tmp_ = buf<__nv_bfloat16>(4 * H); // registers of the kernels that take h4 without a store
    int32_t *d_comp_topk_ = buf<int32_t>(kIndexTopK), *d_comp_topk_n_ = buf<int32_t>(1), *d_cand_count_ = buf<int32_t>(1);
    int32_t *d_slot_ids_ = buf<int32_t>(1), *d_positions_ = buf<int32_t>(1), *d_token_ids_ = buf<int32_t>(1);
    int32_t *d_router_eids_ = buf<int32_t>(kTopK), *d_active_exp_ = buf<int32_t>(1), *d_expert_offs_ = buf<int32_t>(1);
    int32_t *d_num_active_ = buf<int32_t>(1), *d_expert_rows_ = buf<int32_t>(kTopK), *d_tok_to_pairs_ = buf<int32_t>(kTopK);
    int32_t *d_pair_slot_ = buf<int32_t>(kTopK);
    float *d_router_rw_ = buf<float>(kTopK), *d_pair_rw_ = buf<float>(kTopK);
    struct { void bump_epoch() noexcept {} } cqsp64_inv_rope_cache_{};

private:
    size_t cap(int l) const { return tp2_cache_dir_.layer(uint32_t(l)).base_cap() + lends(l); }
    uint8_t* map_slots(int l) {
        void* p = mmap(nullptr, cap(l) * kSlot, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(p != MAP_FAILED);
        return static_cast<uint8_t*>(p);
    }
    // Maps the lent slots anew, so that nothing of an earlier loan is left in them.
    void protect(int l, int prot) {
        const size_t n = lends(l) * kSlot;
        if (n == 0u) return;
        uint8_t* const at = tp2_resident_cuda_ptrs_[size_t(l)] + tp2_cache_dir_.layer(uint32_t(l)).base_cap() * kSlot;
        CHECK(mmap(at, n, prot, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == at);
    }

    // Input of an attention, from the streams or from the fused step in front of it: `n` rows from row `first` on.
    // The streams and the pre-mix point at that row.
    void project(int layer, const __nv_bfloat16* h4, const float* pre_mix, int first, int n) {
        each_probe(n, [&](int r) {
            uint32_t x = uint32_t(layer);
            for (int k = 0; k < kHcMult; ++k) {
                for (int c : kCols) x = mix(x, h4[(size_t(r) * kHcMult + k) * H + c].bits);
                x = mix(x, bits(pre_mix[r * kHcMult + k]));
                d_hc_mixes_[size_t(first + r) * 24u + k] = real(mix(x, uint32_t(k)));
            }
            d_x_norm_[first + r] = x;
        });
    }
    // The writer encodes the index keys of a page again if the chunk starts inside it.
    void write_kv(int src, int ratio, const int32_t* pos, int M) {
        auto& key = kv.index_key[size_t(src)];
        const int first = pos[0] / ratio;
        for (int e = first / 64 * 64; e < first; ++e) key[size_t(e)] = mix(key[size_t(e)], 0xE4C0DEu);
        for (int r = 0; r < M; ++r) {
            if ((pos[r] + 1) % ratio != 0) continue;
            const uint32_t x = probed_sp(r, M) ? d_x_norm_[r] : uint32_t(pos[r]);
            kv.latent[size_t(src)][size_t(pos[r] / ratio)] = mix(x, 77u);
            key[size_t(pos[r] / ratio)] = mix(x, 78u);
        }
    }
};

#include "tp1_layer_major_host.inc"

} // namespace ds41::runtime

namespace {

using ds41::runtime::ForwardOutput;
using Runtime = ds41::runtime::Ds41Tp4Runtime;

// ---------------------------------------------------------------------------------------------------------------------

void test_switches_and_groups() {
    CHECK(lm::max_subchunks(1, nullptr, nullptr) == 4 && lm::max_subchunks(1, "", "") == 4 && lm::max_subchunks(1, "1", nullptr) == 4);
    CHECK(lm::max_subchunks(1, "0", nullptr) == 0 && lm::max_subchunks(1, "0", "8") == 0);
    CHECK(lm::max_subchunks(1, nullptr, "8") == 8 && lm::max_subchunks(1, nullptr, "2") == 2 && lm::max_subchunks(1, nullptr, "3") == 3);
    CHECK(lm::max_subchunks(1, nullptr, "1") == 2 && lm::max_subchunks(1, nullptr, "99") == 8);
    CHECK(lm::max_subchunks(1, nullptr, "x") == 4 && lm::max_subchunks(1, nullptr, "4x") == 4);
    // Two ranks have their own switch, which is off by default. More ranks never do it.
    CHECK(lm::max_subchunks(2, nullptr, nullptr) == 0 && lm::max_subchunks(2, "", "8") == 0 && lm::max_subchunks(2, "0", "8") == 0);
    CHECK(lm::max_subchunks(2, "1", nullptr) == 4 && lm::max_subchunks(2, "1", "x") == 4 && lm::max_subchunks(2, "1", "8") == 8);
    for (int w : {-1, 0, 3, 4, 8}) CHECK(lm::max_subchunks(w, "1", "8") == 0);
    setenv("DS41_TP2_LAYER_MAJOR", "1", 1);
    CHECK(lm::max_subchunks_from_env(2) == 4 && lm::max_subchunks_from_env(1) == 4 && lm::max_subchunks_from_env(4) == 0);
    unsetenv("DS41_TP2_LAYER_MAJOR");
    CHECK(lm::max_subchunks_from_env(2) == 0);
    setenv("DS41_TP1_LAYER_MAJOR", "0", 1);
    CHECK(lm::max_subchunks_from_env(1) == 0);
    unsetenv("DS41_TP1_LAYER_MAJOR");

    // Encoder sweeps of a whole prompt, and that every chunk ends where it ends alone.
    const auto sweeps = [](int total, int subs, int chunk = 8192) {
        int n = 0;
        for (int at = 0; at < total;) {
            const lm::Group g = lm::plan_group(total - at, chunk, subs);
            CHECK(g.count == 0 || (g.count >= 2 && g.count <= subs && g.size(g.count - 1) > lm::kDecoderTailRows));
            for (int s = 0; s < g.count; ++s) {
                CHECK(g.first(s) == s * chunk && g.size(s) == std::min(chunk, total - at - g.first(s)));
            }
            at += g.count > 0 ? g.rows() : std::min(chunk, total - at);
            CHECK(at <= total);
            ++n;
        }
        return n;
    };
    for (int total : {1, 2541, 8191, 8192}) {
        for (int subs : {0, 2, 4, 8}) CHECK(lm::plan_group(total, 8192, subs).count == 0);
    }
    CHECK(sweeps(32768, 0) == 4 && sweeps(32768, 4) == 1 && sweeps(32768, 8) == 1);
    CHECK(sweeps(16384, 4) == 1 && sweeps(65536, 0) == 8 && sweeps(65536, 4) == 2 && sweeps(65536, 8) == 1);
    CHECK(sweeps(131072, 4) == 4 && sweeps(131072, 8) == 2);
    CHECK(sweeps(262144, 0) == 32 && sweeps(262144, 4) == 8 && sweeps(262144, 8) == 4);
    // A short last chunk needs decoder rows of the chunk before it, so it runs alone.
    CHECK(lm::kDecoderTailRows == 2541);
    CHECK(lm::plan_group(8192 + 2541, 8192, 4).count == 0 && lm::plan_group(8192 + 2542, 8192, 4).count == 2);
    CHECK(lm::plan_group(8192 + 2542, 8192, 4).last_rows == 2542);
    CHECK(lm::plan_group(3 * 8192 + 100, 8192, 4).count == 3);
    // With the switch a short rest goes along, but not a single row and not behind chunks that already fill two groups.
    CHECK(lm::short_tail(1, nullptr) && lm::short_tail(1, "") && !lm::short_tail(1, "0") && lm::short_tail(1, "1"));
    for (const int ranks : {2, 3, 4}) CHECK(!lm::short_tail(ranks, nullptr) && !lm::short_tail(ranks, "1"));
    for (int rest = 0; rest <= 2600; ++rest) {
        const lm::Group g = lm::plan_group(8192 + rest, 8192, 4, true), old = lm::plan_group(8192 + rest, 8192, 4);
        CHECK(g.count == (rest >= 2 ? 2 : 0) && (rest < 2 || (g.rows() == 8192 + rest && g.last_rows == rest)));
        CHECK(g.two_tails() == (rest >= 2 && rest <= lm::kDecoderTailRows));
        CHECK(g.two_tails() || (g.count == old.count && g.last_rows == old.last_rows));
    }
    for (int full = 1; full <= 4; ++full) { // however many have room: nobody is lost, and the short rest is never cut
        for (int fit = 0; fit <= full + 1; fit += fit ? 1 : 2) {
            int left = full * 8192 + 100, groups = 0;
            while (left > 0) {
                lm::Group g = lm::plan_group(left, 8192, 4, true);
                if (g.two_tails()) g = lm::leave_last(g, std::min(fit, g.count));
                CHECK(g.count == 0 || g.count >= 2);
                left -= g.count > 0 ? g.rows() : std::min(left, 8192);
                CHECK(left >= 0 && (left == 0 || left % 8192 == 100));
                ++groups;
            }
            CHECK(groups == (fit >= full + 1 ? 1 : 2));
        }
    }
    CHECK(lm::plan_group(4 * 8192 + 100, 8192, 4, true).count == 5 && lm::plan_group(8 * 8192 + 100, 8192, 8, true).count == 5);
    CHECK(lm::plan_group(5 * 8192 + 100, 8192, 4, true).count == 3 && !lm::plan_group(5 * 8192, 8192, 4, true).two_tails());
    CHECK(lm::plan_group(5000, 2048, 4).count == 0); // chunks shorter than the tail
}

// Every prompt from one chunk of 16K to 1M rows: which chunks go together, and that this costs no more than four at a time.
void test_every_length() {
    constexpr int kRows = 16384, kLongest = 1048576, kTail = lm::kDecoderTailRows;
    using Line = std::pair<int, double>;
    const auto on = [](const auto& t, int rows) {
        size_t i = 1;
        while (t[i].first < rows) ++i;
        return t[i - 1].second + (t[i].second - t[i - 1].second) * (rows - t[i - 1].first) / (t[i].first - t[i - 1].first);
    };
    // Seconds of a sweep over L0..L19, one GB10, natural text (25 December 2026). The last chunks of a prompt with a short rest
    // share all 40 layers: that pass without the 4.5 s of L20..L39, which every prompt needs once.
    static constexpr Line kSweep[] = {{0, 5.2}, {2001, 5.55}, {7638, 6.51}, {13713, 7.27}, {19461, 7.93}, {31840, 9.49}, {64900, 14.08},
                                      {73174, 15.35}, {79249, 16.56}, {84997, 17.5}, {97214, 19.95}, {98304, 20.27}};
    static constexpr double kShared[] = {0.0, 8.0, 10.15, 13.0, 17.7}; // by full chunks
    // Four chunks, then the rest: the rule up to v0.19.0.
    const auto four = [](int left) {
        const int full = std::min(left / kRows, 4), rest = left - full * kRows;
        return left <= kRows ? left : (full < 4 && rest > kTail) || (rest >= 2 && rest <= kTail) ? left : full * kRows;
    };
    const auto pass_s = [&](int rows, int left) {
        const int rest = rows % kRows;
        return rows == left && rows > kRows && rest >= 2 && rest <= kTail ? kShared[rows / kRows] : on(kSweep, rows);
    };
    std::vector<double> old_s(kLongest + 1), new_s(kLongest + 1);
    double saved = 0.0, lost = 0.0;
    for (int most : {2, 3, 4, 5, 6, 8}) {
        for (bool tail : {false, true}) {
            bool ok = true;
            for (int left = 1; left <= kLongest; ++left) {
                const lm::Group g = lm::plan_group(left, kRows, most, tail);
                const int full = left / kRows, rest = left % kRows, rows = g.count > 0 ? g.rows() : std::min(left, kRows);
                ok &= rows <= left && (rows == left || rows % kRows == 0) && g.count <= lm::kMaxSubchunks;
                // Only a rest of 2 to kTail rows shares a pass with full chunks, and only with up to four.
                const bool short_rest = tail && rest >= 2 && rest <= kTail && full > 0;
                const bool together = short_rest && full <= std::min(most, lm::kTailChunks);
                ok &= g.two_tails() == together && (!together || rows == left);
                if (short_rest && !together) {
                    int with_rest = full, sweeps = 0; // full chunks in the last pass, and the sweeps before it
                    for (; with_rest > std::min(most, lm::kTailChunks); ++sweeps) {
                        const int count = lm::plan_group(with_rest * kRows + rest, kRows, most, true).count;
                        if (count < 2 || count > most) { ok = false; break; }
                        with_rest -= count;
                    }
                    ok &= with_rest >= (most < 3 ? 1 : 2);
                    const int fit = std::min(most, lm::kTailChunks);
                    ok &= sweeps == (full - fit + most - 1) / most; // no sweep more than needed
                } else if (!together) {
                    const int chunks = full + (rest > kTail), sweeps = (chunks + most - 1) / most;
                    const int first = chunks < 2 ? 0 : (chunks + sweeps - 1) / sweeps, after = chunks - first;
                    ok &= g.count == first && first <= most;
                    // One sweep less for the others, and the sizes differ by one chunk at most.
                    if (sweeps > 1) ok &= (after + most - 1) / most == sweeps - 1 && after >= (sweeps - 1) * (first - 1) && after <= (sweeps - 1) * first;
                }
                if ((most != lm::kDefaultSubchunks && most != 6) || !tail) continue;
                const auto at = static_cast<size_t>(left);
                old_s[at] = pass_s(four(left), left) + old_s[at - static_cast<size_t>(four(left))];
                new_s[at] = pass_s(rows, left) + new_s[at - static_cast<size_t>(rows)];
                (new_s[at] <= old_s[at] ? saved : lost) = std::max(new_s[at] <= old_s[at] ? saved : lost, std::abs(new_s[at] - old_s[at]));
            }
            CHECK(ok);
        }
    }
    CHECK(lost < 0.01 && saved > 4.0); // the two with a rest and seven full chunks were measured: 32.0 s as 4 + 3, 32.6 s as 5 + 2
    // The default: 3 + 2, 3 + 3, 4 + 3, 4 + 4 and 3 + 3 + 3 chunks. After the first ones a new request gets its turn.
    const auto four_most = [](int left) { return lm::plan_group(left, kRows, lm::kDefaultSubchunks, true).count; };
    CHECK(four_most(65536) == 4 && four_most(73165) == 3 && four_most(97447) == 3 && four_most(114688) == 4 && four_most(131072) == 4 &&
          four_most(147456) == 3);
    CHECK(four_most(65536 + kTail) == 5 && four_most(81920 + 1093) == 3 && four_most(131072 + 100) == 4); // 4 + (4 + rest)
    const auto n = [](int left) { return lm::plan_group(left, kRows, 6, true).count; };
    CHECK(n(65536) == 4 && n(65536 + kTail) == 5 && n(76000) == 5 && n(98304) == 6 && n(98304 + kTail + 1) == 4);
    // 3 + (2 + rest), 4 + (2 + rest), 4 + (3 + rest), 5 + (3 + rest), 6 + (3 + rest). A single row runs alone behind all others.
    CHECK(n(81920 + 1093) == 3 && n(98304 + 429) == 4 && n(114688 + 1491) == 4 && n(131072 + kTail) == 5 && n(147456 + 100) == 6);
    CHECK(n(163840 + 100) == 6 && n(65536 + 100) == 5); // 6 + (4 + rest)
    CHECK(n(65536 + 1) == 4 && n(98304 + 1) == 6 && n(114688 + 1) == 4 && n(kRows + 1) == 0 && n(kRows + 2) == 2);
    CHECK(n(131072) == 4 && n(140000) == 5 && n(163840) == 5 && n(196608) == 6 && n(262144) == 6);
}

std::array<uint32_t, ds41::kNumLayers> lendable_of_default_pool() {
    std::array<uint32_t, ds41::kNumLayers> n{};
    for (int i = 0; i < 5; ++i) n[size_t(35 + i)] = lm::lendable_slots(Runtime::kLenderCaps[size_t(i)], 0u);
    return n;
}

void test_loan_plan() {
    CHECK(lm::lendable_slots(130u, 0u) == 65u && lm::lendable_slots(130u, 100u) == 30u && lm::lendable_slots(10u, 12u) == 0u);
    const auto lendable = lendable_of_default_pool();
    auto tight = lendable;
    const auto check = [](const lm::Loan& loan, int frames, int rows, uint64_t slot,
                          const std::array<uint32_t, ds41::kNumLayers>& lendable, int ranks = 1, bool engram = false) {
        CHECK(loan.frames == frames && loan.rows == rows);
        // No two buffers overlap, all are aligned and inside the slots of their layer.
        struct Span { int layer; size_t from, to; };
        std::vector<Span> spans;
        size_t bytes = 0u;
        for (int f = 0; f < frames; ++f) {
            for (int b = 0; b < lm::kNumBuffers; ++b) {
                const lm::Place& p = loan.at[size_t(f)][size_t(b)];
                CHECK((p.layer >= 0) == lm::borrowed(f, b, engram));
                if (p.layer < 0) continue;
                CHECK(p.layer >= lm::kLowestLender && p.layer < ds41::kNumLayers && p.offset % lm::kBufferAlign == 0u);
                const Span s{p.layer, p.offset, p.offset + lm::buffer_bytes(b, rows, ranks)};
                CHECK(s.to <= loan.slots[size_t(p.layer)] * slot);
                for (const Span& o : spans) CHECK(o.layer != s.layer || o.to <= s.from || s.to <= o.from);
                spans.push_back(s);
                bytes += s.to - s.from;
            }
        }
        for (int l = 0; l < ds41::kNumLayers; ++l) {
            CHECK(loan.slots[size_t(l)] <= lendable[size_t(l)]);
            CHECK(l >= lm::kLowestLender || loan.slots[size_t(l)] == 0u);
        }
        CHECK(loan.total_slots() * slot >= bytes);
        std::printf("  %d x %5d rows: %6.1f MiB in %3u slots, L28..L39 =", frames, rows, double(bytes) / 1048576.0, loan.total_slots());
        for (int l = lm::kLowestLender; l < ds41::kNumLayers; ++l) std::printf(" %u", loan.slots[size_t(l)]);
        std::printf("\n");
    };
    for (int frames = 2; frames <= 8; ++frames) {
        check(lm::plan_loan(frames, 8192, Runtime::kSlot, lendable), frames, 8192, Runtime::kSlot, lendable);
    }
    // Chunks of 16K, the default: four of them, 64K rows per sweep, fit in L35..L39 with raw and with compact slots.
    // With fewer slots the group gets smaller. Eight chunks need the layers down to L28 as well.
    for (const uint64_t slot : {Runtime::kSlot, uint64_t{18100224}}) {
        for (const auto& [cap, four, eight] : {std::array<int, 3>{80, 3, 3}, {100, 4, 4}, {123, 4, 5}, {139, 4, 5}}) {
            std::array<uint32_t, ds41::kNumLayers> n{};
            for (int l = lm::kFirstLender; l < ds41::kNumLayers; ++l) n[size_t(l)] = lm::lendable_slots(uint32_t(cap), 0u);
            check(lm::plan_largest_loan(4, 16384, slot, n), four, 16384, slot, n);
            check(lm::plan_largest_loan(8, 16384, slot, n), eight, 16384, slot, n);
            for (int l = lm::kLowestLender; l < lm::kFirstLender; ++l) n[size_t(l)] = lm::lendable_slots(uint32_t(cap), 0u);
            const lm::Loan same = lm::plan_loan(four, 16384, slot, n);
            CHECK(same.frames == four && std::all_of(same.slots.begin(), same.slots.begin() + lm::kFirstLender, [](uint32_t s) { return s == 0u; }));
            check(lm::plan_largest_loan(8, 16384, slot, n), 8, 16384, slot, n);
        }
    }
    // DS41_PREFILL_COPY_COLD: whole slots behind the frames of a layer, and no more than the layers can lend.
    for (const uint32_t cap : {80u, 100u, 126u}) for (const uint32_t want : {1u, 16u, 48u}) for (const int chunks : {2, 4}) {
        std::array<uint32_t, ds41::kNumLayers> n{};
        for (int l = lm::kLowestLender; l < ds41::kNumLayers; ++l) n[size_t(l)] = lm::lendable_slots(cap, 0u);
        const lm::Loan plain = lm::plan_largest_loan(chunks, 16384, 18100224u, n);
        lm::Loan more = plain;
        const uint32_t added = lm::add_whole_slots(more, want, n);
        uint32_t whole = 0u, room = 0u;
        for (size_t l = 0; l < n.size(); ++l) {
            CHECK(more.slots[l] == plain.slots[l] + more.whole[l] && more.slots[l] <= n[l] && plain.whole[l] == 0u);
            CHECK(more.whole[l] == 0u || plain.slots[l] > 0u || int(l) >= lm::kFirstLender);
            for (const auto& frame : more.at) for (const lm::Place& p : frame) CHECK(p.layer != int(l) || p.offset < plain.slots[l] * 18100224u);
            whole += more.whole[l];
            if (plain.slots[l] > 0u || int(l) >= lm::kFirstLender) room += n[l] - plain.slots[l];
        }
        CHECK(more.frames >= 2 && added == whole && added == std::min(want, room) && more.rows == plain.rows);
    }
    {
        lm::Loan none;
        CHECK(lm::add_whole_slots(none, 24u, lendable) == 0u && none.total_slots() == 0u); // no frames, no loan
    }
    CHECK(lm::copy_slots(1, nullptr) == lm::kCopySlots && lm::copy_slots(1, "") == lm::kCopySlots && lm::copy_slots(1, "1") == lm::kCopySlots);
    CHECK(lm::copy_slots(1, "0") == 0 && lm::copy_slots(2, nullptr) == 0 && lm::copy_slots(4, nullptr) == 0);
    CHECK(lm::copy_slots(1, "12") == 12 && lm::copy_slots(1, "900") == lm::kMaxCopySlots && lm::copy_slots(1, "-3") == 0);
    CHECK(lm::copy_slots(1, "4294967297") == lm::kMaxCopySlots && lm::copy_slots(1, "99999999999999999999") == lm::kMaxCopySlots);
    CHECK(lm::copy_slots(2, "1") == 0 && lm::copy_slots(4, "24") == 0);
    CHECK(lm::engram_ahead(nullptr) == 0 && lm::engram_ahead("1") == 1 && lm::engram_ahead("2") == 2 && lm::engram_ahead("7") == 2);
    for (int l = lm::kLowestLender; l < ds41::kNumLayers; ++l) tight[size_t(l)] = 65u;
    for (const int frames : {2, 4, 8}) {
        check(lm::plan_loan(frames, 16384, Runtime::kSlot, tight, 1, true), frames, 16384, Runtime::kSlot, tight, 1, true);
    }
    // Two ranks: half slots, twice as many of them, and streams for half the rows.
    CHECK(lm::buffer_rows(lm::kH4b, 16384, 2) == 8192 && lm::buffer_rows(lm::kMoeOut, 16384, 2) == 16384);
    CHECK(lm::buffer_rows(lm::kH4b, 2543, 2) == 1272 && lm::buffer_rows(lm::kH4b, 2543, 1) == 2543);
    for (const auto& [cap, most] : {std::array<int, 2>{90, 2}, {200, 5}, {268, 8}, {300, 8}}) {
        std::array<uint32_t, ds41::kNumLayers> n{};
        for (int l = lm::kFirstLender; l < ds41::kNumLayers; ++l) n[size_t(l)] = lm::lendable_slots(uint32_t(cap), 0u);
        check(lm::plan_largest_loan(8, 16384, 9048064u, n, 2), most, 16384, 9048064u, n, 2);
        check(lm::plan_largest_loan(4, 16384, 9048064u, n, 2), std::min(most, 4), 16384, 9048064u, n, 2);
    }
    {
        const lm::Group g{4, 16384, 16384};
        const lm::Loan  a = lm::plan_loan(4, 8192, Runtime::kSlot, lendable), b = lm::plan_loan(3, 8192, Runtime::kSlot, lendable);
        const uint64_t tag = lm::agreement_tag(g, 0, a);
        CHECK(tag != 0u && tag == lm::agreement_tag(g, 0, a) && tag != lm::agreement_tag(g, 0, b));
        CHECK(tag != lm::agreement_tag(g, 16384, a) && tag != lm::agreement_tag(lm::Group{4, 16384, 16383}, 0, a));
    }
    CHECK(lm::plan_group(65536, 16384, 4).rows() == 65536 && lm::plan_group(65536, 16384, 3).count == 2);
    // Less room gives fewer chunks, and none below two.
    tight = lendable;
    CHECK(lm::plan_largest_loan(4, 8192, Runtime::kSlot, tight).frames == 4);
    CHECK(lm::plan_largest_loan(8, 8192, Runtime::kSlot, tight).frames == 8);
    for (int l = lm::kFirstLender; l < ds41::kNumLayers; ++l) tight[size_t(l)] = 18u;
    const int fewer = lm::plan_largest_loan(8, 8192, Runtime::kSlot, tight).frames;
    CHECK(fewer >= 2 && fewer < 4);
    CHECK(lm::plan_largest_loan(8, 8192, Runtime::kSlot, {}).frames == 0);
    CHECK(lm::plan_loan(9, 8192, Runtime::kSlot, lendable).frames == 0);
}

// ---------------------------------------------------------------------------------------------------------------------

void test_lending() {
    Runtime rt(4);
    auto& dir = rt.tp2_cache_dir_;
    std::array<std::array<int32_t, ds41::tp2::kNumExperts>, ds41::kNumLayers> before{};
    for (int l = 0; l < ds41::kNumLayers; ++l) {
        for (int e = 0; e < int(ds41::tp2::kNumExperts); ++e) before[size_t(l)][size_t(e)] = dir.layer(uint32_t(l)).slot_of(uint16_t(e));
    }
    const lm::Loan loan = lm::plan_loan(4, 8192, Runtime::kSlot, lendable_of_default_pool());
    std::vector<ds41::tp2::EvictedLoanSlot> evicted;
    CHECK(dir.lend_slots(loan.slots, evicted) && evicted.size() == loan.total_slots());
    std::vector<ds41::tp2::EvictedLoanSlot> again;
    CHECK(!dir.lend_slots(loan.slots, again) && again.empty()); // one loan at a time
    const auto check_residents = [&](bool lent) {
        for (int l = 0; l < ds41::kNumLayers; ++l) {
            const auto& d = dir.layer(uint32_t(l));
            const uint32_t cap = d.base_cap() + d.lent_cap(), kept = cap - loan.slots[size_t(l)];
            CHECK(d.lent_cap() == (lent ? loan.slots[size_t(l)] : 0u));
            for (int e = 0; e < int(ds41::tp2::kNumExperts); ++e) {
                const int32_t was = before[size_t(l)][size_t(e)];
                CHECK(d.slot_of(uint16_t(e)) == (was >= int32_t(kept) ? ds41::tp2::kNotResident : was));
            }
        }
    };
    check_residents(true);
    CHECK(dir.fewest_residents() == ds41::tp2::kNumExperts); // every slot that is left has an expert
    CHECK(!dir.layer_mut(39).expand_loan(1u)); // no loan in both directions
    dir.return_slots();
    check_residents(false); // the slots are back and empty, the others never moved
    uint32_t fewest = ds41::tp2::kNumExperts;
    for (uint32_t l = 0u; l < uint32_t(ds41::kNumLayers); ++l) {
        if (loan.slots[l] > 0u) fewest = std::min(fewest, dir.layer(l).base_cap() - loan.slots[l]);
    }
    CHECK(fewest < ds41::tp2::kNumExperts && dir.fewest_residents() == fewest);

    // A pinned slot is never lent, and one layer that cannot lend stops the whole loan.
    ds41::tp2::Tp2ExpertCacheConfig cfg{};
    cfg.world_size = 1u;
    cfg.expert_slot_bytes = Runtime::kSlot;
    cfg.has_explicit_layer_caps = true;
    cfg.explicit_layer_caps.fill(130u);
    cfg.explicit_pin = 120u;
    ds41::tp2::Tp2ExpertCacheDir pinned;
    CHECK(pinned.init(cfg) && pinned.layer(39).pin_count() == 120u);
    std::array<uint32_t, ds41::kNumLayers> ask{};
    ask[38] = 5u;
    ask[39] = 11u;
    CHECK(!pinned.lend_slots(ask, evicted) && evicted.empty() && pinned.layer(38).lent_cap() == 0u);
    ask[39] = 10u;
    CHECK(pinned.lend_slots(ask, evicted) && evicted.size() == 15u);
}

// The real proxy: experts of lent slots are cold, the slots are not written while they are lent, and they fill again.
void test_lending_with_proxy() {
    const Ds41ExpbIndex idx = make_full_index();
    SimPool pool(false);
    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir cache;
    std::string err;
    uint64_t digest = 0ULL;
    CHECK(sa::preload_mode_a_residency_from_expb(idx, pool.caps(), 4096u, pool.engine, pool.backing, *table, cache, digest,
                                                 host_copy, &err));
    constexpr uint32_t L = SimPool::kLayer;
    Tp2DoorbellAbi db{};
    db.reset();
    Tp2NvmeProxyConfig cfg{};
    cfg.pin_cpu = -1;
    Tp2NvmeProxy proxy;
    CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get()));
    CHECK(proxy.start());

    std::array<uint32_t, kNumLayers> ask{};
    ask[L] = 2u;
    const uint16_t gone[2] = {cache.layer(L).eid_of_slot(2u), cache.layer(L).eid_of_slot(3u)};
    CHECK(proxy.lend_resident_slots(ask) && !proxy.lend_resident_slots(ask));
    for (uint16_t e = 0u; e < SimPool::kCap; ++e) {
        const bool lent = e == gone[0] || e == gone[1];
        CHECK((table->load_hot_ptr_acquire(L, e) == nullptr) == lent && cache.layer(L).is_resident(e) == !lent);
    }
    uint8_t* const mem = pool.backing.resident_slot_ptr(L, 2u);
    const size_t   n   = 2u * pool.backing.resident_slot_stride();
    std::memset(mem, 0xA5, n);
    // A cold expert that arrives now takes one of the two slots that are left.
    const uint16_t other = 200u;
    CHECK(proxy.submit_and_wait_layer(L, &other, 1u, 1u, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
    CHECK(std::all_of(mem, mem + n, [](uint8_t b) { return b == 0xA5; }));
    CHECK(cache.layer(L).slot_of(other) < 2);

    proxy.return_resident_slots();
    CHECK(cache.layer(L).base_cap() == SimPool::kCap && cache.layer(L).eid_of_slot(2u) == ds41::tp2::kInvalidExpert);
    CHECK(cache.fewest_residents() == SimPool::kCap - 2u);
    CHECK(proxy.submit_and_wait_layer(L, gone, 2u, 2u, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
    CHECK(cache.fewest_residents() == SimPool::kCap - 2u); // the same for a whole pass
    proxy.count_residents();
    CHECK(cache.fewest_residents() == ds41::tp2::kNumExperts);
    for (const uint16_t e : gone) {
        const uint8_t* const ref = table->load_hot_ptr_acquire(L, e);
        CHECK(ref != nullptr && cache.layer(L).slot_of(e) >= 2 && slot_matches_blob(ref, pool.file.of(L, e)));
    }
    CHECK(proxy.fault_code() == NvmeFaultCode::None);
    proxy.stop();
}

// ---------------------------------------------------------------------------------------------------------------------

struct Result {
    ds41::runtime::KvState kv;
    std::vector<uint32_t>  sampled;
    std::array<int, ds41::kNumLayers> sweeps{}, cold_reads{};
    uint64_t fallbacks = 0;
    bool     alone = false;
    int      loans = 0, wasted = 0, one_passes = 0, directs = 0, copy_writes = 0;
};

int32_t token_at(int pos) { return int32_t(mix(uint32_t(pos), 4242u) >> 8); }

// The prefill loop of the engine: rows [from, total) of a prompt, groups of at most `subs` chunks.
// `series`: the Engram rows of all chunks are read ahead.
Result run(int from, int total, int subs, const std::function<void(Runtime&)>& change = {}, int rank = 0, Link* link = nullptr,
           bool series = false) {
    const auto own = std::make_unique<Runtime>(subs, rank, link); // too large for the stack of a thread
    Runtime& rt = *own;
    if (change) change(rt);
    bool armed = true;
    int prefetched = 0, wanted = 0, finished = 0;
    rt.engram_.start_prefetch_layer = [&](int layer, const int32_t* s, const int32_t* t, const int32_t* p, int rows) {
        CHECK(rt.engram_ahead == (std::array<int, 3>{})); // the rows before are on the GPU, so the buffers are free
        CHECK(std::exchange(armed, link == nullptr)); // and with two ranks the exchange of those rows had started
        CHECK(s[rows - 1] == kPromptSlot && t[rows - 1] == token_at(p[rows - 1]));
        rt.engram_ahead = {layer, p[0], rows};
        return ++prefetched > 0;
    };
    if (series) {
        rt.engram_.start_prefetch_series = [&](const ds41::runtime::EngramSeriesChunk* c, int n) {
            CHECK(rt.engram_series.empty());
            rt.engram_series.assign(c, c + n);
            for (int s = 0; s + 1 < n; ++s) rt.fill_engram(ds41::kEngramLayers[0], c[s], c[s].positions[0]);
            return true;
        };
    }
    rt.engram_.arm_async_prefill_roce = [&](bool on, bool first, bool second) {
        CHECK(link != nullptr && on && !armed && first == (rt.engram_ahead[0] == ds41::kEngramLayers[0]) && second == !first);
        armed = true;
    };
    rt.engram_.finish_prefetch = [&] {
        if (!rt.engram_series.empty()) { // before the slots go back
            CHECK(rt.engram_series_uses == ds41::kNumEngramLayers * int(rt.engram_series.size()));
            CHECK(rt.lends(ds41::kNumLayers - 1) != 0u);
            rt.engram_series.clear();
            rt.engram_series_uses = 0;
            return;
        }
        ++finished;
    };
    ForwardOutput out{};
    std::string err;
    for (int at = from; at < total;) {
        // The first rank decides, the other one gets the group with the command.
        int most = rt.tp1_layer_major_subchunks(kChunk);
        if (link != nullptr) {
            const int mine = most;
            link->exchange(rank, 9u, &mine, [&](const void* p) { most = rank == 0 ? mine : *static_cast<const int*>(p); });
        }
        const lm::Group g = lm::plan_group(total - at, kChunk, most);
        CHECK(subs != 0 || g.count == 0);
        const int M = g.count > 0 ? g.rows() : std::min(kChunk, total - at);
        std::vector<int32_t> slots(size_t(M), kPromptSlot), tokens(static_cast<size_t>(M)), pos(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
            pos[size_t(m)]    = at + m;
            tokens[size_t(m)] = token_at(at + m);
        }
        out.skip_lm_head          = at + M < total;
        out.lm_head_last_row_only = !out.skip_lm_head;
        const int loans = rt.tp2_proxy_.loans;
        const bool ok = g.count > 0
            ? rt.forward_tokens_tp1_layer_major(slots.data(), tokens.data(), pos.data(), g, nullptr, &out, &err, uint32_t(total))
            : rt.forward_tokens(slots.data(), tokens.data(), pos.data(), M, nullptr, &out, nullptr, nullptr, &err, uint32_t(total));
        if (!ok) std::fprintf(stderr, "forward: %s\n", err.c_str());
        CHECK(ok);
        // The host arrays die here, whatever the stream still has to do.
        for (auto* v : {&slots, &tokens, &pos}) std::fill(v->begin(), v->end(), -1);
        for (int l = 0; l < ds41::kNumLayers; ++l) CHECK(rt.lends(l) == 0u);
        CHECK(!rt.forward_is_prefill_ && rt.inline_win_p0_ == -1 && rt.tp1_lm_frame_ == nullptr && rt.tp2_copy_refs_.empty());
        if (rt.tp2_proxy_.loans > loans && !series) wanted += ds41::kNumEngramLayers * g.count; // the group shared its sweeps
        CHECK(prefetched == wanted);
        at += M;
    }
    CHECK(cudaStreamSynchronize(rt.stream_) == cudaSuccess && finished == rt.tp2_proxy_.loans);
    CHECK(rt.kv_pool_.resets == 0 && !rt.nvme_faulted && !rt.quarantined);
    Result r;
    r.kv        = std::move(rt.kv);
    r.sampled   = out.sampled;
    r.sweeps    = rt.sweeps;
    r.cold_reads = rt.cold_reads;
    r.fallbacks = rt.tp1_lm_fallbacks_;
    r.alone     = rt.tp2_alone_;
    r.loans     = rt.tp2_proxy_.loans;
    r.wasted    = rt.wasted_prestreams;
    r.copy_writes = rt.copy_writes;
    r.one_passes = rt.one_passes;
    r.directs    = rt.directs;
    CHECK(!rt.tp1_lm_one_pass_);
    return r;
}

// Both ranks of two. They must end with the same KV state and output.
Result run2(int from, int total, int subs, const std::function<void(Runtime&, int)>& change = {}) {
    Link link;
    std::array<Result, 2> r;
    const auto one = [&](int rank) {
        r[size_t(rank)] = run(from, total, subs, [&](Runtime& rt) { if (change) change(rt, rank); }, rank, &link);
    };
    std::thread other(one, 1);
    one(0);
    other.join();
    CHECK(r[0].kv == r[1].kv && r[0].sampled == r[1].sampled && r[0].sweeps == r[1].sweeps && r[0].loans == r[1].loans);
    CHECK(r[0].cold_reads == r[1].cold_reads && r[0].fallbacks == r[1].fallbacks);
    return r[0];
}

void test_bits(int ranks) {
    const auto run_all = [&](int from, int total, int subs) { return ranks == 2 ? run2(from, total, subs) : run(from, total, subs); };
    struct Case { int from, total, subs, sweeps; };
    const Case cases[] = {
        {0, 2 * kChunk, 2, 1},
        {0, 4 * kChunk, 4, 1},                     // the shape of 32K with chunks of 8K
        {0, 8 * kChunk, 4, 2},                     // 64K in two groups
        {0, 8 * kChunk, 8, 1},                     // 64K in one group
        {0, 3 * kChunk + 2600, 4, 1},              // a shorter last chunk
        {0, 4 * kChunk + 700, 4, 2},               // a last chunk that needs rows of the chunk before it
        {0, 9 * kChunk + 5, 8, 3},                 // two chunks left over, too short for a group
        {128, 128 + 4 * kChunk, 4, 1},             // behind a cached prefix
        {1000 + 37, 1000 + 37 + 4 * kChunk, 4, 1}, // that ends inside a KV page, at an odd position
    };
    for (const Case& c : cases) {
        const Result off = run_all(c.from, c.total, 0), on = run_all(c.from, c.total, c.subs);
        if (ranks == 1) {
            const Result ahead = run(c.from, c.total, c.subs, {}, 0, nullptr, /*series=*/true);
            CHECK(ahead.sampled == on.sampled && ahead.kv == on.kv && ahead.loans == on.loans && ahead.fallbacks == 0u);
            const Result copy = run(c.from, c.total, c.subs, [](Runtime& rt) { rt.tp2_copy_slots_ = 24; }, 0, nullptr, true);
            CHECK(copy.sampled == on.sampled && copy.kv == on.kv && copy.loans == on.loans && copy.fallbacks == 0u);
            CHECK(on.copy_writes == 0 && copy.copy_writes == 24 * lm::kEncoderLayers * copy.loans);
            // Without joined launches nothing would read the copies, so the pass borrows no slots for them.
            const Result apart = run(c.from, c.total, c.subs, [](Runtime& rt) { rt.tp2_copy_slots_ = 24; rt.tp2_join_on_ = false; }, 0, nullptr, true);
            CHECK(apart.sampled == on.sampled && apart.kv == on.kv && apart.loans == on.loans && apart.copy_writes == 0);
        }
        CHECK(off.sampled.size() == 1u && off.sampled == on.sampled);
        CHECK(off.kv == on.kv);
        CHECK(off.loans == 0 && on.loans > 0 && on.fallbacks == 0u);
        CHECK(on.wasted == off.wasted);
        const int chunks = (c.total - c.from + kChunk - 1) / kChunk;
        int reads_off = 0, reads_on = 0;
        for (int l = 0; l < lm::kEncoderLayers; ++l) {
            CHECK(off.sweeps[size_t(l)] == chunks && on.sweeps[size_t(l)] == c.sweeps);
            reads_off += off.cold_reads[size_t(l)];
            reads_on  += on.cold_reads[size_t(l)];
        }
        CHECK(reads_on < reads_off);
        std::printf("  %d ranks, rows %5d..%5d, %d per group: same bits, %3d -> %2d sweeps, %5d -> %5d cold experts read\n",
                    ranks, c.from, c.total, c.subs, chunks * lm::kEncoderLayers, c.sweeps * lm::kEncoderLayers, reads_off, reads_on);
    }
    // The comparison can fail: one other token changes the state.
    CHECK(!(run_all(0, 2 * kChunk, 0).kv == run_all(1, 2 * kChunk + 1, 0).kv));
}

// If one rank cannot take the group, both run the chunks one by one.
// DS41_PREFILL_MHC_W1: the input of the experts straight in the frame, and h4 updated once per layer. The buffers that
// this leaves stale get junk. Chunks with few rows, the first layer and those behind Engram keep the old order.
void test_mhc_w1() {
    const auto with = [](int mask, bool stale = false) {
        return [=](Runtime& rt) { rt.mhc_mask = ds41::prefill_p21b::parse_mhc_w1(std::to_string(mask).c_str()), rt.stale_h4 = stale; };
    };
    struct Case { int from, total, large; }; // `large`: chunks of 1,024 rows and more that share their sweeps
    for (const Case& c : {Case{0, 2 * kChunk, 2}, Case{0, 4 * kChunk, 4}, Case{0, 3 * kChunk + 2600, 4}, Case{0, 3 * kChunk + 700, 3},
                          Case{1037, 1037 + 4 * kChunk, 4}}) {
        const Result off = run(c.from, c.total, 0);
        for (int mask : {0, 1, 2, 3, 4, 5, 7, 15}) {
            const Result on = run(c.from, c.total, 4, with(mask));
            CHECK(on.kv == off.kv && on.sampled == off.sampled && on.loans == 1 && on.fallbacks == 0u);
            CHECK(on.directs == (mask & 2 ? c.large * lm::kEncoderLayers : 0));
            CHECK(on.one_passes == ((mask & 5) == 5 ? c.large * (lm::kEncoderLayers - 1 - ds41::kNumEngramLayers) : 0));
        }
    }
    // The junk is seen: a one-pass attention that reads the shared h4 gives other bits.
    const Result off = run(0, 4 * kChunk, 0), bad = run(0, 4 * kChunk, 4, with(7, true));
    CHECK(!(bad.kv == off.kv) && bad.sampled != off.sampled);
    // No effect with two ranks.
    const Result two = run2(0, 4 * kChunk, 4), same = run2(0, 4 * kChunk, 4, [](Runtime& rt, int) { rt.mhc_mask = 15; });
    CHECK(same.kv == two.kv && same.sampled == two.sampled && same.directs == 0 && same.one_passes == 0);
}

void test_two_ranks_agree() {
    const int total = 4 * kChunk;
    const Result off = run2(0, total, 0);
    const std::pair<const char*, std::function<void(Runtime&)>> cases[] = {
        {"switch", [](Runtime& r) { r.tp1_lm_subs_ = 0; }},
        {"GLP", [](Runtime& r) { r.glp_layer = 12; }},
        {"bank", [](Runtime& r) { r.tp2_prefill_bank_slots_ = 0; }},
        {"attention", [](Runtime& r) { r.cqsp64 = false; }},
        {"gather", [](Runtime& r) { r.enc_cqsp64_needs_lazy_gather_ = true; }},
        {"other slots", [](Runtime& r) { r.tp2_resident_from_carveout_[38] = true; }}, // both could, but not the same way
    };
    for (const auto& [name, change] : cases) {
        for (int who = 0; who < 2; ++who) {
            if (who == 0 && std::string(name) == "switch") continue; // then nobody asks
            const Result r = run2(0, total, 4, [&, &fn = change](Runtime& rt, int rank) {
                rt.tp2_alone_ = rank == 0; // the command of a group does not tell the other rank
                if (rank == who) fn(rt);
            });
            CHECK(!r.alone);
            if (r.fallbacks != 1u || r.loans != 0) std::fprintf(stderr, "case %s\n", name);
            CHECK(r.fallbacks == 1u && r.loans == 0 && r.kv == off.kv && r.sampled == off.sampled);
        }
    }
    CHECK(run2(0, total, 4, [](Runtime& rt, int) { rt.tp2_alone_ = true; }).alone); // no fallback, nothing to change
    const Result one = run(0, total, 4, [](Runtime& rt) { rt.tp2_alone_ = true; rt.glp_layer = 12; });
    CHECK(one.fallbacks == 1u && one.alone); // one rank has nobody to tell
    // Each rank with its own half of the shared expert.
    const auto halves = [](Runtime& rt, int) { for (auto& w : rt.layers_) w.shared_replicated = false; };
    const Result a = run2(0, total, 0, halves), b = run2(0, total, 4, halves);
    CHECK(a.kv == b.kv && a.sampled == b.sampled && b.loans == 1 && !(a.kv == off.kv));

    // A vote that fails, or a rank that cannot keep its word, ends the prefill. Nothing has started then.
    const lm::Group g{4, kChunk, kChunk};
    std::vector<int32_t> slots(size_t(total), 0), pos(static_cast<size_t>(total));
    std::iota(pos.begin(), pos.end(), 0);
    ForwardOutput out{};
    out.lm_head_last_row_only = true;
    for (const bool vote : {true, false}) {
        Link link;
        const auto one = [&](int rank) {
            const auto own = std::make_unique<Runtime>(4, rank, &link);
            Runtime& rt = *own;
            rt.vote_breaks = vote;
            rt.refuse_loan = !vote;
            std::string err;
            ForwardOutput o = out;
            CHECK(!rt.forward_tokens_tp1_layer_major(slots.data(), pos.data(), pos.data(), g, nullptr, &o, &err, uint32_t(total)));
            CHECK(!err.empty() && rt.forwards == 0 && rt.tp2_proxy_.loans == 0 && rt.votes == 1);
        };
        std::thread other(one, 1);
        one(0);
        other.join();
    }
}

// A last chunk that leaves decoder rows to the chunk before it goes through forward_tokens_shared(), cut where the run
// chunk by chunk cuts.
void test_two_tails() {
    for (const int rest : {2, 700, lm::kDecoderTailRows}) {
        const int total = 2 * kChunk + rest;
        const Result off = run(0, total, 0);
        Runtime rt(4);
        const lm::Group g = lm::plan_group(total, kChunk, 4, true);
        CHECK(g.count == 3 && g.two_tails() && g.rows() == total);
        std::vector<int32_t> slots(size_t(total), kPromptSlot), tokens, pos;
        for (int m = 0; m < total; ++m) { pos.push_back(m); tokens.push_back(token_at(m)); }
        ForwardOutput out{};
        out.lm_head_last_row_only = true;
        std::string err;
        CHECK(rt.forward_tokens_tp1_layer_major(slots.data(), tokens.data(), pos.data(), g, nullptr, &out, &err, uint32_t(total)));
        CHECK(cudaStreamSynchronize(rt.stream_) == cudaSuccess);
        CHECK((rt.shared_rows == std::vector<int>{kChunk, kChunk, rest}));
        CHECK(rt.kv == off.kv && out.sampled == off.sampled && rt.tp2_proxy_.loans == 0);
    }
}

void test_fallbacks() {
    const int total = 4 * kChunk;
    const Result off = run(0, total, 0);
    const Result armed = run(0, total, 4, [](Runtime& r) { r.pre_think_ckpt_enabled_ = true; });
    CHECK(armed.fallbacks == 0u && armed.kv == off.kv && Runtime::pre_think_rows == total); // once for the whole group
    static const int      profile = 0;
    static const uint32_t cuts    = 0;
    const std::pair<const char*, std::function<void(Runtime&)>> cases[] = {
        {"split prefill", [](Runtime& r) { r.sp_world = true; }},
        {"profile", [](Runtime& r) { r.op_prof_ = &profile; }},
        {"slices", [](Runtime& r) { r.prefill_slice_cuts_ = &cuts; }},
        {"GLP", [](Runtime& r) { r.glp_layer = 12; }},
        {"fork", [](Runtime& r) { r.kv_pool_.fork = true; }},
        {"resume", [](Runtime& r) { r.kv_pool_.armed = 1; }},
        {"image", [](Runtime& r) { r.vision_enabled_ = r.pending_vision_class_ = true; }},
        {"class", [](Runtime& r) { r.pending_force_prefill_class_ = true; }},
        {"bank", [](Runtime& r) { r.tp2_prefill_bank_slots_ = 0; }},
        {"loan", [](Runtime& r) { r.refuse_loan = true; }},
    };
    for (const auto& [name, change] : cases) {
        const Result r = run(0, total, 4, change);
        if (r.fallbacks != 1u || r.loans != 0) std::fprintf(stderr, "case %s\n", name);
        CHECK(r.fallbacks == 1u && r.loans == 0 && r.kv == off.kv && r.sampled == off.sampled);
    }
    for (const char* name : {"DS41_CED_PREFILL", "DS41_CED_EXACT_TRIM", "DS41_TP2_PREFILL_EID_WAVE"}) {
        setenv(name, "0", 1);
        CHECK(run(0, total, 4).fallbacks == 1u);
        unsetenv(name);
    }
    // No layer can lend: the engine never forms a group.
    for (const auto& change : std::vector<std::function<void(Runtime&)>>{
             [](Runtime& r) { r.tp2_resident_from_carveout_.fill(true); },
             [](Runtime& r) { r.tp2_pool_backing_.mode = PoolBackingMode::DirectHostNumaVmm; },
             [](Runtime& r) { r.nvme_offload_active_ = false; }}) {
        const Result r = run(0, total, 4, change);
        CHECK(r.loans == 0 && r.fallbacks == 0u && r.kv == off.kv);
    }
}

void test_failures() {
    const lm::Group g{4, kChunk, kChunk};
    const int M = g.rows();
    std::vector<int32_t> slots(size_t(M), 0), pos(static_cast<size_t>(M));
    std::iota(pos.begin(), pos.end(), 0);
    ForwardOutput out{};
    out.lm_head_last_row_only = true;
    for (int layer : {0, 7, 19}) {
        Runtime rt(4);
        rt.fail_at_layer = layer;
        rt.tp2_copy_slots_ = 24;
        std::string err;
        CHECK(!rt.forward_tokens_tp1_layer_major(slots.data(), pos.data(), pos.data(), g, nullptr, &out, &err, uint32_t(M)));
        CHECK(err == "injected" && rt.kv_pool_.resets == 1 && rt.sink_.slot_fault[0] == rt.fault_seq_ && rt.fault_seq_ > 0u);
        for (int l = 0; l < ds41::kNumLayers; ++l) CHECK(rt.lends(l) == 0u);
        CHECK(rt.tp2_copy_refs_.empty() && rt.copy_writes == 24 * layer);
        CHECK(rt.main_.work.empty() && !rt.prestream_valid && !rt.quarantined);
        // The next prefill refuses to start.
        CHECK(!rt.forward_tokens_tp1_layer_major(slots.data(), pos.data(), pos.data(), g, nullptr, &out, &err, uint32_t(M)));
    }
    // The GPU cannot be waited for: the slots stay out of the cache, and the runtime does not free anything.
    {
        Runtime rt(4);
        rt.tp2_copy_slots_ = 24;
        std::string err;
        rt.engram_.stall_pass = [&](const int32_t*, int, bool) { rt.main_.broken = true; };
        CHECK(!rt.forward_tokens_tp1_layer_major(slots.data(), pos.data(), pos.data(), g, nullptr, &out, &err, uint32_t(M)));
        CHECK(rt.quarantined && rt.nvme_faulted && rt.lends(39) > 0u && rt.tp2_copy_refs_.empty());
        rt.main_.work.clear();
    }
    // Bad arguments stop before anything runs.
    Runtime rt(4);
    std::string err;
    for (const lm::Group bad : {lm::Group{1, kChunk, kChunk}, lm::Group{9, kChunk, 1}, lm::Group{2, kChunk + 1, 9}, lm::Group{2, kChunk, 0}}) {
        CHECK(!rt.forward_tokens_tp1_layer_major(slots.data(), pos.data(), pos.data(), bad, nullptr, &out, &err, 9u));
    }
    CHECK(rt.forwards == 0 && rt.main_.work.empty() && rt.quiesced == 0);
}

} // namespace

int main() {
    test_switches_and_groups();
    test_every_length();
    test_loan_plan();
    test_lending();
    test_lending_with_proxy();
    test_bits(1);
    test_bits(2);
    test_mhc_w1();
    test_two_ranks_agree();
    test_two_tails();
    test_fallbacks();
    test_failures();
    std::printf("test_tp1_layer_major_host: %d checks passed\n", g_checks);
    return 0;
}
