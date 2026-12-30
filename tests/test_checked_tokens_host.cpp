// tests/test_checked_tokens_host.cpp - rank 0 checks the tokens of a pass: JSON schema, top_p, top_k and min_p.
//
// Runs the code that ships, cut out of the CUDA unit: check_tokens_locked() and what it calls in the engine, and
// gather_row_logits() and sample_rows_masked() of the runtime, for one to four ranks. The GPU, the wire and the model are made
// up here, and count. The vocabulary has 608 tokens, so that also four ranks have cuts of different length.
//   1. A request gets the tokens that it would get one at a time, without drafts and with the filter and the grammar in the draw:
//      the same tokens and score bits, the same end. Many requests in one step, right and wrong drafts, equal logits, faulted rows,
//      an end of the budget inside a step, the first token behind a prompt. Rows behind a wrong draft stay as they are. The step
//      fails if, and only if, a command is lost or the ring reports a fault after the exchange, which CUDA does not notice.
//   2. A step whose requests have no filter and no schema sends no command, launches no kernel, copies nothing and puts no byte on
//      the wire. A step with them sends only rows of these requests, never more than eight in one command.
//   3. The ranks stay in step in both runtime functions, with a thread per rank and the vote of the cluster mesh that ships:
//      whatever fails on one rank, all of them come out with the same answer, after the same exchanges with the same sequence numbers.
#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_grammar_mask.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_tp_layout.hpp"
#include "token_list_model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#define REQUIRE(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

// The dedicated fault test forbids allocations from the first copy to the vote.
thread_local bool forbid_alloc = false;
thread_local int forbidden_allocs = 0;
void* operator new(size_t n) {
    if (forbid_alloc) { ++forbidden_allocs; throw std::bad_alloc(); }
    if (void* p = std::malloc(n ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

namespace ds41::runtime {
struct TokenSampleOutput {
    int32_t token_id   = -1;
    double  best_score = 0.0;
    bool faulted() const noexcept { return numeric_guard::score_faulted(best_score); }
};
} // namespace ds41::runtime

namespace small {
constexpr int32_t kVocabSize  = 608;
constexpr int     kHiddenSize = ds41::kHiddenSize;
constexpr int     kHcMult     = ds41::kHcMult;
constexpr float   kRmsNormEps = 1e-6f;
constexpr int32_t kEos        = 1;
constexpr ds41::tp::Range small_range(int rank, int world) { return ds41::tp::split_blocks(kVocabSize, ds41::tp::kScaleBlock, rank, world); }
using ds41::runtime::TokenSampleOutput;

struct Counts { long commands = 0, command_rows = 0, launches = 0, copies = 0, wire_bytes = 0, most_rows = 0; };
thread_local Counts g_count;
long total(const Counts& c) { return c.commands + c.command_rows + c.launches + c.copies + c.wire_bytes; }

// --- the GPU -------------------------------------------------------------------------------------------------------------------
using cudaError_t = int;
using cudaStream_t = int;
using __nv_bfloat16 = uint16_t;
constexpr int cudaSuccess = 0, cudaMemcpyDeviceToDevice = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
thread_local int g_copy_fails = -1, g_sync_fails = -1, g_draw_faults = -1, g_pending_error = 0; // -1: none, else after so many more
thread_local int g_throw_copy = -1, g_fences = 0;
thread_local bool g_broken = false; // after a failed fence every later one fails
bool now(int& in) { return in >= 0 && in-- == 0; }
int cudaMemcpyAsync(void* to, const void* from, size_t n, int, cudaStream_t) {
    if (now(g_throw_copy)) throw std::bad_alloc();
    if (now(g_copy_fails)) return 1;
    ++g_count.copies;
    std::memcpy(to, from, n);
    return 0;
}
int cudaMemcpy2DAsync(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, int, cudaStream_t) {
    if (now(g_throw_copy)) throw std::bad_alloc();
    if (now(g_copy_fails)) return 1;
    ++g_count.copies;
    REQUIRE(width <= to_pitch && width <= from_pitch);
    for (size_t i = 0; i < height; ++i) std::memcpy(static_cast<char*>(to) + i * to_pitch, static_cast<const char*>(from) + i * from_pitch, width);
    return 0;
}
int cudaStreamSynchronize(cudaStream_t) { ++g_fences; return (g_broken |= now(g_sync_fails)) ? 1 : 0; }
int cudaGetLastError() { return g_pending_error; }
const char* cudaGetErrorString(int) { return "injected CUDA error while drawing a stored row"; }
#include "checked_tokens_cuda.inc"
void launch(int, int, int, cudaStream_t) { ++g_count.launches; }

// The model: the hidden state of a row is a number, and the logits follow from it. Many are equal, a few stand out.
constexpr uint64_t kPoison = 5u; // a state with (h % 11 == kPoison) has one logit that is not a number, if the round has faults
bool g_faults = false;
float logit_of(uint64_t h, int32_t token) {
    if (h == 0) return 0.0f;
    if (g_faults && h % 11u == kPoison && token == static_cast<int32_t>(h % kVocabSize)) return std::nanf("");
    uint64_t x = (h + static_cast<uint64_t>(token)) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 31;
    return static_cast<float>(x % 9u) * 0.25f + (x % 61u == 0u ? 5.0f : 0.0f) - 20.0f;
}
uint64_t state_of(const std::vector<int32_t>& seq, uint64_t text) {
    for (int32_t t : seq) text = (text ^ static_cast<uint64_t>(t + 7)) * 0x9E3779B97F4A7C15ULL;
    return text ^ (text >> 29);
}

struct Weight { const void* data = nullptr; int dtype = 0; int rows = 0; bool valid() const { return true; } };
struct Weights {
    int world = 1, me = 0;
    Weight norm, head;
    const Weight& final_norm() const { return norm; }
    const Weight& head_weight() const { return head; }
    int world_size() const { return world; }
    int rank() const { return me; }
    int head_vocab_offset() const { return static_cast<int>(small_range(me, world).first); }
};
struct DistributedArgmaxCandidate { double score = -1e300; int32_t token_id = 0, pad = 0; };
constexpr int kWorldSize = 4;
struct TcDecodeGemvScopeGuard { template <class... A> explicit TcDecodeGemvScopeGuard(A&&...) {} };
thread_local int g_head_offset = 0; // of the rank that runs

void rt_mhc_pre_mix_rmsnorm_kernel(const uint16_t* h4, const float* mix, const void*, int, uint16_t* x, int n, int hidden, float) {
    for (int i = 0; i < n; ++i) {
        REQUIRE(mix[i * kHcMult] == 1.0f && mix[i * kHcMult + 1] == 0.0f);
        std::memcpy(x + i * hidden, h4 + i * kHcMult * hidden, static_cast<size_t>(hidden) * sizeof(uint16_t));
    }
}
template <bool, int>
int launch_linear_dense(const uint16_t* x, const void*, int, float* out, int n, int rows, int hidden, float, void*, cudaStream_t) {
    ++g_count.launches;
    for (int i = 0; i < n; ++i) {
        uint64_t h;
        std::memcpy(&h, x + i * hidden, sizeof(h));
        for (int v = 0; v < rows; ++v) out[i * rows + v] = logit_of(h, g_head_offset + v);
    }
    return 0;
}
template <bool>
void rt_lm_head_local_argmax_kernel(const float* logits, const uint64_t* seeds, const uint64_t* pos, const float* temps, double* score,
                                    int32_t* id, int n, int rows, int offset, const uint16_t* hidden, const uint32_t* masks, const uint8_t* active, int words) {
    for (int i = 0; i < n; ++i) {
        const auto r = ds41::grammar::sample_masked_shard_exact(logits + i * rows, rows, offset, pos[i], ds41::SampleParams{seeds[i], temps[i], 1.0f, 0},
                                                                active[i] ? masks + i * words : nullptr, static_cast<uint32_t>(words));
        const auto* x = hidden + i * kHiddenSize;
        const bool zero = std::all_of(x, x + kHiddenSize, [](auto v) { return v == 0; });
        score[i] = now(g_draw_faults) || zero ? ds41::numeric_guard::fault_score() : r.score;
        id[i]    = r.token_id;
    }
}
void rt_lm_head_pack_arg_cands_kernel(const double* score, const int32_t* id, DistributedArgmaxCandidate* best, int n) {
    for (int i = 0; i < n; ++i) best[i] = {score[i], id[i], 0};
}

class Ds41Tp4Runtime {
public:
    struct MaskedDrawInput {
        static constexpr int kRows = ds41::grammar::kMaxMaskedRows;
        uint64_t seeds[kRows];
        uint64_t pos[kRows];
        float    temps[kRows];
        float    pre_mix[kRows][kHcMult];
        uint8_t  active[kRows];
        uint32_t masks[kRows * ds41::grammar::vocab_words(kVocabSize)];
    };
    struct MaskedDrawDevice {
        MaskedDrawInput in;
        uint16_t h4[MaskedDrawInput::kRows][kHcMult][kHiddenSize];
        uint16_t x_norm[MaskedDrawInput::kRows][kHiddenSize];
        double  scores[MaskedDrawInput::kRows];
        int32_t ids[MaskedDrawInput::kRows];
    };
    struct MaskedDrawHost { MaskedDrawInput in; DistributedArgmaxCandidate best[MaskedDrawInput::kRows]; };

    bool sample_rows_masked(const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks, TokenSampleOutput* out, std::string* err_out = nullptr,
                            bool* fault_witness = nullptr);
    bool gather_row_logits(const ds41::grammar::MaskedRow* rows, int n, const float** out, std::string* err_out = nullptr);
    bool stored_rows_ready(const ds41::grammar::MaskedRow* rows, int n, std::string* err_out);
    template <class Check>
    bool queue_stored_rows(const ds41::grammar::MaskedRow* rows, int n, size_t mask_words, float* d_logits, const Check& check);
    template <class Queue>
    bool run_stored_rows(const Queue& queue, bool gather, std::string* err_out);
    bool vote_all_ranks(bool local_ok, bool* all_ok, bool work_queued = false);

    bool masked_draws_ready() const { return true; }
    bool row_logits_ready() const { return logits_ready; }
    bool reduce_lm_head_argmax(DistributedArgmaxCandidate* cands, int M, uint32_t seq) {
        return comm_.allreduce_argmax && comm_.allreduce_argmax(cands, M, seq);
    }
    bool quarantined = false;
    bool teardown_quarantined() const { return quarantined; }
    void mark_teardown_quarantined() { quarantined = true; }
    int bad_row = -1, bad_pos = -1;
    bool slot_state_faulted_at(int slot, int pos) const { return slot == 1 && bad_pos >= 0 && pos >= bad_pos; }
    bool last_row_faulted(int row) const { return row >= 0 && row == bad_row; }
    std::vector<ds41::token_list::List> lists; // [row][rank], what the last pass left (DS41_FILTER_PASS_LIST)
    ds41::token_list::View token_lists(int batch_row) const {
        const size_t world = static_cast<size_t>(weights_->world_size());
        if (batch_row < 0 || static_cast<size_t>(batch_row) * world >= lists.size()) return {};
        return {lists.data() + static_cast<size_t>(batch_row) * world, 1, static_cast<int>(world)};
    }
    int  freeze_tc_decode_gemv() const { return 0; }
    bool initialized_ = true, logits_ready = true;
    struct { int max_slots = 64; } cfg_;
    struct {
        std::function<bool(DistributedArgmaxCandidate*, int, uint32_t)> allreduce_argmax;
        std::function<bool()> check_fault;
        std::function<bool(bool, bool*, uint32_t, bool)> vote_bool;
        std::function<bool(const void*, void*, size_t, uint32_t)> allgather_host_small;
        std::function<bool(const void*, void*, size_t, cudaStream_t, uint32_t)> allgather_bytes;
    } comm_;
    template <class F> void gather_with(F f) { // every rank gathers in place, a part of the same size
        comm_.allgather_bytes = [this, f](const void* mine, void* all, size_t bytes, cudaStream_t, uint32_t seq) {
            REQUIRE(static_cast<const char*>(mine) == static_cast<char*>(all) + static_cast<size_t>(weights_->rank()) * bytes);
            REQUIRE(bytes * static_cast<size_t>(weights_->world_size()) <= logits_store.size() * sizeof(float));
            return f(mine, all, bytes, seq);
        };
    }
    Weights weights_store;
    Weights* weights_ = &weights_store;
    int dspark_last_batch_m_ = 0, dspark_max_tap_rows_ = 2048, tc_decode_gemv_ = 1, batch_invariant_exact_ = 1;
    uint32_t comm_seq_ = 0;
    cudaStream_t stream_ = 0;
    std::vector<uint16_t> batch_hidden, slot_hidden;
    std::vector<float> logits_store, row_store;
    std::unique_ptr<MaskedDrawDevice> device = std::make_unique<MaskedDrawDevice>();
    std::unique_ptr<MaskedDrawHost> host = std::make_unique<MaskedDrawHost>();
    const uint16_t *d_batch_last_hidden_ = nullptr, *d_slot_last_hidden_ = nullptr;
    struct { bool hidden_valid(int, int) const noexcept { return true; } } batch_row_validity_{};
    MaskedDrawDevice* d_masked_ = device.get();
    MaskedDrawHost* h_masked_ = host.get();
    float *d_masked_logits_ = nullptr, *h_row_logits_ = nullptr;
};
#include "checked_tokens_runtime.inc"

// --- the wire -----------------------------------------------------------------------------------------------------------------
struct Command { std::vector<ds41::grammar::MaskedRow> rows; std::vector<uint32_t> masks; bool open = false; };
struct Cluster {
    Command cmd;
    int  fail_in = -1; // the command that is not sent
    bool lost = false;
    bool broadcast_masked_rows(const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks, uint32_t words) {
        REQUIRE(!cmd.open && n >= 1 && n <= ds41::grammar::kMaxMaskedRows && (masks == nullptr) == (words == 0u));
        if (fail_in >= 0 && fail_in-- == 0) {
            lost = true;
            return false;
        }
        cmd.rows.assign(rows, rows + n);
        cmd.masks.assign(masks, masks + static_cast<size_t>(n) * words);
        cmd.open = true;
        ++g_count.commands;
        g_count.command_rows += n;
        g_count.most_rows = std::max(g_count.most_rows, static_cast<long>(n));
        g_count.wire_bytes += static_cast<long>(ds41::grammar::masked_rows_bytes(static_cast<uint32_t>(n), words));
        return true;
    }
    void note_collective_sync() { cmd.open = false; }
};

// --- the engine ---------------------------------------------------------------------------------------------------------------
struct ActiveReq {
    ds41_req_params_t params{};
    std::vector<int32_t> prompt;
    int32_t slot_id = -1, next_pos = 0, generated = 0;
    ds41::numeric_guard::Fault fault = ds41::numeric_guard::Fault::kNone;
    ds41::grammar::GrammarController grammar;
    ds41::TokenFilter filter;
    bool faulted() const { return fault != ds41::numeric_guard::Fault::kNone; }
#include "checked_tokens_request.inc"
};
struct ds41_engine_t {
    bool redraw_test = false;
    Cluster cluster;
    Ds41Tp4Runtime& tp4_runtime;
    std::unordered_map<uint64_t, ActiveReq> reqs;
    struct { int calls = 0; void first_token(uint64_t, int32_t, int32_t, int, double) { ++calls; } } spec_trace;
    struct {
        std::vector<ds41::grammar::SampledPath<TokenSampleOutput>> grammar_paths, filter_paths;
        ds41::grammar::MaskedRedraw<TokenSampleOutput> grammar_redraw;
        ds41::grammar::FilteredRedraw<TokenSampleOutput> filter_redraw;
        int redrawn = 0;
        double redraw_ms = 0.0;
        std::vector<ds41::grammar::MaskedRow> test_rows;
        std::vector<const TokenSampleOutput*> test_want;
        uint64_t test_lists = 0u, test_pass[std::size(ds41::grammar::kRedrawTestFilters)]{};
        uint64_t test_equal = 0u, test_apart = 0u, test_filtered = 0u, test_short[std::size(ds41::grammar::kRedrawTestFilters)]{};
    } decode_scratch;
    explicit ds41_engine_t(Ds41Tp4Runtime& r) : tp4_runtime(r) {}
};
#include "checked_tokens_engine.inc"

// A random grammar over tokens: a hash says what a state allows and where a token leads.
struct Grammar {
    uint64_t seed = 0;
    uint32_t per_mille = 0;
    int32_t  state = 0;
    bool allows(int32_t st, int32_t t) const {
        uint64_t x = (seed ^ (static_cast<uint64_t>(st) << 32) ^ static_cast<uint64_t>(t)) * 0x94D049BB133111EBULL;
        return (x >> 40) % 1000u < per_mille;
    }
    bool fill(int32_t st, uint32_t* mask) const {
        bool any = false;
        for (int32_t t = 0; t < kVocabSize; ++t) if (allows(st, t)) { mask[t >> 5] |= 1u << (t & 31); any = true; }
        return any;
    }
    static int32_t next(int32_t st, int32_t t) { return (st * 31 + t + 1) % 97; }
    static int32_t build(void* ctx, const int32_t* drafts, size_t n, uint32_t words, uint32_t* masks, uint8_t* active) {
        const auto* g = static_cast<const Grammar*>(ctx);
        std::memset(masks, 0, (n + 1u) * words * sizeof(uint32_t));
        std::memset(active, 0, n + 1u);
        int32_t st = g->state;
        for (size_t j = 0; j <= n; ++j) {
            if (j > 0u) {
                if (!g->allows(st, drafts[j - 1u])) return 0;
                st = next(st, drafts[j - 1u]);
            }
            active[j] = 1u;
            if (!g->fill(st, masks + j * words) && j == 0u) return -1;
        }
        return 0;
    }
    static int32_t advance(void* ctx, const int32_t* t, size_t n) {
        auto* g = static_cast<Grammar*>(ctx);
        for (size_t i = 0; i < n; ++i) {
            if (!g->allows(g->state, t[i])) return -1;
            g->state = next(g->state, t[i]);
        }
        return 0;
    }
    static void destroy(void* ctx) { delete static_cast<Grammar*>(ctx); }
};

// What the request gets one token at a time, each draw with the grammar and the filter: the tokens of one step with these drafts.
using ds41::numeric_guard::Fault;
struct Expected { std::vector<int32_t> tokens; std::vector<double> scores; Fault fault = Fault::kNone; };
Expected one_at_a_time(const ActiveReq& r, const Grammar* g, std::vector<int32_t> seq, uint64_t text, const std::vector<int32_t>& drafts) {
    Expected out;
    int32_t st = g ? g->state : 0;
    std::vector<ds41::RankedToken> kept;
    for (size_t j = 0;; ++j) {
        const uint64_t h = state_of(seq, text), pos = seq.size() - 1u;
        std::vector<float> l(static_cast<size_t>(kVocabSize));
        for (int32_t t = 0; t < kVocabSize; ++t) l[static_cast<size_t>(t)] = logit_of(h, t);
        std::vector<uint32_t> mask(ds41::grammar::vocab_words(kVocabSize), 0u);
        const bool none = g && !g->fill(st, mask.data());
        int32_t token;
        double score;
        if (r.params.temperature > 0.0f && !none) {
            const auto d = ds41::draw_filtered(l.data(), kVocabSize, g ? mask.data() : nullptr, {r.params.seed, pos, 1.0 / static_cast<double>(r.params.temperature)},
                                               r.filter, {}, kept);
            token = d.token;
            score = d.bad ? ds41::numeric_guard::fault_score() : d.score;
        } else {
            const auto d = ds41::grammar::sample_masked_token_exact(l.data(), kVocabSize, pos, ds41::SampleParams{r.params.seed, r.params.temperature, 1.0f, 0},
                                                                    g ? mask.data() : nullptr, ds41::grammar::vocab_words(kVocabSize));
            token = d.token_id;
            score = d.score;
        }
        if (ds41::numeric_guard::score_faulted(score)) { out.fault = none ? Fault::kGrammar : Fault::kNonFinite; return out; }
        out.tokens.push_back(token);
        out.scores.push_back(score);
        if (token == kEos || static_cast<int32_t>(out.tokens.size()) >= r.params.max_tokens - r.generated || j >= drafts.size() || token != drafts[j]) return out;
        seq.push_back(token);
        st = Grammar::next(st, token);
    }
}

void test_queue_failures() {
    // Rank 0, two ranks. Throw after the first queued copy, and again after the
    // first D2H copy of the gather. Even the real CUDA error formatter may throw.
    enum Failure { Copy, ThrowCopy, Fence, ThrowGather, ThrowProbe, Ring };
    for (bool masked : {false, true}) for (bool second : {false, true}) {
        if (masked && second) continue;
        for (auto fault : {Copy, ThrowCopy, Fence, ThrowGather, ThrowProbe, Ring}) {
            if (!second && fault >= ThrowGather) continue;
            Ds41Tp4Runtime rt;
            rt.weights_store = {2, 0, {}, {}};
            rt.weights_store.head.rows = static_cast<int>(small_range(0, 2).size());
            rt.logits_store.resize(2u * kVocabSize);
            rt.row_store.resize(kVocabSize);
            rt.d_masked_logits_ = rt.logits_store.data();
            rt.h_row_logits_ = rt.row_store.data();
            rt.batch_hidden.assign(kHiddenSize, 7);
            rt.d_batch_last_hidden_ = rt.batch_hidden.data();
            rt.dspark_last_batch_m_ = 1;
            const ds41::grammar::MaskedRow row{3, 0, 0, 1, 1.0f};
            uint32_t mask[ds41::grammar::vocab_words(kVocabSize)]{};
            TokenSampleOutput drawn;
            const float* logits = nullptr;
            std::string error;
            g_copy_fails = fault == Copy ? (second ? 3 : 1) : -1;
            g_throw_copy = fault == ThrowCopy ? (second ? 3 : 1) : -1;
            g_sync_fails = fault == Fence ? int(second) : -1;
            g_broken = false;
            g_fences = forbidden_allocs = 0;
            int votes = 0;
            rt.comm_.vote_bool = [&](bool ok, bool* all, uint32_t, bool) {
                REQUIRE(g_fences == ++votes && ok == (second && votes == 1));
                REQUIRE(rt.quarantined == (!ok && fault == Fence));
                forbid_alloc = false;
                *all = ok;
                return true;
            };
            rt.gather_with([&](const void*, void*, size_t, uint32_t) {
                forbid_alloc = true;
                if (fault == ThrowGather) throw std::bad_alloc();
                return true;
            });
            rt.comm_.check_fault = [&] {
                if (fault == ThrowProbe) throw std::bad_alloc();
                return fault != Ring;
            };
            forbid_alloc = true;
            const bool ok = masked ? rt.sample_rows_masked(&row, 1, mask, &drawn, &error)
                                   : rt.gather_row_logits(&row, 1, &logits, &error);
            REQUIRE(!ok && !logits && !error.empty() && !forbid_alloc && !forbidden_allocs && votes == 1 + second);
        }
    }
    g_broken = false;
    g_count = {};
}

void test_redraw_witness() {
    using ds41::numeric_guard::Fault;
    // A block pass without samples. Its second row has a zero hidden state, bad KV,
    // or a fault only in the redraw. A fault at another position must not excuse it.
    for (int kind = 0; kind < 4; ++kind) {
        Ds41Tp4Runtime rt;
        rt.weights_store.head.rows = kVocabSize;
        rt.logits_store.resize(2u * kVocabSize);
        rt.row_store.resize(2u * kVocabSize);
        rt.d_masked_logits_ = rt.logits_store.data();
        rt.h_row_logits_ = rt.row_store.data();
        rt.batch_hidden.resize(2u * kHiddenSize);
        rt.batch_hidden[0] = 4;
        rt.batch_hidden[kHiddenSize] = kind == 0 ? 0 : 7;
        rt.d_batch_last_hidden_ = rt.batch_hidden.data();
        rt.dspark_last_batch_m_ = 2;
        rt.bad_row = kind == 0 ? 1 : kind == 2 ? 0 : -1;
        rt.bad_pos = kind == 1 ? 12 : kind == 3 ? 13 : -1;
        ds41_engine_t engine(rt);
        engine.redraw_test = true;
        auto& r = engine.reqs[1];
        r.slot_id = 1;
        r.params.temperature = 0.8f;
        add_checked_path(&engine, 1, r, 53, 0, 11, nullptr, 2, nullptr);
        g_draw_faults = kind >= 2 ? 1 : -1;
        REQUIRE(check_tokens_locked(&engine) == (kind < 2));
        REQUIRE(r.fault == Fault::kNone); // the verifier handles quarantine after this check
        REQUIRE(engine.decode_scratch.test_apart == 1);
    }
    g_draw_faults = -1;
    g_count = {};
}

void test_steps(int rounds) {
    std::mt19937_64 rng(20261226u);
    long tokens = 0, faults = 0, plain_steps = 0, filtered_rows = 0, changed = 0, first_tokens = 0, went_on = 0, failed_steps = 0, ring_faults = 0, apart_rows = 0, draw_faults = 0, short_rows = 0, pass_rows = 0, test_lists = 0, begin_later = 0;
    Counts seen;
    int worker_faults = 0;
    for (int round = 0; round < rounds; ++round) {
        const int world = 1 + static_cast<int>(rng() % 4u);
        const uint64_t text = rng();
        g_faults = rng() % 8u == 0u;
        std::vector<std::unique_ptr<Ds41Tp4Runtime>> ranks;
        const int kSlots = 12;
        for (int r = 0; r < world; ++r) {
            auto& rt = *ranks.emplace_back(std::make_unique<Ds41Tp4Runtime>());
            rt.weights_store = {world, r, {}, {}};
            rt.weights_store.head.rows = static_cast<int>(small_range(r, world).size());
            rt.logits_store.assign(static_cast<size_t>(8 * world) * small_range(0, world).size(), 0.0f);
            rt.d_masked_logits_ = rt.logits_store.data();
            if (r == 0) { rt.row_store.assign(8u * static_cast<size_t>(kVocabSize), 0.0f); rt.h_row_logits_ = rt.row_store.data(); }
            rt.slot_hidden.assign(static_cast<size_t>(kSlots) * kHiddenSize, 0u);
            rt.d_slot_last_hidden_ = rt.slot_hidden.data();
        }
        ds41_engine_t engine(*ranks[0]);
        engine.redraw_test = rng() % 12u == 0u;
        engine.decode_scratch.filter_redraw.short_list = round % 2 != 0; // DS41_FILTER_SHORTLIST
        const bool pass_lists = round % 4 >= 2;                          // DS41_FILTER_PASS_LIST
        if (rng() % 40u == 0u) engine.cluster.fail_in = static_cast<int>(rng() % 3u);
        int  ring_in = rng() % 20u == 0u ? static_cast<int>(rng() % 3u) : -1; // the exchange that one rank does not finish
        const int ring_rank = static_cast<int>(rng() % static_cast<unsigned>(world));
        bool ring_lost = false, workers_ok = true, workers_ran = false;
        // The other ranks do what the command says when rank 0 reaches the collective.
        std::vector<std::vector<uint8_t>> parts(static_cast<size_t>(world));
        std::vector<std::vector<DistributedArgmaxCandidate>> bests(static_cast<size_t>(world));
        const auto workers = [&] {
            REQUIRE(engine.cluster.cmd.open);
            const auto& c = engine.cluster.cmd;
            for (int r = 1; r < world; ++r) {
                g_head_offset = ranks[static_cast<size_t>(r)]->weights_->head_vocab_offset();
                TokenSampleOutput drawn[ds41::grammar::kMaxMaskedRows];
                const int n = static_cast<int>(c.rows.size());
                const bool ok = c.masks.empty() ? ranks[static_cast<size_t>(r)]->gather_row_logits(c.rows.data(), n, nullptr)
                                                : ranks[static_cast<size_t>(r)]->sample_rows_masked(c.rows.data(), n, c.masks.data(), drawn);
                REQUIRE(ok == !(ring_lost && r == ring_rank));
            }
            g_head_offset = 0;
        };
        for (int r = 0; r < world; ++r) {
            auto& rt = *ranks[static_cast<size_t>(r)];
            rt.gather_with([&, r](const void* mine, void* all, size_t bytes, uint32_t) {
                parts[static_cast<size_t>(r)].assign(static_cast<const uint8_t*>(mine), static_cast<const uint8_t*>(mine) + bytes);
                g_count.wire_bytes += static_cast<long>(bytes) * (world - 1);
                if (r != 0) return true;
                if (ring_lost && ring_rank == 0) return true; // the old logits stay, and the call returns as if all was well
                for (int o = 1; o < world; ++o) {
                    REQUIRE(parts[static_cast<size_t>(o)].size() == bytes);
                    std::memcpy(static_cast<uint8_t*>(all) + static_cast<size_t>(o) * bytes, parts[static_cast<size_t>(o)].data(), bytes);
                }
                return true;
            });
            rt.comm_.check_fault = [&, r] { return !ring_lost || r != ring_rank; };
            // The other ranks run to their end in the first vote of rank 0, so their votes do not know its own.
            // test_ranks_in_step() has a thread per rank instead.
            rt.comm_.vote_bool = [&, r](bool ok, bool* all, uint32_t, bool) {
                g_count.wire_bytes += 8 * (world - 1);
                if (r != 0) workers_ok &= ok;
                else if (!std::exchange(workers_ran, true)) {
                    ring_lost = engine.cluster.cmd.masks.empty() && now(ring_in);
                    workers();
                    *all = ok;
                    return true;
                } else workers_ran = false; // the vote behind the all-gather
                *all = ok && (r != 0 || workers_ok);
                return true;
            };
            rt.comm_.allreduce_argmax = [&, r](DistributedArgmaxCandidate* best, int n, uint32_t) {
                bests[static_cast<size_t>(r)].assign(best, best + n);
                g_count.wire_bytes += static_cast<long>(sizeof(*best)) * n;
                if (r != 0) return true;
                workers_ran = false;
                for (int o = 1; o < world; ++o) for (int i = 0; i < n; ++i) {
                    const auto& c = bests[static_cast<size_t>(o)][static_cast<size_t>(i)];
                    if (c.score > best[i].score || (c.score == best[i].score && c.token_id < best[i].token_id)) best[i] = c;
                }
                return true;
            };
        }

        struct Lane { uint64_t id; std::vector<int32_t> seq, drafts; int offset; std::unique_ptr<Grammar> reference; };
        const bool plain = rng() % 4u == 0u, first = rng() % 6u == 0u;
        std::vector<Lane> lanes(1u + rng() % (first ? 1u : 10u));
        std::vector<uint64_t> hidden; // of the rows of the pass
        std::vector<TokenSampleOutput> sampled;
        const auto pass_row = [&](const ActiveReq& r, const std::vector<int32_t>& seq) { // draws without filter and grammar
            const uint64_t h = state_of(seq, text);
            std::vector<float> l(static_cast<size_t>(kVocabSize));
            for (int32_t t = 0; t < kVocabSize; ++t) l[static_cast<size_t>(t)] = logit_of(h, t);
            const auto d = ds41::grammar::sample_masked_token_exact(l.data(), kVocabSize, seq.size() - 1u,
                ds41::SampleParams{r.params.seed, r.params.temperature, 1.0f, 0}, nullptr, ds41::grammar::vocab_words(kVocabSize), world);
            hidden.push_back(h);
            sampled.push_back({d.token_id, d.score});
            if (!pass_lists) return;
            const ds41::TokenRace race{r.params.seed, seq.size() - 1u, 1.0 / static_cast<double>(r.params.temperature)};
            for (int k = 0; k < world; ++k) {
                const auto cut = small_range(k, world);
                ranks[0]->lists.push_back(r.params.temperature > 0.0f ? token_list_model::make(
                    l.data(), static_cast<int>(cut.first), static_cast<int>(cut.first + cut.size()), race, {d.token_id, d.score, false}, 0.01) : ds41::token_list::List{});
            }
            if (rng() % 3u == 0u) ranks[0]->lists.back().ok = 0; // such rows go the full way between others that do not
        };
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto& lane = lanes[i];
            lane.id = 100u + i;
            auto& r = engine.reqs[lane.id];
            for (int n = 1 + static_cast<int>(rng() % 5u); n > 0; --n) lane.seq.push_back(static_cast<int32_t>(rng() % kVocabSize));
            r.prompt    = lane.seq;
            r.next_pos  = static_cast<int32_t>(lane.seq.size()) - 1;
            r.slot_id   = static_cast<int32_t>(i);
            r.generated = static_cast<int32_t>(rng() % 3u);
            ds41::SampleParams sp{rng(), rng() % 5u == 0u ? 0.0f : 0.3f + 0.1f * static_cast<float>(rng() % 12u), 1.0f, 0, 0.0f};
            if (!plain && rng() % 3u != 0u) {
                if (rng() % 2u) sp.top_p = 0.05f + 0.05f * static_cast<float>(rng() % 19u);
                if (rng() % 3u == 0u) sp.top_k = 1 + static_cast<int32_t>(rng() % 60u);
                if (rng() % 4u == 0u) sp.min_p = 0.02f * static_cast<float>(1u + rng() % 20u);
            }
            r.params.seed = sp.seed;
            r.filter = ds41::take_filter(sp, kVocabSize);
            REQUIRE(sp.top_p == 1.0f && sp.top_k == 0 && sp.min_p == 0.0f && (sp.temperature > 0.0f || !r.filter.on()));
            r.params.temperature = sp.temperature;
            r.params.top_p       = 1.0f;
            r.params.max_tokens  = r.generated + 1 + static_cast<int32_t>(rng() % 8u);
            if (!plain && rng() % 3u == 0u) {
                const Grammar g{rng(), rng() % 2u ? 500u : 30u, static_cast<int32_t>(rng() % 97u)};
                lane.reference = std::make_unique<Grammar>(g);
                const ds41_grammar_hooks_t hooks{new Grammar(g), &Grammar::build, &Grammar::advance, &Grammar::destroy};
                REQUIRE(r.grammar.install(&hooks));
            } else if (!plain && rng() % 3u == 0u) { // hooks that begin later: a filter alone must not ask them for masks
                const ds41_grammar_hooks_t hooks{nullptr, [](void*, const int32_t*, size_t, uint32_t, uint32_t*, uint8_t*) -> int32_t { REQUIRE(false); return -1; },
                                                 [](void*, const int32_t*, size_t) -> int32_t { return 0; }, nullptr};
                REQUIRE(r.grammar.install(&hooks, static_cast<uint32_t>(r.generated) + 1u));
                ++begin_later;
            }
            // Drafts: mostly what comes out in the end, sometimes what the pass draws, sometimes anything.
            const int k = first ? 0 : static_cast<int>(rng() % 7u);
            std::vector<int32_t> seq = lane.seq;
            while (static_cast<int>(lane.drafts.size()) < k) {
                ActiveReq one;
                one.params = r.params;
                one.params.max_tokens = 1;
                one.filter = rng() % 6u == 0u ? ds41::TokenFilter{} : r.filter;
                Grammar g;
                if (lane.reference) {
                    g = *lane.reference;
                    for (size_t j = 0; j < lane.drafts.size(); ++j) g.state = Grammar::next(g.state, lane.drafts[j]);
                }
                const Expected e = one_at_a_time(one, lane.reference ? &g : nullptr, seq, text, {});
                lane.drafts.push_back(e.tokens.empty() || rng() % 9u == 0u ? static_cast<int32_t>(rng() % kVocabSize) : e.tokens[0]);
                seq.push_back(lane.drafts.back());
            }
            lane.offset = static_cast<int>(sampled.size());
            seq = lane.seq;
            for (size_t j = 0; j <= lane.drafts.size(); ++j) {
                if (j > 0u) seq.push_back(lane.drafts[j - 1u]);
                pass_row(r, seq);
            }
        }
        for (auto& rt : ranks) {
            rt->batch_hidden.assign(sampled.size() * kHiddenSize, 0u);
            for (size_t i = 0; i < hidden.size(); ++i) std::memcpy(rt->batch_hidden.data() + i * kHiddenSize, &hidden[i], 8u);
            if (first) std::memcpy(rt->slot_hidden.data(), &hidden[0], 8u);
            rt->d_batch_last_hidden_ = rt->batch_hidden.data();
            rt->dspark_last_batch_m_ = first ? 0 : static_cast<int>(sampled.size());
        }
        const std::vector<TokenSampleOutput> before = sampled;

        // The step, as in 12_step_tp4.cuh.
        const Counts at = g_count;
        bool ok, draw_fault = false; // the redraw test sees a fault that only the drawing kernel has
        g_draw_faults = -1;
        if (first) {
            ok = check_first_token_locked(&engine, lanes[0].id, engine.reqs.at(lanes[0].id), sampled[0]);
            REQUIRE(!ok || engine.spec_trace.calls == (engine.reqs.at(lanes[0].id).checks_tokens() ? 1 : 0));
            ++first_tokens;
        } else {
            clear_checked_paths(&engine);
            for (auto& lane : lanes) {
                const auto& r = engine.reqs.at(lane.id);
                // As with exact block verify, where the pass draws no token.
                const bool apart = engine.redraw_test && !r.checks_tokens() && rng() % 3u == 0u;
                add_checked_path(&engine, lane.id, r, r.params.seed, lane.offset, r.next_pos, apart ? nullptr : sampled.data() + lane.offset,
                                 std::min(static_cast<int32_t>(lane.drafts.size()) + 1, r.params.max_tokens - r.generated), lane.drafts.data());
            }
            const size_t test_rows = engine.decode_scratch.test_rows.size();
            draw_fault = test_rows > 0u && !g_faults && rng() % 3u == 0u;
            if (draw_fault) g_draw_faults = static_cast<int>(rng() % test_rows);
            // No sample to compare against. Only the last worker saw the zero
            // hidden row. Its logits are finite and its fault wins the reduction.
            if (world > 1 && !draw_fault && !g_faults) {
                for (size_t j = 0; j < test_rows; ++j) {
                    if (engine.decode_scratch.test_want[j]) continue;
                    auto& worker = *ranks.back();
                    worker.bad_row = engine.decode_scratch.test_rows[j].batch_row;
                    std::fill_n(worker.batch_hidden.data() + worker.bad_row * kHiddenSize, kHiddenSize, uint16_t{0});
                    ++worker_faults;
                    break;
                }
            }
            ok = check_tokens_locked(&engine);
            draw_fault &= g_draw_faults < 0; // else a lost command came first
            draw_faults += draw_fault;
        }
        const bool any = std::any_of(lanes.begin(), lanes.end(), [&](const Lane& l) { return engine.reqs.at(l.id).checks_tokens(); });
        REQUIRE(ok == !(engine.cluster.lost || ring_lost || draw_fault));
        apart_rows += static_cast<long>(engine.decode_scratch.test_apart);
        if (!ok) {
            REQUIRE(any || engine.redraw_test);
            if (!draw_fault) ++(ring_lost ? ring_faults : failed_steps);
            continue;
        }
        if (!any && !engine.redraw_test) {
            REQUIRE(std::memcmp(&at, &g_count, sizeof(at)) == 0 && engine.decode_scratch.redrawn == 0);
            for (size_t i = 0; i < sampled.size(); ++i) REQUIRE(std::memcmp(&before[i].best_score, &sampled[i].best_score, 8u) == 0 && before[i].token_id == sampled[i].token_id);
            ++plain_steps;
        }
        REQUIRE(!engine.cluster.cmd.open);
        if (!engine.redraw_test) REQUIRE(g_count.command_rows - at.command_rows == engine.decode_scratch.redrawn);
        const int settled = engine.decode_scratch.filter_redraw.settled;
        REQUIRE(settled <= engine.decode_scratch.redrawn && (settled == 0 || round % 2 != 0));
        short_rows += settled;
        const int from_pass = engine.decode_scratch.filter_redraw.from_pass;
        REQUIRE(from_pass == 0 || (pass_lists && !first));
        pass_rows  += from_pass;
        test_lists += static_cast<long>(engine.decode_scratch.test_lists);
        for (auto& lane : lanes) {
            auto& r = engine.reqs.at(lane.id);
            const Expected want = one_at_a_time(r, lane.reference.get(), lane.seq, text, lane.drafts);
            std::vector<int32_t> got;
            const bool filtered = r.filter.on(), inc_check = r.grammar.checks(r.generated);
            // As in the step: with a schema a row is looked at when its token goes out, else all of them come first, and with a
            // fault none goes out.
            for (size_t j = 0; !inc_check && !r.faulted(); ++j) {
                const auto& row = sampled[static_cast<size_t>(lane.offset) + j];
                if (!check_sampled_row(r, lane.id, row) || j >= lane.drafts.size() || row.token_id != lane.drafts[j]) break;
                if (row.token_id == kEos || static_cast<int32_t>(j) + 1 >= r.params.max_tokens - r.generated) break;
            }
            for (size_t j = 0; !r.faulted(); ++j) {
                const auto& row = sampled[static_cast<size_t>(lane.offset) + j];
                if (inc_check && !check_sampled_row(r, lane.id, row)) break;
                REQUIRE(j < want.tokens.size() && row.token_id == want.tokens[j]);
                REQUIRE(std::memcmp(&row.best_score, &want.scores[j], sizeof(double)) == 0);
                const bool other = row.token_id != before[static_cast<size_t>(lane.offset) + j].token_id;
                changed       += filtered && other;
                filtered_rows += filtered;
                got.push_back(row.token_id);
                ++tokens;
                if (row.token_id == kEos || static_cast<int32_t>(got.size()) >= r.params.max_tokens - r.generated) break;
                if (j >= lane.drafts.size()) break;
                if (row.token_id != lane.drafts[j]) { // the rows behind it do not count, so nothing is done for them
                    for (size_t o = static_cast<size_t>(lane.offset) + j + 1u; o <= static_cast<size_t>(lane.offset) + lane.drafts.size(); ++o) {
                        REQUIRE(sampled[o].token_id == before[o].token_id && std::memcmp(&sampled[o].best_score, &before[o].best_score, 8u) == 0);
                    }
                    break;
                }
                went_on += other; // the filter or the grammar made a wrong token the drafted one
            }
            REQUIRE(r.fault == want.fault);
            REQUIRE(r.faulted() && !inc_check ? got.empty() : got == want.tokens);
            faults += r.faulted();
        }
    }
    seen = g_count;
    std::printf("[PASS] %d steps: %ld tokens as one at a time, %ld from filtered requests (%ld of them changed), %ld drafts right only by the check, %ld first tokens, %ld faults, "
                "%ld lost commands, %ld ring faults, %ld faults of the redraw alone, %ld rows settled by the short list, %ld by the lists of the pass, %ld lists tested\n", rounds, tokens, filtered_rows, changed, went_on, first_tokens, faults,
                failed_steps, ring_faults, draw_faults, short_rows, pass_rows, test_lists);
    std::printf("[PASS] %ld steps without a filter or schema: 0 commands, 0 launches, 0 copies, 0 bytes sent (all other steps, payloads of the model without headers: %ld commands with %ld rows, "
                "%ld launches, %ld copies, %ld bytes)\n", plain_steps, seen.commands, seen.command_rows, seen.launches, seen.copies, seen.wire_bytes);
    REQUIRE(worker_faults > 0);
    REQUIRE(seen.most_rows == ds41::grammar::kMaxMaskedRows && plain_steps > rounds / 10 && changed > rounds / 10 && went_on > 50 && faults > 50 && failed_steps > 5 && ring_faults > 5 && apart_rows > 50 && draw_faults > 20 && short_rows > rounds / 4 && pass_rows > rounds / 4 && test_lists > rounds / 40 && begin_later > rounds / 2);
}

// Where the ranks meet. An exchange takes place only if all of them come with the same kind and number.
struct Meeting {
    enum Kind { kVote, kGather, kDraw };
    explicit Meeting(int w) : world(w) {}
    int world;
    std::mutex mu;
    std::condition_variable cv;
    int  here = 0, held = 0;
    bool broken = false; // another exchange, or somebody did not come
    bool missing = false, last_missing = false; // a rank that came without its data
    int  kind = 0;
    uint32_t seq = 0;
    std::vector<uint8_t> all, last;

    // mine: null if this rank could not send. Then nobody gets anything.
    bool exchange(int rank, int k, uint32_t s, const void* mine, void* out, size_t bytes) {
        std::unique_lock<std::mutex> lock(mu);
        if (here == 0) { kind = k; seq = s; all.assign(bytes * static_cast<size_t>(world), 0u); }
        broken |= k != kind || s != seq || all.size() != bytes * static_cast<size_t>(world);
        missing |= mine == nullptr;
        if (!broken && mine) std::memcpy(all.data() + static_cast<size_t>(rank) * bytes, mine, bytes);
        const int turn = held;
        if (!broken && ++here == world) {
            last.swap(all);
            last_missing = missing;
            missing = false;
            here = 0;
            ++held;
        } else if (!broken) {
            broken |= !cv.wait_for(lock, std::chrono::seconds(5), [&] { return broken || held != turn; });
        }
        cv.notify_all();
        if (broken || last_missing) return false;
        std::memcpy(out, last.data(), last.size()); // nobody ends the next exchange before this rank is in it
        return true;
    }
};

struct Mesh { // the vote that ships, with what it asks for
    Meeting& meeting;
    int  rank_, world_size_;
    bool direct_mr = false, ring_faulted = false, poisoned = false;
    bool ar_gpu_read_pending_ = false, ar_gpu_read_unproven_ = false;
    struct { const bool* direct; bool direct_mr_active() const { return *direct; } } ring_proxy_{&direct_mr};
    Mesh(Meeting& m, int rank, int world, bool direct) : meeting(m), rank_(rank), world_size_(world), direct_mr(direct) {}
    Mesh(const Mesh&) = delete;
    bool ring_direct_active() const { return true; }
    bool drain_ring_pending(bool waits_for_gpu, bool) const { return !ring_faulted && !(waits_for_gpu && g_broken); }
    bool ring_healthy_probe() const { return !ring_faulted; }
    bool retire_ar_gpu_read() { return true; }
    void mark_poisoned() { poisoned = true; }
    bool hypercube_allgather_host_small(const void* mine, void* all, size_t bytes, uint32_t seq, bool, bool) {
        return meeting.exchange(rank_, Meeting::kVote, seq, mine, all, bytes);
    }
#include "checked_tokens_mesh.inc"
};

void test_ranks_in_step(int rounds) {
    // What goes wrong on one rank. The first five ones hit both functions, the others only the all-gather.
    enum Fault { kNo, kRowOutOfRange, kCopy, kPendingError, kSync, kNotReady, kSendRefused, kSendFailsLate, kRing, kFaults };
    static const char* const names[kFaults] = {"nothing", "row out of range", "copy", "CUDA error", "fence", "not ready", "send refused", "send fails late", "ring"};
    std::mt19937_64 rng(7u);
    long seen[2][kFaults] = {};
    g_faults = false;
    for (int round = 0; round < rounds; ++round) {
        const bool draws = rng() % 3u == 0u; // sample_rows_masked(), else gather_row_logits()
        const int world = 1 + static_cast<int>(rng() % 4u), n = 1 + static_cast<int>(rng() % 8u);
        const int bad = static_cast<int>(rng() % static_cast<unsigned>(world));
        const auto fault = static_cast<Fault>(rng() % (draws ? kNotReady : kFaults));
        // Copies: the rows and the inputs, and behind the all-gather a cut from every rank on rank 0. Fences: one, and one more there.
        const int copies = n + 1 + (!draws && bad == 0 ? world : 0), fences = draws ? 1 : 2;
        const int fails_in = static_cast<int>(rng() % static_cast<unsigned>(fault == kSync ? fences : copies));
        const bool direct = rng() % 2u;
        uint64_t states[8];
        std::vector<ds41::grammar::MaskedRow> rows;
        for (int i = 0; i < n; ++i) { states[i] = rng(); rows.push_back({rng(), i, 0, 5 + i, 1.0f}); }
        const std::vector<uint32_t> masks(static_cast<size_t>(n) * ds41::grammar::vocab_words(kVocabSize), 0x5A5A5A5Au);
        Meeting meeting(world);
        std::vector<std::thread> threads;
        bool ok[kWorldSize], poisoned[kWorldSize];
        uint32_t seqs[kWorldSize];
        long gathers[kWorldSize] = {};
        for (int r = 0; r < world; ++r) threads.emplace_back([&, r] {
            const bool here = r == bad;
            Ds41Tp4Runtime rt;
            Mesh mesh(meeting, r, world, direct);
            rt.weights_store = {world, r, {}, {}};
            rt.weights_store.head.rows = static_cast<int>(small_range(r, world).size());
            rt.logits_store.assign(static_cast<size_t>(8 * world) * small_range(0, world).size(), 0.0f);
            rt.d_masked_logits_ = rt.logits_store.data();
            if (r == 0) { rt.row_store.assign(8u * static_cast<size_t>(kVocabSize), 0.0f); rt.h_row_logits_ = rt.row_store.data(); }
            rt.batch_hidden.assign(8u * kHiddenSize, 0u);
            for (int i = 0; i < n; ++i) std::memcpy(rt.batch_hidden.data() + i * kHiddenSize, &states[i], 8u);
            rt.d_batch_last_hidden_ = rt.batch_hidden.data();
            rt.dspark_last_batch_m_ = here && fault == kRowOutOfRange ? n - 1 : n;
            rt.logits_ready = !(here && fault == kNotReady);
            rt.comm_seq_ = 77u;
            g_head_offset   = rt.weights_->head_vocab_offset();
            g_copy_fails    = here && fault == kCopy ? fails_in : -1;
            g_sync_fails    = here && fault == kSync ? fails_in : -1;
            g_pending_error = here && fault == kPendingError;
            rt.gather_with([&, r, here](const void* mine, void* all, size_t bytes, uint32_t seq) {
                ++gathers[r];
                std::vector<uint8_t> got(bytes * static_cast<size_t>(world));
                const bool sent = !(here && fault == kSendRefused);
                if (!meeting.exchange(r, Meeting::kGather, seq, sent ? mine : nullptr, got.data(), bytes)) {
                    mesh.ring_faulted = true; // the time is up on every rank, and on the GPU: the peers learn nothing from this call
                    return sent;
                }
                if (here && fault == kRing) mesh.ring_faulted = true; // the old logits stay, and the call returns as if all was well
                else std::memcpy(all, got.data(), got.size());
                return !(here && fault == kSendFailsLate);
            });
            rt.comm_.check_fault = [&] { return !mesh.ring_faulted; };
            rt.comm_.vote_bool = [&](bool local, bool* all, uint32_t seq, bool queued) { return mesh.vote_bool_all_ranks(local, all, seq, queued); };
            rt.comm_.allreduce_argmax = [&, r](DistributedArgmaxCandidate* best, int m, uint32_t seq) {
                if (!mesh.direct_mr && g_broken) return false; // drain_legacy_qp_gpu_reads(): this rank sends nothing
                std::vector<DistributedArgmaxCandidate> all(static_cast<size_t>(m * world));
                if (!meeting.exchange(r, Meeting::kDraw, seq, best, all.data(), sizeof(*best) * static_cast<size_t>(m))) return false;
                for (int i = 0; i < m * world; ++i) {
                    const auto& c = all[static_cast<size_t>(i)];
                    auto& b = best[i % m];
                    if (c.score > b.score || (c.score == b.score && c.token_id < b.token_id)) b = c;
                }
                return true;
            };
            const float* logits = nullptr;
            TokenSampleOutput drawn[8];
            std::string err;
            ok[r] = draws ? rt.sample_rows_masked(rows.data(), n, masks.data(), drawn, &err) : rt.gather_row_logits(rows.data(), n, &logits, &err);
            poisoned[r] = mesh.poisoned;
            seqs[r] = rt.comm_seq_;
            REQUIRE(ok[r] == err.empty() && (logits != nullptr) == (ok[r] && r == 0 && !draws));
            for (int i = 0; ok[r] && i < n; ++i) {
                std::vector<float> want(static_cast<size_t>(kVocabSize));
                for (int32_t v = 0; v < kVocabSize; ++v) want[static_cast<size_t>(v)] = logit_of(states[i], v);
                if (logits) REQUIRE(std::memcmp(logits + i * kVocabSize, want.data(), want.size() * sizeof(float)) == 0);
                const uint32_t words = ds41::grammar::vocab_words(kVocabSize);
                const auto one = ds41::grammar::sample_masked_token_exact(want.data(), kVocabSize, static_cast<uint64_t>(rows[static_cast<size_t>(i)].position),
                    ds41::SampleParams{rows[static_cast<size_t>(i)].seed, 1.0f, 1.0f, 0}, masks.data(), words);
                if (draws) REQUIRE(drawn[i].token_id == one.token_id && std::memcmp(&drawn[i].best_score, &one.score, sizeof(double)) == 0);
            }
        });
        for (auto& t : threads) t.join();
        const bool exchanged = fault == kRing || fault == kSendRefused || fault == kSendFailsLate; // in the all-gather, which one rank alone has not
        const bool fails = fault != kNo && !(exchanged && world == 1);
        const bool ends_early = fault == kNotReady || fault == kRowOutOfRange || fault == kPendingError || (fault == kCopy && fails_in <= n) ||
                                (fault == kSync && fails_in == 0);
        REQUIRE(!meeting.broken && meeting.here == 0);
        REQUIRE(meeting.held == (world == 1 ? 0 : fails && (draws || ends_early) ? 1 : draws ? 2 : 3));
        for (int r = 0; r < world; ++r) {
            REQUIRE(ok[r] == !fails && seqs[r] == 77u + static_cast<uint32_t>(meeting.held) && gathers[r] == (world > 1 && !draws && !ends_early));
            // Without Direct-MR a vote waits for the GPU first, so a broken stream is a fault of the transport.
            REQUIRE(poisoned[r] == (world > 1 && (fault == kRing || fault == kSendRefused || (fault == kSync && !direct))));
        }
        ++seen[draws][fault];
    }
    g_head_offset = 0;
    std::printf("[PASS] %d calls with a thread per rank: all ranks end alike, after the same exchanges. What went wrong on one of them:", rounds);
    for (int d = 0; d < 2; ++d) {
        std::printf("%s", d ? "\n       masked draw:" : "\n       logits gathered:");
        for (int f = 0; f < (d ? kNotReady : kFaults); ++f) {
            std::printf("%s %s %ld", f ? "," : "", names[f], seen[d][f]);
            REQUIRE(seen[d][f] > rounds / 40);
        }
    }
    std::printf("\n");
}
} // namespace small

int main() {
    try { small::test_queue_failures(); }
    catch (...) { REQUIRE(false && "exception escaped before the vote"); }
    small::test_ranks_in_step(3000);
    small::test_redraw_witness();
    small::test_steps(4000);
    return 0;
}
