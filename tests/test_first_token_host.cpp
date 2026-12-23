// tests/test_first_token_host.cpp — DS41_FIRST_TOKEN_FIRST: what may run after the first token, and that it changes nothing

#include "ds41_first_token.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ft = ds41::first_token;

namespace {

int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

void test_env() {
    CHECK(ft::parse_env(nullptr) && ft::parse_env("") && ft::parse_env("1"));
    CHECK(!ft::parse_env("0") && !ft::parse_env("off"));
}

// Prompt with repeats of few symbols: the index proposes only tokens it has seen inside its match window.
std::vector<int32_t> make_prompt(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> p(n);
    for (size_t i = 0u; i < n; ++i) {
        p[i] = (i >= 64u && rng() % 8u != 0u) ? p[i - 64u] : static_cast<int32_t>(rng() % 5u);
    }
    return p;
}

// The request state before (index built in submit) and after (armed in submit, flushed by the commit
// hook) must give the same drafts after every committed token.
void test_deferred_index_equals_eager_index() {
    size_t hits = 0u;
    for (size_t n : {size_t{0}, size_t{1}, size_t{6}, size_t{7}, size_t{14}, size_t{1000}, size_t{65535}, size_t{65536}, size_t{70000}}) {
        const auto prompt = make_prompt(n, static_cast<uint32_t>(n) + 1u);
        const size_t tail = std::min(n, ft::kIndexTailTokens);

        ds41::SkeletonSamIndex eager;
        eager.append_tokens(prompt.data() + (n - tail), tail);

        ds41::SkeletonSamIndex late;
        ft::PendingPromptIndex pending;
        pending.armed = true;
        CHECK(late.history_size() == 0u);

        std::vector<int32_t> ctx(prompt.end() - static_cast<std::ptrdiff_t>(std::min<size_t>(n, 12u)), prompt.end());
        for (int step = 0; step < 100; ++step) {
            const int32_t tok = n > 64u ? prompt[n - 64u + static_cast<size_t>(step) % 64u] : step;
            pending.flush(late, prompt);
            late.append_tokens(&tok, 1u);
            eager.append_tokens(&tok, 1u);
            CHECK(!pending.armed);
            ctx.push_back(tok);
            const auto a = eager.extend_chain(ctx, 8);
            CHECK(a == late.extend_chain(ctx, 8));
            hits += a.size();
        }
        CHECK(late.history_size() == tail + 100u && eager.history_size() == late.history_size());
    }
    CHECK(hits > 1000u); // the comparison above was not between empty answers
}

struct ThrowingIndex {
    int appended = 0;
    int resets = 0;
    void append_tokens(const int32_t*, size_t n) {
        if (n > 1u) {
            ++appended; // partly built
            throw std::bad_alloc();
        }
        ++appended;
    }
    void reset() noexcept {
        appended = 0;
        ++resets;
    }
};

void test_out_of_memory_loses_drafts_not_the_request() {
    const std::vector<int32_t> prompt(100u, 7);
    ThrowingIndex idx;
    ft::PendingPromptIndex pending;
    pending.flush(idx, prompt); // not armed: DS41_FIRST_TOKEN_FIRST=0 built it in submit
    CHECK(idx.appended == 0 && idx.resets == 0);
    pending.armed = true;
    pending.flush(idx, prompt);
    CHECK(idx.appended == 0 && idx.resets == 1 && !pending.armed);
    const int32_t tok = 1;
    pending.flush(idx, prompt); // no second attempt
    idx.append_tokens(&tok, 1u);
    CHECK(idx.appended == 1 && idx.resets == 1);
}

void test_maintenance_decision() {
    ft::MaintInput in{};
    in.due = true;
    in.carries_last_token = true;
    CHECK(ft::defer_maintenance(in));
    in.deferred_ms = ft::kMaxMaintDeferMs - 1;
    CHECK(ft::defer_maintenance(in));
    in.deferred_ms = ft::kMaxMaintDeferMs;
    CHECK(!ft::defer_maintenance(in));
    in.deferred_ms = 0;
    for (bool ft::MaintInput::* need : {&ft::MaintInput::enabled, &ft::MaintInput::due, &ft::MaintInput::carries_last_token}) {
        ft::MaintInput off = in;
        off.*need = false;
        CHECK(!ft::defer_maintenance(off));
    }
}

// Same bookkeeping as defer_step_maintenance_locked, with a tick that is due every `period` ms.
int64_t longest_tick_gap(int step_ms, int period, int finish_every, bool enabled) {
    int64_t last_tick = 0, since = -1, longest = 0;
    int step = 0;
    for (int64_t now = step_ms; now < 60000; now += step_ms, ++step) {
        ft::MaintInput in{};
        in.enabled = enabled;
        in.due = now - last_tick >= period;
        in.carries_last_token = step % finish_every == 0;
        in.deferred_ms = since >= 0 ? now - since : 0;
        if (ft::defer_maintenance(in)) {
            if (since < 0) since = now;
            continue;
        }
        since = -1;
        if (in.due) {
            longest = std::max(longest, now - last_tick);
            last_tick = now;
        }
    }
    return longest;
}

// Memory given back late is memory another process misses: on a server where every step ends some
// request the ticks still run, at most the deferral limit and one step later than before.
void test_busy_server_keeps_its_ticks() {
    for (int step_ms : {5, 20, 60, 400}) {
        for (int period : {250, 500}) {
            for (int finish_every : {1, 2, 7}) {
                const int64_t before = longest_tick_gap(step_ms, period, finish_every, false);
                const int64_t after = longest_tick_gap(step_ms, period, finish_every, true);
                CHECK(before > 0 && after >= before);
                CHECK(after <= before + ft::kMaxMaintDeferMs + step_ms);
            }
        }
    }
}

std::string slurp(const char* path) {
    std::ifstream in(path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

size_t count(const std::string& s, const std::string& what) {
    size_t n = 0u;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
    return n;
}

// The engine cannot be built on a host without CUDA, so its order is pinned here by source position.
void test_engine_order() {
    const std::string step = slurp("src/engine/12_step_tp4.cuh");
    const std::string req = slurp("src/engine/01_request_state.cuh");
    const std::string api = slurp("src/engine/14_c_api.cuh");
    CHECK(!step.empty() && !req.empty() && !api.empty());

    // One emitter for cold, batched and cached prompts; its token leaves before anything learns.
    CHECK(count(step, "emit_first_token_locked(") == 4u);
    const size_t emit = step.find("inline ds41_status_t emit_first_token_locked(");
    const size_t publish = step.find("publish_early_locked(engine, produced);", emit);
    const size_t mark = step.find("r.unlearned_first_token = tok;", emit);
    const size_t learn = step.find("inline void learn_first_tokens_locked(");
    CHECK(emit < publish && publish < mark && mark < learn && learn != std::string::npos);

    // Learning runs once per step, after the last prefill and before the decode pass reads drafts.
    CHECK(count(step, "learn_first_tokens_locked(") == 2u);
    const size_t call = step.find("    learn_first_tokens_locked(engine, req_ids);");
    const size_t last_emit = step.rfind("emit_first_token_locked(");
    const size_t decode = step.find("// 3. Batched Decode across all active decode slots");
    CHECK(last_emit < call && call < decode && decode != std::string::npos);

    // The prompt goes into the index before the first committed token does.
    const size_t hook = req.find("void on_committed_token(int32_t tok) {");
    const size_t flush = req.find("sam_prompt.flush(sam, prompt);", hook);
    const size_t append = req.find("sam.append_tokens(&tok, 1);", hook);
    CHECK(hook != std::string::npos && flush < append && append != std::string::npos);

    // Both ticks after a step obey the same decision.
    CHECK(api.find("if (!defer_maint && engine->nvme_kv && !nvme_kv_tick_locked(engine))") != std::string::npos);
    CHECK(api.find("if (!defer_maint && engine->kv_vmm_enabled && !kv_vmm_shrink_tick_locked(engine") != std::string::npos);
}

} // namespace

int main() {
    test_env();
    test_deferred_index_equals_eager_index();
    test_out_of_memory_loses_drafts_not_the_request();
    test_maintenance_decision();
    test_busy_server_keeps_its_ticks();
    test_engine_order();
    std::printf("[PASS] test_first_token_host (%d checks)\n", g_checks);
    return 0;
}
