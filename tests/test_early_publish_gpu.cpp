// DS41_EARLY_PUBLISH on GB10: drives build/libds41_fast.so (bring-up runtime, real sm_121a kernels,
// no pack) with ds41_engine_step and ds41_engine_step_early over the same staggered requests and
// requires identical token streams. The TP4 step needs four nodes; compare SSE hashes there.
#include "ds41_fast.h"

#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <map>
#include <tuple>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

using Key = std::tuple<int32_t, int, int>;
using Streams = std::map<uint64_t, std::vector<Key>>;

struct Sink {
    Streams* out;
    size_t early = 0;
};

static void on_early(void* user, const ds41_step_token_t* t, size_t n) {
    auto* s = static_cast<Sink*>(user);
    for (size_t i = 0; i < n; ++i) {
        REQUIRE(t[i].is_finished == 0);
        (*s->out)[t[i].request_id].push_back({t[i].token_id, 0, t[i].finish_reason});
        s->early++;
    }
}

int main(int argc, char** argv) {
    const char* so = (argc >= 2) ? argv[1] : "./build/libds41_fast.so";
    void* h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen(%s): %s\n", so, dlerror()); return 1; }
    auto create  = reinterpret_cast<decltype(&ds41_engine_create)>(dlsym(h, "ds41_engine_create"));
    auto destroy = reinterpret_cast<decltype(&ds41_engine_destroy)>(dlsym(h, "ds41_engine_destroy"));
    auto submit  = reinterpret_cast<decltype(&ds41_engine_submit)>(dlsym(h, "ds41_engine_submit"));
    auto step    = reinterpret_cast<decltype(&ds41_engine_step)>(dlsym(h, "ds41_engine_step"));
    auto step_e  = reinterpret_cast<decltype(&ds41_engine_step_early)>(dlsym(h, "ds41_engine_step_early"));
    REQUIRE(create && destroy && submit && step && step_e);

    enum Mode { kPlain, kEarly, kEarlyEnvOff };
    auto run = [&](Mode mode, size_t* early) {
        setenv("DS41_EARLY_PUBLISH", mode == kEarlyEnvOff ? "0" : "1", 1);
        ds41_init_cfg_t cfg{};
        cfg.abi_version = DS41_ABI_VERSION;
        cfg.world_size = 4;
        cfg.max_slots = 16;
        cfg.max_model_len = 1048576;
        cfg.kv_pool_tokens = 2097152;
        cfg.reuse_exact = cfg.enable_skeleton_sam = cfg.enable_conf_alloc = cfg.enable_prefill_repl = 1;
        ds41_engine_t* eng = nullptr;
        REQUIRE(create(&cfg, &eng) == DS41_OK && eng);
        Streams out;
        Sink sink{&out};
        ds41_step_token_t buf[64];
        for (int s = 0; s < 80; ++s) {
            if (s < 24) {
                std::vector<int32_t> prompt(static_cast<size_t>(3 + (s * 7) % 60));
                for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(i);
                ds41_req_params_t p{static_cast<uint64_t>(100 + s), static_cast<uint64_t>(s), 1.0f, 1.0f, 0,
                                    1 + (s * 5) % 9, 0, 0};
                REQUIRE(submit(eng, &p, prompt.data(), prompt.size()) == DS41_OK);
            }
            size_t n = 0;
            REQUIRE((mode == kPlain ? step(eng, buf, 64, &n)
                                    : step_e(eng, buf, 64, &n, on_early, &sink)) == DS41_OK);
            for (size_t i = 0; i < n; ++i)
                out[buf[i].request_id].push_back({buf[i].token_id, buf[i].is_finished, buf[i].finish_reason});
        }
        destroy(eng);
        *early = sink.early;
        return out;
    };
    size_t e0 = 0, e1 = 0, e2 = 0;
    const Streams plain = run(kPlain, &e0), early = run(kEarly, &e1), off = run(kEarlyEnvOff, &e2);
    size_t total = 0;
    for (const auto& [id, v] : plain) total += v.size();
    REQUIRE(plain.size() == 24u);
    REQUIRE(e0 == 0u && e1 > 0u && e2 == 0u);
    REQUIRE(plain == early);
    REQUIRE(plain == off);
    std::printf("[PASS] test_early_publish_gpu: %zu tokens identical, %zu published early\n", total, e1);
    dlclose(h);
    return 0;
}
