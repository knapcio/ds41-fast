// tests/test_dual_glp_host.cpp — host tests for simultaneous stock + Weightless GLP serving (Issue #59):
//   1. Backwards-compatible C ABI layout, DS41_CAP_PER_REQ_GLP, and fail-closed flag resolution.
//   2. Prefix cache, prefix park, prefix resume, and in-flight live-donor isolation between
//      stock (namespace_id = 0) and steered GLP (namespace_id != 0) requests on identical prompts.
//   3. Fair mixed-class decode & prefill partitioning (homogeneous GLP steps, zero starvation,
//      prefill batch grouping never mixes stock and GLP slices).
//   4. CUDA Graph cache key & segment-key separation (`DecodeGraphKey::glp_active`), ensuring
//      alternating stock and GLP decode steps reuse distinct cached graphs with zero collision.
//   5. End-to-end mock_engine verification:
//      - 0-ULP stock parity: GLP-loaded engine with DS41_REQ_FLAG_GLP_DISABLE matches stock
//        engine (without --glp) bit-for-bit on both token generation and prompt logprobs.
//      - Steered output: DS41_REQ_FLAG_GLP_ENABLE produces distinct steered tokens & logprobs.
//      - Alpha == 0 identity control: DS41_REQ_FLAG_GLP_ENABLE works cleanly when --glp is
//        loaded with alpha = 0 (0-ULP no-op) while keeping cache namespaces separate.
//      - Mock prefix cache isolation: identical prompt under stock vs GLP never cross-hits.
//      - Mixed concurrent requests (stock + GLP active simultaneously) all finish cleanly with
//        exact respective outputs and zero starvation.

#include "ds41_decode_graph.hpp"
#include "ds41_dual_glp.hpp"
#include "ds41_fast.h"
#include "ds41_glp.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <unistd.h>

#define REQUIRE(cond)                                                                           \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace {

static std::string write_synthetic_glp_v3_file(const std::string& tag, float alpha_default) {
    // Minimal valid GGUF v3 GLP file accepted by ds41::load_glp_gguf:
    //   1 unit-norm FP32 vector of width 5120 at layer 1, hook_point = hc_fold_pre_engram.
    const std::string path =
        "/tmp/ds41_dual_glp_test_" + tag + "_" + std::to_string(static_cast<long long>(::getpid())) + ".gguf";

    constexpr uint32_t kGgufTypeUint32  = 4u;
    constexpr uint32_t kGgufTypeFloat32 = 6u;
    constexpr uint32_t kGgufTypeString  = 8u;
    constexpr uint32_t kGgmlTypeF32     = 0u;
    constexpr uint64_t kAlign           = 32u;
    constexpr int      kHidden          = 5120;

    std::vector<uint8_t> buf;
    auto push_u32 = [&](uint32_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto push_u64 = [&](uint64_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto push_f32 = [&](float v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto push_str = [&](const std::string& s) {
        push_u64(static_cast<uint64_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        push_str(k);
        push_u32(kGgufTypeUint32);
        push_u32(v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        push_str(k);
        push_u32(kGgufTypeFloat32);
        push_f32(v);
    };
    auto kv_str = [&](const std::string& k, const std::string& v) {
        push_str(k);
        push_u32(kGgufTypeString);
        push_str(v);
    };

    // Header: magic "GGUF", version 3, tensor_count = 1, kv_count = 6
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u);
    push_u64(1u);
    push_u64(6u);

    kv_u32("general.alignment", static_cast<uint32_t>(kAlign));
    kv_u32("glp.spec_version", 3u);
    kv_str("glp.mode", "project");
    kv_u32("glp.rank", 1u);
    kv_str("glp.hook_point", "hc_fold_pre_engram");
    kv_f32("glp.alpha_default", alpha_default);

    // Tensor header: direction.1, shape [5120], F32, offset 0
    push_str("direction.1");
    push_u32(1u);
    push_u64(static_cast<uint64_t>(kHidden));
    push_u32(kGgmlTypeF32);
    push_u64(0u);

    while ((buf.size() % kAlign) != 0u) buf.push_back(0u);

    std::vector<float> dir(static_cast<size_t>(kHidden), 0.0f);
    dir[0] = 1.0f; // exact unit norm
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(dir.data());
    buf.insert(buf.end(), raw, raw + dir.size() * sizeof(float));

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.close();
    REQUIRE(out.good());
    return path;
}

static void test_abi_and_flag_resolution() {
    // 1. Backwards-compatible C ABI layout check
    static_assert(DS41_ABI_VERSION == 3u, "ABI version must stay 3");
    static_assert(sizeof(ds41_submit_opts_t) == 16u, "ds41_submit_opts_t size must remain 16");
    static_assert(offsetof(ds41_submit_opts_t, cache_salt_hash) == 0u, "");
    static_assert(offsetof(ds41_submit_opts_t, ignore_eos) == 8u, "");
    static_assert(offsetof(ds41_submit_opts_t, flags) == 9u, "");
    static_assert(offsetof(ds41_submit_opts_t, reserved) == 10u, "");
    static_assert((DS41_CAP_PER_REQ_GLP & (DS41_CAP_PER_REQ_GLP - 1ULL)) == 0ULL, "power of two");

    // 2. resolve_request_glp: stock engine (no --glp loaded)
    {
        auto r0 = ds41::dual_glp::resolve_request_glp(0u, false, false, 0ULL);
        REQUIRE(r0.valid && !r0.glp_active && r0.cache_namespace_id == 0ULL);

        auto r_dis = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_DISABLE, false, false, 0ULL);
        REQUIRE(r_dis.valid && !r_dis.glp_active && r_dis.cache_namespace_id == 0ULL);

        auto r_en = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_ENABLE, false, false, 0ULL);
        REQUIRE(!r_en.valid);

        auto r_both = ds41::dual_glp::resolve_request_glp(
            DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE, false, false, 0ULL);
        REQUIRE(!r_both.valid);

        auto r_unk = ds41::dual_glp::resolve_request_glp(0x80u, false, false, 0ULL);
        REQUIRE(!r_unk.valid);

        // DS41_REQ_FLAG_GRAMMAR changes neither the GLP choice nor the cache namespace, for every engine and flag.
        for (const bool loaded : {false, true}) {
            for (const uint8_t f : {0u, DS41_REQ_FLAG_GLP_DISABLE, DS41_REQ_FLAG_GLP_ENABLE, DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE}) {
                const uint64_t ns = loaded ? 0x9E3779B97F4A7C15ULL : 0ULL;
                const auto a = ds41::dual_glp::resolve_request_glp(f, loaded, loaded, ns);
                const auto b = ds41::dual_glp::resolve_request_glp(static_cast<uint8_t>(f | DS41_REQ_FLAG_GRAMMAR), loaded, loaded, ns);
                REQUIRE(a.valid == b.valid && a.glp_active == b.glp_active && a.cache_namespace_id == b.cache_namespace_id);
            }
        }
    }

    // 3. resolve_request_glp: GLP-loaded engine (alpha > 0, glp_active = true, ns != 0)
    {
        constexpr uint64_t kGlpNs = 0x123456789ABCDEF0ULL;
        // Legacy default (flags == 0): inherits engine-global GLP state
        auto r_def = ds41::dual_glp::resolve_request_glp(0u, true, true, kGlpNs);
        REQUIRE(r_def.valid && r_def.glp_active && r_def.cache_namespace_id == kGlpNs);

        // Explicit disable: stock 0-ULP path and stock cache namespace (0)
        auto r_dis = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_DISABLE, true, true, kGlpNs);
        REQUIRE(r_dis.valid && !r_dis.glp_active && r_dis.cache_namespace_id == 0ULL);

        // Explicit enable: steered path and GLP cache namespace
        auto r_en = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_ENABLE, true, true, kGlpNs);
        REQUIRE(r_en.valid && r_en.glp_active && r_en.cache_namespace_id == kGlpNs);

        // Conflicting / unknown bits still fail closed
        REQUIRE(!ds41::dual_glp::resolve_request_glp(
            DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE, true, true, kGlpNs).valid);
        REQUIRE(!ds41::dual_glp::resolve_request_glp(0x08u, true, true, kGlpNs).valid);
    }

    // 4. resolve_request_glp: GLP-loaded engine with alpha == 0 (identity control)
    {
        constexpr uint64_t kZeroAlphaNs = 0xCAFEBABE00000001ULL;
        auto r_en = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_ENABLE, true, false, kZeroAlphaNs);
        REQUIRE(r_en.valid && !r_en.glp_active && r_en.cache_namespace_id == kZeroAlphaNs);

        auto r_dis = ds41::dual_glp::resolve_request_glp(DS41_REQ_FLAG_GLP_DISABLE, true, false, kZeroAlphaNs);
        REQUIRE(r_dis.valid && !r_dis.glp_active && r_dis.cache_namespace_id == 0ULL);
    }
}

static void test_prefix_and_inflight_isolation() {
    constexpr uint64_t kStockNs = 0ULL;
    constexpr uint64_t kGlpNs   = 0x9E3779B97F4A7C15ULL;

    // Identical prompt of 16,384 tokens
    std::vector<int32_t> prompt(16384u);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>(100 + (i * 37u) % 50000u);
    }

    // 1. ParkedSlotPrefixManager isolation across stock vs GLP namespaces
    ds41::ParkedSlotPrefixManager mgr;
    mgr.set_cache_namespace_id(kGlpNs); // engine global default is GLP
    std::vector<ds41::ParkedSlotPrefixManager::CheckpointEntry> ckpts = {{0, 16384}};
    REQUIRE(mgr.park_slot_in_namespace(0, prompt, ckpts, kStockNs, 0ULL));

    // Stock lookup hits slot 0; GLP lookup MUST miss!
    auto m_stock = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), kStockNs, 0ULL);
    REQUIRE(m_stock.found && m_stock.slot_id == 0 && m_stock.hit_len == 16384);

    auto m_glp_before = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), kGlpNs, 0ULL);
    REQUIRE(!m_glp_before.found);

    // LCP candidates for prefix resume also isolate by namespace!
    auto lcp_stock = mgr.lcp_candidates_in_namespace(prompt.data(), prompt.size(), 1024, kStockNs, 0ULL);
    REQUIRE(lcp_stock.size() == 1u && lcp_stock[0].slot_id == 0 && lcp_stock[0].lcp == 16384);

    auto lcp_glp_before = mgr.lcp_candidates_in_namespace(prompt.data(), prompt.size(), 1024, kGlpNs, 0ULL);
    REQUIRE(lcp_glp_before.empty());

    // Now park the exact same prompt under the GLP namespace on slot 1
    REQUIRE(mgr.park_slot_in_namespace(1, prompt, ckpts, kGlpNs, 0ULL));
    auto m_stock2 = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), kStockNs, 0ULL);
    auto m_glp2   = mgr.find_longest_match_in_namespace(prompt.data(), prompt.size(), kGlpNs, 0ULL);
    REQUIRE(m_stock2.found && m_stock2.slot_id == 0);
    REQUIRE(m_glp2.found && m_glp2.slot_id == 1);

    // 2. In-flight live donor isolation (DS41_PREFIX_INFLIGHT_SHARE)
    namespace pr = ds41::prefix_resume;
    pr::LiveDonor glp_donor{};
    glp_donor.slot_id      = 2;
    glp_donor.request_id   = 1001;
    glp_donor.serial       = 77;
    glp_donor.namespace_id = kGlpNs;
    glp_donor.salt_id      = 0ULL;
    glp_donor.tokens       = prompt.data();
    glp_donor.prompt_len   = static_cast<int32_t>(prompt.size());
    glp_donor.prefill_done = static_cast<int32_t>(prompt.size());
    glp_donor.seq_len      = static_cast<int32_t>(prompt.size());
    glp_donor.prov.observe_prefill_chunk(0, 16384, 16384, 16384);

    std::vector<pr::LiveDonor> donors = {glp_donor};

    // Stock request with identical prompt MUST NOT attach to or hold on a GLP live donor!
    pr::InflightRequest stock_rq{};
    stock_rq.prompt       = prompt.data();
    stock_rq.prompt_len   = static_cast<int32_t>(prompt.size());
    stock_rq.namespace_id = kStockNs;
    stock_rq.salt_id      = 0ULL;
    stock_rq.level        = pr::kLevelCone;
    stock_rq.chunk        = 16384;

    auto ch_stock = pr::choose_live_donor(stock_rq, donors, [](const pr::LiveDonor&, int32_t lcp) { return lcp; });
    REQUIRE(ch_stock.action == pr::InflightAction::kNone);

    // Same-namespace GLP request DOES attach cleanly
    pr::InflightRequest glp_rq = stock_rq;
    glp_rq.namespace_id = kGlpNs;
    auto ch_glp = pr::choose_live_donor(glp_rq, donors, [](const pr::LiveDonor&, int32_t lcp) { return lcp; });
    REQUIRE(ch_glp.action == pr::InflightAction::kAttach && ch_glp.slot_id == 2);
}

static void test_mixed_class_scheduling_and_prefill_grouping() {
    // 1. Homogeneous batches remain untouched and never flip the RR preference
    {
        std::unordered_map<uint64_t, bool> glp_map = {{1, false}, {2, false}, {3, true}, {4, true}};
        auto glp_of = [&](uint64_t id) { return glp_map.at(id); };
        bool pref = false;
        bool was_mixed = true;

        std::vector<uint64_t> all_stock = {1, 2};
        bool step_glp = ds41::dual_glp::partition_homogeneous_glp_batch(all_stock, glp_of, pref, &was_mixed);
        REQUIRE(!step_glp && !was_mixed && all_stock.size() == 2u && !pref);

        std::vector<uint64_t> all_steered = {3, 4};
        step_glp = ds41::dual_glp::partition_homogeneous_glp_batch(all_steered, glp_of, pref, &was_mixed);
        REQUIRE(step_glp && !was_mixed && all_steered.size() == 2u && !pref);
    }

    // 2. Mixed batches alternate fairly with zero starvation
    {
        std::unordered_map<uint64_t, bool> glp_map = {
            {10, false}, {11, true}, {12, false}, {13, true}, {14, false}
        };
        auto glp_of = [&](uint64_t id) { return glp_map.at(id); };
        bool pref = false;
        int stock_steps = 0;
        int steered_steps = 0;
        for (int step = 0; step < 10; ++step) {
            std::vector<uint64_t> ids = {10, 11, 12, 13, 14};
            bool was_mixed = false;
            const bool step_glp = ds41::dual_glp::partition_homogeneous_glp_batch(ids, glp_of, pref, &was_mixed);
            REQUIRE(was_mixed);
            REQUIRE(!ids.empty());
            for (uint64_t id : ids) {
                REQUIRE(glp_of(id) == step_glp);
            }
            if (step_glp) {
                REQUIRE(ids == std::vector<uint64_t>({11, 13}));
                ++steered_steps;
            } else {
                REQUIRE(ids == std::vector<uint64_t>({10, 12, 14}));
                ++stock_steps;
            }
        }
        REQUIRE(stock_steps == 5 && steered_steps == 5);
    }

    // 3. Prefill plan partitioning + group_prefill_slices never pack mixed GLP slices together
    {
        std::vector<ds41::PrefillSlicePlan> plan = {
            {100, 128, true},
            {101, 128, true},
            {102, 128, true},
            {103, 128, true},
        };
        std::unordered_map<uint64_t, bool> glp_map = {
            {100, false}, {101, true}, {102, false}, {103, true}
        };
        std::vector<uint8_t> classes;
        auto ordered = plan;
        ds41::dual_glp::partition_prefill_plan_by_glp(
            ordered, [&](uint64_t id) { return glp_map.at(id); }, classes);
        REQUIRE(ordered.size() == 4u && classes.size() == 4u);
        // Stock first (100, 102), steered second (101, 103)
        REQUIRE(ordered[0].request_id == 100 && classes[0] == 0u);
        REQUIRE(ordered[1].request_id == 102 && classes[1] == 0u);
        REQUIRE(ordered[2].request_id == 101 && classes[2] == 1u);
        REQUIRE(ordered[3].request_id == 103 && classes[3] == 1u);

        auto groups = ds41::group_prefill_slices(ordered, 4096, true, 2048, 512, nullptr, true, &classes);
        REQUIRE(groups.size() == 2u);
        REQUIRE(groups[0].start_idx == 0u && groups[0].count == 2u && groups[0].is_batched);
        REQUIRE(groups[1].start_idx == 2u && groups[1].count == 2u && groups[1].is_batched);

        // Even on un-reordered alternating classes, group_prefill_slices refuses to mix classes!
        std::vector<uint8_t> alt_classes = {0u, 1u, 0u, 1u};
        auto alt_groups = ds41::group_prefill_slices(plan, 4096, true, 2048, 512, nullptr, true, &alt_classes);
        REQUIRE(alt_groups.size() == 4u);
        for (const auto& g : alt_groups) {
            REQUIRE(g.count == 1u && !g.is_batched);
        }
    }
}

static void test_decode_graph_key_separation() {
    using namespace ds41::runtime;

    DecodeGraphKey stock_base{};
    stock_base.M             = 4;
    stock_base.short_ctx     = 0;
    stock_base.all_same_slot = 1;
    stock_base.do_head       = 1;
    stock_base.engram_mask   = 3;
    stock_base.glp_active    = 0;
    stock_base.generation    = 1;

    DecodeGraphKey glp_base = stock_base;
    glp_base.glp_active = 1;

    REQUIRE(!(stock_base == glp_base));
    DecodeGraphKeyHash hasher;
    REQUIRE(hasher(stock_base) != hasher(glp_base));

    // Segment normalization MUST preserve glp_active across Full, SegA, SegB, SegC
    for (uint8_t seg : {kDecodeGraphSegmentFull, kDecodeGraphSegmentA, kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
        const DecodeGraphKey sk = make_decode_graph_segment_key(stock_base, seg, 3u);
        const DecodeGraphKey gk = make_decode_graph_segment_key(glp_base, seg, 3u);
        REQUIRE(sk.glp_active == 0u);
        REQUIRE(gk.glp_active == 1u);
        REQUIRE(!(sk == gk));
        REQUIRE(hasher(sk) != hasher(gk));
    }

    // DecodeGraphCacheT keeps separate entries for stock vs GLP with zero collisions or evictions
    struct CountingDestroy {
        int* destroyed = nullptr;
        void operator()(int) const noexcept { if (destroyed) ++(*destroyed); }
    };
    int destroyed = 0;
    DecodeGraphCacheT<int, CountingDestroy> cache(CountingDestroy{&destroyed}, 64u);
    REQUIRE(cache.should_capture_on_miss(stock_base));
    REQUIRE(cache.should_capture_on_miss(glp_base));
    cache.insert(stock_base, 100);
    cache.insert(glp_base, 200);
    REQUIRE(cache.stats().cached_entries == 2u);
    REQUIRE(destroyed == 0);

    for (int i = 0; i < 8; ++i) {
        int exec_s = -1, exec_g = -1;
        REQUIRE(cache.find(stock_base, exec_s) && exec_s == 100);
        REQUIRE(cache.find(glp_base, exec_g) && exec_g == 200);
    }
    const auto st = cache.stats();
    REQUIRE(st.hits == 16u);
    REQUIRE(st.captures == 2u);
    REQUIRE(st.evictions == 0u);
}

static std::vector<int32_t> drain_request(ds41_engine_t* eng, uint64_t req_id) {
    std::vector<int32_t> toks;
    ds41_step_token_t ev[64];
    bool finished = false;
    for (int iter = 0; iter < 512 && !finished; ++iter) {
        size_t n = 0;
        REQUIRE(ds41_engine_step(eng, ev, 64, &n) == DS41_OK);
        for (size_t i = 0; i < n; ++i) {
            if (ev[i].request_id != req_id) continue;
            toks.push_back(ev[i].token_id);
            if (ev[i].is_finished) {
                finished = true;
            }
        }
    }
    REQUIRE(finished);
    return toks;
}

static void test_mock_engine_dual_glp_end_to_end() {
    const std::string glp_path = write_synthetic_glp_v3_file("alpha1", 1.0f);
    const std::string glp_zero_path = write_synthetic_glp_v3_file("alpha0", 0.0f);

    auto make_cfg = [](const char* glp_file, float alpha, uint8_t has_alpha) {
        ds41_init_cfg_t cfg{};
        cfg.abi_version = DS41_ABI_VERSION;
        cfg.rank = 0;
        cfg.world_size = 1;
        cfg.max_model_len = 4096;
        cfg.kv_pool_tokens = 16384;
        cfg.max_slots = 8;
        cfg.min_free_ram_mib = 1024;
        cfg.reuse_exact = 1;
        cfg.enable_skeleton_sam = 1;
        cfg.enable_conf_alloc = 1;
        cfg.glp_path = glp_file;
        cfg.glp_alpha = alpha;
        cfg.glp_has_alpha = has_alpha;
        return cfg;
    };

    const int32_t prompt[12] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
    auto make_params = [](uint64_t req_id) {
        ds41_req_params_t p{};
        p.request_id = req_id;
        p.seed = 42;
        p.temperature = 0.0f;
        p.top_p = 1.0f;
        p.top_k = 0;
        p.max_tokens = 8;
        p.reasoning_effort = 0;
        p.thinking_mode = 0;
        return p;
    };

    // 1. Stock engine (no --glp) baseline outputs & prompt logprobs
    std::vector<int32_t> stock_ref_tokens;
    std::vector<float>   stock_ref_lp(12, 0.0f);
    {
        auto cfg = make_cfg(nullptr, 0.0f, 0u);
        ds41_engine_t* eng = nullptr;
        REQUIRE(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);

        ds41_engine_info_t info{};
        REQUIRE(ds41_engine_info(eng, &info) == DS41_OK);
        REQUIRE((info.capabilities & DS41_CAP_PER_REQ_GLP) != 0ULL);
        REQUIRE(info.glp_enabled == 0u && info.glp_active == 0u);

        // Requesting GLP_ENABLE on stock engine MUST fail closed
        ds41_submit_opts_t bad_opts{};
        bad_opts.flags = DS41_REQ_FLAG_GLP_ENABLE;
        auto bad_p = make_params(1);
        uint32_t cached = 999;
        REQUIRE(ds41_engine_submit_ex(eng, &bad_p, prompt, 12, &bad_opts, &cached) == DS41_ERR_INVALID_ARG);

        // Stock submission
        auto p = make_params(2);
        REQUIRE(ds41_engine_submit_ex(eng, &p, prompt, 12, nullptr, &cached) == DS41_OK);
        REQUIRE(cached == 0u);
        stock_ref_tokens = drain_request(eng, 2);
        REQUIRE(stock_ref_tokens.size() == 8u);

        // The same prompt with a grammar to follow finds the same cache entry.
        REQUIRE((info.capabilities & DS41_CAP_REQ_FLAG_GRAMMAR) != 0ULL);
        ds41_submit_opts_t grammar_opts{};
        grammar_opts.flags = DS41_REQ_FLAG_GRAMMAR;
        auto p_plain = make_params(3), p_grammar = make_params(4);
        uint32_t cached_plain = 0, cached_grammar = 0;
        REQUIRE(ds41_engine_submit_ex(eng, &p_plain, prompt, 12, nullptr, &cached_plain) == DS41_OK);
        REQUIRE(drain_request(eng, 3) == stock_ref_tokens);
        REQUIRE(ds41_engine_submit_ex(eng, &p_grammar, prompt, 12, &grammar_opts, &cached_grammar) == DS41_OK);
        REQUIRE(drain_request(eng, 4) == stock_ref_tokens);
        REQUIRE(cached_plain == cached_grammar);

        // Prompt logprobs baseline
        REQUIRE(ds41_engine_prompt_logprobs_ex(
            eng, prompt, 12, nullptr, stock_ref_lp.data(), nullptr, nullptr, nullptr, nullptr) == DS41_OK);
        ds41_engine_destroy(eng);
    }

    // 2. GLP-loaded engine (alpha = 1.0): test 0-ULP stock parity, steered diff, cache isolation, & mixed concurrency
    {
        auto cfg = make_cfg(glp_path.c_str(), 1.0f, 1u);
        ds41_engine_t* eng = nullptr;
        REQUIRE(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);

        ds41_engine_info_t info{};
        REQUIRE(ds41_engine_info(eng, &info) == DS41_OK);
        REQUIRE((info.capabilities & DS41_CAP_PER_REQ_GLP) != 0ULL);
        REQUIRE(info.glp_enabled == 1u && info.glp_active == 1u);

        // Invalid flag combinations fail closed
        ds41_submit_opts_t both_opts{};
        both_opts.flags = DS41_REQ_FLAG_GLP_DISABLE | DS41_REQ_FLAG_GLP_ENABLE;
        auto bad_p = make_params(10);
        uint32_t cached = 0;
        REQUIRE(ds41_engine_submit_ex(eng, &bad_p, prompt, 12, &both_opts, &cached) == DS41_ERR_INVALID_ARG);
        REQUIRE(ds41_engine_prompt_logprobs_ex(
            eng, prompt, 12, &both_opts, stock_ref_lp.data(), nullptr, nullptr, nullptr, nullptr) == DS41_ERR_INVALID_ARG);

        // 2a. Stock request (DS41_REQ_FLAG_GLP_DISABLE) -> 0-ULP bit-identical to stock engine!
        ds41_submit_opts_t stock_opts{};
        stock_opts.flags = DS41_REQ_FLAG_GLP_DISABLE;
        auto p_stock = make_params(11);
        REQUIRE(ds41_engine_submit_ex(eng, &p_stock, prompt, 12, &stock_opts, &cached) == DS41_OK);
        REQUIRE(cached == 0u); // cold first time
        auto toks_stock = drain_request(eng, 11);
        REQUIRE(toks_stock == stock_ref_tokens);

        // 2b. Steered request (DS41_REQ_FLAG_GLP_ENABLE) with IDENTICAL prompt -> MUST NOT hit stock prefix cache
        //     and MUST produce steered tokens different from stock!
        ds41_submit_opts_t glp_opts{};
        glp_opts.flags = DS41_REQ_FLAG_GLP_ENABLE;
        auto p_glp = make_params(12);
        REQUIRE(ds41_engine_submit_ex(eng, &p_glp, prompt, 12, &glp_opts, &cached) == DS41_OK);
        REQUIRE(cached == 0u); // strict cache isolation vs stock!
        auto toks_glp = drain_request(eng, 12);
        REQUIRE(toks_glp.size() == 8u);
        REQUIRE(toks_glp != stock_ref_tokens);

        // 2c. Second stock & second GLP requests hit THEIR OWN caches and match their respective outputs!
        auto p_stock2 = make_params(13);
        REQUIRE(ds41_engine_submit_ex(eng, &p_stock2, prompt, 12, &stock_opts, &cached) == DS41_OK);
        REQUIRE(cached == 12u);
        auto toks_stock2 = drain_request(eng, 13);
        REQUIRE(toks_stock2 == stock_ref_tokens);

        auto p_glp2 = make_params(14);
        REQUIRE(ds41_engine_submit_ex(eng, &p_glp2, prompt, 12, &glp_opts, &cached) == DS41_OK);
        REQUIRE(cached == 12u);
        auto toks_glp2 = drain_request(eng, 14);
        REQUIRE(toks_glp2 == toks_glp);

        // 2d. Prompt logprobs_ex: stock matches stock_ref_lp bit-for-bit; GLP differs
        std::vector<float> lp_stock(12, 0.0f), lp_glp(12, 0.0f);
        REQUIRE(ds41_engine_prompt_logprobs_ex(
            eng, prompt, 12, &stock_opts, lp_stock.data(), nullptr, nullptr, nullptr, nullptr) == DS41_OK);
        REQUIRE(ds41_engine_prompt_logprobs_ex(
            eng, prompt, 12, &glp_opts, lp_glp.data(), nullptr, nullptr, nullptr, nullptr) == DS41_OK);
        REQUIRE(std::memcmp(lp_stock.data() + 1, stock_ref_lp.data() + 1, 11 * sizeof(float)) == 0);
        bool any_lp_diff = false;
        for (size_t i = 1; i < 12; ++i) {
            if (std::fabs(lp_glp[i] - lp_stock[i]) > 1e-6f) any_lp_diff = true;
        }
        REQUIRE(any_lp_diff);

        // 2e. Mixed concurrent requests (2 stock + 2 GLP submitted simultaneously)
        auto pc1 = make_params(21), pc2 = make_params(22), pc3 = make_params(23), pc4 = make_params(24);
        REQUIRE(ds41_engine_submit_ex(eng, &pc1, prompt, 12, &stock_opts, &cached) == DS41_OK);
        REQUIRE(ds41_engine_submit_ex(eng, &pc2, prompt, 12, &glp_opts,   &cached) == DS41_OK);
        REQUIRE(ds41_engine_submit_ex(eng, &pc3, prompt, 12, &stock_opts, &cached) == DS41_OK);
        REQUIRE(ds41_engine_submit_ex(eng, &pc4, prompt, 12, &glp_opts,   &cached) == DS41_OK);

        std::unordered_map<uint64_t, std::vector<int32_t>> got;
        std::unordered_map<uint64_t, bool> done;
        ds41_step_token_t ev[64];
        for (int iter = 0; iter < 128; ++iter) {
            size_t n = 0;
            REQUIRE(ds41_engine_step(eng, ev, 64, &n) == DS41_OK);
            // Every step must be homogeneous in GLP class (either stock {21,23} OR GLP {22,24}, never mixed!)
            bool saw_stock = false, saw_glp = false;
            for (size_t i = 0; i < n; ++i) {
                const uint64_t id = ev[i].request_id;
                if (id == 21 || id == 23) saw_stock = true;
                if (id == 22 || id == 24) saw_glp = true;
                got[id].push_back(ev[i].token_id);
                if (ev[i].is_finished) done[id] = true;
            }
            REQUIRE(!(saw_stock && saw_glp));
            if (done[21] && done[22] && done[23] && done[24]) break;
        }
        REQUIRE(done[21] && done[22] && done[23] && done[24]);
        REQUIRE(got[21] == stock_ref_tokens);
        REQUIRE(got[23] == stock_ref_tokens);
        REQUIRE(got[22] == toks_glp);
        REQUIRE(got[24] == toks_glp);

        // 2f. Legacy flags == 0 inherits engine-global GLP steering (backwards compatibility)
        auto p_leg = make_params(30);
        REQUIRE(ds41_engine_submit_ex(eng, &p_leg, prompt, 12, nullptr, &cached) == DS41_OK);
        auto toks_legacy = drain_request(eng, 30);
        REQUIRE(toks_legacy == toks_glp);

        ds41_engine_destroy(eng);
    }

    // 3. GLP-loaded engine with alpha = 0 (identity control): both stock & GLP flags accepted,
    //    both match stock_ref_tokens, and caches remain isolated!
    {
        auto cfg = make_cfg(glp_zero_path.c_str(), 0.0f, 1u);
        ds41_engine_t* eng = nullptr;
        REQUIRE(ds41_engine_create(&cfg, &eng) == DS41_OK && eng != nullptr);

        ds41_submit_opts_t stock_opts{};
        stock_opts.flags = DS41_REQ_FLAG_GLP_DISABLE;
        ds41_submit_opts_t glp_opts{};
        glp_opts.flags = DS41_REQ_FLAG_GLP_ENABLE;

        uint32_t cached = 999;
        auto ps = make_params(41), pg = make_params(42);
        REQUIRE(ds41_engine_submit_ex(eng, &ps, prompt, 12, &stock_opts, &cached) == DS41_OK);
        REQUIRE(cached == 0u);
        auto ts = drain_request(eng, 41);
        REQUIRE(ts == stock_ref_tokens);

        REQUIRE(ds41_engine_submit_ex(eng, &pg, prompt, 12, &glp_opts, &cached) == DS41_OK);
        REQUIRE(cached == 0u);
        auto tg = drain_request(eng, 42);
        REQUIRE(tg == stock_ref_tokens);

        ds41_engine_destroy(eng);
    }

    std::remove(glp_path.c_str());
    std::remove(glp_zero_path.c_str());
}

} // namespace

int main() {
    test_abi_and_flag_resolution();
    test_prefix_and_inflight_isolation();
    test_mixed_class_scheduling_and_prefill_grouping();
    test_decode_graph_key_separation();
    test_mock_engine_dual_glp_end_to_end();
    std::printf("[PASS] test_dual_glp_host (ABI, cache isolation, mixed scheduling, graph keys, mock E2E)\n");
    return 0;
}
