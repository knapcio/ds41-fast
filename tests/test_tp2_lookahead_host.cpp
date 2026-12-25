// ============================================================================
// tests/test_tp2_lookahead_host.cpp: next-layer lookahead of the TP=2 NVMe proxy
//   (`include/ds41_tp2_cross_layer_lookahead.hpp`, DS41_TP2_LOOKAHEAD_MAX)
//   1. Default and parsing of the environment variable
//   2. Predictor: learns real edges, stays silent on random routes, identical on
//      both ranks, never touches the cache directory
//   3. Role-major reads that skip the part of W1/W3 already in memory
//   4. Proxy with the pool the runtime builds (Mode A, 9 MiB file slots, raw or
//      compact residents): probation hits, zero copy, only the missing bytes read
//      on a hit, exact bytes, and the same residency as a rank without lookahead
//   5. A probation slot is not reused while the GPU may still read it
//   6. Hits do not change which misses are admitted when the staging ring overflows
//   7. Requests that meet a read in flight, and hits without admission
//   8. Teardown: nothing writes to a freed ring word or doorbell, and a failed guess faults nothing
//   9. A stalled read-ahead times out and gives its arbiter share back
//  10. Mode B: a hit whose last chunks never complete is not copied into the resident slot
//  11. One source of guesses at a time: the next router on the GPU or the request history
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "tp2_sim_pool.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace tp2_sim;

using Bitmap = std::array<uint64_t, kBitmapWords>;

Bitmap bitmap_of(const std::vector<uint16_t>& eids) {
    Bitmap bm{};
    for (uint16_t e : eids) bm[e >> 6u] |= 1ULL << (e & 63u);
    return bm;
}

void test_env() {
    for (const int world : {1, 2}) {
        const uint32_t by_default = world == 2 ? 4u : 0u; // One node guesses with the next router instead
        const auto max_for = [world](const char* env) { return resolve_lookahead_max(env, true, world); };
        for (const char* env : {static_cast<const char*>(nullptr), "", "-1", "on"}) CHECK(max_for(env) == by_default);
        CHECK(max_for("0") == 0u && max_for("1") == 1u && max_for("4") == 4u && max_for("64") == kLookaheadMaxExperts);
        CHECK(resolve_lookahead_max(nullptr, false, world) == 0u); // Mode B: none
        CHECK(resolve_lookahead_max("4", false, world) == 0u);
    }
}

void test_one_source() {
    const auto plan = [](int world, const char* router_env, const char* history_env = nullptr, bool mode_a = true) {
        return sa::plan_read_ahead(ds41::router_pred::resolve_config(world, router_env, nullptr, nullptr), history_env,
                                   mode_a, world);
    };
    const auto is = [](const sa::ReadAheadPlan& p, uint32_t guesses, bool history) {
        return p.max_guesses == guesses && p.from_history == history && p.slots() == 2u * guesses;
    };
    CHECK(is(plan(1, nullptr), 5u, false) && is(plan(2, nullptr), 4u, true)); // Defaults
    CHECK(is(plan(1, "0"), 0u, false) && is(plan(2, "0"), 4u, true));
    CHECK(is(plan(2, "1"), 3u, false) && is(plan(2, "1", "4"), 3u, false)); // The router wins
    CHECK(is(plan(1, "0", "2"), 2u, true) && is(plan(2, nullptr, "0"), 0u, false));
    CHECK(is(plan(2, nullptr, nullptr, false), 0u, false) && is(plan(2, "1", nullptr, false), 3u, false)); // Mode B
    CHECK(probation_slots_for(ds41::router_pred::kMaxCandidates) == kProbationSlots);
}

// One rank's directory and predictor, driven the way the proxy drives them.
struct Rank {
    Tp2ExpertCacheDir    cache;
    Tp2NextLayerPredictor predictor;
    Rank() {
        Tp2ExpertCacheConfig cfg{};
        cfg.avg_cap         = 64u;
        cfg.nonuniform_caps = false;
        cfg.explicit_pin    = 0u;
        cfg.pin_ratio_pct   = 0u;
        CHECK(cache.init(cfg));
    }
    LookaheadPlan serve(uint32_t layer, const std::vector<uint16_t>& eids, bool predict = true) {
        const Bitmap bm = bitmap_of(eids);
        LayerReservation res{};
        CHECK(cache.reserve_decode_bitmap(layer, bm.data(), res, true));
        CHECK(cache.commit_reservation(res));
        if (!predict) return LookaheadPlan{};
        const uint64_t before = cache.state_digest_u64();
        const LookaheadPlan plan = predictor.on_request(layer, bm.data(), res.cold_eids.data(),
                                                        static_cast<uint32_t>(res.cold_eids.size()), cache, 4u);
        CHECK(cache.state_digest_u64() == before);
        CHECK(plan.count <= 4u && (plan.count == 0u || plan.layer == layer + 1u));
        for (uint32_t i = 0u; i < plan.count; ++i) CHECK(!cache.is_expert_resident(plan.layer, plan.eids[i]));
        return plan;
    }
};

void test_predictor() {
    // Routes where expert e of a layer is followed by expert (e + 64) % 384 of the next one, over more experts
    // than fit: most of them miss every time.
    auto a = std::make_unique<Rank>(), b = std::make_unique<Rank>(), off = std::make_unique<Rank>();
    std::mt19937 rng(5u);
    uint64_t planned = 0u;
    for (uint32_t step = 0u; step < 400u; ++step) {
        const uint16_t first = static_cast<uint16_t>(rng() % kNumExperts);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const std::vector<uint16_t> eids = {static_cast<uint16_t>((first + l * 64u) % kNumExperts)};
            const LookaheadPlan pa = a->serve(l, eids), pb = b->serve(l, eids);
            off->serve(l, eids, /*predict=*/false);
            CHECK(pa.count == pb.count && pa.layer == pb.layer && pa.eids == pb.eids);
            planned += pa.count;
        }
        if (step == 0u) CHECK(planned == 0u); // Nothing is read before guesses have proved themselves
    }
    CHECK(a->cache.state_digest_u64() == off->cache.state_digest_u64());
    const LookaheadPredictorStats good = a->predictor.stats();
    CHECK(good.planned > 2000u && good.planned_right * 10u >= good.planned * 9u);

    // Independent random routes: guesses keep being scored, hardly any is worth a read.
    auto r = std::make_unique<Rank>();
    for (uint32_t step = 0u; step < 400u; ++step) {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            std::vector<uint16_t> eids;
            for (uint32_t k = 0u; k < 12u; ++k) eids.push_back(static_cast<uint16_t>(rng() % kNumExperts));
            r->serve(l, eids);
        }
    }
    const LookaheadPredictorStats noise = r->predictor.stats();
    CHECK(noise.guesses > 30000u && noise.planned * 100u < noise.guesses);
    std::printf("  predictor: %llu/%llu planned reads right on linked routes; %llu of %llu guesses read on random ones\n",
                static_cast<unsigned long long>(good.planned_right), static_cast<unsigned long long>(good.planned),
                static_cast<unsigned long long>(noise.planned), static_cast<unsigned long long>(noise.guesses));
}

// Counts the bytes read from each half of the file blobs.
struct ReadCounter {
    ds41::tp::ExpertBlobForm form = ds41::tp::expert_blob_form(kExpertSlotBytes);
    std::mutex mu;
    uint64_t   w13 = 0u, w2 = 0u;
    void add(uint64_t off, uint32_t len) {
        std::lock_guard<std::mutex> lk(mu);
        for (off -= kTmaAlignBytes; len > 0u;) {
            const uint64_t in    = off % form.slot_bytes;
            const uint64_t end   = in < form.w13_block_bytes ? form.w13_block_bytes : form.slot_bytes;
            const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(len, end - in));
            (in < form.w13_block_bytes ? w13 : w2) += chunk;
            off += chunk;
            len -= chunk;
        }
    }
};

void test_role_major_with_ready_bytes(bool compact_file) {
    SimPool::Options opt{};
    opt.compact_file = compact_file;
    SimPool pool(compact_file, opt);
    const ds41::tp::ExpertBlobForm form = pool.file.form();
    const uint32_t w13 = static_cast<uint32_t>(form.w13_block_bytes), w2 = static_cast<uint32_t>(form.w2_block_bytes);
    ReadCounter reads;
    reads.form = form;
    pool.file.on_read = [&](uint64_t off, uint32_t len) {
        if (off != 0u) reads.add(off, len); // not the pad reads
    };
    auto op_for = [&](uint32_t slot, uint16_t eid, uint32_t ready) {
        ExpertReadOp op{};
        op.file_offset = kTmaAlignBytes + (uint64_t(SimPool::kLayer) * kNumExperts + eid) * form.slot_bytes;
        op.dst         = pool.staging.bytes_ptr() + slot * form.slot_bytes;
        op.byte_len    = static_cast<uint32_t>(form.slot_bytes);
        op.slot_tag    = slot;
        op.ready_bytes = ready;
        return op;
    };
    // How much of the W1/W3 block of each of two experts was read ahead: nothing, one chunk or all of it
    const uint32_t kReady[] = {0u, kReadAheadChunkBytes, w13};
    for (uint32_t pick = 0u; pick < 9u; ++pick) {
        const uint32_t ready[2] = {kReady[pick % 3u], kReady[pick / 3u]};
        std::memset(pool.staging.bytes_ptr(), 0, 2u * form.slot_bytes);
        const uint16_t eids[2] = {50u, 51u};
        ExpertReadOp ops[2];
        for (uint32_t i = 0u; i < 2u; ++i) {
            ops[i] = op_for(i, eids[i], ready[i]);
            std::memcpy(ops[i].dst, pool.file.stored_of(SimPool::kLayer, eids[i]).data(), ready[i]);
        }
        reads.w13 = reads.w2 = 0u;
        const uint64_t pads_before = pool.engine.stats().pad_sqes_submitted;
        uint32_t wakeups = 0u;
        CHECK(pool.engine.read_experts_role_major_sync(ops, 2u, [&]() {
            ++wakeups;
            for (uint32_t i = 0u; i < 2u; ++i) {
                CHECK(std::memcmp(ops[i].dst, pool.file.stored_of(SimPool::kLayer, eids[i]).data(), w13) == 0);
            }
        }, w13, w2));
        CHECK(wakeups == 1u);
        for (uint32_t i = 0u; i < 2u; ++i) {
            CHECK(std::memcmp(ops[i].dst, pool.file.stored_of(SimPool::kLayer, eids[i]).data(), form.slot_bytes) == 0);
        }
        CHECK(reads.w13 == 2u * uint64_t(w13) - ready[0] - ready[1] && reads.w2 == 2u * uint64_t(w2));
        // The drive gets a multiple of 8 commands of 128 KiB, so that no read waits for its interrupt timer.
        uint32_t commands = 0u;
        for (const uint32_t bytes : {w13 - ready[0], w13 - ready[1], w2, w2}) commands += (bytes + kMdtsBytes - 1u) / kMdtsBytes;
        CHECK(pool.engine.stats().pad_sqes_submitted - pads_before == (8u - commands % 8u) % 8u);
        CHECK(pool.arbiter.total_inflight_bytes() == 0u && !pool.arbiter.is_expert_demand_active());
    }
}

// A running proxy over a simulated pool, as the runtime sets it up.
struct ProxyRank {
    SimPool                            pool;
    ReadCounter                        reads;
    std::unique_ptr<Tp2SplitSlotTable> table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir                  cache;
    Tp2DoorbellAbi                     db{};
    Tp2NvmeProxy                       proxy;
    uint32_t                           gen = 0u;

    ProxyRank(bool compact, SimPool::Options opt, const char* lookahead_env, uint32_t* ring_fault = nullptr)
        : pool(compact, with_lookahead(opt, lookahead_env)) {
        uint64_t digest = 0u;
        std::string err;
        CHECK(sa::preload_mode_a_residency_from_expb(make_full_index(kLayoutW2, opt.compact_file), pool.caps(), 4096u, pool.engine, pool.backing,
                                                     *table, cache, digest, host_copy, &err));
        reads.form = pool.file.form();
        pool.file.on_read = [this](uint64_t off, uint32_t len) {
            if (off != 0u) reads.add(off, len); // not the pad reads
        };
        db.reset();
        Tp2NvmeProxyConfig cfg{};
        cfg.pin_cpu            = -1;
        cfg.lookahead_max      = resolve_lookahead_max(lookahead_env, true, /*world_size=*/2);
        cfg.guess_from_history = cfg.lookahead_max > 0u;
        CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get(),
                         ring_fault));
        CHECK(proxy.lookahead_enabled() == (cfg.lookahead_max > 0u));
        CHECK(proxy.start());
    }

    static SimPool::Options with_lookahead(SimPool::Options opt, const char* lookahead_env) {
        opt.num_blobs = 7u;
        opt.probation = resolve_lookahead_max(lookahead_env, true, /*world_size=*/2) > 0u;
        return opt;
    }

    // Reads expert `eid` of `layer` ahead, as a doorbell hint, and waits until its last chunk was started.
    void read_ahead(uint32_t layer, uint32_t eid) {
        const Tp2NvmeProxyStats before = proxy.stats();
        const uint64_t want = before.lookahead_bytes + reads.form.w13_block_bytes;
        proxy.publish_lookahead_hint(layer, &eid, 1u);
        for (int i = 0; i < 5000 && proxy.stats().lookahead_bytes < want; ++i) idle();
        CHECK(proxy.stats().lookahead_bytes == want && proxy.stats().lookahead_issued == before.lookahead_issued + 1u);
    }

    // Serves one request. At the W1/W3 wakeup and at the end every cold pointer must hold the file's bytes.
    void serve(uint32_t layer, const std::vector<uint16_t>& eids, bool promote = true) {
        const auto check_cold = [&](uint64_t bytes) {
            for (uint16_t e : eids) {
                const uint8_t* p = table->load_cold_staging_ptr_acquire(layer, e);
                if (p != nullptr) CHECK(std::memcmp(slot_ref_address(p), pool.file.stored_of(layer, e).data(), bytes) == 0);
                else              CHECK(slot_matches_blob(table->load_hot_ptr_acquire(layer, e), pool.file.of(layer, e)));
            }
        };
        CHECK(proxy.submit_and_wait_layer_pipelined(layer, eids.data(), eids.size(), ++gen, DOORBELL_FLAG_NONE,
                                                    [&](uint64_t) { check_cold(reads.form.w13_block_bytes); },
                                                    /*execute_mode_a_promotions=*/false));
        check_cold(reads.form.slot_bytes);
        if (promote) finish(layer, eids);
    }

    // What the GPU promotion kernel does: copy into the resident slots, publish, release the staging memory.
    void finish(uint32_t layer, const std::vector<uint16_t>& eids) {
        const uint64_t seq = db.load_req_seq_acquire();
        if (db.out_promo_seq == seq) {
            for (uint32_t i = 0u; i < db.out_num_promotions; ++i) {
                const Tp2PromotionRecord& pr = db.out_promotions[i];
                CHECK(write_resident_slot(pr.dst_resident_ptr, pr.src_staging_ptr, reads.form.slot_bytes, host_copy));
                table->publish_hot(pr.layer, pr.expert_id, pr.dst_resident_ptr, pr.resident_slot_id);
            }
        }
        proxy.release_layer_staging(layer, seq);
        for (uint16_t e : eids) {
            if (cache.is_expert_resident(layer, e)) {
                CHECK(slot_matches_blob(table->load_hot_ptr_acquire(layer, e), pool.file.of(layer, e)));
            }
        }
    }

    // Lets the idle proxy finish what it planned.
    void idle() const { std::this_thread::sleep_for(std::chrono::microseconds(500)); }
};

// Both ranks decide alike: directory state, victims, resident slots and pointers.
void check_same_decisions(const ProxyRank& a, const ProxyRank& b) {
    CHECK(a.cache.state_digest_u64() == b.cache.state_digest_u64());
    CHECK(a.db.out_num_promotions == b.db.out_num_promotions);
    for (uint32_t i = 0u; i < a.db.out_num_promotions; ++i) {
        const Tp2PromotionRecord& p = a.db.out_promotions[i];
        const Tp2PromotionRecord& q = b.db.out_promotions[i];
        CHECK(p.layer == q.layer && p.expert_id == q.expert_id && p.victim_eid == q.victim_eid &&
              p.resident_slot_id == q.resident_slot_id);
    }
}

void test_proxy(bool compact, bool compact_file) {
    // Four layers that cycle through six linked experts each, with room for four: every request misses.
    constexpr uint32_t kLayers = 4u, kCycle = 6u, kSteps = 72u;
    SimPool::Options opt{};
    opt.num_layers   = kLayers;
    opt.compact_file = compact_file;
    ProxyRank on(compact, opt, nullptr); // The default
    const ds41::tp::ExpertBlobForm form = on.pool.file.form();
    ProxyRank off(compact, opt, "0");
    uint64_t cold = 0u;
    for (uint32_t step = 0u; step < kSteps; ++step) {
        for (uint32_t k = 0u; k < kLayers; ++k) {
            const uint32_t layer = SimPool::kLayer + k;
            const std::vector<uint16_t> eids = {static_cast<uint16_t>(40u + 50u * k + step % kCycle)};
            on.serve(layer, eids);
            off.serve(layer, eids);
            check_same_decisions(on, off);
            on.idle();
        }
    }
    on.proxy.stop();
    off.proxy.stop();
    const Tp2NvmeProxyStats st = on.proxy.stats(), so = off.proxy.stats();
    cold = st.total_cold_misses;
    CHECK(cold == so.total_cold_misses && cold >= (kSteps - 1u) * kLayers);
    CHECK(so.probation_hits == 0u && so.lookahead_issued == 0u);
    CHECK(st.probation_hits > 0u && st.probation_hits <= st.lookahead_issued);
    CHECK(st.fault_events == 0u && so.fault_events == 0u);
    // What was read ahead of a hit is not read again on the critical path; every expert reads W2 once, on demand.
    CHECK(so.total_cold_bytes_read == cold * form.slot_bytes);
    CHECK(st.probation_hit_bytes > 0u && st.probation_hit_bytes <= st.probation_hits * form.w13_block_bytes);
    CHECK(st.total_cold_bytes_read == cold * form.slot_bytes - st.probation_hit_bytes);
    CHECK(on.reads.w2 == cold * form.w2_block_bytes && off.reads.w2 == on.reads.w2);
    CHECK(on.reads.w13 == cold * form.w13_block_bytes - st.probation_hit_bytes + st.lookahead_bytes);
    CHECK(on.pool.arbiter.total_inflight_bytes() == 0u);
    std::printf("  proxy (%s residents): prob_hits=%llu of %llu read ahead, %llu cold experts\n",
                compact_file ? "compact file and" : compact ? "compact" : "raw", static_cast<unsigned long long>(st.probation_hits),
                static_cast<unsigned long long>(st.lookahead_issued), static_cast<unsigned long long>(cold));
}

void test_zero_copy_and_hold(bool compact_file) {
    SimPool::Options opt{};
    opt.compact_file = compact_file;
    ProxyRank r(/*compact=*/true, opt, nullptr);
    const uint32_t L = SimPool::kLayer;
    const auto in_probation = [&](const uint8_t* p) {
        return p >= r.pool.probation.bytes_ptr() && p < r.pool.probation.bytes_ptr() + r.pool.probation.requested_bytes();
    };
    // The hit is computed and promoted from the probation slot itself.
    r.read_ahead(L, 100u);
    r.serve(L, {100u, 101u}, /*promote=*/false);
    CHECK(r.db.out_probation_hits == 1u && r.db.out_num_promotions == 2u);
    const uint8_t* held = nullptr;
    for (uint32_t i = 0u; i < 2u; ++i) {
        const Tp2PromotionRecord& pr = r.db.out_promotions[i];
        CHECK(in_probation(pr.src_staging_ptr) == (pr.expert_id == 100u));
        if (pr.expert_id == 100u) held = pr.src_staging_ptr;
    }
    CHECK(held != nullptr);
    // Until the GPU has promoted it, more reads than there are other slots leave this one alone.
    for (uint32_t e = 200u; e < 200u + 2u * kProbationSlots; ++e) r.read_ahead(L, e);
    CHECK(slot_ref_is_compact(held) == compact_file && slot_matches_blob(held, r.pool.file.of(L, 100u)));
    r.finish(L, {100u, 101u});
    // The oldest reads were replaced, the newest are still there; unused ones never became resident.
    r.serve(L, {200u}, true);
    CHECK(r.db.out_probation_hits == 0u);
    r.serve(L, {static_cast<uint16_t>(199u + 2u * kProbationSlots)}, true);
    CHECK(r.db.out_probation_hits == 1u);
    CHECK(!r.cache.is_expert_resident(L, static_cast<uint16_t>(198u + 2u * kProbationSlots)));
    r.proxy.stop();
    CHECK(!r.proxy.is_faulted());
}

// Misses beyond the staging ring are computed but not admitted. That depends on their position in the request,
// not on what a rank happened to read ahead, otherwise the two directories would drift apart.
void test_overflow_ignores_hits() {
    SimPool::Options opt{};
    opt.staging_slots  = 2u;
    opt.overflow_slots = 2u;
    ProxyRank on(/*compact=*/true, opt, nullptr), off(/*compact=*/true, opt, "0");
    const uint32_t L = SimPool::kLayer;
    for (uint32_t round = 0u; round < 4u; ++round) {
        std::vector<uint16_t> eids;
        for (uint32_t i = 0u; i < 4u; ++i) eids.push_back(static_cast<uint16_t>(60u + 10u * round + i));
        on.read_ahead(L, eids[round]); // A miss inside the ring in rounds 0 and 1, beyond it in 2 and 3
        on.serve(L, eids);
        off.serve(L, eids);
        CHECK(on.db.out_probation_hits == 1u && off.db.out_probation_hits == 0u);
        CHECK(on.db.out_cold_served == 4u && on.db.out_num_promotions == 2u);
        check_same_decisions(on, off);
    }
    on.proxy.stop();
    off.proxy.stop();
}

// A request that comes while its own expert is still being read ahead uses those bytes and reads the rest.
void test_request_meets_read_in_flight() {
    ProxyRank r(/*compact=*/true, SimPool::Options{}, nullptr);
    const uint32_t L = SimPool::kLayer;
    std::atomic<bool> started{false}, go{false};
    r.pool.file.on_read = [&](uint64_t, uint32_t) {
        started = true;
        while (!go) std::this_thread::yield();
    };
    const uint32_t eid = 120u;
    r.proxy.publish_lookahead_hint(L, &eid, 1u);
    while (!started) std::this_thread::yield();
    const uint16_t active = 120u;
    uint64_t seq = 0u;
    CHECK(r.proxy.submit_layer_ring_slot(L, &active, 1u, ++r.gen, DOORBELL_FLAG_NONE, &seq));
    go = true;
    r.proxy.wait_idle();
    CHECK(r.db.load_done_seq_acquire() == seq && r.db.out_probation_hits == 1u);
    CHECK(std::memcmp(r.table->load_cold_staging_ptr_acquire(L, active), r.pool.file.of(L, active).data(),
                      kExpertSlotBytes) == 0);
    r.finish(L, {active});
}

// A request served from probation alone, without admission, still blocks the next one until the GPU is done.
void test_unadmitted_hit_is_released_like_staging() {
    ProxyRank r(/*compact=*/true, SimPool::Options{}, nullptr);
    const uint32_t L = SimPool::kLayer;
    r.read_ahead(L, 130u);
    const uint16_t hit = 130u, miss = 131u;
    uint64_t first = 0u, second = 0u;
    CHECK(r.proxy.submit_layer_ring_slot(L, &hit, 1u, ++r.gen, DOORBELL_FLAG_NO_ADMIT, &first));
    r.proxy.wait_idle();
    CHECK(r.db.out_probation_hits == 1u && r.db.out_num_promotions == 0u && !r.cache.is_expert_resident(L, hit));
    CHECK(r.proxy.submit_layer_ring_slot(L, &miss, 1u, ++r.gen, DOORBELL_FLAG_NONE, &second));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(r.db.load_done_seq_acquire() == first && r.db.out_promo_seq == first);
    r.proxy.release_layer_staging(L, first);
    r.proxy.wait_idle();
    CHECK(r.db.load_done_seq_acquire() == second && r.db.out_num_promotions == 1u);
    r.finish(L, {miss});
}

// The cluster frees the ring's fault word before the runtime goes away. A read-ahead that fails that late costs only
// its guess, and nothing writes to the word once the proxy has let go of it.
void test_late_failure_spares_the_ring() {
    auto ring = std::make_unique<uint32_t>(0u);
    ProxyRank r(/*compact=*/true, SimPool::Options{}, nullptr, ring.get());
    std::atomic<bool> started{false}, go{false};
    r.pool.file.on_read = [&](uint64_t, uint32_t) {
        started = true;
        while (!go) std::this_thread::yield();
    };
    r.pool.file.fail = true;
    const uint32_t eid = 120u;
    r.proxy.publish_lookahead_hint(SimPool::kLayer, &eid, 1u);
    while (!started) std::this_thread::yield();
    std::thread release([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        go = true;
    });
    r.proxy.stop_and_detach_ring(); // Waits for the read, which fails
    release.join();
    CHECK(!r.proxy.is_running() && !r.proxy.is_faulted() && !r.pool.engine.is_faulted());
    CHECK(r.pool.engine.stats().read_ahead_failed > 0u && r.pool.arbiter.total_inflight_bytes() == 0u && *ring == 0u);
    r.proxy.abort_on_fault(NvmeFaultCode::Aborted);
    CHECK(*ring == 0u && r.db.load_fault_acquire() != kTp2FaultNone); // GPU waiters still see the abort
    ring.reset();                                                     // From here on a write is a use after free
    r.proxy.abort_on_fault(NvmeFaultCode::Aborted);
    r.proxy.stop();
    r.proxy.stop_and_detach_ring();
}

// After the runtime has freed the doorbell, a second destroy() and the destructor find nothing to touch.
void test_detached_proxy_forgets_the_doorbell() {
    ProxyRank r(/*compact=*/true, SimPool::Options{}, nullptr);
    r.serve(SimPool::kLayer, {60u, 61u});
    r.proxy.stop_and_detach();
    CHECK(!r.proxy.is_initialized() && !r.proxy.lookahead_enabled() && !r.proxy.start());
    std::vector<uint8_t> freed(sizeof(r.db), uint8_t{0xDD});
    std::memcpy(static_cast<void*>(&r.db), freed.data(), sizeof(r.db));
    for (int i = 0; i < 2; ++i) {
        CHECK(!r.proxy.is_faulted());
        r.proxy.stop_and_detach();
    }
    r.proxy.abort_on_fault(NvmeFaultCode::Aborted);
    r.proxy.wait_idle();
    CHECK(r.proxy.is_faulted() && !r.pool.engine.is_faulted());
    CHECK(std::memcmp(static_cast<const void*>(&r.db), freed.data(), sizeof(r.db)) == 0);
}

// A drive that accepts reads and never completes them, or completes one of them every 50 ms.
class StalledBackend final : public INvmeUringBackend {
public:
    // `ends` receives the end of every wait that the engine asks for.
    explicit StalledBackend(bool trickle = false, std::vector<uint64_t>* ends = nullptr) : ends_(ends), trickle_(trickle) {}
    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>&, int) override {
        entries_ = cfg.ring_entries;
        return open_ = true;
    }
    void     close_ring() noexcept override { open_ = false; }
    bool     is_open() const noexcept override { return open_; }
    bool     has_registered_files() const noexcept override { return false; }
    uint32_t ring_entries() const noexcept override { return entries_; }
    bool     submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode&) override {
        flying_.insert(flying_.end(), sqes, sqes + count);
        return true;
    }
    bool     wait_cqes(uint32_t, bool, std::vector<UringCqe>& out, NvmeFaultCode&) override {
        out.clear();
        if (trickle_ && !flying_.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            out.push_back({flying_.back().user_data, static_cast<int32_t>(flying_.back().len)});
            flying_.pop_back();
        }
        return true;
    }
    bool wait_cqes_until(uint64_t end, uint32_t want, bool spin, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        if (ends_) ends_->push_back(end);
        return wait_cqes(want, spin, out, fault);
    }
    bool poll_cqes(uint32_t, std::vector<UringCqe>& out, NvmeFaultCode&) override {
        out.clear();
        return true;
    }

private:
    std::vector<UringReadSqe> flying_;
    std::vector<uint64_t>*    ends_    = nullptr;
    uint32_t entries_ = 0u;
    bool     open_    = false;
    bool     trickle_ = false;
};

// Single chunks that keep coming do not put off the end of the whole read.
void test_trickling_read_times_out() {
    Tp2HostNumaSlab slab, pad;
    CHECK(slab.alloc(kExpertSlotBytes, false, true) && pad.alloc(kPageBytes, true, true));
    std::vector<RegisteredBufDesc> bufs;
    CHECK(sa::build_mode_a_registered_buffers(slab, pad, bufs));
    NvmeArbiter arbiter;
    Tp2NvmeUringEngine engine;
    Tp2NvmeEngineConfig cfg{};
    cfg.enable_apst_keepalive        = false;
    cfg.backend_cfg.enter_timeout_ms = 40u;
    std::vector<uint64_t> ends;
    CHECK(engine.init(cfg, std::make_unique<StalledBackend>(true, &ends), bufs, sa::kModeAPadBufIdx, pad.data(), -1, -1, &arbiter));
    ExpertReadOp op{};
    op.file_offset = kTmaAlignBytes;
    op.dst         = slab.bytes_ptr();
    op.byte_len    = static_cast<uint32_t>(kExpertSlotBytes); // at least two requests, W13 and W2
    const uint64_t t0 = steady_now_ns();
    CHECK(!engine.read_experts_role_major_sync(&op, 1u, [] {}, 6u << 20, 3u << 20));
    // The wait itself ends with the read as well, not a full timeout after its own start.
    CHECK(ends.size() == 1u && ends[0] >= t0 + 40000000ULL && ends[0] <= steady_now_ns());
    CHECK(engine.last_fault_code() == NvmeFaultCode::Timeout && arbiter.total_inflight_bytes() == 0u);
}

void test_stalled_read_ahead_times_out() {
    Tp2HostNumaSlab slab, pad;
    CHECK(slab.alloc(kExpertSlotBytes, false, true) && pad.alloc(kPageBytes, true, true));
    std::vector<RegisteredBufDesc> bufs;
    CHECK(sa::build_mode_a_registered_buffers(slab, pad, bufs));
    NvmeArbiter arbiter;
    Tp2NvmeUringEngine engine;
    Tp2NvmeEngineConfig cfg{};
    cfg.enable_apst_keepalive        = false;
    cfg.backend_cfg.enter_timeout_ms = 40u;
    CHECK(engine.init(cfg, std::make_unique<StalledBackend>(), bufs, sa::kModeAPadBufIdx, pad.data(), -1, -1, &arbiter));
    ExpertReadOp op{};
    op.file_offset = kTmaAlignBytes;
    op.dst         = slab.bytes_ptr();
    op.byte_len    = kReadAheadChunkBytes;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(engine.try_read_ahead(op) && arbiter.total_inflight_bytes() == kReadAheadChunkBytes);
    const auto waited = [&] { return std::chrono::steady_clock::now() - t0; };
    // The clock starts at submission, so frequent polls do not extend it.
    std::vector<ReadAheadResult> landed;
    while (engine.collect_read_ahead(landed) && waited() < std::chrono::seconds(5)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(landed.empty() && waited() >= std::chrono::milliseconds(40));
    CHECK(engine.is_faulted() && engine.last_fault_code() == NvmeFaultCode::Timeout);
    CHECK(!engine.try_read_ahead(op) && arbiter.total_inflight_bytes() == 0u);
}

// A drive that stops completing reads once `serve_only` more of them have been served.
class StallingBackend final : public INvmeUringBackend {
public:
    explicit StallingBackend(const SimFile& file, std::atomic<int>& serve_only)
        : inner_([&file](uint64_t off, void* dst, uint32_t len) { return file.read(off, dst, len); }),
          serve_only_(serve_only) {}
    bool init(const UringBackendConfig& cfg, const std::vector<RegisteredBufDesc>& bufs, int fd) override {
        return inner_.init(cfg, bufs, fd);
    }
    void     close_ring() noexcept override { inner_.close_ring(); }
    bool     is_open() const noexcept override { return inner_.is_open(); }
    bool     has_registered_files() const noexcept override { return inner_.has_registered_files(); }
    uint32_t ring_entries() const noexcept override { return inner_.ring_entries(); }
    bool     submit_sqes(const UringReadSqe* sqes, uint32_t count, NvmeFaultCode& fault) override {
        return serve_only_.fetch_sub(1) <= 0 || inner_.submit_sqes(sqes, count, fault);
    }
    bool wait_cqes(uint32_t want, bool spin, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        return serve_only_ < 0 ? inner_.poll_cqes(want, out, fault) : inner_.wait_cqes(want, spin, out, fault);
    }
    bool poll_cqes(uint32_t max, std::vector<UringCqe>& out, NvmeFaultCode& fault) override {
        return inner_.poll_cqes(max, out, fault);
    }

private:
    SimUringBackend   inner_;
    std::atomic<int>& serve_only_;
};

// Mode B copies a hit into its resident slot, so the bytes have to be there first. If they never arrive, the request
// fails with the drive's fault code before it touches a victim.
// `unadmitted`: more misses without a resident slot than Mode B has staging slots. Two of them must not share one.
void test_mode_b(bool compact_file, bool unadmitted) {
    constexpr uint32_t L = SimPool::kLayer, kCap = SimPool::kCap;
    SimFile file;
    for (uint32_t s = 0u; s < 7u; ++s) file.add(make_blob(100u + s), compact_file);
    const uint64_t slot_bytes = file.form().slot_bytes;

    auto slabs = std::make_unique<std::array<std::array<Tp2HostNumaSlab, kMaxSlabsPerLayer>, kNumLayers>>();
    Tp2HostNumaSlab staging, pad, probation;
    CHECK((*slabs)[L][0].alloc(kCap * slot_bytes, true, true) && staging.alloc(slot_bytes, true, true));
    CHECK(pad.alloc(kPageBytes, true, true) && probation.alloc(kProbationSlots * slot_bytes, true, true));
    Tp2PoolBacking backing;
    backing.mode                   = PoolBackingMode::DirectHostNumaVmm;
    backing.slot_bytes             = slot_bytes;
    backing.resident_compact       = compact_file;
    backing.direct_vmm_slabs[L][0] = (*slabs)[L][0].bytes_ptr();
    backing.demand_staging_base    = staging.bytes_ptr();
    backing.demand_staging_slots   = 1u;
    std::vector<RegisteredBufDesc> bufs;
    CHECK(sa::build_mode_b_registered_buffers(*slabs, staging, pad, slot_bytes, bufs));
    const auto pad_idx             = static_cast<uint16_t>(bufs.size() - 1u);
    backing.demand_staging_buf_idx = static_cast<uint16_t>(pad_idx - 1u);
    sa::attach_probation_slab(probation, bufs, backing);

    std::atomic<int>    serve_only{1 << 20};
    NvmeArbiter         arbiter;
    Tp2NvmeUringEngine  engine;
    Tp2NvmeEngineConfig ecfg{};
    ecfg.enable_apst_keepalive        = false;
    ecfg.backend_cfg.enter_timeout_ms = 400u;
    CHECK(engine.init(ecfg, std::make_unique<StallingBackend>(file, serve_only), bufs, pad_idx, pad.data(), -1, -1,
                      &arbiter));

    Tp2ExpertCacheConfig ccfg{};
    ccfg.has_explicit_layer_caps = true;
    ccfg.explicit_layer_caps.fill(1u);
    ccfg.explicit_layer_caps[L] = kCap;
    ccfg.min_layer_floor        = 1u;
    ccfg.backing_mode           = PoolBackingMode::DirectHostNumaVmm;
    Tp2ExpertCacheDir cache;
    CHECK(cache.init(ccfg));

    auto           table = std::make_unique<Tp2SplitSlotTable>();
    Tp2DoorbellAbi db{};
    db.reset();
    Tp2NvmeProxyConfig pcfg{};
    pcfg.pin_cpu       = -1;
    pcfg.lookahead_max = 4u;
    Tp2NvmeProxy proxy;
    CHECK(proxy.init(pcfg, &cache, &engine, &arbiter, &db, nullptr, backing, table.get()) && proxy.start());

    uint32_t   gen     = 0u;
    const auto request = [&](const std::vector<uint16_t>& eids, uint32_t flags = DOORBELL_FLAG_NONE) {
        uint64_t seq = 0u;
        CHECK(proxy.submit_layer_ring_slot(L, eids.data(), eids.size(), ++gen, flags, &seq));
        proxy.wait_idle();
        CHECK(db.load_done_seq_acquire() == seq);
        proxy.release_layer_staging(L, seq);
    };
    const auto read_ahead = [&](uint32_t eid, uint64_t bytes) {
        const uint64_t want = proxy.stats().lookahead_bytes + bytes;
        proxy.publish_lookahead_hint(L, &eid, 1u);
        for (int i = 0; i < 5000 && proxy.stats().lookahead_bytes < want; ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        CHECK(proxy.stats().lookahead_bytes >= want);
    };

    // A healthy hit is copied and completed.
    request({10u, 11u, 12u});
    read_ahead(13u, file.form().w13_block_bytes);
    request({13u});
    CHECK(!proxy.is_faulted() && db.out_probation_hits == 1u);
    const std::vector<uint16_t> resident = {10u, 11u, 12u, 13u};
    for (const uint16_t e : resident) {
        CHECK(cache.is_expert_resident(L, e));
        const int32_t slot = cache.layer(L).slot_of(e);
        const uint8_t* const ref = backing.resident_slot_ptr(L, static_cast<uint32_t>(slot));
        CHECK(slot_ref_is_compact(ref) == compact_file && table->load_hot_ptr_acquire(L, e) == ref);
        CHECK(std::memcmp(slot_ref_address(ref), file.stored_of(L, e).data(), slot_bytes) == 0);
    }

    if (unadmitted) {
        for (const uint16_t e : {50u, 51u}) {
            request({e}, DOORBELL_FLAG_NO_ADMIT);
            CHECK(!proxy.is_faulted() && std::memcmp(staging.bytes_ptr(), file.stored_of(L, e).data(), slot_bytes) == 0);
        }
        request({50u, 51u}, DOORBELL_FLAG_NO_ADMIT);
        CHECK(proxy.fault_code() == NvmeFaultCode::OverCap);
        for (const uint16_t e : resident) CHECK(cache.is_expert_resident(L, e));
        proxy.stop();
        engine.shutdown();
        return;
    }

    // Two chunks land, the rest hangs. Then the request for that expert comes and has to evict two others.
    const std::vector<uint8_t> before((*slabs)[L][0].bytes_ptr(),
                                      (*slabs)[L][0].bytes_ptr() + kCap * slot_bytes);
    const uint8_t* const hot = table->load_hot_ptr_acquire(L, 10u);
    serve_only = 2;
    read_ahead(50u, 3u * kReadAheadChunkBytes);
    const uint64_t hits = proxy.stats().probation_hits;
    request({50u, 51u});
    CHECK(proxy.is_faulted() && proxy.fault_code() == NvmeFaultCode::Timeout);
    CHECK(engine.last_fault_code() == NvmeFaultCode::Timeout && db.load_fault_acquire() != kTp2FaultNone);
    CHECK(std::memcmp(before.data(), (*slabs)[L][0].bytes_ptr(), before.size()) == 0);
    CHECK(proxy.stats().probation_hits == hits);
    for (const uint16_t e : resident) CHECK(cache.is_expert_resident(L, e));
    CHECK(!cache.is_expert_resident(L, 50u) && !cache.is_expert_resident(L, 51u));
    CHECK(hot != nullptr && table->load_hot_ptr_acquire(L, 10u) == hot);
    CHECK(table->load_cold_staging_ptr_acquire(L, 50u) == nullptr && table->load_hot_ptr_acquire(L, 50u) == nullptr);
    CHECK(arbiter.total_inflight_bytes() == 0u);
    proxy.stop();
    engine.shutdown();
}

} // namespace

int main() {
    test_env();
    test_one_source();
    test_predictor();
    for (const bool compact_file : {false, true}) test_role_major_with_ready_bytes(compact_file);
    test_proxy(false, false);
    test_proxy(true, false);
    test_proxy(true, true);
    for (const bool compact_file : {false, true}) test_zero_copy_and_hold(compact_file);
    test_overflow_ignores_hits();
    test_request_meets_read_in_flight();
    test_unadmitted_hit_is_released_like_staging();
    test_late_failure_spares_the_ring();
    test_detached_proxy_forgets_the_doorbell();
    test_stalled_read_ahead_times_out();
    test_trickling_read_times_out();
    for (const bool compact_file : {false, true}) {
        for (const bool unadmitted : {false, true}) test_mode_b(compact_file, unadmitted);
    }
    std::printf("[ALL PASS] test_tp2_lookahead_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
