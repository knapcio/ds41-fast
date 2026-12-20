// tests/test_engram_ingraph_wait_host.cpp — Host unit + concurrency tests for
// Idea #2 (DS41_ENGRAM_INGRAPH_WAIT=1): In-graph device-polled Engram wait.

#include "ds41_decode_graph.hpp"
#include "ds41_engram_ingraph.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace ig = ds41::engram_ingraph;

static void test_env_parsers() {
    // Strictly opt-in default = false
    assert(!ig::parse_enabled(nullptr));
    assert(!ig::parse_enabled(""));
    assert(!ig::parse_enabled("0"));
    assert(ig::parse_enabled("1"));
    assert(ig::parse_enabled("2"));
    unsetenv("DS41_ENGRAM_INGRAPH_WAIT");
    assert(!ds41::runtime::DecodeGraphGate::parse_engram_ingraph_env());
    setenv("DS41_ENGRAM_INGRAPH_WAIT", "0", 1);
    assert(!ds41::runtime::DecodeGraphGate::parse_engram_ingraph_env());
    setenv("DS41_ENGRAM_INGRAPH_WAIT", "1", 1);
    assert(ds41::runtime::DecodeGraphGate::parse_engram_ingraph_env());
    unsetenv("DS41_ENGRAM_INGRAPH_WAIT");

    // Timeout clamping [1, 60000], default 5000 ms
    assert(ig::parse_timeout_ms(nullptr) == ig::kDefaultTimeoutMs);
    assert(ig::parse_timeout_ms("") == ig::kDefaultTimeoutMs);
    assert(ig::parse_timeout_ms("0") == ig::kDefaultTimeoutMs);
    assert(ig::parse_timeout_ms("abc") == ig::kDefaultTimeoutMs);
    assert(ig::parse_timeout_ms("1") == 1ULL);
    assert(ig::parse_timeout_ms("250") == 250ULL);
    assert(ig::parse_timeout_ms("60000") == 60000ULL);
    assert(ig::parse_timeout_ms("999999") == ig::kMaxTimeoutMs);
}

static void test_pack_unpack_and_slots() {
    const uint64_t seqs[] = {
        0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 1023ULL, 1024ULL,
        0x123456789ABCULL, (1ULL << 61) - 1ULL
    };
    const ig::SlotStatus statuses[] = {
        ig::SlotStatus::kPending,
        ig::SlotStatus::kReady,
        ig::SlotStatus::kError,
        ig::SlotStatus::kTimeout,
    };
    for (uint64_t s : seqs) {
        for (ig::SlotStatus st : statuses) {
            const uint64_t w = ig::pack_state(s, st);
            assert(ig::unpack_seq(w) == s);
            assert(ig::unpack_status(w) == st);
        }
        assert(ig::slot_index_for_seq(s) == static_cast<uint32_t>(s & 1ULL));
    }

    // 62-bit monotonic sequence wrap (kMaxSeq -> 1, never 0)
    assert(ig::next_seq(0ULL) == 1ULL);
    assert(ig::next_seq(1ULL) == 2ULL);
    assert(ig::next_seq(ig::kMaxSeq - 1ULL) == ig::kMaxSeq);
    assert(ig::next_seq(ig::kMaxSeq) == 1ULL);
    assert(ig::unpack_seq(ig::pack_state(ig::kMaxSeq, ig::SlotStatus::kReady)) == ig::kMaxSeq);
    assert(ig::unpack_status(ig::pack_state(ig::kMaxSeq, ig::SlotStatus::kReady)) == ig::SlotStatus::kReady);

    // CAS publication: cancel kError wins and late worker kReady MUST NOT overwrite it
    uint64_t word = ig::pack_state(7ULL, ig::SlotStatus::kPending);
    assert(ig::cas_publish_state_host(&word, 7ULL, ig::SlotStatus::kError));
    assert(ig::unpack_seq(word) == 7ULL && ig::unpack_status(word) == ig::SlotStatus::kError);
    assert(!ig::cas_publish_state_host(&word, 7ULL, ig::SlotStatus::kReady));
    assert(ig::unpack_status(word) == ig::SlotStatus::kError);

    // CAS publication: normal kReady wins and late cancel kError does not clobber ready state
    word = ig::pack_state(8ULL, ig::SlotStatus::kPending);
    assert(ig::cas_publish_state_host(&word, 8ULL, ig::SlotStatus::kReady));
    assert(!ig::cas_publish_state_host(&word, 8ULL, ig::SlotStatus::kError));
    assert(ig::unpack_status(word) == ig::SlotStatus::kReady);

    // P0.1: Legacy fallback raw source selection reads actual mapped slot when gathered there
    std::vector<uint8_t> mapped(static_cast<size_t>(ig::kNumSlots) * ig::kSlotStrideBytes, 0u);
    std::vector<uint8_t> legacy(ig::kSlotRawBytes, 0u);
    assert(ig::select_legacy_raw_base(0ULL, mapped.data(), legacy.data()) == legacy.data());
    assert(ig::select_legacy_raw_base(1ULL, mapped.data(), legacy.data()) ==
           mapped.data() + ig::kSlotStrideBytes);
    assert(ig::select_legacy_raw_base(2ULL, mapped.data(), legacy.data()) == mapped.data());
    assert(ig::select_legacy_raw_base(3ULL, nullptr, legacy.data()) == legacy.data());

    // Slot geometry invariants
    static_assert(ig::kNumLayers == 2, "2 Engram layers");
    static_assert(ig::kNumSlots == 2, "double-buffered");
    static_assert(ig::kRowBytes == 264u, "256 FP8 + 8 UE8M0");
    static_assert(ig::kSlotRawBytes == 96u * 24u * 264u, "96 * 24 * 264 bytes");
    static_assert((ig::kSlotStrideBytes & 4095u) == 0u, "4 KiB aligned stride");
    static_assert(ig::kSlotStrideBytes >= ig::kSlotRawBytes, "stride covers raw bytes");
    static_assert(sizeof(ig::EngramMappedSlotCtrl) == 64u, "64B ctrl");
    static_assert(sizeof(ig::EngramWaitTelemetry) == 64u, "64B telem");
    static_assert(sizeof(ig::EngramStepDispatch) == 64u, "64B dispatch");
}

static void test_poll_state_machine() {
    bool done = false;

    // 1. Stale sequence in reused slot (e.g., seq 1 kReady while waiting for seq 3) MUST NOT complete
    uint32_t f = ig::evaluate_poll_word(ig::pack_state(1ULL, ig::SlotStatus::kReady), 3ULL, false, done);
    assert(!done && f == ig::kFaultNone);

    // 2. Stale error from previous step MUST NOT poison current step
    f = ig::evaluate_poll_word(ig::pack_state(1ULL, ig::SlotStatus::kError), 3ULL, false, done);
    assert(!done && f == ig::kFaultNone);

    // 3. Current sequence kPending keeps polling
    f = ig::evaluate_poll_word(ig::pack_state(3ULL, ig::SlotStatus::kPending), 3ULL, false, done);
    assert(!done && f == ig::kFaultNone);

    // 4. Current sequence kReady completes cleanly
    f = ig::evaluate_poll_word(ig::pack_state(3ULL, ig::SlotStatus::kReady), 3ULL, false, done);
    assert(done && f == ig::kFaultNone);

    // 5. Current sequence kReady even if timed_out flag sampled simultaneously -> kReady wins
    f = ig::evaluate_poll_word(ig::pack_state(3ULL, ig::SlotStatus::kReady), 3ULL, true, done);
    assert(done && f == ig::kFaultNone);

    // 6. Current sequence kError exits immediately with kFaultError
    f = ig::evaluate_poll_word(ig::pack_state(3ULL, ig::SlotStatus::kError), 3ULL, false, done);
    assert(done && f == ig::kFaultError);

    // 7. Timeout on stale or pending word exits cleanly with kFaultTimeout
    f = ig::evaluate_poll_word(ig::pack_state(3ULL, ig::SlotStatus::kPending), 3ULL, true, done);
    assert(done && f == ig::kFaultTimeout);
    f = ig::evaluate_poll_word(ig::pack_state(1ULL, ig::SlotStatus::kReady), 3ULL, true, done);
    assert(done && f == ig::kFaultTimeout);
}

static void test_gates_and_graph_keys() {
    // Store arming gate
    assert(ig::can_arm_ingraph_batch(true, true, true, 1, true, true, true));
    assert(ig::can_arm_ingraph_batch(true, true, true, 96, true, true, true));
    assert(!ig::can_arm_ingraph_batch(false, true, true, 4, true, true, true));
    assert(!ig::can_arm_ingraph_batch(true, false, true, 4, true, true, true));
    assert(!ig::can_arm_ingraph_batch(true, true, false, 4, true, true, true));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 0, true, true, true));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 97, true, true, true));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 4, false, true, true));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 4, true, false, true));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 4, true, true, false));
    assert(!ig::can_arm_ingraph_batch(true, true, true, 4, true, true, true, /*quarantined=*/true));

    // Runtime decode gate
    assert(ig::should_use_ingraph_decode(true, true, true, true, 6));
    assert(!ig::should_use_ingraph_decode(false, true, true, true, 6));
    assert(!ig::should_use_ingraph_decode(true, false, true, true, 6));
    assert(!ig::should_use_ingraph_decode(true, true, false, true, 6));
    assert(!ig::should_use_ingraph_decode(true, true, true, false, 6));
    assert(!ig::should_use_ingraph_decode(true, true, true, true, 0));
    assert(!ig::should_use_ingraph_decode(true, true, true, true, 97));

    assert(ds41::runtime::DecodeGraphGate::should_use_engram_ingraph(true, true, true, true, 8));
    assert(!ds41::runtime::DecodeGraphGate::should_use_engram_ingraph(false, true, true, true, 8));
    assert(!ds41::runtime::DecodeGraphGate::should_use_engram_ingraph(true, false, true, true, 8));

    // Graph key isolation: unified in-graph key MUST NOT collide with legacy Full or split A/B/C
    ds41::runtime::DecodeGraphKey base{};
    base.M = 4;
    base.generation = 1;
    const auto k_legacy_full = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentFull, 0x03u);
    const auto k_ig_raw      = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentFull, 0x03u | 0x20u);
    const auto k_ig_l14early = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentFull, 0x03u | 0x20u | 0x40u);
    const auto k_split_a     = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentA, 0x00u);
    const auto k_split_b     = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentB, 0x01u);
    const auto k_split_c     = ds41::runtime::make_decode_graph_segment_key(base, ds41::runtime::kDecodeGraphSegmentC, 0x03u | 0x40u);

    assert(!(k_ig_raw == k_legacy_full));
    assert(!(k_ig_l14early == k_legacy_full));
    assert(!(k_ig_raw == k_ig_l14early));
    assert(!(k_ig_raw == k_split_a));
    assert(!(k_ig_raw == k_split_b));
    assert(!(k_ig_l14early == k_split_c));

    ds41::runtime::DecodeGraphKeyHash hasher{};
    assert(hasher(k_ig_raw) != hasher(k_legacy_full));
    assert(hasher(k_ig_l14early) != hasher(k_legacy_full));
    assert(hasher(k_ig_raw) != hasher(k_ig_l14early));
}

static void test_double_buffered_concurrent_protocol() {
    // Simulate producer thread + consumer thread across 200 ping-pong steps:
    // - normal ready publication with payload verification,
    // - injected terminal kError on every 17th step,
    // - simulated stall + bounded timeout on step 150.
    ig::EngramMappedSlotCtrl ctrl[ig::kNumSlots]{};
    std::vector<uint8_t> raw(static_cast<size_t>(ig::kNumSlots) * ig::kSlotStrideBytes, 0u);
    std::atomic<uint64_t> work_seq{0ULL};
    std::atomic<bool> stop{false};

    std::thread producer([&]() {
        uint64_t done_seq = 0ULL;
        while (!stop.load(std::memory_order_acquire)) {
            const uint64_t seq = work_seq.load(std::memory_order_acquire);
            if (seq == done_seq || seq == 0ULL) {
                std::this_thread::yield();
                continue;
            }
            done_seq = seq;
            const uint32_t slot = ig::slot_index_for_seq(seq);
            if (seq == 150ULL) {
                // Deliberate producer stall to verify bounded timeout exits cleanly
                continue;
            }
            if ((seq % 17ULL) == 0ULL) {
                __atomic_store_n(&ctrl[slot].state_seq,
                                 ig::pack_state(seq, ig::SlotStatus::kError),
                                 __ATOMIC_RELEASE);
                continue;
            }
            uint8_t* dst = raw.data() + static_cast<size_t>(slot) * ig::kSlotStrideBytes;
            const uint8_t pat = static_cast<uint8_t>((seq * 37ULL + 11ULL) & 0xFFu);
            for (size_t i = 0; i < 4 * ig::kRowBytes; ++i) {
                dst[i] = static_cast<uint8_t>(pat ^ static_cast<uint8_t>(i & 0xFFu));
            }
            __atomic_store_n(&ctrl[slot].state_seq,
                             ig::pack_state(seq, ig::SlotStatus::kReady),
                             __ATOMIC_RELEASE);
        }
    });

    int ready_cnt = 0;
    int err_cnt = 0;
    int timeout_cnt = 0;
    for (uint64_t seq = 1ULL; seq <= 200ULL; ++seq) {
        const uint32_t slot = ig::slot_index_for_seq(seq);
        // Host arms slot to kPending before waking producer (matches start_prefetch_for_batch)
        __atomic_store_n(&ctrl[slot].state_seq,
                         ig::pack_state(seq, ig::SlotStatus::kPending),
                         __ATOMIC_RELEASE);
        work_seq.store(seq, std::memory_order_release);

        const auto t0 = std::chrono::steady_clock::now();
        uint32_t fault = ig::kFaultNone;
        bool done = false;
        while (!done) {
            const uint64_t obs = __atomic_load_n(&ctrl[slot].state_seq, __ATOMIC_ACQUIRE);
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
            const bool timed_out = (seq == 150ULL) ? (elapsed_us >= 2000) : (elapsed_us >= 500000);
            fault = ig::evaluate_poll_word(obs, seq, timed_out, done);
            if (!done) std::this_thread::yield();
        }

        if (seq == 150ULL) {
            assert(fault == ig::kFaultTimeout);
            ++timeout_cnt;
        } else if ((seq % 17ULL) == 0ULL) {
            assert(fault == ig::kFaultError);
            ++err_cnt;
        } else {
            assert(fault == ig::kFaultNone);
            const uint8_t* src = raw.data() + static_cast<size_t>(slot) * ig::kSlotStrideBytes;
            const uint8_t pat = static_cast<uint8_t>((seq * 37ULL + 11ULL) & 0xFFu);
            for (size_t i = 0; i < 4 * ig::kRowBytes; ++i) {
                assert(src[i] == static_cast<uint8_t>(pat ^ static_cast<uint8_t>(i & 0xFFu)));
            }
            ++ready_cnt;
        }
    }

    stop.store(true, std::memory_order_release);
    producer.join();
    assert(timeout_cnt == 1);
    assert(err_cnt == 11); // 17,34,51,68,85,102,119,136,153,170,187
    assert(ready_cnt == 200 - 1 - 11);
}

int main() {
    test_env_parsers();
    test_pack_unpack_and_slots();
    test_poll_state_machine();
    test_gates_and_graph_keys();
    test_double_buffered_concurrent_protocol();
    std::printf("[PASS] test_engram_ingraph_wait_host\n");
    return 0;
}
