#pragma once
// Layer-sliced, deadline-aware prefill scheduling (DS41_PREFILL_SLICE).
//
// A long prefill chunk is suspended BETWEEN encoder layers so that resident streams can decode, and
// is then resumed with the same kernels, buffers and reductions. The chunk geometry (sizes,
// boundaries, dispatch classes) never changes.
//
//   * Rank 0 chooses a cut mask (bit L = suspend before layer L) and sends it inside CMD_FORWARD and
//     CMD_PREFILL_RESUME. No rank-local clock ever decides where a worker stops.
//   * The layered forward runs on its own stack (Coroutine), so every local variable, scope guard
//     and dispatch decision of the suspended chunk survives unchanged.
//   * Shared device scratch that is live across the boundary is saved and restored by the runtime
//     (Ds41Tp4Runtime::prefill_slice_point).
//
// Scheduling ideas adopted from MiaAI-Lab and @habituallyidle (interruptible prefill, deadline
// accounting), Jason's dsgb10 (adaptive long-read weave, multi-step decode turns) and Christopher
// Owen's spark-ds41f (deterministic layer yields). Independent implementation.

#include "ds41_config.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <utility>

#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace ds41::prefill_slice {

// Folded into the startup agreement: ranks with a different wire protocol must not start together.
inline constexpr uint32_t kProtocolTag = 0x534C4331u; // "SLC1"

// L1's Engram exchange is in flight during L0, so the first cut is before L2. L20 is the CED
// boundary: the remaining layers are the short decoder trapezoid and run as one piece.
inline constexpr int kMinCutLayer = 2;
inline constexpr int kMaxCutLayer = 20;
inline constexpr uint32_t kCutMaskAll = ((1u << (kMaxCutLayer + 1)) - 1u) & ~((1u << kMinCutLayer) - 1u);

inline constexpr bool valid_mask(uint32_t cuts) noexcept { return (cuts & ~kCutMaskAll) == 0u; }
inline constexpr bool cut_before(uint32_t cuts, int layer) noexcept {
    return layer >= kMinCutLayer && layer <= kMaxCutLayer && ((cuts >> layer) & 1u) != 0u;
}
// Cuts still ahead of a chunk that is suspended before `layer`.
inline constexpr uint32_t cuts_after(uint32_t cuts, int layer) noexcept {
    return layer >= kMaxCutLayer ? 0u : (cuts & kCutMaskAll & ~((1u << (std::max(layer, 0) + 1)) - 1u));
}

// The suspended state is parked in the tail of d_h4_b_, which is dead between encoder layers.
// Decode and DSpark use only the first rows of that buffer (<= 96 verify rows, <= 64 x 9 draft rows).
inline constexpr int kReservedRows = 2048;
inline constexpr size_t kH4RowBytes = size_t(kHcMult) * size_t(kHiddenSize) * 2u;

// Upper bound of the saved state for an M-row chunk, identical on every rank.
inline constexpr size_t live_bytes_bound(int rows) noexcept {
    const size_t stride = size_t(rows + 3) / 4u + 2u;
    const size_t h = size_t(kHiddenSize);
    // h4 + x_norm + act_fp8 + act_scale + two BF16 sublayer outputs, per owned row
    const size_t owned = kH4RowBytes + h * 2u + h + h / 32u + h * 4u + size_t(kIndexTopK) * 4u;
    // pre_mix a/b, mixes, post, comb, rsqrt, full top-k, counts, metadata, explicit SWA table
    const size_t full = 16u + 16u + 96u + 16u + 64u + 4u + size_t(kIndexTopK) * 4u + 8u + 16u + 512u;
    return stride * owned + size_t(rows + 8) * full + 64u * 256u;
}
inline constexpr bool parking_fits(int rows, int max_rows) noexcept {
    return max_rows > kReservedRows && rows > 0 && rows <= max_rows &&
           live_bytes_bound(rows) <= size_t(max_rows - kReservedRows) * kH4RowBytes;
}

inline int env_int(const char* name, int def, int lo, int hi) noexcept {
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') return def;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 0);
    if (end == e || *end != '\0') return def;
    return int(std::clamp<long>(v, lo, hi));
}

enum TestBits : int {
    kTestChecksum = 1, // the parked copy must be untouched by the decode steps in between
    kTestPoison   = 2, // overwrite scratch that is claimed dead before resuming
};

struct Config {
    bool enabled = false;     // DS41_PREFILL_SLICE: off until the TP4 exactness run has passed
    int gap_ms = 250;         // DS41_PREFILL_SLICE_GAP_MS: target pause of a resident stream
    int decode_pct = 20;      // DS41_PREFILL_SLICE_DECODE_PCT: decode share with one resident stream
    int max_turns = 4;        // DS41_PREFILL_SLICE_MAX_TURNS: decode steps between two slices
    int min_rows = 2048;      // DS41_PREFILL_SLICE_MIN_ROWS
    uint32_t force_mask = 0u; // DS41_PREFILL_SLICE_FORCE: fixed mask, also without decoders (tests)
    bool log = false;         // DS41_PREFILL_SLICE_LOG: one line per sliced chunk

    static Config from_env() noexcept {
        Config c{};
        c.enabled = env_int("DS41_PREFILL_SLICE", 0, 0, 1) != 0;
        c.gap_ms = env_int("DS41_PREFILL_SLICE_GAP_MS", 250, 60, 5000);
        c.decode_pct = env_int("DS41_PREFILL_SLICE_DECODE_PCT", 20, 0, 80);
        c.max_turns = env_int("DS41_PREFILL_SLICE_MAX_TURNS", 4, 1, 32);
        c.min_rows = env_int("DS41_PREFILL_SLICE_MIN_ROWS", 2048, 1025, 1 << 20);
        c.force_mask = uint32_t(env_int("DS41_PREFILL_SLICE_FORCE", 0, 0, int(kCutMaskAll))) & kCutMaskAll;
        c.log = env_int("DS41_PREFILL_SLICE_LOG", 0, 0, 1) != 0;
        return c;
    }
};

// Rank-0 wall-clock estimates. They move cuts and decode turns, never arithmetic.
struct CostModel {
    double layer_ms_16k = 55.0; // one encoder layer at 16,384 rows (cold 16K chunk: 1.1 s / 20)
    double tail_ms = 150.0;     // L20..L39 trapezoid plus head of a final chunk
    double decode_ms = 30.0;
    double overhead_ms = 8.0;   // fence, save and restore of one suspension

    static double blend(double old_v, double v) noexcept { return old_v + 0.3 * (v - old_v); }
    double layer_ms(int rows) const noexcept { return std::max(0.5, layer_ms_16k * double(rows) / 16384.0); }

    void note_slice(int rows, int layers, double ms) noexcept {
        if (rows <= 0 || layers <= 0 || !(ms > 0.0)) return;
        const double v = ms / double(layers) * 16384.0 / double(rows);
        // A single stall (NVMe, allocator) must not collapse every later slice to one layer.
        layer_ms_16k = std::clamp(blend(layer_ms_16k, std::min(v, 3.0 * layer_ms_16k)), 5.0, 400.0);
    }
    void note_tail(double ms) noexcept {
        if (ms > 0.0) tail_ms = std::clamp(blend(tail_ms, std::min(ms, 3.0 * tail_ms)), 5.0, 2000.0);
    }
    void note_decode(double ms) noexcept {
        if (ms > 0.0) decode_ms = std::clamp(blend(decode_ms, std::min(ms, 3.0 * decode_ms)), 2.0, 1000.0);
    }
};

// Cut mask for the layers [next_layer, 20) of a chunk plus, on a final chunk, its trapezoid. A slice
// is closed before the layer that would push the resident gap (slice + overhead + the first decode
// step) past the target. A slice always holds at least one layer.
inline uint32_t plan_cuts(const Config& cfg, const CostModel& cost, int next_layer, int rows,
                          bool final_chunk, int decoders) noexcept {
    if (cfg.force_mask != 0u) return cuts_after(cfg.force_mask, next_layer);
    if (!cfg.enabled || decoders <= 0 || rows < cfg.min_rows) return 0u;
    const double layer = cost.layer_ms(rows);
    const double budget = std::max(layer, double(cfg.gap_ms) - cost.decode_ms - cost.overhead_ms);
    uint32_t cuts = 0u;
    double acc = 0.0;
    for (int l = std::max(0, next_layer); l <= kMaxCutLayer; ++l) {
        const double next = l < kMaxCutLayer ? layer : (final_chunk ? cost.tail_ms : 0.1 * layer);
        if (l > next_layer && l >= kMinCutLayer && acc + next > budget) {
            cuts |= 1u << l;
            acc = 0.0;
        }
        acc += next;
    }
    return cuts;
}

// Decode steps to run after a prefill slice. The share grows with the number of resident streams.
// Another waiting prompt gets the shortest possible wait: one step.
inline int decode_turns(const Config& cfg, const CostModel& cost, double slice_ms, int decoders,
                        bool others_waiting) noexcept {
    if (decoders <= 0) return 0;
    if (others_waiting) return 1;
    const double share = std::min(0.5, 0.01 * double(cfg.decode_pct + 3 * (std::min(decoders, 11) - 1)));
    const double n = share / (1.0 - share) * std::max(0.0, slice_ms) / std::max(1.0, cost.decode_ms);
    return std::clamp(int(n + 0.5), 1, cfg.max_turns);
}

// One suspendable call on a private stack. Caller and body always run on the same OS thread (the
// engine driver), so thread-local CUDA and C++ runtime state is shared as in a plain call.
#if defined(__APPLE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations" // ucontext, host tests only
#endif
class Coroutine {
public:
    enum class State { Idle, Suspended, Done };

    Coroutine() = default;
    Coroutine(const Coroutine&) = delete;
    Coroutine& operator=(const Coroutine&) = delete;
    ~Coroutine() {
        abort();
        if (stack_) ::munmap(stack_, map_bytes_);
    }

    bool suspended() const noexcept { return state_ == State::Suspended; }
    bool result() const noexcept { return result_; }

    // Runs `body` until its first yield() or its return. Rethrows what the body throws.
    State start(std::function<bool()> body) {
        if (state_ == State::Suspended || !ensure_stack() || ::getcontext(&body_ctx_) != 0) {
            result_ = false;
            return state_ == State::Suspended ? state_ : (state_ = State::Done);
        }
        body_ = std::move(body);
        error_ = nullptr;
        abort_ = false;
        result_ = false;
        body_ctx_.uc_stack.ss_sp = static_cast<char*>(stack_) + guard_bytes_;
        body_ctx_.uc_stack.ss_size = map_bytes_ - guard_bytes_;
        body_ctx_.uc_link = nullptr;
        const auto self = reinterpret_cast<uintptr_t>(this);
        ::makecontext(&body_ctx_, reinterpret_cast<void (*)()>(&Coroutine::entry), 2,
                      static_cast<unsigned>(uint64_t(self) >> 32), static_cast<unsigned>(self));
        return switch_in();
    }

    State resume() { return state_ == State::Suspended ? switch_in() : state_; }

    // Unwinds a suspended body: its yield() returns false and its scope guards run normally.
    void abort() noexcept {
        if (state_ != State::Suspended) return;
        abort_ = true;
        try {
            while (state_ == State::Suspended) (void)switch_in();
        } catch (...) {
        }
        result_ = false;
    }

    // Called by the body. False means: return now, without any further collective.
    bool yield() noexcept {
        if (abort_) return false;
        state_ = State::Suspended;
        ::swapcontext(&body_ctx_, &caller_ctx_);
        return !abort_;
    }

private:
    static void entry(unsigned hi, unsigned lo) {
        auto* self = reinterpret_cast<Coroutine*>(uintptr_t((uint64_t(hi) << 32) | uint64_t(lo)));
        try {
            self->result_ = self->body_();
        } catch (...) {
            self->result_ = false;
            self->error_ = std::current_exception();
        }
        self->state_ = State::Done;
        ::setcontext(&self->caller_ctx_);
    }

    State switch_in() {
        ::swapcontext(&caller_ctx_, &body_ctx_);
        if (state_ == State::Done) {
            body_ = nullptr;
            if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
        }
        return state_;
    }

    bool ensure_stack() noexcept {
        if (stack_) return true;
        const size_t page = size_t(std::max<long>(4096, ::sysconf(_SC_PAGESIZE)));
        guard_bytes_ = page;
        map_bytes_ = (size_t(8) << 20) + page; // committed on first touch
        void* p = ::mmap(nullptr, map_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) return false;
        if (::mprotect(p, guard_bytes_, PROT_NONE) != 0) {
            ::munmap(p, map_bytes_);
            return false;
        }
        stack_ = p;
        return true;
    }

    ucontext_t caller_ctx_{};
    ucontext_t body_ctx_{};
    std::function<bool()> body_;
    std::exception_ptr error_;
    void* stack_ = nullptr;
    size_t map_bytes_ = 0;
    size_t guard_bytes_ = 0;
    State state_ = State::Idle;
    bool abort_ = false;
    bool result_ = false;
};
#if defined(__APPLE__)
#pragma clang diagnostic pop
#endif

} // namespace ds41::prefill_slice
