#pragma once

// ============================================================================
// include/ds41_roce_td_verbs.hpp — Lockless RoCEv2 Thread-Domain Extended Verbs,
//                                  Adaptive Idle Nap, & Proxy CPU Pinning
//
// Credits & Attribution:
//   - MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
//     `patches-upstream/0111-fabric-roce-0111-thread-domain-extended-verbs-inline.patch`,
//     Apache-2.0): single-owner `ibv_alloc_td` + `ibv_alloc_parent_domain` +
//     `ibv_create_qp_ex` + lockless `ibv_wr_start` / `ibv_wr_rdma_write` /
//     `ibv_wr_complete`, `IBV_SEND_INLINE` fast path, bounded `ENOMEM` retry
//     with `abort_flag`, and strict reverse-order teardown (`qp -> cq ->
//     parent_pd -> td`).
//   - Ash Hart (`ashhart/TensorFold`, `zig/src/cuda/roce_nap.zig`, Apache-2.0):
//     adaptive idle RDMA proxy nap (`ActiveSpin -> LightNap -> DeepNap`) with
//     instant wakeup on GPU doorbell.
//   - Hector Isaza (`@hecisaza`) & making (`@making`) (`patches/0068`,
//     Apache-2.0) and Robert Hattala (`random-llama`, `TF_RDMA_PROXY_CPU`,
//     Apache-2.0): dedicated RDMA proxy CPU core pinning (`DS41_RDMA_PROXY_CPU`)
//     keeping GB10 thermals cool and Cortex-X925 P-cores free for dispatch/NVMe.
//
// Portability:
//   Compiles cleanly on BOTH macOS (mock / host tests without `libibverbs`)
//   and Linux (`libibverbs` with or without extended TD verbs), falling back
//   automatically to standard `ibv_post_send` on `EOPNOTSUPP` / `ENOSYS`.
// ============================================================================

#include "ds41_tp_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <type_traits>

#if defined(__linux__) || defined(__APPLE__)
#include <time.h>
#endif

namespace ds41::comm {

// ----------------------------------------------------------------------------
// 1. Constants & Portable Policy Helpers
// ----------------------------------------------------------------------------

inline constexpr uint32_t kRoceTdPreferredInlineBytes  = 256u;
inline constexpr uint32_t kRoceTdMinInlineBytes        = 64u;
inline constexpr uint32_t kRoceTdDefaultMaxRetries     = 64u;
inline constexpr uint64_t kRoceTdDefaultRetryBudgetNs  = 5000000ull; // 5 ms bounded ENOMEM retry

inline constexpr uint64_t kRoceNapDefaultSpinGraceNs   = 50000000ull;   // 50 ms hot spin before light nap
inline constexpr uint64_t kRoceNapDefaultDeepAfterNs   = 2000000000ull; // 2.0 s idle before deep nap
inline constexpr uint32_t kRoceNapDefaultLightUs       = 50u;           // 50 us light nap (20..100 us range)
inline constexpr uint32_t kRoceNapDefaultDeepUs        = 1000u;         // 1 ms deep nap (cool idle thermals)
inline constexpr int      kGb10DefaultA725ProxyCpu     = 4;             // GB10 Cortex-A725 core 4 (0..4, 10..14)

inline constexpr bool roce_td_should_inline(size_t nbytes, uint32_t max_inline_bytes) noexcept {
    return nbytes > 0u && nbytes <= static_cast<size_t>(max_inline_bytes);
}

inline constexpr bool roce_td_is_unsupported_errno(int err) noexcept {
    return err == EOPNOTSUPP || err == ENOSYS
#if defined(ENOTSUP) && (ENOTSUP != EOPNOTSUPP)
        || err == ENOTSUP
#endif
        ;
}

// How the QPs of a link post, by number of nodes. `env` is DS41_ROCE_TD_VERBS.
// Two nodes: thread-domain verbs unless `env` is 0, inline writes as large as the QP takes, and a full send queue
// (ENOMEM) is drained and retried. Three and four nodes: plain ibv_post_send, the two-sided QP inlines up to 64 bytes, and
// ENOMEM fails the post. `env` = 1 turns on the thread domains there and changes nothing else. A QP without support for
// thread domains falls back to plain verbs.
struct RoceVerbsPolicy {
    bool     thread_domains     = false;
    uint32_t imm_inline_bytes   = kRoceTdMinInlineBytes; // two-sided QP: size to ask for
    uint32_t imm_inline_limit   = kRoceTdMinInlineBytes; // and largest write to inline, also if the QP takes more
    uint32_t max_enomem_retries = 0u;
};

inline RoceVerbsPolicy roce_verbs_policy(const char* env, int world_size) noexcept {
    RoceVerbsPolicy p{};
    const bool two = ds41::tp::tp_feature_policy(world_size).roce_td_verbs;
    if (two) p = {true, kRoceTdPreferredInlineBytes, UINT32_MAX, kRoceTdDefaultMaxRetries};
    if (env != nullptr && env[0] != '\0') p.thread_domains = std::atoi(env) != 0;
    return p;
}

// Parses a single RDMA proxy CPU specification string:
//   - Explicit integer core ID in [0..4096]
//   - "a725" / "A725" / "auto" -> GB10 Cortex-A725 core 4 (keeps X925 P-cores free)
//   - Empty/invalid/negative -> -1 (unset)
inline int parse_rdma_proxy_cpu_str(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return -1;
    if (std::strcmp(env, "a725") == 0 || std::strcmp(env, "A725") == 0 ||
        std::strcmp(env, "auto") == 0 || std::strcmp(env, "AUTO") == 0) {
        return kGb10DefaultA725ProxyCpu;
    }
    char* end = nullptr;
    const long val = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || val < 0L || val > 4096L) return -1;
    return static_cast<int>(val);
}

// Non-breaking proxy CPU precedence:
//   1. DS41_RDMA_PROXY_CPU (W4 dedicated knob; supports core ID or "a725"/"auto")
//   2. DS41_RING_PIN_CPU   (existing ds41-fast ring proxy pin)
//   3. SPARKNET_ROCE_PROXY_CPU (existing ecosystem knob, preserved!)
//   4. DS41_PIN_CPU        (existing fallback)
// Three and four ranks read only 2 and 4, as in v0.18.0.
inline int resolve_rdma_proxy_cpu_env(int world_size = 2) noexcept {
    const bool new_names = world_size <= 2;
    if (const int v = new_names ? parse_rdma_proxy_cpu_str(std::getenv("DS41_RDMA_PROXY_CPU")) : -1; v >= 0) return v;
    if (const int v = parse_rdma_proxy_cpu_str(std::getenv("DS41_RING_PIN_CPU")); v >= 0) return v;
    if (const int v = new_names ? parse_rdma_proxy_cpu_str(std::getenv("SPARKNET_ROCE_PROXY_CPU")) : -1; v >= 0) return v;
    return parse_rdma_proxy_cpu_str(std::getenv("DS41_PIN_CPU"));
}

// ----------------------------------------------------------------------------
// 2. Adaptive Idle RDMA Proxy Nap (`RoceIdleNapController`)
//    Credit: Ash Hart (`TensorFold` `roce_nap.zig`, Apache-2.0)
// ----------------------------------------------------------------------------

enum class RoceNapState : uint8_t {
    ActiveSpin = 0u,
    LightNap   = 1u,
    DeepNap    = 2u,
};

struct RoceNapConfig {
    bool     enabled       = true;
    uint64_t spin_grace_ns = kRoceNapDefaultSpinGraceNs;
    uint64_t deep_after_ns = kRoceNapDefaultDeepAfterNs;
    uint32_t light_nap_us  = kRoceNapDefaultLightUs;
    uint32_t deep_nap_us   = kRoceNapDefaultDeepUs;
};

inline RoceNapConfig parse_roce_nap_config_env(
    uint64_t default_spin_grace_ns = kRoceNapDefaultSpinGraceNs,
    uint32_t default_light_nap_us  = kRoceNapDefaultLightUs
) noexcept {
    RoceNapConfig cfg{};
    cfg.spin_grace_ns = default_spin_grace_ns;
    cfg.light_nap_us  = default_light_nap_us;
    cfg.deep_nap_us   = std::max<uint32_t>(default_light_nap_us, kRoceNapDefaultDeepUs);
    if (const char* en = std::getenv("DS41_ROCE_NAP"); en && en[0] != '\0') {
        cfg.enabled = (std::atoi(en) != 0);
    }
    if (const char* us = std::getenv("DS41_ROCE_NAP_US"); us && us[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(us, &end, 10);
        if (end != us && *end == '\0' && parsed >= 10L && parsed <= 10000L) {
            cfg.light_nap_us = static_cast<uint32_t>(parsed);
            cfg.deep_nap_us  = std::max<uint32_t>(cfg.light_nap_us, kRoceNapDefaultDeepUs);
        }
    }
    return cfg;
}

class RoceIdleNapController {
public:
    explicit RoceIdleNapController(const RoceNapConfig& cfg = RoceNapConfig{}, uint64_t init_ns = 0ull) noexcept
        : cfg_(cfg), last_active_ns_(init_ns) {}

    void reset(uint64_t now_ns) noexcept {
        last_active_ns_   = now_ns;
        state_            = RoceNapState::ActiveSpin;
        consecutive_naps_ = 0u;
    }

    // Called immediately whenever a GPU doorbell arrives or a WR completes.
    void on_activity(uint64_t now_ns) noexcept {
        if (state_ != RoceNapState::ActiveSpin) {
            ++wakeups_from_nap_;
        }
        last_active_ns_   = now_ns;
        state_            = RoceNapState::ActiveSpin;
        consecutive_naps_ = 0u;
    }

    // Evaluates whether the proxy should nap right now.
    // Returns 0 when hot-spinning or when pending_sends > 0 (never delays send CQ reaping!),
    // otherwise returns the recommended sleep duration in microseconds.
    uint32_t evaluate_idle_us(uint64_t now_ns, uint32_t pending_sends) noexcept {
        if (!cfg_.enabled || pending_sends > 0u) {
            state_ = RoceNapState::ActiveSpin;
            return 0u;
        }
        if (now_ns < last_active_ns_) {
            last_active_ns_ = now_ns;
            state_ = RoceNapState::ActiveSpin;
            return 0u;
        }
        const uint64_t idle_ns = now_ns - last_active_ns_;
        if (idle_ns < cfg_.spin_grace_ns) {
            state_ = RoceNapState::ActiveSpin;
            return 0u;
        }
        ++consecutive_naps_;
        ++total_naps_;
        if (idle_ns >= cfg_.deep_after_ns && cfg_.deep_nap_us > 0u) {
            state_ = RoceNapState::DeepNap;
            return cfg_.deep_nap_us;
        }
        state_ = RoceNapState::LightNap;
        return cfg_.light_nap_us;
    }

    RoceNapState state() const noexcept { return state_; }
    uint64_t total_naps() const noexcept { return total_naps_; }
    uint64_t consecutive_naps() const noexcept { return consecutive_naps_; }
    uint64_t wakeups_from_nap() const noexcept { return wakeups_from_nap_; }
    const RoceNapConfig& config() const noexcept { return cfg_; }

    static void nap_us_nanosleep(uint32_t sleep_us) noexcept {
        if (sleep_us == 0u) return;
#if defined(__linux__) || defined(__APPLE__)
        struct timespec req{};
        req.tv_sec  = static_cast<time_t>(sleep_us / 1000000u);
        req.tv_nsec = static_cast<long>((sleep_us % 1000000u) * 1000u);
        (void)::nanosleep(&req, nullptr);
#endif
    }

private:
    RoceNapConfig cfg_{};
    uint64_t      last_active_ns_   = 0ull;
    RoceNapState  state_            = RoceNapState::ActiveSpin;
    uint64_t      consecutive_naps_ = 0ull;
    uint64_t      total_naps_       = 0ull;
    uint64_t      wakeups_from_nap_ = 0ull;
};

// ----------------------------------------------------------------------------
// 3. Generic Lockless Thread-Domain Extended Verbs Context (`RoceTdContextT`)
//    Templated on `Ops` so BOTH real `libibverbs` AND deterministic macOS/Linux
//    ASan+UBSan mocks exercise 100% of init, EOPNOTSUPP fallback, inline
//    thresholding, bounded ENOMEM retry + abort_flag, and strict reverse-order
//    teardown (`qp -> cq -> parent_pd -> td`)!
// ----------------------------------------------------------------------------

enum class RoceTdFallbackReason : uint8_t {
    None            = 0u,
    DisabledByEnv   = 1u,
    TdUnsupported   = 2u,
    ParentPdFailed  = 3u,
    QpExUnsupported = 4u,
};

struct RoceTdQpParams {
    uint32_t max_send_wr          = 128u;
    uint32_t max_recv_wr          = 1u;
    uint32_t max_send_sge         = 1u;
    uint32_t max_recv_sge         = 1u;
    uint32_t preferred_inline     = kRoceTdPreferredInlineBytes;
    uint32_t fallback_inline      = kRoceTdMinInlineBytes;
    uint32_t inline_limit         = UINT32_MAX; // caps the inline size that the created QP reports
    bool     sq_sig_all           = false;
    bool     enable_rdma_write    = true;
    bool     enable_write_imm     = false;
    uint32_t max_enomem_retries   = kRoceTdDefaultMaxRetries;
};

struct RoceTdStats {
    bool                 td_active            = false;
    RoceTdFallbackReason fallback_reason      = RoceTdFallbackReason::None;
    uint32_t             max_inline_data      = 0u;
    uint64_t             posts_td_ex          = 0ull;
    uint64_t             posts_legacy         = 0ull;
    uint64_t             inline_data_posts    = 0ull;
    uint64_t             enomem_retries       = 0ull;
    uint64_t             cq_drains_on_enomem  = 0ull;
    uint64_t             post_failures        = 0ull;
};

struct RoceTdWriteWithFlagReq {
    uint64_t local_data_addr  = 0ull;
    uint32_t local_data_lkey  = 0u;
    uint64_t remote_data_addr = 0ull;
    size_t   data_bytes       = 0u;
    uint64_t remote_flag_addr = 0ull;
    uint64_t flag_val         = 0ull;
    uint32_t remote_rkey      = 0u;
    uint64_t wr_id            = 0ull;
};

struct RoceTdWriteImmReq {
    uint64_t local_addr  = 0ull;
    uint32_t local_lkey  = 0u;
    uint64_t remote_addr = 0ull;
    uint32_t remote_rkey = 0u;
    uint32_t length      = 0u;
    uint32_t imm_data_be = 0u; // already in network byte order (htonl)
    uint64_t wr_id       = 0ull;
    bool     signaled    = true;
};

namespace detail {

template <typename Ops, typename CqPtr, typename = void>
struct has_ops_poll_cq : std::false_type {};

template <typename Ops, typename CqPtr>
struct has_ops_poll_cq<
    Ops, CqPtr,
    std::void_t<decltype(std::declval<const Ops&>().poll_cq(std::declval<CqPtr>()))>
> : std::true_type {};

} // namespace detail

template <typename Ops>
class RoceTdContextT {
public:
    using ContextPtr = typename Ops::ContextPtr;
    using PdPtr      = typename Ops::PdPtr;
    using TdPtr      = typename Ops::TdPtr;
    using CqPtr      = typename Ops::CqPtr;
    using QpPtr      = typename Ops::QpPtr;
    using QpExPtr    = typename Ops::QpExPtr;

    explicit RoceTdContextT(Ops ops = Ops{}) noexcept : ops_(ops) {}

    ~RoceTdContextT() {
        destroy_all();
    }

    RoceTdContextT(const RoceTdContextT&) = delete;
    RoceTdContextT& operator=(const RoceTdContextT&) = delete;

    // Initializes a QP backed by a single-owner thread domain + parent PD +
    // extended QP (`ibv_create_qp_ex`) when supported, or automatically falls
    // back to a standard QP (`ibv_create_qp`) on `EOPNOTSUPP` / `ENOSYS` or
    // when `try_td == false`.
    bool init_qp(
        ContextPtr ctx,
        PdPtr base_pd,
        CqPtr send_cq,
        CqPtr recv_cq,
        const RoceTdQpParams& params,
        bool try_td = true
    ) noexcept {
        destroy_all();
        if (!ctx || !base_pd || !send_cq || !recv_cq) return false;
        params_  = params;
        send_cq_ = send_cq;

        bool td_ready = false;
        if (!try_td) {
            stats_.fallback_reason = RoceTdFallbackReason::DisabledByEnv;
        } else {
            int td_err = 0;
            td_ = ops_.alloc_td(ctx, td_err);
            if (!td_) {
                stats_.fallback_reason = RoceTdFallbackReason::TdUnsupported;
                if (!roce_td_is_unsupported_errno(td_err) && td_err != 0) {
                    // Any alloc_td failure still safely degrades to legacy QP.
                    stats_.fallback_reason = RoceTdFallbackReason::TdUnsupported;
                }
            } else {
                int pd_err = 0;
                parent_pd_ = ops_.alloc_parent_domain(ctx, base_pd, td_, pd_err);
                if (!parent_pd_) {
                    ops_.dealloc_td(td_);
                    td_ = nullptr;
                    stats_.fallback_reason = RoceTdFallbackReason::ParentPdFailed;
                } else {
                    uint32_t actual_inline = params.preferred_inline;
                    int qp_err = 0;
                    qp_ = ops_.create_qp_ex(ctx, parent_pd_, send_cq, recv_cq, params, actual_inline, qp_err);
                    if (!qp_ && params.preferred_inline > params.fallback_inline) {
                        actual_inline = params.fallback_inline;
                        qp_ = ops_.create_qp_ex(ctx, parent_pd_, send_cq, recv_cq, params, actual_inline, qp_err);
                    }
                    if (qp_) {
                        qp_ex_ = ops_.qp_to_qp_ex(qp_);
                    }
                    if (qp_ && qp_ex_ && actual_inline >= params.fallback_inline) {
                        td_ready = true;
                        stats_.td_active = true;
                        stats_.fallback_reason = RoceTdFallbackReason::None;
                        stats_.max_inline_data = std::min(actual_inline, params.inline_limit);
                    } else {
                        if (qp_) {
                            ops_.destroy_qp(qp_);
                            qp_ = nullptr;
                        }
                        qp_ex_ = nullptr;
                        ops_.dealloc_pd(parent_pd_);
                        parent_pd_ = nullptr;
                        ops_.dealloc_td(td_);
                        td_ = nullptr;
                        stats_.fallback_reason = RoceTdFallbackReason::QpExUnsupported;
                    }
                }
            }
        }

        if (!td_ready) {
            uint32_t actual_inline = params.preferred_inline;
            qp_ = ops_.create_qp_legacy(base_pd, send_cq, recv_cq, params, actual_inline);
            if (!qp_ && params.preferred_inline > params.fallback_inline) {
                actual_inline = params.fallback_inline;
                qp_ = ops_.create_qp_legacy(base_pd, send_cq, recv_cq, params, actual_inline);
            }
            if (!qp_ || actual_inline < params.fallback_inline) {
                destroy_all();
                return false;
            }
            stats_.td_active = false;
            stats_.max_inline_data = std::min(actual_inline, params.inline_limit);
        }
        return true;
    }

    // Split teardown enforces strict reverse order (`qp -> [caller destroys cq] -> parent_pd -> td`).
    void destroy_qp() noexcept {
        if (qp_) {
            ops_.destroy_qp(qp_);
            qp_ = nullptr;
        }
        qp_ex_ = nullptr;
    }

    void destroy_domains() noexcept {
        if (parent_pd_) {
            ops_.dealloc_pd(parent_pd_);
            parent_pd_ = nullptr;
        }
        if (td_) {
            ops_.dealloc_td(td_);
            td_ = nullptr;
        }
        stats_.td_active = false;
        stats_.max_inline_data = 0u;
    }

    void destroy_all() noexcept {
        destroy_qp();
        destroy_domains();
        send_cq_ = nullptr;
    }

    using PollCqFn = int (*)(void* ctx) noexcept;

    // Lockless (or legacy fallback) one-sided RDMA_WRITE + trailing inline 8B completion flag
    // with bounded ENOMEM retry (draining send CQ when available) respecting `abort_flag`.
    bool post_rdma_write_with_flag(
        const RoceTdWriteWithFlagReq& req,
        const std::atomic<bool>* abort_flag = nullptr,
        PollCqFn poll_cq_fn = nullptr,
        void* poll_cq_ctx = nullptr
    ) noexcept {
        if (!qp_) return false;
        const bool data_inline = roce_td_should_inline(req.data_bytes, stats_.max_inline_data);
        const uint32_t max_tries = params_.max_enomem_retries + 1u;

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt) {
            if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                ++stats_.post_failures;
                return false;
            }
            int rc = 0;
            if (stats_.td_active && qp_ex_) {
                rc = ops_.post_write_with_flag_ex(qp_ex_, req, data_inline);
            } else {
                rc = ops_.post_write_with_flag_legacy(qp_, req, data_inline);
            }
            if (rc == 0) {
                if (stats_.td_active) ++stats_.posts_td_ex;
                else                  ++stats_.posts_legacy;
                if (data_inline)      ++stats_.inline_data_posts;
                return true;
            }
            if (rc == ENOMEM && attempt + 1u < max_tries) {
                ++stats_.enomem_retries;
                const int drained = drain_cq_on_enomem(poll_cq_fn, poll_cq_ctx);
                if (drained < 0) {
                    ++stats_.post_failures;
                    return false;
                }
                if (drained > 0) {
                    stats_.cq_drains_on_enomem += static_cast<uint64_t>(drained);
                    continue;
                }
                ops_.retry_backoff(attempt);
                continue;
            }
            ++stats_.post_failures;
            return false;
        }
        ++stats_.post_failures;
        return false;
    }

    // Lockless (or legacy fallback) RDMA_WRITE_WITH_IMM with inline fast-path & bounded ENOMEM retry.
    bool post_rdma_write_imm(
        const RoceTdWriteImmReq& req,
        const std::atomic<bool>* abort_flag = nullptr,
        PollCqFn poll_cq_fn = nullptr,
        void* poll_cq_ctx = nullptr
    ) noexcept {
        if (!qp_) return false;
        const bool use_inline = roce_td_should_inline(req.length, stats_.max_inline_data);
        const uint32_t max_tries = params_.max_enomem_retries + 1u;

        for (uint32_t attempt = 0u; attempt < max_tries; ++attempt) {
            if (abort_flag && abort_flag->load(std::memory_order_acquire)) {
                ++stats_.post_failures;
                return false;
            }
            int rc = 0;
            if (stats_.td_active && qp_ex_) {
                rc = ops_.post_write_imm_ex(qp_ex_, req, use_inline);
            } else {
                rc = ops_.post_write_imm_legacy(qp_, req, use_inline);
            }
            if (rc == 0) {
                if (stats_.td_active) ++stats_.posts_td_ex;
                else                  ++stats_.posts_legacy;
                if (use_inline)       ++stats_.inline_data_posts;
                return true;
            }
            if (rc == ENOMEM && attempt + 1u < max_tries) {
                ++stats_.enomem_retries;
                const int drained = drain_cq_on_enomem(poll_cq_fn, poll_cq_ctx);
                if (drained < 0) {
                    ++stats_.post_failures;
                    return false;
                }
                if (drained > 0) {
                    stats_.cq_drains_on_enomem += static_cast<uint64_t>(drained);
                    continue;
                }
                ops_.retry_backoff(attempt);
                continue;
            }
            ++stats_.post_failures;
            return false;
        }
        ++stats_.post_failures;
        return false;
    }

    QpPtr   qp() const noexcept { return qp_; }
    QpExPtr qp_ex() const noexcept { return qp_ex_; }
    PdPtr   parent_pd() const noexcept { return parent_pd_; }
    TdPtr   td() const noexcept { return td_; }
    bool    td_active() const noexcept { return stats_.td_active; }
    uint32_t max_inline_data() const noexcept { return stats_.max_inline_data; }
    const RoceTdStats& stats() const noexcept { return stats_; }
    Ops& ops() noexcept { return ops_; }
    const Ops& ops() const noexcept { return ops_; }

private:
    int drain_cq_on_enomem(PollCqFn poll_cq_fn, void* poll_cq_ctx) const noexcept {
        if (poll_cq_fn) {
            return poll_cq_fn(poll_cq_ctx);
        }
        if constexpr (detail::has_ops_poll_cq<Ops, CqPtr>::value) {
            if (send_cq_) {
                return static_cast<int>(ops_.poll_cq(send_cq_));
            }
        }
        return 0;
    }

    Ops            ops_{};
    RoceTdQpParams params_{};
    CqPtr          send_cq_   = nullptr;
    TdPtr          td_        = nullptr;
    PdPtr          parent_pd_ = nullptr;
    QpPtr          qp_        = nullptr;
    QpExPtr        qp_ex_     = nullptr;
    RoceTdStats    stats_{};
};

// ----------------------------------------------------------------------------
// 4. Live `libibverbs` Backend (`LibibverbsTdOps` + `RoceTdContext`)
//    Activated automatically when `<infiniband/verbs.h>` has been included
//    prior to this header (`INFINIBAND_VERBS_H`) or when `DS41_ROCE_WITH_IBVERBS`
//    is defined (e.g. `src/rdma_direct4.cpp` on Linux).
// ----------------------------------------------------------------------------

#if defined(INFINIBAND_VERBS_H) || defined(DS41_ROCE_WITH_IBVERBS)

struct LibibverbsTdOps {
    using ContextPtr = ibv_context*;
    using PdPtr      = ibv_pd*;
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
    using TdPtr      = ibv_td*;
    using QpExPtr    = ibv_qp_ex*;
#else
    using TdPtr      = void*;
    using QpExPtr    = void*;
#endif
    using CqPtr      = ibv_cq*;
    using QpPtr      = ibv_qp*;

    TdPtr alloc_td(ContextPtr ctx, int& err_out) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        ibv_td_init_attr attr{};
        attr.comp_mask = 0;
        errno = 0;
        ibv_td* td = ibv_alloc_td(ctx, &attr);
        err_out = td ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        return td;
#else
        (void)ctx;
        err_out = EOPNOTSUPP;
        return nullptr;
#endif
    }

    void dealloc_td(TdPtr td) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        if (td) (void)ibv_dealloc_td(td);
#else
        (void)td;
#endif
    }

    PdPtr alloc_parent_domain(ContextPtr ctx, PdPtr base_pd, TdPtr td, int& err_out) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        ibv_parent_domain_init_attr attr{};
        attr.pd        = base_pd;
        attr.td        = td;
        attr.comp_mask = 0;
        errno = 0;
        ibv_pd* ppd = ibv_alloc_parent_domain(ctx, &attr);
        err_out = ppd ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        return ppd;
#else
        (void)ctx; (void)base_pd; (void)td;
        err_out = EOPNOTSUPP;
        return nullptr;
#endif
    }

    void dealloc_pd(PdPtr pd) const noexcept {
        if (pd) (void)ibv_dealloc_pd(pd);
    }

    QpPtr create_qp_ex(
        ContextPtr ctx, PdPtr parent_pd, CqPtr send_cq, CqPtr recv_cq,
        const RoceTdQpParams& p, uint32_t& actual_inline, int& err_out
    ) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        ibv_qp_init_attr_ex attr{};
        attr.send_cq             = send_cq;
        attr.recv_cq             = recv_cq;
        attr.qp_type             = IBV_QPT_RC;
        attr.sq_sig_all          = p.sq_sig_all ? 1 : 0;
        attr.cap.max_send_wr     = p.max_send_wr;
        attr.cap.max_recv_wr     = p.max_recv_wr;
        attr.cap.max_send_sge    = p.max_send_sge;
        attr.cap.max_recv_sge    = p.max_recv_sge;
        attr.cap.max_inline_data = actual_inline;
        attr.pd                  = parent_pd;
        attr.comp_mask           = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
        attr.send_ops_flags      = 0u;
        if (p.enable_rdma_write) attr.send_ops_flags |= IBV_QP_EX_WITH_RDMA_WRITE;
        if (p.enable_write_imm)  attr.send_ops_flags |= IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
        errno = 0;
        ibv_qp* qp = ibv_create_qp_ex(ctx, &attr);
        err_out = qp ? 0 : (errno != 0 ? errno : EOPNOTSUPP);
        if (qp) actual_inline = attr.cap.max_inline_data;
        return qp;
#else
        (void)ctx; (void)parent_pd; (void)send_cq; (void)recv_cq; (void)p; (void)actual_inline;
        err_out = EOPNOTSUPP;
        return nullptr;
#endif
    }

    QpExPtr qp_to_qp_ex(QpPtr qp) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        return qp ? ibv_qp_to_qp_ex(qp) : nullptr;
#else
        (void)qp;
        return nullptr;
#endif
    }

    QpPtr create_qp_legacy(
        PdPtr base_pd, CqPtr send_cq, CqPtr recv_cq,
        const RoceTdQpParams& p, uint32_t& actual_inline
    ) const noexcept {
        ibv_qp_init_attr attr{};
        attr.send_cq             = send_cq;
        attr.recv_cq             = recv_cq;
        attr.qp_type             = IBV_QPT_RC;
        attr.sq_sig_all          = p.sq_sig_all ? 1 : 0;
        attr.cap.max_send_wr     = p.max_send_wr;
        attr.cap.max_recv_wr     = p.max_recv_wr;
        attr.cap.max_send_sge    = p.max_send_sge;
        attr.cap.max_recv_sge    = p.max_recv_sge;
        attr.cap.max_inline_data = actual_inline;
        ibv_qp* qp = ibv_create_qp(base_pd, &attr);
        if (qp) actual_inline = attr.cap.max_inline_data;
        return qp;
    }

    void destroy_qp(QpPtr qp) const noexcept {
        if (qp) (void)ibv_destroy_qp(qp);
    }

    int post_write_with_flag_ex(
        QpExPtr qp_ex, const RoceTdWriteWithFlagReq& r, bool data_inline
    ) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        ibv_wr_start(qp_ex);
        if (r.data_bytes > 0u) {
            qp_ex->wr_id    = r.wr_id;
            qp_ex->wr_flags = data_inline ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
            ibv_wr_rdma_write(qp_ex, r.remote_rkey, r.remote_data_addr);
            if (data_inline) {
                ibv_wr_set_inline_data(qp_ex,
                                       reinterpret_cast<void*>(static_cast<uintptr_t>(r.local_data_addr)),
                                       r.data_bytes);
            } else {
                ibv_wr_set_sge(qp_ex, r.local_data_lkey, r.local_data_addr,
                               static_cast<uint32_t>(r.data_bytes));
            }
        }
        uint64_t flag_copy = r.flag_val;
        qp_ex->wr_id    = r.wr_id;
        qp_ex->wr_flags = static_cast<unsigned int>(IBV_SEND_INLINE) |
                          static_cast<unsigned int>(IBV_SEND_SIGNALED);
        ibv_wr_rdma_write(qp_ex, r.remote_rkey, r.remote_flag_addr);
        ibv_wr_set_inline_data(qp_ex, &flag_copy, sizeof(uint64_t));
        return ibv_wr_complete(qp_ex);
#else
        (void)qp_ex; (void)r; (void)data_inline;
        return EOPNOTSUPP;
#endif
    }

    int post_write_with_flag_legacy(
        QpPtr qp, const RoceTdWriteWithFlagReq& r, bool data_inline
    ) const noexcept {
        uint64_t flag_copy = r.flag_val;
        ibv_sge sge_flag{};
        sge_flag.addr   = reinterpret_cast<uint64_t>(&flag_copy);
        sge_flag.length = static_cast<uint32_t>(sizeof(uint64_t));
        sge_flag.lkey   = 0u;

        ibv_send_wr wr_flag{};
        wr_flag.wr_id      = r.wr_id;
        wr_flag.next       = nullptr;
        wr_flag.sg_list    = &sge_flag;
        wr_flag.num_sge    = 1;
        wr_flag.opcode     = IBV_WR_RDMA_WRITE;
        wr_flag.send_flags = static_cast<unsigned int>(IBV_SEND_INLINE) |
                             static_cast<unsigned int>(IBV_SEND_SIGNALED);
        wr_flag.wr.rdma.remote_addr = r.remote_flag_addr;
        wr_flag.wr.rdma.rkey        = r.remote_rkey;

        ibv_send_wr* head = &wr_flag;
        ibv_sge sge_data{};
        ibv_send_wr wr_data{};
        if (r.data_bytes > 0u) {
            sge_data.addr   = r.local_data_addr;
            sge_data.length = static_cast<uint32_t>(r.data_bytes);
            sge_data.lkey   = data_inline ? 0u : r.local_data_lkey;

            wr_data.wr_id      = r.wr_id;
            wr_data.next       = &wr_flag;
            wr_data.sg_list    = &sge_data;
            wr_data.num_sge    = 1;
            wr_data.opcode     = IBV_WR_RDMA_WRITE;
            wr_data.send_flags = data_inline ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u;
            wr_data.wr.rdma.remote_addr = r.remote_data_addr;
            wr_data.wr.rdma.rkey        = r.remote_rkey;
            head = &wr_data;
        }
        ibv_send_wr* bad = nullptr;
        return ibv_post_send(qp, head, &bad);
    }

    int post_write_imm_ex(
        QpExPtr qp_ex, const RoceTdWriteImmReq& r, bool use_inline
    ) const noexcept {
#if !defined(DS41_ROCE_DISABLE_TD_VERBS)
        ibv_wr_start(qp_ex);
        qp_ex->wr_id    = r.wr_id;
        qp_ex->wr_flags = (r.signaled ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u) |
                          (use_inline ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        ibv_wr_rdma_write_imm(qp_ex, r.remote_rkey, r.remote_addr, r.imm_data_be);
        if (use_inline) {
            ibv_wr_set_inline_data(qp_ex,
                                   reinterpret_cast<void*>(static_cast<uintptr_t>(r.local_addr)),
                                   r.length);
        } else {
            ibv_wr_set_sge(qp_ex, r.local_lkey, r.local_addr, r.length);
        }
        return ibv_wr_complete(qp_ex);
#else
        (void)qp_ex; (void)r; (void)use_inline;
        return EOPNOTSUPP;
#endif
    }

    int post_write_imm_legacy(
        QpPtr qp, const RoceTdWriteImmReq& r, bool use_inline
    ) const noexcept {
        ibv_sge sge{};
        sge.addr   = r.local_addr;
        sge.length = r.length;
        sge.lkey   = use_inline ? 0u : r.local_lkey;
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id      = r.wr_id;
        wr.sg_list    = &sge;
        wr.num_sge    = 1;
        wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = (r.signaled ? static_cast<unsigned int>(IBV_SEND_SIGNALED) : 0u) |
                        (use_inline ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0u);
        wr.imm_data   = r.imm_data_be;
        wr.wr.rdma.remote_addr = r.remote_addr;
        wr.wr.rdma.rkey        = r.remote_rkey;
        return ibv_post_send(qp, &wr, &bad);
    }

    void retry_backoff(uint32_t attempt) const noexcept {
        if (attempt < 8u) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
            asm volatile("pause" ::: "memory");
#endif
        } else {
            RoceIdleNapController::nap_us_nanosleep(attempt < 24u ? 5u : 25u);
        }
    }
};

using RoceTdContext = RoceTdContextT<LibibverbsTdOps>;

#endif // defined(INFINIBAND_VERBS_H) || defined(DS41_ROCE_WITH_IBVERBS)

} // namespace ds41::comm
