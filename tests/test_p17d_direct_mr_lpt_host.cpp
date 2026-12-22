// ============================================================================
// tests/test_p17d_direct_mr_lpt_host.cpp — Pass 17D Host Unit & Wire Tests
//   1. Env gates & wave geometry (`DS41_DECODE_DIRECT_MR`, `DS41_LPT_WORMHOLE`,
//      `DS41_LPT_WORMHOLE_ASYM`, `lpt_wormhole_w0_cols`).
//   2. 2-Wave TX layout bijection & 16B alignment (`2560+2560`, `4096+1024`).
//   3. Invariance of 4-wave Wormhole `1280/320`, `kLptStateU32Count`, and
//      `kStartupProtocolRev == 19ULL`.
//   4. `kClusterCapLptWormhole2W` agreement / fail-closed rules +
//      `StartupAgreement` flags & digest sensitivity.
//   5. 4-Rank `GpuDirectRingProxy` wire verification of `WORMHOLE_2WAVE_RS_F32_AG_BF16`
//      on BOTH Direct-MR 1-sided RDMA fabric (including mixed dual/single-rail
//      Asymmetric `4096+1024` at `M=6`, out-of-order wave arrival, and 12-step
//      rotating 3-slot replay) AND legacy fallback transport -> 0-ULP bit-exact!
// ============================================================================

#include "ds41_decode_moe_lpt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_wormhole_roce.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ds41::comm;
using namespace ds41::decode_moe_lpt;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

inline uint16_t host_f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// ============================================================================
// Lightweight 4-Rank Direct-MR Loopback Fabric (1-sided RDMA_WRITE + CQE)
// ============================================================================
class SimDirectMrFabric {
public:
    void attach_rank(int rank, uint8_t* slab_ptr, size_t slab_bytes) {
        slabs_[rank] = slab_ptr;
        slab_bytes_[rank] = slab_bytes;
    }

    bool post_write(
        int src_rank, int dst_rank, uint32_t rail,
        size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        if (src_rank < 0 || src_rank >= 4 || dst_rank < 0 || dst_rank >= 4 ||
            src_rank == dst_rank || rail >= 2u) {
            return false;
        }
        uint8_t* src_slab = slabs_[src_rank];
        uint8_t* dst_slab = slabs_[dst_rank];
        if (!src_slab || !dst_slab) return false;
        if (remote_flag_off + sizeof(uint64_t) > slab_bytes_[dst_rank]) return false;
        if (data_bytes > 0u) {
            if (local_off + data_bytes > slab_bytes_[src_rank] ||
                remote_off + data_bytes > slab_bytes_[dst_rank]) {
                return false;
            }
            std::memcpy(dst_slab + remote_off, src_slab + local_off, data_bytes);
        }
        auto* flag_ptr = reinterpret_cast<uint64_t*>(dst_slab + remote_flag_off);
        ring_host_store_release(flag_ptr, flag_val);

        const int pidx = ring_peer_index(src_rank, dst_rank);
        {
            std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
            cq_[src_rank][pidx][rail].push_back(wr_id);
        }
        rail_writes_[rail].fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    int poll_cq(int src_rank, int dst_rank, uint32_t rail, uint64_t* out, int max_n) {
        const int pidx = ring_peer_index(src_rank, dst_rank);
        std::lock_guard<std::mutex> lk(cq_mtx_[src_rank][pidx][rail]);
        auto& q = cq_[src_rank][pidx][rail];
        int n = 0;
        while (n < max_n && !q.empty()) {
            out[n++] = q.front();
            q.erase(q.begin());
        }
        return n;
    }

    uint64_t rail_writes(uint32_t rail) const noexcept {
        return rail_writes_[rail].load(std::memory_order_relaxed);
    }

private:
    uint8_t* slabs_[4]{nullptr, nullptr, nullptr, nullptr};
    size_t   slab_bytes_[4]{0u, 0u, 0u, 0u};
    std::mutex cq_mtx_[4][3][2];
    std::vector<uint64_t> cq_[4][3][2];
    std::atomic<uint64_t> rail_writes_[2]{0u, 0u};
};

class SimDirectMrLink {
public:
    SimDirectMrLink(SimDirectMrFabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric), self_rank_(self_rank), peer_rank_(peer_rank), cap_bytes_(cap_bytes) {}

    size_t direct_wire_capacity_bytes() const noexcept { return cap_bytes_; }
    size_t stripe_threshold_bytes() const noexcept { return kGpuDirectRingRsbalMinBytes; }
    bool   direct_slab_ready() const noexcept { return true; }

    bool post_direct_write_with_flag(
        uint32_t rail, size_t local_off, size_t remote_off, size_t data_bytes,
        size_t remote_flag_off, uint64_t flag_val, uint64_t wr_id
    ) {
        return fabric_.post_write(
            self_rank_, peer_rank_, rail, local_off, remote_off, data_bytes,
            remote_flag_off, flag_val, wr_id);
    }

    int poll_direct_send_cq(uint32_t rail, uint64_t* wr_ids_out, int max_cqes) {
        return fabric_.poll_cq(self_rank_, peer_rank_, rail, wr_ids_out, max_cqes);
    }

    uint8_t* direct_wire_send_ptr() noexcept { return nullptr; }
    const uint8_t* direct_wire_recv_ptr() const noexcept { return nullptr; }
    bool post_exchange_full_duplex(size_t, uint32_t, bool) { return false; }
    bool wait_exchange_full_duplex() { return false; }

private:
    SimDirectMrFabric& fabric_;
    int self_rank_ = 0;
    int peer_rank_ = 0;
    size_t cap_bytes_ = 0u;
};

struct FourRankHarness {
    bool use_direct_mr = true;
    size_t slot_rx_bytes = 0u;
    size_t slot_tx_bytes = 0u;

    std::array<GpuDirectRingAllocator, 4> allocs;
    std::array<GpuDirectRingProxy, 4>     proxies;
    SimDirectMrFabric mr_fabric;
    std::array<std::array<std::unique_ptr<SimDirectMrLink>, 3>, 4> mr_links;
    std::array<RdmaDirect4MeshT<SimDirectMrLink>, 4> mr_meshes;
    std::unique_ptr<InProcessDirect4Fabric> legacy_fabric;
    std::array<std::unique_ptr<InProcessDirect4Transport>, 4> legacy_transports;

    bool init(bool direct_mr, size_t rx_bytes, size_t rsbal_min_bytes = kGpuDirectRingRsbalMinBytes) {
        use_direct_mr = direct_mr;
        slot_rx_bytes = rx_bytes;
        slot_tx_bytes = std::max<size_t>(rx_bytes * 3u, 1024u * 1024u);

        if (!use_direct_mr) {
            legacy_fabric = std::make_unique<InProcessDirect4Fabric>(
                std::min<size_t>(rx_bytes, 512u * 1024u), rsbal_min_bytes);
        }

        for (int r = 0; r < 4; ++r) {
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = slot_tx_bytes;
            scfg.slot_rx_bytes = slot_rx_bytes;
            scfg.slot_aux_bytes = 512u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            if (!allocs[r].allocate_ring_slab(scfg)) return false;
            if (use_direct_mr) {
                mr_fabric.attach_rank(r, static_cast<uint8_t*>(allocs[r].slab_host_ptr()),
                                      allocs[r].slab_bytes());
            }
        }

        for (int r = 0; r < 4; ++r) {
            IRingTransport* tr = nullptr;
            if (use_direct_mr) {
                for (int k = 0; k < 3; ++k) {
                    mr_links[r][k] = std::make_unique<SimDirectMrLink>(
                        mr_fabric, r, ring_peer_rank(r, k), slot_rx_bytes);
                }
                if (!mr_meshes[r].init(r, mr_links[r][0].get(), mr_links[r][1].get(), mr_links[r][2].get())) {
                    return false;
                }
                mr_meshes[r].set_direct_mr_enabled(true);
                tr = &mr_meshes[r];
            } else {
                legacy_transports[r] = std::make_unique<InProcessDirect4Transport>(*legacy_fabric, r);
                tr = legacy_transports[r].get();
            }

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.pin_cpu = -1;
            pcfg.rsbal_enabled = true;
            pcfg.rsbal_min_bytes = rsbal_min_bytes;
            pcfg.inline_max_bytes = kGpuDirectRingInlineMaxBytes;
            pcfg.pairwise_min_bytes = 4096u;
            pcfg.enable_direct_mr = use_direct_mr;
            pcfg.idle_spin_ns = 1000000ull;
            if (!proxies[r].start(allocs[r].control_host(), tr, pcfg)) return false;
        }
        return true;
    }

    ~FourRankHarness() {
        for (int r = 0; r < 4; ++r) proxies[r].stop();
        if (legacy_fabric) legacy_fabric->abort_all();
    }
};

void test_env_and_geometry() {
    // 1. Invariance of existing 4-wave Wormhole & LPT & Startup constants
    CHECK(ds41::wormhole::kWormholeNumWaves == 4, "4-wave count invariant");
    CHECK(ds41::wormhole::kWormholeWaveCols == 1280, "4-wave 1280-col invariant");
    CHECK(ds41::wormhole::kWormholeSubQuarterCols == 320, "4-wave 320-col invariant");
    CHECK(kLptStateU32Count == 16 + 2 * 384, "kLptStateU32Count invariant");
    CHECK(ds41::kStartupProtocolRev == 19ULL, "kStartupProtocolRev == 19ULL invariant");

    // 2. Env parsers
    CHECK(parse_env_default_on(nullptr), "default_on nullptr");
    CHECK(parse_env_default_on(""), "default_on empty");
    CHECK(parse_env_default_on("1"), "default_on 1");
    CHECK(!parse_env_default_on("0"), "default_on 0");
    CHECK(!parse_env_default_on("off"), "default_on off");
    CHECK(!parse_env_default_on("false"), "default_on false");

    CHECK(!parse_env_default_off(nullptr), "default_off nullptr");
    CHECK(!parse_env_default_off(""), "default_off empty");
    CHECK(!parse_env_default_off("0"), "default_off 0");
    CHECK(parse_env_default_off("1"), "default_off 1");
    CHECK(parse_env_default_off("on"), "default_off on");
    CHECK(parse_env_default_off("true"), "default_off true");

    // Default behavior across M = 0..96
    for (int m = 0; m <= 96; ++m) {
        CHECK(lpt_wormhole_enabled(m, 1) == (m >= 9 && m <= 32), "lpt_wormhole_enabled force on");
        CHECK(!lpt_wormhole_enabled(m, 0), "lpt_wormhole_enabled force off");
        CHECK(lpt_wormhole_asym_enabled(m, 1) == (m >= 6 && m <= 8), "lpt_wormhole_asym force on");
        CHECK(!lpt_wormhole_asym_enabled(m, 0), "lpt_wormhole_asym force off");
        const int w0_sym_only = lpt_wormhole_w0_cols(m, 1, 0);
        CHECK(w0_sym_only == ((m >= 9 && m <= 32) ? 2560 : 0), "w0_cols sym only");
        const int w0_both = lpt_wormhole_w0_cols(m, 1, 1);
        const int exp_both = (m >= 9 && m <= 32) ? 2560 : ((m >= 6 && m <= 8) ? 4096 : 0);
        CHECK(w0_both == exp_both, "w0_cols sym+asym");
    }

    // DS41_C1_RDMA_STRIPE: off unless asked for, rows 4..8 only, wins over the 4096 split there.
    using ds41::wormhole::c1_rdma_stripe_from_str;
    CHECK(!c1_rdma_stripe_from_str(nullptr) && !c1_rdma_stripe_from_str("") && !c1_rdma_stripe_from_str("0"),
          "stripe default off");
    CHECK(c1_rdma_stripe_from_str("1") && c1_rdma_stripe_from_str("on") && !c1_rdma_stripe_from_str("2"),
          "stripe parser");
    for (int m = 0; m <= 96; ++m) {
        for (int asym = 0; asym <= 1; ++asym) {
            const int without = lpt_wormhole_w0_cols(m, true, asym != 0);
            CHECK(lpt_wormhole_w0_cols(m, true, asym != 0, false) == without, "stripe off changes nothing");
            CHECK(lpt_wormhole_w0_cols(m, true, asym != 0, true) == ((m >= 4 && m <= 8) ? 3840 : without),
                  "stripe rows");
        }
    }
    CHECK(ds41::wormhole::c1_rdma_stripe_startup_tag(false) == 0ULL &&
          ds41::wormhole::c1_rdma_stripe_startup_tag(true) != 0ULL, "stripe startup tag");

    // 3. 2-Wave metadata pack/unpack + TX layout bijection & 16B alignment
    CHECK(ring_wormhole_2wave_valid_w0_cols(2560u), "2560 valid");
    CHECK(ring_wormhole_2wave_valid_w0_cols(4096u), "4096 valid");
    CHECK(ring_wormhole_2wave_valid_w0_cols(3840u), "3840 valid");
    CHECK(ring_wormhole_2wave_tail_1hop(3840u) && !ring_wormhole_2wave_tail_1hop(2560u) &&
          !ring_wormhole_2wave_tail_1hop(4096u), "only 3840 has a one-hop tail");
    for (size_t M : {size_t{4}, size_t{8}, size_t{32}}) {
        for (uint32_t w0 : {2560u, 4096u}) {
            // The two older splits keep their exact bound: M * 1280 FP32 above the midpoint.
            const size_t need = M * 1280u * 4u;
            CHECK(ring_wormhole_2wave_rx_fits(2u * need, M, w0), "quarter split fits");
            CHECK(!ring_wormhole_2wave_rx_fits(2u * need - 256u, M, w0), "quarter split bound");
        }
        const size_t need = M * (960u + 1280u) * 4u;
        CHECK(ring_wormhole_2wave_rx_fits(2u * need, M, 3840u), "stripe fits");
        CHECK(!ring_wormhole_2wave_rx_fits(2u * need - 256u, M, 3840u), "stripe bound");
        CHECK((ring_wormhole_2wave_w1_f32_rx_offset(2u * need, M, 3840u) & 127u) == 0u, "tail is line aligned");
    }
    CHECK(!ring_wormhole_2wave_valid_w0_cols(0u), "0 invalid");
    CHECK(!ring_wormhole_2wave_valid_w0_cols(5120u), "5120 invalid");
    CHECK(!ring_wormhole_2wave_valid_w0_cols(1280u), "1280 invalid");
    CHECK(!ring_wormhole_2wave_valid_w0_cols(2500u), "2500 invalid");

    for (uint32_t w0 : {2560u, 3840u, 4096u}) {
        for (int M : {4, 5, 6, 7, 8, 9, 12, 16, 24, 32}) {
            const uint64_t meta = ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), w0);
            CHECK(ring_wormhole_2wave_unpack_M(meta) == static_cast<uint32_t>(M), "unpack M");
            CHECK(ring_wormhole_2wave_unpack_w0_cols(meta) == w0, "unpack w0_cols");

            const size_t total = static_cast<size_t>(M) * 5120u;
            std::vector<uint8_t> seen(total, 0u);
            for (int tok = 0; tok < M; ++tok) {
                for (int col = 0; col < 5120; ++col) {
                    const size_t idx = ring_wormhole_2wave_tx_index(M, tok, col, static_cast<int>(w0));
                    CHECK(idx < total, "tx index in bounds");
                    CHECK(seen[idx] == 0u, "tx index bijective");
                    seen[idx] = 1u;
                    if ((col & 3) == 0) {
                        CHECK((idx & 3u) == 0u, "4-float / 16B alignment");
                    }
                    if ((col & 7) == 0) {
                        CHECK((idx & 7u) == 0u, "8-bf16 / 16B alignment");
                    }
                }
            }
            // Verify wave 0 occupies [0, M * w0) and wave 1 occupies [M * w0, M * 5120)
            for (int tok = 0; tok < M; ++tok) {
                for (int col = 0; col < static_cast<int>(w0); ++col) {
                    const size_t idx = ring_wormhole_2wave_tx_index(M, tok, col, static_cast<int>(w0));
                    CHECK(idx < static_cast<size_t>(M) * w0, "wave 0 prefix");
                }
                for (int col = static_cast<int>(w0); col < 5120; ++col) {
                    const size_t idx = ring_wormhole_2wave_tx_index(M, tok, col, static_cast<int>(w0));
                    CHECK(idx >= static_cast<size_t>(M) * w0, "wave 1 suffix");
                }
            }
        }
    }
}

// Wave-major W2 order of the stripe: every tile once, wave 0 first, and inside a wave the experts
// in LPT order (the RedAsync W2 waits per expert, so that order is what keeps it from stalling).
void test_stripe_task_order() {
    for (int n_act : {1, 6, 17, 28, 48}) {
        std::vector<int> seen(static_cast<size_t>(n_act) * 80u, 0);
        int last_wave = 0, last_expert = 0;
        for (int task = 0; task < n_act * 80; ++task) {
            const auto t = lpt_w2_task(task, n_act, 80, 3840 / 64);
            CHECK(t.wave == (t.nt >= 60 ? 1 : 0) && t.wave_tiles == (t.wave ? 20 : 60), "stripe wave of tile");
            CHECK(t.wave >= last_wave, "wave 0 first");
            if (t.wave != last_wave) last_expert = 0;
            CHECK(t.expert_index >= last_expert, "experts ascend inside a wave");
            last_wave = t.wave; last_expert = t.expert_index;
            ++seen[static_cast<size_t>(t.expert_index) * 80u + static_cast<size_t>(t.nt)];
        }
        for (int c : seen) CHECK(c == 1, "each tile once");
    }
}

void test_caps_and_startup_agreement() {
    // 1. ClusterCollectiveCaps agreement & fail-closed clearing
    std::array<ClusterCollectiveCaps, 4> caps{};
    for (int r = 0; r < 4; ++r) {
        caps[r].magic = kClusterCapsMagic;
        caps[r].flags = kClusterCapRingDirect | kClusterCapRingZeroCopy |
                        kClusterCapWormholeRoce | kClusterCapLptWormhole2W |
                        kClusterCapDecodeRsag | kClusterCapBf16Ag;
        caps[r].ring_max_elems = 1024u * 5120u;
    }
    ClusterCollectiveCaps agreed{};
    bool mismatch = false;
    CHECK(agree_cluster_collective_caps(caps.data(), 4, &agreed, &mismatch), "agree all on");
    CHECK(!mismatch, "no mismatch");
    CHECK((agreed.flags & kClusterCapLptWormhole2W) != 0u, "LptWormhole2W agreed ON");

    // Clear LptWormhole2W on rank 3 -> clears cluster-wide
    caps[3].flags &= ~kClusterCapLptWormhole2W;
    CHECK(agree_cluster_collective_caps(caps.data(), 4, &agreed, &mismatch), "agree rank3 off");
    CHECK(mismatch, "mismatch detected");
    CHECK((agreed.flags & kClusterCapLptWormhole2W) == 0u, "LptWormhole2W cleared");
    CHECK((agreed.flags & kClusterCapWormholeRoce) != 0u, "WormholeRoce still on");

    // Clear WormholeRoce on rank 1 while LptWormhole2W is set -> must clear LptWormhole2W too
    caps[3].flags |= kClusterCapLptWormhole2W;
    caps[1].flags &= ~kClusterCapWormholeRoce;
    CHECK(agree_cluster_collective_caps(caps.data(), 4, &agreed, &mismatch), "agree rank1 no wh");
    CHECK((agreed.flags & kClusterCapWormholeRoce) == 0u, "WormholeRoce cleared");
    CHECK((agreed.flags & kClusterCapLptWormhole2W) == 0u, "LptWormhole2W fail-closed without WormholeRoce");

    // 2. StartupAgreement flags & digest sensitivity
    CHECK((ds41::kStartupFlagsValidMask & ds41::STARTUP_FLAG_DECODE_DIRECT_MR) != 0u, "flag decode_direct_mr valid");
    CHECK((ds41::kStartupFlagsValidMask & ds41::STARTUP_FLAG_LPT_WORMHOLE) != 0u, "flag lpt_wormhole valid");
    CHECK((ds41::kStartupFlagsValidMask & ds41::STARTUP_FLAG_LPT_WORMHOLE_ASYM) != 0u, "flag lpt_wormhole_asym valid");

    const std::string fmt = ds41::format_startup_flags(
        ds41::STARTUP_FLAG_DECODE_DIRECT_MR | ds41::STARTUP_FLAG_LPT_WORMHOLE | ds41::STARTUP_FLAG_LPT_WORMHOLE_ASYM);
    CHECK(fmt.find("decode_direct_mr") != std::string::npos, "format decode_direct_mr");
    CHECK(fmt.find("lpt_wormhole") != std::string::npos, "format lpt_wormhole");
    CHECK(fmt.find("lpt_wormhole_asym") != std::string::npos, "format lpt_wormhole_asym");

    const uint64_t d_base = ds41::startup_runtime_config_digest_u64(
        true, true, true, 128, true, true, true, false, 2048, true, 12, true, true, 8, true,
        ds41::kStartupProtocolRev, true, 64, 65536u, true, true, true, true, true, true, 0,
        0ULL, false, 0ULL, 0ULL, false, false, 2, 1,
        /*decode_direct_mr=*/true, /*lpt_wormhole=*/true, /*lpt_wormhole_asym=*/false);
    const uint64_t d_no_dmr = ds41::startup_runtime_config_digest_u64(
        true, true, true, 128, true, true, true, false, 2048, true, 12, true, true, 8, true,
        ds41::kStartupProtocolRev, true, 64, 65536u, true, true, true, true, true, true, 0,
        0ULL, false, 0ULL, 0ULL, false, false, 2, 1,
        /*decode_direct_mr=*/false, /*lpt_wormhole=*/true, /*lpt_wormhole_asym=*/false);
    const uint64_t d_no_lptwh = ds41::startup_runtime_config_digest_u64(
        true, true, true, 128, true, true, true, false, 2048, true, 12, true, true, 8, true,
        ds41::kStartupProtocolRev, true, 64, 65536u, true, true, true, true, true, true, 0,
        0ULL, false, 0ULL, 0ULL, false, false, 2, 1,
        /*decode_direct_mr=*/true, /*lpt_wormhole=*/false, /*lpt_wormhole_asym=*/false);
    const uint64_t d_asym = ds41::startup_runtime_config_digest_u64(
        true, true, true, 128, true, true, true, false, 2048, true, 12, true, true, 8, true,
        ds41::kStartupProtocolRev, true, 64, 65536u, true, true, true, true, true, true, 0,
        0ULL, false, 0ULL, 0ULL, false, false, 2, 1,
        /*decode_direct_mr=*/true, /*lpt_wormhole=*/true, /*lpt_wormhole_asym=*/true);
    CHECK(d_base != d_no_dmr, "digest changes on decode_direct_mr");
    CHECK(d_base != d_no_lptwh, "digest changes on lpt_wormhole");
    CHECK(d_base != d_asym, "digest changes on lpt_wormhole_asym");
}

void run_wire_2wave_step(
    FourRankHarness& h,
    uint64_t seq,
    int M,
    uint32_t w0_cols,
    bool out_of_order_waves,
    std::mt19937& rng
) {
    constexpr int H = 5120;
    const size_t total_elems = static_cast<size_t>(M) * H;
    std::array<std::vector<float>, 4> host_in;
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    for (int r = 0; r < 4; ++r) {
        host_in[r].resize(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            host_in[r][i] = dist(rng);
        }
    }
    const bool hop_tail = ring_wormhole_2wave_tail_1hop(w0_cols);
    if (hop_tail) {
        // Sums that depend on the order of addition, and BF16 rounding ties, in both waves.
        static constexpr float kOrder[][4] = {
            {1.0e8f, 1.0f, -1.0e8f, 1.0f}, {1.0f, 1.0e8f, 1.0f, -1.0e8f}, {16777216.0f, 1.0f, 1.0f, 1.0f},
            {1.0f, 0.00390625f, 0.0f, 0.0f}, {1.0f, 0.01171875f, 0.0f, 0.0f}, {-0.0f, -0.0f, -0.0f, -0.0f},
            {1.0e-40f, 1.0e-41f, 0.0f, 0.0f},
        };
        for (size_t i = 0; i < total_elems; i += 3) {
            const auto& o = kOrder[(i / 3) % (sizeof(kOrder) / sizeof(kOrder[0]))];
            for (int r = 0; r < 4; ++r) host_in[r][i] = o[r];
        }
    }

    // Canonical 0-ULP reference: ((r0 + r1) + (r2 + r3)) -> RNE BF16
    std::vector<uint16_t> ref_bf16(total_elems);
    for (size_t i = 0; i < total_elems; ++i) {
        const float sum = (host_in[0][i] + host_in[1][i]) + (host_in[2][i] + host_in[3][i]);
        ref_bf16[i] = host_f32_to_bf16_rne(sum);
    }

    const uint32_t meta = ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), w0_cols);
    const uint32_t w_cols[2] = {w0_cols, static_cast<uint32_t>(H) - w0_cols};
    const uint32_t w_off[2]  = {0u, w0_cols};

    // Launch 4 rank producer threads simulating GPU Wave-Major LPT-1K (including out-of-order waves!)
    std::array<std::thread, 4> threads;
    for (int r = 0; r < 4; ++r) {
        threads[r] = std::thread([&, r]() {
            GpuDirectRingControl* ctrl = h.allocs[r].control_host();
            const uint32_t sidx = ring_slot_index(seq, ctrl->initial_seq);
            GpuDirectRingSlot* slot = &ctrl->slots[sidx];

            // Wait send credit on this rotating slot
            while (seq > ctrl->initial_seq + kGpuDirectRingSlots) {
                CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault before credit");
                const uint64_t done = h.use_direct_mr
                    ? ring_host_load_acquire(&slot->send_done_seq)
                    : ring_host_load_acquire(&slot->cpu_done_seq);
                if (done + kGpuDirectRingSlots >= seq) break;
                std::this_thread::yield();
            }

            // Arm slot & wake proxy at kernel entry (exactly like LPT-1K DMR_MODE==2!)
            slot->op = GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
            slot->elem_count = static_cast<uint64_t>(M) * static_cast<uint64_t>(H);
            slot->dtype_bytes = static_cast<uint32_t>(sizeof(float));
            slot->flags = kRingFlagRsbalDualRail | kRingFlagInlineHint;
            slot->reserved0 = meta;
            ring_host_store_release(&slot->gpu_ready_seq, seq);
            ring_host_store_release(&ctrl->gpu_seq_counter, seq);

            float* tx_f32 = reinterpret_cast<float*>(slot->tx_buf);

            const int wave_order[2] = {
                (out_of_order_waves && (r & 1)) ? 1 : 0,
                (out_of_order_waves && (r & 1)) ? 0 : 1
            };
            for (int wi = 0; wi < 2; ++wi) {
                const int w = wave_order[wi];
                for (int tok = 0; tok < M; ++tok) {
                    for (uint32_t dc = 0; dc < w_cols[w]; ++dc) {
                        const int col = static_cast<int>(w_off[w] + dc);
                        const size_t tx_idx = ring_wormhole_2wave_tx_index(M, tok, col, static_cast<int>(w0_cols));
                        tx_f32[tx_idx] = host_in[r][static_cast<size_t>(tok) * H + static_cast<size_t>(col)];
                    }
                }
                ring_host_store_release(&slot->gpu_wave_ready_seq[w].seq, seq);
                if (wi == 0 && out_of_order_waves) {
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            }

            // Wait completion: Direct-MR checks per-wave peer_wave_rx_flag & local_wave_aux_ready_seq
            // (just like GPU wait kernel!), plus cpu_done_seq.
            if (h.use_direct_mr) {
                const bool rsbal_on = (ctrl->rsbal_enabled != 0u);
                const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
                for (int w = 1; w >= 0; --w) {
                    const size_t subq_elems = static_cast<size_t>(M) * (w_cols[w] / 4u);
                    const size_t ag_bytes = subq_elems * sizeof(uint16_t);
                    const bool r2_dual = rsbal_on && (ag_bytes >= rsbal_min);
                    const uint32_t flag_w = static_cast<uint32_t>(w);
                    if (hop_tail && w == 1) {
                        const bool dual = rsbal_on &&
                            (ring_wormhole_2wave_w1_f32_rx_bytes(static_cast<size_t>(M), w0_cols) >= rsbal_min);
                        for (uint32_t p = 0; p < kGpuDirectRingPeers; ++p) {
                            for (int rail = 0; rail <= (dual ? 1 : 0); ++rail) {
                                while (ring_host_load_acquire(&slot->peer_wave_rx_flag[p][1][rail].seq) < seq) {
                                    CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault waiting tail");
                                    std::this_thread::yield();
                                }
                            }
                        }
                        CHECK(ring_host_load_acquire(&slot->local_wave_aux_ready_seq[1].seq) < seq,
                              "the one-hop tail has no Grace sum");
                        continue;
                    }
                    while (ring_host_load_acquire(&slot->local_wave_aux_ready_seq[flag_w].seq) < seq) {
                        CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault waiting aux");
                        std::this_thread::yield();
                    }
                    for (uint32_t p = 0; p < kGpuDirectRingPeers; ++p) {
                        while (ring_host_load_acquire(&slot->peer_wave_rx_flag[p][flag_w][0].seq) < seq) {
                            CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault waiting r2 f0");
                            std::this_thread::yield();
                        }
                        if (r2_dual) {
                            while (ring_host_load_acquire(&slot->peer_wave_rx_flag[p][flag_w][1].seq) < seq) {
                                CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault waiting r2 f1");
                                std::this_thread::yield();
                            }
                        }
                    }
                }
            } else {
                // Legacy fallback signals slot->cpu_done_seq once both waves complete
                while (ring_host_load_acquire(&slot->cpu_done_seq) < seq) {
                    CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault waiting cpu_done");
                    std::this_thread::yield();
                }
            }
            CHECK(ring_host_load_acquire_u32(&ctrl->fault) == 0u, "proxy fault == 0");

            // Unpack BF16 from slot->aux_buf (self sub-quarter) & slot->rx_buf[peer] (peer sub-quarters)
            // using the EXACT same layout formula as `ds41_ring_wormhole_2wave_unpack_kernel`!
            const uint16_t* own_bf16 = reinterpret_cast<const uint16_t*>(slot->aux_buf);
            const uint16_t* rx_bf16[3] = {
                reinterpret_cast<const uint16_t*>(slot->rx_buf[0]),
                reinterpret_cast<const uint16_t*>(slot->rx_buf[1]),
                reinterpret_cast<const uint16_t*>(slot->rx_buf[2]),
            };
            const size_t w0_subq = static_cast<size_t>(M) * (w0_cols / 4u);
            const size_t w1_subq = static_cast<size_t>(M) * ((static_cast<uint32_t>(H) - w0_cols) / 4u);
            const size_t wave_off_bf16[2] = {0u, w0_subq};
            const size_t wave_subq_cols[2] = {w0_cols / 4u, (static_cast<uint32_t>(H) - w0_cols) / 4u};
            (void)w1_subq;

            // Same formula as `ds41_ring_stripe_tail_ptrs` + `ds41_ring_sum4_f32x8_to_bf16`.
            const float* tail[4]{};
            if (hop_tail) {
                const size_t off = ring_wormhole_2wave_w1_f32_rx_offset(
                    slot->rx_capacity_bytes, static_cast<size_t>(M), w0_cols);
                tail[r] = tx_f32 + static_cast<size_t>(M) * w0_cols;
                for (int p = 0; p < static_cast<int>(kGpuDirectRingPeers); ++p) {
                    tail[ring_peer_rank(r, p)] = reinterpret_cast<const float*>(slot->rx_buf[p] + off);
                }
            }
            for (int tok = 0; hop_tail && tok < M; ++tok) {
                for (int col = static_cast<int>(w0_cols); col < H; ++col) {
                    const size_t i = ring_wormhole_2wave_tx_index(M, tok, col, static_cast<int>(w0_cols)) -
                                     static_cast<size_t>(M) * w0_cols;
                    const uint16_t got = host_f32_to_bf16_rne((tail[0][i] + tail[1][i]) + (tail[2][i] + tail[3][i]));
                    CHECK(got == ref_bf16[static_cast<size_t>(tok) * H + static_cast<size_t>(col)], "striped tail 0 ULP");
                }
            }

            for (int tok = 0; tok < M; ++tok) {
                for (int col = 0; col < (hop_tail ? static_cast<int>(w0_cols) : H); ++col) {
                    const int w = (col < static_cast<int>(w0_cols)) ? 0 : 1;
                    const int col_in_wave = (w == 0) ? col : (col - static_cast<int>(w0_cols));
                    const int sc = static_cast<int>(wave_subq_cols[w]);
                    const int owner = col_in_wave / sc;
                    const int c_in_subq = col_in_wave - owner * sc;
                    const size_t src_idx = wave_off_bf16[w] +
                                           static_cast<size_t>(tok) * static_cast<size_t>(sc) +
                                           static_cast<size_t>(c_in_subq);
                    const uint16_t got = (owner == r)
                        ? own_bf16[src_idx]
                        : rx_bf16[ring_peer_index(r, owner)][src_idx];
                    const uint16_t exp = ref_bf16[static_cast<size_t>(tok) * H + static_cast<size_t>(col)];
                    if (got != exp) {
                        std::fprintf(stderr,
                            "[FAIL] rank=%d M=%d w0=%u tok=%d col=%d got=0x%04x exp=0x%04x\n",
                            r, M, w0_cols, tok, col, got, exp);
                        std::exit(1);
                    }
                }
            }
        });
    }
    for (int r = 0; r < 4; ++r) threads[r].join();
}

void test_wire_2wave_protocol() {
    std::mt19937 rng(170001u);

    // A. Direct-MR mode with exact 24 KiB dual-rail threshold (tests mixed dual/single rail in Asymmetric 4096+1024 at M=6!)
    {
        FourRankHarness h;
        CHECK(h.init(/*direct_mr=*/true, /*rx_bytes=*/512u * 1024u, /*rsbal_min_bytes=*/24576u),
              "Direct-MR harness init");
        uint64_t seq = h.allocs[0].control_host()->initial_seq;
        // 1. Symmetric 2560+2560 across M = 9, 12, 16, 24, 32 (in-order & out-of-order)
        for (int M : {9, 12, 16, 24, 32}) {
            run_wire_2wave_step(h, ++seq, M, 2560u, /*out_of_order=*/(M == 12 || M == 24), rng);
        }
        // 2. Asymmetric 4096+1024 across M = 6, 7, 8 (Wave 0 R1 = 24..32 KiB dual-rail, Wave 1 R1 = 6..8 KiB single-rail!)
        const uint64_t rail1_before = h.mr_fabric.rail_writes(1);
        for (int M : {6, 7, 8}) {
            run_wire_2wave_step(h, ++seq, M, 4096u, /*out_of_order=*/(M == 7), rng);
        }
        CHECK(h.mr_fabric.rail_writes(1) > rail1_before, "Asymmetric Wave 0 exercised dual-rail 1");
        // 3. Rotating 3-slot multi-step replay (12 back-to-back steps wrapping 4x around 3 slots!)
        for (int step = 0; step < 12; ++step) {
            const int M = (step % 3 == 0) ? 16 : ((step % 3 == 1) ? 6 : 32);
            const uint32_t w0 = (M <= 8) ? 4096u : 2560u;
            run_wire_2wave_step(h, ++seq, M, w0, /*out_of_order=*/(step & 1) != 0, rng);
        }
    }

    // A2. Striped 3840+1280, every row count, both arrival orders, one and two rails in the tail
    //     (20 KiB at 4 rows, 25..40 KiB above), mixed with the other two splits on the same slots.
    {
        FourRankHarness h;
        CHECK(h.init(/*direct_mr=*/true, /*rx_bytes=*/512u * 1024u, /*rsbal_min_bytes=*/24576u),
              "striped harness init");
        uint64_t seq = h.allocs[0].control_host()->initial_seq;
        for (int round = 0; round < 6; ++round) {
            for (int M = 4; M <= 8; ++M) {
                run_wire_2wave_step(h, ++seq, M, 3840u, /*out_of_order=*/(round & 1) != 0, rng);
            }
            run_wire_2wave_step(h, ++seq, 16, 2560u, /*out_of_order=*/false, rng);
            run_wire_2wave_step(h, ++seq, 8, 4096u, /*out_of_order=*/true, rng);
        }
    }

    // B. Legacy fallback transport mode (non-Direct-MR path inside run_wormhole_2wave_rsag)
    {
        FourRankHarness h;
        CHECK(h.init(/*direct_mr=*/false, /*rx_bytes=*/512u * 1024u, /*rsbal_min_bytes=*/24576u),
              "Legacy harness init");
        uint64_t seq = h.allocs[0].control_host()->initial_seq;
        run_wire_2wave_step(h, ++seq, 12, 2560u, /*out_of_order=*/true, rng);
        run_wire_2wave_step(h, ++seq, 6, 4096u, /*out_of_order=*/false, rng);
        run_wire_2wave_step(h, ++seq, 24, 2560u, /*out_of_order=*/false, rng);
        for (int M = 4; M <= 8; ++M) run_wire_2wave_step(h, ++seq, M, 3840u, /*out_of_order=*/false, rng);
    }
}

} // namespace

int main() {
    test_env_and_geometry();
    test_stripe_task_order();
    test_caps_and_startup_agreement();
    test_wire_2wave_protocol();
    std::printf(
        "[PASS] test_p17d_direct_mr_lpt_host "
        "(env/geometry, 2560+2560 & 4096+1024 bijectivity, 4-wave/protocol invariance, "
        "caps/startup agreement, 4-rank Direct-MR & legacy 2-wave Wormhole 0-ULP wire + OOO + 12-step ring wrap)\n");
    return 0;
}
