#pragma once
// ============================================================================
// include/ds41_vision_dp.hpp: data-parallel Vision (DS41_VISION_DP=1). Every
// rank encodes whole images with its own full copy of the ViT weights.
//
// Zero-CUDA header (host-testable on macOS and Linux). Works for 2, 3 and 4
// ranks: unlike tensor parallelism (ds41_vision_tp.hpp) nothing has to divide
// by the rank count, and the ranks exchange nothing while they encode.
//
//   rank 0 -> all      CMD_VISION_ENCODE_DP: one WireVisionEncodeHeader per image
//   rank 0 -> rank r   BF16 patches of the images of rank r only, in batch order
//   rank r -> rank 0   per image: WireVisionEncodeAck, then the BF16 span
//
// A worker reads all its patches before it sends anything, and rank 0 sends all
// patches before it reads anything, so the two sides never wait for each other.
// All messages use the TCP control sockets. From there on the features take the
// normal path: rank 0 broadcasts them with the prefill chunks.
//
// The features are those of the rank-0 encoder: same kernels, same weights, and
// the BF16 patches the rank-0 encoder makes from FP32 as its first step.
// ============================================================================

#include "ds41_vision_inject.hpp"
#include "ds41_vision_tp.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace ds41::vision_dp {

using vision_tp::WireVisionEncodeAck;
using vision_tp::WireVisionEncodeHeader;

inline constexpr uint32_t kMinImages = 2u; // one image has nothing to share: rank 0 encodes it

// DS41_VISION_DP:
//   unset / "" / "auto" -> Auto (idle-cluster multi-image DP on replicated W=2, switched W=4, and
//                          wired-fabric-verified switchless ring4 packs in RAM when all ranks agree
//                          on layout & worker headroom; keeps DS41_VISION_ASYNC active for busy
//                          clusters; W=3 and unverified/Wi-Fi ring4 stay opt-in via "1")
//   "1"                 -> On   (always-on DP on W=2..4, including W=3 and switchless ring4;
//                          suppresses auto DS41_VISION_ASYNC)
//   "0" or anything else -> Off (explicitly disabled)
enum class Setting : uint8_t { Auto, Off, On };

// Minimum post-runtime free RAM headroom above `min_free_ram_mib` required on a worker rank to
// reserve the 211.30 MiB Vision DP encoder workspace (+ transient pixel staging + margin) in `auto` mode.
inline constexpr size_t kAutoWorkerHeadroomMib = 512u;

// Automatic idle Vision DP runs on W=2 and W=4 clusters (switched W=4, or switchless ring4 when
// all four ranks verify that DS41_PEERS TCP control traffic stays on wired RDMA interfaces).
// W=3 (ring3) routes DP patches/features over the management LAN/Wi-Fi control channel, so W=3
// remains explicit opt-in (`DS41_VISION_DP=1`).
inline constexpr bool auto_world_supported(uint32_t world_size) noexcept {
    return world_size == 2u || world_size == 4u;
}

// Per-rank headroom check for `DS41_VISION_DP=auto`: rank 0 already reserves the 211.30 MiB vision
// workspace whenever Vision is enabled, so only worker ranks incur additional workspace memory.
inline constexpr bool auto_headroom_ok(uint32_t rank, bool avail_known,
                                       size_t avail_mib, size_t min_free_mib) noexcept {
    if (rank == 0u) return true;
    return avail_known && avail_mib >= min_free_mib + kAutoWorkerHeadroomMib;
}

// Per-rank capability predicate exchanged across all ranks via `agree_on_smallest` BEFORE worker
// workspace reservation. If ANY rank returns false (e.g. rank 0 passed `--vision-pack`, a worker
// is short on free RAM, W=3, switchless ring4 without verified wired DS41_PEERS routes, on-demand
// vision weights, or TP4 vision), all ranks agree on 0 and `Setting::Auto` resolves cleanly to
// `Mode::Off` everywhere with matching startup digests.
inline constexpr bool auto_rank_eligible(bool vision_enabled, bool vision_tp_active,
                                         bool weights_on_demand, bool pack_replicated,
                                         bool explicit_external_pack, bool headroom_ok,
                                         uint32_t world_size,
                                         bool switchless_ring4,
                                         bool ring4_wired_fabric = false) noexcept {
    return vision_enabled && !vision_tp_active && !weights_on_demand &&
           pack_replicated && !explicit_external_pack && headroom_ok &&
           (!switchless_ring4 || ring4_wired_fabric) &&
           auto_world_supported(world_size);
}

inline Setting setting_from_str(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0' || std::strcmp(val, "auto") == 0) return Setting::Auto;
    return std::strcmp(val, "1") == 0 ? Setting::On : Setting::Off;
}
inline Setting env_setting() noexcept { return setting_from_str(std::getenv("DS41_VISION_DP")); }

// Strict "1" parser preserved for explicit opt-in checks and legacy callers.
inline bool enabled_from_str(const char* val) noexcept { return val != nullptr && std::strcmp(val, "1") == 0; }
inline bool env_enabled() noexcept { return enabled_from_str(std::getenv("DS41_VISION_DP")); }

// Startup-agreed data-parallel vision mode across all ranks.
enum class Mode : uint8_t {
    Off      = 0, // Vision DP disabled
    AutoIdle = 1, // Ready on all ranks; rank 0 uses DP when >= kMinImages uncached images & 0 active streams
    AlwaysOn = 2, // Explicit DS41_VISION_DP=1; DP always used for >= kMinImages uncached images
};

inline constexpr bool mode_active(Mode mode) noexcept { return mode != Mode::Off; }
inline constexpr bool mode_suppresses_async(Mode mode) noexcept { return mode == Mode::AlwaysOn; }

// Active with 2 to 4 ranks. TP vision holds a slice of the weights, so the two exclude each other. Ranks that load
// the weights on demand ignore the request: a worker short of memory could only end the whole exchange, while
// rank 0 checks its memory first and refuses just the one request.
inline constexpr bool effective(bool env_requested, bool vision_tp_active, bool weights_on_demand, uint32_t world_size) noexcept {
    return env_requested && !vision_tp_active && !weights_on_demand && world_size >= 2u &&
           world_size <= static_cast<uint32_t>(ds41::kWorldSize);
}
// Auto mode requires all ranks to agree via `auto_rank_eligible` (replicated in-pack resident
// weights, no rank-0-only external `--vision-pack`, sufficient worker headroom, W in {2, 4},
// and on switchless ring4 verified wired-fabric DS41_PEERS routes on all four ranks).
inline constexpr Mode effective_mode(Setting s, bool vision_tp_active, bool weights_on_demand,
                                     bool auto_cluster_agreed, uint32_t world_size) noexcept {
    if (vision_tp_active || weights_on_demand ||
        world_size < 2u || world_size > static_cast<uint32_t>(ds41::kWorldSize)) {
        return Mode::Off;
    }
    if (s == Setting::On) return Mode::AlwaysOn;
    if (s == Setting::Auto && auto_cluster_agreed && auto_world_supported(world_size)) {
        return Mode::AutoIdle;
    }
    return Mode::Off;
}
inline constexpr bool conflicts_with_tp(bool env_requested, bool vision_tp_active) noexcept {
    return env_requested && vision_tp_active;
}
inline constexpr bool conflicts_with_tp(Setting s, bool vision_tp_active) noexcept {
    return s == Setting::On && vision_tp_active;
}

// Which rank encodes image k of a batch. Images that are cached or skipped are not part of the batch.
struct Plan {
    uint32_t world = 1u;
    uint32_t count = 0u;
    constexpr bool active() const noexcept { return world >= 2u && count >= kMinImages; }
    constexpr uint32_t owner(uint32_t k) const noexcept { return active() ? k % world : 0u; }
    constexpr uint32_t images_of(uint32_t rank) const noexcept {
        if (!active()) return rank == 0u ? count : 0u;
        return rank < world ? (count + world - 1u - rank) / world : 0u;
    }
    // Every worker sends at least one report, which proves that it consumed all earlier commands.
    constexpr bool all_workers_report() const noexcept { return active() && count >= world; }
};

inline constexpr size_t patch_elems(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return static_cast<size_t>(n_vit_h) * n_vit_w * vision::kVisionPatchDim;
}
inline constexpr size_t span_bytes(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return static_cast<size_t>(vision::num_image_tokens(
               vision::ceil_div_u32(n_vit_h, vision::kVisionDownsampleRatio),
               vision::ceil_div_u32(n_vit_w, vision::kVisionDownsampleRatio))) *
           vision::kVisionTextHidden * sizeof(uint16_t);
}

// A worker keeps the BF16 patches and the span of one image side by side in the patch stage of the encoder.
// The FP32 stage that every single-rank encoder reserves at startup holds both for any image.
inline constexpr size_t span_offset_in_stage(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return vision_tp::align256_sz(patch_elems(n_vit_h, n_vit_w) * sizeof(uint16_t));
}
inline constexpr size_t stage_bytes(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return span_offset_in_stage(n_vit_h, n_vit_w) + span_bytes(n_vit_h, n_vit_w);
}

inline WireVisionEncodeHeader make_header(uint32_t n_vit_h, uint32_t n_vit_w, uint32_t encode_seq) noexcept {
    WireVisionEncodeHeader h{};
    h.encode_seq  = encode_seq;
    h.n_vit_h     = n_vit_h;
    h.n_vit_w     = n_vit_w;
    h.patch_bytes = static_cast<uint32_t>(patch_elems(n_vit_h, n_vit_w) * sizeof(uint16_t));
    return h;
}

inline constexpr bool valid_batch_size(size_t count) noexcept {
    return count >= kMinImages && count <= vision::kVisionMaxNewImages;
}

inline constexpr bool dp_batch_fits_wire_limits(size_t count, uint64_t tokens) noexcept {
    return valid_batch_size(count) && tokens <= vision::kVisionMaxTokensPerReq;
}

// Per-request Vision DP dispatch policy on rank 0:
//   - AlwaysOn: use DP whenever >= kMinImages uncached images fit wire limits.
//   - AutoIdle: use DP only when the cluster has 0 active streams (so busy clusters stay on sliced DS41_VISION_ASYNC).
//   - Off:      never use DP.
inline constexpr bool should_use_dp_for_request(Mode mode, uint32_t world_size,
                                                size_t uncached_images, uint64_t uncached_tokens,
                                                size_t active_requests) noexcept {
    if (world_size < 2u || world_size > static_cast<uint32_t>(ds41::kWorldSize)) return false;
    if (!dp_batch_fits_wire_limits(uncached_images, uncached_tokens)) return false;
    if (mode == Mode::AlwaysOn) return true;
    if (mode == Mode::AutoIdle) return active_requests == 0u;
    return false;
}

// Checked by rank 0 before it sends and by every worker before it allocates. The limits are those of one request.
inline bool validate_batch(const WireVisionEncodeHeader* batch, size_t count, std::string* err_out = nullptr) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (!batch || !valid_batch_size(count)) return fail("invalid image count in CMD_VISION_ENCODE_DP");
    uint64_t tokens = 0ULL;
    for (size_t k = 0u; k < count; ++k) {
        if (!vision_tp::validate_wire_vision_encode_header(batch[k], err_out)) return false;
        if (batch[k].flags != vision_tp::kVisionEncodeFlagNone) return fail("flags are not used in CMD_VISION_ENCODE_DP");
        for (size_t j = 0u; j < k; ++j) {
            if (batch[j].encode_seq == batch[k].encode_seq) return fail("repeated encode_seq in CMD_VISION_ENCODE_DP");
        }
        tokens += span_bytes(batch[k].n_vit_h, batch[k].n_vit_w) / (vision::kVisionTextHidden * sizeof(uint16_t));
    }
    if (tokens > vision::kVisionMaxTokensPerReq) return fail("too many image tokens in CMD_VISION_ENCODE_DP");
    return true;
}

// Rank 0: sends each worker the patches of its own images. `patches(k)` returns the BF16 patches of image k,
// valid until the next call. `send(rank, data, bytes)` returns false on timeout or disconnect.
template <typename PatchesFn, typename SendFn>
bool scatter_patches(uint32_t world, const std::vector<WireVisionEncodeHeader>& batch, PatchesFn&& patches, SendFn&& send) {
    const Plan plan{world, static_cast<uint32_t>(batch.size())};
    for (uint32_t r = 1u; r < world; ++r) {
        for (uint32_t k = 0u; k < plan.count; ++k) {
            if (plan.owner(k) != r) continue;
            const void* data = patches(k);
            if (!data || !send(r, data, static_cast<size_t>(batch[k].patch_bytes))) return false;
        }
    }
    return true;
}

// Worker: reads the patches of its own images back to back into `out`. `read(data, bytes)` as `send` above.
template <typename ReadFn>
bool read_own_patches(uint32_t rank, uint32_t world, const std::vector<WireVisionEncodeHeader>& batch,
                      std::vector<uint16_t>& out, ReadFn&& read) {
    const Plan plan{world, static_cast<uint32_t>(batch.size())};
    size_t bytes = 0u;
    for (uint32_t k = 0u; k < plan.count; ++k) {
        if (plan.owner(k) == rank) bytes += batch[k].patch_bytes;
    }
    out.resize(bytes / sizeof(uint16_t));
    return bytes == 0u || read(out.data(), bytes);
}

// Worker: one report per image. A failed image has no span, and the caller must abort the mesh after it.
template <typename SendFn>
bool send_report(const WireVisionEncodeHeader& h, uint32_t rank, const void* span, SendFn&& send) {
    const WireVisionEncodeAck ack = vision_tp::make_wire_vision_encode_ack(h, rank, span != nullptr);
    return send(&ack, sizeof(ack)) && (!span || send(span, span_bytes(h.n_vit_h, h.n_vit_w)));
}

// Rank 0: receives the report for one image into `span`. After a failure more reports may still be on the wire,
// so the caller must abort the mesh.
template <typename RecvFn>
bool recv_report(const WireVisionEncodeHeader& h, uint32_t owner, void* span, RecvFn&& recv, std::string* err_out = nullptr) {
    WireVisionEncodeAck ack{};
    if (!recv(&ack, sizeof(ack))) {
        if (err_out) *err_out = "rank " + std::to_string(owner) + ": no report (timeout or disconnect)";
        return false;
    }
    if (!vision_tp::validate_wire_vision_encode_ack(ack, owner, h.encode_seq, h.n_vit_h, h.n_vit_w, err_out)) return false;
    if (!recv(span, span_bytes(h.n_vit_h, h.n_vit_w))) {
        if (err_out) *err_out = "rank " + std::to_string(owner) + ": incomplete image features";
        return false;
    }
    return true;
}

// Startup agreement: unchanged while off, so four-node deployments keep their digest. The tag digit distinguishes
// AlwaysOn ('1', legacy DS41_VISION_DP=1) from AutoIdle ('2', automatic idle-cluster DP).
inline uint64_t fold_startup_agreement(uint64_t digest, Mode mode, uint32_t world_size) noexcept {
    if (mode == Mode::Off) return digest;
    const uint8_t rev = (mode == Mode::AutoIdle) ? uint8_t('2') : uint8_t('1');
    for (const uint8_t b : {uint8_t('V'), uint8_t('D'), uint8_t('P'), rev, static_cast<uint8_t>(world_size)}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}
inline uint64_t fold_startup_agreement(uint64_t digest, bool active, uint32_t world_size) noexcept {
    return fold_startup_agreement(digest, active ? Mode::AlwaysOn : Mode::Off, world_size);
}

// ============================================================================
// Fail-closed Ring4 wired-fabric route & NIC verification
//
// On a switchless four-node ring (`ring4`), `DS41_PEERS` TCP control sockets
// carry Vision DP patches and features between rank 0 and workers 1..3. These
// helpers verify (fail-closed) that every control socket and every 2-hop relay
// across the ring stays strictly on active wired RDMA-backed Ethernet NICs
// (>= 25 Gb/s ConnectX-7, no Wi-Fi, no Tailscale/tun, no 1G/10G RJ-45, no
// external management router). All pure-C++ sysfs/agreement logic is host-
// testable on both macOS and Linux; non-Linux runtimes fail closed cleanly.
// ============================================================================
namespace ring4_fabric {

inline constexpr long   kMinWiredFabricSpeedMbps = 25000L; // >= 25 Gb/s (ConnectX-7 QSFP is 100G/200G)
inline constexpr size_t kMaxRing4RelayHops       = 6u;     // up to 3 sockets x 2 ECMP nexthops per rank
inline constexpr size_t kMaxRing4LocalIps        = 16u;    // local verified wired RDMA IPs advertised per rank

struct FabricIp {
    uint8_t family = 0u; // 4 = IPv4, 6 = IPv6, 0 = empty/invalid
    uint8_t pad[3]{};
    uint8_t bytes[16]{}; // IPv4 in bytes[0..3] (network byte order), IPv6 in bytes[0..15]

    bool valid() const noexcept { return family == 4u || family == 6u; }
    bool operator==(const FabricIp& o) const noexcept {
        return family == o.family && std::memcmp(bytes, o.bytes, sizeof(bytes)) == 0;
    }
    bool operator!=(const FabricIp& o) const noexcept { return !(*this == o); }
};

struct FabricRelayHop {
    FabricIp gateway{};
    FabricIp dst{};
};

struct Ring4FabricRankMsg {
    uint8_t        local_ok      = 0u;
    uint8_t        num_hops      = 0u;
    uint8_t        num_wired_ips = 0u;
    uint8_t        pad           = 0u;
    FabricRelayHop hops[kMaxRing4RelayHops]{};
    FabricIp       wired_ips[kMaxRing4LocalIps]{};
};
static_assert(std::is_trivially_copyable<Ring4FabricRankMsg>::value,
              "Ring4FabricRankMsg must be trivially copyable for wire allgather");
static_assert(sizeof(Ring4FabricRankMsg) ==
                  4u + kMaxRing4RelayHops * sizeof(FabricRelayHop) + kMaxRing4LocalIps * sizeof(FabricIp),
              "Ring4FabricRankMsg must have stable packed layout");

inline bool is_link_local_fabric_ip(const FabricIp& ip) noexcept {
    if (ip.family == 4u) return ip.bytes[0] == 169u && ip.bytes[1] == 254u;
    if (ip.family == 6u) return ip.bytes[0] == 0xFEu && (ip.bytes[1] & 0xC0u) == 0x80u;
    return false;
}

inline bool is_routable_fabric_ip(const FabricIp& ip) noexcept {
    if (ip.family == 4u) {
        const uint8_t b0 = ip.bytes[0];
        if (b0 == 0u || b0 == 127u) return false;             // 0.0.0.0/8, 127.0.0.0/8 loopback
        if ((b0 & 0xF0u) == 0xE0u) return false;              // 224.0.0.0/4 multicast
        if (b0 == 255u && ip.bytes[1] == 255u && ip.bytes[2] == 255u && ip.bytes[3] == 255u) return false;
        return true;
    }
    if (ip.family == 6u) {
        bool all_zero = true;
        for (int i = 0; i < 16; ++i) {
            if (ip.bytes[i] != 0u) { all_zero = false; break; }
        }
        if (all_zero) return false; // ::
        bool is_loopback = true;
        for (int i = 0; i < 15; ++i) {
            if (ip.bytes[i] != 0u) { is_loopback = false; break; }
        }
        if (is_loopback && ip.bytes[15] == 1u) return false; // ::1
        if (ip.bytes[0] == 0xFFu) return false;              // ff00::/8 multicast
        return true;
    }
    return false;
}

// Extract normalized FabricIp from sockaddr (unwrapping IPv4-mapped IPv6 ::ffff:a.b.c.d to IPv4).
inline bool fabric_ip_from_sockaddr(const struct sockaddr* sa, FabricIp& out) noexcept {
    out = FabricIp{};
    if (!sa) return false;
    if (sa->sa_family == AF_INET) {
        const auto* sin = reinterpret_cast<const struct sockaddr_in*>(sa);
        out.family = 4u;
        std::memcpy(out.bytes, &sin->sin_addr, 4u);
        return true;
    }
    if (sa->sa_family == AF_INET6) {
        const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(sa);
        const auto* b = reinterpret_cast<const uint8_t*>(&sin6->sin6_addr);
        bool v4_mapped = true;
        for (int i = 0; i < 10; ++i) {
            if (b[i] != 0u) { v4_mapped = false; break; }
        }
        if (v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu) {
            out.family = 4u;
            std::memcpy(out.bytes, b + 12, 4u);
            return true;
        }
        out.family = 6u;
        std::memcpy(out.bytes, b, 16u);
        return true;
    }
    return false;
}

namespace detail {

inline bool is_valid_ifname(const std::string& name) noexcept {
    if (name.empty() || name.size() > 64u || name == "." || name == "..") return false;
    for (char c : name) {
        if (c == '/' || c == '\0') return false;
    }
    return true;
}

inline bool read_trimmed_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    if (!std::getline(ifs, line)) return false;
    size_t lo = 0u;
    while (lo < line.size() && std::isspace(static_cast<unsigned char>(line[lo]))) ++lo;
    size_t hi = line.size();
    while (hi > lo && std::isspace(static_cast<unsigned char>(line[hi - 1u]))) --hi;
    out = line.substr(lo, hi - lo);
    return !out.empty();
}

inline bool path_exists(const std::string& path) noexcept {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

inline bool dir_has_non_dot_entry(const std::string& dir_path) noexcept {
    DIR* d = ::opendir(dir_path.c_str());
    if (!d) return false;
    bool found = false;
    while (struct dirent* ent = ::readdir(d)) {
        if (std::strcmp(ent->d_name, ".") != 0 && std::strcmp(ent->d_name, "..") != 0) {
            found = true;
            break;
        }
    }
    ::closedir(d);
    return found;
}

inline bool parse_strict_long(const std::string& s, long& out) noexcept {
    if (s.empty()) return false;
    size_t idx = 0u;
    if (s[0] == '-' || s[0] == '+') idx = 1u;
    if (idx >= s.size()) return false;
    for (size_t i = idx; i < s.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    out = v;
    return true;
}

inline bool is_active_wired_ether_base(const std::string& sysfs_net_root, const std::string& ifname) {
    if (!is_valid_ifname(ifname)) return false;
    const std::string base = sysfs_net_root + "/" + ifname;
    std::string operstate, iftype;
    if (!read_trimmed_file(base + "/operstate", operstate) || operstate != "up") return false;
    if (!read_trimmed_file(base + "/type", iftype) || iftype != "1") return false; // ARPHRD_ETHER only
    if (path_exists(base + "/wireless") || path_exists(base + "/phy80211")) return false;
    return true;
}

} // namespace detail

// True iff `ifname` is an active physical RDMA-backed wired Ethernet NIC (>= 25 Gb/s, operstate up,
// ARPHRD_ETHER, non-wireless, non-empty `device/infiniband/`).
inline bool is_physical_rdma_netdev(const std::string& sysfs_net_root, const std::string& ifname) {
    if (!detail::is_active_wired_ether_base(sysfs_net_root, ifname)) return false;
    const std::string base = sysfs_net_root + "/" + ifname;
    if (!detail::dir_has_non_dot_entry(base + "/device/infiniband")) return false;
    std::string speed_str;
    long speed_mbps = 0L;
    if (!detail::read_trimmed_file(base + "/speed", speed_str) ||
        !detail::parse_strict_long(speed_str, speed_mbps) ||
        speed_mbps < kMinWiredFabricSpeedMbps) {
        return false;
    }
    return true;
}

// True iff `ifname` is either an active physical RDMA-backed wired NIC or a depth-1 VLAN/bond upper
// interface (`operstate=up`, `type=1`, non-wireless) whose every `lower_*` member is a verified
// physical RDMA-backed wired NIC. Fails closed on Wi-Fi, Tailscale, loopback, bridges with non-RDMA
// slaves, 1G/10G RJ-45 management NICs, or unreadable sysfs.
inline bool is_wired_rdma_netdev(const std::string& sysfs_net_root, const std::string& ifname) {
    if (!detail::is_active_wired_ether_base(sysfs_net_root, ifname)) return false;
    if (is_physical_rdma_netdev(sysfs_net_root, ifname)) return true;

    const std::string base = sysfs_net_root + "/" + ifname;
    DIR* d = ::opendir(base.c_str());
    if (!d) return false;
    size_t lower_count = 0u;
    bool all_lowers_ok = true;
    while (struct dirent* ent = ::readdir(d)) {
        if (std::strncmp(ent->d_name, "lower_", 6u) == 0) {
            const std::string lower_name(ent->d_name + 6u);
            ++lower_count;
            if (!is_physical_rdma_netdev(sysfs_net_root, lower_name)) {
                all_lowers_ok = false;
                break;
            }
        }
    }
    ::closedir(d);
    return lower_count > 0u && all_lowers_ok;
}

inline constexpr uint32_t hop_bit_index(int src_rank, size_t hop_idx) noexcept {
    return static_cast<uint32_t>(src_rank) * static_cast<uint32_t>(kMaxRing4RelayHops) +
           static_cast<uint32_t>(hop_idx);
}

// Find the unique rank in [0, world_size) that advertised `ip` as a verified local wired RDMA IP.
// Returns -1 if `ip` is not owned by any rank (e.g. lo VIP, Wi-Fi, external router) or ambiguous.
inline int find_unique_wired_ip_owner(
    const Ring4FabricRankMsg* all_msgs,
    int world_size,
    const FabricIp& ip
) noexcept {
    if (!all_msgs || world_size <= 0 || !is_routable_fabric_ip(ip)) return -1;
    int owner = -1;
    for (int r = 0; r < world_size; ++r) {
        if (all_msgs[r].local_ok != 1u || all_msgs[r].num_wired_ips > kMaxRing4LocalIps) continue;
        for (size_t i = 0u; i < all_msgs[r].num_wired_ips; ++i) {
            if (all_msgs[r].wired_ips[i] == ip) {
                if (owner >= 0 && owner != r) return -1; // duplicate IP across ranks -> fail closed
                owner = r;
                break;
            }
        }
    }
    return owner;
}

// Pure-C++ relay verification supporting both flat subnets and per-cable `/30` ring4 subnets:
//   - Case 1 (same-node local delivery across two wired RDMA ports on `self_rank`, e.g.
//     rank 3 -> rank 0 via rank0_port30 to rank0_port01): accepted iff `self_rank` owns BOTH
//     `hop.gateway` and `hop.dst` on verified wired RDMA NICs (`dst_rank == self_rank`).
//   - Case 2 (2-hop ring relay `self_rank -> dst_rank`, e.g. rank 2 -> rank 3 -> rank 0):
//     accepted iff `self_rank` owns `hop.gateway` on a wired RDMA NIC, `dst_rank` owns `hop.dst`
//     on a wired RDMA NIC, and `relay_route_to_rank_ok(hop.dst, dst_rank)` confirms every nexthop
//     exits a wired RDMA NIC directly to `dst_rank` (either on-link or via another verified wired
//     RDMA port of `dst_rank` itself; 3rd-hop bounces, loops, and external routers fail closed).
template <typename OwnWiredIpFn, typename RelayRouteToRankFn>
uint32_t verify_ring4_relay_hops_with(
    int self_rank,
    const Ring4FabricRankMsg* all_msgs,
    int world_size,
    OwnWiredIpFn&& owns_wired_ip,
    RelayRouteToRankFn&& relay_route_to_rank_ok
) {
    if (!all_msgs || world_size != 4 || self_rank < 0 || self_rank >= world_size) return 0u;
    uint32_t verified_mask = 0u;
    for (int r = 0; r < world_size; ++r) {
        if (r == self_rank) continue;
        const size_t n = std::min<size_t>(all_msgs[r].num_hops, kMaxRing4RelayHops);
        for (size_t j = 0u; j < n; ++j) {
            const FabricRelayHop& hop = all_msgs[r].hops[j];
            if (!is_routable_fabric_ip(hop.gateway) || !is_routable_fabric_ip(hop.dst)) continue;
            const int dst_rank = find_unique_wired_ip_owner(all_msgs, world_size, hop.dst);
            if (dst_rank < 0) continue; // destination is not a verified wired RDMA IP of any rank
            if (!owns_wired_ip(hop.gateway)) continue;
            if (dst_rank == self_rank) {
                // Case 1: local delivery between two verified wired RDMA ports on the destination rank.
                if (owns_wired_ip(hop.dst)) {
                    verified_mask |= (1u << hop_bit_index(r, j));
                }
            } else {
                // Case 2: relay rank delivers across one wired RDMA cable directly into `dst_rank`.
                if (relay_route_to_rank_ok(hop.dst, dst_rank)) {
                    verified_mask |= (1u << hop_bit_index(r, j));
                }
            }
        }
    }
    return verified_mask;
}

// Pure-C++ 4-rank consensus evaluator: returns true ONLY if all 4 ranks reported `local_ok == 1`
// AND every reported multi-hop gateway across all 4 ranks was claimed & verified by one of the
// other 3 ranks on wired RDMA interfaces (external management routers & lo VIPs fail closed).
inline bool evaluate_ring4_fabric_agreement(
    const Ring4FabricRankMsg* all_msgs,
    const uint32_t* all_hop_masks,
    int world_size
) noexcept {
    if (!all_msgs || !all_hop_masks || world_size != 4) return false;
    uint32_t combined = 0u;
    for (int r = 0; r < world_size; ++r) {
        if (all_msgs[r].local_ok != 1u ||
            all_msgs[r].num_hops > kMaxRing4RelayHops ||
            all_msgs[r].num_wired_ips > kMaxRing4LocalIps) {
            return false;
        }
        combined |= all_hop_masks[r];
    }
    for (int r = 0; r < world_size; ++r) {
        for (size_t j = 0u; j < all_msgs[r].num_hops; ++j) {
            const uint32_t bit = 1u << hop_bit_index(r, j);
            if ((combined & bit) == 0u) return false;
        }
    }
    return true;
}

// Portable Linux NETLINK_ROUTE RTM_NEWROUTE wire parser (host-testable on macOS & Linux).
// Struct layouts and constants are verified at compile time against Linux UAPI headers on Linux.
struct RouteNexthop {
    int32_t  oif = 0;
    FabricIp gateway{};
};

enum class RouteParseStatus : uint8_t {
    NotFound = 0u, // No message matching `expected_seq` in this datagram (keep reading)
    Matched  = 1u, // Matching unicast RTM_NEWROUTE parsed cleanly into `out_hops`
    Error    = 2u, // NLMSG_ERROR, non-unicast, RTA_VIA/RTA_ENCAP, or malformed/truncated reply -> fail closed
};

namespace nl_wire {
struct NlMsgHdr {
    uint32_t nlmsg_len;
    uint16_t nlmsg_type;
    uint16_t nlmsg_flags;
    uint32_t nlmsg_seq;
    uint32_t nlmsg_pid;
};
struct RtMsg {
    uint8_t  rtm_family;
    uint8_t  rtm_dst_len;
    uint8_t  rtm_src_len;
    uint8_t  rtm_tos;
    uint8_t  rtm_table;
    uint8_t  rtm_protocol;
    uint8_t  rtm_scope;
    uint8_t  rtm_type;
    uint32_t rtm_flags;
};
struct RtAttr {
    uint16_t rta_len;
    uint16_t rta_type;
};
struct RtNexthop {
    uint16_t rtnh_len;
    uint8_t  rtnh_flags;
    uint8_t  rtnh_hops;
    int32_t  rtnh_ifindex;
};
inline constexpr uint16_t kNlMsgError   = 2u;
inline constexpr uint16_t kNlMsgDone    = 3u;
inline constexpr uint16_t kRtmNewRoute  = 24u;
inline constexpr uint8_t  kRtnUnicast   = 1u;
inline constexpr uint16_t kRtaOif       = 4u;
inline constexpr uint16_t kRtaGateway   = 5u;
inline constexpr uint16_t kRtaMultipath = 9u;
inline constexpr uint16_t kRtaVia       = 18u;
inline constexpr uint16_t kRtaNewDst    = 19u;
inline constexpr uint16_t kRtaEncapType = 21u;
inline constexpr uint16_t kRtaEncap     = 22u;
inline constexpr uint16_t kNlaTypeMask  = 0x3FFFu;
inline constexpr uint8_t  kLinuxAfInet  = 2u;
inline constexpr uint8_t  kLinuxAfInet6 = 10u;

inline constexpr size_t align4(size_t n) noexcept { return (n + 3u) & ~size_t(3u); }

#if defined(__linux__)
static_assert(sizeof(NlMsgHdr) == sizeof(struct nlmsghdr), "NlMsgHdr ABI match");
static_assert(sizeof(RtMsg) == sizeof(struct rtmsg), "RtMsg ABI match");
static_assert(sizeof(RtAttr) == sizeof(struct rtattr), "RtAttr ABI match");
static_assert(sizeof(RtNexthop) == sizeof(struct rtnexthop), "RtNexthop ABI match");
static_assert(kNlMsgError == NLMSG_ERROR && kNlMsgDone == NLMSG_DONE && kRtmNewRoute == RTM_NEWROUTE);
static_assert(kRtnUnicast == RTN_UNICAST);
static_assert(kRtaOif == RTA_OIF && kRtaGateway == RTA_GATEWAY && kRtaMultipath == RTA_MULTIPATH);
static_assert(kLinuxAfInet == AF_INET && kLinuxAfInet6 == AF_INET6);
// RTA_VIA, RTA_NEWDST, RTA_ENCAP_TYPE, and RTA_ENCAP are enum values in <linux/rtnetlink.h>
// (not preprocessor macros), so assert them unconditionally on Linux.
static_assert(kRtaVia == RTA_VIA);
static_assert(kRtaNewDst == RTA_NEWDST);
static_assert(kRtaEncapType == RTA_ENCAP_TYPE);
static_assert(kRtaEncap == RTA_ENCAP);
#endif // defined(__linux__)
} // namespace nl_wire

// Parse one NETLINK_ROUTE datagram looking for `RTM_NEWROUTE` with `nlmsg_seq == expected_seq`
// and address family `expected_family` (4 = IPv4, 6 = IPv6). Fails closed on `NLMSG_ERROR`,
// non-unicast routes, `RTA_VIA` (e.g. IPv6 nexthop on an IPv4 route), `RTA_ENCAP` / `RTA_NEWDST` /
// `RTA_ENCAP_TYPE` (both top-level and inside `RTA_MULTIPATH` nexthops), malformed payloads, or
// truncated/unaligned buffers (uses strictly bounds-checked offsets with zero unsigned underflow).
inline RouteParseStatus parse_rtm_newroute_reply(
    const void* buf,
    size_t nbytes,
    uint32_t expected_seq,
    uint8_t expected_family,
    std::vector<RouteNexthop>& out_hops
) {
    out_hops.clear();
    if (!buf || nbytes == 0u || (expected_family != 4u && expected_family != 6u)) {
        return RouteParseStatus::Error;
    }
    const auto* base = reinterpret_cast<const uint8_t*>(buf);
    const uint8_t want_af = (expected_family == 4u) ? nl_wire::kLinuxAfInet : nl_wire::kLinuxAfInet6;
    const size_t addr_len = (expected_family == 4u) ? 4u : 16u;

    size_t off = 0u;
    while (off < nbytes) {
        if (nbytes - off < sizeof(nl_wire::NlMsgHdr)) return RouteParseStatus::Error;
        nl_wire::NlMsgHdr nlh{};
        std::memcpy(&nlh, base + off, sizeof(nlh));
        if (nlh.nlmsg_len < sizeof(nl_wire::NlMsgHdr) || nlh.nlmsg_len > nbytes - off) {
            return RouteParseStatus::Error;
        }
        const size_t msg_end = off + nlh.nlmsg_len;
        const size_t msg_step = nl_wire::align4(nlh.nlmsg_len);

        if (nlh.nlmsg_seq == expected_seq) {
            if (nlh.nlmsg_type == nl_wire::kNlMsgError || nlh.nlmsg_type == nl_wire::kNlMsgDone) {
                return RouteParseStatus::Error;
            }
            if (nlh.nlmsg_type == nl_wire::kRtmNewRoute) {
                const size_t rtm_off = off + nl_wire::align4(sizeof(nl_wire::NlMsgHdr));
                if (rtm_off + sizeof(nl_wire::RtMsg) > msg_end) return RouteParseStatus::Error;
                nl_wire::RtMsg rtm{};
                std::memcpy(&rtm, base + rtm_off, sizeof(rtm));
                if (rtm.rtm_family != want_af || rtm.rtm_type != nl_wire::kRtnUnicast) {
                    return RouteParseStatus::Error;
                }

                int32_t single_oif = 0;
                FabricIp single_gw{};
                bool saw_multipath = false;
                size_t aoff = rtm_off + nl_wire::align4(sizeof(nl_wire::RtMsg));
                while (aoff < msg_end) {
                    if (msg_end - aoff < sizeof(nl_wire::RtAttr)) return RouteParseStatus::Error;
                    nl_wire::RtAttr rta{};
                    std::memcpy(&rta, base + aoff, sizeof(rta));
                    if (rta.rta_len < sizeof(nl_wire::RtAttr) || rta.rta_len > msg_end - aoff) {
                        return RouteParseStatus::Error;
                    }
                    const uint16_t atype = static_cast<uint16_t>(rta.rta_type & nl_wire::kNlaTypeMask);
                    const size_t payload_off = aoff + nl_wire::align4(sizeof(nl_wire::RtAttr));
                    const size_t payload_len = (rta.rta_len >= nl_wire::align4(sizeof(nl_wire::RtAttr)))
                        ? (rta.rta_len - nl_wire::align4(sizeof(nl_wire::RtAttr)))
                        : 0u;

                    if (atype == nl_wire::kRtaVia || atype == nl_wire::kRtaEncap ||
                        atype == nl_wire::kRtaNewDst || atype == nl_wire::kRtaEncapType) {
                        return RouteParseStatus::Error; // fail closed on cross-family/encap nexthops
                    }
                    if (atype == nl_wire::kRtaOif) {
                        if (payload_len != sizeof(int32_t)) return RouteParseStatus::Error;
                        std::memcpy(&single_oif, base + payload_off, sizeof(int32_t));
                    } else if (atype == nl_wire::kRtaGateway) {
                        if (payload_len != addr_len) return RouteParseStatus::Error;
                        single_gw.family = expected_family;
                        std::memcpy(single_gw.bytes, base + payload_off, addr_len);
                    } else if (atype == nl_wire::kRtaMultipath) {
                        saw_multipath = true;
                        const size_t mp_end = payload_off + payload_len;
                        size_t nh_off = payload_off;
                        while (nh_off < mp_end) {
                            if (mp_end - nh_off < sizeof(nl_wire::RtNexthop)) return RouteParseStatus::Error;
                            nl_wire::RtNexthop nh{};
                            std::memcpy(&nh, base + nh_off, sizeof(nh));
                            if (nh.rtnh_len < sizeof(nl_wire::RtNexthop) || nh.rtnh_len > mp_end - nh_off) {
                                return RouteParseStatus::Error;
                            }
                            if (nh.rtnh_ifindex <= 0) return RouteParseStatus::Error;
                            RouteNexthop rh{};
                            rh.oif = nh.rtnh_ifindex;
                            const size_t nh_end = nh_off + nh.rtnh_len;
                            size_t naoff = nh_off + nl_wire::align4(sizeof(nl_wire::RtNexthop));
                            while (naoff < nh_end) {
                                if (nh_end - naoff < sizeof(nl_wire::RtAttr)) return RouteParseStatus::Error;
                                nl_wire::RtAttr nrta{};
                                std::memcpy(&nrta, base + naoff, sizeof(nrta));
                                if (nrta.rta_len < sizeof(nl_wire::RtAttr) || nrta.rta_len > nh_end - naoff) {
                                    return RouteParseStatus::Error;
                                }
                                const uint16_t natype = static_cast<uint16_t>(nrta.rta_type & nl_wire::kNlaTypeMask);
                                const size_t np_off = naoff + nl_wire::align4(sizeof(nl_wire::RtAttr));
                                const size_t np_len = (nrta.rta_len >= nl_wire::align4(sizeof(nl_wire::RtAttr)))
                                    ? (nrta.rta_len - nl_wire::align4(sizeof(nl_wire::RtAttr)))
                                    : 0u;
                                if (natype == nl_wire::kRtaVia || natype == nl_wire::kRtaEncap ||
                                    natype == nl_wire::kRtaNewDst || natype == nl_wire::kRtaEncapType) {
                                    return RouteParseStatus::Error; // fail closed on nested VIA/ENCAP
                                }
                                if (natype == nl_wire::kRtaGateway) {
                                    if (np_len != addr_len) return RouteParseStatus::Error;
                                    rh.gateway.family = expected_family;
                                    std::memcpy(rh.gateway.bytes, base + np_off, addr_len);
                                }
                                const size_t nstep = nl_wire::align4(nrta.rta_len);
                                if (nstep == 0u || nstep > nh_end - naoff) {
                                    if (naoff + nrta.rta_len == nh_end) break;
                                    return RouteParseStatus::Error;
                                }
                                naoff += nstep;
                            }
                            out_hops.push_back(rh);
                            const size_t nh_step = nl_wire::align4(nh.rtnh_len);
                            if (nh_step == 0u || nh_step > mp_end - nh_off) {
                                if (nh_off + nh.rtnh_len == mp_end) break;
                                return RouteParseStatus::Error;
                            }
                            nh_off += nh_step;
                        }
                    }

                    const size_t astep = nl_wire::align4(rta.rta_len);
                    if (astep == 0u || astep > msg_end - aoff) {
                        if (aoff + rta.rta_len == msg_end) break;
                        return RouteParseStatus::Error;
                    }
                    aoff += astep;
                }

                if (!saw_multipath) {
                    if (single_oif <= 0) return RouteParseStatus::Error;
                    out_hops.push_back(RouteNexthop{single_oif, single_gw});
                }
                return out_hops.empty() ? RouteParseStatus::Error : RouteParseStatus::Matched;
            }
        }

        if (msg_step == 0u || msg_step > nbytes - off) {
            // Last message in datagram may omit trailing alignment padding safely without underflow.
            break;
        }
        off += msg_step;
    }
    return RouteParseStatus::NotFound;
}

#if defined(__linux__)

namespace linux_detail {

inline bool append_rta(struct nlmsghdr* nlh, size_t max_len, int rta_type, const void* data, size_t dlen) noexcept {
    const size_t rta_len = RTA_LENGTH(dlen);
    const size_t cur_len = NLMSG_ALIGN(nlh->nlmsg_len);
    if (cur_len + RTA_ALIGN(rta_len) > max_len) return false;
    auto* rta = reinterpret_cast<struct rtattr*>(reinterpret_cast<char*>(nlh) + cur_len);
    rta->rta_type = static_cast<unsigned short>(rta_type);
    rta->rta_len  = static_cast<unsigned short>(rta_len);
    if (dlen > 0u) std::memcpy(RTA_DATA(rta), data, dlen);
    nlh->nlmsg_len = static_cast<uint32_t>(cur_len + RTA_ALIGN(rta_len));
    return true;
}

inline bool query_kernel_route(
    const FabricIp& dst,
    const FabricIp* opt_src,
    std::vector<RouteNexthop>& out_hops
) {
    out_hops.clear();
#if !defined(RTM_F_LOOKUP_TABLE) || !defined(RTM_F_FIB_MATCH)
    // Fail closed if kernel headers lack RTM_F_FIB_MATCH (cannot inspect all ECMP nexthops).
    (void)dst;
    (void)opt_src;
    return false;
#else
    if (!is_routable_fabric_ip(dst)) return false;
    const int af = (dst.family == 4u) ? AF_INET : AF_INET6;
    const size_t addr_len = (dst.family == 4u) ? 4u : 16u;
    const uint8_t prefix_len = (dst.family == 4u) ? 32u : 128u;

    const int fd = ::socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
    if (fd < 0) return false;

    struct FdCloser {
        int fd;
        ~FdCloser() { if (fd >= 0) ::close(fd); }
    } closer{fd};

    struct timeval tv{};
    tv.tv_sec = 1;
    tv.tv_usec = 0;
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_nl local_nl{};
    local_nl.nl_family = AF_NETLINK;
    if (::bind(fd, reinterpret_cast<struct sockaddr*>(&local_nl), sizeof(local_nl)) != 0) {
        return false;
    }

    struct {
        struct nlmsghdr nlh;
        struct rtmsg    rtm;
        char            attrbuf[128];
    } req{};
    const uint32_t seq = 0x52344642u;
    req.nlh.nlmsg_len   = NLMSG_LENGTH(sizeof(struct rtmsg));
    req.nlh.nlmsg_type  = RTM_GETROUTE;
    req.nlh.nlmsg_flags = NLM_F_REQUEST;
    req.nlh.nlmsg_seq   = seq;
    req.rtm.rtm_family  = static_cast<unsigned char>(af);
    req.rtm.rtm_dst_len = prefix_len;
    // Request the full FIB entry (including all RTA_MULTIPATH ECMP nexthops) instead of a single hashed path.
    req.rtm.rtm_flags   = RTM_F_LOOKUP_TABLE | RTM_F_FIB_MATCH;
    if (!append_rta(&req.nlh, sizeof(req), RTA_DST, dst.bytes, addr_len)) return false;
    if (opt_src && opt_src->valid() && opt_src->family == dst.family) {
        req.rtm.rtm_src_len = prefix_len;
        if (!append_rta(&req.nlh, sizeof(req), RTA_SRC, opt_src->bytes, addr_len)) return false;
    }

    struct sockaddr_nl kernel_nl{};
    kernel_nl.nl_family = AF_NETLINK;
    if (::sendto(fd, &req, req.nlh.nlmsg_len, 0,
                 reinterpret_cast<struct sockaddr*>(&kernel_nl), sizeof(kernel_nl)) < 0) {
        return false;
    }

    alignas(4) char buf[8192];
    for (int attempt = 0; attempt < 8; ++attempt) {
        struct sockaddr_nl from_nl{};
        socklen_t from_len = sizeof(from_nl);
        const ssize_t n = ::recvfrom(fd, buf, sizeof(buf), 0,
                                     reinterpret_cast<struct sockaddr*>(&from_nl), &from_len);
        if (n <= 0) return false;
        if (from_nl.nl_pid != 0u) continue; // ignore non-kernel netlink messages
        const RouteParseStatus st = parse_rtm_newroute_reply(
            buf, static_cast<size_t>(n), seq, dst.family, out_hops);
        if (st == RouteParseStatus::Matched) return true;
        if (st == RouteParseStatus::Error) return false;
    }
    return false;
#endif
}

inline bool oif_is_wired_rdma(int32_t oif, const std::string& sysfs_net_root) {
    if (oif <= 0) return false;
    char ifname[IF_NAMESIZE]{};
    if (::if_indextoname(static_cast<unsigned int>(oif), ifname) == nullptr) return false;
    return is_wired_rdma_netdev(sysfs_net_root, ifname);
}

// True iff `ip` is assigned to >= 1 local interface and EVERY interface carrying `ip` is a verified
// wired RDMA-backed interface.
inline bool local_ip_is_on_wired_rdma(const FabricIp& ip, const std::string& sysfs_net_root) {
    if (!is_routable_fabric_ip(ip)) return false;
    struct ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) != 0 || !ifas) return false;
    size_t matches = 0u;
    bool all_ok = true;
    for (struct ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
        if (!it->ifa_addr || !it->ifa_name) continue;
        FabricIp cand{};
        if (!fabric_ip_from_sockaddr(it->ifa_addr, cand)) continue;
        if (cand == ip) {
            ++matches;
            if (!is_wired_rdma_netdev(sysfs_net_root, it->ifa_name)) {
                all_ok = false;
                break;
            }
        }
    }
    ::freeifaddrs(ifas);
    return matches > 0u && all_ok;
}

inline void append_unique_wired_ip(Ring4FabricRankMsg& msg, const FabricIp& ip) noexcept {
    if (!is_routable_fabric_ip(ip) || msg.num_wired_ips >= kMaxRing4LocalIps) return;
    for (size_t i = 0u; i < msg.num_wired_ips; ++i) {
        if (msg.wired_ips[i] == ip) return;
    }
    msg.wired_ips[msg.num_wired_ips++] = ip;
}

// Collect all local routable IPs owned exclusively by verified wired RDMA NICs on this rank,
// prioritizing non-link-local unicast addresses before link-local addresses so cable subnet IPs
// never get crowded out by link-local aliases.
inline void collect_local_wired_rdma_ips(Ring4FabricRankMsg& msg, const std::string& sysfs_net_root) {
    struct ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) != 0 || !ifas) return;
    std::vector<FabricIp> link_local;
    for (struct ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
        if (!it->ifa_addr || !it->ifa_name) continue;
        FabricIp cand{};
        if (!fabric_ip_from_sockaddr(it->ifa_addr, cand) || !is_routable_fabric_ip(cand)) continue;
        if (!local_ip_is_on_wired_rdma(cand, sysfs_net_root)) continue;
        if (is_link_local_fabric_ip(cand)) {
            link_local.push_back(cand);
        } else {
            append_unique_wired_ip(msg, cand);
        }
    }
    ::freeifaddrs(ifas);
    for (const auto& ll : link_local) {
        append_unique_wired_ip(msg, ll);
    }
}

} // namespace linux_detail

// Inspect every connected control socket on this rank: verify local IP ownership on a wired RDMA
// NIC, kernel outgoing route(s) via NETLINK_ROUTE RTM_GETROUTE on wired RDMA NIC(s), record
// gateway hops, and advertise local verified wired RDMA IPs for cross-rank verification.
inline Ring4FabricRankMsg probe_local_ring4_fabric(
    const int* fds,
    size_t n_fds,
    std::string* reason_out = nullptr,
    const std::string& sysfs_net_root = "/sys/class/net"
) {
    Ring4FabricRankMsg msg{};
    if (!fds || n_fds == 0u) {
        if (reason_out) *reason_out = "no control sockets";
        return msg;
    }
    for (size_t i = 0u; i < n_fds; ++i) {
        if (fds[i] < 0) {
            if (reason_out) *reason_out = "unconnected control socket";
            return msg;
        }
        struct sockaddr_storage lss{}, pss{};
        socklen_t llen = sizeof(lss), plen = sizeof(pss);
        if (::getsockname(fds[i], reinterpret_cast<struct sockaddr*>(&lss), &llen) != 0 ||
            ::getpeername(fds[i], reinterpret_cast<struct sockaddr*>(&pss), &plen) != 0) {
            if (reason_out) *reason_out = "getsockname/getpeername failed";
            return msg;
        }
        FabricIp local_ip{}, peer_ip{};
        if (!fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&lss), local_ip) ||
            !fabric_ip_from_sockaddr(reinterpret_cast<const struct sockaddr*>(&pss), peer_ip) ||
            !is_routable_fabric_ip(local_ip) || !is_routable_fabric_ip(peer_ip)) {
            if (reason_out) *reason_out = "non-routable or loopback control address";
            return msg;
        }
        if (!linux_detail::local_ip_is_on_wired_rdma(local_ip, sysfs_net_root)) {
            if (reason_out) *reason_out = "local control IP is not on an active >=25Gb/s RDMA NIC";
            return msg;
        }
        linux_detail::append_unique_wired_ip(msg, local_ip);
        std::vector<RouteNexthop> hops;
        if (!linux_detail::query_kernel_route(peer_ip, &local_ip, hops)) {
            if (reason_out) *reason_out = "kernel route lookup failed for peer";
            return msg;
        }
        for (const auto& nh : hops) {
            if (!linux_detail::oif_is_wired_rdma(nh.oif, sysfs_net_root)) {
                if (reason_out) *reason_out = "peer route exits via non-RDMA or slow/wireless NIC";
                return msg;
            }
            if (nh.gateway.valid() && nh.gateway != peer_ip) {
                if (!is_routable_fabric_ip(nh.gateway)) {
                    if (reason_out) *reason_out = "non-routable gateway on peer route";
                    return msg;
                }
                const FabricRelayHop rh{nh.gateway, peer_ip};
                bool dup = false;
                for (size_t k = 0u; k < msg.num_hops; ++k) {
                    if (msg.hops[k].gateway == rh.gateway && msg.hops[k].dst == rh.dst) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (msg.num_hops >= kMaxRing4RelayHops) {
                        if (reason_out) *reason_out = "too many relay gateway hops";
                        return msg;
                    }
                    msg.hops[msg.num_hops++] = rh;
                }
            }
        }
    }
    linux_detail::collect_local_wired_rdma_ips(msg, sysfs_net_root);
    msg.local_ok = 1u;
    return msg;
}

inline uint32_t verify_local_ring4_relay_hops(
    int self_rank,
    const Ring4FabricRankMsg* all_msgs,
    int world_size,
    const std::string& sysfs_net_root = "/sys/class/net"
) {
    return verify_ring4_relay_hops_with(
        self_rank, all_msgs, world_size,
        [&](const FabricIp& ip) {
            return linux_detail::local_ip_is_on_wired_rdma(ip, sysfs_net_root);
        },
        [&](const FabricIp& dst, int dst_rank) {
            std::vector<RouteNexthop> hops;
            if (!linux_detail::query_kernel_route(dst, nullptr, hops)) return false;
            for (const auto& nh : hops) {
                if (!linux_detail::oif_is_wired_rdma(nh.oif, sysfs_net_root)) return false;
                // Relay hop on a 4-node ring must deliver directly across one wired cable into
                // `dst_rank` (either on-link to `dst`, or via another verified wired RDMA port
                // owned by `dst_rank` itself on a per-cable `/30` ring; no 3rd-hop bounce).
                if (nh.gateway.valid() && nh.gateway != dst &&
                    find_unique_wired_ip_owner(all_msgs, world_size, nh.gateway) != dst_rank) {
                    return false;
                }
            }
            return !hops.empty();
        });
}

#else

inline Ring4FabricRankMsg probe_local_ring4_fabric(
    const int*,
    size_t,
    std::string* reason_out = nullptr,
    const std::string& = "/sys/class/net"
) {
    if (reason_out) *reason_out = "Linux route/RDMA probe unavailable on this platform";
    return Ring4FabricRankMsg{};
}

inline uint32_t verify_local_ring4_relay_hops(
    int,
    const Ring4FabricRankMsg*,
    int,
    const std::string& = "/sys/class/net"
) {
    return 0u;
}

#endif // defined(__linux__)

} // namespace ring4_fabric

} // namespace ds41::vision_dp
