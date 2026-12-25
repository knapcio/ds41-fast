// Pure-C++ parser for sparknet (dgx-spark-networking) node topology JSON maps.
// Used by ds41_sparknet_transport.cuh and host unit tests (no CUDA dependency).
#pragma once

#include "ds41_config.h"
#include "ds41_rdma.hpp"

#include <arpa/inet.h>
#include <array>
#include <dirent.h>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ds41 {
namespace sparknet_bridge {

static constexpr int kSparknetWorld = 4;
static constexpr int kSparknetMaxLocalHcas = 4;
static constexpr int kSparknetMaxStripes = 4;
static constexpr int kSparknetPortFunctions = 2;  // a QSFP port is two PCIe functions

struct SparknetRankConfig {
    int world = kSparknetWorld;
    int rank = 0;
    int ring4 = 1;  // 0 = direct/switched, 1 = ring4 host relay
    int n_hca = 0;
    int n_stripes = 2;
    int traffic_class = 0;
    std::array<std::string, kSparknetMaxLocalHcas> hca_names{};
    std::array<uint32_t, kSparknetMaxLocalHcas> gid_network{};
    std::array<int, kSparknetMaxLocalHcas> gid_prefix{};
    std::array<int, kSparknetWorld * kSparknetMaxStripes> route_hca{};
};

// Resolves effective RoCEv2 GRH traffic_class for sparknet:
// SPARKNET_ROCE_TRAFFIC_CLASS takes precedence if non-empty; otherwise falls back
// to DS41_RDMA_TRAFFIC_CLASS (both validated/clamped to [0..255], default 0).
inline int resolve_sparknet_traffic_class(
    const char* sparknet_env,
    const char* rdma_env,
    bool warn_on_invalid = true
) noexcept {
    if (sparknet_env != nullptr && sparknet_env[0] != '\0') {
        return static_cast<int>(ds41::comm::parse_rdma_traffic_class(
            sparknet_env, "SPARKNET_ROCE_TRAFFIC_CLASS", warn_on_invalid));
    }
    if (rdma_env != nullptr && rdma_env[0] != '\0') {
        return static_cast<int>(ds41::comm::parse_rdma_traffic_class(
            rdma_env, "DS41_RDMA_TRAFFIC_CLASS", warn_on_invalid));
    }
    return static_cast<int>(ds41::comm::kDefaultRoceTrafficClass);
}

inline int resolve_sparknet_traffic_class_env(bool warn_on_invalid = true) noexcept {
    return resolve_sparknet_traffic_class(
        std::getenv("SPARKNET_ROCE_TRAFFIC_CLASS"),
        std::getenv("DS41_RDMA_TRAFFIC_CLASS"),
        warn_on_invalid);
}

inline bool parse_cidr_v4(const std::string& cidr, uint32_t& out_net_host, int& out_prefix) {
    const size_t slash = cidr.find('/');
    if (slash == std::string::npos) return false;
    const std::string ip_str = cidr.substr(0, slash);
    const std::string pfx_str = cidr.substr(slash + 1);
    if (ip_str.empty() || pfx_str.empty()) return false;
    for (char c : pfx_str) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    struct in_addr addr{};
    if (inet_pton(AF_INET, ip_str.c_str(), &addr) != 1) return false;
    errno = 0;
    char* end = nullptr;
    long pfx = std::strtol(pfx_str.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0' || pfx < 0 || pfx > 32) return false;
    out_net_host = ntohl(addr.s_addr);
    out_prefix = static_cast<int>(pfx);
    return true;
}

namespace detail {

inline void skip_ws(const std::string& s, size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
        ++pos;
    }
}

// Parse a JSON string literal starting at s[pos] == '"'.
// Properly handles backslash escapes (including \\" and \"). Advances pos past closing '"'.
// `plain`: for names and addresses, which go on as C strings. A control character, or an escape that is not decoded here
// (\u), would cut them off or change them, so they are refused. Elsewhere (a note, say) they are read past.
inline bool parse_json_string(const std::string& s, size_t& pos, std::string& out, bool plain = false) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char esc = s[pos++];
            if (plain && esc != '"' && esc != '\\' && esc != '/') return false;
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(esc); break;
            }
            continue;
        }
        if (c == '"') return true;
        if (plain && static_cast<unsigned char>(c) < 0x20u) return false;
        out.push_back(c);
    }
    return false;
}

// Advance pos past a balanced '{...}' or '[...]' block starting at s[pos] == open_ch.
// Properly handles string escapes including \\".
inline bool skip_balanced_block(const std::string& s, size_t& pos, char open_ch, char close_ch) noexcept {
    if (pos >= s.size() || s[pos] != open_ch) return false;
    int depth = 0;
    bool in_str = false;
    bool escaped = false;
    while (pos < s.size()) {
        const char c = s[pos++];
        if (in_str) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) return true;
        }
    }
    return false;
}

// Advance pos past a single JSON value at top level (string, object, array, number, bool, null).
inline bool skip_json_value(const std::string& s, size_t& pos) noexcept {
    skip_ws(s, pos);
    if (pos >= s.size()) return false;
    const char c = s[pos];
    if (c == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp);
    }
    if (c == '{') return skip_balanced_block(s, pos, '{', '}');
    if (c == '[') return skip_balanced_block(s, pos, '[', ']');
    const size_t start = pos;
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
        ++pos;
    }
    return pos > start;
}

// Find a top-level field `target_key` inside a JSON object string `obj` (`{...}`).
// On success returns true and sets `val_pos` to the first non-ws char of its value.
inline bool find_object_field(const std::string& obj, const std::string& target_key, size_t& val_pos) {
    size_t pos = 0;
    skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] != '{') return false;
    ++pos;
    while (pos < obj.size()) {
        skip_ws(obj, pos);
        if (pos >= obj.size()) return false;
        if (obj[pos] == '}') return false;
        std::string key;
        if (!parse_json_string(obj, pos, key)) return false;
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] != ':') return false;
        ++pos;
        skip_ws(obj, pos);
        if (key == target_key) {
            val_pos = pos;
            return pos < obj.size();
        }
        if (!skip_json_value(obj, pos)) return false;
        skip_ws(obj, pos);
        if (pos >= obj.size()) return false;
        if (obj[pos] == ',') {
            ++pos;
        } else if (obj[pos] == '}') {
            return false;
        } else {
            return false;
        }
    }
    return false;
}

inline bool parse_strict_nonneg_int(const std::string& s, int& out) noexcept {
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    }
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < 0 || v > 1000000) return false;
    out = static_cast<int>(v);
    return true;
}

}  // namespace detail

inline bool load_rank_config_from_json_text(
    const std::string& text,
    int rank,
    int ring4_override,
    SparknetRankConfig& out,
    std::string& err
) {
    if (rank < 0 || rank >= kSparknetWorld) {
        err = "rank out of range for TP4 sparknet map: " + std::to_string(rank);
        return false;
    }
    if (ring4_override < -1 || ring4_override > 2) {
        err = "invalid ring4_override: " + std::to_string(ring4_override);
        return false;
    }

    size_t nodes_val_pos = 0;
    if (!detail::find_object_field(text, "nodes", nodes_val_pos)) {
        err = "DS41_SPARKNET_MAP missing \"nodes\" array";
        return false;
    }
    if (nodes_val_pos >= text.size() || text[nodes_val_pos] != '[') {
        err = "DS41_SPARKNET_MAP malformed \"nodes\" array";
        return false;
    }

    size_t pos = nodes_val_pos + 1;
    std::string matched_node;
    bool closed_nodes_array = false;
    bool expect_elem = false;
    while (pos < text.size()) {
        detail::skip_ws(text, pos);
        if (pos >= text.size()) break;
        if (text[pos] == ']') {
            if (expect_elem) {
                err = "DS41_SPARKNET_MAP trailing comma in \"nodes\" array";
                return false;
            }
            closed_nodes_array = true;
            ++pos;
            break;
        }
        if (text[pos] != '{') {
            err = "DS41_SPARKNET_MAP unexpected token in nodes array";
            return false;
        }
        const size_t obj_beg = pos;
        if (!detail::skip_balanced_block(text, pos, '{', '}')) {
            err = "DS41_SPARKNET_MAP unterminated node object";
            return false;
        }
        const std::string obj = text.substr(obj_beg, pos - obj_beg);

        size_t rank_val_pos = 0;
        if (detail::find_object_field(obj, "rank", rank_val_pos)) {
            size_t end_p = rank_val_pos;
            while (end_p < obj.size() && obj[end_p] != ',' && obj[end_p] != '}' &&
                   obj[end_p] != ' ' && obj[end_p] != '\n' && obj[end_p] != '\r' && obj[end_p] != '\t') {
                ++end_p;
            }
            int parsed_rank = -1;
            if (!detail::parse_strict_nonneg_int(obj.substr(rank_val_pos, end_p - rank_val_pos), parsed_rank) ||
                parsed_rank < 0 || parsed_rank >= kSparknetWorld) {
                err = "DS41_SPARKNET_MAP invalid node rank value";
                return false;
            }
            if (parsed_rank == rank) {
                if (!matched_node.empty()) {
                    err = "DS41_SPARKNET_MAP duplicate node entry for rank " + std::to_string(rank);
                    return false;
                }
                matched_node = obj;
            }
        }

        detail::skip_ws(text, pos);
        if (pos >= text.size()) break;
        if (text[pos] == ',') {
            ++pos;
            expect_elem = true;
        } else if (text[pos] == ']') {
            closed_nodes_array = true;
            ++pos;
            break;
        } else {
            err = "DS41_SPARKNET_MAP expected ',' or ']' in nodes array";
            return false;
        }
    }
    if (!closed_nodes_array) {
        err = "DS41_SPARKNET_MAP unterminated \"nodes\" array";
        return false;
    }
    if (matched_node.empty()) {
        err = "DS41_SPARKNET_MAP has no node entry for rank " + std::to_string(rank);
        return false;
    }

    auto extract_object_field = [&](const std::string& key, std::string& blk_out) -> bool {
        size_t vp = 0;
        if (!detail::find_object_field(matched_node, key, vp)) return false;
        if (vp >= matched_node.size() || matched_node[vp] != '{') return false;
        const size_t beg = vp;
        if (!detail::skip_balanced_block(matched_node, vp, '{', '}')) return false;
        blk_out = matched_node.substr(beg, vp - beg);
        return true;
    };

    std::string peer_hcas_blk;
    std::string subnets_blk;
    if (!extract_object_field("roce_peer_hcas", peer_hcas_blk) ||
        !extract_object_field("roce_subnets", subnets_blk)) {
        err = "rank " + std::to_string(rank) + " missing roce_peer_hcas or roce_subnets in DS41_SPARKNET_MAP";
        return false;
    }

    std::vector<std::pair<std::string, std::string>> hca_cidrs;
    {
        size_t p = 1;
        bool closed = false;
        bool expect_kv = false;
        while (p < subnets_blk.size()) {
            detail::skip_ws(subnets_blk, p);
            if (p >= subnets_blk.size()) break;
            if (subnets_blk[p] == '}') {
                if (expect_kv) {
                    err = "DS41_SPARKNET_MAP trailing comma in roce_subnets";
                    return false;
                }
                closed = true;
                ++p;
                break;
            }
            std::string hname, cidr;
            if (!detail::parse_json_string(subnets_blk, p, hname, true) || hname.empty()) {
                err = "DS41_SPARKNET_MAP malformed HCA key in roce_subnets";
                return false;
            }
            detail::skip_ws(subnets_blk, p);
            if (p >= subnets_blk.size() || subnets_blk[p] != ':') {
                err = "DS41_SPARKNET_MAP expected ':' in roce_subnets";
                return false;
            }
            ++p;
            detail::skip_ws(subnets_blk, p);
            if (!detail::parse_json_string(subnets_blk, p, cidr, true)) {
                err = "DS41_SPARKNET_MAP malformed CIDR string in roce_subnets";
                return false;
            }
            for (const auto& kv : hca_cidrs) {
                if (kv.first == hname) {
                    err = "DS41_SPARKNET_MAP duplicate HCA '" + hname + "' in roce_subnets";
                    return false;
                }
            }
            hca_cidrs.emplace_back(std::move(hname), std::move(cidr));
            detail::skip_ws(subnets_blk, p);
            if (p >= subnets_blk.size()) break;
            if (subnets_blk[p] == ',') {
                ++p;
                expect_kv = true;
            } else if (subnets_blk[p] == '}') {
                closed = true;
                ++p;
                break;
            } else {
                err = "DS41_SPARKNET_MAP unexpected token in roce_subnets";
                return false;
            }
        }
        if (!closed) {
            err = "DS41_SPARKNET_MAP unterminated roce_subnets object";
            return false;
        }
    }
    if (hca_cidrs.empty() || hca_cidrs.size() > static_cast<size_t>(kSparknetMaxLocalHcas)) {
        err = "invalid HCA count in roce_subnets: " + std::to_string(hca_cidrs.size());
        return false;
    }

    out = SparknetRankConfig{};
    out.world = kSparknetWorld;
    out.rank = rank;
    out.n_hca = static_cast<int>(hca_cidrs.size());
    out.route_hca.fill(-1);
    for (int h = 0; h < out.n_hca; ++h) {
        out.hca_names[static_cast<size_t>(h)] = hca_cidrs[static_cast<size_t>(h)].first;
        if (!parse_cidr_v4(hca_cidrs[static_cast<size_t>(h)].second,
                           out.gid_network[static_cast<size_t>(h)],
                           out.gid_prefix[static_cast<size_t>(h)])) {
            err = "invalid CIDR in roce_subnets: " + hca_cidrs[static_cast<size_t>(h)].second;
            return false;
        }
    }

    auto find_hca_idx = [&](const std::string& name) -> int {
        for (int h = 0; h < out.n_hca; ++h) {
            if (out.hca_names[static_cast<size_t>(h)] == name) return h;
        }
        return -1;
    };

    std::array<std::vector<int>, kSparknetWorld> peer_lanes{};
    std::array<bool, kSparknetWorld> peer_seen{};
    int peer_count = 0;
    int detected_stripes = 0;
    {
        size_t p = 1;
        bool closed = false;
        bool expect_kv = false;
        while (p < peer_hcas_blk.size()) {
            detail::skip_ws(peer_hcas_blk, p);
            if (p >= peer_hcas_blk.size()) break;
            if (peer_hcas_blk[p] == '}') {
                if (expect_kv) {
                    err = "DS41_SPARKNET_MAP trailing comma in roce_peer_hcas";
                    return false;
                }
                closed = true;
                ++p;
                break;
            }
            std::string peer_key;
            if (!detail::parse_json_string(peer_hcas_blk, p, peer_key)) {
                err = "DS41_SPARKNET_MAP malformed peer key in roce_peer_hcas";
                return false;
            }
            int peer_r = -1;
            if (!detail::parse_strict_nonneg_int(peer_key, peer_r) ||
                peer_r < 0 || peer_r >= kSparknetWorld || peer_r == rank) {
                err = "DS41_SPARKNET_MAP invalid peer rank key '" + peer_key + "' in roce_peer_hcas";
                return false;
            }
            if (peer_seen[static_cast<size_t>(peer_r)]) {
                err = "DS41_SPARKNET_MAP duplicate peer rank key '" + peer_key + "' in roce_peer_hcas";
                return false;
            }
            peer_seen[static_cast<size_t>(peer_r)] = true;
            ++peer_count;

            detail::skip_ws(peer_hcas_blk, p);
            if (p >= peer_hcas_blk.size() || peer_hcas_blk[p] != ':') {
                err = "DS41_SPARKNET_MAP expected ':' in roce_peer_hcas";
                return false;
            }
            ++p;
            detail::skip_ws(peer_hcas_blk, p);
            if (p >= peer_hcas_blk.size() || peer_hcas_blk[p] != '[') {
                err = "DS41_SPARKNET_MAP expected '[' for peer HCA list";
                return false;
            }
            ++p;
            bool arr_closed = false;
            bool expect_hca = false;
            while (p < peer_hcas_blk.size()) {
                detail::skip_ws(peer_hcas_blk, p);
                if (p >= peer_hcas_blk.size()) break;
                if (peer_hcas_blk[p] == ']') {
                    if (expect_hca) {
                        err = "DS41_SPARKNET_MAP trailing comma in peer HCA list";
                        return false;
                    }
                    arr_closed = true;
                    ++p;
                    break;
                }
                std::string hname;
                if (!detail::parse_json_string(peer_hcas_blk, p, hname)) {
                    err = "DS41_SPARKNET_MAP malformed HCA name in roce_peer_hcas";
                    return false;
                }
                const int hidx = find_hca_idx(hname);
                if (hidx < 0) {
                    err = "HCA '" + hname + "' in roce_peer_hcas missing from roce_subnets";
                    return false;
                }
                for (int prior : peer_lanes[static_cast<size_t>(peer_r)]) {
                    if (prior == hidx) {
                        err = "HCA '" + hname + "' is listed twice for peer " + peer_key + " in roce_peer_hcas";
                        return false;
                    }
                }
                peer_lanes[static_cast<size_t>(peer_r)].push_back(hidx);
                detail::skip_ws(peer_hcas_blk, p);
                if (p >= peer_hcas_blk.size()) break;
                if (peer_hcas_blk[p] == ',') {
                    ++p;
                    expect_hca = true;
                } else if (peer_hcas_blk[p] == ']') {
                    arr_closed = true;
                    ++p;
                    break;
                } else {
                    err = "DS41_SPARKNET_MAP unexpected token in peer HCA list";
                    return false;
                }
            }
            if (!arr_closed) {
                err = "DS41_SPARKNET_MAP unterminated peer HCA list";
                return false;
            }
            const int this_stripes = static_cast<int>(peer_lanes[static_cast<size_t>(peer_r)].size());
            if (this_stripes < 1 || this_stripes > kSparknetPortFunctions) {
                err = "roce_peer_hcas lists " + std::to_string(this_stripes) + " HCAs for peer " + peer_key +
                      "; a cable has one or two (the two PCIe functions of its port)";
                return false;
            }
            if (detected_stripes == 0) {
                detected_stripes = this_stripes;
            } else if (this_stripes != detected_stripes) {
                err = "mismatched stripe count in roce_peer_hcas for peer " + peer_key;
                return false;
            }

            detail::skip_ws(peer_hcas_blk, p);
            if (p >= peer_hcas_blk.size()) break;
            if (peer_hcas_blk[p] == ',') {
                ++p;
                expect_kv = true;
            } else if (peer_hcas_blk[p] == '}') {
                closed = true;
                ++p;
                break;
            } else {
                err = "DS41_SPARKNET_MAP unexpected token in roce_peer_hcas";
                return false;
            }
        }
        if (!closed) {
            err = "DS41_SPARKNET_MAP unterminated roce_peer_hcas object";
            return false;
        }
    }
    if (detected_stripes < 1 || detected_stripes > kSparknetMaxStripes) {
        err = "invalid stripe count in roce_peer_hcas";
        return false;
    }

    if (ring4_override == 2) {
        // roce_mesh_create() accepts only 0 and 1, in every release up to v0.9.4.
        err = "topology mesh4 (forwarding by the NIC) is not supported by sparknet's Direct-MR mesh; use ring4";
        return false;
    }
    const int eff_ring4 = (ring4_override >= 0) ? ring4_override : ((peer_count == 2) ? 1 : 0);
    if (eff_ring4 == 1) {
        const int next_r = (rank + 1) % kSparknetWorld;
        const int prev_r = (rank + kSparknetWorld - 1) % kSparknetWorld;
        const int opp_r  = (rank + 2) % kSparknetWorld;
        if (peer_count != 2 ||
            !peer_seen[static_cast<size_t>(next_r)] ||
            !peer_seen[static_cast<size_t>(prev_r)] ||
            peer_seen[static_cast<size_t>(opp_r)]) {
            err = "ring4 topology requires routes strictly to physical neighbors (" +
                  std::to_string(prev_r) + ", " + std::to_string(next_r) + ")";
            return false;
        }
    } else {
        if (peer_count != kSparknetWorld - 1) {
            err = "direct topology requires routes to all 3 peers (found " +
                  std::to_string(peer_count) + ")";
            return false;
        }
    }

    out.n_stripes = detected_stripes;
    out.ring4 = eff_ring4;
    for (int p = 0; p < kSparknetWorld; ++p) {
        if (static_cast<int>(peer_lanes[static_cast<size_t>(p)].size()) == out.n_stripes) {
            for (int l = 0; l < out.n_stripes; ++l) {
                out.route_hca[static_cast<size_t>(p * out.n_stripes + l)] =
                    peer_lanes[static_cast<size_t>(p)][static_cast<size_t>(l)];
            }
        }
    }
    return true;
}

inline bool load_rank_config_from_json(
    const std::string& path,
    int rank,
    int ring4_override,
    SparknetRankConfig& out,
    std::string& err
) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot open DS41_SPARKNET_MAP: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return load_rank_config_from_json_text(ss.str(), rank, ring4_override, out, err);
}

// ---------------------------------------------------------------------------
// Startup report: what each cable uses. Reads the map and sysfs, changes nothing.
// ---------------------------------------------------------------------------

// Compares both ends of every cable of a ring map. A mismatch here means queue pairs that cannot connect.
inline std::vector<std::string> ring_map_warnings(const std::string& text) {
    std::vector<std::string> out;
    std::array<SparknetRankConfig, kSparknetWorld> cfg{};
    for (int r = 0; r < kSparknetWorld; ++r) {
        std::string err;
        if (!load_rank_config_from_json_text(text, r, 1, cfg[static_cast<size_t>(r)], err)) {
            out.push_back("map entry of rank " + std::to_string(r) + ": " + err);
        }
    }
    if (!out.empty()) return out;
    struct Net { uint32_t net; int prefix; };
    std::vector<Net> seen;
    auto masked = [](uint32_t net, int prefix) -> uint32_t {
        return prefix == 0 ? 0u : (net & (0xFFFFFFFFu << (32 - prefix)));
    };
    // Legal (ring4 mode can run through a switch on one port), but never right on a cabled ring.
    for (int r = 0; r < kSparknetWorld; ++r) {
        const auto& c = cfg[static_cast<size_t>(r)];
        const size_t next = static_cast<size_t>((r + 1) % kSparknetWorld * c.n_stripes);
        const size_t prev = static_cast<size_t>((r + 3) % kSparknetWorld * c.n_stripes);
        for (int l = 0; l < c.n_stripes * c.n_stripes; ++l) {
            const int h = c.route_hca[next + static_cast<size_t>(l / c.n_stripes)];
            if (h != c.route_hca[prev + static_cast<size_t>(l % c.n_stripes)]) continue;
            out.push_back("rank " + std::to_string(r) + " lists " + c.hca_names[static_cast<size_t>(h)] +
                          " for both neighbors; each cable has its own port");
            break;
        }
    }
    for (int r = 0; r < kSparknetWorld; ++r) {
        const int q = (r + 1) % kSparknetWorld;
        const auto& a = cfg[static_cast<size_t>(r)];
        const auto& b = cfg[static_cast<size_t>(q)];
        const std::string cable = "cable between rank " + std::to_string(r) + " and rank " + std::to_string(q);
        if (a.n_stripes != b.n_stripes) {
            out.push_back(cable + ": " + std::to_string(a.n_stripes) + " HCAs at one end, " +
                          std::to_string(b.n_stripes) + " at the other");
            continue;
        }
        for (int l = 0; l < a.n_stripes; ++l) {
            const size_t ha = static_cast<size_t>(a.route_hca[static_cast<size_t>(q * a.n_stripes + l)]);
            const size_t hb = static_cast<size_t>(b.route_hca[static_cast<size_t>(r * b.n_stripes + l)]);
            const uint32_t na = masked(a.gid_network[ha], a.gid_prefix[ha]);
            const uint32_t nb = masked(b.gid_network[hb], b.gid_prefix[hb]);
            if (na != nb || a.gid_prefix[ha] != b.gid_prefix[hb]) {
                out.push_back(cable + ": position " + std::to_string(l) + " of roce_peer_hcas has different subnets (" +
                              a.hca_names[ha] + ", " + b.hca_names[hb] + "); list the devices in the same order");
                continue;
            }
            for (const auto& s : seen) {
                const int p = s.prefix < a.gid_prefix[ha] ? s.prefix : a.gid_prefix[ha];
                if (masked(s.net, p) == masked(na, p)) {
                    out.push_back(cable + ": the subnet of " + a.hca_names[ha] +
                                  " is also used elsewhere on the ring; a ring needs eight separate subnets");
                    break;
                }
            }
            seen.push_back({na, a.gid_prefix[ha]});
        }
    }
    return out;
}

struct HcaLinkInfo {
    int port_gbps = 0;  // 0 = unknown
    int mtu = 0;        // netdev MTU, 0 = unknown
};

inline HcaLinkInfo read_hca_link_info(const std::string& sysfs_ib_root, const std::string& hca) {
    HcaLinkInfo info{};
    const std::string base = sysfs_ib_root + "/" + hca;
    {
        std::ifstream f(base + "/ports/1/rate");  // "200 Gb/sec (4X HDR)"
        double v = 0.0;
        if (f >> v && v > 0.0 && v < 100000.0) info.port_gbps = static_cast<int>(v);
    }
    if (DIR* d = ::opendir((base + "/device/net").c_str())) {
        while (const dirent* e = ::readdir(d)) {
            if (e->d_name[0] == '.') continue;
            std::ifstream f(base + "/device/net/" + e->d_name + "/mtu");
            int m = 0;
            if (f >> m && m > 0) {
                info.mtu = m;
                break;
            }
        }
        ::closedir(d);
    }
    return info;
}

struct LinkReport {
    std::vector<std::string> lines;
    std::vector<std::string> warnings;
};

inline LinkReport describe_links(
    const SparknetRankConfig& cfg,
    const std::array<HcaLinkInfo, kSparknetMaxLocalHcas>& info
) {
    LinkReport rep;
    for (int p = 0; p < kSparknetWorld; ++p) {
        if (p == cfg.rank || cfg.route_hca[static_cast<size_t>(p * cfg.n_stripes)] < 0) continue;
        const std::string link = "link to rank " + std::to_string(p);
        std::string names;
        int gbps = 0, mtu = 0;  // lowest known value of the link's functions
        for (int l = 0; l < cfg.n_stripes; ++l) {
            const size_t h = static_cast<size_t>(cfg.route_hca[static_cast<size_t>(p * cfg.n_stripes + l)]);
            names += (l ? " + " : "") + cfg.hca_names[h];
            if (info[h].port_gbps > 0 && (gbps == 0 || info[h].port_gbps < gbps)) gbps = info[h].port_gbps;
            if (info[h].mtu > 0 && (mtu == 0 || info[h].mtu < mtu)) mtu = info[h].mtu;
        }
        rep.lines.push_back(link + ": " + names + " (" + std::to_string(cfg.n_stripes) + " of " +
                            std::to_string(kSparknetPortFunctions) + " PCIe functions, port " +
                            (gbps ? std::to_string(gbps) + " Gb/s" : std::string("rate unknown")) + ", MTU " +
                            (mtu ? std::to_string(mtu) : std::string("unknown")) + ")");
        if (cfg.n_stripes < kSparknetPortFunctions) {
            rep.warnings.push_back(link + " uses only one PCIe function (" + names +
                "), about half of a 200G cable. Give both functions of the port an address in their own "
                "subnet and list both in roce_peer_hcas (docs/switchless-ring.md)");
        }
        if (gbps > 0 && gbps < 200) {
            rep.warnings.push_back(link + " runs at " + std::to_string(gbps) + " Gb/s, not 200; check the cable");
        }
        if (mtu > 0 && mtu < 4200) {  // below this RoCE cannot use its 4096-byte MTU
            rep.warnings.push_back(link + " has MTU " + std::to_string(mtu) + "; set 9000 on both ends");
        }
    }
    return rep;
}

// sparknet v0.9.0 to v0.9.4 park the ring relay thread without a timeout while host wake is on. Data from a
// neighbour does not wake it, so it can stay in the relay until this rank sends again or a wait times out.
inline constexpr bool relay_can_oversleep(int sparknet_version_number, bool ring4, bool host_wake) noexcept {
    return ring4 && host_wake && sparknet_version_number >= 900;
}

struct HostWakePolicy {
    bool requested = true;
    bool enable    = true;
    bool forced_off_for_oversleep = false;
};

// Resolve effective sparknet host-wake state before creating/starting any sparknet
// context (`roce_mesh_create` / `roce_start`). Defaults to enabled unless
// SPARKNET_ROCE_HOST_WAKE disables it, and forces host wake OFF whenever
// relay_can_oversleep() is true so ring4 on sparknet >= v0.9.0 cannot race with
// the relay thread or stall indefinitely.
inline constexpr HostWakePolicy resolve_host_wake_policy(
    int sparknet_version_number, bool ring4, const char* host_wake_env
) noexcept {
    HostWakePolicy p{};
    p.requested = ds41::parse_bool_with_default(host_wake_env, true);
    p.forced_off_for_oversleep = relay_can_oversleep(sparknet_version_number, ring4, p.requested);
    p.enable = p.requested && !p.forced_off_for_oversleep;
    return p;
}

template <class SetHostWakeFn, class WarnFn>
inline HostWakePolicy apply_host_wake_policy(
    int sparknet_version_number,
    bool ring4,
    const char* host_wake_env,
    SetHostWakeFn&& set_host_wake,
    WarnFn&& on_forced_off
) {
    const HostWakePolicy p = resolve_host_wake_policy(sparknet_version_number, ring4, host_wake_env);
    if (p.forced_off_for_oversleep) {
        on_forced_off(p);
    }
    set_host_wake(p.enable ? 1 : 0);
    return p;
}

// ---------------------------------------------------------------------------
// Startup agreement: one fixed-size record per rank, exchanged over TCP before any buffer whose size
// comes from the linked sparknet library. The mesh blob is 272 bytes in sparknet v0.8.0 and 328 in
// v0.9.4: without this check ranks 1 to 3 send and expect other lengths than rank 0 and block in recv().
// The record keeps its size and field order; a change needs a new magic.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kSparknetWireAgreementMagic = 0x534E5732u;  // "SNW2"
// A blob is a few hundred bytes. The limit only rejects a broken library before it sizes a buffer.
inline constexpr int64_t kSparknetMaxBlobBytes = 65536;

struct SparknetWireAgreement {
    uint32_t magic                 = kSparknetWireAgreementMagic;
    int32_t  ring4                 = 0;
    int32_t  n_stripes             = 0;
    uint32_t single_lane_max_bytes = 0u;
    uint64_t slab_bytes            = 0u;
    uint64_t slab_layout_checksum  = 0u;
    int32_t  sparknet_version      = 0;  // headers of this build, 0 = older than v0.8.0
    int32_t  mesh_abi              = 0;  // linked library: roce_mesh_abi_version()
    int32_t  mesh_abi_header       = 0;  // headers of this build: SPARKNET_ROCE_MESH_ABI_VERSION
    int32_t  mesh_blob_bytes       = 0;  // linked library: roce_mesh_blob_size()
    int32_t  host_abi              = 0;  // linked library: roce_abi_version()
    int32_t  host_abi_header       = 0;  // headers of this build: SPARKNET_ROCE_ABI_VERSION
    uint64_t host_blob_bytes       = 0u; // linked library: roce_blob_bytes()
};
static_assert(sizeof(SparknetWireAgreement) == 64u, "SparknetWireAgreement must be 64 bytes");

inline std::string describe_sparknet_build(const SparknetWireAgreement& w) {
    const int v = w.sparknet_version;
    return "sparknet " +
           (v > 0 ? "v" + std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100)
                  : std::string("v0.7.x")) +
           " (mesh ABI " + std::to_string(w.mesh_abi) + ", mesh blob " + std::to_string(w.mesh_blob_bytes) +
           " B, host ABI " + std::to_string(w.host_abi) + ", host blob " + std::to_string(w.host_blob_bytes) + " B)";
}

// One rank's own record: the linked library must match the headers of the build, and its blob sizes must
// be usable. Every rank checks every record, so a rank with a broken build stops all four.
inline bool validate_sparknet_build(const SparknetWireAgreement& w, int rank, std::string& err_out) {
    if (w.mesh_abi != w.mesh_abi_header || w.host_abi != w.host_abi_header) {
        err_out = "rank " + std::to_string(rank) + " links a sparknet library that does not match its headers: " +
                  describe_sparknet_build(w) + ", headers want mesh ABI " + std::to_string(w.mesh_abi_header) +
                  " and host ABI " + std::to_string(w.host_abi_header) +
                  "; rebuild with make -B lib-cuda SPARKNET_DIR=...";
        return false;
    }
    if (w.mesh_blob_bytes <= 0 || w.mesh_blob_bytes > kSparknetMaxBlobBytes ||
        w.host_blob_bytes == 0u || w.host_blob_bytes > static_cast<uint64_t>(kSparknetMaxBlobBytes)) {
        err_out = "rank " + std::to_string(rank) + " reports unusable sparknet blob sizes: " + describe_sparknet_build(w);
        return false;
    }
    return true;
}

// Compares all records with this rank's own one. False with a message that names the first bad rank; all
// ranks see the same records, so either all of them continue or none does.
inline bool check_sparknet_wire_agreement(
    const SparknetWireAgreement& local, const SparknetWireAgreement* all, int world, std::string& err_out
) {
    const std::string mismatch = "sparknet cross-rank wire config mismatch vs rank ";
    for (int r = 0; r < world; ++r) {
        const SparknetWireAgreement& w = all[r];
        if (w.magic != kSparknetWireAgreementMagic) {
            err_out = mismatch + std::to_string(r) + " (unknown startup record; deploy the same libds41_fast.so on all ranks)";
            return false;
        }
        if (w.sparknet_version != local.sparknet_version || w.mesh_abi != local.mesh_abi ||
            w.mesh_abi_header != local.mesh_abi_header || w.mesh_blob_bytes != local.mesh_blob_bytes ||
            w.host_abi != local.host_abi || w.host_abi_header != local.host_abi_header ||
            w.host_blob_bytes != local.host_blob_bytes) {
            err_out = mismatch + std::to_string(r) + ": this rank has " + describe_sparknet_build(local) + ", rank " +
                      std::to_string(r) + " has " + describe_sparknet_build(w) +
                      "; build all ranks against one sparknet release and deploy the same libds41_fast.so";
            return false;
        }
        if (w.ring4 != local.ring4 || w.n_stripes != local.n_stripes ||
            w.single_lane_max_bytes != local.single_lane_max_bytes || w.slab_bytes != local.slab_bytes ||
            w.slab_layout_checksum != local.slab_layout_checksum) {
            err_out = mismatch + std::to_string(r) +
                      " (ring4=" + std::to_string(local.ring4) + "/" + std::to_string(w.ring4) +
                      ", stripes=" + std::to_string(local.n_stripes) + "/" + std::to_string(w.n_stripes) +
                      ", single_lane=" + std::to_string(local.single_lane_max_bytes) + "/" +
                      std::to_string(w.single_lane_max_bytes) +
                      ", slab=" + std::to_string(local.slab_bytes) + "/" + std::to_string(w.slab_bytes) +
                      ", layout=" + std::to_string(local.slab_layout_checksum) + "/" +
                      std::to_string(w.slab_layout_checksum) + ")";
            return false;
        }
        if (!validate_sparknet_build(w, r, err_out)) return false;
    }
    return true;
}

}  // namespace sparknet_bridge
}  // namespace ds41
