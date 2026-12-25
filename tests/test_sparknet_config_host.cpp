#include "ds41_sparknet_config.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

int main() {
    using namespace ds41::sparknet_bridge;

    // 1. CIDR parsing checks
    {
        uint32_t net = 0;
        int pfx = -1;
        assert(parse_cidr_v4("192.0.2.0/24", net, pfx));
        assert(net == 0xC0000200u);
        assert(pfx == 24);
        assert(!parse_cidr_v4("192.0.2.0", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/33", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/-1", net, pfx));
        assert(!parse_cidr_v4("192.0.2.0/24a", net, pfx));
        assert(!parse_cidr_v4("not-an-ip/24", net, pfx));
    }

    // 2. 4-node switchless ring4 map parsing (RFC 5737 documentation addresses)
    const std::string ring4_json = R"({
      "schema_version": 1,
      "nodes": [
        {
          "name": "spark-01\\",
          "rank": 0,
          "roce_peer_hcas": {
            "1": ["rocep1s0f0", "roceP2p1s0f0"],
            "3": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.0/30",
            "roceP2p1s0f0": "192.0.2.4/30",
            "rocep1s0f1": "192.0.2.8/30",
            "roceP2p1s0f1": "192.0.2.12/30"
          }
        },
        {
          "name": "spark-02",
          "rank": 1,
          "roce_peer_hcas": {
            "2": ["rocep1s0f0", "roceP2p1s0f0"],
            "0": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.16/30",
            "roceP2p1s0f0": "192.0.2.20/30",
            "rocep1s0f1": "192.0.2.0/30",
            "roceP2p1s0f1": "192.0.2.4/30"
          }
        },
        {
          "name": "spark-03",
          "rank": 2,
          "roce_peer_hcas": {
            "3": ["rocep1s0f0", "roceP2p1s0f0"],
            "1": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.24/30",
            "roceP2p1s0f0": "192.0.2.28/30",
            "rocep1s0f1": "192.0.2.16/30",
            "roceP2p1s0f1": "192.0.2.20/30"
          }
        },
        {
          "name": "spark-04",
          "rank": 3,
          "roce_peer_hcas": {
            "0": ["rocep1s0f0", "roceP2p1s0f0"],
            "2": ["rocep1s0f1", "roceP2p1s0f1"]
          },
          "roce_subnets": {
            "rocep1s0f0": "192.0.2.8/30",
            "roceP2p1s0f0": "192.0.2.12/30",
            "rocep1s0f1": "192.0.2.24/30",
            "roceP2p1s0f1": "192.0.2.28/30"
          }
        }
      ]
    })";

    // A byte 0 would cut a name off without a word, and \u is not decoded: both are refused.
    for (const std::string& bad : {std::string(1, '\0'), std::string("\\u0000"), std::string("\n")}) {
        std::string json = ring4_json;
        const size_t at = json.find("rocep1s0f0");
        json.insert(at + 10u, bad);
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(json, 0, -1, cfg, err) && !err.empty());
    }

    { // Anywhere else in the map, any escape is fine.
        std::string json = ring4_json;
        const std::string key = "\"rank\"";
        for (size_t at = json.find(key); at != std::string::npos; at = json.find(key, at)) {
            const std::string note = R"("note": "Caf\u00e9\tno. 1", )";
            json.insert(at, note);
            at += note.size() + key.size();
        }
        SparknetRankConfig cfg{};
        std::string err;
        assert(load_rank_config_from_json_text(json, 3, -1, cfg, err) && cfg.rank == 3 && cfg.hca_names[0] == "rocep1s0f0");
    }

    for (int r = 0; r < 4; ++r) {
        SparknetRankConfig cfg{};
        std::string err;
        assert(load_rank_config_from_json_text(ring4_json, r, -1, cfg, err));
        assert(cfg.world == 4);
        assert(cfg.rank == r);
        assert(cfg.ring4 == 1);
        assert(cfg.n_hca == 4);
        assert(cfg.n_stripes == 2);
        const int next = (r + 1) % 4;
        const int prev = (r + 3) % 4;
        const int opp = (r + 2) % 4;
        assert(cfg.route_hca[next * 2 + 0] == 0);
        assert(cfg.route_hca[next * 2 + 1] == 1);
        assert(cfg.route_hca[prev * 2 + 0] == 2);
        assert(cfg.route_hca[prev * 2 + 1] == 3);
        // Self and opposite rank must have NO direct routes in ring4 mode!
        assert(cfg.route_hca[r * 2 + 0] == -1);
        assert(cfg.route_hca[r * 2 + 1] == -1);
        assert(cfg.route_hca[opp * 2 + 0] == -1);
        assert(cfg.route_hca[opp * 2 + 1] == -1);
    }

    // 3. Valid switched/direct 3-peer config (with escaped \\" in note field)
    {
        const std::string switched_json = R"({
          "nodes": [
            {
              "note": "switched\\\"",
              "rank": 0,
              "roce_peer_hcas": {
                "1": ["rocep1s0f0", "roceP2p1s0f0"],
                "2": ["rocep1s0f0", "roceP2p1s0f0"],
                "3": ["rocep1s0f0", "roceP2p1s0f0"]
              },
              "roce_subnets": {
                "rocep1s0f0": "192.0.2.0/24",
                "roceP2p1s0f0": "198.51.100.0/24"
              }
            }
          ]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(load_rank_config_from_json_text(switched_json, 0, -1, cfg, err));
        assert(cfg.ring4 == 0);
        assert(cfg.n_hca == 2);
        assert(cfg.n_stripes == 2);
        for (int p = 1; p < 4; ++p) {
            assert(cfg.route_hca[p * 2 + 0] == 0);
            assert(cfg.route_hca[p * 2 + 1] == 1);
        }
    }

    // 4. Reject out-of-range rank & invalid ring4_override
    {
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(ring4_json, 4, -1, cfg, err));
        assert(!err.empty());
        err.clear();
        assert(!load_rank_config_from_json_text(ring4_json, -1, -1, cfg, err));
        assert(!err.empty());
        err.clear();
        assert(!load_rank_config_from_json_text(ring4_json, 0, 5, cfg, err));
        assert(!err.empty());
    }

    // 5. Reject non-numeric peer key (must NOT silently coerce via atoi->0!)
    {
        const std::string bad_peer_key = R"({
          "nodes": [{
            "rank": 1,
            "roce_peer_hcas": {
              "foo": ["rocep1s0f0"],
              "2": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(bad_peer_key, 1, -1, cfg, err));
        assert(!err.empty());
    }

    // 6. Reject out-of-range, self-rank, and duplicate peer keys
    {
        const std::string self_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "0": ["rocep1s0f0"],
              "1": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string dup_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "1": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string oob_peer = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "9": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(self_peer, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(dup_peer, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(oob_peer, 0, -1, cfg, err));
    }

    // 7. Reject unterminated '{' or '['
    {
        const std::string unterminated_obj = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
        )";
        const std::string unterminated_arr = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(unterminated_obj, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(unterminated_arr, 0, -1, cfg, err));
    }

    // 8. Reject mismatched stripe counts across peers
    {
        const std::string mismatched_stripes = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0", "roceP2p1s0f0"],
              "3": ["rocep1s0f0"]
            },
            "roce_subnets": {
              "rocep1s0f0": "192.0.2.0/30",
              "roceP2p1s0f0": "192.0.2.4/30"
            }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(mismatched_stripes, 0, -1, cfg, err));
        assert(!err.empty());
    }

    // 9. Reject non-neighbor ring4 pair (e.g. rank 0 with peers 1 and 2 instead of 1 and 3)
    {
        const std::string non_neighbor_ring4 = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "2": ["rocep1s0f1"]
            },
            "roce_subnets": {
              "rocep1s0f0": "192.0.2.0/30",
              "rocep1s0f1": "192.0.2.4/30"
            }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(non_neighbor_ring4, 0, -1, cfg, err));
        assert(!err.empty());
        // Also reject forcing ring4=1 on a 3-peer switched config
        err.clear();
        const std::string three_peer_ring4_override = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": {
              "1": ["rocep1s0f0"],
              "2": ["rocep1s0f0"],
              "3": ["rocep1s0f0"]
            },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/24" }
          }]
        })";
        assert(!load_rank_config_from_json_text(three_peer_ring4_override, 0, 1, cfg, err));
    }

    // 10. Reject missing HCA in roce_subnets and malformed rank token
    {
        const std::string missing_hca = R"({
          "nodes": [{
            "rank": 0,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["roce_missing"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        const std::string bad_rank = R"({
          "nodes": [{
            "rank": 0abc,
            "roce_peer_hcas": { "1": ["rocep1s0f0"], "3": ["rocep1s0f0"] },
            "roce_subnets": { "rocep1s0f0": "192.0.2.0/30" }
          }]
        })";
        SparknetRankConfig cfg{};
        std::string err;
        assert(!load_rank_config_from_json_text(missing_hca, 0, -1, cfg, err));
        assert(!load_rank_config_from_json_text(bad_rank, 0, -1, cfg, err));
    }

    // 11. RDMA GRH traffic_class parsing & sparknet fallback precedence
    {
        using ds41::comm::parse_rdma_traffic_class;
        using ds41::comm::resolve_rdma_traffic_class_env;

        bool valid = false;
        assert(parse_rdma_traffic_class(nullptr, "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && valid);
        assert(parse_rdma_traffic_class("", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && valid);
        assert(parse_rdma_traffic_class("0", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && valid);
        assert(parse_rdma_traffic_class("106", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 106u && valid);
        assert(parse_rdma_traffic_class("255", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 255u && valid);

        // Out-of-range integers clamp to [0, 255] and mark valid=false
        assert(parse_rdma_traffic_class("-1", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("-99999999999999999999999", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("256", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 255u && !valid);
        assert(parse_rdma_traffic_class("99999999999999999999999", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 255u && !valid);

        // Non-integer / malformed inputs fall back to default 0 and mark valid=false
        assert(parse_rdma_traffic_class("abc", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("106abc", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("0x6a", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("12.5", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);
        assert(parse_rdma_traffic_class("   ", "DS41_RDMA_TRAFFIC_CLASS", false, &valid) == 0u && !valid);

        // Direct fallback precedence checks (SPARKNET_ROCE_TRAFFIC_CLASS > DS41_RDMA_TRAFFIC_CLASS > 0)
        assert(resolve_sparknet_traffic_class(nullptr, nullptr, false) == 0);
        assert(resolve_sparknet_traffic_class("", "", false) == 0);
        assert(resolve_sparknet_traffic_class(nullptr, "106", false) == 106);
        assert(resolve_sparknet_traffic_class("", "106", false) == 106);
        assert(resolve_sparknet_traffic_class("128", "106", false) == 128);
        assert(resolve_sparknet_traffic_class("0", "106", false) == 0);
        assert(resolve_sparknet_traffic_class("300", "106", false) == 255);
        assert(resolve_sparknet_traffic_class("bogus", "106", false) == 0);
        assert(resolve_sparknet_traffic_class("", "-5", false) == 0);
        assert(resolve_sparknet_traffic_class("", "512", false) == 255);

        // Process environment variable checks (save & restore existing env)
        const char* prev_rdma = std::getenv("DS41_RDMA_TRAFFIC_CLASS");
        const char* prev_sn = std::getenv("SPARKNET_ROCE_TRAFFIC_CLASS");
        const bool had_rdma = (prev_rdma != nullptr);
        const bool had_sn = (prev_sn != nullptr);
        const std::string saved_rdma = had_rdma ? std::string(prev_rdma) : std::string();
        const std::string saved_sn = had_sn ? std::string(prev_sn) : std::string();

        unsetenv("DS41_RDMA_TRAFFIC_CLASS");
        unsetenv("SPARKNET_ROCE_TRAFFIC_CLASS");
        assert(resolve_rdma_traffic_class_env(false) == 0u);
        assert(resolve_sparknet_traffic_class_env(false) == 0);

        setenv("DS41_RDMA_TRAFFIC_CLASS", "106", 1);
        assert(resolve_rdma_traffic_class_env(false) == 106u);
        assert(resolve_sparknet_traffic_class_env(false) == 106);

        setenv("SPARKNET_ROCE_TRAFFIC_CLASS", "", 1);
        assert(resolve_sparknet_traffic_class_env(false) == 106);

        setenv("SPARKNET_ROCE_TRAFFIC_CLASS", "64", 1);
        assert(resolve_rdma_traffic_class_env(false) == 106u);
        assert(resolve_sparknet_traffic_class_env(false) == 64);

        setenv("SPARKNET_ROCE_TRAFFIC_CLASS", "0", 1);
        assert(resolve_sparknet_traffic_class_env(false) == 0);

        unsetenv("SPARKNET_ROCE_TRAFFIC_CLASS");
        setenv("DS41_RDMA_TRAFFIC_CLASS", "999", 1);
        assert(resolve_rdma_traffic_class_env(false) == 255u);
        assert(resolve_sparknet_traffic_class_env(false) == 255);

        if (had_rdma) setenv("DS41_RDMA_TRAFFIC_CLASS", saved_rdma.c_str(), 1);
        else unsetenv("DS41_RDMA_TRAFFIC_CLASS");
        if (had_sn) setenv("SPARKNET_ROCE_TRAFFIC_CLASS", saved_sn.c_str(), 1);
        else unsetenv("SPARKNET_ROCE_TRAFFIC_CLASS");
    }

    // 12. Startup report: link lines, one-function cables, slow ports, small MTU, both ends of a cable
    {
        auto replace_all = [](std::string t, const std::string& from, const std::string& to) {
            for (size_t p = 0; (p = t.find(from, p)) != std::string::npos; p += to.size()) t.replace(p, from.size(), to);
            return t;
        };
        auto has = [](const std::vector<std::string>& v, const std::string& part) {
            for (const auto& s : v) if (s.find(part) != std::string::npos) return true;
            return false;
        };
        SparknetRankConfig cfg{};
        std::string err;

        // Both functions per cable, 200G, MTU 9000: one clean line per neighbour and no warning.
        std::array<HcaLinkInfo, kSparknetMaxLocalHcas> good{};
        good.fill({200, 9000});
        assert(load_rank_config_from_json_text(ring4_json, 0, -1, cfg, err));
        LinkReport rep = describe_links(cfg, good);
        assert(rep.lines.size() == 2u && rep.warnings.empty());
        assert(rep.lines[0] ==
               "link to rank 1: rocep1s0f0 + roceP2p1s0f0 (2 of 2 PCIe functions, port 200 Gb/s, MTU 9000)");
        assert(has(rep.lines, "link to rank 3: rocep1s0f1 + roceP2p1s0f1"));
        assert(ring_map_warnings(ring4_json).empty());

        // Unknown sysfs values are reported as unknown, never as a problem.
        rep = describe_links(cfg, std::array<HcaLinkInfo, kSparknetMaxLocalHcas>{});
        assert(rep.warnings.empty() && has(rep.lines, "port rate unknown, MTU unknown"));

        // The lower value of the two functions counts.
        auto slow = good;
        slow[1] = {100, 1500};
        rep = describe_links(cfg, slow);
        assert(rep.warnings.size() == 2u && has(rep.warnings, "link to rank 1 runs at 100 Gb/s") &&
               has(rep.warnings, "link to rank 1 has MTU 1500"));

        // One function per cable (the address plan documented before v0.7.9): accepted, but both links warn.
        const std::string one_fn = replace_all(replace_all(ring4_json,
            R"("rocep1s0f0", "roceP2p1s0f0")", R"("rocep1s0f0")"), R"("rocep1s0f1", "roceP2p1s0f1")", R"("rocep1s0f1")");
        assert(load_rank_config_from_json_text(one_fn, 0, -1, cfg, err) && cfg.n_stripes == 1);
        rep = describe_links(cfg, good);
        assert(rep.lines.size() == 2u && has(rep.lines, "1 of 2 PCIe functions"));
        assert(rep.warnings.size() == 2u && has(rep.warnings, "link to rank 3 uses only one PCIe function (rocep1s0f1)"));
        assert(ring_map_warnings(one_fn).empty());

        // Rank 1 lists its devices to rank 0 in the other order: the two ends disagree.
        const std::string crossed = replace_all(ring4_json,
            R"("0": ["rocep1s0f1", "roceP2p1s0f1"])", R"("0": ["roceP2p1s0f1", "rocep1s0f1"])");
        auto warn = ring_map_warnings(crossed);
        assert(warn.size() == 2u && has(warn, "between rank 0 and rank 1: position 0"));
        // One subnet for the whole ring.
        warn = ring_map_warnings(replace_all(ring4_json, "/30", "/24"));
        assert(warn.size() == 7u && has(warn, "eight separate subnets"));
        assert(has(ring_map_warnings(replace_all(ring4_json, R"("rank": 3)", R"("rank": 2)")), "map entry of rank 2"));

        // One device for both cables is accepted (ring4 mode through a switch) with a warning.
        const std::string shared = replace_all(ring4_json,
            R"("3": ["rocep1s0f1", "roceP2p1s0f1"])", R"("3": ["rocep1s0f0", "roceP2p1s0f1"])");
        assert(load_rank_config_from_json_text(shared, 0, -1, cfg, err));
        assert(has(ring_map_warnings(shared), "rank 0 lists rocep1s0f0 for both neighbors"));

        // Geometry that cannot work is an error.
        const std::string two_same = replace_all(ring4_json,
            R"("1": ["rocep1s0f0", "roceP2p1s0f0"])", R"("1": ["rocep1s0f0", "rocep1s0f0"])");
        assert(!load_rank_config_from_json_text(two_same, 0, -1, cfg, err) && err.find("listed twice") != std::string::npos);
        const std::string three = replace_all(ring4_json,
            R"("1": ["rocep1s0f0", "roceP2p1s0f0"])", R"("1": ["rocep1s0f0", "roceP2p1s0f0", "rocep1s0f1"])");
        assert(!load_rank_config_from_json_text(three, 0, -1, cfg, err) && err.find("lists 3 HCAs") != std::string::npos);
        assert(!load_rank_config_from_json_text(ring4_json, 0, 2, cfg, err) && err.find("mesh4") != std::string::npos);

        // sysfs reader
        char root[] = "/tmp/ds41_ib_XXXXXX";
        assert(mkdtemp(root) != nullptr);
        const std::string r = root;
        for (const char* d : {"/h", "/h/ports", "/h/ports/1", "/h/device", "/h/device/net", "/h/device/net/eth9"}) {
            assert(mkdir((r + d).c_str(), 0700) == 0);
        }
        { std::ofstream(r + "/h/ports/1/rate") << "200 Gb/sec (4X HDR)\n"; }
        { std::ofstream(r + "/h/device/net/eth9/mtu") << "9000\n"; }
        const HcaLinkInfo got = read_hca_link_info(r, "h");
        assert(got.port_gbps == 200 && got.mtu == 9000);
        const HcaLinkInfo none = read_hca_link_info(r, "absent");
        assert(none.port_gbps == 0 && none.mtu == 0);
        for (const char* f : {"/h/ports/1/rate", "/h/device/net/eth9/mtu"}) unlink((r + f).c_str());
        for (const char* d : {"/h/device/net/eth9", "/h/device/net", "/h/device", "/h/ports/1", "/h/ports", "/h", ""}) {
            assert(rmdir((r + d).c_str()) == 0);
        }

        static_assert(relay_can_oversleep(904, true, true) && relay_can_oversleep(900, true, true));
        static_assert(!relay_can_oversleep(800, true, true) && !relay_can_oversleep(0, true, true));
        static_assert(!relay_can_oversleep(904, false, true) && !relay_can_oversleep(904, true, false));

        // ring4 + sparknet >= v0.9.0 must force host_wake OFF before roce_set_host_wake().
        constexpr HostWakePolicy p_ring4_904_default = resolve_host_wake_policy(904, true, nullptr);
        static_assert(p_ring4_904_default.requested && !p_ring4_904_default.enable &&
                      p_ring4_904_default.forced_off_for_oversleep);
        constexpr HostWakePolicy p_ring4_900_empty = resolve_host_wake_policy(900, true, "");
        static_assert(p_ring4_900_empty.requested && !p_ring4_900_empty.enable &&
                      p_ring4_900_empty.forced_off_for_oversleep);
        constexpr HostWakePolicy p_ring4_904_one = resolve_host_wake_policy(904, true, "1");
        static_assert(p_ring4_904_one.requested && !p_ring4_904_one.enable &&
                      p_ring4_904_one.forced_off_for_oversleep);
        // Explicit opt-out keeps host_wake OFF without claiming a forced override.
        constexpr HostWakePolicy p_ring4_904_zero = resolve_host_wake_policy(904, true, "0");
        static_assert(!p_ring4_904_zero.requested && !p_ring4_904_zero.enable &&
                      !p_ring4_904_zero.forced_off_for_oversleep);
        // Safe topologies/versions keep host_wake enabled by default.
        constexpr HostWakePolicy p_k4_904 = resolve_host_wake_policy(904, false, nullptr);
        static_assert(p_k4_904.requested && p_k4_904.enable && !p_k4_904.forced_off_for_oversleep);
        constexpr HostWakePolicy p_ring4_800 = resolve_host_wake_policy(800, true, nullptr);
        static_assert(p_ring4_800.requested && p_ring4_800.enable && !p_ring4_800.forced_off_for_oversleep);
        constexpr HostWakePolicy p_ring4_700 = resolve_host_wake_policy(0, true, nullptr);
        static_assert(p_ring4_700.requested && p_ring4_700.enable && !p_ring4_700.forced_off_for_oversleep);
        // Standard boolean values ("true"/"yes"/"on" enable; "false"/"no"/"off"/"2" disable).
        constexpr HostWakePolicy p_k4_true = resolve_host_wake_policy(904, false, "true");
        static_assert(p_k4_true.requested && p_k4_true.enable && !p_k4_true.forced_off_for_oversleep);
        constexpr HostWakePolicy p_ring4_true = resolve_host_wake_policy(904, true, "true");
        static_assert(p_ring4_true.requested && !p_ring4_true.enable && p_ring4_true.forced_off_for_oversleep);
        constexpr HostWakePolicy p_k4_false = resolve_host_wake_policy(904, false, "false");
        static_assert(!p_k4_false.requested && !p_k4_false.enable && !p_k4_false.forced_off_for_oversleep);
        constexpr HostWakePolicy p_k4_bad = resolve_host_wake_policy(904, false, "2");
        static_assert(!p_k4_bad.requested && !p_k4_bad.enable && !p_k4_bad.forced_off_for_oversleep);

        // Runtime apply_host_wake_policy callback order & values (including explicit "1").
        {
            std::vector<std::string> events;
            const HostWakePolicy got = apply_host_wake_policy(
                904, true, "1",
                [&](int en) { events.push_back(std::string("set:") + std::to_string(en)); },
                [&](const HostWakePolicy&) { events.push_back("warn"); });
            assert(!got.enable && got.forced_off_for_oversleep);
            assert(events.size() == 2u && events[0] == "warn" && events[1] == "set:0");

            events.clear();
            const HostWakePolicy safe = apply_host_wake_policy(
                904, false, nullptr,
                [&](int en) { events.push_back(std::string("set:") + std::to_string(en)); },
                [&](const HostWakePolicy&) { events.push_back("warn"); });
            assert(safe.enable && !safe.forced_off_for_oversleep);
            assert(events.size() == 1u && events[0] == "set:1");
        }

        // Verify ds41_sparknet_transport.cuh applies host-wake policy strictly BEFORE
        // roce_mesh_create() / roce_mesh_start() / roce_start() so ring4's relay thread
        // cannot race with init_host_wake_env() or park on relay_parked.
        {
            const std::string this_file = __FILE__;
            const size_t slash = this_file.rfind("/tests/");
            const std::string hdr_path = (slash != std::string::npos)
                ? (this_file.substr(0, slash) + "/include/ds41_sparknet_transport.cuh")
                : "include/ds41_sparknet_transport.cuh";
            std::ifstream ifs(hdr_path);
            assert(ifs.good());
            const std::string src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const size_t pos_wire    = src.find("sparknet cross-rank wire config mismatch");
            const size_t pos_apply   = src.find("apply_host_wake_policy(");
            const size_t pos_set     = src.find("roce_set_host_wake(");
            const size_t pos_mcreate = src.find("mesh_ = roce_mesh_create(");
            const size_t pos_mstart  = src.find("roce_mesh_start(");
            const size_t pos_hstart  = src.find("roce_start(");
            assert(pos_wire != std::string::npos && pos_apply != std::string::npos && pos_set != std::string::npos);
            assert(pos_mcreate != std::string::npos && pos_mstart != std::string::npos && pos_hstart != std::string::npos);
            assert(pos_wire < pos_apply && pos_apply < pos_set && pos_set < pos_mcreate &&
                   pos_mcreate < pos_mstart && pos_mstart < pos_hstart);
        }
    }

    std::printf("PASS: test_sparknet_config_host\n");
    return 0;
}
