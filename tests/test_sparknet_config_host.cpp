#include "ds41_sparknet_config.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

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

    std::printf("PASS: test_sparknet_config_host\n");
    return 0;
}
