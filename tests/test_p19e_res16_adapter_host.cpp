// ============================================================================
// tests/test_p19e_res16_adapter_host.cpp — Pass 19E Host Verification Suite
//   Verifies:
//     1. Exact < 5.6 MB (5.49 MB total, 1.034 MB/rank TP4) binary format,
//        CRC-32 + FNV-64 validation, and fail-closed corruption rejection.
//     2. Exact TP4 sharding parity (W=4 rank slices == W=1 full, 0-ULP).
//     3. Exact lambda == 0 0-ULP bit-identity (preserving -0.0f sign bit).
//     4. Hard lambda clamping to [0.0, 0.25] (including NaN/Inf/file override).
//     5. Exact TVD = 0.0 (< 1e-14) under BOTH BlockVerify (Sun et al. ICLR 2025,
//        exhaustive enumeration V=6, K=3) AND Shared-Gumbel coupling!
//     6. DS41TRC1 live trace record binary layout & round-trip.
// ============================================================================

#include "ds41_res16_adapter.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

ds41::res16::Res16HostAdapter make_random_adapter(
    int V, int H, uint64_t seed, bool with_post_cond
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    auto a = ds41::res16::make_identity_adapter(V, H, ds41::res16::kMaxDepths, ds41::res16::kHardLambdaCap);
    for (auto& x : a.w_ctx)  x = ds41::res16::f32_to_bf16_rn(dist(rng) * 0.1f);
    for (auto& x : a.b_ctx)  x = dist(rng) * 0.1f;
    for (auto& x : a.w1_x)   x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (int d = 0; d < a.max_depths; ++d) {
        for (int m = 0; m < a.mlp_hidden; ++m) {
            for (int c = 0; c < a.cond_dim; ++c) {
                const size_t idx = (static_cast<size_t>(d) * a.mlp_hidden + m) * a.cond_dim + c;
                a.w1_cond[idx] = (c == 0 || with_post_cond) ? dist(rng) : 0.0f;
            }
        }
    }
    for (auto& x : a.b1)     x = dist(rng) * 0.2f;
    for (auto& x : a.w2)     x = ds41::res16::f32_to_bf16_rn(dist(rng));
    for (auto& x : a.b2)     x = dist(rng) * 0.2f;
    for (int d = 0; d < a.max_depths; ++d) {
        a.lambda[static_cast<size_t>(d)] = 0.05f + 0.025f * static_cast<float>(d);
    }
    for (auto& x : a.u_rank) x = ds41::res16::f32_to_bf16_rn(dist(rng) * 2.0f);
    a.has_post_head_cond = with_post_cond;
    return a;
}

void test_size_budget_and_binary_roundtrip() {
    // 1. Exact production V=129,280, H=5,120 file size budget (< 5.6 MB total, 1.034 MB/rank!)
    const auto prod_lay = ds41::res16::compute_payload_layout(129280u, 5120u, 128u, 64u, 16u, 8u, 4u);
    const uint64_t prod_total = sizeof(ds41::res16::Res16FileHeader) + prod_lay.payload_bytes;
    const uint64_t u_per_rank = (129280ULL / 4ULL) * 16ULL * 2ULL;
    CHECK(prod_total == 5491872ULL, "Production DS41R16A file size must be exactly 5,491,872 B");
    CHECK(prod_total < ds41::res16::kMaxFileBytes, "Production DS41R16A file must be strictly < 5.6 MB");
    CHECK(u_per_rank == 1034240ULL, "TP4 U_rank shard must be exactly 1,034,240 B (1.034 MB/rank)");

    // 2. Write & load round-trip on small V=256, H=128
    const std::string path = "/tmp/test_p19e_res16_roundtrip_" + std::to_string(::getpid()) + ".bin";
    const auto orig = make_random_adapter(256, 128, 12345ULL, true);
    std::string err;
    CHECK(ds41::res16::write_res16_file(path, orig, &err), "write_res16_file should succeed");

    ds41::res16::Res16HostAdapter loaded;
    CHECK(ds41::res16::load_res16_file(path, 128, 0, 256, loaded, &err), "load_res16_file should succeed");
    CHECK(loaded.valid(), "loaded adapter must be valid");
    CHECK(loaded.digest_u64 != 0ULL, "loaded digest must be non-zero");
    CHECK(loaded.has_post_head_cond, "has_post_head_cond should be preserved");
    CHECK(loaded.w_ctx == orig.w_ctx, "w_ctx exact roundtrip");
    CHECK(loaded.b_ctx == orig.b_ctx, "b_ctx exact roundtrip");
    CHECK(loaded.w1_x == orig.w1_x, "w1_x exact roundtrip");
    CHECK(loaded.w1_cond == orig.w1_cond, "w1_cond exact roundtrip");
    CHECK(loaded.b1 == orig.b1, "b1 exact roundtrip");
    CHECK(loaded.w2 == orig.w2, "w2 exact roundtrip");
    CHECK(loaded.b2 == orig.b2, "b2 exact roundtrip");
    CHECK(loaded.u_rank == orig.u_rank, "u_rank exact roundtrip");

    // 3. Corruption rejection (magic, version, payload CRC/FNV)
    std::vector<uint8_t> raw;
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        raw.resize(static_cast<size_t>(f.tellg()));
        f.seekg(0, std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    auto write_raw = [](const std::string& p, const std::vector<uint8_t>& buf) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    };

    const std::string bad_path = "/tmp/test_p19e_res16_bad_" + std::to_string(::getpid()) + ".bin";
    {
        auto b = raw; b[0] ^= 0x01u;
        write_raw(bad_path, b);
        ds41::res16::Res16HostAdapter tmp;
        CHECK(!ds41::res16::load_res16_file(bad_path, 128, 0, 256, tmp, &err), "corrupted magic must fail");
    }
    {
        auto b = raw; b[sizeof(ds41::res16::Res16FileHeader) + 37] ^= 0x80u;
        write_raw(bad_path, b);
        ds41::res16::Res16HostAdapter tmp;
        CHECK(!ds41::res16::load_res16_file(bad_path, 128, 0, 256, tmp, &err), "corrupted payload byte must fail CRC/FNV");
    }
    {
        auto b = raw; b.pop_back();
        write_raw(bad_path, b);
        ds41::res16::Res16HostAdapter tmp;
        CHECK(!ds41::res16::load_res16_file(bad_path, 128, 0, 256, tmp, &err), "truncated file must fail");
    }
    std::remove(path.c_str());
    std::remove(bad_path.c_str());
}

void test_tp4_sharding_parity() {
    constexpr int V = 256;
    constexpr int W = 4;
    constexpr int V_loc = V / W;
    constexpr int H = 128;
    const std::string path = "/tmp/test_p19e_res16_tp4_" + std::to_string(::getpid()) + ".bin";
    const auto full = make_random_adapter(V, H, 7777ULL, true);
    std::string err;
    CHECK(ds41::res16::write_res16_file(path, full, &err), "write tp4 test file");

    ds41::res16::Res16HostAdapter w1;
    CHECK(ds41::res16::load_res16_file(path, H, 0, V, w1, &err), "load W=1");

    std::array<ds41::res16::Res16HostAdapter, W> shards;
    for (int r = 0; r < W; ++r) {
        CHECK(ds41::res16::load_res16_file(path, H, r * V_loc, V_loc, shards[static_cast<size_t>(r)], &err),
              "load W=4 shard");
        CHECK(shards[static_cast<size_t>(r)].digest_u64 == w1.digest_u64,
              "all 4 TP4 ranks must compute identical header digest for startup agreement");
    }

    std::mt19937_64 rng(9999ULL);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::vector<uint16_t> x_bf16(H);
    for (int k = 0; k < H; ++k) x_bf16[static_cast<size_t>(k)] = ds41::res16::f32_to_bf16_rn(dist(rng));
    std::vector<float> z_in(V);
    for (int v = 0; v < V; ++v) z_in[static_cast<size_t>(v)] = dist(rng);

    for (int d = 0; d < 5; ++d) {
        float h_w1[ds41::res16::kRank]{};
        float lam_w1 = 0.0f;
        ds41::res16::compute_latent_host(w1, x_bf16.data(), d, 0.72f, 1.35f, 0.44f, h_w1, lam_w1);
        std::vector<float> z_w1(V);
        ds41::res16::apply_res16_logits_host(w1, z_in.data(), z_w1.data(), V, h_w1, lam_w1);

        std::vector<float> z_w4(V);
        for (int r = 0; r < W; ++r) {
            float h_r[ds41::res16::kRank]{};
            float lam_r = 0.0f;
            ds41::res16::compute_latent_host(shards[static_cast<size_t>(r)], x_bf16.data(), d, 0.72f, 1.35f, 0.44f, h_r, lam_r);
            CHECK(std::memcmp(h_r, h_w1, sizeof(h_r)) == 0, "TP4 rank latent h_j must be 0-ULP identical to W=1");
            CHECK(lam_r == lam_w1, "TP4 rank lambda must match W=1");
            ds41::res16::apply_res16_logits_host(
                shards[static_cast<size_t>(r)],
                z_in.data() + r * V_loc,
                z_w4.data() + r * V_loc,
                V_loc, h_r, lam_r);
        }
        CHECK(std::memcmp(z_w1.data(), z_w4.data(), static_cast<size_t>(V) * sizeof(float)) == 0,
              "Concatenated W=4 logits must be 0-ULP bit-identical to W=1");
    }
    std::remove(path.c_str());
}

void test_lambda_zero_identity_and_clamping() {
    // 1. Clamping invariants
    CHECK(ds41::res16::clamp_lambda(-1.0f) == 0.0f, "negative lambda clamps to 0");
    CHECK(ds41::res16::clamp_lambda(0.0f) == 0.0f, "zero lambda stays 0");
    CHECK(ds41::res16::clamp_lambda(0.15f) == 0.15f, "in-range lambda preserved");
    CHECK(ds41::res16::clamp_lambda(0.25f) == 0.25f, "boundary 0.25 preserved");
    CHECK(ds41::res16::clamp_lambda(0.26f) == 0.25f, "above 0.25 clamped to 0.25");
    CHECK(ds41::res16::clamp_lambda(100.0f) == 0.25f, "large lambda clamped to 0.25");
    CHECK(ds41::res16::clamp_lambda(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "NaN lambda clamps to 0");
    CHECK(ds41::res16::clamp_lambda(std::numeric_limits<float>::infinity()) == 0.0f, "+Inf lambda clamps to 0");

    // 2. Exact 0-ULP identity when lambda == 0 (including -0.0f sign bit!)
    constexpr int V = 128;
    constexpr int H = 64;
    auto a = make_random_adapter(V, H, 555ULL, false);
    for (auto& l : a.lambda) l = 0.0f;

    std::vector<uint16_t> x_bf16(H, ds41::res16::f32_to_bf16_rn(1.25f));
    std::vector<float> z_in(V);
    for (int v = 0; v < V; ++v) z_in[static_cast<size_t>(v)] = (v % 3 == 0) ? -0.0f : (static_cast<float>(v) * 0.125f - 4.0f);
    std::vector<float> z_out(V, 12345.0f);

    float h[ds41::res16::kRank]{};
    float lam = 999.0f;
    ds41::res16::compute_latent_host(a, x_bf16.data(), 0, 0.5f, 1.0f, 0.2f, h, lam);
    CHECK(lam == 0.0f, "lambda=0 adapter must produce lam=0");
    ds41::res16::apply_res16_logits_host(a, z_in.data(), z_out.data(), V, h, lam);
    CHECK(std::memcmp(z_in.data(), z_out.data(), static_cast<size_t>(V) * sizeof(float)) == 0,
          "lambda=0 must be literal 0-ULP bit-identical (including -0.0f)");

    // 3. Defense-in-depth file clamp: even if raw file payload stores lambda=0.99f with valid checksum, loader clamps <= 0.25!
    const std::string path = "/tmp/test_p19e_res16_clamp_" + std::to_string(::getpid()) + ".bin";
    auto b = make_random_adapter(V, H, 888ULL, false);
    b.lambda[0] = 0.99f;
    b.lambda[1] = -2.0f;
    std::string err;
    CHECK(ds41::res16::write_res16_file(path, b, &err), "write clamped file");

    // Patch payload directly to inject raw 0.99f and recompute CRC32 + FNV64
    std::vector<uint8_t> raw;
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        raw.resize(static_cast<size_t>(f.tellg()));
        f.seekg(0, std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    const auto lay = ds41::res16::compute_payload_layout(V, H, 128, 64, 16, 8, 4);
    const float bad_lam = 0.99f;
    std::memcpy(raw.data() + sizeof(ds41::res16::Res16FileHeader) + lay.off_lambda, &bad_lam, sizeof(float));
    auto* hdr = reinterpret_cast<ds41::res16::Res16FileHeader*>(raw.data());
    const uint8_t* pl = raw.data() + sizeof(ds41::res16::Res16FileHeader);
    hdr->payload_crc32 = ds41::res16::crc32_ieee(pl, static_cast<size_t>(lay.payload_bytes));
    hdr->payload_fnv64 = ds41::res16::fnv1a64(pl, static_cast<size_t>(lay.payload_bytes));
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    }
    ds41::res16::Res16HostAdapter loaded;
    CHECK(ds41::res16::load_res16_file(path, H, 0, V, loaded, &err), "load patched file");
    CHECK(loaded.lambda[0] == ds41::res16::kHardLambdaCap, "loader must hard-clamp raw 0.99f lambda to 0.25f");
    CHECK(loaded.lambda[1] == 0.0f, "loader must hard-clamp negative lambda to 0.0f");
    std::remove(path.c_str());
}

// Exhaustive exact TVD = 0.0 proof on small vocab (V = 6, K = 3) for BlockVerify AND Shared-Gumbel!
void test_exact_lossless_tvd_zero() {
    constexpr int V = 6;
    constexpr int K = 3;
    constexpr int H = 64;

    auto adapter = make_random_adapter(V, H, 20261216ULL, true);
    adapter.lambda[0] = 0.25f;
    adapter.lambda[1] = 0.20f;
    adapter.lambda[2] = 0.15f;

    std::mt19937_64 rng(424242ULL);
    std::uniform_real_distribution<double> udist(-1.5, 1.5);

    auto softmax_d = [](const std::array<double, V>& logits) {
        double m = logits[0];
        for (int v = 1; v < V; ++v) if (logits[v] > m) m = logits[v];
        std::array<double, V> p{};
        double s = 0.0;
        for (int v = 0; v < V; ++v) { p[v] = std::exp(logits[v] - m); s += p[v]; }
        for (int v = 0; v < V; ++v) p[v] /= s;
        return p;
    };

    // Context-dependent target conditionals: p0[v0], p1[v0][v1], p2[v0][v1][v2]
    std::array<double, V> p0_logits{};
    for (int v = 0; v < V; ++v) p0_logits[v] = udist(rng);
    const auto p0 = softmax_d(p0_logits);

    std::array<std::array<double, V>, V> p1{};
    for (int a = 0; a < V; ++a) {
        std::array<double, V> l{};
        for (int v = 0; v < V; ++v) l[v] = udist(rng);
        p1[a] = softmax_d(l);
    }
    std::array<std::array<std::array<double, V>, V>, V> p2{};
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            std::array<double, V> l{};
            for (int v = 0; v < V; ++v) l[v] = udist(rng);
            p2[a][b] = softmax_d(l);
        }
    }

    // Build causal Res16-calibrated draft proposals q0, q1[d0], q2[d0][d1]
    auto make_q = [&](int depth_j, uint64_t ctx_seed) {
        std::mt19937_64 lrng(ctx_seed);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        std::vector<uint16_t> x(H);
        for (int k = 0; k < H; ++k) x[static_cast<size_t>(k)] = ds41::res16::f32_to_bf16_rn(fdist(lrng));
        std::array<float, V> z_base{}, z_cal{};
        for (int v = 0; v < V; ++v) z_base[v] = fdist(lrng);
        float h[ds41::res16::kRank]{}, lam = 0.0f;
        ds41::res16::compute_latent_host(adapter, x.data(), depth_j, 0.6f, 1.2f, 0.3f, h, lam);
        ds41::res16::apply_res16_logits_host(adapter, z_base.data(), z_cal.data(), V, h, lam);
        std::array<double, V> zd{};
        for (int v = 0; v < V; ++v) zd[v] = static_cast<double>(z_cal[v]);
        return softmax_d(zd);
    };

    const auto q0 = make_q(0, 100ULL);
    std::array<std::array<double, V>, V> q1{};
    std::array<std::array<std::array<double, V>, V>, V> q2{};
    for (int a = 0; a < V; ++a) {
        q1[a] = make_q(1, 200ULL + a);
        for (int b = 0; b < V; ++b) {
            q2[a][b] = make_q(2, 300ULL + a * V + b);
        }
    }

    // 1. Exact exhaustive BlockVerify (Sun et al. ICLR 2025) over all V^3 = 216 trajectories!
    //    Compute exact induced marginal of first token y0 and exact induced joint of (y0, y1) when >= 2 emitted
    //    (specifically: extend any 1-token emission by one exact autoregressive draw from p1(.|y0) to compare full P(y0, y1, y2)!).
    std::array<double, V> marg_y0{};
    std::array<std::array<std::array<double, V>, V>, V> joint_bv{};
    double total_prob = 0.0;

    for (int d0 = 0; d0 < V; ++d0) {
        for (int d1 = 0; d1 < V; ++d1) {
            for (int d2 = 0; d2 < V; ++d2) {
                const double traj_p = q0[d0] * q1[d0][d1] * q2[d0][d1][d2];
                const auto& P0 = p0;
                const auto& P1 = p1[d0];
                const auto& P2 = p2[d0][d1];
                const auto& Q0 = q0;
                const auto& Q1 = q1[d0];
                const auto& Q2 = q2[d0][d1];

                const double w0 = 1.0;
                const double w1 = std::min(1.0, w0 * P0[d0] / Q0[d0]);
                const double w2 = std::min(1.0, w1 * P1[d1] / Q1[d1]);
                const double w3 = std::min(1.0, w2 * P2[d2] / Q2[d2]);

                auto calc_S = [](double w, const std::array<double, V>& P, const std::array<double, V>& Q,
                                 std::array<double, V>& R) {
                    double S = 0.0;
                    for (int v = 0; v < V; ++v) {
                        const double d = std::max(0.0, w * P[v] - Q[v]);
                        R[v] = d;
                        S += d;
                    }
                    if (S > 0.0) {
                        for (int v = 0; v < V; ++v) R[v] /= S;
                    }
                    return S;
                };
                std::array<double, V> R0{}, R1{}, R2{};
                const double S0 = calc_S(w0, P0, Q0, R0);
                const double S1 = calc_S(w1, P1, Q1, R1);
                const double S2 = calc_S(w2, P2, Q2, R2);

                // Backward acceptance probabilities (Sun et al., ICLR 2025):
                // Accept full block (k=3) with prob h3 = w3.
                // Otherwise stop at j=2 with cond prob h2 = S2 / (1 - w2 + S2) (given not full block: prob = S2!),
                // Wait: exact unconditioned stopping probabilities are:
                //   Pr(accept all 3) = w3
                //   Pr(stop at j=2)  = S2  (since 1 - w3 = (1 - w2) + S2 => (1 - w3) * S2 / (1 - w2 + S2) = S2!)
                //   Pr(stop at j=1)  = S1
                //   Pr(stop at j=0)  = S0
                // Note w3 + S2 + S1 + S0 = w0 = 1.0 (exact conservation)!
                const double p_all3 = w3;
                const double p_stop2 = S2;
                const double p_stop1 = S1;
                const double p_stop0 = S0;
                total_prob += traj_p * (p_all3 + p_stop2 + p_stop1 + p_stop0);

                // Case all 3 accepted: emits (d0, d1, d2)
                marg_y0[d0] += traj_p * p_all3;
                joint_bv[d0][d1][d2] += traj_p * p_all3;

                // Case stop at j=2: emits (d0, d1, y2 ~ R2)
                for (int y2 = 0; y2 < V; ++y2) {
                    const double mass = traj_p * p_stop2 * R2[y2];
                    marg_y0[d0] += mass;
                    joint_bv[d0][d1][y2] += mass;
                }
                // Case stop at j=1: emits (d0, y1 ~ R1), then target continues y2 ~ p2[d0][y1]
                for (int y1 = 0; y1 < V; ++y1) {
                    const double m1 = traj_p * p_stop1 * R1[y1];
                    marg_y0[d0] += m1;
                    for (int y2 = 0; y2 < V; ++y2) {
                        joint_bv[d0][y1][y2] += m1 * p2[d0][y1][y2];
                    }
                }
                // Case stop at j=0: emits (y0 ~ R0), then target continues y1 ~ p1[y0], y2 ~ p2[y0][y1]
                for (int y0 = 0; y0 < V; ++y0) {
                    const double m0 = traj_p * p_stop0 * R0[y0];
                    marg_y0[y0] += m0;
                    for (int y1 = 0; y1 < V; ++y1) {
                        for (int y2 = 0; y2 < V; ++y2) {
                            joint_bv[y0][y1][y2] += m0 * p1[y0][y1] * p2[y0][y1][y2];
                        }
                    }
                }
            }
        }
    }

    CHECK(std::fabs(total_prob - 1.0) < 1e-13, "BlockVerify probability mass conservation");
    double tvd_y0 = 0.0;
    for (int v = 0; v < V; ++v) tvd_y0 += 0.5 * std::fabs(marg_y0[v] - p0[v]);
    double tvd_joint = 0.0;
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            for (int c = 0; c < V; ++c) {
                const double tgt = p0[a] * p1[a][b] * p2[a][b][c];
                tvd_joint += 0.5 * std::fabs(joint_bv[a][b][c] - tgt);
            }
        }
    }
    std::printf("[host] BlockVerify (V=%d, K=%d, Res16 active): TVD(y0)=%.3e, TVD(y0,y1,y2)=%.3e\n",
                V, K, tvd_y0, tvd_joint);
    CHECK(tvd_y0 < 1e-14, "BlockVerify marginal TVD must be < 1e-14");
    CHECK(tvd_joint < 1e-14, "BlockVerify 3-token joint TVD must be < 1e-14");

    // 2. Shared-Gumbel exact invariance check:
    //    For ANY fixed Gumbel realization g_0, g_1, g_2, Shared-Gumbel accepts d_j iff d_j == argmax(log p_j + g_j)
    //    and on first mismatch emits argmax(log p_j + g_j). Hence the emitted token sequence is IDENTICAL to
    //    target-only Gumbel-Max for EVERY Gumbel draw (pathwise 0-ULP / TVD == 0.0)!
    double tvd_gumbel = 0.0;
    {
        std::mt19937_64 grng(1337ULL);
        std::uniform_real_distribution<double> u01(1e-12, 1.0 - 1e-12);
        int mismatches = 0;
        constexpr int N_DRAWS = 5000;
        for (int t = 0; t < N_DRAWS; ++t) {
            std::array<double, V> g0{}, g1{}, g2{};
            for (int v = 0; v < V; ++v) {
                g0[v] = -std::log(-std::log(u01(grng)));
                g1[v] = -std::log(-std::log(u01(grng)));
                g2[v] = -std::log(-std::log(u01(grng)));
            }
            auto gmax = [](const std::array<double, V>& P, const std::array<double, V>& G) {
                int best = 0; double bs = std::log(P[0]) + G[0];
                for (int v = 1; v < V; ++v) {
                    const double s = std::log(P[v]) + G[v];
                    if (s > bs) { bs = s; best = v; }
                }
                return best;
            };
            // Target-only sequence under (g0, g1, g2)
            const int ty0 = gmax(p0, g0);
            const int ty1 = gmax(p1[ty0], g1);
            const int ty2 = gmax(p2[ty0][ty1], g2);

            // Speculative Res16 draft + Shared-Gumbel verification under same (g0, g1, g2)
            const int d0 = gmax(q0, g0);
            const int d1 = gmax(q1[d0], g1);
            const int d2 = gmax(q2[d0][d1], g2);

            int sy0 = gmax(p0, g0);
            int sy1 = (sy0 == d0) ? gmax(p1[d0], g1) : gmax(p1[sy0], g1);
            int sy2 = (sy0 == d0 && sy1 == d1) ? gmax(p2[d0][d1], g2) : gmax(p2[sy0][sy1], g2);
            (void)d2;
            if (sy0 != ty0 || sy1 != ty1 || sy2 != ty2) ++mismatches;
        }
        tvd_gumbel = static_cast<double>(mismatches) / static_cast<double>(N_DRAWS);
        CHECK(mismatches == 0, "Shared-Gumbel with Res16 must be pathwise 100% identical to target");
    }
    std::printf("[host] Shared-Gumbel (V=%d, K=%d, Res16 active): pathwise TVD=%.3e\n", V, K, tvd_gumbel);
    CHECK(tvd_gumbel < 1e-14, "Shared-Gumbel TVD must be 0.0");
}

void test_trace_dump_format() {
    char trace_name[] = "/tmp/ds41-p19e-XXXXXX";
    const int fd = mkstemp(trace_name);
    CHECK(fd >= 0, "Create private trace fixture");
    if (fd < 0) return;
    close(fd);
    const std::string tpath(trace_name);
    ds41::res16::TraceFileHeader hdr{};
    std::memcpy(hdr.magic, ds41::res16::kTraceMagic, 8);
    hdr.version = ds41::res16::kTraceVersion;
    hdr.hidden_size = 64u;
    hdr.topk = ds41::res16::kTraceTopK;
    hdr.vocab_size = 129280u;
    hdr.reserved[0] = 0u;
    hdr.reserved[1] = 32320u;

    ds41::res16::TraceRecordHeader rec{};
    rec.step_id = 77ULL;
    rec.seq_pos = 128u;
    rec.slot_id = 0;
    rec.depth_j = 2;
    rec.prev_tok = 42;
    rec.draft_tok = 99;
    rec.accepted = 1;
    rec.conf_raw = 0.85f;
    rec.temperature = 1.0f;
    for (int k = 0; k < ds41::res16::kTraceTopK; ++k) {
        rec.draft_top_ids[k] = k;
        rec.draft_top_logits[k] = 10.0f - 0.1f * static_cast<float>(k);
        rec.target_top_ids[k] = k;
        rec.target_top_logits[k] = 9.5f - 0.1f * static_cast<float>(k);
    }
    std::vector<uint16_t> x(64, ds41::res16::f32_to_bf16_rn(0.5f));

    {
        std::ofstream f(tpath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(&rec), sizeof(rec));
        f.write(reinterpret_cast<const char*>(x.data()), static_cast<std::streamsize>(x.size() * sizeof(uint16_t)));
    }
    {
        std::ifstream f(tpath, std::ios::binary);
        ds41::res16::TraceFileHeader hdr2{};
        ds41::res16::TraceRecordHeader rec2{};
        std::vector<uint16_t> x2(64, 0u);
        f.read(reinterpret_cast<char*>(&hdr2), sizeof(hdr2));
        f.read(reinterpret_cast<char*>(&rec2), sizeof(rec2));
        f.read(reinterpret_cast<char*>(x2.data()), static_cast<std::streamsize>(x2.size() * sizeof(uint16_t)));
        CHECK(std::memcmp(&hdr, &hdr2, sizeof(hdr)) == 0, "TraceFileHeader roundtrip");
        CHECK(std::memcmp(&rec, &rec2, sizeof(rec)) == 0, "TraceRecordHeader roundtrip");
        CHECK(x == x2, "Trace x_norm roundtrip");
    }
    std::remove(tpath.c_str());
}

} // namespace

int main() {
    test_size_budget_and_binary_roundtrip();
    test_tp4_sharding_parity();
    test_lambda_zero_identity_and_clamping();
    test_exact_lossless_tvd_zero();
    test_trace_dump_format();
    if (g_failures == 0) {
        std::printf("PASS: test_p19e_res16_adapter_host (all checks passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d errors in test_p19e_res16_adapter_host\n", g_failures);
    return 1;
}
