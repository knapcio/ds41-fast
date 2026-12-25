// ============================================================================
// tests/test_c2t_calibrator_host.cpp — Host Unit Tests for the 30-Parameter
//   C2T Logistic Acceptance Calibrator (`DS41_C1_C2T_CALIB`, default 0)
//
// Verifies:
//   1. Exact 30-parameter layout (120 bytes), env parsing, and fail-closed
//      TP4 StartupAgreement mismatch rejection via verify_cluster_agreement().
//   2. Exact numeric parity (< 1e-6 max diff) against Python offline evaluator
//      (exp_falsifier1_d3m_c2t_vocab.py) across synthetic edge cases, all
//      depths (0..6), fork ranks (1, 2), temperatures (0.6/0.7/0.9/1.0 + exact
//      binary32 boundary nextafter(0.9f, 0.f) vs 0.9f), entropy regimes,
//      simplex clamping, negative-conf fallback, 6 real x2+x1s cohort steps,
//      and w_cont + c2t_calibrate_cont_guarded (including OCO inflation cap).
//   3. Greedy T=0 passthrough invariance, NaN/Inf/negative safety, monotonic
//      [0, 1] + simplex bounds, zero-fork sentinel preservation, and
//      use_third=false + OCO interaction.
//   4. Frozen legacy baseline default-OFF bit-exactness and orthogonal 2x2
//      toggling (DS41_C1_DUAL_CONF_CUTOFF=0|1 x DS41_C1_C2T_CALIB=0|1).
//   5. Stateless determinism and real Shared-Gumbel tree-verification fixture
//      (exercising primary match, fork-sibling recovery, and continuation
//      recovery against an unspeculated K=0 Shared-Gumbel target baseline).
// ============================================================================

#include "ds41_c1_routing_tree.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_sampler.hpp"
#include "ds41_startup_agree.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    const double _a = static_cast<double>(a); \
    const double _b = static_cast<double>(b); \
    const double _d = std::fabs(_a - _b); \
    if (!std::isfinite(_a) || !std::isfinite(_b) || _d > (tol)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.12g, exp %.12g, diff %.3e > %.3e)\n", \
                     __FILE__, __LINE__, (msg), _a, _b, _d, static_cast<double>(tol)); \
        ++g_failures; \
    } \
} while (0)

namespace {

using ds41::routing::C2TCalibratorConfig;
using ds41::routing::C2TWeights;
using ds41::routing::DualConfCutoffConfig;
using ds41::routing::kDefaultC2TWeights;
using ds41::routing::c2t_calibrate_chain;
using ds41::routing::c2t_calibrate_cont;
using ds41::routing::c2t_calibrate_cont_guarded;
using ds41::routing::c2t_entropy_proxy_3;

static uint64_t fnv1a_fold(uint64_t h, const void* ptr, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static ds41::StartupAgreement make_rank_agreement(
    bool c2t_enabled,
    const C2TWeights& w = kDefaultC2TWeights,
    double max_temp = C2TCalibratorConfig::kDefaultMaxTemp
) noexcept {
    ds41::StartupAgreement a{};
    a.abi_version        = 1u;
    a.world_size         = 4u;
    a.max_slots          = 64u;
    a.max_graph_m        = 64u;
    a.max_model_len      = 1048576u;
    a.kv_pool_tokens     = 20971520u;
    a.reserved           = 0u;
    a.flags              = ds41::STARTUP_FLAG_BATCH_INVARIANT |
                           ds41::STARTUP_FLAG_GSAMPLE_TOP8 |
                           ds41::STARTUP_FLAG_BAYES_TOP16 |
                           ds41::STARTUP_FLAG_C1_BAYES_TREE |
                           ds41::STARTUP_FLAG_EMBED_REPLICATED;
    a.engram_meta_digest = 0x1122334455667788ULL;
    a.pack_digest_u64    = 0xAABBCCDDEEFF0011ULL;
    a.glp_digest_u64     = 0ULL;
    a.binary_digest_u64  = 0x9988776655443322ULL;
    a.engram_digest_u64  = 0x123456789ABCDEF0ULL;
    if (c2t_enabled) {
        C2TCalibratorConfig cfg{true, max_temp};
        cfg.canonicalize();
        const uint64_t tag = cfg.digest_u64(w);
        a.binary_digest_u64 = fnv1a_fold(a.binary_digest_u64, &tag, sizeof(tag));
    }
    return a;
}

void test_layout_env_and_startup_agreement() {
    static_assert(sizeof(C2TWeights) == 120u, "C2TWeights must be 120 bytes");
    static_assert(C2TWeights::kTotalParams == 30, "C2TWeights must have 30 params");

    for (float x : kDefaultC2TWeights.w_prim) CHECK(std::isfinite(x), "w_prim finite");
    for (float x : kDefaultC2TWeights.w_fork) CHECK(std::isfinite(x), "w_fork finite");
    for (float x : kDefaultC2TWeights.w_cont) CHECK(std::isfinite(x), "w_cont finite");

    unsetenv("DS41_C1_C2T_CALIB");
    {
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK(!cfg.enabled, "DS41_C1_C2T_CALIB must default OFF");
        CHECK(cfg.digest_u64() == 0ULL, "Disabled digest must be 0");
    }

    for (const char* on_val : {"1", "true", "yes", "on"}) {
        setenv("DS41_C1_C2T_CALIB", on_val, 1);
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK(cfg.enabled, "DS41_C1_C2T_CALIB truthy value must enable");
        CHECK(cfg.digest_u64() != 0ULL, "Enabled digest must be non-zero");
    }

    for (const char* off_val : {"0", "", "false", "no", "off", "2", "1junk"}) {
        setenv("DS41_C1_C2T_CALIB", off_val, 1);
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK(!cfg.enabled, "DS41_C1_C2T_CALIB falsy/malformed value must disable");
        CHECK(cfg.digest_u64() == 0ULL, "Disabled digest must be 0");
    }

    // Real TP4 StartupAgreement validation (pass + fail-closed mismatch on flag & weights)
    std::string err;
    ds41::StartupAgreement ranks_off[4] = {
        make_rank_agreement(false), make_rank_agreement(false),
        make_rank_agreement(false), make_rank_agreement(false)
    };
    CHECK(ds41::verify_cluster_agreement(ranks_off, 4, &err), "All-OFF TP4 agreement must pass");

    ds41::StartupAgreement ranks_on[4] = {
        make_rank_agreement(true), make_rank_agreement(true),
        make_rank_agreement(true), make_rank_agreement(true)
    };
    CHECK(ds41::verify_cluster_agreement(ranks_on, 4, &err), "All-ON TP4 agreement must pass");
    CHECK(ranks_on[0].binary_digest_u64 != ranks_off[0].binary_digest_u64,
          "Enabled C2T must alter binary_digest_u64");

    // Rank 3 mismatch: 0 vs 1 must fail closed
    ds41::StartupAgreement ranks_mix[4] = {
        make_rank_agreement(false), make_rank_agreement(false),
        make_rank_agreement(false), make_rank_agreement(true)
    };
    CHECK(!ds41::verify_cluster_agreement(ranks_mix, 4, &err),
          "Rank 3 C2T flag mismatch must fail closed");
    CHECK(err.find("binary_digest_u64") != std::string::npos,
          "Mismatch report must identify binary_digest_u64");

    // Rank 3 weight perturbation must fail closed
    for (int head = 0; head < 3; ++head) {
        C2TWeights perturbed = kDefaultC2TWeights;
        if (head == 0) perturbed.w_prim[12] += 1e-4f;
        else if (head == 1) perturbed.w_fork[1] -= 1e-4f;
        else perturbed.w_cont[0] += 1e-4f;
        ds41::StartupAgreement ranks_bad_w[4] = {
            make_rank_agreement(true), make_rank_agreement(true),
            make_rank_agreement(true), make_rank_agreement(true, perturbed)
        };
        CHECK(!ds41::verify_cluster_agreement(ranks_bad_w, 4, &err),
              "Rank 3 C2T weight mismatch must fail closed");
    }

    // DS41_C1_C2T_MAX_TEMP parsing, temp_eligible() gating, and startup agreement folding.
    unsetenv("DS41_C1_C2T_MAX_TEMP");
    setenv("DS41_C1_C2T_CALIB", "1", 1);
    {
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK(cfg.enabled, "C2T enabled");
        CHECK_NEAR(cfg.max_temp, 0.70, 1e-9, "Default DS41_C1_C2T_MAX_TEMP must be 0.70");
        CHECK(!cfg.temp_eligible(0.0f), "Greedy T=0 must never be C2T-eligible");
        CHECK(!cfg.temp_eligible(-0.5f), "Negative temp must never be C2T-eligible");
        CHECK(!cfg.temp_eligible(std::numeric_limits<float>::quiet_NaN()), "NaN temp must never be C2T-eligible");
        CHECK(cfg.temp_eligible(0.6f), "T=0.6 must pass max_temp=0.70");
        CHECK(cfg.temp_eligible(0.7f), "T=0.7f must pass max_temp=0.70");
        CHECK(!cfg.temp_eligible(0.75f), "T=0.75 must bypass max_temp=0.70");
        CHECK(!cfg.temp_eligible(1.0f), "T=1.0 must bypass max_temp=0.70");
    }
    for (const char* uncapped : {"0", "0.0", "10.1", "99"}) {
        setenv("DS41_C1_C2T_MAX_TEMP", uncapped, 1);
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK_NEAR(cfg.max_temp, 0.0, 1e-9, "0 or >10 must disable C2T temp cap");
        CHECK(!cfg.temp_eligible(0.0f), "Greedy T=0 remains bypassed when temp cap is disabled");
        CHECK(cfg.temp_eligible(0.7f), "T=0.7 passes when temp cap disabled");
        CHECK(cfg.temp_eligible(1.0f), "T=1.0 passes when temp cap disabled");
    }
    for (const char* small_pos : {"0.00001", "0.00004", "1e-400", "0.0001"}) {
        setenv("DS41_C1_C2T_MAX_TEMP", small_pos, 1);
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK_NEAR(cfg.max_temp, C2TCalibratorConfig::kMinPositiveTemp, 1e-9,
                   "Small positive / underflowing DS41_C1_C2T_MAX_TEMP must floor at kMinPositiveTemp, never 0.0");
        CHECK(!cfg.temp_eligible(1.0f), "Small positive cap must bypass T=1.0");
        CHECK(!cfg.temp_eligible(0.7f), "Small positive cap must bypass T=0.7");
        CHECK(cfg.temp_eligible(0.0001f), "Small positive cap must allow T=0.0001");
        C2TCalibratorConfig uncap{true, 0.0};
        uncap.canonicalize();
        CHECK(cfg.digest_u64() != uncap.digest_u64(),
              "Small positive cap digest must never collide with unrestricted 0.0");
    }
    for (const char* bad_mt : {"-1", "-0.00001", "-1e-400", "-0.0", "abc", "0.7junk", "nan", "inf"}) {
        setenv("DS41_C1_C2T_MAX_TEMP", bad_mt, 1);
        const auto cfg = C2TCalibratorConfig::from_env();
        CHECK_NEAR(cfg.max_temp, 0.70, 1e-9, "Invalid/negative DS41_C1_C2T_MAX_TEMP must fall back to 0.70");
        CHECK(C2TCalibratorConfig::from_env(1.0).temp_eligible(1.0f), "... or to the default of the caller");
    }
    setenv("DS41_C1_C2T_MAX_TEMP", "0.7", 1);
    CHECK(!C2TCalibratorConfig::from_env(1.0).temp_eligible(1.0f), "an explicit cap beats the default of the caller");
    // Rank 3 max_temp mismatch (0.70 vs 0.0 or 0.70 vs 0.75) must fail closed at startup.
    for (double bad_mt : {0.0, 0.75, 1.0}) {
        ds41::StartupAgreement ranks_bad_mt[4] = {
            make_rank_agreement(true, kDefaultC2TWeights, 0.70),
            make_rank_agreement(true, kDefaultC2TWeights, 0.70),
            make_rank_agreement(true, kDefaultC2TWeights, 0.70),
            make_rank_agreement(true, kDefaultC2TWeights, bad_mt)
        };
        CHECK(!ds41::verify_cluster_agreement(ranks_bad_mt, 4, &err),
              "Rank 3 C2T max_temp mismatch must fail closed");
    }

    unsetenv("DS41_C1_C2T_MAX_TEMP");
    unsetenv("DS41_C1_C2T_CALIB");
}

struct GoldenChainCase {
    const char* name;
    float temp;
    int k;
    double in_p1[7];
    double in_p2[7];
    double in_p3[7];
    float  in_cf[7];
    double exp_p1[7];
    double exp_p2[7];
    double exp_p3[7];
};

void test_python_parity_golden_vectors() {
    // Generated directly from exp_falsifier1_d3m_c2t_vocab.py C2TModel(l2=10.0) fitted on x2+x1s.
    const GoldenChainCase cases[] = {
        {
            "prose_T07_k5", 0.7f, 5,
            {0.92, 0.78, 0.61, 0.45, 0.30, 0, 0},
            {0.05, 0.14, 0.22, 0.25, 0.28, 0, 0},
            {0.02, 0.05, 0.09, 0.12, 0.15, 0, 0},
            {0.95f, 0.80f, 0.55f, 0.40f, 0.25f, 0, 0},
            {0.868174946, 0.651849302, 0.388175972, 0.242515279, 0.136110063, 0, 0},
            {0.066384933, 0.159005819, 0.214323408, 0.205227157, 0.192656811, 0, 0},
            {0.033832324, 0.072633214, 0.104510266, 0.110017921, 0.109695524, 0, 0}
        },
        {
            "think_T10_k7", 1.0f, 7,
            {0.65, 0.52, 0.41, 0.38, 0.33, 0.29, 0.21},
            {0.20, 0.24, 0.25, 0.22, 0.20, 0.18, 0.15},
            {0.08, 0.10, 0.11, 0.12, 0.11, 0.10, 0.09},
            {0.70f, 0.50f, 0.45f, 0.35f, 0.30f, 0.25f, 0.20f},
            {0.678116589, 0.536287929, 0.431799554, 0.375217693, 0.323749612, 0.280749716, 0.211418295},
            {0.162544716, 0.197260777, 0.205203828, 0.161563496, 0.130581077, 0.103105054, 0.074889035},
            {0.076731986, 0.094767238, 0.102557553, 0.096107935, 0.078173996, 0.062335752, 0.048621875}
        },
        {
            "boundary_T09_negconf", 0.9f, 4,
            {0.85, 0.50, 0.25, 0.15, 0, 0, 0},
            {0.10, 0.30, 0.25, 0.20, 0, 0, 0},
            {0.03, 0.10, 0.15, 0.15, 0, 0, 0},
            {-1.0f, 0.60f, -1.0f, 0.10f, 0, 0, 0},
            {0.866229747, 0.565804434, 0.237159638, 0.122849353, 0, 0, 0},
            {0.095394819, 0.262962453, 0.185394629, 0.116235132, 0, 0, 0},
            {0.038375434, 0.104612964, 0.118300728, 0.090008951, 0, 0, 0}
        },
        {
            "simplex_clamp_T10", 1.0f, 3,
            {0.55, 0.48, 0.42, 0, 0, 0, 0},
            {0.40, 0.45, 0.40, 0, 0, 0, 0},
            {0.04, 0.06, 0.15, 0, 0, 0, 0},
            {0.90f, 0.85f, 0.80f, 0, 0, 0, 0},
            {0.740619973, 0.681367023, 0.589996406, 0, 0, 0, 0},
            {0.224849451, 0.265111162, 0.281123928, 0, 0, 0, 0},
            {0.034530576, 0.053521815, 0.128879666, 0, 0, 0, 0}
        },
        {
            "extreme_probs_T06", 0.6f, 3,
            {0.999999, 1e-6, 0.50, 0, 0, 0, 0},
            {1e-6, 0.999999, 0.499999, 0, 0, 0, 0},
            {1e-6, 1e-6, 1e-6, 0, 0, 0, 0},
            {0.999999f, 1e-6f, 0.50f, 0, 0, 0, 0},
            {0.999969721, 7.025e-06, 0.346021151, 0, 0, 0, 0},
            {1.5119e-05, 0.999642059, 0.315296232, 0, 0, 0, 0},
            {1.516e-05, 7.2887e-05, 7.449e-05, 0, 0, 0, 0}
        },
        {
            "real_prose_en_T07", 0.7f, 5,
            {0.835352063, 0.988819063, 0.952330589, 0.712934911, 0.43591848, 0, 0},
            {0.073981501, 0.003328033, 0.012558648, 0.235315487, 0.10973081, 0, 0},
            {0.024928257, 0.002251804, 0.009207652, 0.016579032, 0.052180197, 0, 0},
            {0.468191296f, 0.80846411f, 0.367241681f, 0.241815448f, 0.195557252f, 0, 0},
            {0.522377773, 0.929500151, 0.719559789, 0.386796786, 0.207638396, 0, 0},
            {0.064025253, 0.009737282, 0.020004104, 0.151513893, 0.053379834, 0, 0},
            {0.028099201, 0.00735005,  0.015985599, 0.018248489, 0.029334208, 0, 0}
        },
        {
            "real_prose_pl_T07", 0.7f, 5,
            {0.998984754, 0.954026699, 0.859436929, 0.534639001, 0.389031768, 0, 0},
            {0.000277992, 0.008822038, 0.102596365, 0.079241566, 0.314369977, 0, 0},
            {0.000220294, 0.00855718,  0.013253338, 0.026023854, 0.049477935, 0, 0},
            {0.859209299f, 0.578810155f, 0.280526072f, 0.106453821f, 0.649410903f, 0, 0},
            {0.978580678, 0.780629354, 0.519280332, 0.196720697, 0.353530924, 0, 0},
            {0.001490353, 0.018035868, 0.091235104, 0.043621121, 0.191902435, 0, 0},
            {0.001261421, 0.017686983, 0.019499621, 0.018457127, 0.039168314, 0, 0}
        },
        {
            "real_korean_T07", 0.7f, 5,
            {0.881896734, 0.606653333, 0.727025509, 0.646108508, 0.533254027, 0, 0},
            {0.113974184, 0.204459593, 0.123116329, 0.341813236, 0.083744198, 0, 0},
            {0.001457054, 0.052807312, 0.063155599, 0.004024497, 0.043192104, 0, 0},
            {0.961249292f, 0.231696635f, 0.133896261f, 0.408527166f, 0.401812345f, 0, 0},
            {0.851595819, 0.268932371, 0.31324395,  0.432604043, 0.34672488,  0, 0},
            {0.126397786, 0.145683162, 0.079289437, 0.220931872, 0.047378866, 0, 0},
            {0.005104885, 0.048215191, 0.046322042, 0.006521429, 0.028194387, 0, 0}
        },
        {
            "real_prose_oth_T07", 0.7f, 5,
            {0.999652028, 0.963823855, 0.9060058,   0.932171881, 0.641622245, 0, 0},
            {3.7827e-05,  0.023992296, 0.031688504, 0.04767495,  0.068588614, 0, 0},
            {2.1363e-05,  0.001881347, 0.020220021, 0.002205503, 0.03731076,  0, 0},
            {0.984443188f, 0.513280392f, 0.288269401f, 0.598030031f, 0.307259679f, 0, 0},
            {0.995434244, 0.784772741, 0.589696263, 0.771267933, 0.363830723, 0, 0},
            {0.000374821, 0.037134084, 0.037214209, 0.054326543, 0.047135802, 0, 0},
            {0.0002478,   0.005822076, 0.026743532, 0.005709051, 0.02951635,  0, 0}
        },
        {
            "real_think_T10", 1.0f, 4,
            {0.999732077, 0.708366692, 0.667169154, 0.992102921, 0, 0, 0},
            {3.6097e-05,  0.258595318, 0.269399703, 0.002136205, 0, 0, 0},
            {1.909e-05,   0.019106554, 0.018702649, 0.000673684, 0, 0, 0},
            {0.999999881f, 0.807137072f, 0.901572466f, 0.95824486f, 0, 0, 0},
            {0.999932109, 0.791710884, 0.817197051, 0.986959668, 0, 0, 0},
            {4.1646e-05,  0.183237252, 0.161076613, 0.009095571, 0, 0, 0},
            {2.6245e-05,  0.025051864, 0.021726336, 0.003944761, 0, 0, 0}
        },
        {
            "real_think_T06", 0.6f, 5,
            {0.999864697, 0.933818161, 0.608375967, 0.995463669, 0.523163676, 0, 0},
            {4.11e-06,    0.064060986, 0.389512599, 0.002512789, 0.273003131, 0, 0},
            {3.301e-06,   0.001093246, 0.000474518, 0.000545441, 0.145811573, 0, 0},
            {0.999986291f, 0.843185186f, 0.892650127f, 0.849215686f, 0.529990554f, 0, 0},
            {0.999862971, 0.833690178, 0.596585999, 0.957278861, 0.328210761, 0, 0},
            {6.8422e-05,  0.093975597, 0.400569093, 0.010259908, 0.259143816, 0, 0},
            {6.8607e-05,  0.004861361, 0.002844907, 0.003391299, 0.153387165, 0, 0}
        },
    };

    double max_err = 0.0;
    for (const auto& tc : cases) {
        double op1[7]{}, op2[7]{}, op3[7]{};
        const bool ok = c2t_calibrate_chain(
            tc.k, tc.temp, tc.in_cf, tc.in_p1, tc.in_p2, tc.in_p3, op1, op2, op3);
        CHECK(ok, tc.name);

        // In-place aliasing must produce bit-identical outputs
        double ip1[7], ip2[7], ip3[7];
        std::memcpy(ip1, tc.in_p1, sizeof(ip1));
        std::memcpy(ip2, tc.in_p2, sizeof(ip2));
        std::memcpy(ip3, tc.in_p3, sizeof(ip3));
        CHECK(c2t_calibrate_chain(tc.k, tc.temp, tc.in_cf, ip1, ip2, ip3, ip1, ip2, ip3),
              "in-place calibrate_chain must succeed");

        for (int j = 0; j < tc.k; ++j) {
            CHECK_NEAR(op1[j], tc.exp_p1[j], 1e-6, tc.name);
            CHECK_NEAR(op2[j], tc.exp_p2[j], 1e-6, tc.name);
            CHECK_NEAR(op3[j], tc.exp_p3[j], 1e-6, tc.name);
            CHECK(op1[j] == ip1[j] && op2[j] == ip2[j] && op3[j] == ip3[j],
                  "in-place vs out-of-place bit identity");
            max_err = std::max(max_err, std::fabs(op1[j] - tc.exp_p1[j]));
            max_err = std::max(max_err, std::fabs(op2[j] - tc.exp_p2[j]));
            max_err = std::max(max_err, std::fabs(op3[j] - tc.exp_p3[j]));
            CHECK(op1[j] >= 0.0 && op1[j] <= 1.0, "op1 in [0,1]");
            CHECK(op2[j] >= 0.0 && op2[j] <= 1.0, "op2 in [0,1]");
            CHECK(op3[j] >= 0.0 && op3[j] <= 1.0, "op3 in [0,1]");
            CHECK(op1[j] + op2[j] + op3[j] <= 1.0 + 1e-12, "simplex sum <= 1");
        }
    }

    // Exact binary32 temperature boundary: nextafter(0.9f, 0.0f) -> low temp; 0.9f -> high temp
    {
        const double p1[1] = {0.5}, p2[1] = {0.2}, p3[1] = {0.1};
        const float cf[1] = {0.5f};
        double lo1[1]{}, lo2[1]{}, lo3[1]{}, hi1[1]{}, hi2[1]{}, hi3[1]{};
        const float t_below = std::nextafter(0.9f, 0.0f);
        CHECK(c2t_calibrate_chain(1, t_below, cf, p1, p2, p3, lo1, lo2, lo3), "t_below succeeds");
        CHECK(c2t_calibrate_chain(1, 0.9f,    cf, p1, p2, p3, hi1, hi2, hi3), "t=0.9f succeeds");
        CHECK(hi1[0] > lo1[0] + 0.15, "0.9f must activate high-temp shift while nextafter(0.9f,0) does not");
    }

    // Continuation head exact parity & guarded runtime cap (including OCO inflation cap)
    struct ContGolden { int j0; double cp; double exp; };
    const ContGolden cont_cases[] = {
        { 0, 0.05, 0.434572952 }, { 0, 0.25, 0.528580220 }, { 0, 0.50, 0.576015394 },
        { 0, 0.75, 0.622090033 }, { 0, 0.95, 0.706011719 },
        { 1, 0.05, 0.454892073 }, { 1, 0.25, 0.549026831 }, { 1, 0.50, 0.595977195 },
        { 1, 0.75, 0.641233679 }, { 1, 0.95, 0.722798493 },
        { 2, 0.05, 0.475362525 }, { 2, 0.25, 0.569309211 }, { 2, 0.50, 0.615626311 },
        { 2, 0.75, 0.659937683 }, { 2, 0.95, 0.738981116 },
        { 3, 0.05, 0.495916106 }, { 3, 0.25, 0.589361661 }, { 3, 0.50, 0.634905224 },
        { 3, 0.75, 0.678155993 }, { 3, 0.95, 0.754539844 },
    };
    for (const auto& cg : cont_cases) {
        const double got = c2t_calibrate_cont(cg.j0, cg.cp);
        CHECK_NEAR(got, cg.exp, 1e-6, "w_cont golden parity");
        max_err = std::max(max_err, std::fabs(got - cg.exp));

        // Guarded continuation using archived proxy_p1 == cg.cp, raw_markov == 0.95, pre_c2t == 0.95
        const double damped = c2t_calibrate_cont_guarded(cg.j0, cg.cp, 0.95, 0.95);
        CHECK_NEAR(damped, cg.exp, 1e-6, "guarded cont damps overconfident 0.95 Markov prob");

        // Guarded continuation must NEVER inflate a genuinely low raw Markov posterior (0.10),
        // even if OCO inflated pre_c2t_cp to 0.35 and proxy_p1 is 0.95!
        const double capped_oco = c2t_calibrate_cont_guarded(cg.j0, 0.95, 0.10, 0.35);
        CHECK_NEAR(capped_oco, 0.10, 1e-12, "guarded cont caps against raw Markov even after OCO inflation");

        // Guarded continuation must also respect OCO downward damping (raw 0.90 -> oco 0.30)
        const double capped_pre = c2t_calibrate_cont_guarded(cg.j0, 0.95, 0.90, 0.30);
        CHECK_NEAR(capped_pre, 0.30, 1e-12, "guarded cont respects pre-C2T OCO downward cap");
    }
    std::printf("  [Parity] max abs diff vs Python offline evaluator = %.3e (< 1e-6 PASS)\n", max_err);
}

void test_t0_passthrough_and_edge_safety() {
    const double p1_orig[5] = {0.91, 0.77, 0.54, 0.33, 0.21};
    const double p2_orig[5] = {0.06, 0.12, 0.20, 0.25, 0.28};
    const double p3_orig[5] = {0.02, 0.04, 0.08, 0.11, 0.14};
    const float  cf_orig[5] = {0.88f, 0.65f, 0.44f, 0.22f, 0.15f};

    // T=0.0f, T<0, NaN, Inf must passthrough bit-identically
    for (float bad_t : {0.0f, -0.5f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
        double p1[5], p2[5], p3[5];
        std::memcpy(p1, p1_orig, sizeof(p1));
        std::memcpy(p2, p2_orig, sizeof(p2));
        std::memcpy(p3, p3_orig, sizeof(p3));
        CHECK(!c2t_calibrate_chain(5, bad_t, cf_orig, p1, p2, p3, p1, p2, p3),
              "T<=0 / non-finite must return false");
        for (int j = 0; j < 5; ++j) {
            CHECK(p1[j] == p1_orig[j] && p2[j] == p2_orig[j] && p3[j] == p3_orig[j],
                  "T<=0 must leave in-place arrays bit-identical");
        }
        double o1[5]{}, o2[5]{}, o3[5]{};
        CHECK(!c2t_calibrate_chain(5, bad_t, cf_orig, p1_orig, p2_orig, p3_orig, o1, o2, o3),
              "T<=0 out-of-place must return false");
        for (int j = 0; j < 5; ++j) {
            CHECK(o1[j] == p1_orig[j] && o2[j] == p2_orig[j] && o3[j] == p3_orig[j],
                  "T<=0 out-of-place must copy inputs bit-identically");
        }
    }

    // Zero-fork sentinel preservation & use_third=false (in_p3=fork_p3, out_p3=nullptr) with OCO
    {
        const double z_p1[3] = {0.70, 0.60, 0.50};
        const double z_p2[3] = {0.0,  0.20, 0.0};
        const double z_p3[3] = {0.0,  0.0,  0.15};
        double o1[3]{}, o2[3]{}, o3[3]{};
        CHECK(c2t_calibrate_chain(3, 0.7f, nullptr, z_p1, z_p2, z_p3, o1, o2, o3),
              "zero-fork sentinel call succeeds");
        CHECK(o2[0] == 0.0 && o2[2] == 0.0 && o2[1] > 0.0, "p2==0 stays 0.0");
        CHECK(o3[0] == 0.0 && o3[1] == 0.0 && o3[2] > 0.0, "p3==0 stays 0.0");

        // Non-routing single-fork path with OCO-shifted p1/p2 + raw fork_p3 and out_p3=nullptr
        const double oco_p1_sim[3] = {0.80, 0.65, 0.55};
        const double oco_p2_sim[3] = {0.18, 0.25, 0.30};
        const double raw_fork_p3[3] = {0.10, 0.15, 0.20}; // sum > 1.0 intentionally to test clamp
        double o1b[3]{}, o2b[3]{};
        CHECK(c2t_calibrate_chain(3, 0.7f, nullptr, oco_p1_sim, oco_p2_sim, raw_fork_p3, o1b, o2b, nullptr),
              "use_third=false with raw fork_p3 and OCO-shifted p1/p2 succeeds");
        for (int j = 0; j < 3; ++j) {
            CHECK(std::isfinite(o1b[j]) && o1b[j] >= 0.0 && o1b[j] <= 1.0, "oco+raw_p3 o1b valid");
            CHECK(std::isfinite(o2b[j]) && o2b[j] >= 0.0 && o2b[j] <= 1.0 - o1b[j] + 1e-12,
                  "oco+raw_p3 o2b simplex valid");
        }
    }

    // Adversarial NaN / Inf / out-of-range inputs must produce finite [0, 1] simplex outputs
    {
        const double nan_d = std::numeric_limits<double>::quiet_NaN();
        const double inf_d = std::numeric_limits<double>::infinity();
        const float  nan_f = std::numeric_limits<float>::quiet_NaN();
        const float  inf_f = std::numeric_limits<float>::infinity();

        const double adv_p1[5] = {nan_d, inf_d, -inf_d, -0.5, 2.5};
        const double adv_p2[5] = {inf_d, nan_d,  0.9,   -1.0, 1.5};
        const double adv_p3[5] = {-0.2,  1.2,    nan_d,  inf_d, 0.8};
        const float  adv_cf[5] = {nan_f, -inf_f, inf_f, -2.0f, 3.0f};
        double o1[5]{}, o2[5]{}, o3[5]{};
        CHECK(c2t_calibrate_chain(5, 0.7f, adv_cf, adv_p1, adv_p2, adv_p3, o1, o2, o3),
              "adversarial inputs succeed cleanly");
        for (int j = 0; j < 5; ++j) {
            CHECK(std::isfinite(o1[j]) && o1[j] >= 0.0 && o1[j] <= 1.0, "adv o1 finite [0,1]");
            CHECK(std::isfinite(o2[j]) && o2[j] >= 0.0 && o2[j] <= 1.0, "adv o2 finite [0,1]");
            CHECK(std::isfinite(o3[j]) && o3[j] >= 0.0 && o3[j] <= 1.0, "adv o3 finite [0,1]");
            CHECK(o1[j] + o2[j] + o3[j] <= 1.0 + 1e-12, "adv simplex <= 1");
        }
        CHECK(c2t_calibrate_cont(0, nan_d) == 0.0, "cont NaN -> 0");
        CHECK(c2t_calibrate_cont(0, inf_d) == 0.0, "cont Inf -> 0");
        CHECK(c2t_calibrate_cont(0, 0.0) == 0.0, "cont 0 -> 0");
        CHECK(c2t_calibrate_cont(0, -0.5) == 0.0, "cont neg -> 0");
        // Zero raw Markov posterior must stay 0.0 even if nonidentity OCO inflated pre_c2t_cp!
        CHECK(c2t_calibrate_cont_guarded(0, 0.95, 0.0, 0.0001) == 0.0,
              "guarded cont preserves 0.0 cap when raw_markov_cp == 0.0");
        CHECK(c2t_calibrate_cont_guarded(0, 0.95, -0.1, 0.50) == 0.0,
              "guarded cont preserves 0.0 cap when raw_markov_cp < 0.0");
        CHECK(c2t_calibrate_cont_guarded(0, 0.8, 0.8, nan_d) == 0.0, "guarded pre NaN -> 0");
        CHECK(c2t_calibrate_cont_guarded(0, nan_d, 0.7, 0.7) == 0.7, "guarded bad proxy falls back to upper");
        CHECK(c2t_calibrate_cont_guarded(99, 0.8, 0.8, 0.8) > 0.0 &&
              c2t_calibrate_cont_guarded(99, 0.8, 0.8, 0.8) <= 0.8, "guarded clamps large j0 safely");
        CHECK(std::isfinite(c2t_entropy_proxy_3(nan_d, inf_d, -1.0)), "entropy proxy NaN safe");
    }

    // Monotonicity sweep on primary p1 (holding conf=p1, p2=p3=0)
    {
        double prev = -1.0;
        for (int step = 1; step <= 99; ++step) {
            const double p = static_cast<double>(step) / 100.0;
            const double p1[1] = {p};
            const double z[1] = {0.0};
            const float cf[1] = {static_cast<float>(p)};
            double o1[1]{}, o2[1]{}, o3[1]{};
            CHECK(c2t_calibrate_chain(1, 0.7f, cf, p1, z, z, o1, o2, o3), "monotonic sweep");
            CHECK(o1[0] >= prev - 1e-12, "primary calibrated prob must increase monotonically with p1=conf");
            prev = o1[0];
        }
    }
}

void test_frozen_baseline_and_orthogonal_dualconf_c2t() {
    // Prose-like T=0.7 step where raw p1 is overconfident relative to conf
    const int k_neural = 5;
    const float temp = 0.7f;
    const double raw_p1[5] = {0.88, 0.72, 0.65, 0.60, 0.55};
    const double raw_p2[5] = {0.08, 0.14, 0.18, 0.20, 0.18};
    const double raw_p3[5] = {0.02, 0.06, 0.07, 0.08, 0.09};
    const float  confs[5]  = {0.80f, 0.40f, 0.45f, 0.40f, 0.35f};
    // C_0=0.80, C_1=0.32, C_2=0.144 < 0.20 && p1[2]=0.65 < 0.75 -> DualConf cuts at j=2!

    ds41::c1::TreeCostV2Config tv2{};
    tv2.enabled = true;
    ds41::joint_survival::Model joint{};
    joint.enabled = false;

    // Independent hand-computed reference for the frozen legacy stack-v09-r5 (dc=0, c2t=0):
    // reach: r0=1, r1=0.88, r2=0.6336, r3=0.41184, r4=0.247104, r5=0.1359072
    // emit(k): k=0:1.0, k=1:1.88, k=2:2.5136, k=3:2.92544, k=4:3.172544, k=5:3.3084512
    // T(1+k) ms: k=0:21.00, k=1:23.42, k=2:25.89, k=3:27.78, k=4:29.85, k=5:31.77
    // With hurdle=90 tok/s (0.090 tok/ms), score = emit - 0.090 * ms:
    //   k=3, f=0: 2.92544 - 0.090*27.78 = +0.42524
    //   k=4, f=0: 3.172544 - 0.090*29.85 = +0.486044
    //   k=5, f=0: 3.3084512 - 0.090*31.77 = +0.4491512
    // Best fork gain at j=1: 0.88 * 0.14 = 0.1232 < 0.090 * 1.78 = 0.1602 -> F=0!
    // Therefore frozen legacy baseline MUST pick K=4, F=0, total_m=5, emit=3.172544, ms=29.85!

    auto run_planner = [&](bool dc_on, bool c2t_on) -> ds41::routing::Plan {
        double p1[5], p2[5], p3[5];
        std::memcpy(p1, raw_p1, sizeof(p1));
        std::memcpy(p2, raw_p2, sizeof(p2));
        std::memcpy(p3, raw_p3, sizeof(p3));

        DualConfCutoffConfig dc_cfg{};
        dc_cfg.enabled = dc_on;
        int k_avail = k_neural;
        if (dc_cfg.temp_eligible(temp)) {
            k_avail = ds41::routing::dual_conf_prefix_limit(k_neural, confs, p1, dc_cfg);
        }
        if (c2t_on) {
            (void)c2t_calibrate_chain(k_neural, temp, confs, p1, p2, p3, p1, p2, p3);
        }
        ds41::routing::Planner planner{};
        planner.prepare(k_avail, p1, p2, p3, joint);
        planner.budget = {8, 1, 0};
        planner.cost_v2 = tv2;
        planner.hurdle = ds41::top16_bayes::RenewalRate::from(90.0f, 1000000);
        return planner.plan();
    };

    const auto plan_00 = run_planner(false, false);
    const auto plan_10 = run_planner(true,  false);
    const auto plan_01 = run_planner(false, true);
    const auto plan_11 = run_planner(true,  true);

    // Verify exact match against hand-computed frozen legacy baseline
    CHECK(plan_00.K == 4 && plan_00.F == 0 && plan_00.total_m == 5,
          "Default-OFF must match frozen legacy baseline K=4, F=0, M=5");
    CHECK_NEAR(plan_00.expected_emit, 3.172544, 1e-5, "Frozen legacy baseline expected_emit");
    CHECK_NEAR(plan_00.expected_ms,   29.85,    1e-4, "Frozen legacy baseline expected_ms");

    // DualConf=1 must cut to K <= 2
    CHECK(plan_10.K <= 2, "DualConf=1 must enforce prefix limit K <= 2");
    CHECK(plan_11.K <= 2, "DualConf=1 + C2T=1 must enforce DualConf prefix limit K <= 2");
    // C2T=1 without DualConf must prune overconfident prose chain compared to raw 00
    CHECK(plan_01.expected_emit < plan_00.expected_emit,
          "C2T=1 must lower overconfident T=0.7 prose expected_emit");
    CHECK(plan_01.K < plan_00.K,
          "C2T=1 must prune overconfident T=0.7 prose chain strictly below K=4");

    // Stateless determinism check across interleaved heterogeneous calls
    double a1[5], a2[5], a3[5], b1[5], b2[5], b3[5];
    c2t_calibrate_chain(5, 0.7f, confs, raw_p1, raw_p2, raw_p3, a1, a2, a3);
    {
        const double other_p1[4] = {0.3, 0.4, 0.5, 0.6};
        const double other_p2[4] = {0.2, 0.2, 0.2, 0.2};
        double tmp1[4], tmp2[4];
        c2t_calibrate_chain(4, 1.0f, nullptr, other_p1, other_p2, nullptr, tmp1, tmp2, nullptr);
    }
    c2t_calibrate_chain(5, 0.7f, confs, raw_p1, raw_p2, raw_p3, b1, b2, b3);
    CHECK(std::memcmp(a1, b1, sizeof(a1)) == 0 &&
          std::memcmp(a2, b2, sizeof(a2)) == 0 &&
          std::memcmp(a3, b3, sizeof(a3)) == 0,
          "Stateless helper determinism");
}

void test_shared_gumbel_tree_verifier_fixture() {
    // Real context-dependent Shared-Gumbel verification fixture:
    // Each target node at (pos, prefix_hash) computes its OWN target logits and
    // draws argmax_v (log p(v | prefix_hash) + G(seed, pos, v)).
    // The tree verifier executes ALL planned tree rows (root + K primary + optional
    // fork sibling + optional continuation), verifies each token against its parent's
    // real Shared-Gumbel draw, and advances strictly along the verified branch.
    // We verify that (dc=0,c2t=0), (dc=1,c2t=0), (dc=0,c2t=1), (dc=1,c2t=1) ALL emit
    // bit-identical sequences matching the unspeculated K=0 target baseline, AND that
    // primary accept, sibling fork recovery, and continuation recovery all actually fire!
    constexpr int kSeqLen = 32;
    constexpr int kVocab = 12;
    const uint64_t seed = 0xC27BEEF123456789ULL;

    auto mix_prefix = [](uint64_t h, int tok) -> uint64_t {
        return (h ^ static_cast<uint64_t>(tok + 0x9E3779B9u)) * 0xBF58476D1CE4E5B9ULL;
    };

    auto target_draw = [&](uint64_t prefix_h, int pos) -> int {
        int best_v = 0;
        double best_sc = -1e30;
        for (int v = 0; v < kVocab; ++v) {
            const uint64_t lh = mix_prefix(prefix_h ^ (static_cast<uint64_t>(pos) * 1315423911ULL), v);
            const double logp = -0.45 * static_cast<double>((lh >> 40) % static_cast<uint64_t>(kVocab));
            const uint64_t gh = (seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) ^
                                 (static_cast<uint64_t>(v) * 0xBF58476D1CE4E5B9ULL)) * 0x94D049BB133111EBULL;
            const double u = static_cast<double>((gh >> 11) + 1ULL) / static_cast<double>(1ULL << 53);
            const double g = -std::log(-std::log(u));
            if (logp + g > best_sc) {
                best_sc = logp + g;
                best_v = v;
            }
        }
        return best_v;
    };

    // Unspeculated K=0 ground-truth target trajectory
    std::vector<int> k0_baseline;
    k0_baseline.reserve(kSeqLen);
    {
        uint64_t h = 0xCAFEBABE12345678ULL;
        for (int pos = 0; pos < kSeqLen; ++pos) {
            const int tok = target_draw(h, pos);
            k0_baseline.push_back(tok);
            h = mix_prefix(h, tok);
        }
    }

    struct TreeRunResult {
        std::vector<int> tokens;
        int sib_recoveries  = 0;
        int cont_recoveries = 0;
    };

    auto run_spec_tree = [&](bool dc_on, bool c2t_on) -> TreeRunResult {
        TreeRunResult res{};
        res.tokens.reserve(kSeqLen);
        ds41::c1::TreeCostV2Config tv2{};
        tv2.enabled = true;
        ds41::joint_survival::Model joint{};
        joint.enabled = false;
        DualConfCutoffConfig dc_cfg{};
        dc_cfg.enabled = dc_on;

        uint64_t prefix_h = 0xCAFEBABE12345678ULL;
        int pos = 0;
        int step_idx = 0;
        while (pos < kSeqLen) {
            const int cur_step = step_idx++;
            const int k_neural = std::min(5, kSeqLen - pos - 1);
            if (k_neural <= 0) {
                const int tok = target_draw(prefix_h, pos++);
                res.tokens.push_back(tok);
                prefix_h = mix_prefix(prefix_h, tok);
                continue;
            }

            // Build causal draft tree proposals (intentionally mixing primary hits,
            // fork-sibling hits, and continuation hits across steps).
            int32_t prim_tok[5]{}, sib_tok[5]{}, sib2_tok[5]{};
            double p1[5]{}, p2[5]{}, p3[5]{};
            float cf[5]{};
            uint64_t h_sim = prefix_h;
            for (int j = 0; j < k_neural; ++j) {
                const int true_tok = target_draw(h_sim, pos + j);
                if (j == 0 && (cur_step % 2 == 1)) {
                    // Force primary miss + rank-1 fork hit at depth 0
                    prim_tok[j] = (true_tok + 1) % kVocab;
                    sib_tok[j]  = true_tok;
                    sib2_tok[j] = (true_tok + 2) % kVocab;
                    p1[j] = 0.50; p2[j] = 0.44; p3[j] = 0.04; cf[j] = 0.55f;
                } else {
                    prim_tok[j] = (j % 2 == 0) ? true_tok : ((true_tok + 1) % kVocab);
                    sib_tok[j]  = true_tok;
                    sib2_tok[j] = (true_tok + 3) % kVocab;
                    p1[j] = 0.85 - 0.11 * j;
                    p2[j] = 0.09 + 0.02 * j;
                    p3[j] = 0.03 + 0.01 * j;
                    cf[j] = static_cast<float>(0.78 - 0.13 * j);
                }
                h_sim = mix_prefix(h_sim, prim_tok[j]);
            }

            // First continuation proposal for depth-0 rank-1 sibling
            const uint64_t h_sib0 = mix_prefix(prefix_h, sib_tok[0]);
            const int32_t cont0_tok = target_draw(h_sib0, pos + 1);
            double cont0_p = 0.88;
            const double raw_cont0_p = cont0_p;

            double pre_p1[5];
            std::memcpy(pre_p1, p1, sizeof(pre_p1));

            int k_avail = k_neural;
            if (dc_cfg.temp_eligible(0.7f)) {
                k_avail = ds41::routing::dual_conf_prefix_limit(k_neural, cf, p1, dc_cfg);
            }
            if (c2t_on) {
                c2t_calibrate_chain(k_neural, 0.7f, cf, p1, p2, p3, p1, p2, p3);
                if (k_neural >= 2) {
                    cont0_p = c2t_calibrate_cont_guarded(0, pre_p1[1], raw_cont0_p, cont0_p);
                }
            }

            ds41::routing::Planner planner{};
            planner.prepare(k_avail, p1, p2, p3, joint);
            planner.budget = {8, 1, 0};
            planner.cost_v2 = tv2;
            planner.hurdle = ds41::top16_bayes::RenewalRate::from(90.0f, 1000000);
            ds41::c1_dink::Rollout y{0, (k_avail >= 2) ? 1 : 0, {static_cast<float>(cont0_p), 0.0f}, 0};
            const auto plan = planner.plan(y, nullptr, true);

            // Materialize ALL planned verify rows (root + K primary + fork + optional cont)
            // and sample every row's Shared-Gumbel target token from its true tree prefix,
            // then pass the materialized row draws into the production verify_ytree_step_from_sampled()!
            int32_t sampled_rows[8]{};
            uint64_t row_prefix_h[8]{};
            int32_t total_m = 0;

            row_prefix_h[0] = prefix_h;
            sampled_rows[0] = target_draw(row_prefix_h[0], pos);
            total_m = 1;
            for (int j = 0; j < plan.K; ++j) {
                row_prefix_h[total_m] = mix_prefix(row_prefix_h[j], prim_tok[j]);
                sampled_rows[total_m] = target_draw(row_prefix_h[total_m], pos + j + 1);
                ++total_m;
            }

            int32_t fork_active = 0;
            int32_t fork_depths[4]{};
            int32_t fork_alt_toks[4]{};
            int32_t fork_lens[4]{};
            int32_t fork_batch_rows[4]{};
            int32_t fork0_cont_toks[2] = {-1, -1};

            if (plan.F > 0 && plan.fork_depth[0] >= 0 && plan.fork_depth[0] < plan.K) {
                const int32_t fd = plan.fork_depth[0];
                const int32_t fr = plan.fork_rank[0];
                const int32_t alt = (fr == 2) ? sib2_tok[fd] : sib_tok[fd];
                const int32_t flen = (fd == 0 && fr == 1 && plan.fork_len[0] >= 2) ? 2 : 1;
                fork_depths[0]     = fd;
                fork_alt_toks[0]   = alt;
                fork_lens[0]       = flen;
                fork_batch_rows[0] = total_m;
                fork_active        = 1;

                // Fork root row
                row_prefix_h[total_m] = mix_prefix(row_prefix_h[fd], alt);
                sampled_rows[total_m] = target_draw(row_prefix_h[total_m], pos + fd + 1);
                ++total_m;

                // Optional continuation row
                if (flen >= 2) {
                    fork0_cont_toks[0] = cont0_tok;
                    row_prefix_h[total_m] = mix_prefix(row_prefix_h[total_m - 1], cont0_tok);
                    sampled_rows[total_m] = target_draw(row_prefix_h[total_m], pos + fd + 2);
                    ++total_m;
                }
            }

            const auto ver = ds41::ytree_p28a::verify_ytree_step_from_sampled(
                sampled_rows, total_m, pos, plan.K, prim_tok,
                fork_active, fork_depths, fork_alt_toks, fork_lens, fork_batch_rows,
                fork0_cont_toks, kSeqLen - pos, /*eos_token_id=*/-1);
            CHECK(ver.emitted_count >= 1, "verify_ytree_step_from_sampled emitted >= 1 token");
            if (ver.took_sibling) ++res.sib_recoveries;
            if (ver.win_fork_kv_len >= 2) ++res.cont_recoveries;

            for (int e = 0; e < ver.emitted_count; ++e) {
                res.tokens.push_back(ver.emitted_tokens[e]);
                prefix_h = mix_prefix(prefix_h, ver.emitted_tokens[e]);
                ++pos;
            }
        }
        return res;
    };

    const auto r00 = run_spec_tree(false, false);
    const auto r10 = run_spec_tree(true,  false);
    const auto r01 = run_spec_tree(false, true);
    const auto r11 = run_spec_tree(true,  true);

    CHECK(r00.tokens == k0_baseline, "dc=0 c2t=0 matches K=0 Shared-Gumbel baseline");
    CHECK(r10.tokens == k0_baseline, "dc=1 c2t=0 matches K=0 Shared-Gumbel baseline");
    CHECK(r01.tokens == k0_baseline, "dc=0 c2t=1 matches K=0 Shared-Gumbel baseline");
    CHECK(r11.tokens == k0_baseline, "dc=1 c2t=1 matches K=0 Shared-Gumbel baseline");
    CHECK(r01.sib_recoveries > 0 && r11.sib_recoveries > 0,
          "C2T=1 actually exercised fork sibling recovery via verify_ytree_step_from_sampled");
    CHECK(r01.cont_recoveries > 0 && r11.cont_recoveries > 0,
          "C2T=1 actually exercised continuation recovery via verify_ytree_step_from_sampled");
}

void test_cpu_overhead_diagnostic() {
    const double in_p1[5] = {0.88, 0.72, 0.65, 0.60, 0.55};
    const double in_p2[5] = {0.08, 0.14, 0.18, 0.20, 0.18};
    const double in_p3[5] = {0.02, 0.06, 0.07, 0.08, 0.09};
    const float  confs[5] = {0.80f, 0.40f, 0.45f, 0.40f, 0.35f};
    double o1[5]{}, o2[5]{}, o3[5]{};
    volatile double sink = 0.0;

    constexpr int kIters = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        c2t_calibrate_chain(5, 0.7f, confs, in_p1, in_p2, in_p3, o1, o2, o3);
        sink += o1[0] + o2[1] + o3[2];
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    CHECK(std::isfinite(sink), "benchmark sink finite");
    std::printf("  [Perf]   c2t_calibrate_chain(k=5) = %.1f ns/step (%.6f ms)\n", ns, ns * 1e-6);
}

} // namespace

int main() {
    test_layout_env_and_startup_agreement();
    test_python_parity_golden_vectors();
    test_t0_passthrough_and_edge_safety();
    test_frozen_baseline_and_orthogonal_dualconf_c2t();
    test_shared_gumbel_tree_verifier_fixture();
    test_cpu_overhead_diagnostic();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: test_c2t_calibrator_host (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_c2t_calibrator_host (30-param 120B C2T calibrator, <1e-6 Python parity, T=0 invariant, StartupAgreement, Shared-Gumbel TVD=0)\n");
    return 0;
}
