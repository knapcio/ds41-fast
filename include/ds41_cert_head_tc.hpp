#pragma once

// ============================================================================
// include/ds41_cert_head_tc.hpp — Pass 17C Certified LM Head Math & Primitives
//
// 100% 0-ULP Bit-Exact (`BINV=1`, CUDA-Graph safe, 0 B extra RAM):
//   1. Exact Integer-Philox Gumbel Upper/Lower Bound Screen:
//      Eliminates 100% of FP64 `log()` calls in Pass 1 (1/64 rate on GB10!).
//      Proven mathematically `g_lb <= -log(-log((b+0.5)/2^52)) <= g_ub` for
//      ALL 2^52 integers `b in [0, 2^52 - 1]`.
//   2. Pure-FP32 Directed-Rounding Score Interval Bounds (`score_bounds_f32`):
//      Eliminates all per-vocab FP64 arithmetic in Pass 1 while preserving
//      100% mathematical soundness against FP64 `fma(y_ref, inv_t, g_exact)`.
//   3. Exact Lossless 2-Plane Split-Nibble INT8 Bijection (`hi4`, `lo4`):
//      Splits `w in [-128, +127]` IN-PLACE into two 4-bit planes:
//        u = uint8_t(w) ^ 0x80   (w + 128 in [0, 255])
//        hi4 = u >> 4  in [0, 15] -> hi4_q = 2*hi4 - 15 in {-15,-13,...,+15} (scale 8*s)
//        lo4 = u & 0xF in [0, 15] -> lo4_q = lo4 - 8    in {-8,-7,...,+7}    (scale 1*s)
//      Identity: `8 * hi4_q + lo4_q == w` EXACTLY for ALL 256 int8 values!
//      Both `hi4_q` and `lo4_q` convert to BF16 with 0-ULP rounding error!
//   4. Higham Certification Bounds for TC-INT8 (`row_bound`), Stage-1 `hi4`
//      (`row_bound_hi4`), and Stage-2 `lo4` refinement (`row_bound_stage2`).
// ============================================================================

#include "ds41_pb_cert_bv.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDACC__)
#define DS41_P17C_HD __host__ __device__ __forceinline__
#else
#define DS41_P17C_HD inline
#endif

namespace ds41::cert_p17c {

// The R1 allocation owns this slab on both sides. Right-align R1 so a
// single readback covers just the live (large) R1 records, results and flag.
// The upload starts at the same flag, resetting both uncertainty fields.
struct BlockVerifyMetaSlab {
    static constexpr int rows = pb_cert::kMaxSupportedM;
    static constexpr int items = rows + 16;
    pb_cert::DevicePbCertR1Slot r1[rows];
    pb_cert::DevicePbCertBvResult results[rows];
    int32_t any_uncert;
    uint8_t uncert_row_mask[rows];

    double row_inv_tp[rows];
    int32_t row_draft_tok[rows], row_sam_tok[rows];
    int32_t t_row[rows], d_row[rows], tok_ids[rows], sam_tok[rows];
    uint8_t sam_kind[rows];
    double inv_tp[rows], inv_tq[rows], sam_alpha[rows];

    uint64_t slot_seeds[rows], slot_base_pos[rows];
    int32_t slot_k[rows], slot_draft_off[rows], slot_item_off[rows];
    int32_t slot_fork_item_idx[rows], slot_fork_depth[rows], slot_fork_alt_tok[rows];

    int32_t r2_t_row[items], r2_d_row[items], r2_sam_tok[items];
    uint8_t r2_sam_kind[items];
    double r2_inv_tp[items], r2_inv_tq[items], r2_sam_alpha[items];
    uint64_t seeds[items], pos[items];

    struct Hfd {
        int32_t slot_ids[rows], v_off[rows], d_off[rows], k_neural[rows];
        double inv_tp[rows], inv_tq[rows];
    } hfd;

    static constexpr size_t upload_offset() { return offsetof(BlockVerifyMetaSlab, any_uncert); }
    static constexpr size_t download_offset(int n) { return (rows - n) * sizeof(r1[0]); }
    static constexpr size_t download_bytes(int n) {
        return upload_offset() + sizeof(any_uncert) - download_offset(n);
    }

    // Also used for the ordinary verifier's separate arrays. HFD learns only
    // from the leading neural proposals, stopping at the first point mass.
    template<class Meta, class SlotReq>
    static bool pack_hfd(Meta& meta, const SlotReq* slots, int n, int max_slots,
                         int key_rows, int draft_rows) noexcept {
        if (!slots || n <= 0 || key_rows <= 0 || draft_rows <= 0) return false;
        if constexpr (std::is_same_v<Meta, Hfd>) {
            if (n > rows) return false;
        }
        bool any = false;
        const int cap = std::min(key_rows, draft_rows);
        for (int s = 0; s < n; ++s) {
            const auto& req = slots[s];
            if (req.k_slot > bverify::kBvMaxK) return false;
            int k = 0;
            while (k < req.k_slot && req.sam_kind[k] != 2u) ++k;
            meta.slot_ids[s] = -1;
            meta.k_neural[s] = 0;
            if (k == 0 || req.slot_id < 0 || req.slot_id >= max_slots ||
                req.draft_row_offset < 0 || req.draft_row_offset > cap - k ||
                !std::isfinite(req.target_temp) || req.target_temp <= 0.0f ||
                !std::isfinite(req.draft_temp) || req.draft_temp <= 0.0) continue;
            meta.slot_ids[s] = req.slot_id;
            meta.v_off[s] = req.verify_row_offset;
            meta.d_off[s] = req.draft_row_offset;
            meta.k_neural[s] = k;
            meta.inv_tp[s] = 1.0 / static_cast<double>(req.target_temp);
            meta.inv_tq[s] = 1.0 / static_cast<double>(req.draft_temp);
            any = true;
        }
        return any;
    }

    // SlotReq is the runtime's BlockVerifySlotReq. Keep the packer host-testable.
    template<class SlotReq>
    bool pack(const SlotReq* slots, int n, int m, int drafts, int count) noexcept {
        if (!slots || n <= 0 || n > rows || m <= 0 || m > rows ||
            drafts <= 0 || drafts > rows || count <= 0 || count > items) return false;
        any_uncert = 0;
        std::fill_n(uncert_row_mask, m, uint8_t{0});
        std::fill_n(row_inv_tp, m, 1.0);
        std::fill_n(row_draft_tok, m, -1);
        std::fill_n(row_sam_tok, m, -1);
        int d = 0, i = 0;
        auto append = [&](const SlotReq& req, int depth, int t, int q, uint8_t kind,
                          int tok, double alpha) {
            if (i >= count || t < 0 || t >= m) return false;
            const double tp = 1.0 / static_cast<double>(req.target_temp);
            row_inv_tp[t] = tp;
            r2_t_row[i] = t;
            r2_d_row[i] = q;
            r2_sam_kind[i] = kind;
            r2_sam_tok[i] = tok;
            r2_sam_alpha[i] = alpha;
            r2_inv_tp[i] = tp;
            r2_inv_tq[i] = std::isfinite(req.draft_temp) && req.draft_temp > 0.0
                ? 1.0 / static_cast<double>(req.draft_temp) : tp;
            seeds[i] = req.seed;
            pos[i++] = req.base_pos + static_cast<uint64_t>(depth);
            return true;
        };
        for (int s = 0; s < n; ++s) {
            const auto& req = slots[s];
            if (req.k_slot <= 0 || req.k_slot > bverify::kBvMaxK || req.k_slot > drafts - d ||
                req.verify_row_offset < 0 || req.verify_row_offset >= m - req.k_slot) return false;
            slot_seeds[s] = req.seed;
            slot_base_pos[s] = req.base_pos;
            slot_k[s] = req.k_slot;
            slot_draft_off[s] = d;
            slot_item_off[s] = i;
            slot_fork_item_idx[s] = -1;
            slot_fork_depth[s] = req.fork_depth;
            slot_fork_alt_tok[s] = req.fork_alt_tok;
            for (int j = 0; j < req.k_slot; ++j, ++d) {
                const int t = req.verify_row_offset + j;
                t_row[d] = t;
                d_row[d] = req.sam_kind[j] == 2u ? -2 : req.draft_row_offset + j;
                tok_ids[d] = row_draft_tok[t] = req.draft_tokens[j];
                sam_kind[d] = req.sam_kind[j];
                sam_tok[d] = req.sam_tok[j];
                sam_alpha[d] = req.sam_alpha[j];
                if (sam_kind[d] && sam_tok[d] >= 0) row_sam_tok[t] = sam_tok[d];
                if (!append(req, j, t, d_row[d], sam_kind[d], sam_tok[d], sam_alpha[d])) return false;
                inv_tp[d] = r2_inv_tp[i - 1];
                inv_tq[d] = r2_inv_tq[i - 1];
            }
            if (!append(req, req.k_slot, req.verify_row_offset + req.k_slot, -1, 0, -1, 0.0)) return false;
        }
        // Sibling bonuses follow every primary chain and its bonus.
        for (int s = 0; s < n; ++s) {
            const auto& req = slots[s];
            if (req.fork_sib_row < 0) continue;
            if (req.fork_depth < 0 || req.fork_depth >= req.k_slot) return false;
            slot_fork_item_idx[s] = i;
            if (!append(req, req.fork_depth + 1, req.fork_sib_row, -1, 0, -1, 0.0)) return false;
        }
        return d == drafts && i == count;
    }
};
static_assert(std::is_standard_layout_v<BlockVerifyMetaSlab> &&
              std::is_trivially_copyable_v<BlockVerifyMetaSlab>);
static_assert(offsetof(BlockVerifyMetaSlab, r1) == 0);

inline constexpr uint64_t kMask52 = (1ULL << 52) - 1ULL;
inline constexpr double   kInv2p52 = 1.0 / 4503599627370496.0;
// Exact max Gumbel over 52-bit grid: -log(-log(1 - 2^-53)) = 36.7368005696771...
inline constexpr float    kGumbelMax52Ub = 36.73684f;
inline constexpr float    kGumbelMax52Lb = 36.73676f;
// Higham gamma_K for K = 5120 in IEEE-754 FP32 (u = 2^-24): K*u / (1 - K*u) = 3.05269e-4
inline constexpr double   kGamma5120F32  = 3.0527e-4;
// Extra relative safety term on row_bound_hi4 when combining hi4 + lo4 in Stage 2:
// bounds `(gamma_K + 2*u_32) * sc * ||lo4 - 8||_2` since `row_bound_hi4 >= sc * ||lo4 - 8||_2`.
inline constexpr float    kStage2Lo4Eps  = 3.5e-4f;

// Exact Philox4x32-10 52-bit integer generator (bit-identical to ds41_sampler.hpp)
DS41_P17C_HD uint64_t philox_bits52(uint64_t seed, uint64_t pos, uint32_t token_id) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = token_id;
    uint32_t c1 = static_cast<uint32_t>(pos);
    uint32_t c2 = static_cast<uint32_t>(pos >> 32);
    uint32_t c3 = 0x44533431u; // "DS41"
#if defined(__CUDA_ARCH__)
    #pragma unroll
#endif
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = static_cast<uint64_t>(0xD2511F53u) * c0;
        const uint64_t p1  = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return ((static_cast<uint64_t>(c0) << 20) ^ (c1 & 0xFFFFFu)) & kMask52;
}

DS41_P17C_HD double gumbel_exact_from_bits52(uint64_t bits52) noexcept {
    const double u = (static_cast<double>(bits52 & kMask52) + 0.5) * kInv2p52;
    return -std::log(-std::log(u));
}

DS41_P17C_HD int clz64_nonzero(uint64_t x) noexcept {
#if defined(__CUDA_ARCH__)
    return __clzll(static_cast<long long>(x));
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    uint64_t bit = 1ULL << 63;
    while ((x & bit) == 0ULL) { ++n; bit >>= 1; }
    return n;
#endif
}

// Exact Integer-Philox Gumbel bounds `[g_lb, g_ub]` with ZERO `log()` calls!
// Proven `g_lb <= -log(-log((bits52 + 0.5) / 2^52)) <= g_ub` for ALL `bits52 in [0, 2^52 - 1]`:
//   - Bulk `top8 = bits52 >> 44 < 248` (96.875%): 1 LUT load (gap 0.011..0.134)
//   - High tail `top8 >= 248` (3.125%, u >= 0.96875): `clz64(q)` + 6-bit LUT (gap <= 0.032)
DS41_P17C_HD void gumbel_bounds_from_bits52(
    uint64_t bits52,
    float& g_lb_out,
    float& g_ub_out
) noexcept {
    static constexpr float kLinUb[248] = {
        -1.71290863f, -1.57937717f, -1.49211192f, -1.42522657f, -1.3700788f, -1.32264686f, -1.28071034f, -1.24290502f,
        -1.20832908f, -1.1763531f, -1.1465193f, -1.11848342f, -1.09197986f, -1.06679893f, -1.04277205f, -1.01976144f,
        -0.997653127f, -0.97635144f, -0.95577544f, -0.935855746f, -0.916532695f, -0.897754371f, -0.879475296f, -0.861655533f,
        -0.844259739f, -0.827256262f, -0.810617089f, -0.794316828f, -0.778332651f, -0.762643933f, -0.747231901f, -0.732079387f,
        -0.717170715f, -0.702491641f, -0.688028872f, -0.673770308f, -0.659704566f, -0.645821333f, -0.632110894f, -0.618564188f,
        -0.605172813f, -0.591929018f, -0.578825355f, -0.565854907f, -0.553011298f, -0.540288329f, -0.527680337f, -0.515181899f,
        -0.502787828f, -0.490493387f, -0.478293896f, -0.466185004f, -0.454162598f, -0.442222714f, -0.430361599f, -0.418575704f,
        -0.406861544f, -0.395215929f, -0.38363567f, -0.372117788f, -0.36065942f, -0.349257797f, -0.337910265f, -0.326614261f,
        -0.315367341f, -0.304167151f, -0.293011367f, -0.281897783f, -0.270824313f, -0.259788841f, -0.2487894f, -0.237824023f,
        -0.226890847f, -0.21598804f, -0.205113813f, -0.194266438f, -0.183444262f, -0.172645599f, -0.161868885f, -0.151112542f,
        -0.140375033f, -0.129654884f, -0.118950628f, -0.108260825f, -0.0975840837f, -0.0869190097f, -0.0762642622f, -0.0656185076f,
        -0.0549804345f, -0.0443487614f, -0.0337222107f, -0.0230995398f, -0.0124795064f, -0.00186089217f, 0.00875750836f, 0.0193768889f,
        0.029998431f, 0.0406233035f, 0.0512526706f, 0.0618876815f, 0.0725294799f, 0.0831792057f, 0.0938379914f, 0.104506955f,
        0.115187228f, 0.125879928f, 0.136586159f, 0.147307038f, 0.158043683f, 0.16879721f, 0.179568708f, 0.190359324f,
        0.201170161f, 0.212002322f, 0.222856954f, 0.233735174f, 0.2446381f, 0.255566895f, 0.266522676f, 0.27750662f,
        0.288519889f, 0.299563617f, 0.310638994f, 0.321747243f, 0.332889557f, 0.344067097f, 0.355281144f, 0.366532922f,
        0.377823681f, 0.389154673f, 0.400527239f, 0.411942631f, 0.42340219f, 0.434907258f, 0.446459204f, 0.4580594f,
        0.469709247f, 0.481410205f, 0.493163675f, 0.504971206f, 0.516834259f, 0.528754413f, 0.540733159f, 0.552772164f,
        0.56487298f, 0.577037394f, 0.589267015f, 0.601563573f, 0.613928854f, 0.626364708f, 0.638872921f, 0.651455462f,
        0.664114296f, 0.676851332f, 0.689668655f, 0.702568352f, 0.715552568f, 0.728623569f, 0.741783559f, 0.755034864f,
        0.768379927f, 0.781821132f, 0.795361042f, 0.80900234f, 0.822747588f, 0.836599648f, 0.850561321f, 0.864635527f,
        0.878825366f, 0.893133879f, 0.907564402f, 0.922120154f, 0.936804652f, 0.951621532f, 0.966574371f, 0.981667042f,
        0.996903539f, 1.01228797f, 1.02782452f, 1.04351759f, 1.05937195f, 1.07539213f, 1.09158337f, 1.10795045f,
        1.12449908f, 1.14123476f, 1.15816307f, 1.17529047f, 1.1926229f, 1.21016729f, 1.22793031f, 1.24591935f,
        1.2641418f, 1.28260577f, 1.30131948f, 1.32029152f, 1.33953106f, 1.35904789f, 1.37885177f, 1.39895356f,
        1.41936445f, 1.44009602f, 1.4611609f, 1.4825722f, 1.50434387f, 1.52649057f, 1.54902792f, 1.57197249f,
        1.59534204f, 1.61915517f, 1.64343202f, 1.6681937f, 1.69346321f, 1.71926475f, 1.74562466f, 1.77257097f,
        1.80013371f, 1.82834566f, 1.85724187f, 1.88686037f, 1.91724241f, 1.9484328f, 1.98048043f, 2.0134387f,
        2.0473659f, 2.08232617f, 2.11839008f, 2.15563607f, 2.19415045f, 2.23402977f, 2.2753818f, 2.31832743f,
        2.36300302f, 2.4095633f, 2.45818424f, 2.50906801f, 2.56244755f, 2.61859369f, 2.67782378f, 2.74051309f,
        2.80710888f, 2.87815213f, 2.95430326f, 3.0363822f, 3.12542295f, 3.22275543f, 3.33013177f, 3.44992352f
    };
    static constexpr float kLinLb[248] = {
        -3.6037991f, -1.71294868f, -1.57941723f, -1.49215198f, -1.4252665f, -1.37011886f, -1.32268691f, -1.28075027f,
        -1.24294496f, -1.20836902f, -1.17639315f, -1.14655924f, -1.11852336f, -1.0920198f, -1.06683886f, -1.04281199f,
        -1.0198015f, -0.997693121f, -0.976391435f, -0.955815434f, -0.935895741f, -0.91657269f, -0.897794366f, -0.87951529f,
        -0.861695528f, -0.844299734f, -0.827296317f, -0.810657084f, -0.794356823f, -0.778372645f, -0.762683928f, -0.747271895f,
        -0.732119381f, -0.71721077f, -0.702531636f, -0.688068926f, -0.673810303f, -0.659744561f, -0.645861328f, -0.632150888f,
        -0.618604183f, -0.605212867f, -0.591969013f, -0.578865349f, -0.565894902f, -0.553051293f, -0.540328324f, -0.527720332f,
        -0.515221894f, -0.502827883f, -0.490533382f, -0.47833389f, -0.466224998f, -0.454202592f, -0.442262709f, -0.430401593f,
        -0.418615699f, -0.406901568f, -0.395255923f, -0.383675665f, -0.372157782f, -0.360699415f, -0.349297792f, -0.337950259f,
        -0.326654255f, -0.315407336f, -0.304207146f, -0.293051362f, -0.281937808f, -0.270864308f, -0.259828836f, -0.248829395f,
        -0.237864032f, -0.226930842f, -0.216028035f, -0.205153808f, -0.194306448f, -0.183484256f, -0.172685608f, -0.16190888f,
        -0.151152536f, -0.140415043f, -0.129694894f, -0.11899063f, -0.108300827f, -0.0976240784f, -0.0869590119f, -0.0763042644f,
        -0.0656585097f, -0.0550204366f, -0.0443887599f, -0.0337622128f, -0.0231395401f, -0.0125195058f, -0.00190089224f, 0.00871750806f,
        0.0193368886f, 0.0299584307f, 0.0405833051f, 0.0512126721f, 0.061847683f, 0.0724894851f, 0.0831392109f, 0.0937979892f,
        0.10446696f, 0.115147226f, 0.125839919f, 0.13654615f, 0.147267029f, 0.158003688f, 0.1687572f, 0.179528713f,
        0.19031933f, 0.201130152f, 0.211962327f, 0.222816959f, 0.233695164f, 0.244598106f, 0.2555269f, 0.266482681f,
        0.277466625f, 0.288479865f, 0.299523622f, 0.310598999f, 0.321707249f, 0.332849532f, 0.344027102f, 0.35524115f,
        0.366492927f, 0.377783686f, 0.389114678f, 0.400487244f, 0.411902636f, 0.423362195f, 0.434867263f, 0.446419209f,
        0.458019406f, 0.469669253f, 0.481370211f, 0.49312368f, 0.504931211f, 0.516794264f, 0.528714359f, 0.540693164f,
        0.55273217f, 0.564832985f, 0.576997399f, 0.589226961f, 0.601523578f, 0.61388886f, 0.626324713f, 0.638832927f,
        0.651415467f, 0.664074302f, 0.676811337f, 0.689628661f, 0.702528358f, 0.715512574f, 0.728583574f, 0.741743565f,
        0.754994869f, 0.768339872f, 0.781781137f, 0.795321047f, 0.808962345f, 0.822707593f, 0.836559653f, 0.850521326f,
        0.864595532f, 0.878785372f, 0.893093884f, 0.907524347f, 0.922080159f, 0.936764657f, 0.951581538f, 0.966534376f,
        0.981627047f, 0.996863544f, 1.01224792f, 1.02778447f, 1.04347765f, 1.05933189f, 1.07535219f, 1.09154332f,
        1.10791051f, 1.12445915f, 1.1411947f, 1.15812314f, 1.17525041f, 1.19258296f, 1.21012723f, 1.22789025f,
        1.24587929f, 1.26410186f, 1.28256583f, 1.30127943f, 1.32025146f, 1.33949113f, 1.35900784f, 1.37881184f,
        1.39891362f, 1.4193244f, 1.44005597f, 1.46112096f, 1.48253226f, 1.50430381f, 1.52645051f, 1.54898787f,
        1.57193255f, 1.5953021f, 1.61911523f, 1.64339197f, 1.66815376f, 1.69342315f, 1.71922481f, 1.74558473f,
        1.77253091f, 1.80009377f, 1.8283056f, 1.85720181f, 1.88682032f, 1.91720235f, 1.94839287f, 1.9804405f,
        2.01339865f, 2.04732585f, 2.08228612f, 2.11835003f, 2.15559602f, 2.19411039f, 2.23398972f, 2.27534175f,
        2.31828737f, 2.36296296f, 2.40952325f, 2.45814419f, 2.50902796f, 2.56240749f, 2.61855388f, 2.67778397f,
        2.74047303f, 2.80706882f, 2.87811208f, 2.95426321f, 3.03634214f, 3.1253829f, 3.22271562f, 3.33009171f
    };
    static constexpr float kTailUb[64] = {
        0.000199999995f, -0.0153041864f, -0.0305716582f, -0.0456095375f, -0.0604246221f, -0.0750234202f, -0.0894121602f, -0.103596792f,
        -0.117583036f, -0.131376356f, -0.14498201f, -0.158405036f, -0.171650261f, -0.184722334f, -0.197625741f, -0.210364774f,
        -0.222943544f, -0.235366076f, -0.247636169f, -0.259757519f, -0.271733701f, -0.283568174f, -0.295264214f, -0.306825042f,
        -0.318253726f, -0.329553276f, -0.340726584f, -0.351776421f, -0.362705499f, -0.373516411f, -0.384211689f, -0.394793808f,
        -0.405265123f, -0.415627897f, -0.425884396f, -0.436036766f, -0.446087092f, -0.456037432f, -0.465889722f, -0.4756459f,
        -0.485307813f, -0.494877279f, -0.504356027f, -0.513745725f, -0.523048162f, -0.532264769f, -0.541397274f, -0.550447106f,
        -0.559415817f, -0.568304718f, -0.577115357f, -0.585849047f, -0.594507098f, -0.603090823f, -0.611601532f, -0.620040417f,
        -0.62840867f, -0.636707485f, -0.644937932f, -0.653101265f, -0.661198497f, -0.66923064f, -0.677198827f, -0.685104012f
    };
    static constexpr float kTailLb[64] = {
        -0.0317045264f, -0.0469719991f, -0.0620098785f, -0.0768249631f, -0.0914237648f, -0.105812497f, -0.119997136f, -0.133983374f,
        -0.147776693f, -0.161382347f, -0.174805373f, -0.188050598f, -0.201122686f, -0.214026079f, -0.226765111f, -0.239343897f,
        -0.251766413f, -0.264036506f, -0.276157856f, -0.288134068f, -0.299968511f, -0.311664551f, -0.323225379f, -0.334654063f,
        -0.345953614f, -0.357126921f, -0.368176758f, -0.379105836f, -0.389916748f, -0.400612026f, -0.411194146f, -0.42166546f,
        -0.432028234f, -0.442284733f, -0.452437103f, -0.462487429f, -0.472437769f, -0.482290059f, -0.492046237f, -0.50170815f,
        -0.511277616f, -0.520756364f, -0.530146122f, -0.5394485f, -0.548665166f, -0.557797611f, -0.566847444f, -0.575816154f,
        -0.584705055f, -0.593515694f, -0.602249384f, -0.610907435f, -0.61949122f, -0.628001869f, -0.636440754f, -0.644809008f,
        -0.653107822f, -0.661338329f, -0.669501603f, -0.677598834f, -0.685630977f, -0.693599164f, -0.70150435f, -0.709347546f
    };

    const uint64_t b = bits52 & kMask52;
    const uint32_t top8 = static_cast<uint32_t>(b >> 44);
    if (top8 < 248u) {
        g_lb_out = kLinLb[top8];
        g_ub_out = kLinUb[top8];
        return;
    }
    const uint64_t q = kMask52 - b;
    if (q == 0ULL) {
        g_lb_out = kGumbelMax52Lb;
        g_ub_out = kGumbelMax52Ub;
        return;
    }
    const int e = 63 - clz64_nonzero(q); // 0..46
    const uint32_t idx = (e >= 6)
        ? static_cast<uint32_t>((q >> (e - 6)) & 63ULL)
        : static_cast<uint32_t>((q << (6 - e)) & 63ULL);
    const float k = static_cast<float>(52 - e);
    // kLn2Hi > ln(2) by +6e-8; kTailUb includes +2e-4 safety margin >> FP32 rounding
    g_ub_out = k * 0.69314724f + kTailUb[idx];
    // kLn2Lo < ln(2) by -6e-8; kTailLb includes -ln(63/62) - 2e-4; extra -0.42 for q < 64 (ln(1.5))
    const float lb_adj = (e >= 6) ? kTailLb[idx] : (kTailLb[idx] - 0.42f);
    g_lb_out = k * 0.69314712f + lb_adj;
}

DS41_P17C_HD float f32_pos_inf() noexcept {
#if defined(__CUDA_ARCH__)
    return __int_as_float(0x7F800000);
#else
    const uint32_t bits = 0x7F800000u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// Pure-FP32 outward-rounding helpers (exact on GPU via hardware IEEE-754 rounding modes;
// conservative nextafter-based equivalent on host C++ for identical verification).
DS41_P17C_HD float f32_next_up(float x) noexcept {
    if (!std::isfinite(x)) return x;
    if (x == 0.0f) return 1.40129846e-45f; // min positive subnormal
    int32_t bits = 0;
#if defined(__CUDA_ARCH__)
    bits = __float_as_int(x);
    bits = (bits >= 0) ? (bits + 1) : (bits - 1);
    return __int_as_float(bits);
#else
    std::memcpy(&bits, &x, sizeof(bits));
    bits = (bits >= 0) ? (bits + 1) : (bits - 1);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

DS41_P17C_HD float f32_next_down(float x) noexcept {
    if (!std::isfinite(x)) return x;
    if (x == 0.0f) return -1.40129846e-45f;
    int32_t bits = 0;
#if defined(__CUDA_ARCH__)
    bits = __float_as_int(x);
    bits = (bits > 0) ? (bits - 1) : (bits + 1);
    return __int_as_float(bits);
#else
    std::memcpy(&bits, &x, sizeof(bits));
    bits = (bits > 0) ? (bits - 1) : (bits + 1);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

DS41_P17C_HD float f32_mul_ru(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmul_ru(a, b);
#else
    return f32_next_up(a * b);
#endif
}

DS41_P17C_HD float f32_mul_rd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fmul_rd(a, b);
#else
    return f32_next_down(a * b);
#endif
}

DS41_P17C_HD float f32_add_ru(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_ru(a, b);
#else
    return f32_next_up(a + b);
#endif
}

DS41_P17C_HD float f32_add_rd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fadd_rd(a, b);
#else
    return f32_next_down(a + b);
#endif
}

DS41_P17C_HD float f32_sub_rd(float a, float b) noexcept {
#if defined(__CUDA_ARCH__)
    return __fsub_rd(a, b);
#else
    return f32_next_down(a - b);
#endif
}

DS41_P17C_HD float d2f_ru(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __double2float_ru(x);
#else
    float f = static_cast<float>(x);
    if (std::isfinite(f) && static_cast<double>(f) < x) f = f32_next_up(f);
    return f;
#endif
}

DS41_P17C_HD float d2f_rd(double x) noexcept {
#if defined(__CUDA_ARCH__)
    return __double2float_rd(x);
#else
    float f = static_cast<float>(x);
    if (std::isfinite(f) && static_cast<double>(f) > x) f = f32_next_down(f);
    return f;
#endif
}

// Pure-FP32 mathematically proven bounds on `fma(y_ref, inv_t, g_exact)` where:
//   - `|y_ref - yf| <= bf * xn_f` (with `bf >= 0`, `xn_f >= 0`)
//   - `0 <= inv_t_rd <= inv_t <= inv_t_ru` (positive for non-greedy)
//   - `g_lb <= g_exact <= g_ub`
// Adds 1 outward FP32 ULP to cover the `0.5 ULP_f64` rounding of FP64 `fma()`.
DS41_P17C_HD void certified_score_bounds_f32(
    float yf,
    float bf,
    float xn_f,
    bool greedy,
    float inv_t_rd,
    float inv_t_ru,
    float g_lb,
    float g_ub,
    float& lb_out,
    float& ub_out,
    float& mid_out
) noexcept {
    if (!std::isfinite(yf)) {
        lb_out  = -3.4e38f;
        ub_out  = f32_pos_inf(); // +inf (always survives!)
        mid_out = -3.4e38f;
        return;
    }
    const float err_f = f32_mul_ru(bf, xn_f);
    const float y_hi  = f32_add_ru(yf, err_f);
    const float y_lo  = f32_sub_rd(yf, err_f);
    // Sound FP32 overflow quarantine guard:
    // Because row_bound >= 6.5e-4 * ||w||_2 (and +inf on non-finite weights),
    // err_f < 2.0e35f implies ||w||_2 * ||x||_2 < 3.077e38 < FLT_MAX by Cauchy-Schwarz,
    // guaranteeing no product or partial sum in the BF16 MMA K-loop can overflow FP32.
    // Otherwise force ub_out = +inf so the exact BF16 rescore inspects and quarantines the row.
    if (!std::isfinite(err_f) || err_f >= 2.0e35f || !std::isfinite(y_hi) || !std::isfinite(y_lo)) {
        lb_out  = -3.4e38f;
        ub_out  = f32_pos_inf();
        mid_out = -3.4e38f;
        return;
    }
    if (greedy) {
        lb_out  = y_lo;
        ub_out  = y_hi;
        mid_out = yf;
        return;
    }
    // Sign-aware directed multiplication by positive interval `[inv_t_rd, inv_t_ru]`
    const float t_hi = (y_hi >= 0.0f) ? f32_mul_ru(y_hi, inv_t_ru) : f32_mul_ru(y_hi, inv_t_rd);
    const float t_lo = (y_lo >= 0.0f) ? f32_mul_rd(y_lo, inv_t_rd) : f32_mul_rd(y_lo, inv_t_ru);
    const float ub_raw = f32_add_ru(t_hi, g_ub);
    const float lb_raw = f32_add_rd(t_lo, g_lb);
    ub_out  = std::isfinite(ub_raw) ? f32_next_up(ub_raw) : f32_pos_inf();
    lb_out  = std::isfinite(lb_raw) ? f32_next_down(lb_raw) : -3.4e38f;
    mid_out = yf * inv_t_ru + 0.5f * (g_lb + g_ub);
}

// ============================================================================
// Exact Lossless 2-Plane Split-Nibble Bijection (0 B extra RAM!)
//   w in [-128, +127] <-> (hi4 in [0,15], lo4 in [0,15])
//   hi4_q = 2*hi4 - 15 in {-15,-13,...,+15}  (weight = 8 * hi4_q * row_scale)
//   lo4_q = lo4 - 8    in {-8,-7,...,+7}     (weight = 1 * lo4_q * row_scale)
//   8 * hi4_q + lo4_q == w  EXACTLY for all 256 values of int8_t!
// ============================================================================
DS41_P17C_HD void split_nibble_encode_i8(int8_t w, uint8_t& hi4, uint8_t& lo4) noexcept {
    const uint8_t u = static_cast<uint8_t>(static_cast<uint8_t>(w) ^ 0x80u);
    hi4 = static_cast<uint8_t>(u >> 4);
    lo4 = static_cast<uint8_t>(u & 0x0Fu);
}

DS41_P17C_HD int8_t split_nibble_decode_i8(uint8_t hi4, uint8_t lo4) noexcept {
    const uint8_t u = static_cast<uint8_t>(((hi4 & 0x0Fu) << 4) | (lo4 & 0x0Fu));
    return static_cast<int8_t>(u ^ 0x80u);
}

DS41_P17C_HD int split_nibble_hi4_val(uint8_t hi4) noexcept {
    return 2 * static_cast<int>(hi4 & 0x0Fu) - 15; // {-15, -13, ..., +15}, scale = 8 * row_scale
}

DS41_P17C_HD int split_nibble_lo4_val(uint8_t lo4) noexcept {
    return static_cast<int>(lo4 & 0x0Fu) - 8;      // {-8, -7, ..., +7}, scale = 1 * row_scale
}

// Sound Stage-1 `row_bound_hi4` computed purely from existing INT8 `(row_bound, row_scale, hi4_norm, lo4_norm)`
// when `head_bf16` is not re-read (e.g. loaded from `.bin`), OR from direct BF16 residual `res_hi4`.
DS41_P17C_HD float compute_row_bound_hi4_from_bf16(double res_hi4_norm, double w_norm) noexcept {
    const double bnd = res_hi4_norm * 1.001 + 6.5e-4 * w_norm + 1e-35;
    return f32_next_up(d2f_ru(bnd));
}

DS41_P17C_HD float compute_row_bound_hi4_from_int8(
    float row_bound_i8, float row_scale, double lo4_l2_norm, double hi4_l2_norm
) noexcept {
    // Triangle inequality:
    //   |yhat_hi4 - y_ref| <= (row_bound_i8 + 1.001 * sc * ||lo4 - 8||_2 + 3.5e-4 * sc * ||8*hi4_q||_2) * ||x||_2
    const double sc = static_cast<double>(row_scale);
    const double bnd = static_cast<double>(row_bound_i8)
                     + 1.001 * sc * lo4_l2_norm
                     + 3.5e-4 * sc * (8.0 * hi4_l2_norm)
                     + 1e-35;
    return f32_next_up(d2f_ru(bnd));
}

// Sound Stage-2 (`hi4 + lo4` combined) bound from `(row_bound_i8, row_bound_hi4)`
DS41_P17C_HD float compute_row_bound_stage2_f32(float row_bound_i8, float row_bound_hi4) noexcept {
    return f32_add_ru(row_bound_i8, f32_mul_ru(kStage2Lo4Eps, row_bound_hi4));
}

} // namespace ds41::cert_p17c
