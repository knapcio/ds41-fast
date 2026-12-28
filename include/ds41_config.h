#pragma once
#include <cstddef>
#include <cstdint>

namespace ds41 {

// ============================================================================
// Exact DeepSeek-V4.1-Flash-1214 + 4x DGX Spark (GB10 sm_121a) constants
// Verified against deepseek-ai/DeepSeek-V4.1-Flash-1214/config.json (2026-12-14)
// ============================================================================

inline constexpr int kWorldSize              = 4;
inline constexpr int kNumLayers              = 40;
inline constexpr int kNumEncoderLayers       = 20;
inline constexpr int kNumDecoderLayers       = 20;

inline constexpr int kVocabSize              = 129280;
inline constexpr int kHiddenSize             = 5120;
inline constexpr int kMaxCtx                 = 1048576;

// Attention & CSA2 sparse attention
inline constexpr int kNumHeads               = 64;
inline constexpr int kHeadsPerRank           = kNumHeads / kWorldSize; // 16
inline constexpr int kHeadDim                = 512;
inline constexpr int kQkRopeHeadDim          = 64;
inline constexpr int kQLoraRank              = 1280;
inline constexpr int kOLoraRank              = 1024;
inline constexpr int kOGroups                = 8;
inline constexpr int kSwaWindow              = 128;
// Most rows a batch of short prompts may hold. Under BINV=1 every text prefill chunk up to this size
// runs one M-invariant kernel class (forward_tokens in src/runtime/29_decode_forward.cuh), so the
// scheduler and the runtime must use the same number.
inline constexpr int kPrefillBatchMaxRows    = 2048;
inline constexpr float kSwiGluLimit          = 10.0f;
inline constexpr float kRmsNormEps           = 1e-20f;

inline constexpr int kNumKvSources           = 4;
inline constexpr int kKvSourceLayers[4]      = {2, 8, 14, 20};
inline constexpr int kKvCompressRatios[4]    = {2, 2, 2, 1};
// Compressed KV entry: 256B FP4 e2m1 + 32B FP8 e4m3 scales = 288B
// Index key entry:      64B FP4 e2m1 +  4B UE8M0 scales    =  68B
// Total append-only KV per token per rank = (3/2 + 1) * (288 + 68) = 890 bytes
inline constexpr int kKvEntryBytes           = 288;
inline constexpr int kIndexKeyBytes          = 68;
inline constexpr int kKvBytesPerTokRank      = 890;

inline constexpr int kNumIndexSources        = 8;
inline constexpr int kIndexSourceLayers[8]   = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr int kIndexHeads             = 32;
inline constexpr int kIndexHeadDim           = 128;
inline constexpr int kIndexTopK              = 512;
inline constexpr int kCandidateSourceLayer   = 20;
inline constexpr int kCandidateTopKBlocks    = 2048;
inline constexpr int kCandidateBlockSize     = 8;

// MoE (384 routed MXFP4 experts + 1 shared FP8 expert)
inline constexpr int kNumRoutedExperts       = 384;
inline constexpr int kNumSharedExperts       = 1;
inline constexpr int kTopK                   = 6;
inline constexpr int kLongChunkRows          = 18432; // most rows of a prompt pass (DS41_PREFILL_LONG_ROWS), a usual chunk has 16,384
inline constexpr int kMoeInterSize           = 2304;
inline constexpr int kMoeInterPerRank        = kMoeInterSize / kWorldSize; // 576
inline constexpr float kRoutedScalingFactor  = 1.5f;
inline constexpr int kMxfp4BlockSize         = 32;

// Canonical per-world-size shard dimensions (W in {1, 2, 3, 4})
inline constexpr int kInter1                 = kMoeInterSize;              // 2304 (W=1)
inline constexpr int kInter2                 = kMoeInterSize / 2;          // 1152 (W=2)
inline constexpr int kInter3                 = kMoeInterSize / 3;          // 768  (W=3)
inline constexpr int kInter4                 = kMoeInterSize / 4;          // 576  (W=4)

inline constexpr int kVocabRows1             = kVocabSize;                 // 129280 (W=1)
inline constexpr int kVocabRows2             = kVocabSize / 2;             // 64640  (W=2)
inline constexpr int kVocabRows4             = kVocabSize / 4;             // 32320  (W=4)

inline constexpr int kLocalHeads1            = kNumHeads;                  // 64 (W=1)
inline constexpr int kLocalHeads2            = kNumHeads / 2;              // 32 (W=2)
inline constexpr int kLocalHeads4            = kNumHeads / 4;              // 16 (W=4)

// Single-Pass mHC Hyper-Connections
inline constexpr int kHcMult                 = 4;
inline constexpr int kHcSinkhornIters        = 20;
inline constexpr float kHcEps                = 1e-6f;

// Engram conditional memory (layers 1 & 14; official 1214 config.json constants!)
inline constexpr int kNumEngramLayers        = 2;
inline constexpr int kEngramLayers[2]        = {1, 14};
inline constexpr int kEngramMaxNgram         = 4;
inline constexpr int kEngramHeads            = 8;
inline constexpr int kEngramHeadDim          = 256;
inline constexpr int kEngramPadTokenId       = 2;
inline constexpr int kEngramCompressedVocab  = 99092;
inline constexpr int kEngramVocab            = 16000000;
inline constexpr int64_t kEngramTableSizeL1  = 384006168LL;
inline constexpr int64_t kEngramTableSizeL14 = 384016682LL;
inline constexpr int kEngramApstKeepaliveMs  = 7; // Below Samsung Gen4 NVMe Stage-1 APST cliff (+500-950us)

// Built-in DSpark drafter (mtp.0, mtp.1, mtp.2)
inline constexpr int kDsparkLayers           = 3;
inline constexpr int kDsparkBlockSize        = 5;
inline constexpr int kDsparkNoiseTokenId     = 128799;
inline constexpr int kDsparkTargetLayers[3]  = {37, 38, 39};
inline constexpr int kDsparkMarkovRank       = 256;
inline constexpr int kDsparkRoutedExperts    = 128;
inline constexpr int kDsparkTopK             = 3;

// Multimodal Vision (32 ViT blocks co-sharded in layers.0..31 in 1214!)
inline constexpr int kVisionLayers           = 32;
inline constexpr int kVisionHidden           = 1024;
inline constexpr int kImageTokenId           = 129264;
inline constexpr int kBosTokenId             = 0;
inline constexpr int kEosTokenId             = 1;
inline constexpr int kPadTokenId             = 2;
inline constexpr int kUserTokenId            = 128803; // starts a message of the user in the prompt format of the model
inline constexpr int kAssistantTokenId       = 128804; // starts an answer

// GB10 hardware constants & hard safety floors
inline constexpr double kGb10ClockCapMhz     = 2200.0;
inline constexpr double kGb10BwSustainedGBs  = 235.0;
inline constexpr double kGb10BwPeakGBs       = 273.0;
inline constexpr uint64_t kHardMinFreeRamMiB = 8192; // 8 GiB default hard floor on worst rank
inline constexpr uint64_t kMinAllowedFreeRamMiB = 3072; // 3 GiB absolute floor clamp for DS41_MIN_FREE_MIB

inline constexpr uint64_t resolve_min_free_ram_mib(uint64_t cfg_min_free_ram_mib) noexcept {
    if (cfg_min_free_ram_mib == 0ULL) return kHardMinFreeRamMiB;
    return cfg_min_free_ram_mib < kMinAllowedFreeRamMiB ? kMinAllowedFreeRamMiB : cfg_min_free_ram_mib;
}
inline constexpr uint64_t kOdirectAlignBytes = 65536; // 64 KiB O_DIRECT alignment

// Batching limits (v0.3 supports C1..C64 slots, up to M=512 decode rows, 12 prose / 256 copy spec rows)
inline constexpr int kMaxVerifyRows = 192;
inline constexpr int kDsparkRouterWords = 8;
inline constexpr int kDsparkRouterRows = 32 * kDsparkRouterWords;
inline constexpr bool dspark_router_rows_ok(int rows) noexcept {
    return rows > 0 && rows <= kDsparkRouterRows;
}
static_assert(kMaxVerifyRows <= kDsparkRouterRows && kDsparkRouterRows * kDsparkTopK < 65536);
inline constexpr int kMaxSlots               = 128; // running and parked conversations together
inline constexpr int kMaxActiveRequests      = 64;  // running ones: the decode batch, its kernels and tables end here
inline constexpr int kMaxProseSpecRowsPerReq = 12;  // 1 root + variable-length Markov/EAGLE tree
inline constexpr int kMaxCopySpecRowsPerReq  = 256; // 8 -> 32 -> 64 -> 128 -> 192 -> 256 copy verifier
inline constexpr int kMaxSpecRowsPerReq      = 12;  // backward-compatible alias
inline constexpr int kMaxDecodeRows          = 512;
inline constexpr int kMaxDecodeRowsV1        = 32;

inline constexpr bool is_kv_source_layer(int layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20;
}

inline constexpr int kv_compress_ratio_for_source(int layer) {
    if (layer == 2 || layer == 8 || layer == 14) return 2;
    if (layer == 20) return 1;
    return 0;
}

inline constexpr bool is_engram_layer(int layer) {
    return layer == 1 || layer == 14;
}

namespace env_detail {
inline constexpr char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}
inline constexpr bool eq_ci(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    for (size_t i = 0;; ++i) {
        const char ca = ascii_lower(a[i]);
        const char cb = ascii_lower(b[i]);
        if (ca != cb) return false;
        if (ca == '\0') return true;
    }
}
} // namespace env_detail

inline constexpr bool env_is_explicitly_set(const char* v) noexcept {
    return v != nullptr && v[0] != '\0';
}

inline constexpr bool bool_value_recognised(const char* v) noexcept {
    if (!env_is_explicitly_set(v)) return true;
    return env_detail::eq_ci(v, "0") || env_detail::eq_ci(v, "1") ||
           env_detail::eq_ci(v, "false") || env_detail::eq_ci(v, "true") ||
           env_detail::eq_ci(v, "no") || env_detail::eq_ci(v, "yes") ||
           env_detail::eq_ci(v, "off") || env_detail::eq_ci(v, "on");
}

inline constexpr bool parse_bool_with_default(const char* v, bool default_val) noexcept {
    if (!env_is_explicitly_set(v)) return default_val;
    if (env_detail::eq_ci(v, "1") || env_detail::eq_ci(v, "true") ||
        env_detail::eq_ci(v, "yes") || env_detail::eq_ci(v, "on")) {
        return true;
    }
    if (env_detail::eq_ci(v, "0") || env_detail::eq_ci(v, "false") ||
        env_detail::eq_ci(v, "no") || env_detail::eq_ci(v, "off")) {
        return false;
    }
    return false;
}

inline constexpr int parse_mode_012_with_default(const char* v, int default_mode) noexcept {
    if (!env_is_explicitly_set(v)) return default_mode;
    if (env_detail::eq_ci(v, "0") || env_detail::eq_ci(v, "false") ||
        env_detail::eq_ci(v, "no") || env_detail::eq_ci(v, "off")) {
        return 0;
    }
    if (env_detail::eq_ci(v, "1") || env_detail::eq_ci(v, "true") ||
        env_detail::eq_ci(v, "yes") || env_detail::eq_ci(v, "on")) {
        return 1;
    }
    if (env_detail::eq_ci(v, "2")) return 2;
    size_t i = 0;
    bool neg = false;
    if (v[0] == '-') {
        neg = true;
        i = 1;
    } else if (v[0] == '+') {
        i = 1;
    }
    if (v[i] < '0' || v[i] > '9') return 0;
    int acc = 0;
    for (; v[i] != '\0'; ++i) {
        if (v[i] < '0' || v[i] > '9') return 0;
        if (acc < 100) acc = acc * 10 + (v[i] - '0');
    }
    if (neg || acc <= 0) return 0;
    return (acc >= 2) ? 2 : 1;
}

} // namespace ds41
