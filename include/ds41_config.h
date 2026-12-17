#pragma once
#include <cstddef>
#include <cstdint>

namespace ds41 {

// ============================================================================
// Exact DeepSeek-V4.1-Flash-1214 + multi-Spark (GB10 sm_121a) TP4/TP6 constants
// Verified against deepseek-ai/DeepSeek-V4.1-Flash-1214/config.json (2026-12-14)
// ============================================================================

inline constexpr int kWorldSize              = 4; // default TP4 world size
inline constexpr int kMaxWorldSize           = 6; // max supported TP world size (TP4, TP6)
inline constexpr int kMaxPeers               = kMaxWorldSize - 1; // 5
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
inline constexpr int kMoeInterSize           = 2304;
inline constexpr int kMoeInterPerRank        = kMoeInterSize / kWorldSize; // 576
inline constexpr float kRoutedScalingFactor  = 1.5f;
inline constexpr int kMxfp4BlockSize         = 32;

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
inline constexpr int kEngramApstKeepaliveMs  = 25;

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
inline constexpr int kMaxSlots               = 64;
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

// ============================================================================
// Runtime TP world-size helpers (supports W=1, 2, 4, 6; TP4 remains exact default)
// ============================================================================

inline constexpr bool is_supported_world_size(int w) noexcept {
    return w == 1 || w == 2 || w == 4 || w == 6;
}

inline constexpr bool is_distributed_tp_world_size(int w) noexcept {
    return w == 4 || w == 6;
}

// Attention o_group / head sharding:
//   W=1: [8] groups (64 heads)
//   W=2: [4, 4] groups (32, 32 heads)
//   W=4: [2, 2, 2, 2] groups (16, 16, 16, 16 heads)
//   W=6: [2, 2, 1, 1, 1, 1] groups (16, 16, 8, 8, 8, 8 heads)
inline constexpr int attn_o_groups_for_rank(int rank, int world_size) noexcept {
    if (world_size <= 1) return kOGroups;
    const int base = kOGroups / world_size;
    const int rem  = kOGroups % world_size;
    return base + (rank < rem ? 1 : 0);
}

inline constexpr int attn_o_group_offset_for_rank(int rank, int world_size) noexcept {
    if (world_size <= 1) return 0;
    const int base = kOGroups / world_size;
    const int rem  = kOGroups % world_size;
    return rank * base + (rank < rem ? rank : rem);
}

inline constexpr int attn_heads_for_rank(int rank, int world_size) noexcept {
    return attn_o_groups_for_rank(rank, world_size) * (kNumHeads / kOGroups);
}

inline constexpr int attn_head_offset_for_rank(int rank, int world_size) noexcept {
    return attn_o_group_offset_for_rank(rank, world_size) * (kNumHeads / kOGroups);
}

inline constexpr int attn_max_o_groups(int world_size) noexcept {
    return (world_size <= 1) ? kOGroups : ((kOGroups + world_size - 1) / world_size);
}

inline constexpr int attn_max_heads(int world_size) noexcept {
    return attn_max_o_groups(world_size) * (kNumHeads / kOGroups);
}

// MoE routed/shared intermediate per rank (2304 / 4 = 576; 2304 / 6 = 384)
inline constexpr int moe_inter_for_world(int world_size) noexcept {
    return (world_size <= 1) ? kMoeInterSize : (kMoeInterSize / world_size);
}

// Contiguous aligned vocab partition (zero padding, zero dummy tokens):
//   V=129280, W=4 -> 4 x 32320 (exact byte-for-byte match with TP4)
//   V=129280, W=6 -> [21568, 21568, 21568, 21568, 21504, 21504] (64-aligned on all 6 ranks!)
inline constexpr int vocab_align_for(int V, int world_size) noexcept {
    if (world_size <= 1 || (V % world_size) == 0) return 1;
    if ((V % 64) == 0 && (V / 64) >= world_size) return 64;
    if ((V % 32) == 0 && (V / 32) >= world_size) return 32;
    if ((V % 16) == 0 && (V / 16) >= world_size) return 16;
    return 1;
}

inline constexpr int vocab_rows_for_rank(int V, int rank, int world_size) noexcept {
    if (world_size <= 1) return V;
    const int a = vocab_align_for(V, world_size);
    const int blocks = V / a;
    const int base = blocks / world_size;
    const int rem  = blocks % world_size;
    return (base + (rank < rem ? 1 : 0)) * a;
}

inline constexpr int vocab_offset_for_rank(int V, int rank, int world_size) noexcept {
    if (world_size <= 1) return 0;
    const int a = vocab_align_for(V, world_size);
    const int blocks = V / a;
    const int base = blocks / world_size;
    const int rem  = blocks % world_size;
    return (rank * base + (rank < rem ? rank : rem)) * a;
}

inline constexpr int vocab_max_rows_for_world(int V, int world_size) noexcept {
    return vocab_rows_for_rank(V, 0, world_size);
}

} // namespace ds41
