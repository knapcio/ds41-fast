#pragma once
// DS41_NON_BOS_GUARD=1 (opt-in, four Sparks): keeps every token except BOS away from the BOS experts.
//
// DeepSeek-V4.1-Flash-1214 has 22 experts in 19 layers that carry the very large activations of the
// BOS token. On short prompts another token is sometimes routed to one of them. Its hidden state then
// moves toward BOS, and the reply breaks ("How can\n can I help"). This is a property of the
// checkpoint, see sgl-project/sglang#58929, which also found the experts below.
//
// With the guard the gate bias of these experts is -10000, so top-6 never takes them. The row at
// absolute position 0 keeps the bias of the pack, so BOS itself is routed as before.
// Expert IDs belong to this checkpoint. Do not turn it on for another one.
#include "ds41_config.h"
#include "ds41_pack.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::non_bos {

struct Expert { int layer, expert; };

// L36 E370 is left out on purpose: many delimiters use it, and masking it costs quality.
inline constexpr Expert kExperts[] = {
    {15, 355}, {16, 3},   {18, 147}, {20, 180}, {21, 320}, {22, 121}, {23, 268}, {24, 339},
    {25, 244}, {26, 170}, {27, 223}, {28, 7},   {29, 18},  {29, 243}, {30, 50},  {31, 370},
    {33, 332}, {34, 344}, {35, 282}, {35, 316}, {35, 364}, {37, 290},
};
inline constexpr int kNumMasked = static_cast<int>(sizeof(kExperts) / sizeof(kExperts[0]));
inline constexpr int kLayers = 40;
inline constexpr int kRoutedExperts = 384;
inline constexpr float kMaskedBias = -10000.0f;
inline constexpr uint16_t kMaskedBiasBf16 = 0xC61Cu; // -9984, the nearest BF16 value

inline bool parse_env(const char* v) noexcept { return v != nullptr && std::strcmp(v, "1") == 0; }
inline bool env_on() noexcept {
    static const bool on = parse_env(std::getenv("DS41_NON_BOS_GUARD"));
    return on;
}

// Only this layout has been checked: four ranks, 40 layers, 384 routed experts.
inline constexpr bool supported(int world_size, int layers, int experts) noexcept {
    return world_size == 4 && layers == kLayers && experts == kRoutedExperts;
}

inline constexpr int count_for_layer(int layer) noexcept {
    int n = 0;
    for (const Expert& e : kExperts) n += e.layer == layer ? 1 : 0;
    return n;
}

// Bytes of a [384] gate bias, or 0 for a dtype that the guard does not know.
inline constexpr size_t bias_bytes(uint32_t dtype) noexcept {
    return dtype == ds41::pack::DTYPE_F32    ? static_cast<size_t>(kRoutedExperts) * 4u
           : dtype == ds41::pack::DTYPE_BF16 ? static_cast<size_t>(kRoutedExperts) * 2u
                                             : 0u;
}

// Masks the experts of `layer` in a host copy of its gate bias. Returns how many were masked.
inline int mask_bias(void* bias, uint32_t dtype, int layer) noexcept {
    if (bias == nullptr || bias_bytes(dtype) == 0u) return 0;
    int n = 0;
    for (const Expert& e : kExperts) {
        if (e.layer != layer) continue;
        uint8_t* const p = static_cast<uint8_t*>(bias);
        if (dtype == ds41::pack::DTYPE_F32) {
            std::memcpy(p + static_cast<size_t>(e.expert) * 4u, &kMaskedBias, 4u);
        } else {
            std::memcpy(p + static_cast<size_t>(e.expert) * 2u, &kMaskedBiasBf16, 2u);
        }
        ++n;
    }
    return n;
}

// All ranks must route alike. 0 with the guard off, so the startup agreement stays as it was.
inline constexpr uint64_t startup_tag(int masked) noexcept {
    return masked > 0 ? 0x4E424F5347000000ULL | static_cast<uint64_t>(masked) : 0ULL; // "NBOSG"
}

} // namespace ds41::non_bos
