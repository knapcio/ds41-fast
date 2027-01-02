#pragma once

// Two physical cables (1--0--2). Each carries the usual rank-0 link and
// a second, independent link for traffic between the tips. Only the second
// link terminates at the relay. The logical peer indices never change.
#include <cstddef>
#include <cstdint>
#include <string>

namespace ds41::comm {

inline constexpr const char* kTp3ChainEnv = "DS41_TP3_CHAIN";

inline bool ring3_parse_chain(const char* value, int world, bool switched, bool& chain, std::string& err) {
    const std::string v(value ? value : "");
    chain = v == "1";
    err.clear();
    if (v.empty() || v == "0") return true;
    if (!chain) err = "DS41_TP3_CHAIN must be 0 or 1";
    else if (world != 3) err = "DS41_TP3_CHAIN=1 needs three ranks";
    else if (switched) err = "DS41_TP3_CHAIN and DS41_TP3_SWITCHED are mutually exclusive";
    return err.empty();
}

namespace chain3 {
enum class Role { Direct, Tip, Relay };

// Direction is implicit in the receiving QP. Offsets refer to the destination
// rank's existing registered slab. Never accept a pointer or a key in a packet.
struct Header {
    uint32_t data_off;
    uint32_t flag_off;
    uint64_t flag;
};
static_assert(sizeof(Header) == 16);
inline constexpr size_t kSlots = 4;
inline constexpr size_t kMaxPayload = 12u * 1024u * 1024u;
inline constexpr size_t kStride = kMaxPayload + 64u;

inline bool valid(const Header& h, size_t bytes, size_t capacity) noexcept {
    return bytes <= kMaxPayload && h.flag_off % sizeof(uint64_t) == 0 &&
           h.flag_off <= capacity && sizeof(uint64_t) <= capacity - h.flag_off &&
           (!bytes || (h.data_off <= capacity && bytes <= capacity - h.data_off));
}

// Decode the original host WRITE_WITH_IMM tag. Rail 1 carries the extra
// byte of an odd split. Preserve slot parity even when the generation wraps.
inline bool wire_offset(uint32_t tag, uint32_t rail, size_t bytes, size_t stride, size_t& off) noexcept {
    const bool dual = (tag & (1u << 30)) != 0;
    const size_t odd = (tag >> 29) & 1u;
    if ((tag >> 31) != rail || !bytes || bytes > stride || (rail && !dual)) return false;
    const size_t start = rail ? bytes - odd : 0u;
    if (start > stride - bytes || (dual && (rail ? !start : bytes > (stride - odd) / 2u)) ||
        (!dual && (bytes & 1u) != odd)) return false;
    off = (tag & 1u) * stride + start;
    return true;
}
} // namespace chain3
} // namespace ds41::comm
