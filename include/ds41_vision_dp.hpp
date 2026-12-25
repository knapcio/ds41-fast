#pragma once
// ============================================================================
// include/ds41_vision_dp.hpp: data-parallel Vision (DS41_VISION_DP=1). Every
// rank encodes whole images with its own full copy of the ViT weights.
//
// Zero-CUDA header (host-testable on macOS and Linux). Works for 2, 3 and 4
// ranks: unlike tensor parallelism (ds41_vision_tp.hpp) nothing has to divide
// by the rank count, and the ranks exchange nothing while they encode.
//
//   rank 0 -> all      CMD_VISION_ENCODE_DP: one WireVisionEncodeHeader per image
//   rank 0 -> rank r   BF16 patches of the images of rank r only, in batch order
//   rank r -> rank 0   per image: WireVisionEncodeAck, then the BF16 span
//
// A worker reads all its patches before it sends anything, and rank 0 sends all
// patches before it reads anything, so the two sides never wait for each other.
// All messages use the TCP control sockets. From there on the features take the
// normal path: rank 0 broadcasts them with the prefill chunks.
//
// The features are those of the rank-0 encoder: same kernels, same weights, and
// the BF16 patches the rank-0 encoder makes from FP32 as its first step.
// ============================================================================

#include "ds41_vision_inject.hpp"
#include "ds41_vision_tp.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ds41::vision_dp {

using vision_tp::WireVisionEncodeAck;
using vision_tp::WireVisionEncodeHeader;

inline constexpr uint32_t kMinImages = 2u; // one image has nothing to share: rank 0 encodes it

// Strict opt-in, as DS41_VISION_TP: only the literal "1" enables.
inline bool enabled_from_str(const char* val) noexcept { return val != nullptr && std::strcmp(val, "1") == 0; }
inline bool env_enabled() noexcept { return enabled_from_str(std::getenv("DS41_VISION_DP")); }

// Active with 2 to 4 ranks. TP vision holds a slice of the weights, so the two exclude each other. Ranks that load
// the weights on demand ignore the request: a worker short of memory could only end the whole exchange, while
// rank 0 checks its memory first and refuses just the one request.
inline constexpr bool effective(bool env_requested, bool vision_tp_active, bool weights_on_demand, uint32_t world_size) noexcept {
    return env_requested && !vision_tp_active && !weights_on_demand && world_size >= 2u &&
           world_size <= static_cast<uint32_t>(ds41::kWorldSize);
}
inline constexpr bool conflicts_with_tp(bool env_requested, bool vision_tp_active) noexcept {
    return env_requested && vision_tp_active;
}

// Which rank encodes image k of a batch. Images that are cached or skipped are not part of the batch.
struct Plan {
    uint32_t world = 1u;
    uint32_t count = 0u;
    constexpr bool active() const noexcept { return world >= 2u && count >= kMinImages; }
    constexpr uint32_t owner(uint32_t k) const noexcept { return active() ? k % world : 0u; }
    constexpr uint32_t images_of(uint32_t rank) const noexcept {
        if (!active()) return rank == 0u ? count : 0u;
        return rank < world ? (count + world - 1u - rank) / world : 0u;
    }
    // Every worker sends at least one report, which proves that it consumed all earlier commands.
    constexpr bool all_workers_report() const noexcept { return active() && count >= world; }
};

inline constexpr size_t patch_elems(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return static_cast<size_t>(n_vit_h) * n_vit_w * vision::kVisionPatchDim;
}
inline constexpr size_t span_bytes(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return static_cast<size_t>(vision::num_image_tokens(
               vision::ceil_div_u32(n_vit_h, vision::kVisionDownsampleRatio),
               vision::ceil_div_u32(n_vit_w, vision::kVisionDownsampleRatio))) *
           vision::kVisionTextHidden * sizeof(uint16_t);
}

// A worker keeps the BF16 patches and the span of one image side by side in the patch stage of the encoder.
// The FP32 stage that every single-rank encoder reserves at startup holds both for any image.
inline constexpr size_t span_offset_in_stage(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return vision_tp::align256_sz(patch_elems(n_vit_h, n_vit_w) * sizeof(uint16_t));
}
inline constexpr size_t stage_bytes(uint32_t n_vit_h, uint32_t n_vit_w) noexcept {
    return span_offset_in_stage(n_vit_h, n_vit_w) + span_bytes(n_vit_h, n_vit_w);
}

inline WireVisionEncodeHeader make_header(uint32_t n_vit_h, uint32_t n_vit_w, uint32_t encode_seq) noexcept {
    WireVisionEncodeHeader h{};
    h.encode_seq  = encode_seq;
    h.n_vit_h     = n_vit_h;
    h.n_vit_w     = n_vit_w;
    h.patch_bytes = static_cast<uint32_t>(patch_elems(n_vit_h, n_vit_w) * sizeof(uint16_t));
    return h;
}

inline constexpr bool valid_batch_size(size_t count) noexcept {
    return count >= kMinImages && count <= vision::kVisionMaxImagesPerReq;
}

// Checked by rank 0 before it sends and by every worker before it allocates. The limits are those of one request.
inline bool validate_batch(const WireVisionEncodeHeader* batch, size_t count, std::string* err_out = nullptr) {
    const auto fail = [&](const char* why) {
        if (err_out) *err_out = why;
        return false;
    };
    if (!batch || !valid_batch_size(count)) return fail("invalid image count in CMD_VISION_ENCODE_DP");
    uint64_t tokens = 0ULL;
    for (size_t k = 0u; k < count; ++k) {
        if (!vision_tp::validate_wire_vision_encode_header(batch[k], err_out)) return false;
        if (batch[k].flags != vision_tp::kVisionEncodeFlagNone) return fail("flags are not used in CMD_VISION_ENCODE_DP");
        for (size_t j = 0u; j < k; ++j) {
            if (batch[j].encode_seq == batch[k].encode_seq) return fail("repeated encode_seq in CMD_VISION_ENCODE_DP");
        }
        tokens += span_bytes(batch[k].n_vit_h, batch[k].n_vit_w) / (vision::kVisionTextHidden * sizeof(uint16_t));
    }
    if (tokens > vision::kVisionMaxTokensPerReq) return fail("too many image tokens in CMD_VISION_ENCODE_DP");
    return true;
}

// Rank 0: sends each worker the patches of its own images. `patches(k)` returns the BF16 patches of image k,
// valid until the next call. `send(rank, data, bytes)` returns false on timeout or disconnect.
template <typename PatchesFn, typename SendFn>
bool scatter_patches(uint32_t world, const std::vector<WireVisionEncodeHeader>& batch, PatchesFn&& patches, SendFn&& send) {
    const Plan plan{world, static_cast<uint32_t>(batch.size())};
    for (uint32_t r = 1u; r < world; ++r) {
        for (uint32_t k = 0u; k < plan.count; ++k) {
            if (plan.owner(k) != r) continue;
            const void* data = patches(k);
            if (!data || !send(r, data, static_cast<size_t>(batch[k].patch_bytes))) return false;
        }
    }
    return true;
}

// Worker: reads the patches of its own images back to back into `out`. `read(data, bytes)` as `send` above.
template <typename ReadFn>
bool read_own_patches(uint32_t rank, uint32_t world, const std::vector<WireVisionEncodeHeader>& batch,
                      std::vector<uint16_t>& out, ReadFn&& read) {
    const Plan plan{world, static_cast<uint32_t>(batch.size())};
    size_t bytes = 0u;
    for (uint32_t k = 0u; k < plan.count; ++k) {
        if (plan.owner(k) == rank) bytes += batch[k].patch_bytes;
    }
    out.resize(bytes / sizeof(uint16_t));
    return bytes == 0u || read(out.data(), bytes);
}

// Worker: one report per image. A failed image has no span, and the caller must abort the mesh after it.
template <typename SendFn>
bool send_report(const WireVisionEncodeHeader& h, uint32_t rank, const void* span, SendFn&& send) {
    const WireVisionEncodeAck ack = vision_tp::make_wire_vision_encode_ack(h, rank, span != nullptr);
    return send(&ack, sizeof(ack)) && (!span || send(span, span_bytes(h.n_vit_h, h.n_vit_w)));
}

// Rank 0: receives the report for one image into `span`. After a failure more reports may still be on the wire,
// so the caller must abort the mesh.
template <typename RecvFn>
bool recv_report(const WireVisionEncodeHeader& h, uint32_t owner, void* span, RecvFn&& recv, std::string* err_out = nullptr) {
    WireVisionEncodeAck ack{};
    if (!recv(&ack, sizeof(ack))) {
        if (err_out) *err_out = "rank " + std::to_string(owner) + ": no report (timeout or disconnect)";
        return false;
    }
    if (!vision_tp::validate_wire_vision_encode_ack(ack, owner, h.encode_seq, h.n_vit_h, h.n_vit_w, err_out)) return false;
    if (!recv(span, span_bytes(h.n_vit_h, h.n_vit_w))) {
        if (err_out) *err_out = "rank " + std::to_string(owner) + ": incomplete image features";
        return false;
    }
    return true;
}

// Startup agreement: unchanged while off, so four-node deployments keep their digest. The tag digit is the
// revision of the exchange above.
inline uint64_t fold_startup_agreement(uint64_t digest, bool active, uint32_t world_size) noexcept {
    if (!active) return digest;
    for (const uint8_t b : {uint8_t('V'), uint8_t('D'), uint8_t('P'), uint8_t('1'), static_cast<uint8_t>(world_size)}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

} // namespace ds41::vision_dp
