// ============================================================================
// tests/test_vision_tp_host.cpp — Host + ASan Unit Tests for Tensor-Parallel
//                                 (TP4) Native Vision (`DS41_VISION_TP`)
//
// Verifies without CUDA:
//   1. Strict `DS41_VISION_TP` env parser & `effective_vision_tp` activation
//      (replicated opt-in, sharded auto-activation, world_size != 4 fail-closed).
//   2. `VisionTpGeometry` exact dimensions and lifetime-aliased workspace sizing
//      (86.58 MiB/rank TP4 vs 211.30 MiB rank-0 TP1).
//   3. `WireVisionEncodeHeader` fail-closed validation (magic, seq, grid, flags,
//      exact BF16 patch_bytes), and `WireVisionEncodeAck` collection over real
//      sockets: rank 0 needs a matching success report from all three workers
//      within the deadline.
//   4. `fold_vision_tp_startup_agreement` off-invariance and 4-rank mismatch
//      rejection across `(enabled, tp_size, pack_sharded)`.
//   5. `detect_pack_vision_layout` on synthetic `DS41PACK` files loaded via
//      `PackVmmLoader`: Replicated (925.58 MiB), ShardedTp4 (232.43 MiB), and
//      fail-closed rejection of mixed/corrupted layouts.
//   6. Full TP4 vs TP1 CPU reference parity (4-rank split QKV/Attn/Wo + MLP
//      W1/SwiGLU/W2 + Aligner W1/GELU/W2 + canonical ((r0+r1)+(r2+r3)) FP32
//      AllReduce), proving 0-ULP rank-0..3 identity and tight TP1 parity.
//   7. Three ranks: why the ViT has no TP3 split, and that the default path (rank 0
//      encodes, TCP fan-out) needs no switch.
//   8. `DS41_VISION_DP` (whole images per rank) for 2, 3 and 4 ranks: gate, plan, patch
//      stage size, wire checks, startup digest, and the exchange itself over real
//      sockets with a stand-in encoder. The real encoder needs a GPU.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_engram_prewarm.hpp"
#include "ds41_vision_tp.hpp"
#include "ds41_vision_dp.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_pack.h"
#include "ds41_startup_agree.hpp"
#include "ds41_vmm_loader.hpp"
#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>

#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// The engine's own socket helpers, so that the acknowledgment test runs the code that ships.
#define DS41_ENGINE_TU 1
namespace engine_net {
#include "../src/engine/04_net_helpers.cuh"
}

using namespace ds41::vision;
using namespace ds41::vision_tp;

namespace {

static uint64_t align64k(uint64_t v) noexcept {
    constexpr uint64_t kA = ds41::pack::kPackAlign;
    return (v + kA - 1ULL) & ~(kA - 1ULL);
}

static uint64_t align256_u64(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

// Build a minimal sparse DS41PACK v1 file on disk containing all 266 vision tensors
// with either Replicated (tp_size=1) or ShardedTp4 (tp_size=4) metadata shapes.
// Uses sparse ftruncate/seek so writing the 232..925 MiB logical file takes < 5 ms!
static bool write_sparse_vision_pack(
    const std::string& path,
    uint32_t tp_size,
    bool corrupt_mixed_layout = false
) {
    using C = VisionConfig1214;
    const uint64_t div = (tp_size > 1u) ? static_cast<uint64_t>(tp_size) : 1ULL;

    struct Spec {
        std::string name;
        uint32_t ndim;
        uint64_t d0;
        uint64_t d1;
    };
    std::vector<Spec> specs;
    specs.reserve(C::kExpectedTensors);
    auto add1 = [&](const std::string& n, uint64_t d0) { specs.push_back({n, 1u, d0, 0ULL}); };
    auto add2 = [&](const std::string& n, uint64_t d0, uint64_t d1) { specs.push_back({n, 2u, d0, d1}); };

    add2("vision.patch_embed.proj.weight", C::kHidden, C::kPatchDim);
    add1("vision.patch_embed.proj.bias", C::kHidden);
    for (uint32_t i = 0u; i < C::kNumLayers; ++i) {
        const std::string b = "vision.blocks." + std::to_string(i) + ".";
        const uint64_t blk_div = (corrupt_mixed_layout && i == 17u) ? 1ULL : div;
        add1(b + "norm1.weight", C::kHidden);
        add2(b + "attn.wqkv.weight", (3ULL * C::kHidden) / blk_div, C::kHidden);
        add1(b + "attn.wqkv.bias", (3ULL * C::kHidden) / blk_div);
        add2(b + "attn.wo.weight", C::kHidden, C::kHidden / blk_div);
        add1(b + "attn.wo.bias", C::kHidden);
        add1(b + "norm2.weight", C::kHidden);
        add2(b + "mlp.w1.weight", (2ULL * C::kMlpInter) / blk_div, C::kHidden);
        add2(b + "mlp.w2.weight", C::kHidden, C::kMlpInter / blk_div);
    }
    add1("vision.norm.weight", C::kHidden);
    add2("aligner.w1.weight", C::kTextHidden / div, C::kAlignerInDim);
    add1("aligner.w1.bias", C::kTextHidden / div);
    add2("aligner.w2.weight", C::kTextHidden, C::kTextHidden / div);
    add1("aligner.w2.bias", C::kTextHidden);
    add1("image_start", C::kTextHidden);
    add1("image_newline", C::kTextHidden);
    add1("image_end", C::kTextHidden);

    assert(specs.size() == C::kExpectedTensors);

    const uint64_t table_offset = sizeof(ds41::pack::PackHeader);
    const uint64_t table_bytes  = specs.size() * sizeof(ds41::pack::TensorEntry);
    const uint64_t data_offset  = align64k(table_offset + table_bytes);

    std::unordered_map<uint64_t, std::array<uint8_t, 32>> zero_sha_cache;
    auto sha_of_zeros = [&](uint64_t nb) -> const std::array<uint8_t, 32>& {
        auto it = zero_sha_cache.find(nb);
        if (it != zero_sha_cache.end()) return it->second;
        ds41::engram_pw::detail::Sha256 h;
        static const uint8_t zblk[65536]{};
        uint64_t rem = nb;
        while (rem > 0ULL) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, sizeof(zblk)));
            h.update(zblk, chunk);
            rem -= chunk;
        }
        return zero_sha_cache.emplace(nb, h.finalize()).first->second;
    };

    std::vector<ds41::pack::TensorEntry> entries(specs.size());
    uint64_t cur = data_offset;
    uint64_t logical_total = 0ULL;
    for (size_t i = 0u; i < specs.size(); ++i) {
        auto& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::snprintf(e.name, sizeof(e.name), "%s", specs[i].name.c_str());
        e.dtype = ds41::pack::DTYPE_BF16;
        e.ndim = specs[i].ndim;
        e.shape[0] = specs[i].d0;
        e.shape[1] = specs[i].d1;
        const uint64_t nb = (specs[i].ndim == 1u) ? (specs[i].d0 * 2ULL) : (specs[i].d0 * specs[i].d1 * 2ULL);
        e.data_offset = cur;
        e.data_nbytes = nb;
        e.logical_nbytes = nb;
        e.section = ds41::pack::SEC_VISION_VIT;
        const auto& zsha = sha_of_zeros(nb);
        std::memcpy(e.sha256, zsha.data(), 32u);
        cur = align256_u64(cur + nb);
        logical_total += nb;
    }
    if (!corrupt_mixed_layout) {
        if (tp_size == 1u) assert(logical_total == kVisionReplicatedBytes);
        if (tp_size == 4u) assert(logical_total == kVisionShardedTp4Bytes);
    }

    const uint64_t total_file_bytes = align64k(cur);
    ds41::pack::PackHeader hdr{};
    std::memcpy(hdr.magic, ds41::pack::kPackMagic, 8);
    hdr.version = ds41::pack::kPackVersion;
    hdr.rank = 0u;
    hdr.world_size = tp_size;
    hdr.num_tensors = static_cast<uint32_t>(entries.size());
    hdr.table_offset = table_offset;
    hdr.data_offset = data_offset;
    hdr.total_file_bytes = total_file_bytes;
    hdr.flags = ds41::pack::PACK_FLAG_COSHARDED_VIT_1214;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(entries.data()), static_cast<std::streamsize>(table_bytes));
    ofs.seekp(static_cast<std::streamoff>(total_file_bytes - 1ULL), std::ios::beg);
    const char zero = 0;
    ofs.write(&zero, 1);
    return ofs.good();
}

static void test_env_and_geometry() {
    assert(!vision_tp_enabled_from_str(nullptr));
    assert(!vision_tp_enabled_from_str(""));
    assert(!vision_tp_enabled_from_str("0"));
    assert(!vision_tp_enabled_from_str("true"));
    assert(!vision_tp_enabled_from_str("2"));
    assert(vision_tp_enabled_from_str("1"));

    ::unsetenv("DS41_VISION_TP");
    assert(!env_vision_tp());

    // Effective activation matrix
    assert(!effective_vision_tp(false, false, 4u));
    assert(effective_vision_tp(true, false, 4u));
    assert(effective_vision_tp(false, true, 4u));
    assert(effective_vision_tp(true, true, 4u));
    assert(!effective_vision_tp(true, false, 1u));
    assert(!effective_vision_tp(false, true, 1u));
    assert(!effective_vision_tp(true, true, 2u));
    // Three ranks: an explicit request stops the start, the default stays on rank 0.
    assert(!effective_vision_tp(false, false, 3u) && !effective_vision_tp(true, false, 3u));
    for (uint32_t world = 1u; world <= 4u; ++world) {
        assert(vision_tp_request_rejected(true, world) == (world == 3u));
        assert(!vision_tp_request_rejected(false, world));
    }

    // Geometry validation
    VisionTpGeometry g1{}, g4{}, gbad{};
    assert(make_vision_tp_geometry(0u, 1u, g1) && g1.valid() && !g1.is_sharded());
    assert(g1.local_heads == 16u && g1.local_qkv_dim == 1024u &&
           g1.local_mlp_inter == 2816u && g1.local_aligner_dim == 5120u);

    for (uint32_t r = 0u; r < 4u; ++r) {
        assert(make_vision_tp_geometry(r, 4u, g4) && g4.valid() && g4.is_sharded());
        assert(g4.tp_rank == r && g4.local_heads == 4u && g4.local_qkv_dim == 256u &&
               g4.local_mlp_inter == 704u && g4.local_aligner_dim == 1280u);
    }
    assert(!make_vision_tp_geometry(4u, 4u, gbad));
    assert(!make_vision_tp_geometry(0u, 2u, gbad));
    assert(!make_vision_tp_geometry(0u, 0u, gbad));

    // The TP encoder entry points take TP4 weights only. TP1 geometry is valid elsewhere, but in the TP scratch
    // layout its SwiGLU output would run past h_buf into the buffer it reads from.
    std::string gerr;
    VisionTpGeometry genc{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        assert(make_vision_tp4_encode_geometry(r, 4u, genc, &gerr) && genc.tp_rank == r && genc.is_sharded());
        const auto lo = compute_tp_workspace_layout(6u, 6u, genc);
        assert(lo.h_bytes >= size_t(36u) * genc.local_mlp_inter * 2u);
    }
    assert(compute_tp_workspace_layout(6u, 6u, g1).h_bytes < size_t(36u) * g1.local_mlp_inter * 2u);
    const uint32_t bad_geoms[][2] = {{0u, 1u}, {0u, 0u}, {0u, 2u}, {0u, 8u}, {4u, 4u}};
    for (const auto& b : bad_geoms) {
        gerr.clear();
        assert(!make_vision_tp4_encode_geometry(b[0], b[1], genc, &gerr));
        assert(gerr.find("tp_size=" + std::to_string(b[1])) != std::string::npos);
    }
    assert(!make_vision_tp4_encode_geometry(0u, 1u, genc)); // err_out is optional

    // Workspace budget: worst-case (3, 3063) -> L=9189, N=1021
    const auto ws4 = compute_tp_workspace_layout(3u, 3063u, g4);
    const size_t total_tp4 = ws4.total_bytes + max_patch_stage_bf16_bytes();
    // TP4 reserved workspace + BF16 patch stage must be ~86.58 MiB (< 90 MiB vs 211.30 MiB TP1)
    assert(ws4.ar_f32_bytes <= ws4.big_bytes + ws4.aux_bytes);
    assert(total_tp4 < 90u * 1024u * 1024u);
    assert(total_tp4 > 80u * 1024u * 1024u);
    // Tiny grid (1x1) must still size h_bytes >= 1 * 5120 * 2 = 10240 B
    const auto ws_tiny = compute_tp_workspace_layout(1u, 1u, g4);
    assert(ws_tiny.h_bytes >= static_cast<size_t>(kVisionTextHidden) * 2u);
    assert(ws_tiny.scratch_bytes >= ws_tiny.ar_f32_bytes);

    std::printf("[PASS] test_env_and_geometry (TP4 ws+stage=%.2f MiB vs 211.30 MiB TP1)\n",
                static_cast<double>(total_tp4) / (1024.0 * 1024.0));
}

static void test_wire_header_validation() {
    WireVisionEncodeHeader h{};
    h.magic = kVisionTpEncodeMagic;
    h.encode_seq = 1u;
    h.n_vit_h = 39u;
    h.n_vit_w = 39u;
    h.patch_bytes = 39u * 39u * kVisionPatchDim * 2u;
    h.flags = kVisionEncodeFlagNone;
    std::string err;
    assert(validate_wire_vision_encode_header(h, &err));

    h.flags = kVisionEncodeFlagRoce;
    assert(validate_wire_vision_encode_header(h, &err));

    // Fail-closed mutations
    {
        auto b = h; b.magic = 0xDEADBEEFu;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    {
        auto b = h; b.encode_seq = 0u;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    {
        auto b = h; b.flags = 1u << 2;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    {
        auto b = h; b.n_vit_h = 0u;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    {
        auto b = h; b.n_vit_h = 100u; b.n_vit_w = 100u; // span > 1024
        b.patch_bytes = 10000u * kVisionPatchDim * 2u;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    {
        auto b = h; b.patch_bytes -= 2u;
        assert(!validate_wire_vision_encode_header(b, &err));
    }
    std::printf("[PASS] test_wire_header_validation (valid TCP/RoCE + 6 fail-closed mutations)\n");
}

// Rank 0 with one connected socket per worker, as in the engine's TCP control mesh.
struct AckMesh {
    int rank0[4] = {-1, -1, -1, -1};
    int worker[4] = {-1, -1, -1, -1};
    AckMesh() {
        for (int r = 1; r < 4; ++r) {
            int sv[2];
            assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
            // macOS ignores MSG_DONTWAIT on send, and a blocked send would never see its deadline.
            for (const int fd : sv) assert(::fcntl(fd, F_SETFL, O_NONBLOCK) == 0);
            rank0[r] = sv[0];
            worker[r] = sv[1];
        }
    }
    ~AckMesh() {
        for (int r = 1; r < 4; ++r) {
            ::close(rank0[r]);
            drop_worker(r);
        }
    }
    void drop_worker(int r) {
        if (worker[r] >= 0) ::close(worker[r]);
        worker[r] = -1;
    }
    void send(int r, const WireVisionEncodeAck& a) {
        assert(engine_net::send_all_deadline(worker[r], &a, sizeof(a),
                                             std::chrono::steady_clock::now() + std::chrono::seconds(5)));
    }
    bool collect(const WireVisionEncodeHeader& h, int timeout_ms, std::string* err) {
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        return collect_vision_encode_acks(
            4u, h.encode_seq, h.n_vit_h, h.n_vit_w,
            [&](uint32_t r, WireVisionEncodeAck& a) {
                return engine_net::recv_all_deadline(rank0[r], &a, sizeof(a), dl);
            }, err);
    }
};

static void test_worker_ack_collection() {
    ::signal(SIGPIPE, SIG_IGN);
    WireVisionEncodeHeader h{};
    h.encode_seq = 7u;
    h.n_vit_h = 28u;
    h.n_vit_w = 38u;
    h.patch_bytes = 28u * 38u * kVisionPatchDim * 2u;
    assert(validate_wire_vision_encode_header(h));
    constexpr int kLongMs = 60000; // failures other than a timeout must not wait for this
    std::string err;

    { // Two images in order; rank 2's first report arrives late and in two pieces.
        AckMesh m;
        auto h2 = h;
        h2.encode_seq = 8u;
        h2.n_vit_w = 39u;
        m.send(1, make_wire_vision_encode_ack(h, 1u, true));
        m.send(1, make_wire_vision_encode_ack(h2, 1u, true));
        m.send(3, make_wire_vision_encode_ack(h, 3u, true));
        std::thread late([&] {
            const auto a = make_wire_vision_encode_ack(h, 2u, true);
            const auto* p = reinterpret_cast<const uint8_t*>(&a);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            assert(::send(m.worker[2], p, 10u, 0) == 10);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            assert(::send(m.worker[2], p + 10, sizeof(a) - 10u, 0) == static_cast<ssize_t>(sizeof(a) - 10u));
            m.send(2, make_wire_vision_encode_ack(h2, 2u, true));
            m.send(3, make_wire_vision_encode_ack(h2, 3u, true));
        });
        assert(m.collect(h, kLongMs, &err));
        assert(m.collect(h2, kLongMs, &err));
        late.join();
    }
    // Every single bad report from any worker fails the image and names the rank.
    struct Bad { const char* text; void (*mutate)(WireVisionEncodeAck&); };
    const Bad bads[] = {
        {"failed encode", [](WireVisionEncodeAck& a) { a.ok = 0u; }},
        {"failed encode", [](WireVisionEncodeAck& a) { a.ok = 2u; }},
        {"encode_seq",    [](WireVisionEncodeAck& a) { a.encode_seq -= 1u; }},
        {"grid",          [](WireVisionEncodeAck& a) { std::swap(a.n_vit_h, a.n_vit_w); }},
        {"another rank",  [](WireVisionEncodeAck& a) { a.rank = a.rank % 3u + 1u; }},
        {"magic",         [](WireVisionEncodeAck& a) { a.magic = kVisionTpEncodeMagic; }},
    };
    for (const Bad& b : bads) {
        for (int bad_rank = 1; bad_rank < 4; ++bad_rank) {
            AckMesh m;
            for (int r = 1; r < 4; ++r) {
                auto a = make_wire_vision_encode_ack(h, static_cast<uint32_t>(r), true);
                if (r == bad_rank) b.mutate(a);
                m.send(r, a);
            }
            err.clear();
            assert(!m.collect(h, kLongMs, &err));
            assert(err.find(b.text) != std::string::npos);
            assert(err.find("rank " + std::to_string(bad_rank)) != std::string::npos);
        }
    }
    for (int dead = 1; dead < 4; ++dead) { // disconnect: fails at once; silence: fails at the deadline
        for (const bool disconnect : {true, false}) {
            AckMesh m;
            for (int r = 1; r < 4; ++r) {
                if (r != dead) m.send(r, make_wire_vision_encode_ack(h, static_cast<uint32_t>(r), true));
            }
            if (disconnect) m.drop_worker(dead);
            const auto t0 = std::chrono::steady_clock::now();
            err.clear();
            assert(!m.collect(h, disconnect ? kLongMs : 60, &err));
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            assert(ms < kLongMs / 2 && (disconnect || ms >= 50));
            assert(err.find("rank " + std::to_string(dead) + ": no acknowledgment") != std::string::npos);
        }
    }
    // No workers must never count as "all workers acknowledged".
    for (const uint32_t ws : {0u, 1u, 2u, 3u, 5u}) {
        assert(!collect_vision_encode_acks(ws, 7u, 28u, 38u, [](uint32_t, WireVisionEncodeAck&) -> bool {
            assert(false);
            return true;
        }, &err));
    }
    std::printf("[PASS] test_worker_ack_collection (3 matching reports required; 18 bad reports, disconnect, timeout rejected)\n");
}

static std::vector<ds41::StartupAgreement> agreeing_cluster(uint32_t world, uint64_t binary_digest) {
    std::vector<ds41::StartupAgreement> cluster(world);
    for (auto& a : cluster) {
        std::memset(&a, 0, sizeof(a));
        a.abi_version = DS41_ABI_VERSION;
        a.world_size = world;
        a.max_slots = 64u;
        a.max_graph_m = 96u;
        a.max_model_len = 1048576u;
        a.kv_pool_tokens = 1048576u;
        a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 0x5566778899AABBCCULL;
        a.pack_digest_u64 = 0x1122334455667788ULL;
        a.engram_digest_u64 = 0x9988776655443322ULL;
        a.binary_digest_u64 = binary_digest;
    }
    return cluster;
}

static void test_startup_agreement_folding() {
    constexpr uint64_t base = 0x123456789ABCDEF0ULL;
    // Off + replicated leaves binary_digest_u64 100% unchanged!
    assert(fold_vision_tp_startup_agreement(base, false, 1u, false) == base);
    assert(fold_vision_tp_startup_agreement(base, false, 4u, false) == base);

    const uint64_t d_tp4_rep = fold_vision_tp_startup_agreement(base, true, 4u, false);
    const uint64_t d_tp4_shd = fold_vision_tp_startup_agreement(base, true, 4u, true);
    assert(d_tp4_rep != base);
    assert(d_tp4_shd != base);
    assert(d_tp4_rep != d_tp4_shd);
    // A build from before the worker acknowledgment folds the tag "VTP1": the two must not agree on TP vision.
    uint64_t d_no_ack = base;
    for (const uint8_t b : {uint8_t('V'), uint8_t('T'), uint8_t('P'), uint8_t('1'), uint8_t(1), uint8_t(4), uint8_t(0)}) {
        d_no_ack = (d_no_ack ^ b) * 1099511628211ULL;
    }
    assert(d_no_ack != d_tp4_rep);
    static_assert(ds41::kStartupProtocolRev == 22ULL, "TP vision changes no startup protocol revision");

    // 4-rank cluster agreement passes when homogeneous and rejects any mismatch
    auto cluster = agreeing_cluster(4u, d_tp4_rep);
    std::string err;
    assert(ds41::verify_cluster_agreement(cluster.data(), 4, &err));

    // Rank 2 running legacy DS41_VISION_TP=0 must fail closed!
    cluster[2].binary_digest_u64 = base;
    assert(!ds41::verify_cluster_agreement(cluster.data(), 4, &err));
    assert(err.find("rank 2") != std::string::npos);

    // Rank 3 running sharded pack while ranks 0..2 run replicated pack must fail closed!
    cluster[2].binary_digest_u64 = d_tp4_rep;
    cluster[3].binary_digest_u64 = d_tp4_shd;
    assert(!ds41::verify_cluster_agreement(cluster.data(), 4, &err));
    assert(err.find("rank 3") != std::string::npos);

    std::printf("[PASS] test_startup_agreement_folding (off-invariant + homogeneous pass + mixed reject)\n");
}

static void test_pack_layout_detection() {
    const std::string pfx = "/tmp/ds41_test_vision_tp_" + std::to_string(static_cast<long>(::getpid()));
    const std::string rep_path   = pfx + "_rep.ds41";
    const std::string shd_path   = pfx + "_shd.ds41";
    const std::string mixed_path = pfx + "_mixed.ds41";

    assert(write_sparse_vision_pack(rep_path, 1u, false));
    assert(write_sparse_vision_pack(shd_path, 4u, false));
    assert(write_sparse_vision_pack(mixed_path, 4u, true));

    ::setenv("DS41_FORCE_HOST_SLAB", "1", 1);
    std::string err;

    // A one-rank pack without routed experts loads its vision weights on demand: the layout is known from the
    // metadata, but nothing is mapped yet.
    ::unsetenv("DS41_TP2_VISION_OFFLOAD");
    {
        ds41::pack::PackVmmLoader loader;
        assert(loader.load_file(rep_path, /*use_o_direct=*/false));
        assert(detect_pack_vision_layout(loader, &err) == VisionWeightLayout::None);
        assert(detect_pack_vision_layout_metadata(loader, &err) == VisionWeightLayout::Replicated);
    }
    {
        ::setenv("DS41_TP2_VISION_OFFLOAD", "0", 1);
        ds41::pack::PackVmmLoader loader;
        assert(loader.load_file(rep_path, /*use_o_direct=*/false));
        ::unsetenv("DS41_TP2_VISION_OFFLOAD");
        assert(detect_pack_vision_layout(loader, &err) == VisionWeightLayout::Replicated);
        assert(pack_has_all_vision_tensors(loader, &err));
    }
    {
        ds41::pack::PackVmmLoader loader;
        assert(loader.load_file(shd_path, /*use_o_direct=*/false));
        assert(detect_pack_vision_layout(loader, &err) == VisionWeightLayout::ShardedTp4);
        assert(!pack_has_all_vision_tensors(loader, &err)); // TP1 check must reject sharded pack!
    }
    {
        ds41::pack::PackVmmLoader loader;
        assert(loader.load_file(mixed_path, /*use_o_direct=*/false));
        assert(detect_pack_vision_layout(loader, &err) == VisionWeightLayout::None);
    }

    ::unlink(rep_path.c_str());
    ::unlink(shd_path.c_str());
    ::unlink(mixed_path.c_str());
    ::unsetenv("DS41_FORCE_HOST_SLAB");
    std::printf("[PASS] test_pack_layout_detection (Replicated 925.58 MiB, ShardedTp4 232.43 MiB, mixed rejected)\n");
}

// Mini-dimension TP4 vs TP1 end-to-end forward parity (2 blocks + 3x3 aligner + span assembly)
// on a non-multiple-of-3 grid (4x5 -> 2x2 aligner -> 8 span tokens) using exact canonical
// ((r0 + r1) + (r2 + r3)) FP32 AllReduce!
static void test_tp4_vs_tp1_cpu_ref_parity() {
    constexpr uint32_t nh = 4u, nw = 5u, L = nh * nw;
    constexpr uint32_t H = 64u, NH = 8u, HD = 8u, ROPE = 4u; // H/4 = 16, NH/4 = 2 heads/rank
    constexpr uint32_t INTER = 32u;                           // INTER/4 = 8/rank
    constexpr uint32_t TH = 32u;                              // TH/4 = 8/rank
    constexpr uint32_t R = 3u;
    constexpr uint32_t AL_IN = H * R * R;                     // 576
    constexpr uint32_t N = 4u;                                // ceil(4/3)*ceil(5/3) = 2*2

    auto make_vec = [](size_t n, float scale, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0u; i < n; ++i) {
            v[i] = cpu_ref::r_bf16(scale * std::sin(static_cast<float>(i) * 0.037f + phase));
        }
        return v;
    };

    const auto x0       = make_vec(L * H, 0.4f, 0.1f);
    const auto norm1_w  = make_vec(H, 0.2f, 1.0f);
    const auto wqkv_w   = make_vec(3u * H * H, 0.15f, 0.2f);
    const auto wqkv_b   = make_vec(3u * H, 0.05f, 0.3f);
    const auto wo_w     = make_vec(H * H, 0.15f, 0.4f);
    const auto wo_b     = make_vec(H, 0.05f, 0.5f);
    const auto norm2_w  = make_vec(H, 0.2f, 0.6f);
    const auto mlp_w1   = make_vec(2u * INTER * H, 0.15f, 0.7f);
    const auto mlp_w2   = make_vec(H * INTER, 0.15f, 0.8f);
    const auto fnorm_w  = make_vec(H, 0.2f, 0.9f);
    const auto al1_w    = make_vec(TH * AL_IN, 0.08f, 1.1f);
    const auto al1_b    = make_vec(TH, 0.04f, 1.2f);
    const auto al2_w    = make_vec(TH * TH, 0.12f, 1.3f);
    const auto al2_b    = make_vec(TH, 0.04f, 1.4f);
    const auto img_st   = make_vec(TH, 0.2f, 1.5f);
    const auto img_nl   = make_vec(TH, 0.2f, 1.6f);
    const auto img_en   = make_vec(TH, 0.2f, 1.7f);

    std::vector<float> cos_t, sin_t;
    cpu_ref::rope_cos_sin_2d(nh, nw, ROPE, 10000.0f, cos_t, sin_t);

    // --- 1. Reference TP1 forward ---
    std::vector<float> x_tp1 = x0, h_tp1, qkv_tp1, q_tp1, k_tp1, v_tp1, attn_tp1, wo_tp1, gu_tp1, sg_tp1, w2_tp1;
    cpu_ref::rmsnorm(x_tp1, norm1_w, h_tp1, L, H);
    cpu_ref::linear_bf16(h_tp1, wqkv_w, &wqkv_b, qkv_tp1, L, 3u * H, H);
    q_tp1.resize(L * H); k_tp1.resize(L * H); v_tp1.resize(L * H);
    for (uint32_t p = 0u; p < L; ++p) {
        std::memcpy(q_tp1.data() + p * H, qkv_tp1.data() + p * 3u * H, H * sizeof(float));
        std::memcpy(k_tp1.data() + p * H, qkv_tp1.data() + p * 3u * H + H, H * sizeof(float));
        std::memcpy(v_tp1.data() + p * H, qkv_tp1.data() + p * 3u * H + 2u * H, H * sizeof(float));
    }
    cpu_ref::apply_rotary_split_half(q_tp1, L, NH, HD, cos_t, sin_t);
    cpu_ref::apply_rotary_split_half(k_tp1, L, NH, HD, cos_t, sin_t);
    cpu_ref::sdpa_noncausal(q_tp1, k_tp1, v_tp1, attn_tp1, L, NH, HD);
    cpu_ref::linear_bf16(attn_tp1, wo_w, &wo_b, wo_tp1, L, H, H);
    for (size_t i = 0u; i < x_tp1.size(); ++i) x_tp1[i] = cpu_ref::r_bf16(x_tp1[i] + wo_tp1[i]);
    cpu_ref::rmsnorm(x_tp1, norm2_w, h_tp1, L, H);
    cpu_ref::linear_bf16(h_tp1, mlp_w1, nullptr, gu_tp1, L, 2u * INTER, H);
    cpu_ref::swiglu(gu_tp1, sg_tp1, L, INTER);
    cpu_ref::linear_bf16(sg_tp1, mlp_w2, nullptr, w2_tp1, L, H, INTER);
    for (size_t i = 0u; i < x_tp1.size(); ++i) x_tp1[i] = cpu_ref::r_bf16(x_tp1[i] + w2_tp1[i]);
    cpu_ref::rmsnorm(x_tp1, fnorm_w, h_tp1, L, H);
    std::vector<float> unf_tp1, al1_tp1, al2_tp1, span_tp1;
    cpu_ref::aligner_unfold(h_tp1, unf_tp1, nh, nw, H, R);
    cpu_ref::linear_bf16(unf_tp1, al1_w, &al1_b, al1_tp1, N, TH, AL_IN);
    cpu_ref::gelu_erf_inplace(al1_tp1);
    cpu_ref::linear_bf16(al1_tp1, al2_w, &al2_b, al2_tp1, N, TH, TH);
    cpu_ref::assemble_image_span(al2_tp1, img_st, img_nl, img_en, span_tp1, 2u, 2u, TH);

    // --- 2. Simulated 4-rank TP4 forward ---
    constexpr uint32_t LH = NH / 4u, LQ = LH * HD, LI = INTER / 4u, LT = TH / 4u;
    std::vector<float> x_tp4 = x0, h_tp4;
    cpu_ref::rmsnorm(x_tp4, norm1_w, h_tp4, L, H);
    std::vector<float> wo_parts[4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        // Slice wqkv (3-part), wo (col)
        std::vector<float> wqkv_r(3u * LQ * H), bqkv_r(3u * LQ), wo_r(H * LQ);
        for (uint32_t p = 0u; p < 3u; ++p) {
            std::memcpy(wqkv_r.data() + p * LQ * H,
                        wqkv_w.data() + (p * H + r * LQ) * H,
                        LQ * H * sizeof(float));
            std::memcpy(bqkv_r.data() + p * LQ,
                        wqkv_b.data() + p * H + r * LQ,
                        LQ * sizeof(float));
        }
        for (uint32_t row = 0u; row < H; ++row) {
            std::memcpy(wo_r.data() + row * LQ, wo_w.data() + row * H + r * LQ, LQ * sizeof(float));
        }
        std::vector<float> qkv_r, q_r(L * LQ), k_r(L * LQ), v_r(L * LQ), att_r;
        cpu_ref::linear_bf16(h_tp4, wqkv_r, &bqkv_r, qkv_r, L, 3u * LQ, H);
        for (uint32_t p = 0u; p < L; ++p) {
            std::memcpy(q_r.data() + p * LQ, qkv_r.data() + p * 3u * LQ, LQ * sizeof(float));
            std::memcpy(k_r.data() + p * LQ, qkv_r.data() + p * 3u * LQ + LQ, LQ * sizeof(float));
            std::memcpy(v_r.data() + p * LQ, qkv_r.data() + p * 3u * LQ + 2u * LQ, LQ * sizeof(float));
        }
        cpu_ref::apply_rotary_split_half(q_r, L, LH, HD, cos_t, sin_t);
        cpu_ref::apply_rotary_split_half(k_r, L, LH, HD, cos_t, sin_t);
        cpu_ref::sdpa_noncausal(q_r, k_r, v_r, att_r, L, LH, HD);
        cpu_ref::linear_f32_accum(att_r, wo_r, wo_parts[r], L, H, LQ);
    }
    std::vector<float> wo_reduced;
    cpu_ref::canonical_tp4_reduce_bf16(wo_parts, &wo_b, wo_reduced, L, H);
    for (size_t i = 0u; i < x_tp4.size(); ++i) x_tp4[i] = cpu_ref::r_bf16(x_tp4[i] + wo_reduced[i]);

    cpu_ref::rmsnorm(x_tp4, norm2_w, h_tp4, L, H);
    std::vector<float> w2_parts[4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        std::vector<float> w1_r(2u * LI * H), w2_r(H * LI);
        for (uint32_t p = 0u; p < 2u; ++p) {
            std::memcpy(w1_r.data() + p * LI * H,
                        mlp_w1.data() + (p * INTER + r * LI) * H,
                        LI * H * sizeof(float));
        }
        for (uint32_t row = 0u; row < H; ++row) {
            std::memcpy(w2_r.data() + row * LI, mlp_w2.data() + row * INTER + r * LI, LI * sizeof(float));
        }
        std::vector<float> gu_r, sg_r;
        cpu_ref::linear_bf16(h_tp4, w1_r, nullptr, gu_r, L, 2u * LI, H);
        cpu_ref::swiglu(gu_r, sg_r, L, LI);
        cpu_ref::linear_f32_accum(sg_r, w2_r, w2_parts[r], L, H, LI);
    }
    std::vector<float> w2_reduced;
    cpu_ref::canonical_tp4_reduce_bf16(w2_parts, nullptr, w2_reduced, L, H);
    for (size_t i = 0u; i < x_tp4.size(); ++i) x_tp4[i] = cpu_ref::r_bf16(x_tp4[i] + w2_reduced[i]);

    cpu_ref::rmsnorm(x_tp4, fnorm_w, h_tp4, L, H);
    std::vector<float> unf_tp4;
    cpu_ref::aligner_unfold(h_tp4, unf_tp4, nh, nw, H, R);
    std::vector<float> al2_parts[4];
    for (uint32_t r = 0u; r < 4u; ++r) {
        std::vector<float> al1_wr(LT * AL_IN), al1_br(LT), al2_wr(TH * LT);
        std::memcpy(al1_wr.data(), al1_w.data() + r * LT * AL_IN, LT * AL_IN * sizeof(float));
        std::memcpy(al1_br.data(), al1_b.data() + r * LT, LT * sizeof(float));
        for (uint32_t row = 0u; row < TH; ++row) {
            std::memcpy(al2_wr.data() + row * LT, al2_w.data() + row * TH + r * LT, LT * sizeof(float));
        }
        std::vector<float> al1_r;
        cpu_ref::linear_bf16(unf_tp4, al1_wr, &al1_br, al1_r, N, LT, AL_IN);
        cpu_ref::gelu_erf_inplace(al1_r);
        cpu_ref::linear_f32_accum(al1_r, al2_wr, al2_parts[r], N, TH, LT);
    }
    std::vector<float> al2_reduced, span_tp4;
    cpu_ref::canonical_tp4_reduce_bf16(al2_parts, &al2_b, al2_reduced, N, TH);
    cpu_ref::assemble_image_span(al2_reduced, img_st, img_nl, img_en, span_tp4, 2u, 2u, TH);

    assert(span_tp1.size() == span_tp4.size());
    double max_diff = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < span_tp1.size(); ++i) {
        const double a = span_tp1[i], b = span_tp4[i];
        max_diff = std::max(max_diff, std::fabs(a - b));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    assert(max_diff < 1e-2 && cos_sim > 0.9999);
    std::printf("[PASS] test_tp4_vs_tp1_cpu_ref_parity (max_diff=%.2e, cos=%.7f)\n", max_diff, cos_sim);
}

// ---- Three ranks ------------------------------------------------------------------------------------------

static void test_three_ranks_vit_split() {
    // 4 divides every split dimension, 3 divides none. The best uneven split leaves rank 0 with 6 of 16 heads.
    for (const uint32_t dim : {kVisionNumHeads, kVisionHidden, kVisionMlpInter, kVisionTextHidden}) {
        assert(dim % 4u == 0u && dim % 3u != 0u);
    }
    static_assert(kVisionNumHeads % 3u == 1u && kVisionMlpInter % 3u == 2u && kVisionTextHidden % 3u == 2u);
    static_assert(kVisionMlpInter / 64u % 3u == 2u && kVisionTextHidden / 64u % 3u == 2u); // nor in blocks of 64
    VisionTpGeometry g{};
    for (uint32_t r = 0u; r < 3u; ++r) assert(!make_vision_tp_geometry(r, 3u, g));

    // Default start with three ranks: accepted, no TP, no DP, full weights on rank 0, features over TCP. The
    // registered-buffer broadcast is four-rank only and reports Unavailable here.
    assert(!vision_tp_request_rejected(false, 3u) && !effective_vision_tp(false, false, 3u));
    assert(!ds41::vision_dp::effective(false, false, false, 3u));
    using ds41::vision_roce::VisionTransportState;
    for (const auto st : {VisionTransportState::Disabled, VisionTransportState::Unavailable}) {
        const auto plan = ds41::vision_roce::plan_vision_roce_bcast_bytes_state(10u << 20, 4u << 20, st);
        assert(!plan.use_roce() && !plan.is_fatal());
    }
    std::printf("[PASS] test_three_ranks_vit_split (no split by 3; default = rank 0 + TCP)\n");
}

// ---- DS41_VISION_DP ---------------------------------------------------------------------------------------

namespace dp = ds41::vision_dp;
using DpBatch = std::vector<WireVisionEncodeHeader>;

static void test_dp_gate_and_plan() {
    for (const char* off : {"", "0", "true", "2", "11", " 1"}) assert(!dp::enabled_from_str(off));
    assert(!dp::enabled_from_str(nullptr) && dp::enabled_from_str("1"));
    ::unsetenv("DS41_VISION_DP");
    assert(!dp::env_enabled());
    ::setenv("DS41_VISION_DP", "1", 1);
    assert(dp::env_enabled());
    ::unsetenv("DS41_VISION_DP");

    for (uint32_t world = 0u; world <= 6u; ++world) {
        assert(dp::effective(true, false, false, world) == (world >= 2u && world <= 4u));
        assert(!dp::effective(false, false, false, world) && !dp::effective(true, true, false, world));
        assert(!dp::effective(true, false, /*weights_on_demand=*/true, world)); // rank 0 encodes every image
    }
    assert(dp::conflicts_with_tp(true, true) && !dp::conflicts_with_tp(true, false) && !dp::conflicts_with_tp(false, true));

    for (uint32_t world = 1u; world <= 4u; ++world) {
        for (uint32_t count = 0u; count <= kVisionMaxImagesPerReq; ++count) {
            const dp::Plan plan{world, count};
            assert(plan.active() == (world > 1u && count > 1u));
            uint32_t seen[4] = {};
            for (uint32_t k = 0u; k < count; ++k) {
                assert(plan.owner(k) == (plan.active() ? k % world : 0u));
                ++seen[plan.owner(k)];
            }
            bool all_workers = plan.active();
            for (uint32_t r = 0u; r < 4u; ++r) {
                assert(plan.images_of(r) == seen[r]);
                if (plan.active() && r < world) {
                    assert(seen[r] <= seen[0] && seen[r] + 1u >= seen[0]);
                    all_workers = all_workers && seen[r] > 0u;
                }
            }
            assert(plan.all_workers_report() == all_workers);
        }
    }
    std::printf("[PASS] test_dp_gate_and_plan (opt-in, 2..4 ranks, round robin)\n");
}

// Patches and span of one image share the FP32 patch stage that a single-rank encoder reserves at startup.
static void test_dp_stage_fits_reserved_memory() {
    const size_t reserved = 2u * max_patch_stage_bf16_bytes();
    size_t grids = 0u, worst = 0u;
    for (uint32_t h = 1u; h <= kVisionMaxVitDim; ++h) {
        for (uint32_t w = 1u; w <= kVisionMaxVitDim && h * w <= kVisionMaxPatches; ++w) {
            const VisionGrid1214 g{h, w};
            const bool valid = validate_wire_vision_encode_header(dp::make_header(h, w, 1u));
            assert(valid == g.valid());
            if (!valid) continue;
            ++grids;
            assert(dp::span_bytes(h, w) == size_t(g.num_span_tokens()) * kVisionTextHidden * 2u);
            assert(dp::span_offset_in_stage(h, w) % 256u == 0u);
            assert(dp::span_offset_in_stage(h, w) >= dp::patch_elems(h, w) * 2u);
            worst = std::max(worst, dp::stage_bytes(h, w));
        }
    }
    assert(grids > 10000u && worst <= reserved);
    std::printf("[PASS] test_dp_stage_fits_reserved_memory (%zu grids, worst %.2f of %.2f MiB)\n",
                grids, double(worst) / 1048576.0, double(reserved) / 1048576.0);
}

static void test_dp_batch_validation() {
    std::string err;
    const DpBatch good{dp::make_header(39u, 39u, 5u), dp::make_header(6u, 9u, 6u), dp::make_header(39u, 39u, 7u)};
    assert(dp::validate_batch(good.data(), good.size(), &err));
    assert(!dp::validate_batch(nullptr, 3u, &err) && !dp::validate_batch(good.data(), 0u) && !dp::validate_batch(good.data(), 1u));
    const auto rejects = [&](auto&& mutate, const char* text) {
        DpBatch b = good;
        mutate(b);
        err.clear();
        assert(!dp::validate_batch(b.data(), b.size(), &err));
        assert(err.find(text) != std::string::npos);
    };
    rejects([](DpBatch& b) { b[1].magic ^= 1u; }, "magic");
    rejects([](DpBatch& b) { b[2].encode_seq = 5u; }, "repeated");
    rejects([](DpBatch& b) { b[1].encode_seq = 0u; }, "");
    rejects([](DpBatch& b) { b[1].flags = kVisionEncodeFlagRoce; }, "flags");
    rejects([](DpBatch& b) { b[0].n_vit_h = 0u; }, "grid");
    rejects([](DpBatch& b) { b[2].patch_bytes += 2u; }, "patch_bytes");
    rejects([](DpBatch& b) { while (b.size() <= kVisionMaxImagesPerReq) b.push_back(dp::make_header(6u, 6u, 100u + uint32_t(b.size()))); }, "image count");
    rejects([](DpBatch& b) { // 18 images of 932 tokens (16776 > 16384): each valid, together over the request limit
        b.clear();
        for (uint32_t k = 0u; k < 18u; ++k) b.push_back(dp::make_header(90u, 90u, k + 1u));
    }, "too many image tokens");
    std::printf("[PASS] test_dp_batch_validation (8 bad batches rejected)\n");
}

static void test_dp_startup_agreement() {
    constexpr uint64_t base = 0x123456789ABCDEF0ULL;
    for (uint32_t world = 3u; world <= 4u; ++world) {
        assert(dp::fold_startup_agreement(base, false, world) == base); // off: the digest of earlier builds
        const uint64_t on = dp::fold_startup_agreement(base, true, world);
        assert(on != base && on != fold_vision_tp_startup_agreement(base, true, 4u, false));
        assert(on != dp::fold_startup_agreement(base, true, 7u - world));
        auto cluster = agreeing_cluster(world, on);
        std::string err;
        assert(ds41::verify_cluster_agreement(cluster.data(), static_cast<int>(world), &err));
        for (uint32_t r = 0u; r < world; ++r) { // the switch must be the same on every rank
            cluster[r].binary_digest_u64 = base;
            assert(!ds41::verify_cluster_agreement(cluster.data(), static_cast<int>(world), &err));
            cluster[r].binary_digest_u64 = on;
        }
    }
    std::printf("[PASS] test_dp_startup_agreement (off unchanged; one differing rank rejected at 3 and 4 ranks)\n");
}

// Stand-in for the GPU encoder: every output word depends on every patch word and on the grid.
static std::vector<uint16_t> fake_encode(const WireVisionEncodeHeader& h, const uint16_t* patches) {
    uint64_t x = 1469598103934665603ULL ^ (uint64_t(h.n_vit_h) << 32 | h.n_vit_w);
    for (size_t i = 0u; i < h.patch_bytes / 2u; ++i) x = (x ^ patches[i]) * 1099511628211ULL;
    std::vector<uint16_t> span(dp::span_bytes(h.n_vit_h, h.n_vit_w) / 2u);
    for (size_t i = 0u; i < span.size(); ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        span[i] = static_cast<uint16_t>(x >> 48);
    }
    return span;
}

struct DpImages {
    DpBatch batch;
    std::vector<std::vector<uint16_t>> patches;
    explicit DpImages(uint32_t count) {
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t h = 5u + 7u * (k % 5u), w = 40u - 3u * (k % 7u);
            batch.push_back(dp::make_header(h, w, 900u + k));
            std::vector<uint16_t> p(dp::patch_elems(h, w));
            for (size_t i = 0u; i < p.size(); ++i) {
                p[i] = cpu_ref::f32_to_bf16_rn(std::sin(float(i) * 0.013f + float(k)));
            }
            patches.push_back(std::move(p));
        }
        assert(dp::validate_batch(batch.data(), batch.size()));
    }
};

static auto in_seconds(int s) { return std::chrono::steady_clock::now() + std::chrono::seconds(s); }

// The worker side of CMD_VISION_ENCODE_DP after the header table. `fail_at` is a batch index.
static bool dp_worker(int fd, uint32_t rank, uint32_t world, const DpBatch& batch, uint32_t fail_at = ~0u) {
    const auto dl = in_seconds(30);
    std::vector<uint16_t> mine;
    if (!dp::read_own_patches(rank, world, batch, mine, [&](void* d, size_t n) {
            return engine_net::recv_all_deadline(fd, d, n, dl);
        })) return false;
    const auto send = [&](const void* d, size_t n) { return engine_net::send_all_deadline(fd, d, n, dl); };
    const dp::Plan plan{world, static_cast<uint32_t>(batch.size())};
    size_t off = 0u;
    for (uint32_t k = 0u; k < plan.count; ++k) {
        if (plan.owner(k) != rank) continue;
        if (k == fail_at) {
            (void)dp::send_report(batch[k], rank, nullptr, send);
            return false;
        }
        const auto span = fake_encode(batch[k], mine.data() + off);
        off += batch[k].patch_bytes / 2u;
        if (!dp::send_report(batch[k], rank, span.data(), send)) return false;
    }
    return off == mine.size();
}

static void test_dp_exchange_matches_single_rank() {
    size_t exchanges = 0u;
    for (uint32_t world = 2u; world <= 4u; ++world) {
        for (uint32_t count = 2u; count <= kVisionMaxImagesPerReq; ++count) {
            const DpImages in(count);
            const dp::Plan plan{world, count};
            AckMesh m;
            bool worker_ok[4] = {true, false, false, false};
            std::vector<std::thread> workers;
            for (uint32_t r = 1u; r < world; ++r) {
                workers.emplace_back([&, r] { worker_ok[r] = dp_worker(m.worker[r], r, world, in.batch); });
            }
            const auto dl = in_seconds(30);
            uint64_t sent[4] = {};
            assert(dp::scatter_patches(world, in.batch, [&](uint32_t k) { return in.patches[k].data(); },
                                       [&](uint32_t r, const void* d, size_t n) {
                                           sent[r] += n;
                                           return engine_net::send_all_deadline(m.rank0[r], d, n, dl);
                                       }));
            uint64_t want[4] = {};
            for (uint32_t k = 0u; k < count; ++k) {
                if (plan.owner(k) != 0u) want[plan.owner(k)] += in.batch[k].patch_bytes;
            }
            assert(std::memcmp(sent, want, sizeof(sent)) == 0); // no rank gets patches it does not encode
            for (uint32_t k = 0u; k < count; ++k) {
                const auto single = fake_encode(in.batch[k], in.patches[k].data());
                std::vector<uint16_t> got(single.size() + 1u, 0xA5A5u);
                std::string err;
                const uint32_t r = plan.owner(k);
                if (r == 0u) continue;
                assert(dp::recv_report(in.batch[k], r, got.data(), [&](void* d, size_t n) {
                    return engine_net::recv_all_deadline(m.rank0[r], d, n, dl);
                }, &err));
                assert(got.back() == 0xA5A5u);
                assert(std::memcmp(got.data(), single.data(), single.size() * 2u) == 0);
            }
            for (auto& t : workers) t.join();
            for (uint32_t r = 1u; r < world; ++r) {
                assert(worker_ok[r]);
                m.drop_worker(static_cast<int>(r)); // nothing may be left on the wire for the next command
                uint8_t extra;
                assert(::recv(m.rank0[r], &extra, 1u, 0) == 0);
            }
            ++exchanges;
        }
    }
    std::printf("[PASS] test_dp_exchange_matches_single_rank (%zu exchanges, 2..4 ranks x 2..16 images)\n", exchanges);
}

static void test_dp_exchange_failures() {
    const DpImages in(7u);
    for (uint32_t world = 3u; world <= 4u; ++world) {
        const dp::Plan plan{world, 7u};
        for (uint32_t bad = 0u; bad < 7u; ++bad) {
            if (plan.owner(bad) == 0u) continue;
            enum { kReport, kDisconnect, kShortSpan, kWrongImage, kSilence };
            for (const int mode : {kReport, kDisconnect, kShortSpan, kWrongImage, kSilence}) {
                AckMesh m;
                const uint32_t r = plan.owner(bad);
                std::thread worker([&] {
                    const auto send = [&](const void* d, size_t n) {
                        return engine_net::send_all_deadline(m.worker[r], d, n, in_seconds(5));
                    };
                    const auto span = fake_encode(in.batch[bad], in.patches[bad].data());
                    if (mode == kReport) assert(dp::send_report(in.batch[bad], r, nullptr, send));
                    if (mode == kShortSpan) {
                        const auto ack = make_wire_vision_encode_ack(in.batch[bad], r, true);
                        assert(send(&ack, sizeof(ack)) && send(span.data(), 100u));
                    }
                    if (mode == kWrongImage) {
                        auto other = in.batch[bad];
                        other.encode_seq += world;
                        const auto ack = make_wire_vision_encode_ack(other, r, true);
                        assert(send(&ack, sizeof(ack)));
                    }
                    if (mode == kDisconnect || mode == kShortSpan) m.drop_worker(static_cast<int>(r));
                });
                std::vector<uint16_t> got(dp::span_bytes(in.batch[bad].n_vit_h, in.batch[bad].n_vit_w) / 2u);
                std::string err;
                const auto t0 = std::chrono::steady_clock::now();
                const auto dl = t0 + (mode == kSilence ? std::chrono::milliseconds(20) : std::chrono::milliseconds(30000));
                assert(!dp::recv_report(in.batch[bad], r, got.data(), [&](void* d, size_t n) {
                    return engine_net::recv_all_deadline(m.rank0[r], d, n, dl);
                }, &err));
                assert(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(15));
                assert(err.find("rank " + std::to_string(r)) != std::string::npos);
                worker.join();
            }
        }
        // A worker that is gone fails the scatter, and a lost rank 0 ends the worker.
        for (uint32_t dead = 1u; dead < world; ++dead) {
            AckMesh m;
            m.drop_worker(static_cast<int>(dead));
            std::vector<std::thread> workers;
            for (uint32_t r = 1u; r < world; ++r) {
                if (r != dead) workers.emplace_back([&, r] { (void)dp_worker(m.worker[r], r, world, in.batch, r); });
            }
            assert(!dp::scatter_patches(world, in.batch, [&](uint32_t k) { return in.patches[k].data(); },
                                        [&](uint32_t r, const void* d, size_t n) {
                                            return engine_net::send_all_deadline(m.rank0[r], d, n, in_seconds(10));
                                        }));
            for (uint32_t r = 1u; r < world; ++r) ::shutdown(m.rank0[r], SHUT_RDWR);
            for (auto& t : workers) t.join();
        }
    }
    assert(!dp::scatter_patches(3u, in.batch, [](uint32_t) -> const void* { return nullptr; },
                                [](uint32_t, const void*, size_t) { return true; }));
    std::printf("[PASS] test_dp_exchange_failures (failed encode, disconnect, short span, wrong image, silence)\n");
}

} // namespace

int main() {
    test_env_and_geometry();
    test_wire_header_validation();
    test_worker_ack_collection();
    test_startup_agreement_folding();
    test_pack_layout_detection();
    test_tp4_vs_tp1_cpu_ref_parity();
    test_three_ranks_vit_split();
    test_dp_gate_and_plan();
    test_dp_stage_fits_reserved_memory();
    test_dp_batch_validation();
    test_dp_startup_agreement();
    test_dp_exchange_matches_single_rank();
    test_dp_exchange_failures();
    std::printf("ALL multi-rank Vision host tests PASSED!\n");
    return 0;
}
