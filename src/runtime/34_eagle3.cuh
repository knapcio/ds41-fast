// src/runtime/34_eagle3.cuh — EAGLE-3 drafter loader and zero-sync rollout
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/34_eagle3.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// L2-Resident EAGLE-3 Drafter (`.ds41_eagle3`) Loader & Zero-Sync Rollout
// ============================================================================

void Ds41Tp4Runtime::unload_eagle3() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(eagle3_.d_slab);
    eagle3_ = Eagle3ModelWeights{};
    freep(d_eag3_tap_bn_); freep(d_eag3_state_); freep(d_eag3_x_); freep(d_eag3_norm_);
    freep(d_eag3_q_); freep(d_eag3_k_); freep(d_eag3_v_); freep(d_eag3_attn_out_);
    freep(d_eag3_ffn_act_); freep(d_eag3_z_); freep(d_eag3_lora_tmp_);
    freep(d_eag3_k_cache_); freep(d_eag3_v_cache_);
    freep(d_eag3_slot_ids_); freep(d_eag3_tok_cur_); freep(d_eag3_draft_out_);
    freep(d_eag3_part_score_); freep(d_eag3_part_id_);
    freep(d_eag3_in_emb_fp16_); freep(d_eag3_conf_out_);
    eag3_alloc_slots_ = 0;
}

bool Ds41Tp4Runtime::load_eagle3(const std::string& path, std::string* err_out) {
    struct Eagle3FileHeader {
        char     magic[8];
        uint32_t version;
        uint32_t flags;
        uint32_t vocab_size;
        uint32_t vocab_rank;
        uint32_t hidden_size;
        uint32_t num_q_heads;
        uint32_t num_kv_heads;
        uint32_t head_dim;
        uint32_t ffn_intermediate;
        uint32_t tap_bottleneck;
        uint32_t aux_features;
        uint32_t num_tensors;
        uint64_t payload_bytes;
        uint64_t file_bytes;
        uint8_t  payload_sha256[32];
        uint32_t engram_tap_dim;
        uint32_t num_passes;
        uint32_t engram_pool_spec_ver;
        uint8_t  reserved[12];
    };
    struct Eagle3TensorEntry {
        char     name[56];
        uint32_t dtype_id;
        uint32_t ndim;
        uint32_t shape[4];
        uint64_t offset;
        uint64_t nbytes;
        uint8_t  sha256[32];
    };
    static_assert(sizeof(Eagle3FileHeader) == 128, "Eagle3FileHeader must be 128 bytes");
    static_assert(sizeof(Eagle3TensorEntry) == 128, "Eagle3TensorEntry must be 128 bytes");

    unload_eagle3();
    if (!initialized_) {
        if (err_out) *err_out = "Ds41Tp4Runtime must be initialized before load_eagle3";
        return false;
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "Cannot open .ds41_eagle3 file: " + path;
        return false;
    }
    Eagle3FileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "DS41EAG3", 8) != 0 || hdr.version != 1u) {
        if (err_out) *err_out = "Invalid DS41EAG3 header in " + path;
        return false;
    }
    const int num_passes = (hdr.num_passes == 0u) ? 1 : static_cast<int>(hdr.num_passes);
    if (num_passes < 1 || num_passes > 3 || hdr.num_tensors == 0u || hdr.payload_bytes == 0u ||
        hdr.vocab_rank == 0u || (hdr.vocab_rank % 32u) != 0u || hdr.vocab_rank > 256u ||
        (hdr.hidden_size % 32u) != 0u || (hdr.ffn_intermediate % 32u) != 0u ||
        hdr.num_q_heads == 0u || hdr.num_kv_heads == 0u || (hdr.num_q_heads % hdr.num_kv_heads) != 0u ||
        hdr.num_q_heads * hdr.head_dim != hdr.hidden_size || hdr.head_dim > 64u || (hdr.head_dim & 1u) != 0u) {
        if (err_out) *err_out = "Unsupported EAGLE-3 architecture dims in " + path;
        return false;
    }

    std::vector<Eagle3TensorEntry> entries(hdr.num_tensors);
    f.read(reinterpret_cast<char*>(entries.data()),
           static_cast<std::streamsize>(entries.size() * sizeof(Eagle3TensorEntry)));
    if (!f) {
        if (err_out) *err_out = "Truncated entry table in " + path;
        return false;
    }

    const uint64_t data_start = 128ULL + static_cast<uint64_t>(hdr.num_tensors) * 128ULL;
    std::vector<uint8_t> h_payload(hdr.payload_bytes);
    f.seekg(static_cast<std::streamoff>(data_start), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_payload.data()), static_cast<std::streamsize>(hdr.payload_bytes));
    if (!f) {
        if (err_out) *err_out = "Truncated payload in " + path;
        return false;
    }

    // Upload entire 19.43-19.61 MB payload into ONE contiguous GPU slab (100% L2-resident!)
    uint8_t* d_slab = nullptr;
    if (!check_cuda(cudaMalloc(&d_slab, hdr.payload_bytes), "cudaMalloc eagle3 slab", err_out)) {
        return false;
    }
    if (!check_cuda(cudaMemcpy(d_slab, h_payload.data(), hdr.payload_bytes, cudaMemcpyHostToDevice),
                    "H2D eagle3 slab", err_out)) {
        cudaFree(d_slab);
        return false;
    }

    Eagle3ModelWeights w{};
    w.d_slab = d_slab;
    w.flags = hdr.flags;
    w.vocab_size = static_cast<int>(hdr.vocab_size);
    w.vocab_rank = static_cast<int>(hdr.vocab_rank);
    w.hidden_size = static_cast<int>(hdr.hidden_size);
    w.num_q_heads = static_cast<int>(hdr.num_q_heads);
    w.num_kv_heads = static_cast<int>(hdr.num_kv_heads);
    w.head_dim = static_cast<int>(hdr.head_dim);
    w.ffn_intermediate = static_cast<int>(hdr.ffn_intermediate);
    w.tap_bottleneck = static_cast<int>(hdr.tap_bottleneck);
    w.aux_features = static_cast<int>(hdr.aux_features);
    w.engram_tap_dim = static_cast<int>(hdr.engram_tap_dim);
    w.num_passes = num_passes;
    w.payload_bytes = static_cast<size_t>(hdr.payload_bytes);

    auto bind_mxfp4 = [&](const Eagle3TensorEntry& e, Eagle3Mxfp4View& v) -> bool {
        if (e.dtype_id != 0u || e.ndim != 2u || e.offset < data_start) return false;
        const size_t rel = static_cast<size_t>(e.offset - data_start);
        const size_t rows = e.shape[0], cols = e.shape[1];
        const size_t nib_b = rows * (cols / 2u);
        const size_t sc_b = rows * (cols / 32u);
        if (rel + nib_b + sc_b > w.payload_bytes || e.nbytes != nib_b + sc_b) return false;
        v.nibbles = d_slab + rel;
        v.scales  = d_slab + rel + nib_b;
        v.rows = static_cast<int>(rows);
        v.cols = static_cast<int>(cols);
        return true;
    };
    auto bind_int8 = [&](const Eagle3TensorEntry& e, Eagle3Int8RowView& v) -> bool {
        if (e.dtype_id != 1u || e.ndim != 2u || e.offset < data_start) return false;
        const size_t rel = static_cast<size_t>(e.offset - data_start);
        const size_t rows = e.shape[0], cols = e.shape[1];
        const size_t w_b = rows * cols;
        const size_t s_b = rows * 2u;
        if (rel + w_b + s_b > w.payload_bytes || e.nbytes != w_b + s_b) return false;
        v.w_int8     = reinterpret_cast<const int8_t*>(d_slab + rel);
        v.row_scales = reinterpret_cast<const __half*>(d_slab + rel + w_b);
        v.rows = static_cast<int>(rows);
        v.cols = static_cast<int>(cols);
        return true;
    };
    auto bind_fp16 = [&](const Eagle3TensorEntry& e, Eagle3Fp16View& v) -> bool {
        if (e.dtype_id != 2u || e.offset < data_start) return false;
        const size_t rel = static_cast<size_t>(e.offset - data_start);
        const int rows = static_cast<int>(e.shape[0]);
        const int cols = (e.ndim >= 2u) ? static_cast<int>(e.shape[1]) : 1;
        const size_t expected = static_cast<size_t>(rows) * cols * 2u;
        if (rel + expected > w.payload_bytes || e.nbytes != expected) return false;
        v.data = reinterpret_cast<const __half*>(d_slab + rel);
        v.rows = rows;
        v.cols = cols;
        return true;
    };

    for (const auto& e : entries) {
        size_t nlen = 0;
        while (nlen < 56 && e.name[nlen] != '\0') ++nlen;
        const std::string name(e.name, nlen);
        bool ok = true;
        if      (name == "block.q_proj.weight")    ok = bind_mxfp4(e, w.q_proj);
        else if (name == "block.k_proj.weight")    ok = bind_mxfp4(e, w.k_proj);
        else if (name == "block.v_proj.weight")    ok = bind_mxfp4(e, w.v_proj);
        else if (name == "block.o_proj.weight")    ok = bind_mxfp4(e, w.o_proj);
        else if (name == "block.gate_proj.weight") ok = bind_mxfp4(e, w.gate_proj);
        else if (name == "block.up_proj.weight")   ok = bind_mxfp4(e, w.up_proj);
        else if (name == "block.down_proj.weight") ok = bind_mxfp4(e, w.down_proj);
        else if (name == "vocab_dict")             ok = bind_mxfp4(e, w.vocab_dict);
        else if (name == "rec_proj.weight")        ok = bind_mxfp4(e, w.rec_proj);
        else if (name == "tap_down.weight")        { ok = bind_int8(e, w.tap_down); w.tap_in_dim = w.tap_down.cols; }
        else if (name == "tap_up.weight")          ok = bind_fp16(e, w.tap_up);
        else if (name == "embed_up.weight")        ok = bind_fp16(e, w.embed_up);
        else if (name == "lm_proj.weight")         ok = bind_fp16(e, w.lm_proj);
        else if (name == "block.attn_norm.weight") ok = bind_fp16(e, w.attn_norm);
        else if (name == "block.ffn_norm.weight")  ok = bind_fp16(e, w.ffn_norm);
        else if (name == "final_norm.weight")      ok = bind_fp16(e, w.final_norm);
        else if (name == "vocab_bias")             ok = bind_fp16(e, w.vocab_bias);
        else if (name == "aux_head.weight")        ok = bind_fp16(e, w.aux_head);
        else if (name == "engram_proj.weight")     ok = bind_mxfp4(e, w.engram_proj);
        else if (name == "engram_gate")            ok = bind_fp16(e, w.engram_gate);
        else if (name == "session_lora_A")         { ok = bind_fp16(e, w.session_lora_A); w.lora_rank = w.session_lora_A.rows; }
        else if (name == "session_lora_B")         ok = bind_fp16(e, w.session_lora_B);
        if (!ok) {
            cudaFree(d_slab);
            if (err_out) *err_out = "Failed binding EAGLE-3 tensor: " + name;
            return false;
        }
    }

    if (!w.q_proj.valid() || !w.k_proj.valid() || !w.v_proj.valid() || !w.o_proj.valid() ||
        !w.gate_proj.valid() || !w.up_proj.valid() || !w.down_proj.valid() ||
        !w.vocab_dict.valid() || !w.rec_proj.valid() || !w.tap_down.valid() ||
        !w.tap_up.valid() || !w.embed_up.valid() || !w.lm_proj.valid() ||
        !w.attn_norm.valid() || !w.ffn_norm.valid() || !w.final_norm.valid() ||
        !w.vocab_bias.valid()) {
        cudaFree(d_slab);
        if (err_out) *err_out = "Missing required tensors in .ds41_eagle3 file: " + path;
        return false;
    }

    eagle3_ = w;

    // Allocate tiny EAGLE-3 scratch buffers (~2-4 MB total for max_slots!)
    const int S = std::max(1, cfg_.max_slots);
    const int kv_dim = w.num_kv_heads * w.head_dim;
    auto alloc_z = [&](auto** ptr, size_t bytes, const char* tag) -> bool {
        if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(ptr), std::max<size_t>(bytes, 16u)), tag, err_out)) return false;
        return check_cuda(cudaMemset(*ptr, 0, std::max<size_t>(bytes, 16u)), tag, err_out);
    };
    if (!alloc_z(&d_eag3_tap_bn_,     static_cast<size_t>(S) * w.tap_bottleneck * sizeof(float), "eag3 tap_bn") ||
        !alloc_z(&d_eag3_state_,      static_cast<size_t>(S) * w.hidden_size * sizeof(float), "eag3 state") ||
        !alloc_z(&d_eag3_x_,          static_cast<size_t>(S) * w.hidden_size * sizeof(float), "eag3 x") ||
        !alloc_z(&d_eag3_norm_,       static_cast<size_t>(S) * w.hidden_size * sizeof(float), "eag3 norm") ||
        !alloc_z(&d_eag3_q_,          static_cast<size_t>(S) * w.hidden_size * sizeof(float), "eag3 q") ||
        !alloc_z(&d_eag3_k_,          static_cast<size_t>(S) * kv_dim * sizeof(float), "eag3 k") ||
        !alloc_z(&d_eag3_v_,          static_cast<size_t>(S) * kv_dim * sizeof(float), "eag3 v") ||
        !alloc_z(&d_eag3_attn_out_,   static_cast<size_t>(S) * w.hidden_size * sizeof(float), "eag3 attn") ||
        !alloc_z(&d_eag3_ffn_act_,    static_cast<size_t>(S) * w.ffn_intermediate * sizeof(float), "eag3 ffn") ||
        !alloc_z(&d_eag3_z_,          static_cast<size_t>(S) * w.vocab_rank * sizeof(float), "eag3 z") ||
        !alloc_z(&d_eag3_lora_tmp_,   static_cast<size_t>(S) * std::max(1, w.lora_rank) * sizeof(float), "eag3 lora") ||
        !alloc_z(&d_eag3_k_cache_,    static_cast<size_t>(S) * w.num_passes * kMaxSpecK * kv_dim * sizeof(float), "eag3 kc") ||
        !alloc_z(&d_eag3_v_cache_,    static_cast<size_t>(S) * w.num_passes * kMaxSpecK * kv_dim * sizeof(float), "eag3 vc") ||
        !alloc_z(&d_eag3_slot_ids_,   static_cast<size_t>(S) * sizeof(int32_t), "eag3 slots") ||
        !alloc_z(&d_eag3_tok_cur_,    static_cast<size_t>(S) * sizeof(int32_t), "eag3 tok") ||
        !alloc_z(&d_eag3_draft_out_,  static_cast<size_t>(S) * kMaxSpecK * sizeof(int32_t), "eag3 out") ||
        !alloc_z(&d_eag3_conf_out_,   static_cast<size_t>(S) * kMaxSpecK * sizeof(float), "eag3 conf") ||
        !alloc_z(&d_eag3_part_score_, static_cast<size_t>(S) * 192u * sizeof(double), "eag3 ps") ||
        !alloc_z(&d_eag3_part_id_,    static_cast<size_t>(S) * 192u * sizeof(int32_t), "eag3 pid")) {
        unload_eagle3();
        return false;
    }

    // Optional offline-folded FP16 input embedding sidecar (<path>.inemb.bin, 0 B extra L2!)
    const std::string inemb_path = path + ".inemb.bin";
    std::ifstream fi(inemb_path, std::ios::binary | std::ios::ate);
    if (fi.is_open()) {
        struct Eagle3InEmbHeader {
            char     magic[8];
            uint32_t version;
            uint32_t vocab_size;
            uint32_t vocab_rank;
            uint32_t flags;
            uint64_t payload_bytes;
            uint8_t  payload_sha256[32];
        };
        static_assert(sizeof(Eagle3InEmbHeader) == 64, "Eagle3InEmbHeader must be 64 bytes");

        const std::streamoff fsize = fi.tellg();
        if (fsize < static_cast<std::streamoff>(sizeof(Eagle3InEmbHeader))) {
            unload_eagle3();
            if (err_out) *err_out = "Truncated .inemb.bin sidecar header: " + inemb_path;
            return false;
        }
        fi.seekg(0, std::ios::beg);
        Eagle3InEmbHeader ihdr{};
        fi.read(reinterpret_cast<char*>(&ihdr), sizeof(ihdr));
        const uint64_t expected_inemb_bytes =
            static_cast<uint64_t>(hdr.vocab_size) * static_cast<uint64_t>(hdr.vocab_rank) * 2ULL;
        if (!fi || std::memcmp(ihdr.magic, "DS41E3IE", 8) != 0 || ihdr.version != 1u ||
            ihdr.flags != 0u || ihdr.vocab_size != hdr.vocab_size || ihdr.vocab_rank != hdr.vocab_rank ||
            ihdr.payload_bytes != expected_inemb_bytes ||
            static_cast<uint64_t>(fsize) != sizeof(Eagle3InEmbHeader) + expected_inemb_bytes) {
            unload_eagle3();
            if (err_out) *err_out = "Invalid or mismatched .inemb.bin sidecar header: " + inemb_path;
            return false;
        }

        std::vector<uint8_t> h_inemb(expected_inemb_bytes);
        fi.read(reinterpret_cast<char*>(h_inemb.data()), static_cast<std::streamsize>(expected_inemb_bytes));
        if (!fi) {
            unload_eagle3();
            if (err_out) *err_out = "Truncated .inemb.bin sidecar payload: " + inemb_path;
            return false;
        }

        // Self-contained FIPS 180-4 SHA-256 verification (zero extra TU link dependency)
        auto sha256_verify = [](const uint8_t* data, size_t len, const uint8_t expected[32]) -> bool {
            static constexpr uint32_t K[64] = {
                0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
                0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
                0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
                0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
                0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
                0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
                0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
                0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
            };
            auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
            uint32_t st[8] = {
                0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
            };
            auto xform = [&](const uint8_t blk[64]) {
                uint32_t wv[64];
                for (int i = 0; i < 16; ++i) {
                    wv[i] = (static_cast<uint32_t>(blk[4 * i]) << 24) |
                            (static_cast<uint32_t>(blk[4 * i + 1]) << 16) |
                            (static_cast<uint32_t>(blk[4 * i + 2]) << 8) |
                            static_cast<uint32_t>(blk[4 * i + 3]);
                }
                for (int i = 16; i < 64; ++i) {
                    uint32_t s0 = rotr(wv[i - 15], 7) ^ rotr(wv[i - 15], 18) ^ (wv[i - 15] >> 3);
                    uint32_t s1 = rotr(wv[i - 2], 17) ^ rotr(wv[i - 2], 19) ^ (wv[i - 2] >> 10);
                    wv[i] = wv[i - 16] + s0 + wv[i - 7] + s1;
                }
                uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
                uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
                for (int i = 0; i < 64; ++i) {
                    uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                    uint32_t ch = (e & f) ^ ((~e) & g);
                    uint32_t t1 = h + S1 + ch + K[i] + wv[i];
                    uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                    uint32_t t2 = S0 + maj;
                    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
                }
                st[0] += a; st[1] += b; st[2] += c; st[3] += d;
                st[4] += e; st[5] += f; st[6] += g; st[7] += h;
            };
            size_t pos = 0;
            while (pos + 64 <= len) { xform(data + pos); pos += 64; }
            uint8_t tail[128]{};
            size_t rem = len - pos;
            if (rem > 0) std::memcpy(tail, data + pos, rem);
            tail[rem++] = 0x80u;
            size_t pad_len = (rem > 56) ? 128u : 64u;
            uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
            for (int i = 0; i < 8; ++i) {
                tail[pad_len - 8 + i] = static_cast<uint8_t>((bitlen >> (56 - 8 * i)) & 0xFFu);
            }
            xform(tail);
            if (pad_len == 128u) xform(tail + 64);
            uint8_t digest[32];
            for (int i = 0; i < 8; ++i) {
                digest[4 * i + 0] = static_cast<uint8_t>((st[i] >> 24) & 0xFFu);
                digest[4 * i + 1] = static_cast<uint8_t>((st[i] >> 16) & 0xFFu);
                digest[4 * i + 2] = static_cast<uint8_t>((st[i] >> 8) & 0xFFu);
                digest[4 * i + 3] = static_cast<uint8_t>(st[i] & 0xFFu);
            }
            return std::memcmp(digest, expected, 32) == 0;
        };
        if (!sha256_verify(h_inemb.data(), h_inemb.size(), ihdr.payload_sha256)) {
            unload_eagle3();
            if (err_out) *err_out = "SHA-256 mismatch on .inemb.bin sidecar: " + inemb_path;
            return false;
        }
        if (!check_cuda(cudaMalloc(&d_eag3_in_emb_fp16_, expected_inemb_bytes), "cudaMalloc eag3 in_emb_fp16", err_out) ||
            !check_cuda(cudaMemcpy(d_eag3_in_emb_fp16_, h_inemb.data(), expected_inemb_bytes, cudaMemcpyHostToDevice),
                        "H2D eag3 in_emb_fp16", err_out)) {
            unload_eagle3();
            return false;
        }
        eagle3_.has_folded_in_emb = true;
    }

    eag3_alloc_slots_ = S;
    eagle3_.loaded = true;
    return true;
}

bool Ds41Tp4Runtime::draft_eagle3_block(
    const int32_t* slot_ids,
    const int32_t* input_tokens,
    const int32_t* anchor_positions,
    int B,
    int K,
    const ds41::SampleParams* sample_params,
    double gcouple,
    int32_t* out_draft_tokens,
    std::string* err_out,
    float* out_conf
) {
    if (!initialized_ || !eagle3_.loaded) {
        if (err_out) *err_out = "EAGLE-3 drafter not loaded";
        return false;
    }
    if (B <= 0 || B > eag3_alloc_slots_ || K <= 0 || K > kMaxSpecK ||
        !slot_ids || !input_tokens || !anchor_positions || !out_draft_tokens) {
        if (err_out) *err_out = "Invalid draft_eagle3_block arguments";
        return false;
    }

    const Eagle3ModelWeights& w = eagle3_;
    const int H = w.hidden_size;
    const int kv_dim = w.num_kv_heads * w.head_dim;
    const int I = w.ffn_intermediate;
    const int V = w.vocab_size;
    const int R = w.vocab_rank;
    const int engine_tap_dim = dspark_num_taps_ * kHiddenSize;
    if (w.tap_in_dim != engine_tap_dim) {
        if (err_out) {
            *err_out = "EAGLE-3 tap_in_dim (" + std::to_string(w.tap_in_dim) +
                       ") does not match engine tap dim (" + std::to_string(engine_tap_dim) + ")";
        }
        return false;
    }
    const int tap_dim = w.tap_in_dim;

    // Prepare host metadata (single tiny H2D upload before all K steps!)
    std::vector<uint64_t> h_seeds(static_cast<size_t>(B), 0ULL);
    std::vector<uint64_t> h_apos(static_cast<size_t>(B), 0ULL);
    std::vector<float>    h_temps(static_cast<size_t>(B), 0.0f);
    for (int b = 0; b < B; ++b) {
        h_apos[b] = static_cast<uint64_t>(anchor_positions[b]);
        if (sample_params) {
            h_seeds[b] = sample_params[b].seed;
            h_temps[b] = sample_params[b].temperature;
        }
    }
    if (!check_cuda(cudaMemcpyAsync(d_eag3_slot_ids_, slot_ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D eag3 slots", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_eag3_tok_cur_, input_tokens, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "H2D eag3 toks", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_seeds_, h_seeds.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D eag3 seeds", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_pos_, h_apos.data(), static_cast<size_t>(B) * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_), "H2D eag3 apos", err_out) ||
        !check_cuda(cudaMemcpyAsync(d_sample_temps_, h_temps.data(), static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D eag3 temps", err_out)) {
        return false;
    }

    // 1. Target 3-tap fusion: d_slot_taps_ [B, 15360] -> tap_down (INT8) + SiLU -> tap_up (FP16) -> d_eag3_state_ [B, H]
    const int b_grid8  = (B + 7) / 8;
    const int b_grid16 = (B + 15) / 16;
    if (B == 1) {
        rt_eag3_tap_down_silu_kernel<1><<<dim3((w.tap_bottleneck + 3) / 4, 1), 128, 0, stream_>>>(
            d_slot_taps_, d_eag3_slot_ids_, w.tap_down.w_int8, w.tap_down.row_scales,
            d_eag3_tap_bn_, B, w.tap_bottleneck, tap_dim);
        rt_eag3_fp16_gemv_kernel<false, 1><<<dim3((H + 3) / 4, 1), 128, 0, stream_>>>(
            d_eag3_tap_bn_, w.tap_up.data, d_eag3_state_, B, H, w.tap_bottleneck);
    } else if (B <= 8) {
        rt_eag3_tap_down_silu_kernel<8><<<dim3((w.tap_bottleneck + 3) / 4, b_grid8), 128, 0, stream_>>>(
            d_slot_taps_, d_eag3_slot_ids_, w.tap_down.w_int8, w.tap_down.row_scales,
            d_eag3_tap_bn_, B, w.tap_bottleneck, tap_dim);
        rt_eag3_fp16_gemv_kernel<false, 8><<<dim3((H + 3) / 4, b_grid8), 128, 0, stream_>>>(
            d_eag3_tap_bn_, w.tap_up.data, d_eag3_state_, B, H, w.tap_bottleneck);
    } else {
        rt_eag3_tap_down_silu_kernel<16><<<dim3((w.tap_bottleneck + 3) / 4, b_grid16), 128, 0, stream_>>>(
            d_slot_taps_, d_eag3_slot_ids_, w.tap_down.w_int8, w.tap_down.row_scales,
            d_eag3_tap_bn_, B, w.tap_bottleneck, tap_dim);
        rt_eag3_fp16_gemv_kernel<false, 16><<<dim3((H + 3) / 4, b_grid16), 128, 0, stream_>>>(
            d_eag3_tap_bn_, w.tap_up.data, d_eag3_state_, B, H, w.tap_bottleneck);
    }

    const int n_vocab_parts = std::min((B > 1 ? 96 : 192), (V + 127) / 128);
    const size_t vocab_smem = static_cast<size_t>(128) * (R / 2) + static_cast<size_t>(128) * (R / 32);
    const bool has_lora = ((w.flags & 1u) != 0u) && w.session_lora_A.valid() && w.session_lora_B.valid() && w.lora_rank > 0;
    const bool use_tc_qkv = (B > 1) && ((H & 7) == 0) && ((kv_dim & 7) == 0);

    // 2. K-step L2-resident autoregressive rollout — ZERO host syncs & ZERO RoCE comm!
    for (int d = 0; d < K; ++d) {
        // 2a. Tied MXFP4 vocab_dict[tok_cur] (or optional folded FP16 sidecar) -> embed_up + state -> d_eag3_x_
        rt_eag3_embed_add_state_kernel<<<dim3((H + 3) / 4, B), 128, 0, stream_>>>(
            d_eag3_tok_cur_, w.vocab_dict.nibbles, w.vocab_dict.scales,
            d_eag3_in_emb_fp16_, w.embed_up.data, d_eag3_state_, d_eag3_x_, B, V, H, R);

        // 2b. 1 or 2 weight-tied passes through Eagle3GqaBlock (independent KV cache per pass)
        for (int p = 0; p < w.num_passes; ++p) {
            rt_eag3_rmsnorm_f32_kernel<<<B, 256, 0, stream_>>>(
                d_eag3_x_, w.attn_norm.data, d_eag3_norm_, B, H, 1e-6f);
            if (B == 1) {
                rt_eag3_mxfp4_qkv_kernel<1><<<dim3((H + 2 * kv_dim + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_norm_,
                    w.q_proj.nibbles, w.q_proj.scales,
                    w.k_proj.nibbles, w.k_proj.scales,
                    w.v_proj.nibbles, w.v_proj.scales,
                    d_eag3_q_, d_eag3_k_, d_eag3_v_, B, H, kv_dim);
            } else if (use_tc_qkv) {
                rt_eag3_mxfp4_tc_qkv_kernel<<<dim3((H + 2 * kv_dim + 31) / 32, b_grid16), 128, 0, stream_>>>(
                    d_eag3_norm_,
                    w.q_proj.nibbles, w.q_proj.scales,
                    w.k_proj.nibbles, w.k_proj.scales,
                    w.v_proj.nibbles, w.v_proj.scales,
                    d_eag3_q_, d_eag3_k_, d_eag3_v_, B, H, kv_dim);
            } else {
                rt_eag3_mxfp4_qkv_kernel<8><<<dim3((H + 2 * kv_dim + 3) / 4, b_grid8), 128, 0, stream_>>>(
                    d_eag3_norm_,
                    w.q_proj.nibbles, w.q_proj.scales,
                    w.k_proj.nibbles, w.k_proj.scales,
                    w.v_proj.nibbles, w.v_proj.scales,
                    d_eag3_q_, d_eag3_k_, d_eag3_v_, B, H, kv_dim);
            }
            rt_eag3_rope_kv_gqa_attn_kernel<<<dim3(w.num_q_heads, B), 32, 0, stream_>>>(
                d_eag3_q_, d_eag3_k_, d_eag3_v_,
                d_eag3_k_cache_, d_eag3_v_cache_, d_eag3_attn_out_,
                B, w.num_q_heads, w.num_kv_heads, w.head_dim, w.num_passes, p, kMaxSpecK, d);
            if (B == 1) {
                rt_eag3_mxfp4_gemv_kernel<true, 1><<<dim3((H + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_attn_out_, w.o_proj.nibbles, w.o_proj.scales,
                    nullptr, d_eag3_x_, B, H, H);
            } else {
                rt_eag3_mxfp4_tc_gemm_kernel<true><<<dim3((H + 31) / 32, b_grid16), 128, 0, stream_>>>(
                    d_eag3_attn_out_, w.o_proj.nibbles, w.o_proj.scales,
                    nullptr, d_eag3_x_, B, H, H);
            }

            rt_eag3_rmsnorm_f32_kernel<<<B, 256, 0, stream_>>>(
                d_eag3_x_, w.ffn_norm.data, d_eag3_norm_, B, H, 1e-6f);
            if (B == 1) {
                rt_eag3_mxfp4_swiglu_kernel<1><<<dim3((I + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_norm_,
                    w.gate_proj.nibbles, w.gate_proj.scales,
                    w.up_proj.nibbles, w.up_proj.scales,
                    d_eag3_ffn_act_, B, I, H);
                rt_eag3_mxfp4_gemv_kernel<true, 1><<<dim3((H + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_ffn_act_, w.down_proj.nibbles, w.down_proj.scales,
                    nullptr, d_eag3_x_, B, H, I);
            } else {
                rt_eag3_mxfp4_tc_swiglu_kernel<<<dim3((I + 31) / 32, b_grid16), 128, 0, stream_>>>(
                    d_eag3_norm_,
                    w.gate_proj.nibbles, w.gate_proj.scales,
                    w.up_proj.nibbles, w.up_proj.scales,
                    d_eag3_ffn_act_, B, I, H);
                rt_eag3_mxfp4_tc_gemm_kernel<true><<<dim3((H + 31) / 32, b_grid16), 128, 0, stream_>>>(
                    d_eag3_ffn_act_, w.down_proj.nibbles, w.down_proj.scales,
                    nullptr, d_eag3_x_, B, H, I);
            }
        }

        // 2c. Final RMSNorm -> next_hidden = h + rec_proj(h) (if d+1 < K) -> lm_proj(h) (+ optional LoRA)
        rt_eag3_rmsnorm_f32_kernel<<<B, 256, 0, stream_>>>(
            d_eag3_x_, w.final_norm.data, d_eag3_norm_, B, H, 1e-6f);
        if (out_conf != nullptr && w.aux_head.valid() && w.aux_features >= 2 && d_eag3_conf_out_ != nullptr) {
            rt_eag3_confidence_step_kernel<<<B, 256, 0, stream_>>>(
                d_eag3_norm_, w.aux_head.data, d_eag3_conf_out_, B, K, d, H);
        }
        if (d + 1 < K) {
            if (B == 1) {
                rt_eag3_mxfp4_gemv_kernel<true, 1><<<dim3((H + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_norm_, w.rec_proj.nibbles, w.rec_proj.scales,
                    d_eag3_norm_, d_eag3_state_, B, H, H);
            } else {
                rt_eag3_mxfp4_tc_gemm_kernel<true><<<dim3((H + 31) / 32, b_grid16), 128, 0, stream_>>>(
                    d_eag3_norm_, w.rec_proj.nibbles, w.rec_proj.scales,
                    d_eag3_norm_, d_eag3_state_, B, H, H);
            }
        }
        if (B == 1) {
            rt_eag3_fp16_gemv_kernel<false, 1><<<dim3((R + 3) / 4, 1), 128, 0, stream_>>>(
                d_eag3_norm_, w.lm_proj.data, d_eag3_z_, B, R, H);
            if (has_lora) {
                rt_eag3_fp16_gemv_kernel<false, 1><<<dim3((w.lora_rank + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_norm_, w.session_lora_A.data, d_eag3_lora_tmp_, B, w.lora_rank, H);
                rt_eag3_fp16_gemv_kernel<true, 1><<<dim3((R + 3) / 4, 1), 128, 0, stream_>>>(
                    d_eag3_lora_tmp_, w.session_lora_B.data, d_eag3_z_, B, R, w.lora_rank);
            }
        } else if (B <= 8) {
            rt_eag3_fp16_gemv_kernel<false, 8><<<dim3((R + 3) / 4, b_grid8), 128, 0, stream_>>>(
                d_eag3_norm_, w.lm_proj.data, d_eag3_z_, B, R, H);
            if (has_lora) {
                rt_eag3_fp16_gemv_kernel<false, 8><<<dim3((w.lora_rank + 3) / 4, b_grid8), 128, 0, stream_>>>(
                    d_eag3_norm_, w.session_lora_A.data, d_eag3_lora_tmp_, B, w.lora_rank, H);
                rt_eag3_fp16_gemv_kernel<true, 8><<<dim3((R + 3) / 4, b_grid8), 128, 0, stream_>>>(
                    d_eag3_lora_tmp_, w.session_lora_B.data, d_eag3_z_, B, R, w.lora_rank);
            }
        } else {
            rt_eag3_fp16_gemv_kernel<false, 16><<<dim3((R + 3) / 4, b_grid16), 128, 0, stream_>>>(
                d_eag3_norm_, w.lm_proj.data, d_eag3_z_, B, R, H);
            if (has_lora) {
                rt_eag3_fp16_gemv_kernel<false, 16><<<dim3((w.lora_rank + 3) / 4, b_grid16), 128, 0, stream_>>>(
                    d_eag3_norm_, w.session_lora_A.data, d_eag3_lora_tmp_, B, w.lora_rank, H);
                rt_eag3_fp16_gemv_kernel<true, 16><<<dim3((R + 3) / 4, b_grid16), 128, 0, stream_>>>(
                    d_eag3_lora_tmp_, w.session_lora_B.data, d_eag3_z_, B, R, w.lora_rank);
            }
        }

        // 2d. Fused L2-resident MXFP4 Vocab Head + Coupled Philox4x32 Gumbel-Max Argmax!
        if (B == 1) {
            rt_eag3_vocab_head_part_kernel<1, 256><<<dim3(n_vocab_parts, 1), 128, vocab_smem, stream_>>>(
                d_eag3_z_, w.vocab_dict.nibbles, w.vocab_dict.scales, w.vocab_bias.data,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple, d,
                d_eag3_part_score_, d_eag3_part_id_, B, V, R);
        } else if (R <= 128) {
            rt_eag3_vocab_head_part_tc_kernel<<<dim3(n_vocab_parts, b_grid16), 128, vocab_smem, stream_>>>(
                d_eag3_z_, w.vocab_dict.nibbles, w.vocab_dict.scales, w.vocab_bias.data,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple, d,
                d_eag3_part_score_, d_eag3_part_id_, B, V, R);
        } else {
            rt_eag3_vocab_head_part_kernel<8, 256><<<dim3(n_vocab_parts, b_grid8), 128, vocab_smem, stream_>>>(
                d_eag3_z_, w.vocab_dict.nibbles, w.vocab_dict.scales, w.vocab_bias.data,
                d_sample_seeds_, d_sample_pos_, d_sample_temps_, gcouple, d,
                d_eag3_part_score_, d_eag3_part_id_, B, V, R);
        }
        rt_eag3_vocab_head_final_kernel<<<B, 256, 0, stream_>>>(
            d_eag3_part_score_, d_eag3_part_id_, d_eag3_tok_cur_, d_eag3_draft_out_,
            B, K, d, n_vocab_parts);
    }

    // 3. Single D2H copy of `B * K` drafted token IDs (+ optional confidence probs) at the end of the block!
    const bool has_eag3_conf = (out_conf != nullptr) && w.aux_head.valid() &&
                               (w.aux_features >= 2) && (d_eag3_conf_out_ != nullptr);
    if (out_conf != nullptr && !has_eag3_conf) {
        std::fill(out_conf, out_conf + static_cast<size_t>(B) * K, -1.0f);
    }
    return check_cuda(cudaMemcpyAsync(out_draft_tokens, d_eag3_draft_out_,
                                      static_cast<size_t>(B) * K * sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream_), "D2H eag3 draft_out", err_out) &&
           (!has_eag3_conf || check_cuda(cudaMemcpyAsync(out_conf, d_eag3_conf_out_,
                                                         static_cast<size_t>(B) * K * sizeof(float),
                                                         cudaMemcpyDeviceToHost, stream_), "D2H eag3 conf_out", err_out)) &&
           check_cuda(cudaStreamSynchronize(stream_), "sync draft_eagle3_block", err_out);
}

