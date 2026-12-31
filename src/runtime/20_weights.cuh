// src/runtime/20_weights.cuh — Ds41ModelWeights pack binding and auxiliary head loaders
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/20_weights.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif

// ============================================================================
// Ds41ModelWeights Implementation
// ============================================================================

static ds41::tp::Fp8Dims fp8_dims(const Fp8WeightView& t) noexcept {
    return {t.rows, t.cols, t.scale_rows, t.scale_cols, t.fp8_block32_valid};
}

// Works for LayerWeights and DsparkLayerWeights, which name these tensors alike.
template <class LayerT>
static ds41::tp::LayerShardDims layer_shard_dims(const LayerT& lw) noexcept {
    ds41::tp::LayerShardDims d{};
    d.wq_b_rows    = lw.wq_b.rows;
    d.wo_a_rows    = lw.wo_a.rows;
    d.wo_b_cols    = lw.wo_b.cols;
    d.sink_elems   = static_cast<int64_t>(lw.attn_sink.rows) * lw.attn_sink.cols;
    d.expert_inter = lw.experts.inter_per_rank;
    d.shared_w1    = fp8_dims(lw.shared_w1);
    d.shared_w3    = fp8_dims(lw.shared_w3);
    d.shared_w2    = fp8_dims(lw.shared_w2);
    return d;
}

Ds41ModelWeights::~Ds41ModelWeights() {
    release();
}

void Ds41ModelWeights::release() {
    for (void* p : side_state_.owned_packed12_dev_ptrs) {
        if (p) cudaFree(p);
    }
    if (const auto* ops = ::ds41::gb10_carveout::get_runtime_ops(); ops && ops->free_slab) {
        for (auto& reg : side_state_.carveout_regions) {
            if (reg.valid()) ops->free_slab(reg);
        }
    }
    if (const auto* vhooks = ::ds41::vision_offload::get_engine_hooks(); vhooks && vhooks->detach_owner) {
        vhooks->detach_owner(this);
    }
    side_state_ = SideState{};
    for (void* p : owned_gpu_allocs_) {
        if (p) cudaFree(p);
    }
    owned_gpu_allocs_.clear();
    non_bos_guard_masked_ = 0;
    if (registered_host_slab_) {
        (void)cudaHostUnregister(registered_host_slab_);
        registered_host_slab_ = nullptr;
    }
    embed_w_ = DenseTensorView{};
    embed_cache_ = nullptr;
    draft_experts_ = nullptr;
    dense_store_ = nullptr;
    final_norm_w_ = DenseTensorView{};
    head_w_ = DenseTensorView{};
    cert_int8_head_ = CertInt8HeadView{};
    lmhead_g16_ = LmHeadG16View{};
    dspark_svd_head_ = dspark_svd::DsparkSvdHeadView{};
    for (auto& lw : layers_) lw = LayerWeights{};
    dspark_ = Ds41DsparkWeights{};
    num_bound_layers_ = 0;
    head_vocab_offset_ = 0;
    nvme_offload_active_ = false;
    tp2_experts_bin_path_.clear();
    has_checkpoint_sha256_ = false;
    checkpoint_sha256_.fill(0u);
}

bool Ds41ModelWeights::load_cert_int8_head(const std::string& path, std::string* err_out,
                                           uint64_t /*min_free_ram_mib*/) {
    struct CertInt8Header {
        char     magic[8];
        uint32_t version;
        uint32_t rank;
        uint32_t world_size;
        uint32_t vocab_total;
        uint32_t vocab_local;
        uint32_t vocab_offset;
        uint32_t hidden_size;
        uint32_t flags;
        uint64_t w_int8_off;
        uint64_t scale_off;
        uint64_t wnorm_off;
        uint64_t bound_off;
        uint64_t total_bytes;
        uint8_t  payload_sha[32];
        uint8_t  reserved[16];
    };
    static_assert(sizeof(CertInt8Header) == 128, "CertInt8Header must be 128 bytes");

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (err_out) *err_out = "cert-int8 file not found: " + path;
        return false;
    }
    CertInt8Header hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || std::memcmp(hdr.magic, "DS41CI8H", 8) != 0 || hdr.version != 1u) {
        if (err_out) *err_out = "Invalid DS41CI8H header in " + path;
        return false;
    }
    if (static_cast<int>(hdr.hidden_size) != kHiddenSize || hdr.vocab_local == 0u) {
        if (err_out) *err_out = "Unexpected dims in DS41CI8H header: " + path;
        return false;
    }
    if (head_w_.valid() && (static_cast<int>(hdr.vocab_local) != head_w_.rows ||
                            static_cast<int>(hdr.vocab_offset) != head_vocab_offset_)) {
        if (err_out) *err_out = "DS41CI8H shard dims do not match bound head.weight";
        return false;
    }
    if (const char* why = ds41::tp::check_cert_header(hdr.vocab_total, hdr.vocab_local, hdr.vocab_offset,
                                                      hdr.rank, hdr.world_size, rank_, world_size_)) {
        if (err_out) *err_out = std::string("DS41CI8H ") + why + ": " + path;
        return false;
    }

    const size_t w_bytes = static_cast<size_t>(hdr.vocab_local) * hdr.hidden_size;
    const size_t v_bytes = static_cast<size_t>(hdr.vocab_local) * sizeof(float);
    std::vector<uint8_t> h_w(w_bytes);
    std::vector<float> h_sc(hdr.vocab_local), h_wn(hdr.vocab_local), h_bd(hdr.vocab_local);

    f.seekg(static_cast<std::streamoff>(hdr.w_int8_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_w.data()), static_cast<std::streamsize>(w_bytes));
    f.seekg(static_cast<std::streamoff>(hdr.scale_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_sc.data()), static_cast<std::streamsize>(v_bytes));
    f.seekg(static_cast<std::streamoff>(hdr.wnorm_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_wn.data()), static_cast<std::streamsize>(v_bytes));
    f.seekg(static_cast<std::streamoff>(hdr.bound_off), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_bd.data()), static_cast<std::streamsize>(v_bytes));
    if (!f) {
        if (err_out) *err_out = "Short read in DS41CI8H file: " + path;
        return false;
    }
    {
        bool has_sha = false;
        for (int i = 0; i < 32; ++i) {
            if (hdr.payload_sha[i] != 0u) { has_sha = true; break; }
        }
        if (has_sha) {
            ds41::sha256::Hasher hasher;
            hasher.update(h_w.data(), w_bytes);
            hasher.update(h_sc.data(), v_bytes);
            hasher.update(h_wn.data(), v_bytes);
            hasher.update(h_bd.data(), v_bytes);
            const auto got_sha = hasher.finish();
            if (std::memcmp(got_sha.data(), hdr.payload_sha, 32) != 0) {
                if (err_out) *err_out = "DS41CI8H payload SHA-256 mismatch (corrupted cert-int8 head): " + path;
                return false;
            }
        }
    }

    int8_t* d_w = nullptr;
    float* d_sc = nullptr;
    float* d_wn = nullptr;
    float* d_bd = nullptr;
    if (!check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc cert w_int8", err_out) ||
        !check_cuda(cudaMalloc(&d_sc, v_bytes), "cudaMalloc cert scale", err_out) ||
        !check_cuda(cudaMalloc(&d_wn, v_bytes), "cudaMalloc cert wnorm", err_out) ||
        !check_cuda(cudaMalloc(&d_bd, v_bytes), "cudaMalloc cert bound", err_out)) {
        if (d_w) cudaFree(d_w);
        if (d_sc) cudaFree(d_sc);
        if (d_wn) cudaFree(d_wn);
        if (d_bd) cudaFree(d_bd);
        return false;
    }
    owned_gpu_allocs_.push_back(d_w);
    owned_gpu_allocs_.push_back(d_sc);
    owned_gpu_allocs_.push_back(d_wn);
    owned_gpu_allocs_.push_back(d_bd);

    const bool want_split = env_cert_split_nibble() && ((hdr.hidden_size & 63u) == 0u);
    if (want_split) {
        const size_t V_loc = static_cast<size_t>(hdr.vocab_local);
        const size_t K_dim = static_cast<size_t>(hdr.hidden_size);
        const size_t K2 = K_dim >> 1;
        const size_t plane_bytes = V_loc * K2;
        std::vector<uint8_t> h_planes(w_bytes);
        for (size_t v = 0; v < V_loc; ++v) {
            const int8_t* src = reinterpret_cast<const int8_t*>(h_w.data()) + v * K_dim;
            uint8_t* dst_hi = h_planes.data() + v * K2;
            uint8_t* dst_lo = h_planes.data() + plane_bytes + v * K2;
            double lo2 = 0.0, hi2 = 0.0;
            for (size_t p = 0; p < K2; ++p) {
                uint8_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
                ds41::cert_p17c::split_nibble_encode_i8(src[2 * p],     h0, l0);
                ds41::cert_p17c::split_nibble_encode_i8(src[2 * p + 1], h1, l1);
                dst_hi[p] = static_cast<uint8_t>(h0 | (h1 << 4));
                dst_lo[p] = static_cast<uint8_t>(l0 | (l1 << 4));
                const double lv0 = static_cast<double>(ds41::cert_p17c::split_nibble_lo4_val(l0));
                const double lv1 = static_cast<double>(ds41::cert_p17c::split_nibble_lo4_val(l1));
                const double hv0 = static_cast<double>(ds41::cert_p17c::split_nibble_hi4_val(h0));
                const double hv1 = static_cast<double>(ds41::cert_p17c::split_nibble_hi4_val(h1));
                lo2 += lv0 * lv0 + lv1 * lv1;
                hi2 += hv0 * hv0 + hv1 * hv1;
            }
            // Store row_bound_hi4 directly in h_wn (row_wnorm slot -> 0 B extra GPU RAM!)
            h_wn[v] = ds41::cert_p17c::compute_row_bound_hi4_from_int8(
                h_bd[v], h_sc[v], std::sqrt(lo2), std::sqrt(hi2));
        }
        if (!check_cuda(cudaMemcpy(d_w, h_planes.data(), w_bytes, cudaMemcpyHostToDevice), "H2D cert split_nibble", err_out) ||
            !check_cuda(cudaMemcpy(d_sc, h_sc.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert scale", err_out) ||
            !check_cuda(cudaMemcpy(d_wn, h_wn.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert bound_hi4", err_out) ||
            !check_cuda(cudaMemcpy(d_bd, h_bd.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert bound", err_out)) {
            return false;
        }
    } else {
        ds41::pretouch_host_pages(h_w.data(), w_bytes);
        if (!check_cuda(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice), "H2D cert w_int8", err_out) ||
            !check_cuda(cudaMemcpy(d_sc, h_sc.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert scale", err_out) ||
            !check_cuda(cudaMemcpy(d_wn, h_wn.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert wnorm", err_out) ||
            !check_cuda(cudaMemcpy(d_bd, h_bd.data(), v_bytes, cudaMemcpyHostToDevice), "H2D cert bound", err_out)) {
            return false;
        }
    }

    cert_int8_head_.w_int8 = d_w;
    cert_int8_head_.row_scale = d_sc;
    cert_int8_head_.row_wnorm = d_wn;
    cert_int8_head_.row_bound = d_bd;
    cert_int8_head_.vocab_local = static_cast<int>(hdr.vocab_local);
    cert_int8_head_.vocab_offset = static_cast<int>(hdr.vocab_offset);
    cert_int8_head_.hidden_size = static_cast<int>(hdr.hidden_size);
    cert_int8_head_.split_nibble = want_split;
    return true;
}

bool Ds41ModelWeights::build_cert_int8_head_from_bf16(std::string* err_out,
                                                      uint64_t /*min_free_ram_mib*/) {
    if (!head_w_.valid() || head_w_.dtype != ds41::pack::DTYPE_BF16 || head_w_.cols != kHiddenSize) {
        if (err_out) *err_out = "build_cert_int8_head_from_bf16 requires bound BF16 head.weight";
        return false;
    }
    const int V_local = head_w_.rows;
    const size_t w_bytes = static_cast<size_t>(V_local) * kHiddenSize;
    const size_t v_bytes = static_cast<size_t>(V_local) * sizeof(float);

    int8_t* d_w = nullptr;
    float* d_sc = nullptr;
    float* d_wn = nullptr;
    float* d_bd = nullptr;
    if (!check_cuda(cudaMalloc(&d_w, w_bytes), "cudaMalloc cert w_int8", err_out) ||
        !check_cuda(cudaMalloc(&d_sc, v_bytes), "cudaMalloc cert scale", err_out) ||
        !check_cuda(cudaMalloc(&d_wn, v_bytes), "cudaMalloc cert wnorm", err_out) ||
        !check_cuda(cudaMalloc(&d_bd, v_bytes), "cudaMalloc cert bound", err_out)) {
        if (d_w) cudaFree(d_w);
        if (d_sc) cudaFree(d_sc);
        if (d_wn) cudaFree(d_wn);
        if (d_bd) cudaFree(d_bd);
        return false;
    }
    owned_gpu_allocs_.push_back(d_w);
    owned_gpu_allocs_.push_back(d_sc);
    owned_gpu_allocs_.push_back(d_wn);
    owned_gpu_allocs_.push_back(d_bd);

    const bool want_split = env_cert_split_nibble() && ((kHiddenSize & 63) == 0);
    if (want_split) {
        ds41::cert_p17c::cuda::p17c_cert_split_nibble_build_from_bf16_kernel<<<V_local, 256>>>(
            static_cast<const __nv_bfloat16*>(head_w_.data),
            reinterpret_cast<uint8_t*>(d_w), d_sc, d_wn, d_bd, V_local, kHiddenSize);
    } else {
        rt_cert_int8_build_kernel<<<V_local, 256>>>(
            static_cast<const __nv_bfloat16*>(head_w_.data), d_w, d_sc, d_wn, d_bd, V_local, kHiddenSize);
    }
    if (!check_cuda(cudaDeviceSynchronize(), "sync cert_int8_build", err_out)) return false;

    cert_int8_head_.w_int8 = d_w;
    cert_int8_head_.row_scale = d_sc;
    cert_int8_head_.row_wnorm = d_wn;
    cert_int8_head_.row_bound = d_bd;
    cert_int8_head_.vocab_local = V_local;
    cert_int8_head_.vocab_offset = head_vocab_offset_;
    cert_int8_head_.hidden_size = kHiddenSize;
    cert_int8_head_.split_nibble = want_split;
    return true;
}

bool Ds41ModelWeights::build_lmhead_g16_from_bf16(std::string* err_out) {
    namespace g16 = ds41::lmhead_g16;
    if (!fits_lmhead_g16()) {
        if (err_out) *err_out = "DS41_LMHEAD_G16=1 needs the BF16 head.weight shard of a cluster of one to four ranks";
        return false;
    }
    const size_t V = static_cast<size_t>(head_w_.rows), plane = V * g16::kRowBytes, bounds = V * sizeof(float);
    void* p[4] = {};
    const size_t bytes[4] = {plane, plane, bounds, bounds};
    for (int i = 0; i < 4; ++i) {
        if (!check_cuda(cudaMalloc(&p[i], bytes[i]), "cudaMalloc g16 LM head", err_out)) {
            for (int j = 0; j < i; ++j) cudaFree(p[j]);
            return false;
        }
    }
    owned_gpu_allocs_.insert(owned_gpu_allocs_.end(), p, p + 4);

    LmHeadG16View h;
    std::vector<int32_t> order;
    namespace dg = ds41::dspark_g16;
    if (ds41::draft_vocab::form_of(ds41::draft_vocab::env_mode(world_size_), world_size_, dg::env_enabled(world_size_),
                                   dg::env_refine_from_bf16(world_size_)) == ds41::draft_vocab::Form::Plane) {
        order = ds41::draft_vocab::shard_order(head_vocab_offset_, head_w_.rows, h.draft_rows);
    }
    if (!order.empty()) {
        int32_t* ids = nullptr;
        if (!check_cuda(cudaMalloc(&ids, order.size() * sizeof(int32_t)), "cudaMalloc order of the g16 LM head", err_out)) return false;
        owned_gpu_allocs_.push_back(ids);
        if (!check_cuda(cudaMemcpy(ids, order.data(), order.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                        "order of the g16 LM head", err_out)) return false;
        h.row_ids = ids;
    }
    h.coarse       = static_cast<const uint8_t*>(p[0]);
    h.residual     = static_cast<const uint8_t*>(p[1]);
    h.bound1       = static_cast<const float*>(p[2]);
    h.bound2       = static_cast<const float*>(p[3]);
    h.vocab_local  = head_w_.rows;
    h.vocab_offset = head_vocab_offset_;
    g16rt::g16_build_kernel<<<h.vocab_local, g16::kBlocks>>>(
        static_cast<const __nv_bfloat16*>(head_w_.data), static_cast<uint8_t*>(p[0]), static_cast<uint8_t*>(p[1]),
        static_cast<float*>(p[2]), static_cast<float*>(p[3]), h.row_ids);
    if (!check_cuda(cudaPeekAtLastError(), "build g16 LM head", err_out) ||
        !check_cuda(cudaDeviceSynchronize(), "sync g16 LM head", err_out)) {
        return false;
    }
    lmhead_g16_ = h;
    return true;
}

bool Ds41ModelWeights::load_dspark_svd_head(const std::string& path, std::string* err_out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err_out) *err_out = "dspark-svd file not found: " + path;
        return false;
    }
    const std::streamoff fsize_off = f.tellg();
    if (fsize_off < static_cast<std::streamoff>(sizeof(dspark_svd::Svd256FileHeader))) {
        if (err_out) *err_out = "dspark-svd file too small: " + path;
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    f.seekg(0, std::ios::beg);

    dspark_svd::Svd256FileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f) {
        if (err_out) *err_out = "Short read on DS41SVD2 header: " + path;
        return false;
    }
    const int V_local = head_w_.valid()
        ? head_w_.rows
        : static_cast<int>(ds41::tp::vocab_range(rank_, world_size_).size());
    const int vocab_off = head_w_.valid()
        ? head_vocab_offset_
        : static_cast<int>(ds41::tp::vocab_range(rank_, world_size_).first);
    if (!dspark_svd::validate_svd256_header(hdr, kHiddenSize, vocab_off, V_local, fsize)) {
        if (err_out) *err_out = "Invalid DS41SVD2 header or shard dims in " + path;
        return false;
    }

    const int R = static_cast<int>(hdr.rank_svd);
    const int H = static_cast<int>(hdr.hidden_size);
    const size_t vt_bytes        = static_cast<size_t>(R) * static_cast<size_t>(H) * sizeof(__half);
    const size_t uq_total_bytes  = static_cast<size_t>(hdr.vocab_size) * static_cast<size_t>(R);
    const size_t usc_total_bytes = static_cast<size_t>(hdr.vocab_size) * sizeof(float);
    const size_t uq_local_bytes  = static_cast<size_t>(V_local) * static_cast<size_t>(R);
    const size_t usc_local_bytes = static_cast<size_t>(V_local) * sizeof(float);

    std::vector<uint8_t> h_vt(vt_bytes);
    f.seekg(static_cast<std::streamoff>(hdr.vt_offset), std::ios::beg);
    f.read(reinterpret_cast<char*>(h_vt.data()), static_cast<std::streamsize>(vt_bytes));

    bool has_sha = false;
    for (int i = 0; i < 32; ++i) {
        if (hdr.payload_sha[i] != 0u) { has_sha = true; break; }
    }

    std::vector<int8_t> h_uq_local(uq_local_bytes);
    std::vector<float>  h_usc_local(V_local);
    if (has_sha) {
        std::vector<uint8_t> sha_buf;
        sha_buf.resize(vt_bytes + uq_total_bytes + usc_total_bytes);
        std::memcpy(sha_buf.data(), h_vt.data(), vt_bytes);
        f.seekg(static_cast<std::streamoff>(hdr.uq_offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(sha_buf.data() + vt_bytes), static_cast<std::streamsize>(uq_total_bytes));
        f.seekg(static_cast<std::streamoff>(hdr.uscale_offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(sha_buf.data() + vt_bytes + uq_total_bytes),
               static_cast<std::streamsize>(usc_total_bytes));
        if (!f) {
            if (err_out) *err_out = "Short read in DS41SVD2 payload: " + path;
            return false;
        }
        const auto got_sha = ds41::glp::sha256_bytes(sha_buf.data(), sha_buf.size());
        if (std::memcmp(got_sha.data(), hdr.payload_sha, 32) != 0) {
            if (err_out) *err_out = "DS41SVD2 payload SHA-256 mismatch (corrupted SVD head): " + path;
            return false;
        }
        std::memcpy(h_uq_local.data(),
                    sha_buf.data() + vt_bytes + static_cast<size_t>(vocab_off) * static_cast<size_t>(R),
                    uq_local_bytes);
        std::memcpy(h_usc_local.data(),
                    sha_buf.data() + vt_bytes + uq_total_bytes + static_cast<size_t>(vocab_off) * sizeof(float),
                    usc_local_bytes);
    } else {
        f.seekg(static_cast<std::streamoff>(hdr.uq_offset + static_cast<uint64_t>(vocab_off) * R), std::ios::beg);
        f.read(reinterpret_cast<char*>(h_uq_local.data()), static_cast<std::streamsize>(uq_local_bytes));
        f.seekg(static_cast<std::streamoff>(hdr.uscale_offset + static_cast<uint64_t>(vocab_off) * sizeof(float)), std::ios::beg);
        f.read(reinterpret_cast<char*>(h_usc_local.data()), static_cast<std::streamsize>(usc_local_bytes));
        if (!f) {
            if (err_out) *err_out = "Short read in DS41SVD2 local slice: " + path;
            return false;
        }
    }

    __half* d_vt = nullptr;
    int8_t* d_uq = nullptr;
    float*  d_usc = nullptr;
    if (!check_cuda(cudaMalloc(&d_vt, vt_bytes), "cudaMalloc dspark svd vt", err_out) ||
        !check_cuda(cudaMalloc(&d_uq, uq_local_bytes), "cudaMalloc dspark svd uq", err_out) ||
        !check_cuda(cudaMalloc(&d_usc, usc_local_bytes), "cudaMalloc dspark svd uscale", err_out)) {
        if (d_vt)  cudaFree(d_vt);
        if (d_uq)  cudaFree(d_uq);
        if (d_usc) cudaFree(d_usc);
        return false;
    }
    owned_gpu_allocs_.push_back(d_vt);
    owned_gpu_allocs_.push_back(d_uq);
    owned_gpu_allocs_.push_back(d_usc);

    if (!check_cuda(cudaMemcpy(d_vt, h_vt.data(), vt_bytes, cudaMemcpyHostToDevice), "H2D dspark svd vt", err_out) ||
        !check_cuda(cudaMemcpy(d_uq, h_uq_local.data(), uq_local_bytes, cudaMemcpyHostToDevice), "H2D dspark svd uq", err_out) ||
        !check_cuda(cudaMemcpy(d_usc, h_usc_local.data(), usc_local_bytes, cudaMemcpyHostToDevice), "H2D dspark svd uscale", err_out)) {
        return false;
    }

    dspark_svd_head_.vt           = d_vt;
    dspark_svd_head_.u_q          = d_uq;
    dspark_svd_head_.u_scale      = d_usc;
    dspark_svd_head_.vocab_local  = V_local;
    dspark_svd_head_.vocab_offset = vocab_off;
    dspark_svd_head_.hidden_size  = H;
    dspark_svd_head_.rank_svd     = R;
    dspark_svd_head_.digest_u64   = dspark_svd::header_digest_u64(hdr);
    return true;
}

void Ds41ModelWeights::set_manual_global(
    int rank,
    int world_size,
    DenseTensorView embed_w,
    DenseTensorView final_norm_w,
    DenseTensorView head_w,
    int head_vocab_offset
) {
    rank_ = rank;
    world_size_ = world_size;
    embed_w_ = embed_w;
    embed_cache_ = nullptr;
    final_norm_w_ = final_norm_w;
    head_w_ = head_w;
    head_vocab_offset_ = head_vocab_offset;
}

bool Ds41ModelWeights::attach_embed_cache(ds41::embed_offload::EmbedNvmeCache* cache, std::string* err_out) {
    if (!cache || !cache->ready() || embed_w_.data || embed_w_.dtype != ds41::pack::DTYPE_BF16 ||
        embed_w_.rows != static_cast<int>(cache->geometry().vocab) ||
        embed_w_.cols != static_cast<int>(cache->geometry().cols)) {
        if (err_out) *err_out = "the embed.weight row cache does not match the bound pack";
        return false;
    }
    embed_cache_ = cache;
    return true;
}

void Ds41ModelWeights::set_manual_layer(int layer_id, const LayerWeights& lw) {
    if (layer_id < 0 || layer_id >= kNumLayers) return;
    bool was_bound = layers_[layer_id].bound;
    layers_[layer_id] = lw;
    layers_[layer_id].layer_id = layer_id;
    layers_[layer_id].bound = true;
    if (!was_bound) ++num_bound_layers_;
}

void Ds41ModelWeights::set_manual_dspark(const Ds41DsparkWeights& dw) {
    dspark_ = dw;
}

// DS41_NON_BOS_GUARD: device copy of a [384] gate bias with the BOS experts of `layer` masked.
static bool make_non_bos_bias(const DenseTensorView& src, int layer, std::vector<void*>& owned,
                              DenseTensorView& out, std::string* err_out) {
    const size_t need = ds41::non_bos::bias_bytes(src.dtype);
    if (need == 0u || src.data == nullptr || src.nbytes < need) {
        if (err_out) *err_out = "DS41_NON_BOS_GUARD: layer " + std::to_string(layer) + " has a gate bias of an unknown type or size";
        return false;
    }
    std::vector<uint8_t> host(need);
    if (cudaMemcpy(host.data(), src.data, need, cudaMemcpyDefault) != cudaSuccess) {
        if (err_out) *err_out = "DS41_NON_BOS_GUARD: cannot read the gate bias";
        return false;
    }
    ds41::non_bos::mask_bias(host.data(), src.dtype, layer);
    void* d = nullptr;
    if (cudaMalloc(&d, need) != cudaSuccess ||
        cudaMemcpy(d, host.data(), need, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (d) cudaFree(d);
        if (err_out) *err_out = "DS41_NON_BOS_GUARD: cannot store the masked gate bias";
        return false;
    }
    owned.push_back(d);
    out = src;
    out.data = d;
    out.nbytes = need;
    return true;
}

bool Ds41ModelWeights::bind_dense(
    const ds41::pack::PackVmmLoader& loader,
    const std::string& name,
    DenseTensorView& out,
    bool required,
    std::string* err_out
) {
    const auto* e = loader.find(name);
    if (!e) {
        if (required && err_out) *err_out = "Missing required tensor: " + name;
        return !required;
    }
    const uint8_t* ptr = loader.tensor_data(e);
    if (!ptr) {
        if (err_out) *err_out = "Null data pointer for tensor: " + name;
        return false;
    }
    out.data   = ptr;
    out.dtype  = e->dtype;
    out.rows   = (e->ndim >= 1) ? static_cast<int>(e->shape[0]) : 1;
    out.cols   = (e->ndim >= 2) ? static_cast<int>(e->shape[1]) : 1;
    out.nbytes = e->data_nbytes;
    out.ndim   = e->ndim;
    return true;
}

bool Ds41ModelWeights::decode_or_bind_fp8(
    const ds41::pack::PackVmmLoader& loader,
    const std::string& w_name,
    const std::string& s_name,
    Fp8WeightView& out,
    bool required,
    std::string* err_out
) {
    const auto* ew = loader.find(w_name);
    const auto* es = loader.find(s_name);
    if (!ew || !es) {
        if (required && err_out) *err_out = "Missing FP8 weight/scale: " + w_name + " / " + s_name;
        return !required;
    }
    // A matrix in the store gets its address when a pass unpacks it. The checks below look at the bytes in host memory.
    const auto* const host = dense_store_ ? dense_store_->find(*ew) : nullptr;
    const uint8_t* wp = host ? host->raw : loader.tensor_data(ew);
    const uint8_t* sp = loader.tensor_data(es);
    const auto scales_fit = [&] { // what the packing reads
        if (!host || out.fp8_block32_valid) return true;
        if (err_out) *err_out = "DS41_DENSE_ONE_COPY: " + s_name + " does not have one scale for each 32 x 32 weights";
        return false;
    };
    if (!wp || !sp) {
        if (err_out) *err_out = "Null FP8 data pointer for: " + w_name;
        return false;
    }
    out.weight        = host ? nullptr : wp;
    out.packed_only   = false;
    if (host) {
        const auto id = ds41::dense_one::id_of(*ew);
        dense_store_->connect(id.layer, id.kind, {&out.weight, &out.packed_only});
    }
    out.rows          = static_cast<int>(host ? host->block.rows : ew->shape[0]);
    out.cols          = static_cast<int>(host ? host->block.cols : ew->shape[1]);
    out.fp8_block32_valid   = false;
    out.m3_fp8_layout_valid = false;
    out.weight_dtype  = ew->dtype;
    out.weight_nbytes = host ? host->bytes() : ew->data_nbytes;
    const auto* cut   = host ? (host->cut ? &host->block : nullptr) : loader.block_of(ew); // the loader has kept one block of the weight and all of its scales
    out.cut_cols      = cut && (cut->col != 0u || cut->col + cut->cols != static_cast<uint64_t>(es->shape[1]) * 32u);

    if (es->dtype == ds41::pack::DTYPE_F8_E8M0 && !cut) {
        out.scale        = sp; // Zero-copy directly into unified memory VMM slab!
        out.scale_rows   = (es->ndim >= 1) ? static_cast<int>(es->shape[0]) : 1;
        out.scale_cols   = (es->ndim >= 2) ? static_cast<int>(es->shape[1]) : 1;
        out.scale_nbytes = es->data_nbytes;
        out.fp8_block32_valid = ds41::dspark_moe_m3::shared_fp8_block32_structurally_valid(
            wp, ew->dtype, ew->ndim, out.rows, out.cols, out.weight_nbytes,
            sp, es->dtype, es->ndim, static_cast<int>(es->shape[0]), static_cast<int>(es->shape[1]), es->data_nbytes);
        out.m3_fp8_layout_valid = ds41::dspark_moe_m3::shared_fp8_m3_layout_valid(
            wp, ew->dtype, ew->ndim, out.rows, out.cols, out.weight_nbytes,
            sp, es->dtype, es->ndim, static_cast<int>(es->shape[0]), static_cast<int>(es->shape[1]), es->data_nbytes);
        return scales_fit();
    }
    if (es->dtype == ds41::pack::DTYPE_SCALE_HYB || es->dtype == ds41::pack::DTYPE_F8_E8M0) {
        std::vector<uint8_t> host_hyb;
        const uint8_t* sp_host = sp;
        if (loader.slab_is_device()) {
            if (!loader.copy_tensor_to_host(es, host_hyb)) {
                if (err_out) *err_out = "Failed to copy hybrid scale tensor to host: " + s_name;
                return false;
            }
            sp_host = host_hyb.data();
        }
        std::vector<uint8_t> decoded;
        int s_rows = static_cast<int>(es->shape[0]);
        int s_cols = static_cast<int>(es->shape[1]);
        if (es->dtype == ds41::pack::DTYPE_F8_E8M0) {
            decoded.assign(sp_host, sp_host + static_cast<size_t>(es->data_nbytes));
        } else if (!decode_scale_hybrid_host(sp_host, static_cast<size_t>(es->data_nbytes), s_rows, s_cols, decoded)) {
            if (err_out) *err_out = "Failed to decode hybrid scale tensor: " + s_name;
            return false;
        }
        if (cut) {
            if (!ds41::pack::cut_block32_scales(*cut, es->shape[0], es->shape[1], decoded)) {
                if (err_out) *err_out = "The scales do not fit: " + w_name;
                return false;
            }
            s_rows = static_cast<int>(cut->rows / 32u);
            s_cols = static_cast<int>(cut->cols / 32u);
        }
        uint8_t* d_sc = nullptr;
        owned_gpu_allocs_.push_back(nullptr); // may throw, so before the buffer exists; release() frees it, also after an error
        if (!check_cuda(cudaMalloc(&d_sc, decoded.size()), "cudaMalloc dense scale", err_out)) return false;
        owned_gpu_allocs_.back() = d_sc;
        if (!check_cuda(cudaMemcpy(d_sc, decoded.data(), decoded.size(), cudaMemcpyHostToDevice),
                        "cudaMemcpy dense scale", err_out)) {
            return false;
        }
        out.scale        = d_sc;
        out.scale_rows   = s_rows;
        out.scale_cols   = s_cols;
        out.scale_nbytes = static_cast<uint64_t>(decoded.size());
        out.fp8_block32_valid = ds41::dspark_moe_m3::shared_fp8_block32_structurally_valid(
            wp, ew->dtype, ew->ndim, out.rows, out.cols, out.weight_nbytes,
            d_sc, es->dtype, es->ndim, s_rows, s_cols, static_cast<uint64_t>(decoded.size()));
        out.m3_fp8_layout_valid = ds41::dspark_moe_m3::shared_fp8_m3_layout_valid(
            wp, ew->dtype, ew->ndim, out.rows, out.cols, out.weight_nbytes,
            d_sc, es->dtype, es->ndim, s_rows, s_cols, static_cast<uint64_t>(decoded.size()));
        return scales_fit();
    }
    if (err_out) *err_out = "Unsupported scale dtype for: " + s_name;
    return false;
}

bool Ds41ModelWeights::bind_experts_with_prefix(
    const ds41::pack::PackVmmLoader& loader,
    const std::string& prefix,
    int num_experts,
    Mxfp4ExpertTable& out,
    std::string* err_out,
    int draft_layer
) {
    if (num_experts <= 0) {
        if (err_out) *err_out = "Invalid num_experts for prefix " + prefix;
        return false;
    }
    std::vector<const uint8_t*> h_w1(num_experts), h_w3(num_experts), h_w2(num_experts);
    std::vector<const uint8_t*> h_s1(num_experts), h_s3(num_experts), h_s2(num_experts);
    std::vector<const uint32_t*> h_o1(num_experts, nullptr), h_o3(num_experts, nullptr), h_o2(num_experts, nullptr);

    // Weights that the loader gave to the store have an address only while they are in a slot. Everything else about them
    // is checked as usual, with the start of the pool in place of the address.
    const auto* const store = draft_layer >= 0 ? draft_experts_ : nullptr;
    const auto weight_at = [&](const ds41::pack::TensorEntry* te, int e, int part) {
        return store ? store->resident(draft_layer, e, part) : loader.tensor_data(te);
    };

    int inter_rank = 0;
    int hidden_dim = 0;
    bool any_hyb_1 = false, any_hyb_3 = false, any_hyb_2 = false;
    bool all_raw_m3_valid = true;
    std::vector<uint32_t> flat_o1, flat_o3, flat_o2;
    std::vector<size_t> pos_o1(num_experts, 0), pos_o3(num_experts, 0), pos_o2(num_experts, 0);
    std::vector<uint8_t> is_hyb_1(num_experts, 0u), is_hyb_3(num_experts, 0u), is_hyb_2(num_experts, 0u);

    for (int e = 0; e < num_experts; ++e) {
        const std::string ep = prefix + std::to_string(e) + ".";
        const auto* ew1 = loader.find(ep + "w1.weight");
        const auto* es1 = loader.find(ep + "w1.scale");
        const auto* ew3 = loader.find(ep + "w3.weight");
        const auto* es3 = loader.find(ep + "w3.scale");
        const auto* ew2 = loader.find(ep + "w2.weight");
        const auto* es2 = loader.find(ep + "w2.scale");
        if (!ew1 || !es1 || !ew3 || !es3 || !ew2 || !es2) {
            if (err_out) *err_out = "Missing routed expert tensors at " + ep;
            return false;
        }
        if (e == 0) {
            inter_rank = static_cast<int>(ew1->shape[0]);
            hidden_dim = static_cast<int>(ew1->shape[1]) * 2;
        }
        h_w1[e] = weight_at(ew1, e, 0);
        h_w3[e] = weight_at(ew3, e, 1);
        h_w2[e] = weight_at(ew2, e, 2);
        h_s1[e] = loader.tensor_data(es1);
        h_s3[e] = loader.tensor_data(es3);
        h_s2[e] = loader.tensor_data(es2);

        // Universal bind-time structural check (rejects malformed hidden_dim, dtypes,
        // shapes, or truncated bytes before reaching EITHER stock OR M3 kernels), plus
        // stricter M3 raw-layout eligibility (inter_rank 576 or 768, raw UE8M0, 16B aligned).
        auto mk_desc = [](const ds41::pack::TensorEntry* te, const uint8_t* ptr) noexcept {
            ds41::dspark_moe_m3::RawTensorDesc d{};
            if (te) {
                d.data   = ptr;
                d.dtype  = te->dtype;
                d.ndim   = te->ndim;
                d.rows   = static_cast<int>(te->shape[0]);
                d.cols   = static_cast<int>(te->shape[1]);
                d.nbytes = te->data_nbytes;
            }
            return d;
        };
        const auto d_w1 = mk_desc(ew1, store ? store->pool() : h_w1[e]);
        const auto d_w3 = mk_desc(ew3, store ? store->pool() : h_w3[e]);
        const auto d_w2 = mk_desc(ew2, store ? store->pool() : h_w2[e]);
        const auto d_s1 = mk_desc(es1, h_s1[e]);
        const auto d_s3 = mk_desc(es3, h_s3[e]);
        const auto d_s2 = mk_desc(es2, h_s2[e]);
        if (!ds41::dspark_moe_m3::routed_expert_structurally_valid(
                inter_rank, hidden_dim, d_w1, d_w3, d_w2, d_s1, d_s3, d_s2)) {
            if (err_out) *err_out = "Malformed routed expert tensor layout at " + ep;
            return false;
        }
        if (all_raw_m3_valid &&
            !ds41::dspark_moe_m3::routed_expert_m3_layout_valid(
                inter_rank, hidden_dim, d_w1, d_w3, d_w2, d_s1, d_s3, d_s2)) {
            all_raw_m3_valid = false;
        }

        auto prep_hyb = [&](const ds41::pack::TensorEntry* es, const uint8_t* sp,
                            std::vector<uint32_t>& flat, size_t& pos, uint8_t& flag, bool& any_flag) -> bool {
            if (es->dtype != ds41::pack::DTYPE_SCALE_HYB) return true;
            std::vector<uint8_t> host_hyb;
            const uint8_t* sp_host = sp;
            if (loader.slab_is_device()) {
                if (!loader.copy_tensor_to_host(es, host_hyb)) return false;
                sp_host = host_hyb.data();
            }
            std::vector<uint32_t> tmp;
            if (!build_scale_hybrid_row_offsets(sp_host, static_cast<size_t>(es->data_nbytes),
                                                static_cast<int>(es->shape[0]),
                                                static_cast<int>(es->shape[1]), tmp)) {
                return false;
            }
            pos = flat.size();
            flat.insert(flat.end(), tmp.begin(), tmp.end());
            flag = 1u;
            any_flag = true;
            return true;
        };
        if (!prep_hyb(es1, h_s1[e], flat_o1, pos_o1[e], is_hyb_1[e], any_hyb_1) ||
            !prep_hyb(es3, h_s3[e], flat_o3, pos_o3[e], is_hyb_3[e], any_hyb_3) ||
            !prep_hyb(es2, h_s2[e], flat_o2, pos_o2[e], is_hyb_2[e], any_hyb_2)) {
            if (err_out) *err_out = "Corrupt hybrid scale blob at " + ep;
            return false;
        }
    }

    auto upload_vec = [&](const auto& vec, auto** d_ptr, const char* tag) -> bool {
        using T = typename std::decay<decltype(vec)>::type::value_type;
        if (vec.empty()) { *d_ptr = nullptr; return true; }
        T* ptr = nullptr;
        size_t bytes = vec.size() * sizeof(T);
        if (!check_cuda(cudaMalloc(&ptr, bytes), tag, err_out)) return false;
        if (!check_cuda(cudaMemcpy(ptr, vec.data(), bytes, cudaMemcpyHostToDevice), tag, err_out)) {
            cudaFree(ptr);
            return false;
        }
        owned_gpu_allocs_.push_back(ptr);
        *d_ptr = ptr;
        return true;
    };

    uint32_t *d_flat_o1 = nullptr, *d_flat_o3 = nullptr, *d_flat_o2 = nullptr;
    if (!upload_vec(flat_o1, &d_flat_o1, "flat_o1") ||
        !upload_vec(flat_o3, &d_flat_o3, "flat_o3") ||
        !upload_vec(flat_o2, &d_flat_o2, "flat_o2")) {
        return false;
    }
    for (int e = 0; e < num_experts; ++e) {
        if (is_hyb_1[e]) h_o1[e] = d_flat_o1 + pos_o1[e];
        if (is_hyb_3[e]) h_o3[e] = d_flat_o3 + pos_o3[e];
        if (is_hyb_2[e]) h_o2[e] = d_flat_o2 + pos_o2[e];
    }

    if (!upload_vec(h_w1, &out.d_w1_ptrs, "d_w1_ptrs") ||
        !upload_vec(h_w3, &out.d_w3_ptrs, "d_w3_ptrs") ||
        !upload_vec(h_w2, &out.d_w2_ptrs, "d_w2_ptrs") ||
        !upload_vec(h_s1, &out.d_s1_ptrs, "d_s1_ptrs") ||
        !upload_vec(h_s3, &out.d_s3_ptrs, "d_s3_ptrs") ||
        !upload_vec(h_s2, &out.d_s2_ptrs, "d_s2_ptrs")) {
        return false;
    }
    if (any_hyb_1 && !upload_vec(h_o1, &out.d_s1_offs, "d_s1_offs")) return false;
    if (any_hyb_3 && !upload_vec(h_o3, &out.d_s3_offs, "d_s3_offs")) return false;
    if (any_hyb_2 && !upload_vec(h_o2, &out.d_s2_offs, "d_s2_offs")) return false;

    out.num_experts = num_experts;
    out.inter_per_rank = inter_rank;
    out.is_hybrid_s1 = any_hyb_1;
    out.is_hybrid_s3 = any_hyb_3;
    out.is_hybrid_s2 = any_hyb_2;
    out.m3_raw_layout_valid =
        all_raw_m3_valid &&
        (!any_hyb_1 || out.d_s1_offs != nullptr) &&
        (!any_hyb_3 || out.d_s3_offs != nullptr) &&
        (!any_hyb_2 || out.d_s2_offs != nullptr);

    if (store) return true; // the descriptors below hold fixed addresses, and only the prefill of main layers uses them

    // Pre-encode per-expert Blackwell sm_121a TMA 2D descriptors (zero weight copy!).
    (void)ds41::prefill_moe_tma::build_expert_tma_tables(
        h_w1, h_w3, h_w2, hidden_dim, inter_rank, owned_gpu_allocs_,
        out.d_w1_tmaps, out.d_w3_tmaps, out.d_w2_tmaps,
        out.w1_stack_tmap, out.w3_stack_tmap, out.w2_stack_tmap,
        out.tma_w1w3_valid, out.tma_w2_valid, out.w1w3_stack_valid, out.w2_stack_valid);
    // The pipelined W1/W3 kernel takes row-coded scales only (all experts).
    auto all = [](const std::vector<uint8_t>& v) { return std::all_of(v.begin(), v.end(), [](uint8_t b) { return b != 0u; }); };
    if (ds41::prefill_w1w3_p24d::env_w1w3_pipe() && out.tma_w1w3_valid && hidden_dim == 5120 &&
        ds41::prefill_moe::has_tile_kernels(inter_rank) &&
        all(is_hyb_1) && all(is_hyb_3)) {
        if (!check_cuda(ds41::prefill_moe_tma::build_w1w3_pipe_maps(
                            h_w1, h_w3, hidden_dim, inter_rank, owned_gpu_allocs_, out.d_w1_pipe_tmaps, out.d_w3_pipe_tmaps),
                        "W1/W3 pipe descriptors", err_out)) {
            return false;
        }
    }
    return true;
}

bool Ds41ModelWeights::bind_layer_experts(
    const ds41::pack::PackVmmLoader& loader,
    int layer_id,
    Mxfp4ExpertTable& out,
    std::string* err_out
) {
    const std::string prefix = "layers." + std::to_string(layer_id) + ".ffn.experts.";
    return bind_experts_with_prefix(loader, prefix, kNumRoutedExperts, out, err_out);
}

bool Ds41ModelWeights::build_manual_expert_tma_tables(Mxfp4ExpertTable& table, int hidden_dim) {
    if (table.num_experts <= 0 || !table.d_w1_ptrs || !table.d_w3_ptrs || !table.d_w2_ptrs) {
        return false;
    }
    const int E = table.num_experts;
    std::vector<const uint8_t*> h_w1(static_cast<size_t>(E), nullptr);
    std::vector<const uint8_t*> h_w3(static_cast<size_t>(E), nullptr);
    std::vector<const uint8_t*> h_w2(static_cast<size_t>(E), nullptr);
    if (cudaMemcpy(h_w1.data(), table.d_w1_ptrs, static_cast<size_t>(E) * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_w3.data(), table.d_w3_ptrs, static_cast<size_t>(E) * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_w2.data(), table.d_w2_ptrs, static_cast<size_t>(E) * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return false;
    }
    return ds41::prefill_moe_tma::build_expert_tma_tables(
        h_w1, h_w3, h_w2, hidden_dim, table.inter_per_rank, owned_gpu_allocs_,
        table.d_w1_tmaps, table.d_w3_tmaps, table.d_w2_tmaps,
        table.w1_stack_tmap, table.w3_stack_tmap, table.w2_stack_tmap,
        table.tma_w1w3_valid, table.tma_w2_valid, table.w1w3_stack_valid, table.w2_stack_valid);
}

bool Ds41ModelWeights::build_engram_weight_product(EngramLayerWeights& w, std::string* err_out) {
    auto is_4stream = [](const DenseTensorView& v) {
        return (v.rows == kHcMult && v.cols == kHiddenSize) || v.rows == kHcMult * kHiddenSize;
    };
    const bool q4 = is_4stream(w.q_weight), k4 = is_4stream(w.k_weight);
    const int rows = (q4 || k4) ? kHcMult : 1;
    w.qk_prod = nullptr;
    float* prod = nullptr;
    int* d_inexact = nullptr;
    if (cudaMalloc(&prod, static_cast<size_t>(rows) * kHiddenSize * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_inexact, sizeof(int)) != cudaSuccess) {
        if (prod) cudaFree(prod);
        (void)cudaGetLastError();
        return true;
    }
    int inexact = -1;
    const bool ok =
        check_cuda(cudaMemset(d_inexact, 0, sizeof(int)), "engram weight product", err_out) &&
        [&] {
            rt_engram_weight_product_kernel<<<rows, 256>>>(
                w.q_weight.data, w.q_weight.dtype, q4, w.k_weight.data, w.k_weight.dtype, k4,
                prod, d_inexact, rows, kHiddenSize);
            return check_cuda(cudaGetLastError(), "engram weight product", err_out);
        }() &&
        check_cuda(cudaMemcpy(&inexact, d_inexact, sizeof(int), cudaMemcpyDeviceToHost),
                   "engram weight product", err_out);
    cudaFree(d_inexact);
    if (!ok || inexact != 0) {
        cudaFree(prod);
        return ok;
    }
    owned_gpu_allocs_.push_back(prod);
    w.qk_prod = prod;
    return true;
}

bool Ds41ModelWeights::bind_dspark_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    std::string* err_out
) {
    dspark_ = Ds41DsparkWeights{};
    // Optional: packs without `mtp.0.*` (e.g. legacy 2-layer synthetic tests) leave `dspark_.bound = false`.
    if (!loader.find("mtp.0.main_proj.weight") || !loader.find("mtp.0.attn_norm.weight")) {
        return true;
    }

    if (!decode_or_bind_fp8(loader, "mtp.0.main_proj.weight", "mtp.0.main_proj.scale",
                            dspark_.main_proj, true, err_out) ||
        !bind_dense(loader, "mtp.0.main_norm.weight", dspark_.main_norm, true, err_out)) {
        dspark_ = Ds41DsparkWeights{};
        return false;
    }
    if (dspark_.main_proj.rows != kHiddenSize || (dspark_.main_proj.cols % kHiddenSize) != 0) {
        if (err_out) *err_out = "Invalid mtp.0.main_proj shape";
        dspark_ = Ds41DsparkWeights{};
        return false;
    }
    dspark_.num_taps = dspark_.main_proj.cols / kHiddenSize;
    if (dspark_.num_taps <= 0 || dspark_.num_taps > kDsparkLayers) {
        if (err_out) *err_out = "Unsupported mtp.0.main_proj num_taps";
        dspark_ = Ds41DsparkWeights{};
        return false;
    }

    int bound_m = 0;
    for (int m = 0; m < kDsparkLayers; ++m) {
        const std::string p = "mtp." + std::to_string(m) + ".";
        if (!loader.find(p + "attn_norm.weight")) break;
        DsparkLayerWeights& dw = dspark_.layers[m];
        dw.mtp_idx = m;

        if (!bind_dense(loader, p + "hc_attn_fn", dw.hc_attn_fn, true, err_out) ||
            !bind_dense(loader, p + "hc_attn_scale", dw.hc_attn_scale, true, err_out) ||
            !bind_dense(loader, p + "hc_attn_base", dw.hc_attn_base, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_fn", dw.hc_ffn_fn, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_scale", dw.hc_ffn_scale, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_base", dw.hc_ffn_base, true, err_out) ||
            !bind_dense(loader, p + "attn_norm.weight", dw.attn_norm, true, err_out) ||
            !bind_dense(loader, p + "ffn_norm.weight", dw.ffn_norm, true, err_out)) {
            dspark_ = Ds41DsparkWeights{};
            return false;
        }

        const std::string ap = p + "attn.";
        if (!decode_or_bind_fp8(loader, ap + "wq_a.weight", ap + "wq_a.scale", dw.wq_a, true, err_out) ||
            !bind_dense(loader, ap + "q_norm.weight", dw.q_norm, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wq_b.weight", ap + "wq_b.scale", dw.wq_b, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wkv.weight", ap + "wkv.scale", dw.wkv, true, err_out) ||
            !bind_dense(loader, ap + "kv_norm.weight", dw.kv_norm, true, err_out) ||
            !bind_dense(loader, ap + "attn_sink", dw.attn_sink, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wo_a.weight", ap + "wo_a.scale", dw.wo_a, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wo_b.weight", ap + "wo_b.scale", dw.wo_b, true, err_out)) {
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        dw.attn_sharded_in_pack = (world_size_ > 1) && (dw.wq_b.rows < kNumHeads * kHeadDim);

        const std::string fp = p + "ffn.";
        if (!bind_dense(loader, fp + "gate.weight", dw.ffn_gate_weight, true, err_out) ||
            !bind_dense(loader, fp + "gate.bias", dw.ffn_gate_bias, true, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w1.weight", fp + "shared_experts.w1.scale",
                                dw.shared_w1, true, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w3.weight", fp + "shared_experts.w3.scale",
                                dw.shared_w3, true, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w2.weight", fp + "shared_experts.w2.scale",
                                dw.shared_w2, true, err_out)) {
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        // Reject malformed DSpark shared FP8/scale layouts at bind time so neither
        // M3 nor stock shared FP8 kernels can index out-of-bounds scale rows/cols.
        if (!dw.shared_w1.fp8_block32_valid || !dw.shared_w3.fp8_block32_valid || !dw.shared_w2.fp8_block32_valid ||
            dw.shared_w1.cols != kHiddenSize || dw.shared_w3.cols != kHiddenSize || dw.shared_w2.rows != kHiddenSize ||
            dw.shared_w1.rows != dw.shared_w3.rows || dw.shared_w2.cols != dw.shared_w1.rows) {
            if (err_out) *err_out = "Malformed DSpark shared FP8 weight/scale layout at " + fp;
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        dw.shared_replicated = ds41::tp::shared_is_replicated(dw.shared_w1.rows, world_size_);
        const int e_mtp = dw.ffn_gate_weight.rows;
        if (e_mtp <= 0 || e_mtp > kNumRoutedExperts) {
            if (err_out) *err_out = "Invalid DSpark gate.weight rows";
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        // Reject malformed DSpark gate weight / bias layouts at bind time so neither
        // M3 nor stock/legacy routers can read out-of-bounds strides or bad bias dtypes.
        if (!ds41::dspark_moe_m3::gate_weight_structurally_valid(
                dw.ffn_gate_weight.data, dw.ffn_gate_weight.dtype,
                dw.ffn_gate_weight.ndim, dw.ffn_gate_weight.rows,
                dw.ffn_gate_weight.cols, dw.ffn_gate_weight.nbytes,
                e_mtp, kHiddenSize) ||
            !ds41::dspark_moe_m3::gate_bias_tensor_valid(
                dw.ffn_gate_bias.data, dw.ffn_gate_bias.dtype,
                dw.ffn_gate_bias.ndim, dw.ffn_gate_bias.rows,
                dw.ffn_gate_bias.cols, dw.ffn_gate_bias.nbytes,
                e_mtp)) {
            if (err_out) *err_out = "Malformed DSpark gate weight/bias tensor layout at " + fp;
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        if (!bind_experts_with_prefix(loader, fp + "experts.", e_mtp, dw.experts, err_out, m)) {
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        const char* why = ds41::tp::check_layer_shards(layer_shard_dims(dw), rank_, world_size_);
        if (!why) why = ds41::tp::check_same_shared_layout(dspark_.layers[0].shared_w1.rows, dw.shared_w1.rows, world_size_);
        if (why) {
            if (err_out) *err_out = p + why;
            dspark_ = Ds41DsparkWeights{};
            return false;
        }
        dw.bound = true;
        dspark_.num_routed_experts = e_mtp;
        ++bound_m;
    }

    if (bound_m <= 0) {
        dspark_ = Ds41DsparkWeights{};
        return true;
    }

    const std::string p_last = "mtp." + std::to_string(bound_m - 1) + ".";
    if (!bind_dense(loader, p_last + "norm.weight", dspark_.final_norm, true, err_out)) {
        dspark_ = Ds41DsparkWeights{};
        return false;
    }
    (void)bind_dense(loader, p_last + "markov_head.embed.weight", dspark_.markov_embed, false, nullptr);
    (void)bind_dense(loader, p_last + "markov_head.head.weight", dspark_.markov_head, false, nullptr);
    (void)bind_dense(loader, p_last + "confidence_head.proj.weight", dspark_.confidence_proj, false, nullptr);

    dspark_.num_layers = bound_m;
    int min_e_mtp = dspark_.num_routed_experts;
    for (int m = 0; m < bound_m; ++m) {
        if (dspark_.layers[m].bound && dspark_.layers[m].experts.num_experts < min_e_mtp) {
            min_e_mtp = dspark_.layers[m].experts.num_experts;
        }
    }
    dspark_.topk = std::min(kDsparkTopK, min_e_mtp);
    dspark_.bound = true;
    return true;
}

bool Ds41ModelWeights::bind_from_pack(
    const ds41::pack::PackVmmLoader& loader,
    int rank,
    int world_size,
    bool require_all_40,
    std::string* err_out,
    const std::string& experts_bin_path,
    ds41::dspark_expert_cache::DsparkExpertStore* draft_experts,
    ds41::dense_one::HostStore* dense_store
) {
    const std::string preset_expb = tp2_experts_bin_path_;
    release();
    draft_experts_ = draft_experts;
    dense_store_   = dense_store;
    if (!ds41::tp::valid_rank(rank, world_size)) {
        if (err_out) *err_out = "Invalid TP rank/world_size configuration";
        return false;
    }
    rank_ = rank;
    world_size_ = world_size;
    if (loader.header().version != 0u) {
        std::memcpy(checkpoint_sha256_.data(), loader.header().checkpoint_sha256, 32u);
        has_checkpoint_sha256_ = true;
    }

    // NVMe-offload worlds (`W <= 2`) external routed experts (`rank{r}.experts.bin`):
    // Resolved via explicit argument, prior `set_tp2_experts_bin_path()`, or `DS41_TP2_EXPERTS_BIN`.
    // Missing in-pack routed experts (`layers.{L}.ffn.experts.*`) are permitted ONLY on W <= 2 when
    // external `experts.bin` is active; W=3 and W=4 remain strictly fail-closed.
    const auto offload_spec = ds41::tp::NvmeOffloadSpec::for_world(world_size_);
    if (offload_spec.active) {
        const char* env_expb = std::getenv("DS41_TP2_EXPERTS_BIN");
        std::string resolved_expb = !experts_bin_path.empty()
            ? experts_bin_path
            : (!preset_expb.empty() ? preset_expb : ((env_expb && env_expb[0] != '\0') ? std::string(env_expb) : std::string{}));
        const bool pack_has_routed = tp2_stage_a::pack_has_routed_experts(loader.entries());
        if (!resolved_expb.empty()) {
            if (::access(resolved_expb.c_str(), R_OK) != 0) {
                if (err_out) {
                    *err_out = "WORLD=" + std::to_string(world_size_) + " experts.bin is not readable: " + resolved_expb;
                }
                return false;
            }
            nvme_offload_active_   = true;
            tp2_experts_bin_path_ = resolved_expb;
        } else if (!pack_has_routed) {
            if (err_out) {
                *err_out = "WORLD=" + std::to_string(world_size_) +
                           " split pack has no routed experts in .ds41 and no experts.bin path "
                           "(pass experts_bin_path or set DS41_TP2_EXPERTS_BIN)";
            }
            return false;
        }
    }

    // When PackVmmLoader allocated its slab directly via cudaMalloc (`slab_is_device() == true`),
    // pointers are ALREADY native GPU device pointers (250 GB/s DRAM / 1536 GB/s L2-hot)!
    // Otherwise on non-HMM discrete GPUs, register the host slab read-only mapped.
    if (!loader.slab_is_device()) {
        int pageable_access = 0;
        (void)cudaDeviceGetAttribute(&pageable_access, cudaDevAttrPageableMemoryAccess, 0);
        if (!pageable_access && loader.slab_data() && loader.payload_bytes() > 0) {
            void* slab_base = const_cast<uint8_t*>(loader.slab_data());
            if (cudaHostRegister(slab_base, loader.payload_bytes(),
                                 cudaHostRegisterReadOnly | cudaHostRegisterMapped) == cudaSuccess) {
                registered_host_slab_ = slab_base;
            }
        }
    }

    const auto* embed_e = loader.find("embed.weight");
    if (embed_e && loader.external_payload_bytes() != 0u && loader.is_tensor_skipped(embed_e)) {
        embed_w_.dtype  = embed_e->dtype; // shape only, see attach_embed_cache()
        embed_w_.rows   = static_cast<int>(embed_e->shape[0]);
        embed_w_.cols   = static_cast<int>(embed_e->shape[1]);
        embed_w_.nbytes = embed_e->data_nbytes;
        embed_w_.ndim   = embed_e->ndim;
    } else if (!bind_dense(loader, "embed.weight", embed_w_, require_all_40, err_out)) {
        return false;
    }
    if (embed_w_.valid() && embed_w_.rows != kVocabSize) {
        if (err_out) {
            *err_out = "Unsupported sharded embed.weight (rows=" + std::to_string(embed_w_.rows) +
                       ", expected full vocab " + std::to_string(kVocabSize) +
                       "; repack without --shard-embed)";
        }
        return false;
    }
    if (!bind_dense(loader, "norm.weight", final_norm_w_, require_all_40, err_out)) return false;
    if (!bind_dense(loader, "head.weight", head_w_, require_all_40, err_out)) return false;

    if (head_w_.valid()) {
        head_vocab_offset_ = ds41::tp::head_vocab_offset(head_w_.rows, rank_, world_size_);
        if (head_vocab_offset_ < 0) {
            if (err_out) {
                *err_out = "head.weight has " + std::to_string(head_w_.rows) + " rows, which is not the vocabulary slice of rank " +
                           std::to_string(rank_) + " at world_size " + std::to_string(world_size_);
            }
            return false;
        }
    }

    num_bound_layers_ = 0;
    int first_shared_w1_rows = 0;
    for (int L = 0; L < kNumLayers; ++L) {
        const std::string p = "layers." + std::to_string(L) + ".";
        if (!loader.find(p + "attn_norm.weight")) {
            if (require_all_40) {
                if (err_out) *err_out = "Missing layer " + std::to_string(L) + " tensors";
                return false;
            }
            continue;
        }
        LayerWeights& lw = layers_[L];
        lw.layer_id = L;

        // 1. mHC & Norms
        if (!bind_dense(loader, p + "hc_attn_fn", lw.hc_attn_fn, true, err_out) ||
            !bind_dense(loader, p + "hc_attn_scale", lw.hc_attn_scale, true, err_out) ||
            !bind_dense(loader, p + "hc_attn_base", lw.hc_attn_base, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_fn", lw.hc_ffn_fn, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_scale", lw.hc_ffn_scale, true, err_out) ||
            !bind_dense(loader, p + "hc_ffn_base", lw.hc_ffn_base, true, err_out) ||
            !bind_dense(loader, p + "attn_norm.weight", lw.attn_norm, true, err_out) ||
            !bind_dense(loader, p + "ffn_norm.weight", lw.ffn_norm, true, err_out)) {
            return false;
        }

        // 2. CSA2 Attention
        const std::string ap = p + "attn.";
        if (!decode_or_bind_fp8(loader, ap + "wq_a.weight", ap + "wq_a.scale", lw.wq_a, true, err_out) ||
            !bind_dense(loader, ap + "q_norm.weight", lw.q_norm, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wq_b.weight", ap + "wq_b.scale", lw.wq_b, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wkv.weight", ap + "wkv.scale", lw.wkv, true, err_out) ||
            !bind_dense(loader, ap + "kv_norm.weight", lw.kv_norm, true, err_out) ||
            !bind_dense(loader, ap + "attn_sink", lw.attn_sink, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wo_a.weight", ap + "wo_a.scale", lw.wo_a, true, err_out) ||
            !decode_or_bind_fp8(loader, ap + "wo_b.weight", ap + "wo_b.scale", lw.wo_b, true, err_out)) {
            return false;
        }
        lw.attn_sharded_in_pack = (world_size_ > 1) && (lw.wq_b.rows < kNumHeads * kHeadDim);

        // 2b. KV Compressor (L in {2, 8, 14, 20})
        const int ratio = compress_ratio_for_layer(L);
        if (is_kv_source_layer(L)) {
            if (!bind_dense(loader, ap + "compressor.wkv.weight", lw.comp_wkv, true, err_out) ||
                !bind_dense(loader, ap + "compressor.norm.weight", lw.comp_norm, true, err_out) ||
                !bind_dense(loader, ap + "indexer.wk.weight", lw.idx_wk, true, err_out) ||
                !bind_dense(loader, ap + "indexer.k_norm.weight", lw.idx_k_norm, true, err_out)) {
                return false;
            }
            if (ratio == 2) {
                if (!bind_dense(loader, ap + "compressor.wgate.weight", lw.comp_wgate, true, err_out)) {
                    return false;
                }
            }
        }
        // 2c. Sparse Indexer (L in {2, 8, 14, 20, 24, 28, 32, 36})
        if (is_index_source_layer(L)) {
            if (!decode_or_bind_fp8(loader, ap + "indexer.wq_b.weight", ap + "indexer.wq_b.scale",
                                    lw.idx_wq_b, true, err_out) ||
                !bind_dense(loader, ap + "indexer.weights_proj.weight", lw.idx_weights_proj, true, err_out)) {
                return false;
            }
        }

        // 3. MoE FFN
        const std::string fp = p + "ffn.";
        if (!bind_dense(loader, fp + "gate.weight", lw.ffn_gate_weight, true, err_out) ||
            !bind_dense(loader, fp + "gate.bias", lw.ffn_gate_bias, true, err_out) ||
            !bind_dense(loader, fp + "gate.bias_vl", lw.ffn_gate_bias_vl, false, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w1.weight", fp + "shared_experts.w1.scale",
                                lw.shared_w1, true, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w3.weight", fp + "shared_experts.w3.scale",
                                lw.shared_w3, true, err_out) ||
            !decode_or_bind_fp8(loader, fp + "shared_experts.w2.weight", fp + "shared_experts.w2.scale",
                                lw.shared_w2, true, err_out)) {
            return false;
        }
        lw.shared_replicated = ds41::tp::shared_is_replicated(lw.shared_w1.rows, world_size_);
        // DS41_NON_BOS_GUARD=1: masked bias for all rows but BOS, before anything is derived from the bias.
        if (ds41::non_bos::env_on() && ds41::non_bos::supported(world_size_, kNumLayers, kNumRoutedExperts)) {
            const int masked = ds41::non_bos::count_for_layer(L);
            if (masked > 0) {
                DenseTensorView bias{}, bias_vl{};
                if (!make_non_bos_bias(lw.ffn_gate_bias, L, owned_gpu_allocs_, bias, err_out)) return false;
                if (lw.ffn_gate_bias_vl.valid() &&
                    !make_non_bos_bias(lw.ffn_gate_bias_vl, L, owned_gpu_allocs_, bias_vl, err_out)) return false;
                lw.ffn_gate_bias_bos = lw.ffn_gate_bias;
                lw.ffn_gate_bias = bias;
                if (lw.ffn_gate_bias_vl.valid()) lw.ffn_gate_bias_vl = bias_vl;
                non_bos_guard_masked_ += masked;
            }
        }
        // Build per-row symmetric INT8 router + exact FP64 Cauchy-Schwarz bound
        // (~1.88 MiB/layer, 0-ULP fail-closed on OOM or non-BF16 shape)
        if (ds41::p20bd::env_cert_int8_router() &&
            lw.ffn_gate_weight.valid() &&
            lw.ffn_gate_weight.dtype == ds41::pack::DTYPE_BF16 &&
            lw.ffn_gate_weight.rows == kNumRoutedExperts &&
            lw.ffn_gate_weight.cols == kHiddenSize) {
            const size_t wi8_bytes = static_cast<size_t>(kNumRoutedExperts) * kHiddenSize;
            const size_t vec_bytes = static_cast<size_t>(kNumRoutedExperts) * sizeof(float);
            int8_t* d_wi8 = nullptr;
            float*  d_sc  = nullptr;
            float*  d_bd  = nullptr;
            if (cudaMalloc(&d_wi8, wi8_bytes) == cudaSuccess &&
                cudaMalloc(&d_sc,  vec_bytes) == cudaSuccess &&
                cudaMalloc(&d_bd,  vec_bytes) == cudaSuccess) {
                owned_gpu_allocs_.push_back(d_wi8);
                owned_gpu_allocs_.push_back(d_sc);
                owned_gpu_allocs_.push_back(d_bd);
                ds41::p20bd::cuda::p20d_build_cert_int8_router_kernel<<<kNumRoutedExperts, 256>>>(
                    static_cast<const __nv_bfloat16*>(lw.ffn_gate_weight.data),
                    d_wi8, d_sc, d_bd, kNumRoutedExperts, kHiddenSize);
                lw.cert_router.w_int8    = d_wi8;
                lw.cert_router.row_scale = d_sc;
                lw.cert_router.row_bound = d_bd;
                lw.cert_router.rows      = kNumRoutedExperts;
                lw.cert_router.cols      = kHiddenSize;
            } else {
                if (d_wi8) cudaFree(d_wi8);
                if (d_sc)  cudaFree(d_sc);
                if (d_bd)  cudaFree(d_bd);
                (void)cudaGetLastError(); // Recoverable OOM: fail closed to full BF16 router
            }
        }
        if (tp2_stage_a::allow_missing_pack_routed_experts(world_size_, nvme_offload_active_)) {
            lw.experts = Mxfp4ExpertTable{};
            lw.experts.num_experts = kNumRoutedExperts;
            lw.experts.inter_per_rank = offload_spec.inter_per_rank;
        } else {
            if (!bind_layer_experts(loader, L, lw.experts, err_out)) return false;
        }
        if (num_bound_layers_ == 0) first_shared_w1_rows = lw.shared_w1.rows;
        const char* why = ds41::tp::check_layer_shards(layer_shard_dims(lw), rank_, world_size_);
        if (!why) why = ds41::tp::check_same_shared_layout(first_shared_w1_rows, lw.shared_w1.rows, world_size_);
        if (why) {
            if (err_out) *err_out = p + why;
            return false;
        }

        // 4. Optional Engram projections (L in {1, 14})
        if (is_engram_layer(L)) {
            const std::string ep = p + "engram.";
            (void)bind_dense(loader, ep + "q_weight", lw.engram.q_weight, false, nullptr);
            (void)bind_dense(loader, ep + "k_weight", lw.engram.k_weight, false, nullptr);
            // False only for damaged tensors, not for missing ones.
            if (!decode_or_bind_fp8(loader, ep + "wkv.weight", ep + "wkv.scale", lw.engram.wkv, false, err_out)) return false;
            // Every rank reads the rows it needs by their global number.
            if (lw.engram.wkv.valid() && static_cast<int64_t>(lw.engram.wkv.rows) != kEngramKvOutDim) {
                if (err_out) *err_out = ep + "wkv has only some of its rows, pack again without --shard-engram-wkv";
                return false;
            }
            // The kernels take the sizes from the model, so they would read past the end of a smaller scale tensor.
            if (lw.engram.wkv.valid() &&
                (static_cast<int64_t>(lw.engram.wkv.cols) != kEngramFlatDim || !lw.engram.wkv.fp8_block32_valid)) {
                if (err_out) *err_out = ep + "wkv or its scale has the wrong shape, pack again";
                return false;
            }
            if (env_engram_gate_fast() && lw.engram.q_weight.valid() && lw.engram.k_weight.valid() &&
                !build_engram_weight_product(lw.engram, err_out)) {
                return false;
            }
        }

        lw.bound = true;
        ++num_bound_layers_;
    }

    if (ds41::p20bd::env_cert_int8_router()) {
        if (!check_cuda(cudaDeviceSynchronize(), "sync p20d_build_cert_int8_router", err_out)) {
            return false;
        }
    }

    // Bind optional Stock 3-Layer DSpark (`mtp.0/1/2`) weights if present in pack
    if (!bind_dspark_from_pack(loader, err_out)) {
        return false;
    }

    // Record optional lazy Vision NVMe offload active state on NVMe-offload worlds (`W <= 2`)
    // when SEC_VISION_VIT was skipped at boot (0 MiB resident during text serving).
    if (offload_spec.active &&
        (loader.skip_section_mask() & (1u << static_cast<uint32_t>(ds41::pack::SEC_VISION_VIT))) != 0u) {
        side_state_.vision_offload_active = true;
    }

    if (dense_store_) {
        namespace one = ds41::dense_one;
        if (const one::Id id = dense_store_->unconnected(); id.valid()) {
            if (err_out) {
                *err_out = "DS41_DENSE_ONE_COPY: layer " + std::to_string(id.layer) + " has " + one::kind_name(id.kind) +
                           ", but it is not complete in the pack";
            }
            return false;
        }
        if (!nvme_offload_active_) { // several layers in work at a time would share the buffer
            std::fprintf(stderr, "[ds41_dense] rank=%d all experts are in memory, so DS41_DENSE_ONE_COPY has no effect\n", rank_);
            if (!ds41::page_kinds::give_back_rest()) { // the pages that wait for the packed matrices
                if (err_out) *err_out = "DS41_PAGE_KINDS: memory could not be given back";
                return false;
            }
            owned_gpu_allocs_.reserve(owned_gpu_allocs_.size() + kNumLayers * one::kKinds);
            for (int L = 0; L < kNumLayers; ++L) {
                for (int k = 0; k < one::kKinds; ++k) {
                    if (dense_store_->find(L, k) &&
                        !check_cuda(one::place_raw(*dense_store_, L, k, owned_gpu_allocs_), "dense raw", err_out)) return false;
                }
            }
            dense_store_ = nullptr;
        }
    }
    return num_bound_layers_ > 0;
}

