#pragma once
// Host half of tests/test_tp3_shard_oracle_gpu.cu: what each rank owns, slicing and joining of weights,
// reading rank packs, FP64 references and error statistics. No CUDA, so test_tp3_shard_oracle_host and
// test_tp3_oracle_packs_host.py check it without a GPU.

#include "ds41_config.h"
#include "ds41_pack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ds41::tp3_oracle {

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------- what each rank owns
// Written out by hand. The test compares the runtime's offsets with these numbers, so they must not be
// computed from ds41_tp_layout.hpp.
struct Slice {
    int head0, heads, group0, groups; // attention
    int mid0, mid, q0, q_rows;        // rows of wo_a and columns of wo_b, rows of wq_b
    int inter0, inter, vocab0, vocab; // experts and shared expert, head.weight
};
inline constexpr Slice kTp3[3] = {
    { 0, 24, 0, 3,    0, 3072,     0, 12288,    0, 768,     0, 43104},
    {24, 24, 3, 3, 3072, 3072, 12288, 12288,  768, 768, 43104, 43104},
    {48, 16, 6, 2, 6144, 2048, 24576,  8192, 1536, 768, 86208, 43072}};
inline constexpr Slice kTp4[4] = {
    { 0, 16, 0, 2,    0, 2048,     0, 8192,    0, 576,     0, 32320},
    {16, 16, 2, 2, 2048, 2048,  8192, 8192,  576, 576, 32320, 32320},
    {32, 16, 4, 2, 4096, 2048, 16384, 8192, 1152, 576, 64640, 32320},
    {48, 16, 6, 2, 6144, 2048, 24576, 8192, 1728, 576, 96960, 32320}};
inline constexpr Slice kTp1 = {0, 64, 0, 8, 0, 8192, 0, 32768, 0, 2304, 0, 129280};
inline const Slice& slice_of(int rank, int world) { return world == 3 ? kTp3[rank] : world == 4 ? kTp4[rank] : kTp1; }

// ---------------------------------------------------------------- weights
// FP8: E4M3 bytes, one UE8M0 scale per 32 rows and 32 columns.
// FP4: two E2M1 values per byte (low nibble first), one scale per row and 32 columns.
struct Mat {
    bool  fp4 = false;
    int   rows = 0, cols = 0;
    Bytes w, s;
    size_t row_bytes() const { return fp4 ? cols / 2 : cols; }
    int    rows_per_scale() const { return fp4 ? 1 : 32; }
    int    scale_rows() const { return rows / rows_per_scale(); }
    int    scale_cols() const { return cols / 32; }
    bool operator==(const Mat& o) const { return fp4 == o.fp4 && rows == o.rows && cols == o.cols && w == o.w && s == o.s; }
};

inline void check(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

inline Bytes sub(const Bytes& a, size_t stride, size_t r0, size_t rows, size_t c0, size_t cols) {
    check((r0 + rows) * stride <= a.size() && c0 + cols <= stride, "slice outside the tensor");
    Bytes b(rows * cols);
    for (size_t r = 0; r < rows; ++r) std::memcpy(b.data() + r * cols, a.data() + (r0 + r) * stride + c0, cols);
    return b;
}
inline Mat slice(const Mat& a, int r0, int rows, int c0, int cols) {
    const int rb = a.rows_per_scale();
    check(r0 % rb == 0 && rows % rb == 0 && c0 % 32 == 0 && cols % 32 == 0, "slice off the scale grid");
    Mat b;
    b.fp4 = a.fp4; b.rows = rows; b.cols = cols;
    const size_t div = a.fp4 ? 2 : 1;
    b.w = sub(a.w, a.row_bytes(), r0, rows, c0 / div, cols / div);
    b.s = sub(a.s, a.scale_cols(), r0 / rb, rows / rb, c0 / 32, cols / 32);
    return b;
}
inline Mat rows_of(const Mat& a, int r0, int rows) { return slice(a, r0, rows, 0, a.cols); }
inline Mat cols_of(const Mat& a, int c0, int cols) { return slice(a, 0, a.rows, c0, cols); }

inline Bytes join_cols(const std::vector<const Bytes*>& parts, size_t rows) {
    Bytes out;
    for (size_t r = 0; r < rows; ++r) for (const Bytes* p : parts) {
        const size_t n = p->size() / rows;
        out.insert(out.end(), p->begin() + r * n, p->begin() + (r + 1) * n);
    }
    return out;
}
// The tensor of one rank again, from the shards of all ranks.
inline Mat join(const std::vector<Mat>& parts, bool by_rows) {
    Mat a = parts.at(0);
    if (by_rows) {
        for (size_t i = 1; i < parts.size(); ++i) {
            check(parts[i].cols == a.cols, "row shards of different width");
            a.rows += parts[i].rows;
            a.w.insert(a.w.end(), parts[i].w.begin(), parts[i].w.end());
            a.s.insert(a.s.end(), parts[i].s.begin(), parts[i].s.end());
        }
        return a;
    }
    std::vector<const Bytes*> w, s;
    a.cols = 0;
    for (const Mat& p : parts) {
        check(p.rows == a.rows, "column shards of different height");
        a.cols += p.cols;
        w.push_back(&p.w);
        s.push_back(&p.s);
    }
    a.w = join_cols(w, a.rows);
    a.s = join_cols(s, a.scale_rows());
    return a;
}

struct Expert { Mat w1, w3, w2; };
// One layer of world_size 1. `sink` and the norms keep the bytes and the dtype of the pack.
struct Layer {
    Mat wq_a, wkv, wq_b, wo_a, wo_b, sh1, sh3, sh2;
    Bytes q_norm, kv_norm, sink;
    uint32_t q_norm_dt = pack::DTYPE_BF16, kv_norm_dt = pack::DTYPE_BF16, sink_dt = pack::DTYPE_F32;
    std::vector<int> ids; // global expert ids, ascending
    std::vector<Expert> experts;
};
inline Expert slice_expert(const Expert& e, int i0, int n) { return {rows_of(e.w1, i0, n), rows_of(e.w3, i0, n), cols_of(e.w2, i0, n)}; }

// ---------------------------------------------------------------- rank packs
inline Bytes decode_scales(const Bytes& in, size_t rows, size_t cols) {
    Bytes out;
    out.reserve(rows * cols);
    size_t p = 0;
    const auto need = [&](size_t n) { check(p + n <= in.size(), "hybrid scales end early"); };
    for (size_t r = 0; r < rows; ++r) {
        need(1);
        const int mode = in[p++];
        if (mode == pack::kScaleRowRaw) {
            need(cols);
            out.insert(out.end(), in.begin() + p, in.begin() + p + cols);
            p += cols;
            continue;
        }
        check(mode == pack::kScaleRow1Bit || mode == pack::kScaleRow2Bit, "bad hybrid scale row");
        const size_t per = 8 / mode, bytes = (cols + per - 1) / per;
        need(1 + bytes);
        const uint8_t base = in[p++];
        for (size_t c = 0; c < cols; ++c)
            out.push_back(uint8_t(base + ((in[p + c / per] >> (c % per * mode)) & ((1 << mode) - 1))));
        p += bytes;
    }
    check(p == in.size(), "hybrid scales are too long");
    return out;
}

// The packer's hybrid coding, with the start of each row as the kernels take it.
inline Bytes encode_scales(const Mat& a, std::vector<uint32_t>& offs) {
    const size_t cols = a.scale_cols();
    Bytes out;
    offs.clear();
    for (int r = 0; r < a.scale_rows(); ++r) {
        const uint8_t* s = a.s.data() + r * cols;
        const auto mm = std::minmax_element(s, s + cols);
        const uint8_t lo = *mm.first;
        const int span = *mm.second - lo, mode = span <= 1 ? pack::kScaleRow1Bit : span <= 3 ? pack::kScaleRow2Bit : pack::kScaleRowRaw;
        offs.push_back(uint32_t(out.size()));
        out.push_back(uint8_t(mode));
        if (mode == pack::kScaleRowRaw) { out.insert(out.end(), s, s + cols); continue; }
        out.push_back(lo);
        const size_t per = 8 / mode, at = out.size();
        out.resize(at + (cols + per - 1) / per);
        for (size_t c = 0; c < cols; ++c) out[at + c / per] |= uint8_t((s[c] - lo) << (c % per * mode));
    }
    return out;
}

// Reads single tensors. A rank pack is about 90 GB, so three of them never fit in memory together.
class PackFile {
public:
    struct Tensor { uint32_t dtype = 0; std::vector<int> shape; Bytes data; };

    PackFile(const std::string& path, int rank, int world) : path_(path), f_(std::fopen(path.c_str(), "rb"), &std::fclose) {
        check(f_ != nullptr, "cannot open " + path);
        pack::PackHeader h{};
        read(&h, sizeof h, 0);
        check(std::memcmp(h.magic, pack::kPackMagic, sizeof h.magic) == 0 && h.version == pack::kPackVersion, path + " is not a rank pack");
        check(int(h.rank) == rank && int(h.world_size) == world,
              path + " is rank " + std::to_string(h.rank) + " of " + std::to_string(h.world_size) + ", expected rank " +
                  std::to_string(rank) + " of " + std::to_string(world));
        check(h.num_tensors < (1u << 24), path + " has a bad tensor count");
        table_.resize(h.num_tensors);
        read(table_.data(), table_.size() * sizeof(pack::TensorEntry), h.table_offset);
        std::memcpy(sha_, h.checkpoint_sha256, sizeof sha_);
    }
    bool same_checkpoint(const PackFile& o) const { return std::memcmp(sha_, o.sha_, sizeof sha_) == 0; }
    // Scales come back as raw UE8M0 bytes.
    Tensor get(const std::string& name) const {
        for (const auto& e : table_) {
            if (std::strncmp(e.name, name.c_str(), sizeof e.name) != 0) continue;
            Tensor t;
            t.dtype = e.dtype;
            for (uint32_t i = 0; i < e.ndim && i < 4; ++i) t.shape.push_back(int(e.shape[i]));
            t.data.resize(e.data_nbytes);
            read(t.data.data(), t.data.size(), e.data_offset);
            if (e.dtype == pack::DTYPE_SCALE_HYB) t.data = decode_scales(t.data, e.shape[0], e.shape[1]);
            return t;
        }
        throw std::runtime_error(path_ + " has no " + name);
    }
    // prefix + ".weight" and prefix + ".scale". Expert weights are stored as [rows, cols / 2] bytes.
    Mat mat(const std::string& prefix, bool fp4) const {
        const Tensor w = get(prefix + ".weight");
        Tensor s = get(prefix + ".scale");
        Mat a;
        a.fp4 = fp4;
        check(w.shape.size() == 2 && s.shape.size() == 2, prefix + " is not a matrix");
        a.rows = w.shape[0];
        a.cols = w.shape[1] * (fp4 ? 2 : 1);
        a.w = w.data;
        a.s = std::move(s.data);
        check(s.shape[0] == a.scale_rows() && s.shape[1] == a.scale_cols() && a.w.size() == a.rows * a.row_bytes() &&
                  a.s.size() == size_t(a.scale_rows()) * a.scale_cols(), prefix + " has a scale of the wrong shape");
        return a;
    }

private:
    void read(void* dst, size_t n, uint64_t off) const {
        check(fseeko(f_.get(), off_t(off), SEEK_SET) == 0 && std::fread(dst, 1, n, f_.get()) == n, path_ + " is truncated");
    }
    std::string path_;
    std::unique_ptr<FILE, int (*)(FILE*)> f_;
    std::vector<pack::TensorEntry> table_;
    uint8_t sha_[32];
};

struct PackSet {
    std::vector<std::unique_ptr<PackFile>> ranks;
    PackSet(const std::string& dir, int world) {
        for (int r = 0; r < world; ++r) {
            ranks.push_back(std::make_unique<PackFile>(dir + "/rank" + std::to_string(r) + ".ds41", r, world));
            check(ranks[0]->same_checkpoint(*ranks[r]), dir + ": the ranks come from different checkpoints");
        }
    }
    int world() const { return int(ranks.size()); }

    // Every rank must hold the same bytes.
    PackFile::Tensor replicated(const std::string& name) const {
        auto a = ranks[0]->get(name);
        for (int r = 1; r < world(); ++r) check(ranks[r]->get(name).data == a.data, name + " differs between the ranks");
        return a;
    }
    Mat replicated_mat(const std::string& prefix) const {
        const Mat a = ranks[0]->mat(prefix, false);
        for (int r = 1; r < world(); ++r) check(ranks[r]->mat(prefix, false) == a, prefix + " differs between the ranks");
        return a;
    }
    // `width`: the full number of rows (or columns). A replicated tensor is accepted as it is.
    Mat sharded(const std::string& prefix, bool fp4, bool by_rows, int width) const {
        std::vector<Mat> parts;
        for (const auto& p : ranks) parts.push_back(p->mat(prefix, fp4));
        if ((by_rows ? parts[0].rows : parts[0].cols) == width) {
            for (const Mat& p : parts) check(p == parts[0], prefix + " differs between the ranks");
            return parts[0];
        }
        for (int r = 0; r < world(); ++r)
            check((by_rows ? parts[r].rows : parts[r].cols) == width / world(), prefix + ": rank " + std::to_string(r) + " has the wrong width");
        return join(parts, by_rows);
    }
    Layer layer(int l, const std::vector<int>& expert_ids, int inter = kMoeInterSize) const {
        const std::string p = "layers." + std::to_string(l) + ".", a = p + "attn.", f = p + "ffn.";
        Layer x;
        x.wq_a = replicated_mat(a + "wq_a");
        x.wkv = replicated_mat(a + "wkv");
        x.wq_b = replicated_mat(a + "wq_b");
        x.wo_a = replicated_mat(a + "wo_a");
        x.wo_b = replicated_mat(a + "wo_b");
        const auto dense = [&](const std::string& name, Bytes& b, uint32_t& dt) { auto t = replicated(name); b = std::move(t.data); dt = t.dtype; };
        dense(a + "q_norm.weight", x.q_norm, x.q_norm_dt);
        dense(a + "kv_norm.weight", x.kv_norm, x.kv_norm_dt);
        dense(a + "attn_sink", x.sink, x.sink_dt);
        x.sh1 = sharded(f + "shared_experts.w1", false, true, inter);
        x.sh3 = sharded(f + "shared_experts.w3", false, true, inter);
        x.sh2 = sharded(f + "shared_experts.w2", false, false, inter);
        x.ids = expert_ids;
        for (int e : expert_ids) {
            const std::string n = f + "experts." + std::to_string(e) + ".";
            x.experts.push_back({sharded(n + "w1", true, true, inter), sharded(n + "w3", true, true, inter), sharded(n + "w2", true, false, inter)});
        }
        return x;
    }
};

// ---------------------------------------------------------------- number formats
inline double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if ((b & 127) == 127) return NAN;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return b & 128 ? -v : v;
}
inline double e2m1(uint8_t n) {
    static constexpr double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return n & 8 ? -v[n & 7] : v[n & 7];
}
inline double ue8m0(uint8_t s) { return s == 255 ? NAN : std::ldexp(1.0, int(s) - 127); }

// Row r as FP32. Every product of a mantissa and a power of two in range is exact.
inline void decode_row(const Mat& a, int r, float* out) {
    const uint8_t* w = a.w.data() + size_t(r) * a.row_bytes();
    const uint8_t* s = a.s.data() + size_t(r / a.rows_per_scale()) * a.scale_cols();
    static const auto tab = [] { std::vector<float> t(256); for (int i = 0; i < 256; ++i) t[i] = float(e4m3(uint8_t(i))); return t; }();
    for (int b = 0; b < a.scale_cols(); ++b) {
        const float k = float(ue8m0(s[b]));
        for (int i = b * 32; i < b * 32 + 32; ++i) out[i] = k * (a.fp4 ? float(e2m1((w[i / 2] >> (i % 2 * 4)) & 15)) : tab[w[i]]);
    }
}
inline std::vector<float> decode(const Mat& a) {
    std::vector<float> v(size_t(a.rows) * a.cols);
    for (int r = 0; r < a.rows; ++r) decode_row(a, r, v.data() + size_t(r) * a.cols);
    return v;
}
// Quantised activations: one scale per row and 32 columns.
inline std::vector<float> decode_act(const uint8_t* a, const uint8_t* s, int rows, int cols) {
    std::vector<float> v(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c)
        v[size_t(r) * cols + c] = float(e4m3(a[size_t(r) * cols + c]) * ue8m0(s[size_t(r) * (cols / 32) + c / 32]));
    return v;
}

// ---------------------------------------------------------------- FP64 reference
template <class F> void parallel(int n, F f) {
    const int t = std::max(1, std::min<int>(n, int(std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int i = 0; i < t; ++i) th.emplace_back([=, &f] { for (int k = i; k < n; k += t) f(k); });
    for (auto& x : th) x.join();
}
inline double dot(const float* a, const float* b, int n) {
    double s[8] = {};
    for (int i = 0; i < n; i += 8) for (int j = 0; j < 8; ++j) s[j] += double(a[i + j]) * double(b[i + j]);
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}
// out[row[i], n] += act[i] . w[n] for every activation row i. `act` has w.cols values per row.
inline void add_matmul(std::vector<double>& out, const float* act, const std::vector<int>& row, const Mat& w) {
    parallel(w.rows, [&](int n) {
        std::vector<float> wr(w.cols);
        decode_row(w, n, wr.data());
        for (size_t i = 0; i < row.size(); ++i) out[size_t(row[i]) * w.rows + n] += dot(act + i * w.cols, wr.data(), w.cols);
    });
}

// ---------------------------------------------------------------- errors of summed outputs
struct Err { double rms = 0, max = 0; bool finite = true; }; // relative to the RMS of the reference
inline Err error(const std::vector<float>& y, const std::vector<double>& ref) {
    check(y.size() == ref.size(), "error: size");
    double se = 0, sr = 0;
    Err e;
    for (size_t i = 0; i < y.size(); ++i) {
        const double d = std::fabs(double(y[i]) - ref[i]);
        if (!std::isfinite(y[i]) || !std::isfinite(ref[i])) e.finite = false;
        se += d * d; sr += ref[i] * ref[i]; e.max = std::max(e.max, d);
    }
    const double scale = std::sqrt(sr / double(y.size()));
    e.rms = std::sqrt(se / double(y.size())) / scale;
    e.max /= scale;
    return e;
}
// (r0 + r1) + r2 at world_size 3, (r0 + r1) + (r2 + r3) at world_size 4, in FP32.
inline std::vector<float> reduce(const std::vector<std::vector<float>>& r) {
    std::vector<float> y(r.at(0).size());
    for (size_t i = 0; i < y.size(); ++i) {
        const float a = r[0][i] + r[1][i];
        y[i] = r.size() == 3 ? a + r[2][i] : a + (r[2][i] + r[3][i]);
    }
    return y;
}
// "No worse than TP4", as a number. Rounding errors of equal partial sums grow like 1 / sqrt(W) (~1.15x
// for MoE W2), while asymmetric wo_b (3072, 3072, 2048 vs 4x2048, reduced as (r0+r1)+r2) has expected
// ratio ~1.37x. A wrong slice is off by the size of the values themselves, a factor of 100,000 or more.
// The absolute limit catches an error both share.
inline constexpr double kRmsLimit = 1.45, kRmsAbsLimit = 1e-4;
inline bool acceptable(const Err& tp3, const Err& tp4) { return tp3.finite && tp4.finite && tp3.rms <= kRmsLimit * tp4.rms && tp3.rms < kRmsAbsLimit; }

// ---------------------------------------------------------------- synthetic layer
// Normal weights with the scale of each block at its largest value, like a real checkpoint. Two of eight
// rows of an FP4 matrix vary more from block to block, so all three codings of its scales occur.
inline uint8_t to_e4m3(double v) {
    const double a = std::min(std::fabs(v), 448.0);
    int lo = 0, hi = 126;
    while (lo < hi) { const int m = (lo + hi + 1) / 2; if (e4m3(uint8_t(m)) <= a) lo = m; else hi = m - 1; }
    if (lo < 126 && e4m3(uint8_t(lo + 1)) - a < a - e4m3(uint8_t(lo))) ++lo;
    return uint8_t(lo | (v < 0 ? 128 : 0));
}
inline uint8_t to_e2m1(double v) {
    int best = 0;
    for (int i = 1; i < 8; ++i) if (std::fabs(e2m1(uint8_t(i)) - std::fabs(v)) < std::fabs(e2m1(uint8_t(best)) - std::fabs(v))) best = i;
    return uint8_t(best | (v < 0 ? 8 : 0));
}
inline Mat random_mat(bool fp4, int rows, int cols, double sigma, uint64_t seed) {
    Mat a;
    a.fp4 = fp4; a.rows = rows; a.cols = cols;
    a.w.resize(rows * a.row_bytes());
    a.s.resize(size_t(a.scale_rows()) * a.scale_cols());
    const int rb = a.rows_per_scale();
    parallel(a.scale_rows(), [&](int sr) {
        std::mt19937_64 rng(seed * 1000003 + sr);
        std::normal_distribution<double> d(0, sigma);
        std::vector<double> v(size_t(rb) * 32);
        for (int b = 0; b < a.scale_cols(); ++b) {
            double top = 1e-30;
            const double k = !fp4 ? 1.0 : sr % 8 == 3 ? std::ldexp(1.0, -(b * 5 % 7)) : sr % 8 == 5 ? std::ldexp(1.0, -(b % 3)) : 1.0;
            for (double& x : v) { x = d(rng) * k; top = std::max(top, std::fabs(x)); }
            const int e = int(std::ceil(std::log2(top / (fp4 ? 6.0 : 448.0))));
            a.s[size_t(sr) * a.scale_cols() + b] = uint8_t(127 + e);
            for (int i = 0; i < rb * 32; ++i) {
                const double x = std::ldexp(v[i], -e);
                uint8_t* p = a.w.data() + size_t(sr * rb + i / 32) * a.row_bytes();
                const int c = b * 32 + i % 32;
                if (fp4) p[c / 2] |= uint8_t(to_e2m1(x) << (c % 2 * 4)); else p[c] = to_e4m3(x);
            }
        }
    });
    return a;
}
inline Bytes bf16_bytes(int n, float mean, float sigma, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> d(mean, sigma);
    Bytes b(size_t(n) * 2);
    for (int i = 0; i < n; ++i) { const float v = d(rng); std::memcpy(b.data() + i * 2, reinterpret_cast<const uint8_t*>(&v) + 2, 2); }
    return b;
}
inline Layer random_layer(const std::vector<int>& expert_ids, uint64_t seed) {
    constexpr int H = kHiddenSize, I = kMoeInterSize, Q = kQLoraRank, D = kHeadDim;
    Layer x;
    x.wq_a = random_mat(false, Q, H, 0.02, seed + 1);
    x.wkv = random_mat(false, D, H, 0.02, seed + 2);
    x.wq_b = random_mat(false, 64 * D, Q, 0.03, seed + 3);
    x.wo_a = random_mat(false, 8192, 4096, 0.02, seed + 4);
    x.wo_b = random_mat(false, H, 8192, 0.02, seed + 5);
    x.sh1 = random_mat(false, I, H, 0.02, seed + 6);
    x.sh3 = random_mat(false, I, H, 0.02, seed + 7);
    x.sh2 = random_mat(false, H, I, 0.02, seed + 8);
    x.q_norm = bf16_bytes(Q, 1.0f, 0.1f, seed + 9);
    x.kv_norm = bf16_bytes(D, 1.0f, 0.1f, seed + 10);
    std::vector<float> sink(64);
    for (int h = 0; h < 64; ++h) sink[h] = -1.0f + 0.05f * h; // every head differs, so a wrong head shows
    x.sink.resize(64 * 4);
    std::memcpy(x.sink.data(), sink.data(), x.sink.size());
    x.ids = expert_ids;
    for (size_t e = 0; e < expert_ids.size(); ++e)
        x.experts.push_back({random_mat(true, I, H, 0.02, seed + 100 + e * 3), random_mat(true, I, H, 0.02, seed + 101 + e * 3),
                             random_mat(true, H, I, 0.02, seed + 102 + e * 3)});
    return x;
}

// ---------------------------------------------------------------- routing
// The arrays the router writes, for `m` tokens that each pick kTopK of n experts. The experts of a token
// do not depend on m. `slot`: position of the expert among those of its token, in ascending expert order.
struct Route {
    std::vector<int32_t> active, offs, rows; // positions in ids, start of each expert's rows, token of each pair
    std::vector<float>   rw;
    std::vector<uint8_t> slot;
    int pairs() const { return int(rows.size()); }
};
inline Route route(int m, int n, uint64_t seed) {
    check(n >= kTopK, "route: too few experts");
    std::vector<std::vector<std::pair<int, float>>> of(n);
    std::vector<std::vector<uint8_t>> slot(n);
    for (int t = 0; t < m; ++t) {
        std::mt19937_64 rng(seed * 7919 + t);
        std::vector<int> pick(n);
        for (int i = 0; i < n; ++i) pick[i] = i;
        for (int i = 0; i < kTopK; ++i) std::swap(pick[i], pick[i + int(rng() % uint64_t(n - i))]);
        std::sort(pick.begin(), pick.begin() + kTopK);
        for (int i = 0; i < kTopK; ++i) {
            of[pick[i]].push_back({t, 0.05f + float(rng() % 1000) / 3000.0f});
            slot[pick[i]].push_back(uint8_t(i));
        }
    }
    Route r;
    r.offs.push_back(0);
    for (int e = 0; e < n; ++e) {
        if (of[e].empty()) continue;
        r.active.push_back(e);
        for (size_t i = 0; i < of[e].size(); ++i) { r.rows.push_back(of[e][i].first); r.rw.push_back(of[e][i].second); r.slot.push_back(slot[e][i]); }
        r.offs.push_back(int32_t(r.rows.size()));
    }
    return r;
}

} // namespace ds41::tp3_oracle
