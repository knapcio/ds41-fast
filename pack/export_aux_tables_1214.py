"""Export Auxiliary Binary Tables & Engram Shards (one to four ranks) for DeepSeek-V4.1-Flash-1214.

All exporters stream directly from the safetensors shards in constant (< 512 MiB, well under 2 GiB)
peak RAM on a single host:

  1. `--cert-int8`:
     Streams `head.weight` ([129280, 5120] BF16) and exports per-rank Per-Row Symmetric INT8
     certified LM-head tables (`ds41_cert_int8_head_rank{0..3}.bin` + `cert_int8_manifest.json`),
     matching `kernels/ds41_cert_int8_lmhead.cu:ds41_cert_int8_build_kernel` down to the ULP
     (FP64 residual norm + Higham term + outward `nextafterf(..., +inf)`).

  2. `--svd`:
     Streams `head.weight` (or `--svd-tensor`) in row blocks to compute Halko-Martinsson-Tropp
     Randomized Rank-256 SVD (`q=2, p=32, seed=20261214`) and exports `ds41_dspark_svd256.bin`
     + `svd256_manifest.json` matching `kernels/ds41_drafter_svd_head.cu` & `pack/build_svd_head.cu`
     (`Vt` FP16 `[R, H]`, `U_q` Int8 `[V, R]`, `U_scale` FP32 `[V]`).

  3. `--split-engram`:
     Streams `model-00047-of-00048.safetensors` (`layers.1.engram.embed.{weight,scale}`) and
     `model-00048-of-00048.safetensors` (`layers.14.engram.embed.{weight,scale}`) in 64 MiB chunks
     and writes exact `rank * part_rows` rank-sliced (one to four ranks), 4 KiB NVMe page-packed binaries
     (`engram_L1_rank{0..W-1}.bin`, `engram_L14_rank{0..W-1}.bin`, 15 rows x 264 B + 136 B pad/page,
     matching `include/ds41_engram_hot_cache.hpp:packed_page_file_offset`) + `engram_manifest.json`
     with per-shard SHA-256 checksums.
"""

import argparse
import hashlib
import json
import math
import os
import resource
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    _HAS_NUMPY = False

# Binary format constants
PACK_ALIGN = 65536
TENSOR_ALIGN = 256

CERT_INT8_MAGIC = b"DS41CI8H"
CERT_INT8_VERSION = 1
CERT_INT8_HDR_FMT = "<8sIIIIIIIIQQQQQ32s16s"
CERT_INT8_HDR_SIZE = struct.calcsize(CERT_INT8_HDR_FMT)
assert CERT_INT8_HDR_SIZE == 128

SVD256_MAGIC = b"DS41SVD2"
SVD256_VERSION = 1
SVD256_HDR_FMT = "<8sIIIIIQQQQ32s36s"
SVD256_HDR_SIZE = struct.calcsize(SVD256_HDR_FMT)
assert SVD256_HDR_SIZE == 128

ENGRAM_PAGE_BYTES = 4096
DEFAULT_CERT_WORLDS = (4, 3, 2)
DEFAULT_ENGRAM_SHARDS = {
    1: "model-00047-of-00048.safetensors",
    14: "model-00048-of-00048.safetensors",
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


def _read_exact(f, nbytes: int, context: str) -> bytes:
    buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise IOError(f"Short read for {context}: got {len(buf)} bytes, expected {nbytes}")
    return buf


def _read_safetensors_header(path: str) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        hl_raw = _read_exact(f, 8, f"{path}:hdr_len")
        hl = struct.unpack("<Q", hl_raw)[0]
        hdr_raw = _read_exact(f, hl, f"{path}:hdr_json")
        return 8 + hl, json.loads(hdr_raw.decode("utf-8"))


def _load_weight_map(model_dir: str) -> Optional[Dict[str, str]]:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        return None
    with open(idx_path, "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def _resolve_tensor_location(
    model_dir: str,
    tensor_name: str,
    wm: Optional[Dict[str, str]],
    fallback_shard: Optional[str] = None,
) -> Tuple[str, int, dict]:
    shard = wm.get(tensor_name) if wm is not None else None
    if shard is None:
        shard = fallback_shard
    if shard is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in model.safetensors.index.json")
    spath = os.path.join(model_dir, shard)
    if not os.path.exists(spath):
        raise FileNotFoundError(f"Missing shard for '{tensor_name}': {spath}")
    base, hdr = _read_safetensors_header(spath)
    if tensor_name not in hdr:
        raise KeyError(f"Tensor '{tensor_name}' missing from header of {spath}")
    return spath, base, hdr[tensor_name]


def _write_json_atomic(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def _nextafter_f32_pos_inf_py(val: float) -> float:
    """Exact IEEE-754 nextafterf(float(val), +INFINITY) for finite non-negative values."""
    if math.isnan(val):
        return val
    f32_bytes = struct.pack("<f", val)
    u = struct.unpack("<I", f32_bytes)[0]
    # +inf is 0x7F800000; -0.0 is 0x80000000 -> +0.0 -> smallest subnormal 0x00000001
    if u == 0x80000000:
        u = 0
    if u < 0x7F800000:
        u += 1
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _f32_round_py(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _bf16_bytes_to_f32_numpy(raw: bytes, rows: int, cols: int) -> "np.ndarray":
    u16 = np.frombuffer(raw, dtype="<u2").reshape(rows, cols)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _cert_int8_quantize_chunk_numpy(
    raw_bf16: bytes, rows: int, cols: int
) -> Tuple[bytes, "np.ndarray", "np.ndarray", "np.ndarray", float, float]:
    """Exact NumPy equivalent of `ds41_cert_int8_build_kernel` (kernels/ds41_cert_int8_lmhead.cu)."""
    orig_f32 = _bf16_bytes_to_f32_numpy(raw_bf16, rows, cols)
    orig_f64 = orig_f32.astype(np.float64)

    amax = np.max(np.abs(orig_f64), axis=1)
    wnorm2 = np.sum(orig_f64 * orig_f64, axis=1)

    sc = np.maximum(amax.astype(np.float32), np.float32(1e-30)) / np.float32(127.0)
    inv_sc = np.where(sc > np.float32(0.0), np.float32(1.0) / sc, np.float32(0.0)).astype(np.float32)

    scaled = orig_f32 * inv_sc[:, None]
    clipped = np.clip(scaled, np.float32(-127.0), np.float32(127.0))
    qi = np.rint(clipped).astype(np.int8)

    deq_f32 = qi.astype(np.float32) * sc[:, None]
    diff_f64 = orig_f64 - deq_f32.astype(np.float64)
    res2 = np.sum(diff_f64 * diff_f64, axis=1)

    w_norm = np.sqrt(wnorm2)
    res_norm = np.sqrt(res2)

    row_wnorm = np.nextafter(w_norm.astype(np.float32), np.float32(np.inf))
    bnd = res_norm * 1.001 + 6.5e-4 * w_norm + 1e-35
    row_bound = np.nextafter(bnd.astype(np.float32), np.float32(np.inf))

    rel = res_norm / np.maximum(w_norm, 1e-30)
    return (
        qi.tobytes(),
        sc.astype("<f4"),
        row_wnorm.astype("<f4"),
        row_bound.astype("<f4"),
        float(np.max(rel)),
        float(np.sum(rel)),
    )


def _cert_int8_quantize_chunk_py(
    raw_bf16: bytes, rows: int, cols: int
) -> Tuple[bytes, bytes, bytes, bytes, float, float]:
    """Pure-Python exact equivalent of `ds41_cert_int8_build_kernel`."""
    w_out = bytearray(rows * cols)
    sc_out = bytearray(rows * 4)
    wn_out = bytearray(rows * 4)
    bd_out = bytearray(rows * 4)
    max_rel = 0.0
    sum_rel = 0.0

    for r in range(rows):
        row_off = r * cols * 2
        vals = [0.0] * cols
        amax = 0.0
        wnorm2 = 0.0
        for c in range(cols):
            b16 = struct.unpack_from("<H", raw_bf16, row_off + c * 2)[0]
            v = struct.unpack("<f", struct.pack("<I", b16 << 16))[0]
            vals[c] = v
            av = abs(v)
            if av > amax:
                amax = av
            wnorm2 += v * v

        sc = _f32_round_py(max(_f32_round_py(amax), _f32_round_py(1e-30)) / 127.0)
        inv_sc = _f32_round_py(1.0 / sc) if sc > 0.0 else 0.0
        res2 = 0.0
        dst_off = r * cols
        for c in range(cols):
            v = vals[c]
            q_in = _f32_round_py(v * inv_sc)
            if q_in < -127.0:
                q_in = -127.0
            elif q_in > 127.0:
                q_in = 127.0
            qi = int(round(q_in))  # Python 3 round() is IEEE ties-to-even (__float2int_rn)
            w_out[dst_off + c] = qi & 0xFF
            deq = _f32_round_py(float(qi) * sc)
            diff = v - deq
            res2 += diff * diff

        w_norm = math.sqrt(wnorm2)
        res_norm = math.sqrt(res2)
        wn_f32 = _nextafter_f32_pos_inf_py(w_norm)
        bnd = res_norm * 1.001 + 6.5e-4 * w_norm + 1e-35
        bd_f32 = _nextafter_f32_pos_inf_py(bnd)

        struct.pack_into("<f", sc_out, r * 4, sc)
        struct.pack_into("<f", wn_out, r * 4, wn_f32)
        struct.pack_into("<f", bd_out, r * 4, bd_f32)
        rel = res_norm / max(w_norm, 1e-30)
        if rel > max_rel:
            max_rel = rel
        sum_rel += rel

    return bytes(w_out), bytes(sc_out), bytes(wn_out), bytes(bd_out), max_rel, sum_rel


# =============================================================================
# 1. Per-Row INT8 Certified LM-Head Exporter (ds41_cert_int8_head_rank{0..3}.bin)
# =============================================================================

def export_cert_int8_heads(
    model_dir: str,
    out_dir: str,
    world_size: int = 4,
    tensor_name: str = "head.weight",
    chunk_rows: int = 2048,
    verbose: bool = True,
) -> Dict[str, object]:
    """Stream `head.weight` and export per-rank Per-Row INT8 certified LM-head binaries."""
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    wm = _load_weight_map(model_dir)
    spath, base, meta = _resolve_tensor_location(model_dir, tensor_name, wm)

    if meta["dtype"] != "BF16":
        raise ValueError(f"Expected BF16 for '{tensor_name}', got {meta['dtype']}")
    shape = [int(d) for d in meta["shape"]]
    if len(shape) != 2:
        raise ValueError(f"Expected 2D tensor for '{tensor_name}', got shape {shape}")
    V, D = shape
    # Same rows as head.weight in rank{r}.ds41 (uneven at world_size 3).
    vocab_ranges = [dp.tp_shard_range(V, r, world_size, dp.VOCAB_SHARD_BLOCK) for r in range(world_size)]
    b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    if (b1 - b0) != V * D * 2:
        raise ValueError(f"Unexpected byte size for '{tensor_name}': {b1 - b0} != {V * D * 2}")

    ranks_info: List[Dict[str, object]] = []
    with open(spath, "rb") as fin:
        for rank, (vocab_offset, vocab_end) in enumerate(vocab_ranges):
            V_local = vocab_end - vocab_offset
            w_int8_off = align_up(CERT_INT8_HDR_SIZE, TENSOR_ALIGN)
            scale_off = align_up(w_int8_off + V_local * D, TENSOR_ALIGN)
            wnorm_off = align_up(scale_off + V_local * 4, TENSOR_ALIGN)
            bound_off = align_up(wnorm_off + V_local * 4, TENSOR_ALIGN)
            total_bytes = align_up(bound_off + V_local * 4, PACK_ALIGN)
            fname = f"ds41_cert_int8_head_rank{rank}.bin"
            out_path = os.path.join(out_dir, fname)

            sc_all = bytearray()
            wn_all = bytearray()
            bd_all = bytearray()
            payload_hasher = hashlib.sha256()
            max_rel = 0.0
            sum_rel = 0.0

            with open(out_path, "wb") as fout:
                fout.seek(w_int8_off)
                fin.seek(base + b0 + vocab_offset * D * 2)
                done = 0
                while done < V_local:
                    cur = min(chunk_rows, V_local - done)
                    raw_bf16 = _read_exact(fin, cur * D * 2, f"{tensor_name}[r={rank},row={done}]")
                    if _HAS_NUMPY and np is not None:
                        w_bytes, sc_arr, wn_arr, bd_arr, mr, sr = _cert_int8_quantize_chunk_numpy(raw_bf16, cur, D)
                        sc_b, wn_b, bd_b = sc_arr.tobytes(), wn_arr.tobytes(), bd_arr.tobytes()
                    else:
                        w_bytes, sc_b, wn_b, bd_b, mr, sr = _cert_int8_quantize_chunk_py(raw_bf16, cur, D)

                    fout.write(w_bytes)
                    payload_hasher.update(w_bytes)
                    sc_all.extend(sc_b)
                    wn_all.extend(wn_b)
                    bd_all.extend(bd_b)
                    if mr > max_rel:
                        max_rel = mr
                    sum_rel += sr
                    done += cur

                # Write 256B-aligned row_scale, row_wnorm, row_bound
                for target_off, blob in ((scale_off, sc_all), (wnorm_off, wn_all), (bound_off, bd_all)):
                    pad = target_off - fout.tell()
                    if pad > 0:
                        fout.write(b"\x00" * pad)
                    fout.write(blob)
                    payload_hasher.update(blob)

                end_pad = total_bytes - fout.tell()
                if end_pad > 0:
                    fout.write(b"\x00" * end_pad)

                payload_sha = payload_hasher.digest()
                hdr_bin = struct.pack(
                    CERT_INT8_HDR_FMT,
                    CERT_INT8_MAGIC,
                    CERT_INT8_VERSION,
                    rank,
                    world_size,
                    V,
                    V_local,
                    vocab_offset,
                    D,
                    0,
                    w_int8_off,
                    scale_off,
                    wnorm_off,
                    bound_off,
                    total_bytes,
                    payload_sha,
                    b"\x00" * 16,
                )
                fout.seek(0)
                fout.write(hdr_bin)
                hdr_pad = w_int8_off - len(hdr_bin)
                if hdr_pad > 0:
                    fout.write(b"\x00" * hdr_pad)

            ranks_info.append({
                "rank": rank,
                "filename": fname,
                "vocab_offset": vocab_offset,
                "vocab_local": V_local,
                "hidden_size": D,
                "w_int8_offset": w_int8_off,
                "scale_offset": scale_off,
                "wnorm_offset": wnorm_off,
                "bound_offset": bound_off,
                "total_bytes": total_bytes,
                "payload_sha256": payload_sha.hex(),
                "mean_rel_residual": round(sum_rel / V_local, 6),
                "max_rel_residual": round(max_rel, 6),
            })
            if verbose:
                print(
                    f"[CERT-INT8] rank {rank}/{world_size} -> {fname} ({total_bytes / 1e6:.2f} MB, "
                    f"mean_rel={sum_rel / V_local:.4%}, max_rel={max_rel:.4%}, peak_rss={_peak_rss_mib():.1f} MiB)",
                    file=sys.stderr,
                )

    manifest = {
        "format": "ds41-cert-int8-head-v1",
        "source_tensor": tensor_name,
        "source_shard": os.path.basename(spath),
        "world_size": world_size,
        "vocab_total": V,
        "vocab_local": vocab_ranges[0][1],  # largest shard; see ranks[] for each rank's rows
        "hidden_size": D,
        "ranks": ranks_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }
    manifest_path = os.path.join(out_dir, "cert_int8_manifest.json")
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = manifest_path
    return manifest


# =============================================================================
# 2. Rank-256 Int8 SVD Drafter Head Exporter (ds41_dspark_svd256.bin)
# =============================================================================

def _streaming_svd_numpy(
    spath: str,
    base: int,
    b0: int,
    V: int,
    H: int,
    rank_svd: int,
    oversample: int,
    n_iters: int,
    seed: int,
    block_rows: int = 4096,
) -> Tuple[bytes, bytes, bytes, List[float]]:
    """Streaming Halko-Martinsson-Tropp Randomized SVD in < 512 MiB peak RAM."""
    if np is None:
        raise RuntimeError("NumPy is required for streaming Randomized SVD")
    K = min(rank_svd + oversample, V, H)
    R = min(rank_svd, K)
    rng = np.random.default_rng(seed)
    Omega = rng.standard_normal((H, K), dtype=np.float32)

    def matmul_W(rhs: "np.ndarray") -> "np.ndarray":
        out = np.empty((V, rhs.shape[1]), dtype=np.float32)
        with open(spath, "rb") as f:
            f.seek(base + b0)
            r = 0
            while r < V:
                cur = min(block_rows, V - r)
                raw = _read_exact(f, cur * H * 2, f"svd_W[{r}:{r + cur}]")
                w_blk = _bf16_bytes_to_f32_numpy(raw, cur, H)
                out[r : r + cur] = w_blk @ rhs
                r += cur
        return out

    def matmul_Wt(rhs: "np.ndarray") -> "np.ndarray":
        out = np.zeros((H, rhs.shape[1]), dtype=np.float32)
        with open(spath, "rb") as f:
            f.seek(base + b0)
            r = 0
            while r < V:
                cur = min(block_rows, V - r)
                raw = _read_exact(f, cur * H * 2, f"svd_Wt[{r}:{r + cur}]")
                w_blk = _bf16_bytes_to_f32_numpy(raw, cur, H)
                out += w_blk.T @ rhs[r : r + cur]
                r += cur
        return out

    Y = matmul_W(Omega)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    del Y, Omega

    for _ in range(n_iters):
        Z = matmul_Wt(Q)
        Y = matmul_W(Z)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        del Y, Z

    # B [K, H] = Q^T @ W = (W^T @ Q)^T
    B = matmul_Wt(Q).T
    U_b, S, Vt = np.linalg.svd(B, full_matrices=False)
    del B

    Vt_f16 = np.ascontiguousarray(Vt[:R, :].astype("<f2"))
    Ub_r = np.ascontiguousarray(U_b[:, :R].astype(np.float32))
    S_r = S[:R].astype(np.float32)

    # Quantize U_scaled = (Q @ Ub_r) * S_r in blocks matching pack/build_svd_head.cu:91-111
    U_q = np.empty((V, R), dtype=np.int8)
    U_sc = np.empty((V,), dtype="<f4")
    r = 0
    while r < V:
        cur = min(block_rows, V - r)
        u_blk = (Q[r : r + cur] @ Ub_r) * S_r[None, :]
        amax = np.max(np.abs(u_blk), axis=1)
        sc = np.maximum(amax, np.float32(1e-7)) / np.float32(127.0)
        U_sc[r : r + cur] = sc
        q_blk = np.clip(np.rint(u_blk / sc[:, None]), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
        U_q[r : r + cur] = q_blk
        r += cur

    s_summary = [float(S_r[0]), float(S_r[min(63, R - 1)]), float(S_r[R - 1])]
    return Vt_f16.tobytes(), U_q.tobytes(), U_sc.tobytes(), s_summary


def _small_svd_py(
    spath: str,
    base: int,
    b0: int,
    V: int,
    H: int,
    rank_svd: int,
) -> Tuple[bytes, bytes, bytes, List[float]]:
    """Pure-Python tiny-matrix fallback (V*H <= 262144) for dependency-free Mac unit tests."""
    if V * H > 262144:
        raise RuntimeError(
            "NumPy is required to compute full-size Rank-256 SVD on real 1214 head.weight "
            "(install numpy or run inside a Python venv with numpy installed)."
        )
    R = min(rank_svd, V, H)
    with open(spath, "rb") as f:
        f.seek(base + b0)
        raw = _read_exact(f, V * H * 2, "small_svd_W")

    W: List[List[float]] = []
    for v in range(V):
        row = []
        off = v * H * 2
        for j in range(H):
            b16 = struct.unpack_from("<H", raw, off + j * 2)[0]
            row.append(struct.unpack("<f", struct.pack("<I", b16 << 16))[0])
        W.append(row)

    # Power-iteration deflation for small test matrices
    W_rem = [row[:] for row in W]
    Vt_rows: List[List[float]] = []
    U_cols: List[List[float]] = []
    S_vals: List[float] = []

    for k in range(R):
        vec = [math.sin((k + 1) * (j + 1) * 0.713) for j in range(H)]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vec = [x / norm for x in vec]
        for _ in range(12):
            u = [sum(W_rem[v][j] * vec[j] for j in range(H)) for v in range(V)]
            un = math.sqrt(sum(x * x for x in u))
            if un < 1e-12:
                break
            u = [x / un for x in u]
            vec = [sum(W_rem[v][j] * u[v] for v in range(V)) for j in range(H)]
            vn = math.sqrt(sum(x * x for x in vec))
            if vn < 1e-12:
                break
            vec = [x / vn for x in vec]
        u = [sum(W_rem[v][j] * vec[j] for j in range(H)) for v in range(V)]
        sigma = math.sqrt(sum(x * x for x in u))
        if sigma > 1e-12:
            u_unit = [x / sigma for x in u]
            for v in range(V):
                uv = u[v]
                row = W_rem[v]
                for j in range(H):
                    row[j] -= uv * vec[j]
            U_cols.append(u)  # already scaled by sigma!
            Vt_rows.append(vec)
            S_vals.append(sigma)
        else:
            U_cols.append([0.0] * V)
            Vt_rows.append([0.0] * H)
            S_vals.append(0.0)

    vt_out = bytearray()
    for row in Vt_rows:
        for val in row:
            vt_out.extend(struct.pack("<e", val))

    uq_out = bytearray(V * R)
    usc_out = bytearray(V * 4)
    for v in range(V):
        vals = [U_cols[k][v] for k in range(R)]
        amax = max((abs(x) for x in vals), default=0.0)
        sc = _f32_round_py(max(amax, 1e-7) / 127.0)
        struct.pack_into("<f", usc_out, v * 4, sc)
        for k, val in enumerate(vals):
            q = int(round(val / sc))
            q = max(-127, min(127, q))
            uq_out[v * R + k] = q & 0xFF

    s_summary = [S_vals[0], S_vals[min(63, R - 1)], S_vals[R - 1]] if S_vals else [0.0, 0.0, 0.0]
    return bytes(vt_out), bytes(uq_out), bytes(usc_out), s_summary


def export_dspark_svd256(
    model_dir: str,
    out_dir: str,
    world_size: int = 4,
    rank_svd: int = 256,
    oversample: int = 32,
    n_iters: int = 2,
    tensor_name: str = "head.weight",
    seed: int = 20261214,
    verbose: bool = True,
) -> Dict[str, object]:
    """Export Rank-R Int8 SVD drafter LM head (`ds41_dspark_svd256.bin`) matching ds41_drafter_svd_head.cu."""
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    wm = _load_weight_map(model_dir)
    mtp_tensors = sorted(k for k in wm if k.startswith("mtp.")) if wm is not None else []
    spath, base, meta = _resolve_tensor_location(model_dir, tensor_name, wm)

    if meta["dtype"] != "BF16":
        raise ValueError(f"Expected BF16 for '{tensor_name}', got {meta['dtype']}")
    shape = [int(d) for d in meta["shape"]]
    if len(shape) != 2:
        raise ValueError(f"Expected 2D tensor for '{tensor_name}', got {shape}")
    V, H = shape
    R = min(rank_svd, V, H)
    b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    if (b1 - b0) != V * H * 2:
        raise ValueError(f"Unexpected byte length for '{tensor_name}': {b1 - b0} != {V * H * 2}")

    if _HAS_NUMPY and np is not None:
        vt_bytes, uq_bytes, usc_bytes, s_summary = _streaming_svd_numpy(
            spath, base, b0, V, H, R, oversample, n_iters, seed
        )
    else:
        vt_bytes, uq_bytes, usc_bytes, s_summary = _small_svd_py(spath, base, b0, V, H, R)

    assert len(vt_bytes) == R * H * 2
    assert len(uq_bytes) == V * R
    assert len(usc_bytes) == V * 4

    vt_off = align_up(SVD256_HDR_SIZE, TENSOR_ALIGN)
    uq_off = align_up(vt_off + len(vt_bytes), TENSOR_ALIGN)
    usc_off = align_up(uq_off + len(uq_bytes), TENSOR_ALIGN)
    total_bytes = align_up(usc_off + len(usc_bytes), PACK_ALIGN)

    payload_hasher = hashlib.sha256()
    payload_hasher.update(vt_bytes)
    payload_hasher.update(uq_bytes)
    payload_hasher.update(usc_bytes)
    payload_sha = payload_hasher.digest()

    hdr_bin = struct.pack(
        SVD256_HDR_FMT,
        SVD256_MAGIC,
        SVD256_VERSION,
        V,
        H,
        R,
        world_size,
        vt_off,
        uq_off,
        usc_off,
        total_bytes,
        payload_sha,
        b"\x00" * 36,
    )

    fname = f"ds41_dspark_svd{R}.bin" if R != 256 else "ds41_dspark_svd256.bin"
    out_path = os.path.join(out_dir, fname)
    with open(out_path, "wb") as fout:
        fout.write(hdr_bin)
        for target_off, blob in ((vt_off, vt_bytes), (uq_off, uq_bytes), (usc_off, usc_bytes)):
            pad = target_off - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            fout.write(blob)
        end_pad = total_bytes - fout.tell()
        if end_pad > 0:
            fout.write(b"\x00" * end_pad)

    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[SVD-{R}] Exported {fname} ({total_bytes / 1e6:.2f} MB, S[0]={s_summary[0]:.2f}, "
            f"S[-1]={s_summary[2]:.2f}) in {elapsed:.1f}s | peak_rss={_peak_rss_mib():.1f} MiB",
            file=sys.stderr,
        )

    manifest = {
        "format": "ds41-dspark-svd-v1",
        "filename": fname,
        "source_tensor": tensor_name,
        "source_shard": os.path.basename(spath),
        "vocab_size": V,
        "hidden_size": H,
        "rank_svd": R,
        "world_size": world_size,
        "vt_offset": vt_off,
        "uq_offset": uq_off,
        "uscale_offset": usc_off,
        "total_bytes": total_bytes,
        "payload_sha256": payload_sha.hex(),
        "singular_values_summary": {
            "s0": round(s_summary[0], 4),
            "s63": round(s_summary[1], 4),
            "s_last": round(s_summary[2], 4),
        },
        "mtp_tensors_detected": len(mtp_tensors),
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }
    manifest_path = os.path.join(out_dir, "svd256_manifest.json")
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = manifest_path
    return manifest


# =============================================================================
# 3. Exact Engram Shard Splitter, one to four ranks (--split-engram)
# =============================================================================

def _pack_engram_pages_4k(
    w_chunk: bytes,
    s_chunk: bytes,
    n_rows: int,
    dim: int,
    scale_cols: int,
) -> bytes:
    """Interleave FP8 weights + UE8M0 scales into 4 KiB NVMe pages matching ds41_engram_hot_cache.hpp.

    For 1214 (`dim=256, scale_cols=8`):
      row_bytes = 264 B, rows_per_page = 15, payload = 3960 B, zero_pad = 136 B per 4096 B page.
    """
    row_bytes = dim + scale_cols
    rows_per_page = ENGRAM_PAGE_BYTES // row_bytes
    if rows_per_page <= 0:
        raise ValueError(f"Engram row_bytes={row_bytes} exceeds 4 KiB page")
    n_pages = (n_rows + rows_per_page - 1) // rows_per_page
    if n_pages == 0:
        return b""

    if _HAS_NUMPY and np is not None:
        w_arr = np.frombuffer(w_chunk, dtype=np.uint8).reshape(n_rows, dim)
        s_arr = np.frombuffer(s_chunk, dtype=np.uint8).reshape(n_rows, scale_cols)
        pages = np.zeros((n_pages, ENGRAM_PAGE_BYTES), dtype=np.uint8)
        full_pages = n_rows // rows_per_page
        payload_b = rows_per_page * row_bytes
        if full_pages:
            full_rows = full_pages * rows_per_page
            # Split only the contiguous inner axis (payload_b = rows_per_page * row_bytes) -> guaranteed zero-copy view!
            pages_3d = pages[:full_pages, :payload_b].reshape(full_pages, rows_per_page, row_bytes)
            pages_3d[:, :, :dim] = w_arr[:full_rows].reshape(full_pages, rows_per_page, dim)
            pages_3d[:, :, dim:] = s_arr[:full_rows].reshape(full_pages, rows_per_page, scale_cols)
        rem = n_rows - full_pages * rows_per_page
        if rem:
            tail_view = pages[full_pages, : rem * row_bytes].reshape(rem, row_bytes)
            tail_view[:, :dim] = w_arr[full_pages * rows_per_page :]
            tail_view[:, dim:] = s_arr[full_pages * rows_per_page :]
        return pages.tobytes()

    # Pure-Python exact fallback
    out = bytearray(n_pages * ENGRAM_PAGE_BYTES)
    w_mv = memoryview(w_chunk)
    s_mv = memoryview(s_chunk)
    for r in range(n_rows):
        p_idx = r // rows_per_page
        in_p = (r % rows_per_page) * row_bytes
        dst = p_idx * ENGRAM_PAGE_BYTES + in_p
        out[dst : dst + dim] = w_mv[r * dim : (r + 1) * dim]
        out[dst + dim : dst + row_bytes] = s_mv[r * scale_cols : (r + 1) * scale_cols]
    return bytes(out)


def unpack_engram_row_from_packed4k(
    path: str, local_row: int, dim: int = 256, scale_cols: int = 8
) -> Tuple[bytes, bytes]:
    """Read one exact (weight, scale) row from a packed 4 KiB engram_L{L}_rank{r}.bin file."""
    row_bytes = dim + scale_cols
    rows_per_page = ENGRAM_PAGE_BYTES // row_bytes
    page_off = (local_row // rows_per_page) * ENGRAM_PAGE_BYTES
    in_page = (local_row % rows_per_page) * row_bytes
    with open(path, "rb") as f:
        f.seek(page_off + in_page)
        row = _read_exact(f, row_bytes, f"{path}:row={local_row}")
    return row[:dim], row[dim:]


def split_engram_shards(
    model_dir: str,
    out_dir: str,
    world_size: int = 4,
    engram_layers: Sequence[int] = (1, 14),
    chunk_mib: int = 64,
    verbose: bool = True,
) -> Dict[str, object]:
    """Stream external Engram shards in 64 MiB chunks -> exact rank-sliced (one to four ranks) 4 KiB packed binaries."""
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    wm = _load_weight_map(model_dir)

    layers_meta: Dict[str, object] = {}
    digest_h = hashlib.sha256()
    row_bytes_ref = 0
    rows_per_page_ref = 0
    dim_ref = 0
    scale_cols_ref = 0

    for lid in engram_layers:
        w_name = f"layers.{lid}.engram.embed.weight"
        s_name = f"layers.{lid}.engram.embed.scale"
        fallback = DEFAULT_ENGRAM_SHARDS.get(lid)
        w_path, w_hdr_base, w_meta = _resolve_tensor_location(model_dir, w_name, wm, fallback_shard=fallback)
        s_path, s_hdr_base, s_meta = _resolve_tensor_location(model_dir, s_name, wm, fallback_shard=fallback)

        if w_meta["dtype"] != "F8_E4M3" or s_meta["dtype"] != "F8_E8M0":
            raise ValueError(
                f"Unexpected Engram dtypes for layer {lid}: weight={w_meta['dtype']}, scale={s_meta['dtype']}"
            )
        w_shape = [int(d) for d in w_meta["shape"]]
        s_shape = [int(d) for d in s_meta["shape"]]
        if len(w_shape) != 2 or len(s_shape) != 2 or w_shape[0] != s_shape[0]:
            raise ValueError(f"Mismatched Engram shapes for layer {lid}: weight={w_shape}, scale={s_shape}")
        num_rows, dim = w_shape
        scale_cols = s_shape[1]
        if dim % scale_cols != 0:
            raise ValueError(f"Engram dim {dim} not divisible by scale_cols {scale_cols}")

        w_b0, w_b1 = int(w_meta["data_offsets"][0]), int(w_meta["data_offsets"][1])
        s_b0, s_b1 = int(s_meta["data_offsets"][0]), int(s_meta["data_offsets"][1])
        if (w_b1 - w_b0) != num_rows * dim or (s_b1 - s_b0) != num_rows * scale_cols:
            raise ValueError(f"Engram byte size mismatch for layer {lid}")

        row_bytes = dim + scale_cols
        rows_per_page = ENGRAM_PAGE_BYTES // row_bytes
        row_bytes_ref, rows_per_page_ref, dim_ref, scale_cols_ref = row_bytes, rows_per_page, dim, scale_cols

        # Ceil division guarantees exact `start_row = rank * part_rows` covers ALL num_rows
        # even when num_rows % world_size != 0 (e.g. L14 = 384,016,682 -> part_rows = 96,004,171)!
        part_rows = (num_rows + world_size - 1) // world_size

        # Align chunk size to exact multiple of rows_per_page (~64 MiB of weights)
        target_rows = max(rows_per_page, (chunk_mib * 1024 * 1024) // dim)
        chunk_rows = (target_rows // rows_per_page) * rows_per_page

        ranks_out: List[Dict[str, object]] = []
        with open(w_path, "rb") as fw, open(s_path, "rb") as fs:
            for rank in range(world_size):
                start_row = min(rank * part_rows, num_rows)
                end_row = min((rank + 1) * part_rows, num_rows)
                local_rows = end_row - start_row
                num_pages = (local_rows + rows_per_page - 1) // rows_per_page
                file_bytes = num_pages * ENGRAM_PAGE_BYTES

                fname = f"engram_L{lid}_rank{rank}.bin"
                out_path = os.path.join(out_dir, fname)
                h_file = hashlib.sha256()

                fw.seek(w_hdr_base + w_b0 + start_row * dim)
                fs.seek(s_hdr_base + s_b0 + start_row * scale_cols)

                with open(out_path, "wb") as fout:
                    done = 0
                    while done < local_rows:
                        cur = min(chunk_rows, local_rows - done)
                        w_chunk = _read_exact(fw, cur * dim, f"{w_name}[r={rank},row={done}]")
                        s_chunk = _read_exact(fs, cur * scale_cols, f"{s_name}[r={rank},row={done}]")
                        packed = _pack_engram_pages_4k(w_chunk, s_chunk, cur, dim, scale_cols)
                        fout.write(packed)
                        h_file.update(packed)
                        done += cur

                    written_bytes = fout.tell()
                    if written_bytes != file_bytes:
                        raise IOError(
                            f"Engram shard {fname} byte length mismatch: wrote {written_bytes}, expected {file_bytes}"
                        )

                sha_hex = h_file.hexdigest()
                digest_h.update(f"L{lid}:r{rank}:{sha_hex}".encode("ascii"))
                ranks_out.append({
                    "rank": rank,
                    "filename": fname,
                    "start_row": start_row,
                    "end_row": end_row,
                    "local_rows": local_rows,
                    "num_pages": num_pages,
                    "file_bytes": file_bytes,
                    "sha256": sha_hex,
                })
                if verbose:
                    print(
                        f"[ENGRAM] L{lid} rank {rank}/{world_size} -> {fname}: "
                        f"rows=[{start_row}..{end_row}) ({local_rows} rows, {num_pages} 4KiB pages, "
                        f"{file_bytes / (1024.0 ** 3):.3f} GiB) | peak_rss={_peak_rss_mib():.1f} MiB",
                        file=sys.stderr,
                    )

        layers_meta[str(lid)] = {
            "layer_id": lid,
            "weight_tensor": w_name,
            "scale_tensor": s_name,
            "source_shard": os.path.basename(w_path),
            "total_rows": num_rows,
            "part_rows": part_rows,
            "dim": dim,
            "scale_cols": scale_cols,
            "row_bytes": row_bytes,
            "rows_per_page": rows_per_page,
            "ranks": ranks_out,
        }

    manifest = {
        "format": "ds41-engram-packed4k-v1",
        "world_size": world_size,
        "page_bytes": ENGRAM_PAGE_BYTES,
        "fp8_bytes": dim_ref,
        "scale_bytes": scale_cols_ref,
        "row_bytes": row_bytes_ref,
        "rows_per_page": rows_per_page_ref,
        "page_pad_bytes": ENGRAM_PAGE_BYTES - rows_per_page_ref * row_bytes_ref,
        "layers": layers_meta,
        "engram_digest_u64": f"0x{digest_h.hexdigest()[:16]}",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }
    manifest_path = os.path.join(out_dir, "engram_manifest.json")
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = manifest_path
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Export Per-Row INT8 LM-head, Rank-256 SVD drafter head, and packed Engram shards (one to four ranks)"
    )
    ap.add_argument("--model-dir", required=True, help="Directory containing DeepSeek-V4.1-Flash-1214 safetensors")
    ap.add_argument("--out-dir", required=True, help="Output directory for exported tables and JSON manifests")
    ap.add_argument("--world-size", type=int, default=4, help="TP world size: 1, 2, 3, or 4 (default: 4)")
    ap.add_argument("--cert-worlds", default="", help="Comma-separated TP world sizes for --cert-int8 (e.g. 4,3,2; default: --world-size)")
    ap.add_argument("--cert-int8", action="store_true", help="Export ds41_cert_int8_head_rank{0..W-1}.bin")
    ap.add_argument("--svd", action="store_true", help="Export ds41_dspark_svd256.bin")
    ap.add_argument("--split-engram", action="store_true", help="Split L1 & L14 Engram shards into 4 KiB packed TP files")
    ap.add_argument("--all", action="store_true", help="Run --cert-int8, --svd, and --split-engram")
    ap.add_argument("--svd-rank", type=int, default=256, help="SVD rank R (default: 256)")
    ap.add_argument("--svd-oversample", type=int, default=32, help="HMT oversampling p (default: 32)")
    ap.add_argument("--svd-iters", type=int, default=2, help="HMT subspace iterations q (default: 2)")
    ap.add_argument("--svd-tensor", default="head.weight", help="Source BF16 tensor for SVD drafter head")
    ap.add_argument("--engram-layers", default="1,14", help="Comma-separated Engram layer IDs (default: 1,14)")
    ap.add_argument("--chunk-mib", type=int, default=64, help="Engram streaming chunk size in MiB (default: 64)")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress logs on stderr")
    args = ap.parse_args()

    do_cert = args.cert_int8 or args.all or bool(args.cert_worlds)
    do_svd = args.svd or args.all
    do_engram = args.split_engram or args.all
    if not (do_cert or do_svd or do_engram):
        # Default when no task flag is given: export certified INT8 head + SVD256 drafter head
        do_cert = True
        do_svd = True

    results: Dict[str, object] = {}
    if do_cert:
        if args.cert_worlds:
            cert_worlds = [int(x) for x in args.cert_worlds.split(",") if x.strip()]
            for w in cert_worlds:
                if w not in (1, 2, 3, 4):
                    ap.error(f"Unsupported world size in --cert-worlds: {w} (expected 1, 2, 3, or 4)")
            if len(cert_worlds) == 1:
                results["cert_int8"] = export_cert_int8_heads(
                    model_dir=args.model_dir,
                    out_dir=args.out_dir,
                    world_size=cert_worlds[0],
                    verbose=not args.quiet,
                )
            else:
                results["cert_int8"] = {
                    f"tp{w}": export_cert_int8_heads(
                        model_dir=args.model_dir,
                        out_dir=os.path.join(args.out_dir, f"tp{w}"),
                        world_size=w,
                        verbose=not args.quiet,
                    )
                    for w in cert_worlds
                }
        else:
            results["cert_int8"] = export_cert_int8_heads(
                model_dir=args.model_dir,
                out_dir=args.out_dir,
                world_size=args.world_size,
                verbose=not args.quiet,
            )
    if do_svd:
        results["svd256"] = export_dspark_svd256(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            world_size=args.world_size,
            rank_svd=args.svd_rank,
            oversample=args.svd_oversample,
            n_iters=args.svd_iters,
            tensor_name=args.svd_tensor,
            verbose=not args.quiet,
        )
    if do_engram:
        elayers = [int(x) for x in args.engram_layers.split(",") if x.strip()]
        results["engram"] = split_engram_shards(
            model_dir=args.model_dir,
            out_dir=args.out_dir,
            world_size=args.world_size,
            engram_layers=elayers,
            chunk_mib=args.chunk_mib,
            verbose=not args.quiet,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
