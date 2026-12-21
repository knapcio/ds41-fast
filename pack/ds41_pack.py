"""1214 weight_map-aware O_DIRECT rank{r}.ds41 packer with exact hybrid 1-bit/2-bit UE8M0 scale coding.

Handles DeepSeek-V4.1-Flash-1214's co-sharded ViT layout (vision.blocks.0..31 living in
shards #03..#34 alongside layers.0..31) strictly via model.safetensors.index.json weight_map,
stores per-tensor SHA-256 checksums for bit-exact round-trip verification, and supports
constant-RAM streaming writes via StreamingPackWriter.
"""

import hashlib
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - pure-Python fallback tested explicitly
    np = None
    _HAS_NUMPY = False

PACK_MAGIC = b"DS41PACK"
PACK_VERSION = 1
PACK_ALIGN = 65536
TENSOR_ALIGN = 256

PACK_FLAG_SCALE_CODES_HYBRID = 1 << 0
PACK_FLAG_COSHARDED_VIT_1214 = 1 << 1
PACK_FLAG_ENGRAM_EXTERNAL    = 1 << 2
PACK_FLAG_DSPARK_BUNDLED     = 1 << 3

HEADER_FMT = "<8sIIIIQQQQ32s24s"
ENTRY_FMT = "<128sIIII4QQQQ32s"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
ENTRY_SIZE = struct.calcsize(ENTRY_FMT)
assert HEADER_SIZE == 112
assert ENTRY_SIZE == 232

DTYPE_MAP = {
    "F32": 0, "BF16": 1, "F8_E4M3": 2, "F8_E8M0": 3, "I8": 4, "SCALE_HYB": 5,
}


VOCAB_SHARD_BLOCK = 32  # kScaleBlock in include/ds41_tp_layout.hpp


def tp_shard_range(total: int, rank: int, world: int, block: int = 0) -> Tuple[int, int]:
    """Half-open [begin, end) of `total` owned by `rank`.

    Splits evenly when `world` divides `total` (every TP4 tensor). Otherwise `block` must be set and
    the split follows split_blocks() in include/ds41_tp_layout.hpp: whole blocks, spare blocks to the
    lowest ranks, a short tail to the last rank. TP3 vocabulary: 43104 / 43104 / 43072 rows.
    """
    if world <= 0 or not (0 <= rank < world):
        raise ValueError(f"Invalid TP rank {rank} for world_size={world}")
    if total % world == 0:
        per = total // world
        return rank * per, (rank + 1) * per
    if block <= 0:
        raise ValueError(f"{total} not divisible by world_size={world}")
    base, spare = divmod(total // block, world)
    if base == 0:
        raise ValueError(f"{total} has fewer than {world} blocks of {block}")
    begin = (rank * base + min(rank, spare)) * block
    end = total if rank == world - 1 else begin + (base + (1 if rank < spare else 0)) * block
    return begin, end


def classify_section(name: str) -> int:
    if name.startswith("embed.") or name.startswith("head.") or name == "norm.weight":
        return 0  # SEC_EMBED_HEAD
    if ".ffn.experts." in name:
        return 3  # SEC_MOE_EXPERTS
    if ".ffn.shared_experts." in name:
        return 2  # SEC_SHARED_FFN
    if name.startswith("mtp."):
        return 5  # SEC_DSPARK_MTP
    if name.startswith("vision.") or name.startswith("aligner.") or name in ("image_start", "image_newline", "image_end"):
        return 6  # SEC_VISION_VIT
    if ".engram." in name:
        return 7  # SEC_ENGRAM_PROJ
    if ".hc_" in name or "_norm." in name or ".attn_sink" in name or ".ffn.gate." in name:
        return 4  # SEC_MHC_NORMS
    return 1      # SEC_DENSE_ATTN


def encode_scales_hybrid_py(raw: bytes, rows: int, cols: int) -> Tuple[bytes, int, int, int]:
    """Pure-Python reference: exact lossless hybrid 1-bit/2-bit/raw UE8M0 row scale encoder."""
    if len(raw) != rows * cols:
        raise ValueError(f"Expected {rows * cols} scale bytes for shape [{rows}, {cols}], got {len(raw)}")
    if rows == 0 or cols == 0:
        return b"", 0, 0, 0

    bit1_bytes = (cols + 7) // 8
    bit2_bytes = (cols + 3) // 4
    out = bytearray()
    c1 = 0
    c2 = 0
    raw_cnt = 0
    for r in range(rows):
        row = raw[r * cols : (r + 1) * cols]
        mn = min(row)
        mx = max(row)
        span = mx - mn
        if span <= 1:
            out.append(1)
            out.append(mn)
            bits = bytearray(bit1_bytes)
            for c, val in enumerate(row):
                if val != mn:
                    bits[c >> 3] |= 1 << (c & 7)
            out.extend(bits)
            c1 += 1
        elif span <= 3:
            out.append(2)
            out.append(mn)
            bits = bytearray(bit2_bytes)
            for c, val in enumerate(row):
                delta = val - mn
                bits[c >> 2] |= delta << ((c & 3) * 2)
            out.extend(bits)
            c2 += 1
        else:
            out.append(0)
            out.extend(row)
            raw_cnt += 1
    return bytes(out), c1, c2, raw_cnt


def _pack_1bit_rows_numpy(sub: "np.ndarray", mn_sub: "np.ndarray", bit1_bytes: int) -> "np.ndarray":
    n = sub.shape[0]
    enc = np.empty((n, 2 + bit1_bytes), dtype=np.uint8)
    enc[:, 0] = 1
    enc[:, 1] = mn_sub
    diff_bits = (sub != mn_sub[:, None]).astype(np.uint8)
    enc[:, 2:] = np.packbits(diff_bits, axis=1, bitorder="little")
    return enc


def _pack_2bit_rows_numpy(sub: "np.ndarray", mn_sub: "np.ndarray", cols: int, bit2_bytes: int) -> "np.ndarray":
    n = sub.shape[0]
    enc = np.empty((n, 2 + bit2_bytes), dtype=np.uint8)
    enc[:, 0] = 2
    enc[:, 1] = mn_sub
    delta = (sub - mn_sub[:, None]).astype(np.uint8)
    padded_cols = bit2_bytes * 4
    if padded_cols != cols:
        dpad = np.zeros((n, padded_cols), dtype=np.uint8)
        dpad[:, :cols] = delta
    else:
        dpad = delta
    d4 = dpad.reshape(n, bit2_bytes, 4)
    enc[:, 2:] = (
        d4[:, :, 0]
        | (d4[:, :, 1] << np.uint8(2))
        | (d4[:, :, 2] << np.uint8(4))
        | (d4[:, :, 3] << np.uint8(6))
    )
    return enc


def _pack_raw_rows_numpy(sub: "np.ndarray", cols: int) -> "np.ndarray":
    n = sub.shape[0]
    enc = np.empty((n, 1 + cols), dtype=np.uint8)
    enc[:, 0] = 0
    enc[:, 1:] = sub
    return enc


def encode_scales_hybrid_numpy(raw: bytes, rows: int, cols: int) -> Tuple[bytes, int, int, int]:
    """Vectorized NumPy hybrid 1-bit/2-bit/raw UE8M0 row scale encoder (bit-exact to Python ref)."""
    if np is None:
        raise RuntimeError("NumPy is not installed")
    if len(raw) != rows * cols:
        raise ValueError(f"Expected {rows * cols} scale bytes for shape [{rows}, {cols}], got {len(raw)}")
    if rows == 0 or cols == 0:
        return b"", 0, 0, 0

    bit1_bytes = (cols + 7) // 8
    bit2_bytes = (cols + 3) // 4
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols)
    mn = arr.min(axis=1)
    mx = arr.max(axis=1)
    span = mx.astype(np.int16) - mn.astype(np.int16)

    m1 = span <= 1
    m2 = (span > 1) & (span <= 3)
    m0 = span > 3

    c1 = int(np.count_nonzero(m1))
    c2 = int(np.count_nonzero(m2))
    raw_cnt = rows - c1 - c2

    # Fast homogeneous paths (zero scatter overhead)
    if c1 == rows:
        return _pack_1bit_rows_numpy(arr, mn, bit1_bytes).tobytes(), c1, 0, 0
    if c2 == rows:
        return _pack_2bit_rows_numpy(arr, mn, cols, bit2_bytes).tobytes(), 0, c2, 0
    if raw_cnt == rows:
        return _pack_raw_rows_numpy(arr, cols).tobytes(), 0, 0, raw_cnt

    w1 = 2 + bit1_bytes
    w2 = 2 + bit2_bytes
    w0 = 1 + cols
    row_lens = np.where(m1, w1, np.where(m2, w2, w0)).astype(np.int64)
    offsets = np.empty(rows, dtype=np.int64)
    offsets[0] = 0
    if rows > 1:
        np.cumsum(row_lens[:-1], out=offsets[1:])
    total_bytes = int(offsets[-1] + row_lens[-1])
    out = np.empty(total_bytes, dtype=np.uint8)

    if c1:
        enc1 = _pack_1bit_rows_numpy(arr[m1], mn[m1], bit1_bytes)
        pos1 = offsets[m1, None] + np.arange(w1, dtype=np.int64)[None, :]
        out[pos1] = enc1
    if c2:
        enc2 = _pack_2bit_rows_numpy(arr[m2], mn[m2], cols, bit2_bytes)
        pos2 = offsets[m2, None] + np.arange(w2, dtype=np.int64)[None, :]
        out[pos2] = enc2
    if raw_cnt:
        enc0 = _pack_raw_rows_numpy(arr[m0], cols)
        pos0 = offsets[m0, None] + np.arange(w0, dtype=np.int64)[None, :]
        out[pos0] = enc0

    return out.tobytes(), c1, c2, raw_cnt


def encode_scales_hybrid(raw: bytes, rows: int, cols: int) -> Tuple[bytes, int, int, int]:
    """Exact lossless hybrid 1-bit/2-bit/raw UE8M0 row scale encoder."""
    if _HAS_NUMPY:
        return encode_scales_hybrid_numpy(raw, rows, cols)
    return encode_scales_hybrid_py(raw, rows, cols)


def decode_scales_hybrid(encoded: bytes, rows: int, cols: int) -> bytes:
    if rows == 0 or cols == 0:
        if len(encoded) != 0:
            raise ValueError(f"Expected 0 encoded bytes for empty [{rows}, {cols}], got {len(encoded)}")
        return b""
    bit1_bytes = (cols + 7) // 8
    bit2_bytes = (cols + 3) // 4
    out = bytearray(rows * cols)
    off = 0
    for r in range(rows):
        mode = encoded[off]
        off += 1
        dst = r * cols
        if mode == 1:
            base = encoded[off]
            off += 1
            bits = encoded[off : off + bit1_bytes]
            off += bit1_bytes
            for c in range(cols):
                out[dst + c] = base + ((bits[c >> 3] >> (c & 7)) & 1)
        elif mode == 2:
            base = encoded[off]
            off += 1
            bits = encoded[off : off + bit2_bytes]
            off += bit2_bytes
            for c in range(cols):
                out[dst + c] = base + ((bits[c >> 2] >> ((c & 3) * 2)) & 3)
        elif mode == 0:
            out[dst : dst + cols] = encoded[off : off + cols]
            off += cols
        else:
            raise ValueError(f"Bad scale row mode {mode}")
    return bytes(out)


def detect_1214_cosharded_vit(weight_map: Dict[str, str]) -> bool:
    """Detect whether vision.blocks.0 is co-sharded alongside layers.0 (1214 layout)."""
    v0 = weight_map.get("vision.blocks.0.norm1.weight")
    l0 = weight_map.get("layers.0.attn_norm.weight")
    return v0 is not None and l0 is not None and v0 == l0


def align_up(v: int, a: int = PACK_ALIGN) -> int:
    return (v + a - 1) // a * a


def _build_flags(use_scale_hybrid: bool, cosharded_vit: bool) -> int:
    flags = PACK_FLAG_ENGRAM_EXTERNAL | PACK_FLAG_DSPARK_BUNDLED
    if use_scale_hybrid:
        flags |= PACK_FLAG_SCALE_CODES_HYBRID
    if cosharded_vit:
        flags |= PACK_FLAG_COSHARDED_VIT_1214
    return flags


def _pack_tensor_entry(
    name: str,
    stored_dtype: int,
    section: int,
    shape: Sequence[int],
    data_off: int,
    stored_len: int,
    logical_len: int,
    sha256_digest: bytes,
) -> bytes:
    name_b = name.encode("utf-8")
    if len(name_b) >= 128:
        raise ValueError(f"Tensor name too long ({len(name_b)} bytes): {name}")
    if len(shape) > 4:
        raise ValueError(f"Tensor ndim > 4 not supported for {name}: {shape}")
    if len(sha256_digest) != 32:
        raise ValueError(f"Expected 32-byte SHA-256 digest, got {len(sha256_digest)}")
    sh4 = list(shape) + [0] * (4 - len(shape))
    return struct.pack(
        ENTRY_FMT,
        name_b.ljust(128, b"\x00"),
        stored_dtype,
        section,
        len(shape),
        0,
        sh4[0],
        sh4[1],
        sh4[2],
        sh4[3],
        data_off,
        stored_len,
        logical_len,
        sha256_digest,
    )


class StreamingPackWriter:
    """Constant-RAM 64 KiB O_DIRECT aligned rank{r}.ds41 streaming writer.

    Pre-computes `data_offset = align_up(112 + expected_num_tensors * 232, 65536)`,
    seeks directly to `data_offset`, writes each 256B-aligned tensor payload straight
    to disk while hashing and hybrid-encoding 2D UE8M0 scales, and writes the 112-byte
    header + entry table at offset 0 on `finalize()`.
    """

    def __init__(
        self,
        out_path: str,
        rank: int,
        world_size: int,
        expected_num_tensors: int,
        checkpoint_sha256: bytes,
        use_scale_hybrid: bool = True,
        cosharded_vit: bool = True,
    ) -> None:
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        if expected_num_tensors < 0:
            raise ValueError(f"expected_num_tensors must be >= 0, got {expected_num_tensors}")
        if not isinstance(checkpoint_sha256, (bytes, bytearray)) or len(checkpoint_sha256) != 32:
            raise ValueError("checkpoint_sha256 must be 32 bytes")

        self.out_path = out_path
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.expected_num_tensors = int(expected_num_tensors)
        self.checkpoint_sha256 = bytes(checkpoint_sha256)
        self.use_scale_hybrid = bool(use_scale_hybrid)
        self.cosharded_vit = bool(cosharded_vit)
        self.flags = _build_flags(self.use_scale_hybrid, self.cosharded_vit)

        self.table_offset = HEADER_SIZE
        self.data_offset = align_up(HEADER_SIZE + self.expected_num_tensors * ENTRY_SIZE, PACK_ALIGN)

        self._entries_bin = bytearray()
        self._seen_names = set()
        self._num_tensors = 0
        self._cur = self.data_offset
        self.c1_total = 0
        self.c2_total = 0
        self.raw_rows_total = 0
        self._finalized = False
        self._closed = False
        self.table_sha256_hex: Optional[str] = None
        self._active_stream: Optional[Dict[str, object]] = None

        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._f = open(out_path, "wb")
        self._f.seek(self.data_offset)

    def _check_can_add(self, name: str, dtype_str: str, shape: Sequence[int]) -> None:
        if self._finalized or self._closed:
            raise RuntimeError("StreamingPackWriter is already finalized or closed")
        if self._active_stream is not None:
            raise RuntimeError("Finish active raw tensor stream via end_raw_tensor() first")
        if self._num_tensors >= self.expected_num_tensors:
            raise ValueError(
                f"Tensor count exceeds expected_num_tensors={self.expected_num_tensors} at '{name}'"
            )
        if name in self._seen_names:
            raise ValueError(f"Duplicate tensor name: {name}")
        if dtype_str not in DTYPE_MAP:
            raise ValueError(f"Unsupported dtype '{dtype_str}' for tensor '{name}'")
        if len(shape) > 4:
            raise ValueError(f"Tensor ndim > 4 not supported for '{name}': {shape}")

    def add_tensor(
        self,
        name: str,
        dtype_str: str,
        shape: Sequence[int],
        logical_bytes: bytes,
    ) -> None:
        """Hash, optionally hybrid-encode, 256B-align, and stream one tensor immediately to disk."""
        self._check_can_add(name, dtype_str, shape)
        sha = hashlib.sha256(logical_bytes).digest()
        stored = logical_bytes
        stored_dtype = DTYPE_MAP[dtype_str]
        if self.use_scale_hybrid and dtype_str == "F8_E8M0" and len(shape) == 2:
            stored, c1, c2, r_r = encode_scales_hybrid(logical_bytes, int(shape[0]), int(shape[1]))
            self.c1_total += c1
            self.c2_total += c2
            self.raw_rows_total += r_r
            stored_dtype = DTYPE_MAP["SCALE_HYB"]

        aligned_off = align_up(self._cur, TENSOR_ALIGN)
        pad = aligned_off - self._cur
        if pad > 0:
            self._f.write(b"\x00" * pad)
        if stored:
            self._f.write(stored)
        self._cur = aligned_off + len(stored)

        self._entries_bin.extend(
            _pack_tensor_entry(
                name=name,
                stored_dtype=stored_dtype,
                section=classify_section(name),
                shape=shape,
                data_off=aligned_off,
                stored_len=len(stored),
                logical_len=len(logical_bytes),
                sha256_digest=sha,
            )
        )
        self._seen_names.add(name)
        self._num_tensors += 1

    def begin_raw_tensor(
        self,
        name: str,
        dtype_str: str,
        shape: Sequence[int],
        logical_nbytes: int,
    ) -> None:
        """Start chunked streaming of a large raw (non-SCALE_HYB) tensor (e.g. 1.32 GB embed/head)."""
        self._check_can_add(name, dtype_str, shape)
        if self.use_scale_hybrid and dtype_str == "F8_E8M0" and len(shape) == 2:
            raise ValueError("Use add_tensor() for 2D F8_E8M0 tensors when use_scale_hybrid=True")
        if logical_nbytes < 0:
            raise ValueError(f"logical_nbytes must be >= 0, got {logical_nbytes}")

        aligned_off = align_up(self._cur, TENSOR_ALIGN)
        pad = aligned_off - self._cur
        if pad > 0:
            self._f.write(b"\x00" * pad)
        self._cur = aligned_off

        self._active_stream = {
            "name": name,
            "stored_dtype": DTYPE_MAP[dtype_str],
            "shape": list(shape),
            "aligned_off": aligned_off,
            "expected_nbytes": int(logical_nbytes),
            "written": 0,
            "hasher": hashlib.sha256(),
        }

    def write_raw_chunk(self, chunk: bytes) -> None:
        """Write one chunk of the active streamed raw tensor."""
        if self._active_stream is None:
            raise RuntimeError("No active raw tensor stream; call begin_raw_tensor() first")
        if not chunk:
            return
        self._f.write(chunk)
        self._active_stream["hasher"].update(chunk)  # type: ignore[union-attr]
        self._active_stream["written"] = int(self._active_stream["written"]) + len(chunk)  # type: ignore[arg-type]
        self._cur += len(chunk)

    def end_raw_tensor(self, precomputed_sha256: Optional[bytes] = None) -> None:
        """Finish active raw tensor stream and record its TensorEntry."""
        if self._active_stream is None:
            raise RuntimeError("No active raw tensor stream")
        st = self._active_stream
        self._active_stream = None
        written = int(st["written"])  # type: ignore[arg-type]
        expected = int(st["expected_nbytes"])  # type: ignore[arg-type]
        if written != expected:
            raise ValueError(
                f"Streamed tensor '{st['name']}' length mismatch: wrote {written} bytes, expected {expected}"
            )
        sha = precomputed_sha256 if precomputed_sha256 is not None else st["hasher"].digest()  # type: ignore[union-attr]
        name = str(st["name"])
        self._entries_bin.extend(
            _pack_tensor_entry(
                name=name,
                stored_dtype=int(st["stored_dtype"]),  # type: ignore[arg-type]
                section=classify_section(name),
                shape=st["shape"],  # type: ignore[arg-type]
                data_off=int(st["aligned_off"]),  # type: ignore[arg-type]
                stored_len=written,
                logical_len=written,
                sha256_digest=sha,
            )
        )
        self._seen_names.add(name)
        self._num_tensors += 1

    def finalize(self) -> Dict[str, int]:
        """Pad payload to 64 KiB, write header + entry table at offset 0, and close file."""
        if self._finalized:
            raise RuntimeError("StreamingPackWriter.finalize() already called")
        if self._closed:
            raise RuntimeError("StreamingPackWriter was closed before finalize()")
        if self._active_stream is not None:
            raise RuntimeError("Cannot finalize() while a raw tensor stream is still open")

        total_size = align_up(self._cur, PACK_ALIGN)
        end_pad = total_size - self._cur
        if end_pad > 0:
            self._f.write(b"\x00" * end_pad)

        header_bin = struct.pack(
            HEADER_FMT,
            PACK_MAGIC,
            PACK_VERSION,
            self.rank,
            self.world_size,
            self.flags,
            self._num_tensors,
            self.table_offset,
            self.data_offset,
            total_size,
            self.checkpoint_sha256,
            b"\x00" * 24,
        )

        # Deterministic cryptographic commitment to header + every TensorEntry (including per-tensor SHA-256)
        th = hashlib.sha256()
        th.update(header_bin)
        th.update(self._entries_bin)
        self.table_sha256_hex = th.hexdigest()

        self._f.seek(0)
        self._f.write(header_bin)
        self._f.write(self._entries_bin)
        hdr_pad = self.data_offset - (HEADER_SIZE + len(self._entries_bin))
        if hdr_pad > 0:
            # Write in <= 64 KiB chunks to keep memory tiny even if expected_num_tensors > num_tensors
            zero_blk = b"\x00" * min(hdr_pad, PACK_ALIGN)
            rem = hdr_pad
            while rem > 0:
                n = min(rem, len(zero_blk))
                self._f.write(zero_blk if n == len(zero_blk) else zero_blk[:n])
                rem -= n

        self._f.flush()
        self._f.close()
        self._finalized = True
        self._closed = True

        return {
            "num_tensors": self._num_tensors,
            "total_file_bytes": total_size,
            "coded_1bit_rows": self.c1_total,
            "coded_2bit_rows": self.c2_total,
            "raw_scale_rows": self.raw_rows_total,
        }

    def close(self) -> None:
        if not self._closed:
            self._f.close()
            self._closed = True

    def __enter__(self) -> "StreamingPackWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()
        else:
            self.close()


def write_pack_file(
    out_path: str,
    rank: int,
    world_size: int,
    tensors: List[Tuple[str, str, List[int], bytes]],
    checkpoint_sha256: bytes,
    use_scale_hybrid: bool = True,
    cosharded_vit: bool = True,
) -> Dict[str, int]:
    """Write a 64 KiB O_DIRECT aligned rank{r}.ds41 pack file with per-tensor SHA-256."""
    flags = _build_flags(use_scale_hybrid, cosharded_vit)

    prepared = []
    c1_total = 0
    c2_total = 0
    raw_rows_total = 0
    for name, dtype_str, shape, logical_bytes in tensors:
        sha = hashlib.sha256(logical_bytes).digest()
        stored = logical_bytes
        stored_dtype = DTYPE_MAP[dtype_str]
        if use_scale_hybrid and dtype_str == "F8_E8M0" and len(shape) == 2:
            stored, c1, c2, r_r = encode_scales_hybrid(logical_bytes, shape[0], shape[1])
            c1_total += c1
            c2_total += c2
            raw_rows_total += r_r
            stored_dtype = DTYPE_MAP["SCALE_HYB"]
        prepared.append((name, stored_dtype, classify_section(name), shape, stored, len(logical_bytes), sha))

    table_offset = HEADER_SIZE
    table_end = table_offset + len(prepared) * ENTRY_SIZE
    data_offset = align_up(table_end, PACK_ALIGN)

    cur = data_offset
    entries_bin = bytearray()
    payload_offsets = []
    for name, dt, sec, shape, stored, logical_len, sha in prepared:
        cur = align_up(cur, TENSOR_ALIGN)  # 256B GPU vector alignment inside 64 KiB O_DIRECT data region
        payload_offsets.append((cur, stored))
        entries_bin.extend(_pack_tensor_entry(name, dt, sec, shape, cur, len(stored), logical_len, sha))
        cur += len(stored)

    total_size = align_up(cur, PACK_ALIGN)
    header_bin = struct.pack(
        HEADER_FMT,
        PACK_MAGIC, PACK_VERSION, rank, world_size, flags,
        len(prepared), table_offset, data_offset, total_size,
        checkpoint_sha256, b"\x00" * 24,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header_bin)
        f.write(entries_bin)
        for off, blob in payload_offsets:
            pad = off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(blob)
        end_pad = total_size - f.tell()
        if end_pad > 0:
            f.write(b"\x00" * end_pad)

    return {
        "num_tensors": len(prepared),
        "total_file_bytes": total_size,
        "coded_1bit_rows": c1_total,
        "coded_2bit_rows": c2_total,
        "raw_scale_rows": raw_rows_total,
    }
