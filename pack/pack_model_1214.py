"""Full TP1..TP4 (one to four ranks) DeepSeek-V4.1-Flash-1214 Model Packer -> 64 KiB O_DIRECT rank{r}.ds41.

Features:
  - Constant-RAM (< 256 MiB peak, well under 2 GiB) streaming packer via StreamingPackWriter.
  - Resolves every tensor dynamically via model.safetensors.index.json weight_map
    (natively handles 1214's co-sharded ViT layout in shards #03..#34).
  - Supports `--all-ranks --out-dir DIR` to write `rank0.ds41 .. rank{W-1}.ds41` +
    `pack_manifest.json` in ONE single sequential read pass over shards #01..#46.
  - Applies exact TP column/row sharding for rank r in [0..world_size-1] (W in {1, 2, 3, 4}):
      * Routed experts w1/w3 (.weight & .scale): row-sharded [2304 -> 2304/W] (TP2: 1152)
      * Routed experts w2 (.weight & .scale):    col-sharded [1152 -> 1152/W] / scale [72 -> 72/W] (TP2: 576 / 36)
      * Shared experts (.weight & .scale):       row/col-sharded (or replicated when --replicate-shared)
      * head.weight:                             row-sharded [129280 -> 32320 / 64640]
                                                 (--world-size 3: 43104 / 43104 / 43072)
      * embed.weight:                            replicated by default, or row-sharded with --shard-embed
      * ViT + 3x3 aligner:                       replicated by default, or TP4-sharded with --shard-vision (TP4 only, -693 MiB/rank)
      * Attention wo_b / decoder attn / engram.wkv: replicated by default, or sharded via
                                                 --shard-wo-b / --shard-attn-decoder / --shard-engram-wkv
      * Optional `--split-experts-bin`:          writes target layers.{0..39} routed experts to a contiguous,
                                                 frequency-sorted (`DS41ORD1`) `rank{r}.experts.bin` (`DS41EXPB`)
                                                 with 9.000 MiB (9,437,184 B = 72 x 128 KiB mod-8 MDTS, 64 KiB TMA)
                                                 padded blobs + per-expert SHA-256 table; keeps DSpark mtp.* pinned in .ds41.
                                                 Real W=1 and W=2 packs hold compact blobs instead (losslessly packed
                                                 scales, 4 % smaller, no padding); --raw-experts keeps the raw form.
  - Excludes the 203 GB Engram tables (kept external on NVMe for QD=12 io_uring prefetch;
    split separately with pack/export_aux_tables_1214.py --split-engram).
  - Supports --dry-run (exact audit from index.json without reading tensor data)
    and --layers 0,1,2 for partial bringup packing.
"""

import argparse
import hashlib
import json
import os
import re
import resource
import struct
import sys
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    np = None
    _HAS_NUMPY = False

DTYPE_ELEM_BYTES = {"F32": 4, "BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
STREAM_CHUNK_BYTES = 32 * 1024 * 1024  # 32 MiB chunk size for huge raw tensors (embed/head)

# Split routed experts binary (`rank{r}.experts.bin`) & frequency-order (`DS41ORD1`) constants
EXPERTS_BIN_MAGIC = b"DS41EXPB"
EXPERTS_BIN_VERSION = 1
EXPERTS_BIN_FLAG_SORTED = 1 << 0
EXPERTS_BIN_FLAG_ROLE_MAJOR = 1 << 1
EXPERTS_BIN_FLAG_COMPACT = 1 << 2            # blobs are compact slots, include/ds41_tp2_compact_slot.hpp
EXPERTS_BIN_TMA_ALIGN = 64 * 1024            # 64 KiB TMA alignment (6.000 MiB exact for TP=2 W13!)
EXPERTS_BIN_MDTS_BYTES = 128 * 1024          # 128 KiB hardware MDTS on GB10 NVMe
EXPERTS_BIN_MOD8_BLOCK = 8 * EXPERTS_BIN_MDTS_BYTES  # 1,048,576 B (8 x 128 KiB mod-8 IRQ coalescing + 64 KiB TMA)
TP2_EXPERT_BLOB_STRIDE = 9 * EXPERTS_BIN_MOD8_BLOCK   # 9,437,184 B = 9.000 MiB = 72 x 128 KiB
TP1_EXPERT_BLOB_STRIDE = 18 * EXPERTS_BIN_MOD8_BLOCK  # 18,874,368 B = 18.000 MiB = 144 x 128 KiB
TP2_COMPACT_BLOB_STRIDE = 9_048_064   # 1,489 pages [w1, w3, s1, s3, s2, wide rows] + 720 pages [w2]
TP1_COMPACT_BLOB_STRIDE = 18_100_224  # 2,979 + 1,440 pages
COMPACT_BLOCKS_W13 = 160              # scales of one packed S1 or S3 row
COMPACT_BLOCKS_W2 = 36                # scales of one packed S2 row; a row of W=1 has 72 and becomes two
COMPACT_PART_ALIGN = 128
EXPERTS_BIN_HDR_FMT = "<8sIIIIIIIIQQQQQQQQQQQ32s32s64s"
EXPERTS_BIN_HDR_SIZE = struct.calcsize(EXPERTS_BIN_HDR_FMT)
assert EXPERTS_BIN_HDR_SIZE == 256
EXPERTS_BIN_ENTRY_FMT = "<IIIIQQ32s"
EXPERTS_BIN_ENTRY_SIZE = struct.calcsize(EXPERTS_BIN_ENTRY_FMT)
assert EXPERTS_BIN_ENTRY_SIZE == 64

EXPERTS_ORDER_MAGIC = b"DS41ORD1"
EXPERTS_ORDER_VERSION = 1
EXPERTS_ORDER_HDR_FMT = "<8sIIII32sQ32s"
EXPERTS_ORDER_HDR_SIZE = struct.calcsize(EXPERTS_ORDER_HDR_FMT)
assert EXPERTS_ORDER_HDR_SIZE == 96

_TARGET_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w3|w2)\.(weight|scale)$")
_EXPERT_PART_BITS = {
    ("w1", "weight"): 0,
    ("w3", "weight"): 1,
    ("w2", "weight"): 2,
    ("w1", "scale"): 3,
    ("w3", "scale"): 4,
    ("w2", "scale"): 5,
}
_LAYER_ID_RE = re.compile(r"^layers\.(\d+)\.")
DECODER_START_LAYER = 20  # L0..19 encoder (CQSP-64), L20..39 decoder (CED tail)


def is_external_engram_table(name: str) -> bool:
    # Exact 203 GB external NVMe Engram tables (layers.1 & layers.14 .engram.embed.{weight,scale});
    # small engram q_weight/k_weight/wkv projections stay resident in rank{r}.ds41!
    return ".engram.embed." in name


def parse_target_expert_tensor(name: str) -> Optional[Tuple[int, int, str, str]]:
    """If `name` is a main-layer routed expert tensor, return (layer_id, expert_id, proj, kind)."""
    m = _TARGET_EXPERT_RE.match(name)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)


def tp4_shard_policy(
    name: str,
    replicate_shared: bool = False,
    shard_embed: bool = False,
    shard_vision: bool = False,
    *,
    shard_wo_b: bool = False,
    shard_attn_decoder: bool = False,
    shard_engram_wkv: bool = False,
) -> str:
    """Return 'row', 'row2', 'row3', 'col', 'skip_engram', or 'rep' for TP sharding."""
    if is_external_engram_table(name):
        return "skip_engram"
    if ".ffn.experts." in name:
        if ".w1." in name or ".w3." in name:
            return "row"
        if ".w2." in name:
            return "col"
    if ".ffn.shared_experts." in name and not replicate_shared:
        if ".w1." in name or ".w3." in name:
            return "row"
        if ".w2." in name:
            return "col"
    if name == "head.weight":
        return "row"
    if name == "embed.weight" and shard_embed:
        return "row"
    if shard_wo_b and ".attn.wo_b." in name:
        return "col"
    if shard_attn_decoder and ".attn." in name:
        is_decoder_or_mtp = name.startswith("mtp.")
        if not is_decoder_or_mtp:
            lm = _LAYER_ID_RE.match(name)
            if lm and int(lm.group(1)) >= DECODER_START_LAYER:
                is_decoder_or_mtp = True
        if is_decoder_or_mtp:
            if ".attn.wq_b." in name or ".attn.wo_a." in name or name.endswith(".attn.attn_sink"):
                return "row"
            if ".attn.wo_b." in name:
                return "col"
    if shard_engram_wkv and ".engram.wkv." in name:
        return "row"
    if shard_vision:
        if name.startswith("vision.blocks."):
            if name.endswith(".attn.wqkv.weight") or name.endswith(".attn.wqkv.bias"):
                return "row3"
            if name.endswith(".attn.wo.weight"):
                return "col"
            if name.endswith(".mlp.w1.weight"):
                return "row2"
            if name.endswith(".mlp.w2.weight"):
                return "col"
        elif name in ("aligner.w1.weight", "aligner.w1.bias"):
            return "row"
        elif name == "aligner.w2.weight":
            return "col"
    return "rep"


def offload_experts_default(world_size: int) -> bool:
    """TP<=2 (W=1,2) spills routed MXFP4 experts to host/NVMe `DS41EXPB` slots by default."""
    return int(world_size) in (1, 2)


def resolve_split_experts_bin(
    requested: Optional[bool], world_size: int, tensor_names: Iterable[str], all_names: Iterable[str] = ()
) -> bool:
    """Decide once, for dry runs and real packs, whether routed experts go to rank{r}.experts.bin.

    None follows the world size: on for W=1 and W=2, whose runtime streams experts from that file, off for W=3 and
    W=4. A partial pack without routed experts has nothing to split. The runtime streams the experts of all layers or of
    none, so a pack of some layers (`all_names`: the whole checkpoint) keeps them. True and False override the default.
    """
    def expert_layers(names: Iterable[str]) -> Set[int]:
        return {parsed[0] for parsed in map(parse_target_expert_tensor, names) if parsed is not None}

    selected = expert_layers(tensor_names)
    partial = bool(expert_layers(all_names) - selected)
    if requested is None:
        return offload_experts_default(world_size) and bool(selected) and not partial
    if requested and not selected:
        raise ValueError("--split-experts-bin requested, but no layers.*.ffn.experts.* tensors were selected")
    if requested and partial:
        raise ValueError("--split-experts-bin needs the experts of all layers, drop it or --layers")
    return bool(requested)


def has_compact_experts(hidden_size: int, inter_rank: int) -> bool:
    """Only the two real expert widths, W=1 and W=2, have a compact blob. Narrow test packs stay raw."""
    return int(hidden_size) == 5120 and int(inter_rank) in (1152, 2304)


def compute_experts_bin_layout(hidden_size: int, inter_rank: int, compact: bool = False) -> Dict[str, int]:
    """Single source of truth for Role-Major `DS41EXPB` sub-offsets, payload, and stride, raw or compact."""
    h = int(hidden_size)
    ir = int(inter_rank)
    if h <= 0 or ir <= 0 or h % 32 != 0 or ir % 32 != 0:
        raise ValueError(f"Expert dims must be positive multiples of 32: H={h}, I={ir}")

    w1_bytes = ir * (h // 2)
    w3_bytes = ir * (h // 2)
    w2_bytes = h * (ir // 2)
    s1_bytes = ir * (h // 32)
    s3_bytes = ir * (h // 32)
    s2_bytes = h * (ir // 32)

    off_w1 = 0
    off_w3 = off_w1 + w1_bytes
    off_s1 = off_w3 + w3_bytes
    off_s3 = off_s1 + s1_bytes
    w13_raw_end = off_s3 + s3_bytes
    off_w2 = dp.align_up(w13_raw_end, EXPERTS_BIN_TMA_ALIGN)
    off_s2 = off_w2 + w2_bytes
    payload_bytes = off_s2 + s2_bytes
    # Exact 1 MiB (8 x 128 KiB mod-8 MDTS) stride alignment -> 9 MiB (TP=2) / 18 MiB (TP=1)
    blob_stride_bytes = dp.align_up(payload_bytes, EXPERTS_BIN_MOD8_BLOCK)

    if h == 5120 and ir == 1152:
        assert off_w2 == 6_291_456
        assert payload_bytes == 9_424_896
        assert blob_stride_bytes == TP2_EXPERT_BLOB_STRIDE
    elif h == 5120 and ir == 2304:
        assert off_w2 == 12_582_912
        assert payload_bytes == 18_849_792
        assert blob_stride_bytes == TP1_EXPERT_BLOB_STRIDE

    layout = {
        "w1_bytes": w1_bytes,
        "w3_bytes": w3_bytes,
        "w2_bytes": w2_bytes,
        "s1_bytes": s1_bytes,
        "s3_bytes": s3_bytes,
        "s2_bytes": s2_bytes,
        "off_w1": off_w1,
        "off_w3": off_w3,
        "off_s1": off_s1,
        "off_s3": off_s3,
        "w13_raw_end": w13_raw_end,
        "off_w2": off_w2,
        "off_s2": off_s2,
        "payload_bytes": payload_bytes,
        "blob_stride_bytes": blob_stride_bytes,
    }
    if not compact:
        return layout

    # The same numbers as `compact_slot_layout` in include/ds41_nvme_offload_spec.hpp.
    if not has_compact_experts(h, ir):
        raise ValueError(f"No compact expert blob for H={h}, I={ir}")
    w13_rows_bytes = dp.align_up(ir * (1 + COMPACT_BLOCKS_W13 // 4), COMPACT_PART_ALIGN)
    w2_rows = h * (ir // 32 // COMPACT_BLOCKS_W2)
    layout["off_s3"] = off_s1 + w13_rows_bytes
    layout["off_s2"] = layout["off_s3"] + w13_rows_bytes
    layout["off_wide"] = layout["off_s2"] + dp.align_up(w2_rows * (1 + COMPACT_BLOCKS_W2 // 4), COMPACT_PART_ALIGN)
    layout["off_w2"] = dp.align_up(layout["off_wide"] + (52 if ir == 1152 else 108) * 1024, 4096)
    layout["pool_bytes"] = layout["off_w2"] - layout["off_wide"]
    layout["w13_raw_end"] = layout["off_w2"]
    layout["payload_bytes"] = layout["blob_stride_bytes"] = layout["off_w2"] + w2_bytes
    assert layout["blob_stride_bytes"] == (TP2_COMPACT_BLOB_STRIDE if ir == 1152 else TP1_COMPACT_BLOB_STRIDE)
    return layout


_SUB_TABLES = [bytes((v - lo) & 0xFF for v in range(256)) for lo in range(256)]
_ADD_TABLES = [bytes((v + lo) & 0xFF for v in range(256)) for lo in range(256)]
_DELTA_BYTES = [bytes((v >> sh) & 3 for sh in (0, 2, 4, 6)) for v in range(256)]


def _pack_scale_rows(raw: bytes, blocks: int, pool: bytearray) -> bytearray:
    """Rows of `blocks` UE8M0 scales -> [row minimum, 2-bit deltas]. Wider rows go to `pool`, see
    include/ds41_tp2_compact_slot.hpp."""
    n_rows, row_bytes = len(raw) // blocks, 1 + blocks // 4
    bases = bytearray(n_rows)
    deltas = []
    wide = []
    for r in range(n_rows):
        row = raw[r * blocks : (r + 1) * blocks]
        lo = min(row)
        if max(row) - lo > 3:
            wide.append((r, row))
            deltas.append(bytes(blocks))
            continue
        bases[r] = lo
        deltas.append(row.translate(_SUB_TABLES[lo]))
    # Four delta bytes -> one byte, for the whole table in one integer.
    x = int.from_bytes(b"".join(deltas), "little")
    packed = (x | x >> 6 | x >> 12 | x >> 18).to_bytes(len(raw), "little")[::4]
    out = bytearray(n_rows * row_bytes)
    out[0::row_bytes] = bases
    for c in range(blocks // 4):
        out[1 + c :: row_bytes] = packed[c :: blocks // 4]
    for r, row in wide:
        out[r * row_bytes : r * row_bytes + 4] = struct.pack("<BBH", 0xFF, 1, len(pool) // 4)
        pool.extend(row)
    return out


def pack_expert_scales(s1: bytes, s3: bytes, s2: bytes, layout: Dict[str, int]) -> bytes:
    """The scale region [off_s1, off_w2) of a compact blob."""
    pool = bytearray()
    region = bytearray(layout["off_w2"] - layout["off_s1"])
    for raw, blocks, off in (
        (s1, COMPACT_BLOCKS_W13, "off_s1"), (s3, COMPACT_BLOCKS_W13, "off_s3"), (s2, COMPACT_BLOCKS_W2, "off_s2"),
    ):
        rows = _pack_scale_rows(bytes(raw), blocks, pool)
        at = layout[off] - layout["off_s1"]
        region[at : at + len(rows)] = rows
    if len(pool) > layout["pool_bytes"]:
        raise ValueError(
            f"wide scale rows need {len(pool)} bytes, a compact blob holds {layout['pool_bytes']}: use --raw-experts"
        )
    at = layout["off_wide"] - layout["off_s1"]
    region[at : at + len(pool)] = pool
    return bytes(region)


def unpack_expert_scales(region: bytes, layout: Dict[str, int]) -> Tuple[bytes, bytes, bytes]:
    """The raw (s1, s3, s2) of the scale region of a compact blob."""
    pool_at = layout["off_wide"] - layout["off_s1"]
    tables = []
    for off, size, blocks in (
        ("off_s1", "s1_bytes", COMPACT_BLOCKS_W13), ("off_s3", "s3_bytes", COMPACT_BLOCKS_W13),
        ("off_s2", "s2_bytes", COMPACT_BLOCKS_W2),
    ):
        at, row_bytes = layout[off] - layout["off_s1"], 1 + blocks // 4
        rows = []
        for p in range(at, at + layout[size] // blocks * row_bytes, row_bytes):
            base = region[p]
            if base == 0xFF and region[p + 1] != 0:
                w = pool_at + 4 * int.from_bytes(region[p + 2 : p + 4], "little")
                rows.append(region[w : w + blocks])
            else:
                deltas = b"".join([_DELTA_BYTES[v] for v in region[p + 1 : p + row_bytes]])
                rows.append(deltas.translate(_ADD_TABLES[base]))
        tables.append(b"".join(rows))
    return tables[0], tables[1], tables[2]


def _check_shard_vision(shard_vision: bool, world_size: int) -> None:
    if shard_vision and world_size != 4:
        raise ValueError(
            f"--shard-vision needs world_size=4, got {world_size}: the engine loads sharded vision weights on "
            "four ranks only. Pack without it, vision then runs on rank 0"
        )


def _check_even_sharding_flags(
    world_size: int,
    shard_wo_b: bool,
    shard_attn_decoder: bool,
    shard_engram_wkv: bool,
) -> None:
    if (shard_wo_b or shard_attn_decoder or shard_engram_wkv) and world_size not in (1, 2, 4):
        raise ValueError(
            f"--shard-wo-b/--shard-attn-decoder/--shard-engram-wkv require even world_size in (1, 2, 4), got {world_size}"
        )
    if shard_engram_wkv and world_size > 1:
        raise ValueError(
            "--shard-engram-wkv: the engine needs all rows of engram.wkv on every rank. It shares out the work itself "
            "(DS41_SHARD_ENGRAM_WKV), so pack without this option"
        )


def _validate_layer_order_bijection(order: Sequence[int], expected_count: int, context: str) -> List[int]:
    """Validate that `order` is a strict bijection over `0..expected_count-1` (e.g. `0..383`)."""
    if expected_count <= 0:
        raise ValueError(f"{context}: expected_count must be > 0, got {expected_count}")
    vals = [int(e) for e in order]
    if len(vals) != expected_count:
        raise ValueError(f"{context}: order length {len(vals)} != {expected_count}")
    seen = bytearray(expected_count)
    for slot, eid in enumerate(vals):
        if eid < 0 or eid >= expected_count:
            raise ValueError(f"{context}: expert_id {eid} at slot {slot} out of range [0, {expected_count - 1}]")
        if seen[eid]:
            raise ValueError(f"{context}: duplicate expert_id {eid} at slot {slot}")
        seen[eid] = 1
    return vals


def encode_expert_order_v1(
    layer_orders: Sequence[Sequence[int]],
    checkpoint_sha256: bytes,
) -> bytes:
    """Encode a DS41ORD1 frequency-sorted per-layer expert ordering sidecar."""
    if len(checkpoint_sha256) != 32:
        raise ValueError("checkpoint_sha256 must be 32 bytes")
    num_layers = len(layer_orders)
    if num_layers == 0:
        raise ValueError("layer_orders must be non-empty")
    experts_per_layer = len(layer_orders[0])
    if experts_per_layer == 0:
        raise ValueError("experts_per_layer must be > 0")
    payload = bytearray()
    for li, order in enumerate(layer_orders):
        vals = _validate_layer_order_bijection(order, experts_per_layer, f"DS41ORD1 encode layer {li}")
        payload.extend(struct.pack(f"<{experts_per_layer}I", *vals))
    order_sha = hashlib.sha256(payload).digest()
    hdr = struct.pack(
        EXPERTS_ORDER_HDR_FMT,
        EXPERTS_ORDER_MAGIC,
        EXPERTS_ORDER_VERSION,
        num_layers,
        experts_per_layer,
        0,
        checkpoint_sha256,
        0,
        order_sha,
    )
    return hdr + bytes(payload)


def decode_expert_order_v1(
    raw: bytes,
    expected_checkpoint_sha256: Optional[bytes] = None,
    expected_experts_per_layer: Optional[int] = None,
) -> Dict[str, object]:
    """Decode and strictly verify a DS41ORD1 frequency-sorted expert ordering binary."""
    if len(raw) < EXPERTS_ORDER_HDR_SIZE:
        raise ValueError("Truncated DS41ORD1 header")
    magic, ver, num_layers, experts_per_layer, flags, ckpt_sha, _res, order_sha = struct.unpack_from(
        EXPERTS_ORDER_HDR_FMT, raw, 0
    )
    if magic != EXPERTS_ORDER_MAGIC or ver != EXPERTS_ORDER_VERSION:
        raise ValueError(f"Invalid DS41ORD1 magic/version: {magic!r} v{ver}")
    if num_layers == 0 or experts_per_layer == 0:
        raise ValueError(f"Invalid DS41ORD1 dims: num_layers={num_layers}, experts_per_layer={experts_per_layer}")
    if expected_experts_per_layer is not None and experts_per_layer != expected_experts_per_layer:
        raise ValueError(
            f"DS41ORD1 experts_per_layer {experts_per_layer} != expected {expected_experts_per_layer}"
        )
    if expected_checkpoint_sha256 is not None and ckpt_sha != expected_checkpoint_sha256:
        raise ValueError("DS41ORD1 checkpoint_sha256 mismatch (stale expert order file)")
    expected_len = EXPERTS_ORDER_HDR_SIZE + num_layers * experts_per_layer * 4
    if len(raw) != expected_len:
        raise ValueError(f"DS41ORD1 byte size {len(raw)} != expected {expected_len}")
    payload = raw[EXPERTS_ORDER_HDR_SIZE:]
    if hashlib.sha256(payload).digest() != order_sha:
        raise ValueError("DS41ORD1 order_sha256 mismatch")
    orders: List[List[int]] = []
    off = 0
    for li in range(num_layers):
        row = list(struct.unpack_from(f"<{experts_per_layer}I", payload, off))
        _validate_layer_order_bijection(row, experts_per_layer, f"DS41ORD1 decode layer {li}")
        orders.append(row)
        off += experts_per_layer * 4
    return {
        "version": ver,
        "flags": flags,
        "num_layers": num_layers,
        "experts_per_layer": experts_per_layer,
        "checkpoint_sha256": ckpt_sha,
        "order_sha256": order_sha,
        "orders": orders,
    }


def _load_expert_order_map(
    expert_order_path: Optional[str],
    layer_ids: Sequence[int],
    experts_by_layer: Dict[int, List[int]],
    checkpoint_sha256: bytes,
) -> Tuple[Dict[int, List[int]], bytes, bool]:
    """Resolve per-layer disk-slot ordering (slot -> expert_id) and compute deterministic order_sha256."""
    sorted_layers = list(layer_ids)
    if expert_order_path is None:
        order_map = {lid: sorted(experts_by_layer[lid]) for lid in sorted_layers}
        is_sorted_custom = False
    else:
        with open(expert_order_path, "rb") as f:
            raw = f.read()
        if raw[:8] == EXPERTS_ORDER_MAGIC:
            dec = decode_expert_order_v1(raw, expected_checkpoint_sha256=checkpoint_sha256)
            orders_list: List[List[int]] = dec["orders"]  # type: ignore[assignment]
            if len(orders_list) != len(sorted_layers):
                raise ValueError(
                    f"DS41ORD1 has {len(orders_list)} layers, pack selected {len(sorted_layers)} layers"
                )
            order_map = {lid: list(orders_list[i]) for i, lid in enumerate(sorted_layers)}
        else:
            obj = json.loads(raw.decode("utf-8"))
            if "checkpoint_index_sha256" in obj and obj["checkpoint_index_sha256"] != checkpoint_sha256.hex():
                raise ValueError("JSON expert order checkpoint_index_sha256 mismatch")
            order_map = {}
            if "layers" in obj:
                layers_obj = obj["layers"]
                for lid in sorted_layers:
                    if str(lid) not in layers_obj:
                        raise KeyError(f"Expert order JSON missing layer {lid}")
                    order_map[lid] = [int(e) for e in layers_obj[str(lid)]]
            elif "order" in obj:
                orders_json = obj["order"]
                if len(orders_json) != len(sorted_layers):
                    raise ValueError(
                        f"Expert order JSON has {len(orders_json)} layers, pack selected {len(sorted_layers)}"
                    )
                for i, lid in enumerate(sorted_layers):
                    order_map[lid] = [int(e) for e in orders_json[i]]
            else:
                raise ValueError("Expert order JSON must contain 'layers' or 'order'")
        is_sorted_custom = True

    # Validate strict 0..E-1 bijection for every layer and hash the resolved order deterministically.
    oh = hashlib.sha256()
    for lid in sorted_layers:
        expected_eids = sorted(experts_by_layer[lid])
        expected_count = len(expected_eids)
        if expected_eids != list(range(expected_count)):
            raise ValueError(
                f"Layer {lid} checkpoint experts are not contiguous 0..{expected_count - 1}"
            )
        got = _validate_layer_order_bijection(order_map[lid], expected_count, f"Layer {lid}")
        order_map[lid] = got
        oh.update(struct.pack("<I", lid))
        oh.update(struct.pack(f"<{len(got)}I", *got))
    return order_map, oh.digest(), is_sorted_custom


class SplitExpertsBinWriter:
    """Constant-RAM writer for frequency-sorted `rank{r}.experts.bin` (`DS41EXPB` v1).

    Each TP=2 routed expert blob uses Role-Major W13/W2 layout:
      - W13 block (6.000 MiB = 48 x 128 KiB = 6 x 8 SQEs): [w1, w3, s1, s3, 24 KiB zero pad]
      - W2  block (3.000 MiB = 24 x 128 KiB = 3 x 8 SQEs): [w2, s2, 12 KiB zero tail pad]
    Total stride is exact 9,437,184 B (9.000 MiB = 72 x 128 KiB = 9 x 8 mod-8 IRQ-coalesced
    MDTS blocks, 64 KiB TMA-aligned for w1/w3/w2, 4 KiB aligned for s1/s3/s2), with a compact
    header and per-expert SHA-256 digest table over `[0, payload_bytes)` (9,424,896 B for TP=2).

    With `compact` a blob is a compact slot: [w1, w3 | s1, s3, s2 packed, wide rows | w2], 9,048,064 B for TP=2.
    """

    def __init__(
        self,
        out_path: str,
        rank: int,
        world_size: int,
        layer_ids: Sequence[int],
        order_map: Dict[int, List[int]],
        hidden_size: int,
        inter_rank: int,
        checkpoint_sha256: bytes,
        order_sha256: bytes,
        custom_sorted: bool,
        compact: bool = False,
    ) -> None:
        self.out_path = out_path
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.layer_ids = list(layer_ids)
        self.num_layers = len(self.layer_ids)
        self.experts_per_layer = len(order_map[self.layer_ids[0]]) if self.num_layers else 0
        self.hidden_size = int(hidden_size)
        self.inter_rank = int(inter_rank)
        self.checkpoint_sha256 = bytes(checkpoint_sha256)
        self.order_sha256 = bytes(order_sha256)
        self.compact = bool(compact)
        self.flags = (
            EXPERTS_BIN_FLAG_ROLE_MAJOR
            | (EXPERTS_BIN_FLAG_SORTED if custom_sorted else 0)
            | (EXPERTS_BIN_FLAG_COMPACT if self.compact else 0)
        )

        layout = compute_experts_bin_layout(self.hidden_size, self.inter_rank, self.compact)
        self.layout = layout
        self._scales: Dict[int, Dict[str, bytes]] = {}  # compact: scales of experts that still miss a part
        self.sub_offsets = {
            ("w1", "weight"): layout["off_w1"],
            ("w3", "weight"): layout["off_w3"],
            ("w2", "weight"): layout["off_w2"],
            ("w1", "scale"): layout["off_s1"],
            ("w3", "scale"): layout["off_s3"],
            ("w2", "scale"): layout["off_s2"],
        }
        self.sub_sizes = {
            ("w1", "weight"): layout["w1_bytes"],
            ("w3", "weight"): layout["w3_bytes"],
            ("w2", "weight"): layout["w2_bytes"],
            ("w1", "scale"): layout["s1_bytes"],
            ("w3", "scale"): layout["s3_bytes"],
            ("w2", "scale"): layout["s2_bytes"],
        }
        self.w13_raw_end = layout["w13_raw_end"]
        self.payload_bytes = layout["payload_bytes"]
        self.blob_stride_bytes = layout["blob_stride_bytes"]

        self.num_entries = self.num_layers * self.experts_per_layer
        self.table_offset = EXPERTS_BIN_HDR_SIZE
        self.data_offset = dp.align_up(
            self.table_offset + self.num_entries * EXPERTS_BIN_ENTRY_SIZE, EXPERTS_BIN_MDTS_BYTES
        )
        self.total_file_bytes = self.data_offset + self.num_entries * self.blob_stride_bytes

        self._slot_lookup: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (lid, eid) -> (global_idx, disk_slot)
        self._slot_meta: List[Tuple[int, int, int, int]] = []  # (lid, eid, disk_slot, byte_offset)
        for li, lid in enumerate(self.layer_ids):
            order = order_map[lid]
            if len(order) != self.experts_per_layer:
                raise ValueError(f"Layer {lid} has {len(order)} experts != {self.experts_per_layer}")
            for disk_slot, eid in enumerate(order):
                gidx = li * self.experts_per_layer + disk_slot
                byte_off = self.data_offset + gidx * self.blob_stride_bytes
                self._slot_lookup[(lid, eid)] = (gidx, disk_slot)
                self._slot_meta.append((lid, eid, disk_slot, byte_off))

        self._part_masks = [0] * self.num_entries
        self._digests: List[Optional[bytes]] = [None] * self.num_entries
        self._finalized = False
        self._closed = False
        self.table_sha256_hex: Optional[str] = None

        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._f = open(out_path, "w+b")
        # Pre-size file so sparse/zero padding regions are guaranteed zeroed
        if self.total_file_bytes > 0:
            self._f.truncate(self.total_file_bytes)

    def write_part(self, layer_id: int, expert_id: int, proj: str, kind: str, data: bytes) -> None:
        if self._finalized or self._closed:
            raise RuntimeError("SplitExpertsBinWriter already finalized or closed")
        key = (proj, kind)
        expected_sz = self.sub_sizes[key]
        if len(data) != expected_sz:
            raise ValueError(
                f"Expert L{layer_id}.E{expert_id}.{proj}.{kind}: got {len(data)} bytes, expected {expected_sz}"
            )
        gidx, _disk_slot = self._slot_lookup[(layer_id, expert_id)]
        bit = 1 << _EXPERT_PART_BITS[key]
        if self._part_masks[gidx] & bit:
            raise ValueError(f"Duplicate expert sub-tensor L{layer_id}.E{expert_id}.{proj}.{kind}")
        byte_off = self._slot_meta[gidx][3]
        self._part_masks[gidx] |= bit
        if self.compact and kind == "scale":
            scales = self._scales.setdefault(gidx, {})
            scales[proj] = bytes(data)
            if len(scales) == 3:
                self._f.seek(byte_off + self.layout["off_s1"])
                self._f.write(pack_expert_scales(scales["w1"], scales["w3"], scales["w2"], self.layout))
                del self._scales[gidx]
        else:
            self._f.seek(byte_off + self.sub_offsets[key])
            self._f.write(data)
        if self._part_masks[gidx] == 0x3F:
            # All 6 parts written: stream-hash the exact contiguous payload
            h = hashlib.sha256()
            self._f.seek(byte_off)
            rem = self.payload_bytes
            while rem > 0:
                chunk = self._f.read(min(rem, 1024 * 1024))
                if not chunk:
                    raise IOError(f"Short read hashing expert L{layer_id}.E{expert_id}")
                h.update(chunk)
                rem -= len(chunk)
            self._digests[gidx] = h.digest()

    def blob_offsets(self) -> List[int]:
        """File offset of every blob, in file order."""
        return [m[3] for m in self._slot_meta]

    def set_digests(self, digests: Sequence[bytes]) -> None:
        """For blobs that were written to `blob_offsets()` from outside: their SHA-256, in file order."""
        assert len(digests) == self.num_entries and all(len(d) == 32 for d in digests)
        self._digests = list(digests)
        self._part_masks = [0x3F] * self.num_entries

    def finalize(self) -> Dict[str, object]:
        if self._finalized or self._closed:
            raise RuntimeError("SplitExpertsBinWriter already finalized or closed")
        missing = [i for i, m in enumerate(self._part_masks) if m != 0x3F]
        if missing:
            lid, eid, _, _ = self._slot_meta[missing[0]]
            raise ValueError(
                f"Incomplete split experts bin: {len(missing)} experts missing parts (first: L{lid}.E{eid} mask=0x{self._part_masks[missing[0]]:x})"
            )

        hdr_bin, entries_bin = self._header_and_table()
        th = hashlib.sha256()
        th.update(hdr_bin)
        th.update(entries_bin)
        self.table_sha256_hex = th.hexdigest()

        self._f.seek(0)
        self._f.write(hdr_bin)
        self._f.write(entries_bin)
        self._f.flush()
        self._f.close()
        self._finalized = True
        self._closed = True
        return self.stats()

    def _header_and_table(self) -> Tuple[bytes, bytes]:
        entries_bin = bytearray()
        for gidx, (lid, eid, disk_slot, byte_off) in enumerate(self._slot_meta):
            digest = self._digests[gidx]
            assert digest is not None
            entries_bin.extend(
                struct.pack(EXPERTS_BIN_ENTRY_FMT, lid, eid, disk_slot, 0, byte_off, self.payload_bytes, digest)
            )
        hdr_bin = struct.pack(
            EXPERTS_BIN_HDR_FMT,
            EXPERTS_BIN_MAGIC,
            EXPERTS_BIN_VERSION,
            self.rank,
            self.world_size,
            self.flags,
            self.num_layers,
            self.experts_per_layer,
            self.hidden_size,
            self.inter_rank,
            self.blob_stride_bytes,
            self.payload_bytes,
            self.sub_offsets[("w1", "weight")],
            self.sub_offsets[("w3", "weight")],
            self.sub_offsets[("w2", "weight")],
            self.sub_offsets[("w1", "scale")],
            self.sub_offsets[("w3", "scale")],
            self.sub_offsets[("w2", "scale")],
            self.table_offset,
            self.data_offset,
            self.total_file_bytes,
            self.checkpoint_sha256,
            self.order_sha256,
            b"\x00" * 64,
        )
        return hdr_bin, bytes(entries_bin)

    def stats(self) -> Dict[str, object]:
        return {
            "format": "ds41-experts-bin-v1",
            "filename": os.path.basename(self.out_path),
            "rank": self.rank,
            "world_size": self.world_size,
            "num_layers": self.num_layers,
            "experts_per_layer": self.experts_per_layer,
            "num_experts": self.num_entries,
            "hidden_size": self.hidden_size,
            "inter_rank": self.inter_rank,
            "blob_stride_bytes": self.blob_stride_bytes,
            "payload_bytes": self.payload_bytes,
            "data_offset": self.data_offset,
            "total_file_bytes": self.total_file_bytes,
            "order_sha256": self.order_sha256.hex(),
            "table_sha256": self.table_sha256_hex,
        }

    def close(self) -> None:
        if not self._closed:
            self._f.close()
            self._closed = True


def verify_experts_bin(path: str, verify_sha256: bool = True) -> Dict[str, object]:
    """Read and verify a `rank{r}.experts.bin` (`DS41EXPB` v1) file header, alignment, and per-expert SHA-256."""
    fsize = os.path.getsize(path)
    if fsize < EXPERTS_BIN_HDR_SIZE:
        raise ValueError(f"Truncated experts bin: {path}")
    with open(path, "rb") as f:
        hdr_raw = _read_exact(f, EXPERTS_BIN_HDR_SIZE, f"{path}:hdr")
        (
            magic, ver, rank, world_size, flags, num_layers, experts_per_layer,
            hidden_size, inter_rank, blob_stride, payload_bytes,
            w1_off, w3_off, w2_off, s1_off, s3_off, s2_off,
            table_off, data_off, total_bytes, ckpt_sha, order_sha, _res,
        ) = struct.unpack(EXPERTS_BIN_HDR_FMT, hdr_raw)
        if magic != EXPERTS_BIN_MAGIC or ver != EXPERTS_BIN_VERSION:
            raise ValueError(f"Bad DS41EXPB magic/version: {magic!r} v{ver}")
        if (flags & EXPERTS_BIN_FLAG_ROLE_MAJOR) == 0:
            raise ValueError(f"DS41EXPB missing required EXPERTS_BIN_FLAG_ROLE_MAJOR: flags=0x{flags:x}")
        compact = (flags & EXPERTS_BIN_FLAG_COMPACT) != 0
        layout = compute_experts_bin_layout(hidden_size, inter_rank, compact)
        w13_raw_end = layout["w13_raw_end"]
        if (w1_off, w3_off, s1_off, s3_off, w2_off, s2_off, payload_bytes) != (
            layout["off_w1"], layout["off_w3"], layout["off_s1"], layout["off_s3"],
            layout["off_w2"], layout["off_s2"], layout["payload_bytes"],
        ):
            raise ValueError(
                f"DS41EXPB Role-Major sub-offsets/payload mismatch in {path}: "
                f"got ({w1_off},{w3_off},{s1_off},{s3_off},{w2_off},{s2_off},{payload_bytes})"
            )
        if fsize != total_bytes:
            raise ValueError(f"File size {fsize} != header total_file_bytes {total_bytes}")
        aligned = blob_stride == payload_bytes if compact else blob_stride % EXPERTS_BIN_MOD8_BLOCK == 0
        if data_off % EXPERTS_BIN_MDTS_BYTES != 0 or not aligned:
            raise ValueError(f"Unaligned data_off={data_off} or blob_stride={blob_stride}")
        num_entries = num_layers * experts_per_layer
        table_bytes = num_entries * EXPERTS_BIN_ENTRY_SIZE
        if table_off != EXPERTS_BIN_HDR_SIZE or table_bytes > (16 * 1024 * 1024) or data_off > (16 * 1024 * 1024):
            raise ValueError(f"Invalid table_off={table_off}, table_bytes={table_bytes}, or data_off={data_off}")
        f.seek(table_off)
        table_raw = _read_exact(f, table_bytes, f"{path}:table")
        entries: List[Dict[str, object]] = []
        oh = hashlib.sha256()
        prev_lid: Optional[int] = None
        for li in range(num_layers):
            layer_eids: List[int] = []
            cur_lid: Optional[int] = None
            for slot in range(experts_per_layer):
                i = li * experts_per_layer + slot
                lid, eid, disk_slot, eflags, byte_off, pbytes, sha = struct.unpack_from(
                    EXPERTS_BIN_ENTRY_FMT, table_raw, i * EXPERTS_BIN_ENTRY_SIZE
                )
                if cur_lid is None:
                    cur_lid = lid
                    if prev_lid is not None and cur_lid <= prev_lid:
                        raise ValueError(f"Non-ascending layer_id {cur_lid} after {prev_lid}")
                    prev_lid = cur_lid
                elif lid != cur_lid:
                    raise ValueError(f"Entry {i} layer_id {lid} != {cur_lid}")
                if disk_slot != slot or eflags != 0:
                    raise ValueError(f"Entry {i} disk_slot/flags mismatch: slot={disk_slot}, flags={eflags}")
                if byte_off != data_off + i * blob_stride or pbytes != payload_bytes:
                    raise ValueError(f"Entry {i} offset/size mismatch")
                if verify_sha256:
                    f.seek(byte_off)
                    blob = _read_exact(f, blob_stride, f"{path}:entry{i}")
                    if hashlib.sha256(blob[:pbytes]).digest() != sha:
                        raise ValueError(f"SHA-256 mismatch at entry {i} (L{lid}.E{eid})")
                    if w2_off > w13_raw_end and any(blob[w13_raw_end:w2_off]):
                        raise ValueError(f"Non-zero W13 inter-pad at entry {i} (L{lid}.E{eid})")
                    if any(blob[pbytes:]):
                        raise ValueError(f"Non-zero tail padding at entry {i} (L{lid}.E{eid})")
                layer_eids.append(eid)
                entries.append({
                    "layer_id": lid,
                    "expert_id": eid,
                    "disk_slot": disk_slot,
                    "flags": eflags,
                    "byte_offset": byte_off,
                    "payload_bytes": pbytes,
                    "sha256": sha.hex(),
                })
            _validate_layer_order_bijection(layer_eids, experts_per_layer, f"{path}:L{cur_lid}")
            assert cur_lid is not None
            oh.update(struct.pack("<I", cur_lid))
            oh.update(struct.pack(f"<{experts_per_layer}I", *layer_eids))
        if oh.digest() != order_sha:
            raise ValueError(f"DS41EXPB order_sha256 mismatch in {path}")
    return {
        "rank": rank,
        "world_size": world_size,
        "flags": flags,
        "num_layers": num_layers,
        "experts_per_layer": experts_per_layer,
        "hidden_size": hidden_size,
        "inter_rank": inter_rank,
        "blob_stride_bytes": blob_stride,
        "payload_bytes": payload_bytes,
        "sub_offsets": {"w1": w1_off, "w3": w3_off, "w2": w2_off, "s1": s1_off, "s3": s3_off, "s2": s2_off},
        "data_offset": data_off,
        "total_file_bytes": total_bytes,
        "checkpoint_sha256": ckpt_sha.hex(),
        "order_sha256": order_sha.hex(),
        "entries": entries,
    }


def _uneven_block(name: str) -> int:
    # Only the LM head may be split unevenly; any other indivisible tensor is an error.
    return dp.VOCAB_SHARD_BLOCK if name == "head.weight" else 0


def _prod(shape: Sequence[int]) -> int:
    p = 1
    for d in shape:
        p *= int(d)
    return p


def slice_tensor_2d(
    blob: bytes,
    shape: List[int],
    elem_bytes: int,
    policy: str,
    rank: int,
    world: int,
    tensor_name: str = "",
) -> Tuple[List[int], bytes]:
    """Slice a row-major tensor according to TP policy ('row', 'row2', 'row3', 'col', or 'rep').

    Applies identically to both packed weights and paired 2D F8_E8M0 scale tensors:
      - Routed w1/w3: weight [2304, 2560] -> [576, 2560], scale [2304, 160] -> [576, 160]
      - Routed w2:    weight [5120, 1152] -> [5120, 288], scale [5120, 72]  -> [5120, 18]
      - Shared w1/w3: weight [2304, 5120] -> [576, 5120], scale [72, 160]   -> [18, 160]
      - Shared w2:    weight [5120, 2304] -> [5120, 576], scale [160, 72]   -> [160, 18]
      - Vision (--shard-vision):
          * wqkv.{weight,bias} ('row3'): 3 parts (Q||K||V) each sliced by world along dim 0
          * mlp.w1.weight      ('row2'): 2 parts (gate||up) each sliced by world along dim 0
          * aligner.w1.{w,b}   ('row'):  dim 0 sliced by world (supports 1D bias & 2D weight)
          * wo/mlp.w2/aligner.w2 ('col'): dim 1 sliced by world
    """
    if world <= 0 or not (0 <= rank < world):
        raise ValueError(f"Invalid TP rank {rank} for world_size={world}")
    expected_nbytes = elem_bytes * _prod(shape)
    if len(blob) != expected_nbytes:
        raise ValueError(
            f"Incomplete tensor payload for '{tensor_name}': got {len(blob)} bytes, "
            f"expected {expected_nbytes} for shape {shape}"
        )
    if policy == "rep" or world == 1:
        return list(shape), blob
    if len(shape) == 1:
        length = int(shape[0])
        if policy == "row":
            if length % world != 0:
                raise ValueError(
                    f"Cannot 1D row-shard '{tensor_name}' shape={shape}: len={length} not divisible by world={world}"
                )
            per = length // world
            s0 = rank * per * elem_bytes
            s1 = (rank + 1) * per * elem_bytes
            return [per], blob[s0:s1]
        if policy in ("row2", "row3"):
            parts = 3 if policy == "row3" else 2
            if length % (parts * world) != 0:
                raise ValueError(
                    f"Cannot 1D {policy}-shard '{tensor_name}' shape={shape}: len={length} not divisible by {parts * world}"
                )
            part_len = length // parts
            per = part_len // world
            out = bytearray()
            for p in range(parts):
                s0 = (p * part_len + rank * per) * elem_bytes
                s1 = s0 + per * elem_bytes
                out.extend(blob[s0:s1])
            return [parts * per], bytes(out)
        raise ValueError(f"Unsupported 1D shard policy '{policy}' for '{tensor_name}'")
    if len(shape) != 2:
        return list(shape), blob
    rows, cols = int(shape[0]), int(shape[1])
    if policy == "row":
        try:
            r0, r1 = dp.tp_shard_range(rows, rank, world, _uneven_block(tensor_name))
        except ValueError as exc:
            raise ValueError(f"Cannot row-shard '{tensor_name}' shape={shape}: rows={exc}") from exc
        row_b = cols * elem_bytes
        return [r1 - r0, cols], blob[r0 * row_b : r1 * row_b]
    if policy in ("row2", "row3"):
        parts = 3 if policy == "row3" else 2
        if rows % (parts * world) != 0:
            raise ValueError(
                f"Cannot {policy}-shard '{tensor_name}' shape={shape}: rows={rows} not divisible by {parts * world}"
            )
        part_rows = rows // parts
        r_per = part_rows // world
        row_b = cols * elem_bytes
        out = bytearray()
        for p in range(parts):
            s0 = (p * part_rows + rank * r_per) * row_b
            s1 = s0 + r_per * row_b
            out.extend(blob[s0:s1])
        return [parts * r_per, cols], bytes(out)
    if policy == "col":
        if cols % world != 0:
            raise ValueError(
                f"Cannot col-shard '{tensor_name}' shape={shape}: cols={cols} not divisible by world={world}"
            )
        c_per = cols // world
        src_stride = cols * elem_bytes
        dst_stride = c_per * elem_bytes
        c_off = rank * dst_stride
        if _HAS_NUMPY and np is not None:
            arr = np.frombuffer(blob, dtype=np.uint8).reshape(rows, src_stride)
            return [rows, c_per], np.ascontiguousarray(arr[:, c_off : c_off + dst_stride]).tobytes()
        out = bytearray(rows * dst_stride)
        mv = memoryview(blob)
        for r in range(rows):
            src_start = r * src_stride + c_off
            out[r * dst_stride : (r + 1) * dst_stride] = mv[src_start : src_start + dst_stride]
        return [rows, c_per], bytes(out)
    raise ValueError(f"Unknown shard policy '{policy}' for '{tensor_name}'")


def _read_safetensors_header(path: str) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        hl_raw = f.read(8)
        if len(hl_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hl = struct.unpack("<Q", hl_raw)[0]
        hdr_raw = f.read(hl)
        if len(hdr_raw) != hl:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
        hdr = json.loads(hdr_raw.decode("utf-8"))
        return 8 + hl, hdr


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    if sys.platform == "darwin":
        return ru / (1024.0 * 1024.0)
    return ru / 1024.0


def _read_exact(f, nbytes: int, context: str) -> bytes:
    buf = f.read(nbytes)
    if len(buf) != nbytes:
        raise IOError(f"Short read for {context}: got {len(buf)} bytes, expected {nbytes}")
    return buf


def _select_tensors_by_shard(
    wm: Dict[str, str],
    only_layers: Optional[Set[int]] = None,
) -> Tuple[Dict[str, List[str]], int]:
    by_shard: Dict[str, List[str]] = defaultdict(list)
    skipped_engram = 0
    for name, shard in wm.items():
        if is_external_engram_table(name):
            skipped_engram += 1
            continue
        if only_layers is not None and name.startswith("layers."):
            parts = name.split(".")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) not in only_layers:
                continue
        by_shard[shard].append(name)
    return by_shard, skipped_engram


def _prescan_shards(
    model_dir: str,
    by_shard: Dict[str, List[str]],
    world_size: int,
    replicate_shared: bool,
    shard_embed: bool,
    shard_vision: bool = False,
    *,
    shard_wo_b: bool = False,
    shard_attn_decoder: bool = False,
    shard_engram_wkv: bool = False,
    split_experts_bin: bool = False,
) -> Tuple[List[Tuple[str, int, List[Tuple[str, str, List[int], int, int, str]]]], int, int, Dict[str, object]]:
    """Read ONLY JSON headers of selected shards to get exact tensor count and sequential I/O plan."""
    plan: List[Tuple[str, int, List[Tuple[str, str, List[int], int, int, str]]]] = []
    total_pack_tensors = 0
    est_rank_bytes = 0
    experts_by_layer: Dict[int, Set[int]] = defaultdict(set)
    expert_forms: Dict[Tuple[str, str, str, Tuple[int, ...]], str] = {}  # each different form, with one tensor that has it
    expert_hidden: Optional[int] = None
    expert_inter_rank: Optional[int] = None

    for shard in sorted(by_shard.keys()):
        spath = os.path.join(model_dir, shard)
        if not os.path.exists(spath):
            raise FileNotFoundError(f"Missing shard {spath}")
        base, hdr = _read_safetensors_header(spath)
        items: List[Tuple[str, str, List[int], int, int, str]] = []
        for name in by_shard[shard]:
            if name not in hdr:
                raise KeyError(f"Tensor '{name}' listed in index.json missing from {shard}")
            meta = hdr[name]
            dt = meta["dtype"]
            if dt not in DTYPE_ELEM_BYTES:
                raise ValueError(f"Unsupported dtype {dt} for tensor '{name}' in {shard}")
            sh = [int(d) for d in meta["shape"]]
            b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            nbytes = b1 - b0
            expected = DTYPE_ELEM_BYTES[dt] * _prod(sh)
            if nbytes != expected:
                raise ValueError(
                    f"Shard {shard} tensor '{name}' byte length {nbytes} != expected {expected} for {dt} {sh}"
                )
            pol = tp4_shard_policy(
                name,
                replicate_shared=replicate_shared,
                shard_embed=shard_embed,
                shard_vision=shard_vision,
                shard_wo_b=shard_wo_b,
                shard_attn_decoder=shard_attn_decoder,
                shard_engram_wkv=shard_engram_wkv,
            )
            rank_nbytes = nbytes
            if (pol == "row" and len(sh) in (1, 2)) or (pol == "col" and len(sh) == 2):
                dim = sh[0] if pol == "row" else sh[1]
                try:
                    # Estimate from rank 0, the largest shard (the vocabulary is a whole number of blocks).
                    r0, r1 = dp.tp_shard_range(dim, 0, world_size, _uneven_block(name) if pol == "row" else 0)
                except ValueError as exc:
                    raise ValueError(f"Tensor '{name}' shape={sh} policy={pol}: {exc}") from exc
                rank_nbytes = nbytes // dim * (r1 - r0)
            elif pol in ("row2", "row3") and len(sh) in (1, 2):
                parts = 3 if pol == "row3" else 2
                if sh[0] % (parts * world_size) != 0:
                    raise ValueError(
                        f"Tensor '{name}' shape={sh} policy={pol} not divisible by {parts * world_size}"
                    )
                rank_nbytes = nbytes // world_size

            parsed_exp = parse_target_expert_tensor(name) if split_experts_bin else None
            if parsed_exp is not None:
                lid, eid, proj, kind = parsed_exp
                experts_by_layer[lid].add(eid)
                expert_forms.setdefault((proj, kind, dt, tuple(sh)), name)
                if proj == "w1" and kind == "weight" and len(sh) == 2:
                    ir = sh[0] // world_size
                    h = sh[1] * 2
                    if expert_inter_rank is None:
                        expert_inter_rank = ir
                        expert_hidden = h
                    elif expert_inter_rank != ir or expert_hidden != h:
                        raise ValueError(
                            f"Inconsistent expert shape on '{name}': got H={h}, I_rank={ir}, "
                            f"expected H={expert_hidden}, I_rank={expert_inter_rank}"
                        )
            else:
                total_pack_tensors += 1
                est_rank_bytes += rank_nbytes

            items.append((name, dt, sh, b0, b1, pol))

        # Strictly sequential file-offset ordering within each shard (maximizes NVMe throughput)
        items.sort(key=lambda it: (it[3], it[0]))
        plan.append((shard, base, items))

    # The writer checks byte counts only, and a wrong shape can have the right one.
    if expert_forms:
        h, i_full = expert_hidden or 0, (expert_inter_rank or 0) * world_size
        for (proj, kind, dt, sh), name in expert_forms.items():
            rows, cols = (h, i_full) if proj == "w2" else (i_full, h)
            want = ("I8", (rows, cols // 2)) if kind == "weight" else ("F8_E8M0", (rows, cols // 32))
            if (dt, sh) != want:
                raise ValueError(f"Expert tensor '{name}' is {dt} {list(sh)}, expected {want[0]} {list(want[1])}")

    split_meta: Dict[str, object] = {
        "layer_ids": sorted(experts_by_layer.keys()),
        "experts_by_layer": {lid: sorted(eids) for lid, eids in sorted(experts_by_layer.items())},
        "hidden_size": expert_hidden or 0,
        "inter_rank": expert_inter_rank or 0,
    }
    return plan, total_pack_tensors, est_rank_bytes, split_meta


def _experts_bin_path_for(ds41_path: str) -> str:
    if ds41_path.endswith(".ds41"):
        return ds41_path[:-5] + ".experts.bin"
    return ds41_path + ".experts.bin"


def _stream_pack_ranks(
    model_dir: str,
    ranks: Sequence[int],
    out_paths: Dict[int, str],
    world_size: int,
    replicate_shared: bool = False,
    shard_embed: bool = False,
    only_layers: Optional[Set[int]] = None,
    use_scale_hybrid: bool = True,
    dry_run: bool = False,
    verbose: bool = True,
    *,
    shard_vision: bool = False,
    shard_wo_b: bool = False,
    shard_attn_decoder: bool = False,
    shard_engram_wkv: bool = False,
    split_experts_bin: Optional[bool] = None,
    raw_experts: bool = False,
    expert_order_path: Optional[str] = None,
    emit_manifest: bool,
) -> Dict[str, object]:
    """Pack `ranks` in one pass. Returns the manifest with `emit_manifest`, else the stats of the single rank."""
    if not emit_manifest and len(ranks) != 1:
        raise ValueError(f"per-rank stats need exactly one rank, got {list(ranks)}")
    _check_shard_vision(shard_vision, world_size)
    _check_even_sharding_flags(world_size, shard_wo_b, shard_attn_decoder, shard_engram_wkv)
    t0 = time.perf_counter()
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, "rb") as f:
        idx_bytes = f.read()
    ckpt_sha = hashlib.sha256(idx_bytes).digest()
    idx = json.loads(idx_bytes.decode("utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    cosharded_vit = dp.detect_1214_cosharded_vit(wm)

    by_shard, skipped_engram = _select_tensors_by_shard(wm, only_layers=only_layers)
    split_experts_bin = resolve_split_experts_bin(
        split_experts_bin, world_size, (n for names in by_shard.values() for n in names), wm
    )

    if dry_run:
        res: Dict[str, object] = {
            "ranks": list(ranks),
            "rank": ranks[0] if len(ranks) == 1 else list(ranks),
            "world_size": world_size,
            "cosharded_vit_1214": cosharded_vit,
            "shard_embed": shard_embed,
            "shard_vision": shard_vision,
            "shard_wo_b": shard_wo_b,
            "shard_attn_decoder": shard_attn_decoder,
            "shard_engram_wkv": shard_engram_wkv,
            "split_experts_bin": split_experts_bin,
            "replicate_shared": replicate_shared,
            "shards_touched": len(by_shard),
            "tensors_selected": sum(len(v) for v in by_shard.values()),
            "engram_tables_external": skipped_engram,
        }
        # If all shards exist locally, include exact pre-scan byte estimate too (still zero payload read!)
        if all(os.path.exists(os.path.join(model_dir, s)) for s in by_shard):
            _, exact_tensors, est_rank_bytes, split_meta = _prescan_shards(
                model_dir,
                by_shard,
                world_size,
                replicate_shared,
                shard_embed,
                shard_vision,
                shard_wo_b=shard_wo_b,
                shard_attn_decoder=shard_attn_decoder,
                shard_engram_wkv=shard_engram_wkv,
                split_experts_bin=split_experts_bin,
            )
            res["tensors_packable"] = exact_tensors
            res["est_logical_bytes_per_rank"] = est_rank_bytes
            res["est_logical_gib_per_rank"] = round(est_rank_bytes / (1024.0 ** 3), 3)
            if split_experts_bin:
                h_sz = int(split_meta["hidden_size"])
                i_rk = int(split_meta["inter_rank"])
                layout = compute_experts_bin_layout(h_sz, i_rk, has_compact_experts(h_sz, i_rk) and not raw_experts)
                p_bytes = layout["payload_bytes"]
                stride = layout["blob_stride_bytes"]
                n_exp = sum(len(v) for v in split_meta["experts_by_layer"].values())  # type: ignore[union-attr]
                data_off = dp.align_up(EXPERTS_BIN_HDR_SIZE + n_exp * EXPERTS_BIN_ENTRY_SIZE, EXPERTS_BIN_MDTS_BYTES)
                res["experts_bin_est"] = {
                    "num_layers": len(split_meta["layer_ids"]),  # type: ignore[arg-type]
                    "num_experts": n_exp,
                    "hidden_size": h_sz,
                    "inter_rank": i_rk,
                    "off_w2": layout["off_w2"],
                    "off_s2": layout["off_s2"],
                    "payload_bytes": p_bytes,
                    "blob_stride_bytes": stride,
                    "total_file_bytes": data_off + n_exp * stride,
                }
        return res

    plan, total_tensors, est_rank_bytes, split_meta = _prescan_shards(
        model_dir,
        by_shard,
        world_size,
        replicate_shared,
        shard_embed,
        shard_vision,
        shard_wo_b=shard_wo_b,
        shard_attn_decoder=shard_attn_decoder,
        shard_engram_wkv=shard_engram_wkv,
        split_experts_bin=split_experts_bin,
    )
    if verbose:
        print(
            f"[PACK] Pre-scan complete: {len(plan)} shards, {total_tensors} tensors/rank, "
            f"~{est_rank_bytes / (1024.0 ** 3):.2f} GiB logical/rank, "
            f"ranks={list(ranks)}/{world_size}, shard_embed={shard_embed}, "
            f"shard_vision={shard_vision}, split_experts_bin={split_experts_bin}, "
            f"cosharded_vit={cosharded_vit}, numpy={_HAS_NUMPY}",
            file=sys.stderr,
        )

    writers: Dict[int, dp.StreamingPackWriter] = {}
    exp_writers: Dict[int, SplitExpertsBinWriter] = {}
    try:
        for r in ranks:
            writers[r] = dp.StreamingPackWriter(
                out_path=out_paths[r],
                rank=r,
                world_size=world_size,
                expected_num_tensors=total_tensors,
                checkpoint_sha256=ckpt_sha,
                use_scale_hybrid=use_scale_hybrid,
                cosharded_vit=cosharded_vit,
            )

        if split_experts_bin:
            layer_ids: List[int] = split_meta["layer_ids"]  # type: ignore[assignment]
            experts_by_layer: Dict[int, List[int]] = split_meta["experts_by_layer"]  # type: ignore[assignment]
            order_map, order_sha, custom_sorted = _load_expert_order_map(
                expert_order_path, layer_ids, experts_by_layer, ckpt_sha
            )
            h_sz, i_rk = int(split_meta["hidden_size"]), int(split_meta["inter_rank"])
            for r in ranks:
                exp_writers[r] = SplitExpertsBinWriter(
                    out_path=_experts_bin_path_for(out_paths[r]),
                    rank=r,
                    world_size=world_size,
                    layer_ids=layer_ids,
                    order_map=order_map,
                    hidden_size=h_sz,
                    inter_rank=i_rk,
                    checkpoint_sha256=ckpt_sha,
                    order_sha256=order_sha,
                    custom_sorted=custom_sorted,
                    compact=has_compact_experts(h_sz, i_rk) and not raw_experts,
                )

        sorted_ranks = sorted(ranks)
        for s_idx, (shard, base, items) in enumerate(plan, start=1):
            spath = os.path.join(model_dir, shard)
            with open(spath, "rb") as f:
                for name, dt, sh, b0, b1, pol in items:
                    nbytes = b1 - b0
                    elem_b = DTYPE_ELEM_BYTES[dt]
                    parsed_exp = parse_target_expert_tensor(name) if split_experts_bin else None

                    if parsed_exp is not None:
                        lid, eid, proj, kind = parsed_exp
                        f.seek(base + b0)
                        raw = _read_exact(f, nbytes, f"{shard}:{name}")
                        for r in sorted_ranks:
                            _sh_r, blob_r = slice_tensor_2d(
                                raw, sh, elem_b, pol, r, world_size, tensor_name=name
                            )
                            exp_writers[r].write_part(lid, eid, proj, kind, blob_r)
                        del raw
                        continue

                    can_stream_raw = not (use_scale_hybrid and dt == "F8_E8M0" and len(sh) == 2)

                    if can_stream_raw and nbytes > STREAM_CHUNK_BYTES and (
                        pol == "rep" or world_size == 1
                    ):
                        # Stream huge replicated tensor (e.g. 1.32 GB embed.weight) in 32 MiB chunks
                        for r in sorted_ranks:
                            writers[r].begin_raw_tensor(name, dt, sh, nbytes)
                        f.seek(base + b0)
                        rem = nbytes
                        shared_sha = hashlib.sha256()
                        while rem > 0:
                            chunk = _read_exact(f, min(rem, STREAM_CHUNK_BYTES), f"{shard}:{name}")
                            shared_sha.update(chunk)
                            for r in sorted_ranks:
                                writers[r].write_raw_chunk(chunk)
                            rem -= len(chunk)
                        digest = shared_sha.digest()
                        for r in sorted_ranks:
                            writers[r].end_raw_tensor(precomputed_sha256=digest)
                    elif can_stream_raw and nbytes > STREAM_CHUNK_BYTES and pol == "row" and len(sh) == 2:
                        # Stream huge row-sharded tensor (e.g. 1.32 GB head.weight / sharded embed.weight)
                        row_b = sh[1] * elem_b
                        for r in sorted_ranks:
                            r0, r1 = dp.tp_shard_range(sh[0], r, world_size, _uneven_block(name))
                            slice_nbytes = (r1 - r0) * row_b
                            writers[r].begin_raw_tensor(name, dt, [r1 - r0, sh[1]], slice_nbytes)
                            f.seek(base + b0 + r0 * row_b)
                            rem = slice_nbytes
                            while rem > 0:
                                chunk = _read_exact(f, min(rem, STREAM_CHUNK_BYTES), f"{shard}:{name}[r={r}]")
                                writers[r].write_raw_chunk(chunk)
                                rem -= len(chunk)
                            writers[r].end_raw_tensor()
                    else:
                        # Standard tensor (<= 32 MiB or 2D scale or col-sharded w2 <= 12 MiB)
                        f.seek(base + b0)
                        raw = _read_exact(f, nbytes, f"{shard}:{name}")
                        if pol == "rep" or world_size == 1 or len(sh) not in (1, 2):
                            for r in sorted_ranks:
                                writers[r].add_tensor(name, dt, sh, raw)
                        else:
                            for r in sorted_ranks:
                                sh_r, blob_r = slice_tensor_2d(
                                    raw, sh, elem_b, pol, r, world_size, tensor_name=name
                                )
                                writers[r].add_tensor(name, dt, sh_r, blob_r)
                        del raw

            if verbose:
                elapsed = time.perf_counter() - t0
                print(
                    f"[PACK] Shard {s_idx:02d}/{len(plan):02d} ({shard}, {len(items)} tensors) done "
                    f"in {elapsed:.1f}s | peak_rss={_peak_rss_mib():.1f} MiB",
                    file=sys.stderr,
                )

        rank_stats: Dict[int, Dict[str, object]] = {}
        for r in sorted_ranks:
            st = writers[r].finalize()
            st["rank"] = r
            st["filename"] = os.path.basename(out_paths[r])
            st["table_sha256"] = writers[r].table_sha256_hex
            if split_experts_bin:
                st["experts_bin"] = exp_writers[r].finalize()
            rank_stats[r] = st
    finally:
        for w in writers.values():
            w.close()
        for ew in exp_writers.values():
            ew.close()

    elapsed = time.perf_counter() - t0
    if not emit_manifest:
        r0 = ranks[0]
        out_stats = dict(rank_stats[r0])
        out_stats["cosharded_vit_1214"] = cosharded_vit
        out_stats["engram_tables_external"] = skipped_engram
        out_stats["shard_embed"] = shard_embed
        out_stats["shard_vision"] = shard_vision
        if shard_wo_b:
            out_stats["shard_wo_b"] = True
        if shard_attn_decoder:
            out_stats["shard_attn_decoder"] = True
        if shard_engram_wkv:
            out_stats["shard_engram_wkv"] = True
        if split_experts_bin:
            out_stats["split_experts_bin"] = True
        out_stats["replicate_shared"] = replicate_shared
        out_stats["elapsed_sec"] = round(elapsed, 2)
        out_stats["peak_rss_mib"] = round(_peak_rss_mib(), 1)
        return out_stats

    # Manifest of all ranks, also for W=1 (keep default W=4/W=3 manifest keys bit-identical)
    digest_h = hashlib.sha256()
    ranks_list = []
    for r in sorted(ranks):
        st = rank_stats[r]
        digest_h.update(str(st["table_sha256"]).encode("ascii"))
        if split_experts_bin:
            digest_h.update(str(st["experts_bin"]["table_sha256"]).encode("ascii"))  # type: ignore[index]
        ranks_list.append(st)

    manifest: Dict[str, object] = {
        "format": "ds41-pack-v1",
        "world_size": world_size,
        "checkpoint_index_sha256": ckpt_sha.hex(),
        "cosharded_vit_1214": cosharded_vit,
        "use_scale_hybrid": use_scale_hybrid,
        "shard_embed": shard_embed,
        "shard_vision": shard_vision,
        "replicate_shared": replicate_shared,
        "engram_tables_external": skipped_engram,
        "layers_filter": sorted(only_layers) if only_layers is not None else "all",
        "ranks": ranks_list,
        "manifest_digest_u64": f"0x{digest_h.hexdigest()[:16]}",
    }
    if shard_wo_b:
        manifest["shard_wo_b"] = True
    if shard_attn_decoder:
        manifest["shard_attn_decoder"] = True
    if shard_engram_wkv:
        manifest["shard_engram_wkv"] = True
    if split_experts_bin:
        manifest["split_experts_bin"] = True
    return {
        "manifest": manifest,
        "elapsed_sec": round(elapsed, 2),
        "peak_rss_mib": round(_peak_rss_mib(), 1),
    }


def pack_model(
    model_dir: str,
    out_path: str,
    rank: int = 0,
    world_size: int = 4,
    replicate_shared: bool = False,
    only_layers: Optional[Set[int]] = None,
    dry_run: bool = False,
    shard_embed: bool = False,
    use_scale_hybrid: bool = True,
    verbose: bool = True,
    *,
    shard_vision: bool = False,
    shard_wo_b: bool = False,
    shard_attn_decoder: bool = False,
    shard_engram_wkv: bool = False,
    split_experts_bin: Optional[bool] = None,
    raw_experts: bool = False,
    expert_order_path: Optional[str] = None,
) -> Dict[str, object]:
    """Pack a single rank's .ds41 file in constant RAM via StreamingPackWriter."""
    return _stream_pack_ranks(
        model_dir=model_dir,
        ranks=[rank],
        out_paths={rank: out_path},
        world_size=world_size,
        replicate_shared=replicate_shared,
        shard_embed=shard_embed,
        shard_vision=shard_vision,
        shard_wo_b=shard_wo_b,
        shard_attn_decoder=shard_attn_decoder,
        shard_engram_wkv=shard_engram_wkv,
        split_experts_bin=split_experts_bin,
        raw_experts=raw_experts,
        expert_order_path=expert_order_path,
        only_layers=only_layers,
        use_scale_hybrid=use_scale_hybrid,
        dry_run=dry_run,
        verbose=verbose,
        emit_manifest=False,
    )


def pack_all_ranks(
    model_dir: str,
    out_dir: str,
    world_size: int = 4,
    replicate_shared: bool = False,
    only_layers: Optional[Set[int]] = None,
    dry_run: bool = False,
    shard_embed: bool = False,
    use_scale_hybrid: bool = True,
    verbose: bool = True,
    *,
    shard_vision: bool = False,
    shard_wo_b: bool = False,
    shard_attn_decoder: bool = False,
    shard_engram_wkv: bool = False,
    split_experts_bin: Optional[bool] = None,
    raw_experts: bool = False,
    expert_order_path: Optional[str] = None,
) -> Dict[str, object]:
    """Pack rank0.ds41 .. rank{world_size-1}.ds41 + pack_manifest.json in ONE sequential pass."""
    _check_shard_vision(shard_vision, world_size)  # before the output directory exists
    _check_even_sharding_flags(world_size, shard_wo_b, shard_attn_decoder, shard_engram_wkv)
    ranks = list(range(world_size))
    out_paths = {r: os.path.join(out_dir, f"rank{r}.ds41") for r in ranks}
    if not dry_run:
        os.makedirs(out_dir, exist_ok=True)
    res = _stream_pack_ranks(
        model_dir=model_dir,
        ranks=ranks,
        out_paths=out_paths,
        world_size=world_size,
        replicate_shared=replicate_shared,
        shard_embed=shard_embed,
        shard_vision=shard_vision,
        shard_wo_b=shard_wo_b,
        shard_attn_decoder=shard_attn_decoder,
        shard_engram_wkv=shard_engram_wkv,
        split_experts_bin=split_experts_bin,
        raw_experts=raw_experts,
        expert_order_path=expert_order_path,
        only_layers=only_layers,
        use_scale_hybrid=use_scale_hybrid,
        dry_run=dry_run,
        verbose=verbose,
        emit_manifest=True,
    )
    if not dry_run:
        manifest = res["manifest"]
        manifest_path = os.path.join(out_dir, "pack_manifest.json")
        tmp_path = f"{manifest_path}.tmp.{os.getpid()}"
        fd_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            fd_flags |= os.O_NOFOLLOW
        mfd = os.open(tmp_path, fd_flags, 0o644)
        try:
            with os.fdopen(mfd, "w", encoding="utf-8") as mf:
                json.dump(manifest, mf, indent=2, sort_keys=False)
                mf.write("\n")
                mf.flush()
                os.fsync(mf.fileno())
            os.replace(tmp_path, manifest_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        res["manifest_path"] = manifest_path
    return res


def main():
    ap = argparse.ArgumentParser(
        description="Streaming DeepSeek-V4.1-Flash-1214 packer (one to four ranks) -> 64 KiB O_DIRECT rank{r}.ds41"
    )
    ap.add_argument("--model-dir", required=True, help="Directory containing model.safetensors.index.json & shards")
    ap.add_argument("--out", default="build/rank0.ds41", help="Output .ds41 file (single-rank mode)")
    ap.add_argument("--out-dir", default="", help="Output directory for --all-ranks (writes rank0..N-1.ds41 + pack_manifest.json)")
    ap.add_argument("--all-ranks", action="store_true", help="Write all ranks simultaneously in one sequential read pass")
    ap.add_argument("--rank", type=int, default=0, help="TP rank (single-rank mode)")
    ap.add_argument("--world-size", type=int, default=4, help="TP world size: 1, 2, 3, or 4 (default: 4)")
    ap.add_argument("--replicate-shared", action="store_true", help="Replicate shared experts instead of TP sharding")
    ap.add_argument("--shard-embed", action="store_true", help="Row-shard embed.weight across TP ranks (+0.62..0.99 GiB/rank)")
    ap.add_argument("--shard-vision", action="store_true", help="TP4-only: shard ViT + 3x3 aligner weights across 4 ranks (-693 MiB/rank for DS41_VISION_TP)")
    ap.add_argument("--shard-wo-b", action="store_true", help="Column-shard attn.wo_b across even TP ranks (-0.806 GiB/rank at TP2)")
    ap.add_argument("--shard-attn-decoder", action="store_true", help="TP-shard decoder L20..39 and DSpark mtp.* attn.{wq_b,wo_a,wo_b,attn_sink} across even ranks")
    ap.add_argument("--shard-engram-wkv", action="store_true", help="Row-shard layers.{1,14}.engram.wkv across even TP ranks (-0.151 GiB/rank at TP2)")
    split = ap.add_mutually_exclusive_group()
    split.add_argument("--split-experts-bin", dest="split_experts_bin", action="store_true", default=None, help="Write target layers.*.ffn.experts.* to contiguous 8.6 MiB (TP=2) / 17.3 MiB (TP=1) aligned rank{r}.experts.bin (DS41EXPB). Default: on for --world-size 1 and 2, off for 3 and 4")
    split.add_argument("--no-split-experts-bin", dest="split_experts_bin", action="store_false", help="Keep routed experts inside rank{r}.ds41")
    ap.add_argument("--raw-experts", action="store_true", help="Write raw expert blobs instead of compact ones (packed scales, 4 %% smaller). For development builds from before v0.19.0")
    ap.add_argument("--expert-order", default="", help="Optional DS41ORD1 binary or JSON per-layer frequency order for --split-experts-bin")
    ap.add_argument("--no-scale-hybrid", action="store_true", help="Disable hybrid 1b/2b UE8M0 scale coding")
    ap.add_argument("--layers", default="", help="Comma-separated layer IDs for partial pack (e.g. 0,1,2)")
    ap.add_argument("--dry-run", action="store_true", help="Audit tensor counts/sizes without writing pack files")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-shard progress logs on stderr")
    args = ap.parse_args()

    only = {int(x) for x in args.layers.split(",") if x.strip()} if args.layers else None
    use_scale_hybrid = not args.no_scale_hybrid
    expert_order_path = args.expert_order or None

    if args.all_ranks:
        if not args.out_dir and not args.dry_run:
            ap.error("--all-ranks requires --out-dir DIR")
        out_dir = args.out_dir or f"build/ds41-pack-tp{args.world_size}"
        res = pack_all_ranks(
            model_dir=args.model_dir,
            out_dir=out_dir,
            world_size=args.world_size,
            replicate_shared=args.replicate_shared,
            only_layers=only,
            dry_run=args.dry_run,
            shard_embed=args.shard_embed,
            shard_vision=args.shard_vision,
            shard_wo_b=args.shard_wo_b,
            shard_attn_decoder=args.shard_attn_decoder,
            shard_engram_wkv=args.shard_engram_wkv,
            split_experts_bin=args.split_experts_bin,
            raw_experts=args.raw_experts,
            expert_order_path=expert_order_path,
            use_scale_hybrid=use_scale_hybrid,
            verbose=not args.quiet,
        )
    else:
        out_path = os.path.join(args.out_dir, f"rank{args.rank}.ds41") if args.out_dir else args.out
        res = pack_model(
            model_dir=args.model_dir,
            out_path=out_path,
            rank=args.rank,
            world_size=args.world_size,
            replicate_shared=args.replicate_shared,
            only_layers=only,
            dry_run=args.dry_run,
            shard_embed=args.shard_embed,
            shard_vision=args.shard_vision,
            shard_wo_b=args.shard_wo_b,
            shard_attn_decoder=args.shard_attn_decoder,
            shard_engram_wkv=args.shard_engram_wkv,
            split_experts_bin=args.split_experts_bin,
            raw_experts=args.raw_experts,
            expert_order_path=expert_order_path,
            use_scale_hybrid=use_scale_hybrid,
            verbose=not args.quiet,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
