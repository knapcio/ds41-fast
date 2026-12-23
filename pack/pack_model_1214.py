"""Full TP4 DeepSeek-V4.1-Flash-1214 Model Packer -> 64 KiB O_DIRECT rank{r}.ds41.

Features:
  - Constant-RAM (< 256 MiB peak, well under 2 GiB) streaming packer via StreamingPackWriter.
  - Resolves every tensor dynamically via model.safetensors.index.json weight_map
    (natively handles 1214's co-sharded ViT layout in shards #03..#34).
  - Supports `--all-ranks --out-dir DIR` to write `rank0.ds41 .. rank3.ds41` +
    `pack_manifest.json` in ONE single sequential read pass over shards #01..#46.
  - Applies exact TP4 column/row sharding for rank r in [0..world_size-1]:
      * Routed experts w1/w3 (.weight & .scale): row-sharded [2304 -> 576]
      * Routed experts w2 (.weight & .scale):    col-sharded [1152 -> 288] / scale [72 -> 18]
      * Shared experts (.weight & .scale):       row/col-sharded (or replicated when --replicate-shared)
      * head.weight:                             row-sharded [129280 -> 32320]
                                                 (--world-size 3: 43104 / 43104 / 43072)
      * embed.weight:                            replicated by default, or row-sharded with --shard-embed
      * ViT + 3x3 aligner:                       replicated by default, or TP4-sharded with --shard-vision (+693 MiB/rank)
      * Attention, mHC, norms, router, small Engram projections: replicated
  - Excludes the 203 GB Engram tables (kept external on NVMe for QD=12 io_uring prefetch;
    split separately with pack/export_aux_tables_1214.py --split-engram).
  - Supports --dry-run (exact audit from index.json without reading tensor data)
    and --layers 0,1,2 for partial bringup packing.
"""

import argparse
import hashlib
import json
import os
import resource
import struct
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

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


def is_external_engram_table(name: str) -> bool:
    # Exact 203 GB external NVMe Engram tables (layers.1 & layers.14 .engram.embed.{weight,scale});
    # small engram q_weight/k_weight/wkv projections stay resident in rank{r}.ds41!
    return ".engram.embed." in name


def tp4_shard_policy(
    name: str,
    replicate_shared: bool = False,
    shard_embed: bool = False,
    shard_vision: bool = False,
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


def _check_shard_vision(shard_vision: bool, world_size: int) -> None:
    if shard_vision and world_size != 4:
        raise ValueError(
            f"--shard-vision needs world_size=4, got {world_size}: the engine loads sharded vision weights on "
            "four ranks only. Pack without it, vision then runs on rank 0"
        )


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
) -> Tuple[List[Tuple[str, int, List[Tuple[str, str, List[int], int, int, str]]]], int, int]:
    """Read ONLY JSON headers of selected shards to get exact tensor count and sequential I/O plan."""
    plan: List[Tuple[str, int, List[Tuple[str, str, List[int], int, int, str]]]] = []
    total_tensors = 0
    est_rank_bytes = 0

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
            est_rank_bytes += rank_nbytes
            items.append((name, dt, sh, b0, b1, pol))

        # Strictly sequential file-offset ordering within each shard (maximizes NVMe throughput)
        items.sort(key=lambda it: (it[3], it[0]))
        total_tensors += len(items)
        plan.append((shard, base, items))

    return plan, total_tensors, est_rank_bytes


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
) -> Dict[str, object]:
    _check_shard_vision(shard_vision, world_size)
    t0 = time.perf_counter()
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path, "rb") as f:
        idx_bytes = f.read()
    ckpt_sha = hashlib.sha256(idx_bytes).digest()
    idx = json.loads(idx_bytes.decode("utf-8"))
    wm: Dict[str, str] = idx["weight_map"]
    cosharded_vit = dp.detect_1214_cosharded_vit(wm)

    by_shard, skipped_engram = _select_tensors_by_shard(wm, only_layers=only_layers)

    if dry_run:
        res: Dict[str, object] = {
            "ranks": list(ranks),
            "rank": ranks[0] if len(ranks) == 1 else list(ranks),
            "world_size": world_size,
            "cosharded_vit_1214": cosharded_vit,
            "shard_embed": shard_embed,
            "shard_vision": shard_vision,
            "replicate_shared": replicate_shared,
            "shards_touched": len(by_shard),
            "tensors_selected": sum(len(v) for v in by_shard.values()),
            "engram_tables_external": skipped_engram,
        }
        # If all shards exist locally, include exact pre-scan byte estimate too (still zero payload read!)
        if all(os.path.exists(os.path.join(model_dir, s)) for s in by_shard):
            _, exact_tensors, est_rank_bytes = _prescan_shards(
                model_dir, by_shard, world_size, replicate_shared, shard_embed, shard_vision
            )
            res["tensors_packable"] = exact_tensors
            res["est_logical_bytes_per_rank"] = est_rank_bytes
            res["est_logical_gib_per_rank"] = round(est_rank_bytes / (1024.0 ** 3), 3)
        return res

    plan, total_tensors, est_rank_bytes = _prescan_shards(
        model_dir, by_shard, world_size, replicate_shared, shard_embed, shard_vision
    )
    if verbose:
        print(
            f"[PACK] Pre-scan complete: {len(plan)} shards, {total_tensors} tensors/rank, "
            f"~{est_rank_bytes / (1024.0 ** 3):.2f} GiB logical/rank, "
            f"ranks={list(ranks)}/{world_size}, shard_embed={shard_embed}, "
            f"shard_vision={shard_vision}, cosharded_vit={cosharded_vit}, numpy={_HAS_NUMPY}",
            file=sys.stderr,
        )

    writers: Dict[int, dp.StreamingPackWriter] = {}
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

        sorted_ranks = sorted(ranks)
        for s_idx, (shard, base, items) in enumerate(plan, start=1):
            spath = os.path.join(model_dir, shard)
            with open(spath, "rb") as f:
                for name, dt, sh, b0, b1, pol in items:
                    nbytes = b1 - b0
                    elem_b = DTYPE_ELEM_BYTES[dt]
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
            rank_stats[r] = st
    finally:
        for w in writers.values():
            w.close()

    elapsed = time.perf_counter() - t0
    if len(ranks) == 1:
        r0 = ranks[0]
        out_stats = dict(rank_stats[r0])
        out_stats["cosharded_vit_1214"] = cosharded_vit
        out_stats["engram_tables_external"] = skipped_engram
        out_stats["shard_embed"] = shard_embed
        out_stats["shard_vision"] = shard_vision
        out_stats["replicate_shared"] = replicate_shared
        out_stats["elapsed_sec"] = round(elapsed, 2)
        out_stats["peak_rss_mib"] = round(_peak_rss_mib(), 1)
        return out_stats

    # Multi-rank summary + deterministic manifest
    digest_h = hashlib.sha256()
    ranks_list = []
    for r in sorted(ranks):
        st = rank_stats[r]
        digest_h.update(str(st["table_sha256"]).encode("ascii"))
        ranks_list.append(st)

    manifest = {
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
        only_layers=only_layers,
        use_scale_hybrid=use_scale_hybrid,
        dry_run=dry_run,
        verbose=verbose,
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
) -> Dict[str, object]:
    """Pack rank0.ds41 .. rank{world_size-1}.ds41 + pack_manifest.json in ONE sequential pass."""
    _check_shard_vision(shard_vision, world_size)  # before the output directory exists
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
        only_layers=only_layers,
        use_scale_hybrid=use_scale_hybrid,
        dry_run=dry_run,
        verbose=verbose,
    )
    if not dry_run:
        manifest = res["manifest"]
        manifest_path = os.path.join(out_dir, "pack_manifest.json")
        tmp_path = manifest_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2, sort_keys=False)
            mf.write("\n")
        os.replace(tmp_path, manifest_path)
        res["manifest_path"] = manifest_path
    return res


def main():
    ap = argparse.ArgumentParser(
        description="Streaming TP4 DeepSeek-V4.1-Flash-1214 packer -> 64 KiB O_DIRECT rank{r}.ds41"
    )
    ap.add_argument("--model-dir", required=True, help="Directory containing model.safetensors.index.json & shards")
    ap.add_argument("--out", default="build/rank0.ds41", help="Output .ds41 file (single-rank mode)")
    ap.add_argument("--out-dir", default="", help="Output directory for --all-ranks (writes rank0..N-1.ds41 + pack_manifest.json)")
    ap.add_argument("--all-ranks", action="store_true", help="Write all ranks simultaneously in one sequential read pass")
    ap.add_argument("--rank", type=int, default=0, help="TP rank (single-rank mode)")
    ap.add_argument("--world-size", type=int, default=4, help="TP world size (default: 4)")
    ap.add_argument("--replicate-shared", action="store_true", help="Replicate shared experts instead of TP sharding")
    ap.add_argument("--shard-embed", action="store_true", help="Row-shard embed.weight across TP ranks (+0.993 GB/rank for ShardedEmbed)")
    ap.add_argument("--shard-vision", action="store_true", help="TP-shard ViT + 3x3 aligner weights across TP ranks (+693 MiB/rank for DS41_VISION_TP)")
    ap.add_argument("--no-scale-hybrid", action="store_true", help="Disable hybrid 1b/2b UE8M0 scale coding")
    ap.add_argument("--layers", default="", help="Comma-separated layer IDs for partial pack (e.g. 0,1,2)")
    ap.add_argument("--dry-run", action="store_true", help="Audit tensor counts/sizes without writing pack files")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-shard progress logs on stderr")
    args = ap.parse_args()

    only = {int(x) for x in args.layers.split(",") if x.strip()} if args.layers else None
    use_scale_hybrid = not args.no_scale_hybrid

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
            use_scale_hybrid=use_scale_hybrid,
            verbose=not args.quiet,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
