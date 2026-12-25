#!/usr/bin/env python3
"""Converts the routed experts of a W=1 or W=2 pack to the compact form, in a new directory.

    python3 pack/compact_experts.py ~/models/ds41-pack-tp1 ~/models/ds41-pack-tp1-compact

A compact rank{r}.experts.bin is 4 % smaller, so a missing expert arrives 4 % sooner. Its weights are the same bytes, its
scales are packed without loss (include/ds41_tp2_compact_slot.hpp). The packer writes this form by itself; this script is
for packs that exist already.

Stop the server first, the workers need a few GB of memory. The source is only read. After writing, every expert is read
back from the drive and unpacked, and its SHA-256 must be the one that the source file lists. Only then the new file gets
its name. The other files of the pack are hard links, or copies if the new directory is on another file system. Needs
free space for the new experts file: 278 GB with one Spark, 139 GB per rank with two.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_model_1214 as pm  # noqa: E402


class ExpertsFile:
    """Header and table of a DS41EXPB file. The blobs are not read."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            head = f.read(pm.EXPERTS_BIN_HDR_SIZE)
            if len(head) != pm.EXPERTS_BIN_HDR_SIZE or head[:8] != pm.EXPERTS_BIN_MAGIC:
                raise ValueError(f"{path} is not a DS41EXPB file")
            h = struct.unpack(pm.EXPERTS_BIN_HDR_FMT, head)
            self.rank, self.world_size, self.flags = h[2], h[3], h[4]
            self.num_layers, self.per_layer, self.hidden, self.inter = h[5:9]
            self.stride, self.payload, self.data_off = h[9], h[10], h[18]
            self.checkpoint_sha, self.order_sha = h[20], h[21]
            self.compact = (self.flags & pm.EXPERTS_BIN_FLAG_COMPACT) != 0
            f.seek(h[17])
            table = f.read(self.count * pm.EXPERTS_BIN_ENTRY_SIZE)
        size = os.path.getsize(path)
        if h[1] != pm.EXPERTS_BIN_VERSION or size != h[19] or size != self.data_off + self.count * self.stride:
            raise ValueError(f"{path} is damaged or incomplete: {size} bytes, its header says {h[19]}")
        # (layer_id, expert_id, disk_slot, flags, byte_offset, payload_bytes, sha256) per blob, in file order
        self.entries = list(struct.iter_unpack(pm.EXPERTS_BIN_ENTRY_FMT, table))
        self.layout = pm.compute_experts_bin_layout(self.hidden, self.inter, self.compact)

    @property
    def count(self) -> int:
        return self.num_layers * self.per_layer


def _pread(fd: int, size: int, off: int) -> bytes:
    parts = []
    while size > 0:
        part = os.pread(fd, size, off)
        if not part:
            raise OSError("unexpected end of file")
        parts.append(part)
        size, off = size - len(part), off + len(part)
    return parts[0] if len(parts) == 1 else b"".join(parts)


def _drop_cache(fd: int, off: int, size: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, off, size, os.POSIX_FADV_DONTNEED)


# Per worker process: the two files and the layouts of a raw and a compact blob.
_W: Dict[str, object] = {}


def _worker_init(src_path: str, dst_path: str, raw: Dict[str, int], cmp: Dict[str, int]) -> None:
    _W.update(src=os.open(src_path, os.O_RDONLY), dst=os.open(dst_path, os.O_RDWR), raw=raw, cmp=cmp)


def _part(blob: bytes, layout: Dict[str, int], name: str) -> bytes:
    return blob[layout["off_" + name] : layout["off_" + name] + layout[name + "_bytes"]]


def _convert(job: Tuple[int, int, int, bytes]) -> Tuple[int, bytes]:
    index, src_off, dst_off, sha = job
    raw, cmp = _W["raw"], _W["cmp"]
    blob = _pread(_W["src"], raw["payload_bytes"], src_off)
    _drop_cache(_W["src"], src_off, len(blob))
    if hashlib.sha256(blob).digest() != sha:
        raise ValueError(f"the source is damaged: wrong SHA-256 for the expert at offset {src_off}")
    scales = pm.pack_expert_scales(_part(blob, raw, "s1"), _part(blob, raw, "s3"), _part(blob, raw, "s2"), cmp)
    out = b"".join((_part(blob, raw, "w1"), _part(blob, raw, "w3"), scales, _part(blob, raw, "w2")))
    assert len(out) == cmp["payload_bytes"]
    done = 0
    while done < len(out):
        done += os.pwrite(_W["dst"], out[done:] if done else out, dst_off + done)
    return index, hashlib.sha256(out).digest()


def _verify(job: Tuple[int, int, bytes, bytes]) -> int:
    index, dst_off, sha, raw_sha = job
    raw, cmp = _W["raw"], _W["cmp"]
    blob = _pread(_W["dst"], cmp["payload_bytes"], dst_off)
    _drop_cache(_W["dst"], dst_off, len(blob))
    if hashlib.sha256(blob).digest() != sha:
        raise ValueError(f"the drive returned other bytes than were written at offset {dst_off}")
    s1, s3, s2 = pm.unpack_expert_scales(blob[cmp["off_s1"] : cmp["off_w2"]], cmp)
    h = hashlib.sha256()
    for piece in (_part(blob, raw, "w1"), _part(blob, raw, "w3"), s1, s3, bytes(raw["off_w2"] - raw["w13_raw_end"]),
                  _part(blob, cmp, "w2"), s2):
        h.update(piece)
    if h.digest() != raw_sha:
        raise ValueError(f"the expert at offset {dst_off} does not unpack to the original")
    return index


def _run(pool, what: str, fn, jobs: List[tuple], blob_bytes: int, on_done, after_batch, limit: float) -> None:
    """Runs the jobs in batches of one layer, so that written data reaches the drive at a steady pace."""
    t0, done, batch, shown = time.monotonic(), 0, 384, 0.0
    for at in range(0, len(jobs), batch):
        for res in pool.imap_unordered(fn, jobs[at : at + batch], chunksize=2):
            on_done(res)
            done += 1
        after_batch(jobs[at], jobs[min(at + batch, len(jobs)) - 1])
        dt = time.monotonic() - t0
        if limit > 0.0 and done * blob_bytes / 1e9 / limit > dt:
            time.sleep(done * blob_bytes / 1e9 / limit - dt)
            dt = time.monotonic() - t0
        if dt < shown + 10.0 and done < len(jobs):
            continue
        shown, left = dt, dt / done * (len(jobs) - done)
        print(f"  {what} {done}/{len(jobs)} experts, {done * blob_bytes / dt / 1e9:.1f} GB/s, {left / 60:.1f} min left",
              file=sys.stderr, flush=True)


def convert_experts(src_path: str, out_path: str, jobs: int, limit: float = 0.0) -> Dict[str, object]:
    src = ExpertsFile(src_path)
    if src.compact:
        raise ValueError(f"{src_path} is already compact")
    if not pm.has_compact_experts(src.hidden, src.inter):
        raise ValueError(f"{src_path}: experts of {src.inter} columns have no compact form (only W=1 and W=2)")
    if os.path.exists(out_path):
        raise ValueError(f"{out_path} exists already")

    cmp = pm.compute_experts_bin_layout(src.hidden, src.inter, True)
    need = src.data_off + src.count * cmp["blob_stride_bytes"]
    out_dir = os.path.dirname(os.path.abspath(out_path))
    free = shutil.disk_usage(out_dir).free
    if free < need + (2 << 30):
        raise ValueError(f"{out_dir} has {free / 1e9:.0f} GB free, the new file needs {need / 1e9:.0f} GB")

    pm.verify_experts_bin(src_path, verify_sha256=False)  # the table: _convert trusts its offsets
    layer_ids = [src.entries[i][0] for i in range(0, src.count, src.per_layer)]
    order = {lid: [e[1] for e in src.entries[i * src.per_layer : (i + 1) * src.per_layer]] for i, lid in enumerate(layer_ids)}
    part_path = out_path + ".partial"
    writer = pm.SplitExpertsBinWriter(
        out_path=part_path, rank=src.rank, world_size=src.world_size, layer_ids=layer_ids, order_map=order,
        hidden_size=src.hidden, inter_rank=src.inter, checkpoint_sha256=src.checkpoint_sha, order_sha256=src.order_sha,
        custom_sorted=(src.flags & pm.EXPERTS_BIN_FLAG_SORTED) != 0, compact=True,
    )
    offsets = writer.blob_offsets()
    digests: List[Optional[bytes]] = [None] * src.count
    fd = os.open(part_path, os.O_RDWR)
    try:
        with mp.Pool(jobs, _worker_init, (src_path, part_path, src.layout, cmp)) as pool:
            def store(res: Tuple[int, bytes]) -> None:
                digests[res[0]] = res[1]

            def flush(first: tuple, last: tuple) -> None:
                os.fsync(fd)
                _drop_cache(fd, first[2], last[2] + cmp["blob_stride_bytes"] - first[2])

            _run(pool, "converted", _convert, [(i, e[4], offsets[i], e[6]) for i, e in enumerate(src.entries)],
                 src.stride, store, flush, limit)
            _run(pool, "verified", _verify, [(i, offsets[i], digests[i], e[6]) for i, e in enumerate(src.entries)],
                 cmp["blob_stride_bytes"], lambda _i: None, lambda _a, _b: None, limit)
        writer.set_digests(digests)  # type: ignore[arg-type]
        stats = writer.finalize()
        os.fsync(fd)
    finally:
        os.close(fd)
        writer.close()
    os.rename(part_path, out_path)
    pm.verify_experts_bin(out_path, verify_sha256=False)
    stats["filename"] = os.path.basename(out_path)
    return stats


def _link_or_copy(src: str, dst: str) -> str:
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst + ".partial")
        os.rename(dst + ".partial", dst)
        return "copied"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack_dir", help="existing pack directory, only read")
    ap.add_argument("out_dir", help="new directory for the compact pack")
    ap.add_argument("--experts-only", action="store_true", help="write only the experts file, without the rest of the pack")
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (default: one per CPU core)")
    ap.add_argument("--limit-gbps", type=float, default=0.0, help="convert at most this many GB per second")
    args = ap.parse_args()

    src_dir, out_dir = os.path.realpath(args.pack_dir), os.path.realpath(args.out_dir)
    if out_dir == src_dir:
        ap.error("out_dir must be a new directory, the pack itself stays as it is")
    names = sorted(n for n in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, n)))
    experts = [n for n in names if n.endswith(".experts.bin")]
    if not experts:
        ap.error(f"{src_dir} has no rank<r>.experts.bin (only packs for one or two Sparks have one)")
    os.makedirs(out_dir, exist_ok=True)
    for name in experts:
        print(f"{name}:", file=sys.stderr)
        st = convert_experts(os.path.join(src_dir, name), os.path.join(out_dir, name),
                             args.jobs or os.cpu_count() or 1, args.limit_gbps)
        print(f"{name}: {st['num_experts']} experts, {st['total_file_bytes'] / 1e9:.1f} GB, every one verified")
    if not args.experts_only:
        # The manifest stays as it is: it names the checkpoint and is the same on all ranks.
        for name in names:
            if name in experts or name.endswith(".partial"):
                continue
            print(f"{name}: {_link_or_copy(os.path.join(src_dir, name), os.path.join(out_dir, name))}")


if __name__ == "__main__":
    main()
