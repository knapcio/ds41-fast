#!/usr/bin/env python3
"""
scripts/rebalance_engram_shards.py — Pass 18B Zero-Loss Balanced Engram Shard Rebalancer

Converts contiguous V1 `engram_L{lid}_rank{0..3}.bin` shards (4 KiB packed pages,
15 x 264 B rows/page, headerless) into Balanced Head-to-Rank V2 (`DS41ENG2`) shards
where `owner(head_flat) = head_flat % 4`:
  - Rank 0: heads {0, 4} (2-gram), {8, 12} (3-gram), {16, 20} (4-gram)
  - Rank 1: heads {1, 5} (2-gram), {9, 13} (3-gram), {17, 21} (4-gram)
  - Rank 2: heads {2, 6} (2-gram), {10, 14} (3-gram), {18, 22} (4-gram)
  - Rank 3: heads {3, 7} (2-gram), {11, 15} (3-gram), {19, 23} (4-gram)

Eliminates the 4.85x Rank-3 NVMe straggler measured on live 4-Spark clusters
while remaining 100% lossless (0-byte diff per row) and backward-compatible
(headerless V1 shards continue working unmodified).

Usage:
  python3 scripts/rebalance_engram_shards.py --input-dir /path/to/v1 --output-dir /path/to/v2 --verify
  python3 scripts/rebalance_engram_shards.py --input-dir /path/to/shards --in-place --verify
  python3 scripts/rebalance_engram_shards.py --self-test
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import List, Sequence, Tuple

PAGE_BYTES = 4096
ROW_BYTES = 264
ROWS_PER_PAGE = 15
NUM_HEADS = 24
HEADS_PER_ORDER = 8
WORLD_SIZE = 4

ENGRAM_LAYERS = (1, 14)
ENGRAM_VOCAB = 16000000
ENGRAM_TABLE_SIZE = {1: 384006168, 14: 384016682}

MAGIC_V2 = b"DS41ENG2"
VERSION_V2 = 2
FLAG_HEAD_MOD_W = 1
HEAD_NOT_OWNED = (1 << 64) - 1
HEADER_DIGEST_OFF = 656


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def compute_layer_head_layout(vocab: int = ENGRAM_VOCAB) -> dict[int, Tuple[List[int], List[int], int]]:
    """Exact mirror of ExternalEngramStore::init_hash_constants() in src/ds41_engine.cu."""
    seen: set[int] = set()
    result: dict[int, Tuple[List[int], List[int], int]] = {}
    for lid in ENGRAM_LAYERS:
        primes: List[int] = []
        offsets: List[int] = []
        offset_acc = 0
        for _ord in range(3):
            cand = vocab - 1
            for _h in range(HEADS_PER_ORDER):
                cand += 1
                while (not is_prime(cand)) or (cand in seen):
                    cand += 1
                seen.add(cand)
                primes.append(cand)
                offsets.append(offset_acc)
                offset_acc += cand
        result[lid] = (primes, offsets, offset_acc)
    return result


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h


def encode_header_v2(
    layer_id: int,
    rank: int,
    world_size: int,
    head_owner: Sequence[int],
    head_global_start: Sequence[int],
    head_num_rows: Sequence[int],
    head_local_start: Sequence[int],
    total_rows: int,
    local_rows: int,
) -> bytes:
    assert len(head_owner) == NUM_HEADS
    assert len(head_global_start) == NUM_HEADS
    assert len(head_num_rows) == NUM_HEADS
    assert len(head_local_start) == NUM_HEADS

    buf = bytearray(PAGE_BYTES)
    buf[0:8] = MAGIC_V2
    struct.pack_into(
        "<IIIIIIQQQ",
        buf,
        8,
        VERSION_V2,
        FLAG_HEAD_MOD_W,
        layer_id,
        rank,
        world_size,
        NUM_HEADS,
        total_rows,
        local_rows,
        PAGE_BYTES,
    )
    buf[56:80] = bytes(head_owner)
    struct.pack_into("<24Q", buf, 80, *head_global_start)
    struct.pack_into("<24Q", buf, 272, *head_num_rows)
    struct.pack_into("<24Q", buf, 464, *head_local_start)
    digest = fnv1a_64(bytes(buf[:HEADER_DIGEST_OFF]))
    struct.pack_into("<Q", buf, HEADER_DIGEST_OFF, digest)
    return bytes(buf)


def decode_header_v2(page0: bytes) -> dict | None:
    if len(page0) < PAGE_BYTES or page0[:8] != MAGIC_V2:
        return None
    stored_digest = struct.unpack_from("<Q", page0, HEADER_DIGEST_OFF)[0]
    if stored_digest != fnv1a_64(page0[:HEADER_DIGEST_OFF]):
        return None
    version, flags, layer_id, rank, world_size, num_heads, total_rows, local_rows, data_off = struct.unpack_from(
        "<IIIIIIQQQ", page0, 8
    )
    head_owner = list(page0[56:80])
    head_global_start = list(struct.unpack_from("<24Q", page0, 80))
    head_num_rows = list(struct.unpack_from("<24Q", page0, 272))
    head_local_start = list(struct.unpack_from("<24Q", page0, 464))
    return {
        "version": version,
        "flags": flags,
        "layer_id": layer_id,
        "rank": rank,
        "world_size": world_size,
        "num_heads": num_heads,
        "total_rows": total_rows,
        "local_rows": local_rows,
        "data_offset_bytes": data_off,
        "head_owner": head_owner,
        "head_global_start": head_global_start,
        "head_num_rows": head_num_rows,
        "head_local_start": head_local_start,
        "header_digest": stored_digest,
    }


class Packed4kRowReader:
    """Streaming reader over 4 KiB packed-page Engram shard files."""

    def __init__(self, path: Path, data_offset_bytes: int = 0, page_chunk: int = 4096):
        self.path = path
        self.data_offset_bytes = data_offset_bytes
        self.page_chunk = page_chunk
        self.fp = open(path, "rb")

    def close(self) -> None:
        self.fp.close()

    def iter_row_range(self, start_local_row: int, num_rows: int):
        """Yields exact 264 B row payloads in [start_local_row, start_local_row + num_rows)."""
        if num_rows <= 0:
            return
        first_page = start_local_row // ROWS_PER_PAGE
        end_row = start_local_row + num_rows
        last_page = (end_row - 1) // ROWS_PER_PAGE

        cur_page = first_page
        while cur_page <= last_page:
            n_pages = min(self.page_chunk, last_page - cur_page + 1)
            self.fp.seek(self.data_offset_bytes + cur_page * PAGE_BYTES)
            raw = self.fp.read(n_pages * PAGE_BYTES)
            if len(raw) < n_pages * PAGE_BYTES:
                raise IOError(f"Short read on {self.path} at page {cur_page}: got {len(raw)} bytes")
            mv = memoryview(raw)
            for p_rel in range(n_pages):
                p_abs = cur_page + p_rel
                row_base = p_abs * ROWS_PER_PAGE
                slot_lo = max(0, start_local_row - row_base)
                slot_hi = min(ROWS_PER_PAGE, end_row - row_base)
                page_off = p_rel * PAGE_BYTES
                for slot in range(slot_lo, slot_hi):
                    off = page_off + slot * ROW_BYTES
                    yield mv[off : off + ROW_BYTES]
            cur_page += n_pages


class Packed4kRowWriter:
    """Streaming writer producing 4 KiB packed-page Engram V2 shards."""

    def __init__(self, path: Path, header_page: bytes, flush_pages: int = 4096):
        self.path = path
        self.fp = open(path, "wb")
        self.fp.write(header_page)
        self.flush_pages = flush_pages
        self.page_buf = bytearray(PAGE_BYTES)
        self.slot = 0
        self.out_buf = bytearray()
        self.rows_written = 0

    def write_row(self, row264: memoryview | bytes) -> None:
        off = self.slot * ROW_BYTES
        self.page_buf[off : off + ROW_BYTES] = row264
        self.slot += 1
        self.rows_written += 1
        if self.slot == ROWS_PER_PAGE:
            self.out_buf.extend(self.page_buf)
            self.page_buf[:] = b"\x00" * PAGE_BYTES
            self.slot = 0
            if len(self.out_buf) >= self.flush_pages * PAGE_BYTES:
                self.fp.write(self.out_buf)
                self.out_buf.clear()

    def close(self) -> None:
        if self.slot > 0:
            self.out_buf.extend(self.page_buf)
            self.slot = 0
        if self.out_buf:
            self.fp.write(self.out_buf)
            self.out_buf.clear()
        self.fp.flush()
        os.fsync(self.fp.fileno())
        self.fp.close()


def rebalance_layer(
    layer_id: int,
    input_dir: Path,
    output_dir: Path,
    head_num_rows: Sequence[int],
    head_global_start: Sequence[int],
    total_rows: int,
    in_place: bool = False,
    verify: bool = False,
    world_size: int = WORLD_SIZE,
) -> List[Path]:
    """Input and output have the same world size; the V1 shards must have been split for it."""
    if not 1 <= world_size <= WORLD_SIZE:
        raise ValueError(f"Unsupported world_size={world_size}; expected 1..{WORLD_SIZE}")
    in_paths = [input_dir / f"engram_L{layer_id}_rank{r}.bin" for r in range(world_size)]
    for p in in_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing input shard: {p}")
        with open(p, "rb") as f:
            hdr = decode_header_v2(f.read(PAGE_BYTES))
            if hdr is not None:
                raise ValueError(f"Input shard {p} is already DS41ENG2 V2 balanced!")

    part_rows = (total_rows + world_size - 1) // world_size
    v1_starts = [min(r * part_rows, total_rows) for r in range(world_size)]
    v1_ends = [min((r + 1) * part_rows, total_rows) for r in range(world_size)]

    head_owner = [h % world_size for h in range(NUM_HEADS)]
    out_paths: List[Path] = []
    tmp_paths: List[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    readers = [Packed4kRowReader(p, data_offset_bytes=0) for p in in_paths]
    writers: List[Packed4kRowWriter] = []
    rank_headers: List[dict] = []
    try:
        for r in range(world_size):
            head_local_start: List[int] = []
            local_acc = 0
            for h in range(NUM_HEADS):
                if head_owner[h] == r:
                    head_local_start.append(local_acc)
                    local_acc += head_num_rows[h]
                else:
                    head_local_start.append(HEAD_NOT_OWNED)
            hdr_bytes = encode_header_v2(
                layer_id=layer_id,
                rank=r,
                world_size=world_size,
                head_owner=head_owner,
                head_global_start=head_global_start,
                head_num_rows=head_num_rows,
                head_local_start=head_local_start,
                total_rows=total_rows,
                local_rows=local_acc,
            )
            final_p = output_dir / f"engram_L{layer_id}_rank{r}.bin"
            write_p = (output_dir / f"engram_L{layer_id}_rank{r}.bin.v2.tmp") if in_place else final_p
            out_paths.append(final_p)
            tmp_paths.append(write_p)
            writers.append(Packed4kRowWriter(write_p, hdr_bytes))
            rank_headers.append(decode_header_v2(hdr_bytes))

        # Stream each head h in ascending global order, splitting across V1 rank boundaries seamlessly.
        for h in range(NUM_HEADS):
            dst_rank = head_owner[h]
            w = writers[dst_rank]
            g_cur = head_global_start[h]
            g_end = g_cur + head_num_rows[h]
            while g_cur < g_end:
                src_rank = g_cur // part_rows
                seg_end = min(g_end, v1_ends[src_rank])
                local_start = g_cur - v1_starts[src_rank]
                count = seg_end - g_cur
                for row264 in readers[src_rank].iter_row_range(local_start, count):
                    w.write_row(row264)
                g_cur = seg_end

        for w in writers:
            w.close()

        if verify:
            v2_readers = [Packed4kRowReader(p, data_offset_bytes=PAGE_BYTES) for p in tmp_paths]
            try:
                for h in range(NUM_HEADS):
                    dst_rank = head_owner[h]
                    v2_iter = v2_readers[dst_rank].iter_row_range(
                        rank_headers[dst_rank]["head_local_start"][h], head_num_rows[h]
                    )
                    g_cur = head_global_start[h]
                    g_end = g_cur + head_num_rows[h]
                    while g_cur < g_end:
                        src_rank = g_cur // part_rows
                        seg_end = min(g_end, v1_ends[src_rank])
                        local_start = g_cur - v1_starts[src_rank]
                        count = seg_end - g_cur
                        for src_row in readers[src_rank].iter_row_range(local_start, count):
                            dst_row = next(v2_iter)
                            if src_row != dst_row:
                                raise AssertionError(
                                    f"Row mismatch on L{layer_id} head={h} global_row={g_cur}!"
                                )
                            g_cur += 1
            finally:
                for vr in v2_readers:
                    vr.close()

        if in_place:
            for tp, fp in zip(tmp_paths, out_paths):
                os.replace(tp, fp)
    finally:
        for rd in readers:
            rd.close()

    return out_paths


def run_self_test() -> None:
    # 1. Verify exact production prime totals match ds41_config.h!
    prod_layout = compute_layer_head_layout(ENGRAM_VOCAB)
    for lid, expected_tot in ENGRAM_TABLE_SIZE.items():
        primes, offsets, tot = prod_layout[lid]
        assert len(primes) == NUM_HEADS
        assert tot == expected_tot, f"L{lid} total_rows={tot} != expected {expected_tot}"
        # Verify 2+2+2 balance across all 4 ranks
        for r in range(WORLD_SIZE):
            owned = [h for h in range(NUM_HEADS) if (h % WORLD_SIZE) == r]
            assert len(owned) == 6
            ords = [h // HEADS_PER_ORDER for h in owned]
            assert ords == [0, 0, 1, 1, 2, 2], f"Rank {r} unbalanced orders: {ords}"
        # Three ranks: 8 heads each, two or three per n-gram order
        for r in range(3):
            ords = [h // HEADS_PER_ORDER for h in range(NUM_HEADS) if h % 3 == r]
            assert len(ords) == 8 and all(ords.count(o) in (2, 3) for o in range(3)), (r, ords)
        # Two ranks: 12 heads each, exact 4+4+4 per n-gram order
        for r in range(2):
            ords = [h // HEADS_PER_ORDER for h in range(NUM_HEADS) if h % 2 == r]
            assert len(ords) == 12 and ords == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], (r, ords)

    # 2. Synthetic V1 -> V2 end-to-end rebalance + 0-byte-diff verification + corruption check
    for world_size in (WORLD_SIZE, 3, 2):
        _self_test_rebalance(world_size)

    print(
        f"[rebalance_engram_shards] SELF-TEST PASS "
        f"(L1={ENGRAM_TABLE_SIZE[1]}, L14={ENGRAM_TABLE_SIZE[14]}, 2+2+2 / 4+4+4 balanced, 0-byte diff verified, "
        "world_size 4, 3, and 2)"
    )


def _self_test_rebalance(world_size: int) -> None:
    synth_layout = compute_layer_head_layout(vocab=32)
    with tempfile.TemporaryDirectory(prefix="ds41_engram_rebal_") as td:
        v1_dir = Path(td) / "v1"
        v2_dir = Path(td) / "v2"
        v1_dir.mkdir()
        for lid in ENGRAM_LAYERS:
            primes, offsets, tot = synth_layout[lid]
            part = (tot + world_size - 1) // world_size
            # Write synthetic V1 shards with unique deterministic bytes per global row
            for r in range(world_size):
                g0 = min(r * part, tot)
                g1 = min((r + 1) * part, tot)
                p = v1_dir / f"engram_L{lid}_rank{r}.bin"
                n_local = g1 - g0
                n_pages = (n_local + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
                blob = bytearray(n_pages * PAGE_BYTES)
                for loc_i in range(n_local):
                    gid = g0 + loc_i
                    pg = loc_i // ROWS_PER_PAGE
                    sl = loc_i % ROWS_PER_PAGE
                    off = pg * PAGE_BYTES + sl * ROW_BYTES
                    row = bytes(((gid * 131 + lid * 17 + b) & 0xFF) for b in range(ROW_BYTES))
                    blob[off : off + ROW_BYTES] = row
                p.write_bytes(blob)

            out_files = rebalance_layer(
                layer_id=lid,
                input_dir=v1_dir,
                output_dir=v2_dir,
                head_num_rows=primes,
                head_global_start=offsets,
                total_rows=tot,
                in_place=False,
                verify=True,
                world_size=world_size,
            )
            assert len(out_files) == world_size
            for r, of in enumerate(out_files):
                raw_p0 = of.read_bytes()[:PAGE_BYTES]
                hdr = decode_header_v2(raw_p0)
                assert hdr is not None
                assert hdr["layer_id"] == lid and hdr["rank"] == r and hdr["total_rows"] == tot
                assert hdr["world_size"] == world_size
                assert hdr["head_owner"] == [h % world_size for h in range(NUM_HEADS)]
                # Flip 1 bit in header and ensure digest rejects it
                bad = bytearray(raw_p0)
                bad[60] ^= 0x01
                assert decode_header_v2(bytes(bad)) is None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rebalance DS41 Engram shards from V1 contiguous to V2 head-mod-W.")
    ap.add_argument("--input-dir", type=Path, help="Directory containing V1 engram_L{1,14}_rank{0..W-1}.bin")
    ap.add_argument("--output-dir", type=Path, help="Output directory for V2 balanced shards")
    ap.add_argument("--in-place", action="store_true", help="Atomically replace V1 shards in --input-dir")
    ap.add_argument("--verify", action="store_true", help="Read back every row and assert 0-byte diff")
    ap.add_argument("--layers", type=int, nargs="+", default=list(ENGRAM_LAYERS), help="Engram layer IDs (default: 1 14)")
    ap.add_argument("--world-size", type=int, default=WORLD_SIZE,
                    help="World size the V1 shards were split for: 2, 3, or 4 (default: 4)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit & 0-byte-diff verification test")
    args = ap.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.input_dir:
        ap.error("--input-dir is required unless --self-test is given")
    out_dir = args.input_dir if args.in_place else args.output_dir
    if not out_dir:
        ap.error("--output-dir or --in-place is required")

    layout = compute_layer_head_layout(ENGRAM_VOCAB)
    for lid in args.layers:
        if lid not in layout:
            raise ValueError(f"Unsupported Engram layer_id={lid}; expected one of {ENGRAM_LAYERS}")
        primes, offsets, tot = layout[lid]
        print(f"[rebalance_engram_shards] Rebalancing L{lid} ({tot} rows, 24 heads -> {args.world_size} ranks)...")
        rebalance_layer(
            layer_id=lid,
            input_dir=args.input_dir,
            output_dir=out_dir,
            head_num_rows=primes,
            head_global_start=offsets,
            total_rows=tot,
            in_place=args.in_place,
            verify=args.verify,
            world_size=args.world_size,
        )
        print(f"[rebalance_engram_shards] L{lid} DONE (verify={args.verify})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
