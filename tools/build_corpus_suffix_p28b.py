#!/usr/bin/env python3
"""Pass 28B offline builder & 5-fold CV evaluator for Read-Only Corpus Suffix Tree (DS41CSUF v1).

Builds a compact (< 2 MiB, <= 80,000 nodes), cache-friendly, read-only reversed-context
suffix tree binary (`DS41CSUF` v1) from `.trc2` (`DS41TRC2`) traces or `.jsonl` token streams.

Supports:
  - Building `DS41CSUF` binary files verified bit-for-bit by C++ `ReadOnlyCorpusSuffixTree`.
  - Strict K-fold prompt/episode/document-grouped cross-validation (`--cv-eval`) with ZERO
    data leakage across prompts/documents, reporting match rate & precision at L=2..8,
    Mode A (K=5 -> 6..7 free tail extension, renewal-priced), and Mode B (cold-start SAM<4).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

FILE_MAGIC = b"DS41CSUF"
FILE_VERSION = 1
FLAG_HAS_TOK_SHA256 = 1 << 0
FLAG_MULTI_DOC_BUILT = 1 << 1
MAX_DEPTH_HARD = 16
MAX_NODES_HARD = 80000
HEADER_BYTES = 96
NODE_BYTES = 24
MAX_FILE_BYTES = 2 * 1024 * 1024  # Strict < 2 MiB cap
PACK_MAGIC = b"DS41PACK"
PACK_VERSION = 1
PACK_HEADER_BYTES = 112
PACK_CHECKPOINT_SHA256_OFFSET = 56
PACK_CHECKPOINT_SHA256_LEN = 32


def extract_pack_checkpoint_sha256(pack_path: Path) -> bytes:
    """Read PackHeader.checkpoint_sha256 (bytes [56, 88)) from a rank0.ds41 pack file."""
    file_size = pack_path.stat().st_size
    if file_size < PACK_HEADER_BYTES:
        raise ValueError(
            f"Pack file '{pack_path}' is too small ({file_size} B < {PACK_HEADER_BYTES} B PackHeader)"
        )
    with pack_path.open("rb") as fh:
        hdr = fh.read(PACK_HEADER_BYTES)
    if len(hdr) < PACK_HEADER_BYTES:
        raise ValueError(
            f"Pack file '{pack_path}' is too small ({len(hdr)} B < {PACK_HEADER_BYTES} B PackHeader)"
        )
    magic, version, rank, world_size, _flags, _num_tensors, _table_off, _data_off, total_bytes = (
        struct.unpack_from("<8sIIIIQQQQ", hdr, 0)
    )
    if magic != PACK_MAGIC:
        raise ValueError(
            f"Pack file '{pack_path}' has invalid magic {magic!r} (expected {PACK_MAGIC!r})"
        )
    if version != PACK_VERSION:
        raise ValueError(
            f"Pack file '{pack_path}' has unsupported version {version} (expected {PACK_VERSION})"
        )
    if rank != 0:
        raise ValueError(
            f"Pack file '{pack_path}' has rank={rank} (expected rank=0 for --pack-rank0)"
        )
    if world_size == 0:
        raise ValueError(
            f"Pack file '{pack_path}' has invalid world_size=0"
        )
    if total_bytes < PACK_HEADER_BYTES:
        raise ValueError(
            f"Pack file '{pack_path}' has invalid total_file_bytes={total_bytes} (< {PACK_HEADER_BYTES} B)"
        )
    if file_size < total_bytes:
        raise ValueError(
            f"Pack file '{pack_path}' appears truncated ({file_size} B < header total_file_bytes={total_bytes} B)"
        )
    return hdr[PACK_CHECKPOINT_SHA256_OFFSET : PACK_CHECKPOINT_SHA256_OFFSET + PACK_CHECKPOINT_SHA256_LEN]


def fnv1a_64(data: bytes) -> int:
    h = 14695981039346656037
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h = ((h ^ b) * 1099511628211) & mask
    return h


def crc32_ieee(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def calibrated_prob(best_cnt: int, tot_cnt: int) -> float:
    if tot_cnt <= 0 or best_cnt <= 0:
        return 0.0
    bc = min(best_cnt, tot_cnt)
    return min(0.97, (bc + 0.5) / (tot_cnt + 1.0))


def load_trc2_episodes(path: Path) -> Tuple[List[dict], int]:
    """Parse DS41TRC2 trace into distinct prompt episodes with committed token streams & steps."""
    data = path.read_bytes()
    if len(data) < 32:
        raise ValueError(f"TRC2 file too small: {path}")
    magic, ver, hdim, topk, vocab, ws, flags = struct.unpack_from("<8sIIIIII", data, 0)
    if magic != b"DS41TRC2" or ver != 2:
        raise ValueError(f"Invalid DS41TRC2 header in {path}: magic={magic!r} ver={ver}")

    rec_hdr_sz = 576
    rec_stride = rec_hdr_sz + hdim * 2
    n_rec = (len(data) - 32) // rec_stride
    prefix_fmt = "<QIiiiiiiiffffff"

    episodes: List[dict] = []
    cur_ep: Optional[dict] = None
    cur_step: Optional[dict] = None
    prev_pos0: Optional[int] = None

    for idx in range(n_rec):
        off = 32 + idx * rec_stride
        (
            step_id,
            seq_pos,
            slot_id,
            depth_j,
            k_actual,
            prev_tok,
            draft_tok,
            target_tok,
            accepted,
            conf_raw,
            temp,
            draft_lse,
            target_lse,
            draft_y_logit,
            target_y_logit,
        ) = struct.unpack_from(prefix_fmt, data, off)

        if depth_j == 0:
            if prev_pos0 is None or seq_pos <= prev_pos0:
                if cur_ep is not None:
                    episodes.append(cur_ep)
                cur_ep = {"ep_id": len(episodes), "steps": [], "tok_by_pos": {}}
            prev_pos0 = seq_pos
            cur_step = {
                "step_id": step_id,
                "base_pos": seq_pos,
                "k_actual": k_actual,
                "draft_toks": [],
                "target_toks": [],
                "accepted_flags": [],
                "conf_raws": [],
                "temp": temp,
            }
            cur_ep["steps"].append(cur_step)
            if seq_pos > 0 and prev_tok >= 0:
                cur_ep["tok_by_pos"][seq_pos - 1] = prev_tok

        if cur_step is not None:
            cur_step["draft_toks"].append(draft_tok)
            cur_step["target_toks"].append(target_tok)
            cur_step["accepted_flags"].append(accepted)
            cur_step["conf_raws"].append(conf_raw)
            if target_tok >= 0:
                if depth_j == 0 or (
                    len(cur_step["accepted_flags"]) >= 2
                    and cur_step["accepted_flags"][-2] == 1
                ):
                    cur_ep["tok_by_pos"][seq_pos] = target_tok

    if cur_ep is not None:
        episodes.append(cur_ep)

    for ep in episodes:
        if not ep["tok_by_pos"]:
            ep["min_pos"] = 0
            ep["tokens"] = []
        else:
            min_p = min(ep["tok_by_pos"].keys())
            max_p = max(ep["tok_by_pos"].keys())
            ep["min_pos"] = min_p
            ep["tokens"] = [ep["tok_by_pos"].get(p, -1) for p in range(min_p, max_p + 1)]
    return episodes, vocab


def load_jsonl_docs(path: Path) -> List[List[int]]:
    """Load token sequences from JSONL (supports {'tokens'|'token_ids'|'input_ids': [...]} or bare list)."""
    docs: List[List[int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, list):
                seq = [int(t) for t in obj]
            elif isinstance(obj, dict):
                seq_raw = (
                    obj.get("tokens")
                    or obj.get("token_ids")
                    or obj.get("input_ids")
                    or obj.get("ids")
                )
                if seq_raw is None:
                    raise ValueError(f"{path}:{line_no}: missing tokens/token_ids/input_ids field")
                seq = [int(t) for t in seq_raw]
            else:
                raise ValueError(f"{path}:{line_no}: unsupported JSONL record type")
            if seq:
                docs.append(seq)
    return docs


class TrieBuildNode:
    __slots__ = (
        "edge_tok",
        "parent",
        "depth",
        "total_count",
        "last_doc_id",
        "doc_support",
        "children",
        "next_counts",
    )

    def __init__(self, edge_tok: int = -1, parent: int = 0, depth: int = 0) -> None:
        self.edge_tok = edge_tok
        self.parent = parent
        self.depth = depth
        self.total_count = 0
        self.last_doc_id = -1
        self.doc_support = 0
        self.children: Dict[int, int] = {}
        self.next_counts: Dict[int, int] = {}


def build_csuf_nodes(
    docs: Sequence[Sequence[int]],
    max_depth: int = 12,
    min_store_count: int = 2,
    min_docs: int = 1,
    max_nodes: int = MAX_NODES_HARD,
    vocab_size: int = 0,
) -> Tuple[List[Tuple[int, int, int, int, int, int, int]], int, int]:
    """Build flat BFS-ordered SuffixNode tuples matching include/ds41_corpus_suffix.hpp."""
    max_depth = max(1, min(MAX_DEPTH_HARD, int(max_depth)))
    min_store_count = max(1, int(min_store_count))
    min_docs = max(1, int(min_docs))
    max_nodes = max(2, min(MAX_NODES_HARD, int(max_nodes)))

    trie: List[TrieBuildNode] = [TrieBuildNode(-1, 0, 0)]
    total_tokens = 0
    valid_docs = 0

    for d_idx, seq in enumerate(docs):
        if not seq:
            continue
        valid_docs += 1
        n = len(seq)
        total_tokens += n
        for i in range(1, n):
            nxt = int(seq[i])
            if nxt < 0 or (vocab_size > 0 and nxt >= vocab_size):
                continue
            cur = 0
            lim = min(max_depth, i)
            for l in range(1, lim + 1):
                ct = int(seq[i - l])
                if ct < 0 or (vocab_size > 0 and ct >= vocab_size):
                    break
                nxt_idx = trie[cur].children.get(ct)
                if nxt_idx is None:
                    nxt_idx = len(trie)
                    trie[cur].children[ct] = nxt_idx
                    trie.append(TrieBuildNode(ct, cur, l))
                cur = nxt_idx
                node = trie[cur]
                node.total_count += 1
                if node.last_doc_id != d_idx:
                    node.last_doc_id = d_idx
                    if node.doc_support < 65535:
                        node.doc_support += 1
                node.next_counts[nxt] = node.next_counts.get(nxt, 0) + 1

    num_raw = len(trie)
    if num_raw <= 1:
        return [], total_tokens, valid_docs

    best_tok = [-1] * num_raw
    best_cnt = [0] * num_raw
    keep = bytearray(num_raw)
    keep[0] = 1

    for idx in range(1, num_raw):
        nd = trie[idx]
        if nd.total_count < min_store_count:
            continue
        if nd.depth >= 3 and nd.doc_support < min_docs:
            continue
        bt = -1
        bc = 0
        for tok, cnt in nd.next_counts.items():
            if cnt > bc or (cnt == bc and (bt < 0 or tok < bt)):
                bc = cnt
                bt = tok
        best_tok[idx] = bt
        best_cnt[idx] = bc
        keep[idx] = 1

    # Prefix closure
    for idx in range(1, num_raw):
        if not keep[idx]:
            continue
        p = trie[idx].parent
        while p != 0 and not keep[p]:
            keep[p] = 1
            p = trie[p].parent

    kept_count = sum(keep)
    if kept_count > max_nodes:
        order = [idx for idx in range(1, num_raw) if keep[idx]]
        order.sort(
            key=lambda idx: (
                -(
                    trie[idx].total_count * (4 if trie[idx].depth <= 3 else 1)
                    + best_cnt[idx]
                ),
                trie[idx].depth,
                trie[idx].edge_tok,
            )
        )
        keep = bytearray(num_raw)
        keep[0] = 1
        cur_kept = 1
        for idx in order:
            if cur_kept >= max_nodes:
                break
            need = 0
            c = idx
            while not keep[c]:
                need += 1
                c = trie[c].parent
            if cur_kept + need > max_nodes:
                continue
            c = idx
            while not keep[c]:
                keep[c] = 1
                cur_kept += 1
                c = trie[c].parent

    # Pack into flat BFS-ordered list: (edge_tok, best_next_tok, first_child, total_count, best_count, num_children, doc_support)
    packed: List[List[int]] = [[-1, -1, 0, 0, 0, 0, 0]]
    bfs_q = collections.deque([(0, 0)])

    while bfs_q:
        old_u, new_u = bfs_q.popleft()
        ch = [(tok, child_i) for tok, child_i in trie[old_u].children.items() if keep[child_i]]
        if not ch:
            continue
        ch.sort(key=lambda kv: kv[0])
        if len(ch) > 65535:
            ch = ch[:65535]
        fc = len(packed)
        packed[new_u][2] = fc
        packed[new_u][5] = len(ch)
        for tok, old_v in ch:
            new_v = len(packed)
            nd = trie[old_v]
            packed.append(
                [
                    tok,
                    best_tok[old_v],
                    0,
                    nd.total_count,
                    best_cnt[old_v],
                    0,
                    min(65535, nd.doc_support),
                ]
            )
            bfs_q.append((old_v, new_v))

    if len(packed) <= 1:
        return [], total_tokens, valid_docs
    return [tuple(row) for row in packed], total_tokens, valid_docs


def serialize_csuf(
    nodes: Sequence[Tuple[int, int, int, int, int, int, int]],
    max_depth: int,
    min_store_count: int,
    vocab_size: int,
    source_tokens: int,
    source_docs: int,
    tokenizer_sha256: bytes = b"\x00" * 32,
) -> bytes:
    """Serialize packed BFS nodes to exact DS41CSUF v1 binary bytes."""
    if not nodes:
        raise ValueError("Cannot serialize empty corpus suffix tree")
    if len(tokenizer_sha256) != 32:
        raise ValueError("tokenizer_sha256 must be exactly 32 bytes")
    if len(nodes) > MAX_NODES_HARD:
        raise ValueError(f"num_nodes={len(nodes)} exceeds hard cap {MAX_NODES_HARD}")

    payload = bytearray(len(nodes) * NODE_BYTES)
    for i, nd in enumerate(nodes):
        struct.pack_into("<iiIIIHH", payload, i * NODE_BYTES, *nd)
    payload_bytes = bytes(payload)
    total_len = HEADER_BYTES + len(payload_bytes)
    if total_len > MAX_FILE_BYTES:
        raise ValueError(f"Serialized size {total_len} exceeds 2 MiB cap ({MAX_FILE_BYTES})")

    pay_crc = crc32_ieee(payload_bytes)
    pay_fnv = fnv1a_64(payload_bytes)
    flags = 0
    if any(b != 0 for b in tokenizer_sha256):
        flags |= FLAG_HAS_TOK_SHA256
    if source_docs >= 2:
        flags |= FLAG_MULTI_DOC_BUILT

    hdr_prefix = struct.pack(
        "<8sIIIIIIIIQQ32sI",
        FILE_MAGIC,
        FILE_VERSION,
        flags,
        vocab_size,
        max_depth,
        len(nodes),
        min_store_count,
        pay_crc,
        source_docs,
        pay_fnv,
        source_tokens,
        tokenizer_sha256,
        0,  # reserved
    )
    assert len(hdr_prefix) == 92
    hdr_crc = crc32_ieee(hdr_prefix)
    return hdr_prefix + struct.pack("<I", hdr_crc) + payload_bytes


def query_packed_nodes(
    nodes: Sequence[Tuple[int, int, int, int, int, int, int]],
    max_depth: int,
    ctx: Sequence[int],
    min_len: int = 4,
    min_support: int = 3,
    min_prob: float = 0.78,
    min_docs: int = 1,
) -> Optional[Tuple[int, int, int, int, float, float]]:
    """Exact mirror of C++ ReadOnlyCorpusSuffixTree::lookup_longest_match."""
    if len(nodes) <= 1 or len(ctx) < min_len:
        return None
    cur = 0
    best = None
    walk_lim = min(max_depth, len(ctx))
    n = len(ctx)
    for l in range(1, walk_lim + 1):
        tok = ctx[n - l]
        if tok < 0:
            break
        _, _, fc, _, _, nc, _ = nodes[cur]
        if nc == 0:
            break
        # Binary search in [fc, fc + nc)
        lo, hi = 0, nc
        found = 0
        while lo < hi:
            mid = (lo + hi) >> 1
            et = nodes[fc + mid][0]
            if et < tok:
                lo = mid + 1
            elif et > tok:
                hi = mid
            else:
                found = fc + mid
                break
        if found == 0:
            break
        cur = found
        if l >= min_len:
            _, btok, _, tot, bcnt, _, dsup = nodes[cur]
            if btok >= 0 and tot >= min_support and dsup >= min_docs and tot > 0:
                p_emp = bcnt / tot
                if p_emp >= min_prob:
                    best = (btok, l, tot, dsup, p_emp, calibrated_prob(bcnt, tot))
    return best


def per_req_sam_len(hist: Sequence[int], max_order: int = 8, max_scan: int = 256) -> int:
    n = len(hist)
    if n < 3:
        return 0
    last = hist[-1]
    if last < 0:
        return 0
    lo = max(0, n - 1 - max_scan)
    best = 0
    for p in range(n - 2, lo - 1, -1):
        if hist[p] == last:
            m = 1
            lim = min(max_order, p + 1)
            while m < lim and hist[p - m] == hist[n - 1 - m] and hist[p - m] >= 0:
                m += 1
            if m > best:
                best = m
                if best >= max_order:
                    return best
    return best


def run_cv_eval_trc2(
    episodes: Sequence[dict],
    folds: int = 5,
    max_depth: int = 12,
    min_store_count: int = 2,
    mode_a_l: int = 4,
    mode_a_cnt: int = 3,
    mode_a_p: float = 0.78,
    mode_b_p: float = 0.85,
) -> None:
    """Strict K-fold prompt-grouped CV on DS41TRC2 episodes (ZERO leakage)."""
    print(
        f"\n=== Pass 28B Strict {folds}-Fold Prompt-Grouped CV on DS41TRC2 "
        f"(episodes={len(episodes)}, max_depth={max_depth}) ==="
    )
    order_stats = {L: [0, 0, 0, 0] for L in range(2, 9)}  # [cnt3_m, cnt3_h, cnt3_p78_m, cnt3_p78_h]
    total_pos = 0
    total_steps = 0
    base_acc_sum = 0
    # Mode A stats
    ma_fired = 0
    ma_rows = 0
    ma_reach1 = 0
    ma_hit1 = 0
    ma_reach2 = 0
    ma_hit2 = 0
    # Mode B stats (chain >= 3, SAM < 4)
    mb_eval = 0
    mb_fired = 0
    mb_hits = 0
    mb_len_sum = 0

    for fold in range(folds):
        train_docs = [ep["tokens"] for i, ep in enumerate(episodes) if i % folds != fold]
        val_eps = [ep for i, ep in enumerate(episodes) if i % folds == fold]
        nodes, _, _ = build_csuf_nodes(
            train_docs, max_depth=max_depth, min_store_count=min_store_count
        )
        if not nodes:
            continue

        for ep in val_eps:
            seq = ep["tokens"]
            n = len(seq)
            for i in range(4, n):
                y = seq[i]
                if y < 0:
                    continue
                total_pos += 1
                # Walk single path to gather exact per-L stats
                cur = 0
                for L in range(1, min(8, max_depth, i) + 1):
                    tok = seq[i - L]
                    if tok < 0:
                        break
                    _, _, fc, _, _, nc, _ = nodes[cur]
                    if nc == 0:
                        break
                    lo, hi, found = 0, nc, 0
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        et = nodes[fc + mid][0]
                        if et < tok:
                            lo = mid + 1
                        elif et > tok:
                            hi = mid
                        else:
                            found = fc + mid
                            break
                    if found == 0:
                        break
                    cur = found
                    if L >= 2:
                        _, btok, _, tot, bcnt, _, _ = nodes[cur]
                        if btok >= 0 and tot >= 3:
                            order_stats[L][0] += 1
                            order_stats[L][1] += int(btok == y)
                            if (bcnt / tot) >= mode_a_p:
                                order_stats[L][2] += 1
                                order_stats[L][3] += int(btok == y)

            ep_min_p = ep["min_pos"]
            tmap = ep["tok_by_pos"]
            for st in ep["steps"]:
                bp = st["base_pos"]
                K = len(st["draft_toks"])
                if K <= 0:
                    continue
                n_acc = sum(st["accepted_flags"])
                total_steps += 1
                base_acc_sum += n_acc
                pref = [tmap.get(p, -1) for p in range(max(ep_min_p, bp - 64), bp)]

                # Mode B check (cold-start SAM < 4, chain >= 3)
                if len(pref) >= 4 and -1 not in pref[-4:]:
                    mb_eval += 1
                    if per_req_sam_len(pref) < 4:
                        cur_ctx = list(pref[-max_depth:])
                        chain = []
                        for _ in range(5):
                            m = query_packed_nodes(
                                nodes, max_depth, cur_ctx, min_len=4, min_support=3, min_prob=mode_b_p
                            )
                            if m is None:
                                break
                            chain.append(m[0])
                            cur_ctx.append(m[0])
                        if len(chain) >= 3:
                            mb_fired += 1
                            mb_len_sum += len(chain)
                            for ci, ct in enumerate(chain):
                                if tmap.get(bp + ci, -2) == ct:
                                    mb_hits += 1
                                else:
                                    break

                # Mode A tail extension (K <= 6 so M <= 8 has room)
                if K <= 6:
                    max_ext = min(2, 7 - K)
                    cur_ctx = pref[-max_depth:] + list(st["draft_toks"])
                    exts = []
                    for _ in range(max_ext):
                        m = query_packed_nodes(
                            nodes,
                            max_depth,
                            cur_ctx,
                            min_len=mode_a_l,
                            min_support=mode_a_cnt,
                            min_prob=mode_a_p,
                        )
                        if m is None:
                            break
                        exts.append(m[0])
                        cur_ctx.append(m[0])
                    if exts:
                        ma_fired += 1
                        ma_rows += len(exts)
                        if n_acc == K:
                            ma_reach1 += 1
                            if exts[0] == tmap.get(bp + K, -2):
                                ma_hit1 += 1
                                if len(exts) >= 2:
                                    ma_reach2 += 1
                                    if exts[1] == tmap.get(bp + K + 1, -2):
                                        ma_hit2 += 1

    print(f"Evaluated positions: {total_pos}, steps: {total_steps}")
    print("Per-order exact precision (count>=3):")
    for L in range(2, 9):
        m0, h0, m1, h1 = order_stats[L]
        print(
            f"  L={L}: all cnt>=3: {m0:5d} ({100*m0/max(1,total_pos):5.2f}%) prec={100*h0/max(1,m0):5.2f}% | "
            f"p>={mode_a_p:.2f}: {m1:5d} ({100*m1/max(1,total_pos):5.2f}%) prec={100*h1/max(1,m1):5.2f}%"
        )

    base_emit = 1.0 + base_acc_sum / max(1, total_steps)
    base_ms = 29.0 + 1.75 * 6.0
    base_tps = 1000.0 * base_emit / base_ms
    d_acc = (ma_hit1 + ma_hit2) / max(1, total_steps)
    d_ms = 1.75 * ma_rows / max(1, total_steps)
    ext_tps = 1000.0 * (base_emit + d_acc) / (base_ms + d_ms)
    print(
        f"Mode A (L>={mode_a_l}, cnt>={mode_a_cnt}, p>={mode_a_p:.2f}): "
        f"fired={ma_fired}/{total_steps} ({100*ma_fired/max(1,total_steps):.2f}%), "
        f"rows={ma_rows}, reach1={ma_reach1}, hit1={ma_hit1}, reach2={ma_reach2}, hit2={ma_hit2} | "
        f"dAcc=+{d_acc:.5f}, dMs=+{d_ms:.4f}, dTPS={ext_tps - base_tps:+.3f}"
    )
    print(
        f"Mode B (SAM<4, L>=4, cnt>=3, p>={mode_b_p:.2f}, chain>=3): "
        f"fired={mb_fired}/{mb_eval} ({100*mb_fired/max(1,mb_eval):.2f}%), "
        f"avg_chain={mb_len_sum/max(1,mb_fired):.2f}, hits/fired={mb_hits/max(1,mb_fired):.2f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build & CV-evaluate Pass 28B Read-Only Corpus Suffix Tree (DS41CSUF v1)."
    )
    ap.add_argument(
        "--input",
        action="append",
        required=True,
        help="Input .trc2 (DS41TRC2) or .jsonl token stream file (repeatable).",
    )
    ap.add_argument("--output", default="", help="Output DS41CSUF binary file path.")
    ap.add_argument("--max-depth", type=int, default=12, help="Max suffix depth (1..16, default 12).")
    ap.add_argument("--min-store-count", type=int, default=2, help="Min occurrence count to store (default 2).")
    ap.add_argument("--min-docs", type=int, default=1, help="Min distinct doc/episode support for depth>=3 (default 1).")
    ap.add_argument("--max-nodes", type=int, default=MAX_NODES_HARD, help="Hard node cap (<= 80000 for < 2 MiB).")
    ap.add_argument("--vocab-size", type=int, default=0, help="Optional vocab size bound (0 = auto/agnostic).")
    ap.add_argument(
        "--pack-rank0",
        default=None,
        help=(
            "Path to rank0.ds41 pack file; extracts PackHeader.checkpoint_sha256 "
            "(bytes [56, 88)) directly, matching the runtime check in ds41_engine."
        ),
    )
    ap.add_argument(
        "--checkpoint-sha256",
        default=None,
        help="Optional 64-char hex checkpoint SHA-256 (bytes [56, 88) of rank0.ds41).",
    )
    ap.add_argument(
        "--tokenizer-sha256",
        default=None,
        help=(
            "Deprecated alias for --checkpoint-sha256. NOTE: ds41_engine validates this field "
            "against rank0.ds41 checkpoint_sha256 (bytes [56, 88)), NOT sha256(tokenizer.json)."
        ),
    )
    ap.add_argument("--cv-eval", action="store_true", help="Run strict K-fold prompt/doc-grouped CV.")
    ap.add_argument("--folds", type=int, default=5, help="Number of CV folds (default 5).")
    args = ap.parse_args()

    sha_sources = sum(
        1 for v in (args.pack_rank0, args.checkpoint_sha256, args.tokenizer_sha256) if v is not None
    )
    if sha_sources > 1:
        ap.error("Specify at most one of --pack-rank0, --checkpoint-sha256, or --tokenizer-sha256")

    tok_sha = b"\x00" * 32
    pack_path: Optional[Path] = None
    if args.pack_rank0 is not None:
        if not args.pack_rank0.strip():
            ap.error("--pack-rank0 cannot be empty")
        pack_path = Path(args.pack_rank0)
        if not pack_path.is_file():
            raise FileNotFoundError(f"Pack file not found: {pack_path}")
        tok_sha = extract_pack_checkpoint_sha256(pack_path)
        if not any(b != 0 for b in tok_sha):
            print(
                f"[build_corpus_suffix_p28b] WARNING: '{pack_path}' has an all-zero checkpoint_sha256; "
                "writing SHA-agnostic DS41CSUF header.",
                file=sys.stderr,
            )
    elif args.checkpoint_sha256 is not None:
        hex_str = args.checkpoint_sha256.strip()
        if not hex_str:
            ap.error("--checkpoint-sha256 cannot be empty (omit flag for SHA-agnostic header)")
        tok_sha = bytes.fromhex(hex_str)
        if len(tok_sha) != 32:
            raise ValueError("--checkpoint-sha256 must decode to exactly 32 bytes")
    elif args.tokenizer_sha256 is not None:
        hex_str = args.tokenizer_sha256.strip()
        if not hex_str:
            ap.error("--tokenizer-sha256 cannot be empty (omit flag for SHA-agnostic header)")
        print(
            "[build_corpus_suffix_p28b] WARNING: --tokenizer-sha256 is a legacy alias for the "
            "32-byte checkpoint_sha256 in rank0.ds41 bytes [56, 88), NOT sha256(tokenizer.json). "
            "Passing sha256(tokenizer.json) causes ds41_engine to fail-closed with an empty tree! "
            "Prefer --pack-rank0 <path/to/rank0.ds41> or --checkpoint-sha256 <hex>.",
            file=sys.stderr,
        )
        tok_sha = bytes.fromhex(hex_str)
        if len(tok_sha) != 32:
            raise ValueError("--tokenizer-sha256 must decode to exactly 32 bytes")

    if args.output:
        out_resolved = Path(args.output).resolve()
        if pack_path is not None and out_resolved == pack_path.resolve():
            ap.error("--output cannot overwrite --pack-rank0")
        for inp_str in args.input:
            if out_resolved == Path(inp_str).resolve():
                ap.error(f"--output cannot overwrite --input '{inp_str}'")

    all_docs: List[List[int]] = []
    trc2_episodes: List[dict] = []
    inferred_vocab = args.vocab_size

    for inp_str in args.input:
        inp = Path(inp_str)
        if not inp.is_file():
            raise FileNotFoundError(f"Input file not found: {inp}")
        if inp.suffix.lower() == ".trc2":
            eps, v = load_trc2_episodes(inp)
            trc2_episodes.extend(eps)
            all_docs.extend(ep["tokens"] for ep in eps if ep["tokens"])
            if inferred_vocab == 0 and v > 0:
                inferred_vocab = v
        else:
            docs = load_jsonl_docs(inp)
            all_docs.extend(docs)

    if args.cv_eval:
        if trc2_episodes:
            run_cv_eval_trc2(
                trc2_episodes,
                folds=max(2, args.folds),
                max_depth=args.max_depth,
                min_store_count=args.min_store_count,
            )
        else:
            # Generic doc-grouped CV on JSONL token streams
            print(f"\n=== Pass 28B {args.folds}-Fold Document-Grouped CV on {len(all_docs)} JSONL docs ===")
            folds = max(2, args.folds)
            stats = {L: [0, 0] for L in (2, 3, 4, 5, 6)}
            tot_pos = 0
            for fold in range(folds):
                tr = [d for i, d in enumerate(all_docs) if i % folds != fold]
                va = [d for i, d in enumerate(all_docs) if i % folds == fold]
                nodes, _, _ = build_csuf_nodes(
                    tr,
                    max_depth=args.max_depth,
                    min_store_count=args.min_store_count,
                    min_docs=args.min_docs,
                    max_nodes=args.max_nodes,
                    vocab_size=inferred_vocab,
                )
                for seq in va:
                    for i in range(4, len(seq)):
                        y = seq[i]
                        if y < 0:
                            continue
                        tot_pos += 1
                        for L in (2, 3, 4, 5, 6):
                            m = query_packed_nodes(
                                nodes, args.max_depth, seq[max(0, i - args.max_depth) : i],
                                min_len=L, min_support=3, min_prob=0.78, min_docs=args.min_docs
                            )
                            if m is not None and m[1] == L:
                                stats[L][0] += 1
                                stats[L][1] += int(m[0] == y)
            for L in (2, 3, 4, 5, 6):
                m, h = stats[L]
                print(
                    f"  L={L} (cnt>=3,p>=0.78): {m:6d}/{tot_pos} ({100*m/max(1,tot_pos):5.2f}%) "
                    f"prec={100*h/max(1,m):5.2f}%"
                )

    if args.output:
        nodes, src_toks, src_docs = build_csuf_nodes(
            all_docs,
            max_depth=args.max_depth,
            min_store_count=args.min_store_count,
            min_docs=args.min_docs,
            max_nodes=args.max_nodes,
            vocab_size=inferred_vocab,
        )
        blob = serialize_csuf(
            nodes=nodes,
            max_depth=args.max_depth,
            min_store_count=args.min_store_count,
            vocab_size=inferred_vocab,
            source_tokens=src_toks,
            source_docs=src_docs,
            tokenizer_sha256=tok_sha,
        )
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
        tmp_path.write_bytes(blob)
        os.replace(tmp_path, out_path)
        sha_note = (
            f", checkpoint_sha256={tok_sha.hex()[:16]}..."
            if any(b != 0 for b in tok_sha)
            else ", checkpoint_sha256=none"
        )
        print(
            f"[build_corpus_suffix_p28b] Wrote '{out_path}': "
            f"nodes={len(nodes)}, bytes={len(blob)} ({len(blob)/1024.0:.1f} KiB < 2048 KiB), "
            f"docs={src_docs}, tokens={src_toks}, max_depth={args.max_depth}{sha_note}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
