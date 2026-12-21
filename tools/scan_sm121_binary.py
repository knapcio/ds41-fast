#!/usr/bin/env python3
"""Build-time CI qualification guard for GB10 (sm_121a) CUDA binaries and PTX.

Verifies three hard safety invariants on compiled binaries (for example
`build/libds41_fast.so`) and optional retained `--keep-dir` PTX outputs:
  1. Loadable GB10 (`sm_121`) device image via `cuobjdump --all-fatbin --list-elf` /
     `--list-ptx`:
     - Parses complete `ELF file N: ...sm_XY[af]?.cubin` and `PTX file N: ...(compute|sm)_XY[af]?.ptx`
       records and extracts only the terminal architecture token before `.cubin`/`.ptx`.
     - Cubins load on GB10 when they target `sm_121`, `sm_121a`, `sm_121f`,
       `sm_120`, or `sm_120f` (arch-locked `sm_120a` does NOT load on GB10).
     - PTX loads on GB10 when it targets `compute_121a`/`sm_121a`, `sm_121f`/`compute_121f`,
       `sm_120f`/`compute_120f`, or plain non-arch-specific `compute_XY`/`sm_XY` with `XY <= 121`.
  2. Reviewed per-kernel `.256` SASS memory-op manifest via
     `cuobjdump --all-fatbin -sass` (fails closed on nonzero exit, empty/unrecognized
     dump, any unlisted kernel, any per-occurrence or total count increase, or any
     unreviewed opcode/cache-policy variant such as `.NC` or `L1::evict_first`).
     Pass `--strict-zero-sass-256` to forbid all `.256` SASS ops everywhere.
  3. Reviewed per-kernel 256-bit PTX load/store manifest (`.v8.{b,s,u,f}32` and
     `.v4.{b,s,u,f}64`) across embedded PTX (`cuobjdump --all-fatbin -ptx`) and any
     `--ptx-dir` / `--ptx` files from `nvcc --keep` (fails closed on empty/malformed
     PTX, any unlisted function, any count increase, or any unreviewed qualifier such
     as `.nc` / `L1::evict_first` / `L2::evict_first`). Pass `--strict-zero-ptx-256`
     to forbid all 256-bit PTX ops everywhere.

Zero external dependencies (Python 3 stdlib only).

Usage examples:
  python3 tools/scan_sm121_binary.py build/libds41_fast.so
  python3 tools/scan_sm121_binary.py --require-sm121a-cubin build/libds41_fast.so --ptx-dir build/keep
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

ELF_RECORD_RE = re.compile(r"^\s*ELF\s+file\s+\d+\s*:\s*(.+?)\s*$")
PTX_RECORD_RE = re.compile(r"^\s*PTX\s+file\s+\d+\s*:\s*(.+?)\s*$")
ELF_TERMINAL_ARCH_RE = re.compile(r"\.sm_(\d+)([af]?)\.cubin$")
PTX_TERMINAL_ARCH_RE = re.compile(r"\.(?:compute|sm)_(\d+)([af]?)\.ptx$")
PTX_TARGET_DIR_RE = re.compile(r"^\s*\.target\s+(?:sm|compute)_(\d+)([af]?)\b")
PTX_VERSION_DIR_RE = re.compile(r"^\s*\.version\s+\d+\.\d+\b")

SASS_256_RE = re.compile(r"\b((?:LDG|STG|LD|ST)(?:\.[A-Z0-9_]+)*\.256(?:\.[A-Z0-9_]+)*)\b")
SASS_INSN_RE = re.compile(r"\b[A-Z][A-Z0-9_.]*\b[^;]*;")
PTX_WIDE_256_FULL_RE = re.compile(
    r"(?:ld|st)(?:\.[\w:]+)*\.(?:v8\.[bsuf]32|v4\.[bsuf]64)(?:\.[\w:]+)*"
)
PTX_LEX_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"|\n|[{}();,\[\]@!+=-]|(?:[A-Za-z0-9_$.%]|::)+|:'
)
SASS_FUNC_PREFIX_RE = re.compile(r"^\s*Function\s*:")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*([A-Za-z0-9_$.<>:,()\[\]\s*&~+-]+?)\s*$")
NO_DEVICE_CODE = "does not contain device code"

# Reviewed sm_121a baseline manifest (shipped v0.8.0 CUDA 13.0: 67 ops / 20 funcs;
# CUDA 13.5: 63 ops / 18 funcs). Every entry caps per-cubin occurrence count,
# total count across all fatbin cubins, and exact allowed opcodes (no `.NC`/`.EF`).
ManifestEntry = Tuple[int, int, FrozenSet[str]]  # (max_per_occ, max_total, allowed_opcodes)

_ENL2_LDG = frozenset({"LDG.E.ENL2.256"})
_ENL2_STG = frozenset({"STG.E.ENL2.256"})
_ENL2_LDG_STG = frozenset({"LDG.E.ENL2.256", "STG.E.ENL2.256"})

DEFAULT_SM121_SASS_256_MANIFEST: Dict[str, ManifestEntry] = {
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb0ELb0EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _ENL2_LDG),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb0ELb1EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _ENL2_LDG),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb1ELb0EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _ENL2_LDG),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb1ELb1EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _ENL2_LDG),
    "_ZN4ds414comm33ds41_ring_unpack_idx_q_a2a_kernelEPNS0_20GpuDirectRingControlEP5uint4S4_mmmmPKNS0_15GpuRingDevStateEPKS3_S9_": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm36ds41_ring_unpack_idx_topk_a2a_kernelEPNS0_20GpuDirectRingControlEP5uint4PimmmmPKNS0_15GpuRingDevStateEPKS3_PKi": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm37ds41_ring_wait_and_reduce4_f32_kernelEPNS0_20GpuDirectRingControlEPfP13__nv_bfloat16mjPKvmS7_m": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm38ds41_ring_unpack_alltoall_bytes_kernelEPNS0_20GpuDirectRingControlEPhmmmmjPKNS0_15GpuRingDevStateEPKhm": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm38ds41_ring_wait_and_reduce4_bf16_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16PfmjPKvmS7_m": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm39ds41_ring_unpack_allgather_bytes_kernelEPNS0_20GpuDirectRingControlEPhmmmmjPKNS0_15GpuRingDevStateE": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm42ds41_ring_unpack_allgather_bf16_vec_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmmPKNS0_15GpuRingDevStateE": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm47ds41_ring_wait_and_unpack_allgather_bf16_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmjPKvmS6_m": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm52ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmjmPNS0_15GpuRingDevStateEPKvmS8_m": (1, 2, _ENL2_LDG),
    "_ZN4ds414comm53ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernelEPNS0_20GpuDirectRingControlEPhmmmjjmPNS0_15GpuRingDevStateEPKvmS7_m": (1, 2, _ENL2_LDG),
    "_ZN4ds417c1_pipe15verify_and_seedINS_7runtime26DistributedArgmaxCandidateEEEvNS0_4PlanEPKT_iiPNS0_6DeviceE": (7, 7, _ENL2_STG),
    "_ZN4ds417c1_pipe16publish_verifiedILi0EEEvPNS0_6DeviceEPNS0_4SlotEm": (16, 16, _ENL2_LDG_STG),
    "_ZN4ds418wormhole39ds41_ring_wormhole_unpack_reduce_kernelILb0EEEvPKNS_4comm20GpuDirectRingControlEPKNS2_15GpuRingDevStateEP13__nv_bfloat16Pfm": (1, 2, _ENL2_LDG),
    "_ZN4ds418wormhole39ds41_ring_wormhole_unpack_reduce_kernelILb1EEEvPKNS_4comm20GpuDirectRingControlEPKNS2_15GpuRingDevStateEP13__nv_bfloat16Pfm": (1, 2, _ENL2_LDG),
    "_ZN4ds418wormhole39ds41_wormhole_unpack_bf16_reduce_kernelILb0ELb0EEEvPNS0_15WormholeControlEPKNS0_16WormholeDevStateEP13__nv_bfloat16Pfmj": (1, 2, _ENL2_LDG),
    "_ZN4ds418wormhole39ds41_wormhole_unpack_bf16_reduce_kernelILb1ELb0EEEvPNS0_15WormholeControlEPKNS0_16WormholeDevStateEP13__nv_bfloat16Pfmj": (1, 2, _ENL2_LDG),
}

_PTX_LD_V4_64 = frozenset({"ld.global.v4.b64", "ld.global.v4.u64"})
_PTX_VERIFY_SEED = frozenset({"st.global.v4.b64", "st.global.v4.f64", "st.global.v8.b32", "st.global.v8.u32"})
_PTX_PUBLISH_VERIFIED = frozenset({"ld.global.v8.b32", "st.global.v8.b32", "ld.global.v8.u32", "st.global.v8.u32"})

DEFAULT_SM121_PTX_256_MANIFEST: Dict[str, ManifestEntry] = {
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb0ELb0EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _PTX_LD_V4_64),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb0ELb1EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _PTX_LD_V4_64),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb1ELb0EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _PTX_LD_V4_64),
    "_ZN4ds4112decode_fused39rt_fused_qkv_post_norms_pdl_p15i_kernelILb1ELb1EEEvPK13__nv_bfloat16PS2_S5_PKvjS7_jPKiPKfPhSC_ifPKNS_4comm20GpuDirectRingControlEPKNSD_15GpuRingDevStateE": (2, 4, _PTX_LD_V4_64),
    "_ZN4ds414comm33ds41_ring_unpack_idx_q_a2a_kernelEPNS0_20GpuDirectRingControlEP5uint4S4_mmmmPKNS0_15GpuRingDevStateEPKS3_S9_": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm36ds41_ring_unpack_idx_topk_a2a_kernelEPNS0_20GpuDirectRingControlEP5uint4PimmmmPKNS0_15GpuRingDevStateEPKS3_PKi": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm37ds41_ring_wait_and_reduce4_f32_kernelEPNS0_20GpuDirectRingControlEPfP13__nv_bfloat16mjPKvmS7_m": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm38ds41_ring_unpack_alltoall_bytes_kernelEPNS0_20GpuDirectRingControlEPhmmmmjPKNS0_15GpuRingDevStateEPKhm": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm38ds41_ring_wait_and_reduce4_bf16_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16PfmjPKvmS7_m": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm39ds41_ring_unpack_allgather_bytes_kernelEPNS0_20GpuDirectRingControlEPhmmmmjPKNS0_15GpuRingDevStateE": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm42ds41_ring_unpack_allgather_bf16_vec_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmmPKNS0_15GpuRingDevStateE": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm47ds41_ring_wait_and_unpack_allgather_bf16_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmjPKvmS6_m": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm52ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernelEPNS0_20GpuDirectRingControlEP13__nv_bfloat16mmmmjmPNS0_15GpuRingDevStateEPKvmS8_m": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds414comm53ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernelEPNS0_20GpuDirectRingControlEPhmmmjjmPNS0_15GpuRingDevStateEPKvmS7_m": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds417c1_pipe15verify_and_seedINS_7runtime26DistributedArgmaxCandidateEEEvNS0_4PlanEPKT_iiPNS0_6DeviceE": (7, 7, _PTX_VERIFY_SEED),
    "_ZN4ds417c1_pipe16publish_verifiedILi0EEEvPNS0_6DeviceEPNS0_4SlotEm": (16, 16, _PTX_PUBLISH_VERIFIED),
    "_ZN4ds418wormhole39ds41_ring_wormhole_unpack_reduce_kernelILb0EEEvPKNS_4comm20GpuDirectRingControlEPKNS2_15GpuRingDevStateEP13__nv_bfloat16Pfm": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds418wormhole39ds41_ring_wormhole_unpack_reduce_kernelILb1EEEvPKNS_4comm20GpuDirectRingControlEPKNS2_15GpuRingDevStateEP13__nv_bfloat16Pfm": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds418wormhole39ds41_wormhole_unpack_bf16_reduce_kernelILb0ELb0EEEvPNS0_15WormholeControlEPKNS0_16WormholeDevStateEP13__nv_bfloat16Pfmj": (1, 2, _PTX_LD_V4_64),
    "_ZN4ds418wormhole39ds41_wormhole_unpack_bf16_reduce_kernelILb1ELb0EEEvPNS0_15WormholeControlEPKNS0_16WormholeDevStateEP13__nv_bfloat16Pfmj": (1, 2, _PTX_LD_V4_64),
}


def load_manifest_json(path: Path) -> Dict[str, ManifestEntry]:
    """Load and strictly validate a JSON wide-op manifest."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("manifest root must be a JSON object mapping function -> rule")
    out: Dict[str, ManifestEntry] = {}
    for fn, rule in raw.items():
        if not isinstance(fn, str) or not fn or not isinstance(rule, dict):
            raise ValueError(f"invalid manifest entry for {fn!r}")
        max_occ = rule.get("max_per_occurrence")
        max_tot = rule.get("max_total")
        opcodes = rule.get("allowed_opcodes")
        if (
            not isinstance(max_occ, int)
            or isinstance(max_occ, bool)
            or max_occ < 0
            or not isinstance(max_tot, int)
            or isinstance(max_tot, bool)
            or max_tot < max_occ
            or not isinstance(opcodes, list)
            or not opcodes
            or not all(isinstance(op, str) and op for op in opcodes)
        ):
            raise ValueError(f"malformed manifest rule for {fn!r}")
        out[fn] = (max_occ, max_tot, frozenset(opcodes))
    return out


# Preserve quoted strings (e.g. PTX `.file 1 "foo/*bar*/.cu"`) while stripping C/C++ comments.
C_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\\n])*"|/\*.*?(?:\*/|\Z)|//[^\n]*', re.DOTALL)


def strip_c_comments_preserve_lines(text: str) -> str:
    """Strip C/C++ `//` and multiline `/* ... */` comments while preserving quoted strings and line numbers."""
    def _repl(m: re.Match[str]) -> str:
        s = m.group(0)
        if s.startswith('"'):
            return s
        if s.startswith("//"):
            return ""
        nl = s.count("\n")
        return ("\n" * nl) if nl else " "

    return C_COMMENT_RE.sub(_repl, text)


def parse_elf_listing(listing: str) -> Tuple[List[Tuple[int, str]], List[str]]:
    """Parse `cuobjdump --list-elf` records using only the terminal `.sm_XY[af]?.cubin` suffix."""
    images: List[Tuple[int, str]] = []
    errors: List[str] = []
    for raw in listing.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = ELF_RECORD_RE.match(line)
        if not m:
            if line.lower().startswith("elf file"):
                errors.append(f"malformed ELF record: {line}")
            continue
        name = m.group(1)
        am = ELF_TERMINAL_ARCH_RE.search(name)
        if not am:
            errors.append(f"unrecognized cubin architecture in record: {line}")
            continue
        images.append((int(am.group(1)), am.group(2)))
    return images, errors


def parse_ptx_listing(listing: str) -> Tuple[List[Tuple[int, str]], List[str]]:
    """Parse `cuobjdump --list-ptx` records using only the terminal `.(compute|sm)_XY[af]?.ptx` suffix."""
    images: List[Tuple[int, str]] = []
    errors: List[str] = []
    for raw in listing.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = PTX_RECORD_RE.match(line)
        if not m:
            if line.lower().startswith("ptx file"):
                errors.append(f"malformed PTX record: {line}")
            continue
        name = m.group(1)
        am = PTX_TERMINAL_ARCH_RE.search(name)
        if not am:
            errors.append(f"unrecognized PTX architecture in record: {line}")
            continue
        images.append((int(am.group(1)), am.group(2)))
    return images, errors


def is_loadable_cubin(arch_num: int, suffix: str) -> bool:
    return (arch_num == 121 and suffix in ("", "a", "f")) or (
        arch_num == 120 and suffix in ("", "f")
    )


def is_loadable_ptx(arch_num: int, suffix: str) -> bool:
    return (
        (suffix == "" and arch_num <= 121)
        or (arch_num == 121 and suffix in ("a", "f"))
        or (arch_num == 120 and suffix == "f")
    )


def check_elf_ptx_listings(
    elf_listing: str,
    ptx_listing: str,
    *,
    require_device_code: bool = True,
    require_sm121a_cubin: bool = False,
) -> Tuple[bool, str, bool, bool]:
    """Evaluate `cuobjdump --list-elf` and `--list-ptx` output.

    Returns `(ok, reason, has_cubin, has_ptx)`.
    """
    cubins, elf_errs = parse_elf_listing(elf_listing)
    ptxs, ptx_errs = parse_ptx_listing(ptx_listing)
    parse_errs = elf_errs + ptx_errs
    if parse_errs:
        return False, "; ".join(parse_errs), bool(cubins), bool(ptxs)

    has_cubin = bool(cubins)
    has_ptx = bool(ptxs)

    if not has_cubin and not has_ptx:
        if require_device_code or require_sm121a_cubin:
            return False, "no CUDA device code found", False, False
        return True, "no device code (allowed)", False, False

    if require_sm121a_cubin:
        if any(num == 121 and suf == "a" for num, suf in cubins):
            return True, "native sm_121a cubin present", has_cubin, has_ptx
        return False, "missing required native sm_121a cubin", has_cubin, has_ptx

    if any(is_loadable_cubin(num, suf) for num, suf in cubins) or any(
        is_loadable_ptx(num, suf) for num, suf in ptxs
    ):
        return True, "loadable sm_121 image(s) present", has_cubin, has_ptx
    return False, "device code present, but no image loads on sm_121", has_cubin, has_ptx


def scan_sass_text(
    sass_text: str,
    *,
    max_hits: int = 20,
    require_structure: bool = True,
    allowed_manifest: Optional[Mapping[str, ManifestEntry]] = DEFAULT_SM121_SASS_256_MANIFEST,
) -> Tuple[bool, Optional[str], List[Tuple[int, str, str]]]:
    """Scan `cuobjdump -sass` text for unreviewed or regressed `.256` memory ops.

    When `allowed_manifest` is provided, every `.256` op must belong to a listed
    function, use an exact allowed opcode (e.g. `LDG.E.ENL2.256`), and stay within
    both the per-occurrence and total count caps. Pass `allowed_manifest={}` for
    strict zero-`.256` scanning.

    Returns `(ok, structural_error, hits)` where each hit is `(line_no, kernel_name, line)`.
    """
    stripped = strip_c_comments_preserve_lines(sass_text)
    raw_lines = sass_text.splitlines()
    code_lines = stripped.splitlines()
    manifest = allowed_manifest if allowed_manifest is not None else {}

    cur_func = "<unknown>"
    func_count = 0
    insn_count = 0
    cur_occ_count = 0
    violation_count = 0
    total_counts: Dict[str, int] = collections.defaultdict(int)
    hits: List[Tuple[int, str, str]] = []

    for idx, code_line in enumerate(code_lines):
        raw_line = raw_lines[idx] if idx < len(raw_lines) else code_line
        if SASS_FUNC_PREFIX_RE.match(code_line):
            # Reject ambiguous Function header lines that also contain `;` or `.256` ops.
            if ";" in code_line or SASS_256_RE.search(code_line):
                violation_count += 1
                if len(hits) < max_hits:
                    hits.append((idx + 1, cur_func, f"ambiguous SASS Function header: {raw_line.strip()}"))
                continue
            fm = SASS_FUNC_RE.match(code_line)
            if not fm:
                violation_count += 1
                if len(hits) < max_hits:
                    hits.append((idx + 1, cur_func, f"malformed SASS Function header: {raw_line.strip()}"))
                continue
            cur_func = fm.group(1)
            func_count += 1
            cur_occ_count = 0
            continue
        if func_count > 0 and SASS_INSN_RE.search(code_line):
            insn_count += 1
        for m in SASS_256_RE.finditer(code_line):
            opcode = m.group(1)
            cur_occ_count += 1
            total_counts[cur_func] += 1
            rule = manifest.get(cur_func)
            violation: Optional[str] = None
            if rule is None:
                violation = f"unlisted function: {raw_line.strip()}"
            else:
                max_occ, max_tot, allowed_ops = rule
                if opcode not in allowed_ops:
                    violation = f"unreviewed opcode {opcode}: {raw_line.strip()}"
                elif cur_occ_count > max_occ:
                    violation = (
                        f"per-occurrence count {cur_occ_count} > cap {max_occ}: "
                        f"{raw_line.strip()}"
                    )
                elif total_counts[cur_func] > max_tot:
                    violation = (
                        f"total count {total_counts[cur_func]} > cap {max_tot}: "
                        f"{raw_line.strip()}"
                    )
            if violation is not None:
                violation_count += 1
                if len(hits) < max_hits:
                    hits.append((idx + 1, cur_func, violation))

    if require_structure and (func_count == 0 or insn_count == 0):
        return (
            False,
            "empty or incomplete SASS disassembly (missing 'Function :' section or decoded instructions)",
            hits,
        )
    if violation_count > 0:
        return False, None, hits
    return True, None, []


def _parse_ptx_decl_name(tokens: Sequence[str]) -> str:
    """Extract the exact complete PTX function identifier from declaration header tokens."""
    i = 0
    n = len(tokens)
    while i < n and tokens[i] in (".visible", ".extern", ".weak"):
        i += 1
    if i >= n or tokens[i] not in (".entry", ".func"):
        return "<unparsed>"
    i += 1
    # Optional return-parameter list `(...)` on `.func`
    if i < n and tokens[i] == "(":
        depth = 0
        while i < n:
            if tokens[i] == "(":
                depth += 1
            elif tokens[i] == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
    if i >= n:
        return "<unparsed>"
    name = tokens[i]
    if (
        name in ("(", ")", "{", "}", ";", ":", ",", "[", "]", "@", "!", "+", "-", "=")
        or name.startswith('"')
        or name.startswith(".")
    ):
        return "<unparsed>"
    return name


def scan_ptx_text(
    ptx_text: str,
    *,
    max_hits: int = 20,
    require_structure: bool = True,
    check_targets_loadable: bool = False,
    allowed_manifest: Optional[Mapping[str, ManifestEntry]] = DEFAULT_SM121_PTX_256_MANIFEST,
    shared_total_counts: Optional[Dict[str, int]] = None,
) -> Tuple[bool, Optional[str], List[Tuple[int, str]]]:
    """Scan PTX text in lexical order for unreviewed or regressed 256-bit load/store ops."""
    stripped = strip_c_comments_preserve_lines(ptx_text)
    raw_lines = ptx_text.splitlines()
    code_lines = stripped.splitlines()
    manifest = allowed_manifest if allowed_manifest is not None else {}

    has_version = False
    targets: List[Tuple[int, str]] = []
    for code_line in code_lines:
        if PTX_VERSION_DIR_RE.match(code_line):
            has_version = True
        tm = PTX_TARGET_DIR_RE.match(code_line)
        if tm:
            targets.append((int(tm.group(1)), tm.group(2)))

    has_body = False
    cur_func = "<none>"
    cur_occ_count = 0
    in_decl = False
    decl_tokens: List[str] = []
    brace_depth = 0
    in_func_body = False
    stmt_has_non_dir_token = False
    violation_count = 0
    total_counts: Dict[str, int] = (
        shared_total_counts if shared_total_counts is not None else collections.defaultdict(int)
    )
    hits: List[Tuple[int, str]] = []

    line_no = 1
    for tm in PTX_LEX_TOKEN_RE.finditer(stripped):
        tok = tm.group(0)
        if tok == "\n":
            line_no += 1
            continue
        if tok.startswith('"'):
            continue

        if tok == "{":
            if brace_depth == 0:
                if in_decl:
                    cur_func = _parse_ptx_decl_name(decl_tokens)
                    in_decl = False
                    decl_tokens = []
                    in_func_body = True
                    cur_occ_count = 0
                else:
                    cur_func = "<none>"
            brace_depth += 1
            continue

        if tok == "}":
            if brace_depth > 0:
                brace_depth -= 1
                if brace_depth == 0:
                    in_func_body = False
                    cur_func = "<none>"
                    cur_occ_count = 0
            continue

        if tok == ";":
            if in_decl and brace_depth == 0:
                in_decl = False
                decl_tokens = []
                cur_func = "<none>"
                cur_occ_count = 0
            elif stmt_has_non_dir_token:
                has_body = True
            stmt_has_non_dir_token = False
            continue

        if brace_depth == 0:
            if not in_decl and tok in (".entry", ".func"):
                in_decl = True
                decl_tokens = [tok]
                cur_func = "<unparsed>"
                cur_occ_count = 0
                has_body = True
                continue
            if in_decl:
                decl_tokens.append(tok)
                continue

        if not tok.startswith(".") and tok not in ("(", ")"):
            stmt_has_non_dir_token = True

        # Exact complete-token match against 256-bit PTX load/store opcodes.
        if PTX_WIDE_256_FULL_RE.fullmatch(tok):
            cur_occ_count += 1
            total_counts[cur_func] = total_counts.get(cur_func, 0) + 1
            raw_line = raw_lines[line_no - 1] if 0 < line_no <= len(raw_lines) else tok
            rule = manifest.get(cur_func)
            violation: Optional[str] = None
            if rule is None:
                violation = f"[{cur_func}] unlisted function: {raw_line.strip()}"
            else:
                max_occ, max_tot, allowed_ops = rule
                if tok not in allowed_ops:
                    violation = f"[{cur_func}] unreviewed opcode {tok}: {raw_line.strip()}"
                elif cur_occ_count > max_occ:
                    violation = (
                        f"[{cur_func}] per-occurrence count {cur_occ_count} > cap {max_occ}: "
                        f"{raw_line.strip()}"
                    )
                elif total_counts[cur_func] > max_tot:
                    violation = (
                        f"[{cur_func}] total count {total_counts[cur_func]} > cap {max_tot}: "
                        f"{raw_line.strip()}"
                    )
            if violation is not None:
                violation_count += 1
                if len(hits) < max_hits:
                    hits.append((line_no, violation))

    if require_structure and (not has_version or not targets or not has_body):
        return (
            False,
            "empty or incomplete PTX (requires .version, .target, and PTX body/instructions)",
            hits,
        )
    if check_targets_loadable and not any(is_loadable_ptx(n, s) for n, s in targets):
        return False, "embedded PTX .target directives are not loadable on sm_121", hits
    if violation_count > 0:
        return False, None, hits
    return True, None, []


def scan_ptx_file(
    ptx_path: Path,
    *,
    max_hits: int = 20,
    allowed_manifest: Optional[Mapping[str, ManifestEntry]] = DEFAULT_SM121_PTX_256_MANIFEST,
    shared_total_counts: Optional[Dict[str, int]] = None,
) -> Tuple[bool, Optional[str], List[Tuple[int, str]]]:
    text = ptx_path.read_text(encoding="utf-8", errors="replace")
    return scan_ptx_text(
        text,
        max_hits=max_hits,
        require_structure=True,
        allowed_manifest=allowed_manifest,
        shared_total_counts=shared_total_counts,
    )


def scan_ptx_dir(
    ptx_dir: Path,
    *,
    max_hits: int = 20,
    allowed_manifest: Optional[Mapping[str, ManifestEntry]] = DEFAULT_SM121_PTX_256_MANIFEST,
    shared_total_counts: Optional[Dict[str, int]] = None,
) -> Tuple[bool, int, List[str]]:
    """Scan all `*.ptx` files under `ptx_dir`. Fails closed if zero `.ptx` files exist."""
    if not ptx_dir.is_dir():
        return False, 0, [f"PTX directory not found: {ptx_dir}"]
    ptx_files = sorted(ptx_dir.rglob("*.ptx"))
    if not ptx_files:
        return False, 0, [f"No .ptx files found in {ptx_dir} (compile with --keep --keep-dir)"]

    totals: Dict[str, int] = (
        shared_total_counts if shared_total_counts is not None else collections.defaultdict(int)
    )
    errors: List[str] = []
    for ptx_file in ptx_files:
        ok, struct_err, hits = scan_ptx_file(
            ptx_file,
            max_hits=max_hits,
            allowed_manifest=allowed_manifest,
            shared_total_counts=totals,
        )
        if struct_err:
            errors.append(f"{ptx_file}: {struct_err}")
        elif not ok and not hits:
            errors.append(f"{ptx_file}: unreviewed or regressed 256-bit PTX op(s) found")
        for line_no, snippet in hits:
            errors.append(f"{ptx_file}:{line_no}: forbidden 256-bit PTX op: {snippet}")
    return len(errors) == 0, len(ptx_files), errors


def _interpret_listing(stdout: str, stderr: str, rc: int) -> Tuple[str, Optional[str]]:
    """Interpret `cuobjdump --list-elf` / `--list-ptx` without masking real failures."""
    has_records = any(
        ELF_RECORD_RE.match(ln) or PTX_RECORD_RE.match(ln)
        for ln in stdout.splitlines()
    )
    combined = f"{stdout}\n{stderr}"
    if NO_DEVICE_CODE in combined and not has_records and rc in (0, 1):
        return "", None
    if rc != 0:
        detail = (stderr.strip() or stdout.strip())[:240]
        return "", f"cuobjdump exited {rc}: {detail}"
    return stdout, None


def _interpret_dump(stdout: str, stderr: str, rc: int, label: str) -> Tuple[str, Optional[str]]:
    """Interpret `cuobjdump -sass` / `-ptx` strictly: always require rc == 0 and nonempty output."""
    if rc != 0:
        detail = (stderr.strip() or stdout.strip())[:240]
        return "", f"cuobjdump {label} exited {rc}: {detail}"
    if not stdout.strip():
        return "", f"cuobjdump {label} produced empty output for listed device image(s)"
    return stdout, None


def _run_cuobjdump_listing(cuobjdump_bin: str, flag: str, target: Path) -> Tuple[str, str, Optional[str]]:
    proc = subprocess.run(
        [cuobjdump_bin, "--all-fatbin", flag, str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    text, err = _interpret_listing(proc.stdout, proc.stderr, proc.returncode)
    return text, proc.stderr, err


def _run_cuobjdump_dump(cuobjdump_bin: str, flag: str, target: Path) -> Tuple[str, str, Optional[str]]:
    proc = subprocess.run(
        [cuobjdump_bin, "--all-fatbin", flag, str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    text, err = _interpret_dump(proc.stdout, proc.stderr, proc.returncode, flag)
    return text, proc.stderr, err


def resolve_cuobjdump(explicit: str) -> Optional[str]:
    if explicit:
        return explicit if os.path.isfile(explicit) and os.access(explicit, os.X_OK) else shutil.which(explicit)
    found = shutil.which("cuobjdump")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/cuobjdump", "/usr/local/cuda-13.5/bin/cuobjdump", "/usr/local/cuda-13.0/bin/cuobjdump"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Qualify GB10 (sm_121a) CUDA binaries and PTX against wrong-arch, .256 SASS, and 256-bit PTX regressions."
    )
    ap.add_argument(
        "files",
        nargs="*",
        help="Binary/object files to inspect via cuobjdump (for example build/libds41_fast.so).",
    )
    ap.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="FILE",
        help="Binary file that MUST contain loadable sm_121 device code (repeatable).",
    )
    ap.add_argument(
        "--allow-host-only",
        action="store_true",
        help="Allow positional FILE arguments with no CUDA device code (still strict for --require).",
    )
    ap.add_argument(
        "--require-sm121a-cubin",
        action="store_true",
        help="Require at least one native sm_121a cubin on every binary target (not just sm_120/sm_120f or PTX).",
    )
    ap.add_argument(
        "--skip-sass",
        action="store_true",
        help="Skip cuobjdump -sass scan for unreviewed 256-bit load/store instructions.",
    )
    ap.add_argument(
        "--strict-zero-sass-256",
        action="store_true",
        help="Forbid all .256 SASS ops (ignore reviewed baseline manifest).",
    )
    ap.add_argument(
        "--strict-zero-ptx-256",
        action="store_true",
        help="Forbid all 256-bit PTX ops (ignore reviewed baseline manifest).",
    )
    ap.add_argument(
        "--sass-manifest",
        default="",
        help="Optional JSON override for the reviewed per-kernel .256 SASS manifest.",
    )
    ap.add_argument(
        "--ptx-manifest",
        default="",
        help="Optional JSON override for the reviewed per-kernel 256-bit PTX manifest.",
    )
    ap.add_argument(
        "--ptx-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="Directory of retained .ptx files (from nvcc --keep) to scan for unreviewed 256-bit PTX ops.",
    )
    ap.add_argument(
        "--ptx",
        action="append",
        default=[],
        metavar="FILE",
        help="Individual .ptx file to scan for unreviewed 256-bit PTX ops (repeatable).",
    )
    ap.add_argument(
        "--cuobjdump",
        default="",
        help="Explicit path to cuobjdump binary (default: PATH or /usr/local/cuda/bin/cuobjdump).",
    )
    ap.add_argument(
        "--max-hits",
        type=int,
        default=20,
        help="Maximum violation lines to print per binary/PTX file (default: 20).",
    )
    args = ap.parse_args(argv)
    if args.require_sm121a_cubin and not (args.files or args.require):
        ap.error("--require-sm121a-cubin requires at least one binary FILE or --require FILE")
    if args.require_sm121a_cubin and args.allow_host_only:
        ap.error("--require-sm121a-cubin cannot be combined with --allow-host-only")
    if args.strict_zero_sass_256 and args.sass_manifest:
        ap.error("--strict-zero-sass-256 cannot be combined with --sass-manifest")
    if args.strict_zero_ptx_256 and args.ptx_manifest:
        ap.error("--strict-zero-ptx-256 cannot be combined with --ptx-manifest")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    targets: List[Tuple[Path, bool]] = [(Path(p), True) for p in args.require]
    targets.extend((Path(p), not args.allow_host_only) for p in args.files)
    ptx_dirs = [Path(d) for d in args.ptx_dir]
    ptx_files = [Path(p) for p in args.ptx]

    if not targets and not ptx_dirs and not ptx_files:
        print("ERROR: specify at least one binary FILE, --require FILE, --ptx-dir DIR, or --ptx FILE", file=sys.stderr)
        return 2

    try:
        if args.strict_zero_sass_256:
            sass_manifest: Mapping[str, ManifestEntry] = {}
        elif args.sass_manifest:
            sass_manifest = load_manifest_json(Path(args.sass_manifest))
        else:
            sass_manifest = DEFAULT_SM121_SASS_256_MANIFEST

        if args.strict_zero_ptx_256:
            ptx_manifest: Mapping[str, ManifestEntry] = {}
        elif args.ptx_manifest:
            ptx_manifest = load_manifest_json(Path(args.ptx_manifest))
        else:
            ptx_manifest = DEFAULT_SM121_PTX_256_MANIFEST
    except Exception as exc:
        print(f"ERROR: failed to load wide-op manifest: {exc}", file=sys.stderr)
        return 2

    cuobjdump_bin: Optional[str] = None
    if targets:
        cuobjdump_bin = resolve_cuobjdump(args.cuobjdump)
        if not cuobjdump_bin:
            print("ERROR: cuobjdump not found in PATH or /usr/local/cuda/bin (pass --cuobjdump)", file=sys.stderr)
            return 2

    failed = False
    max_hits = max(1, int(args.max_hits))

    for path, req_dev in targets:
        if not path.is_file():
            print(f"== {path}: FAIL (file not found)")
            failed = True
            continue
        assert cuobjdump_bin is not None
        elf, elf_err, elf_fail = _run_cuobjdump_listing(cuobjdump_bin, "--list-elf", path)
        ptx, ptx_err, ptx_fail = _run_cuobjdump_listing(cuobjdump_bin, "--list-ptx", path)
        tool_err = elf_fail or ptx_fail
        if tool_err:
            print(f"== {path}: FAIL ({tool_err})")
            failed = True
            continue

        ok, why, has_cubin, has_ptx = check_elf_ptx_listings(
            elf,
            ptx,
            require_device_code=req_dev,
            require_sm121a_cubin=args.require_sm121a_cubin,
        )
        sass_hits: List[Tuple[int, str, str]] = []
        ptx_hits: List[Tuple[int, str]] = []

        if ok and has_cubin and not args.skip_sass:
            sass_text, _, sass_fail = _run_cuobjdump_dump(cuobjdump_bin, "-sass", path)
            if sass_fail:
                ok, why = False, sass_fail
            else:
                sass_ok, sass_struct_err, sass_hits = scan_sass_text(
                    sass_text,
                    max_hits=max_hits,
                    require_structure=True,
                    allowed_manifest=sass_manifest,
                )
                if not sass_ok:
                    ok = False
                    why = sass_struct_err or f"unreviewed or regressed .256 SASS op(s) found ({len(sass_hits)} shown)"

        if ok and has_ptx:
            ptx_text, _, ptx_dump_fail = _run_cuobjdump_dump(cuobjdump_bin, "-ptx", path)
            if ptx_dump_fail:
                ok, why = False, ptx_dump_fail
            else:
                listed_cubins, _ = parse_elf_listing(elf)
                has_loadable_cubin = any(is_loadable_cubin(n, s) for n, s in listed_cubins)
                ptx_ok, ptx_struct_err, ptx_hits = scan_ptx_text(
                    ptx_text,
                    max_hits=max_hits,
                    require_structure=True,
                    check_targets_loadable=not has_loadable_cubin,
                    allowed_manifest=ptx_manifest,
                )
                if not ptx_ok:
                    ok = False
                    why = ptx_struct_err or f"unreviewed or regressed 256-bit PTX op(s) found ({len(ptx_hits)} shown)"

        print(f"== {path}: {'PASS' if ok else 'FAIL'} ({why})")
        for line in (elf + "\n" + ptx + "\n" + elf_err + "\n" + ptx_err).splitlines():
            if line.strip():
                print(f"   {line.strip()}")
        for line_no, func, snippet in sass_hits:
            print(f"   SASS:{line_no} [{func}]: {snippet}")
        for line_no, snippet in ptx_hits:
            print(f"   PTX:{line_no}: {snippet}")
        if not ok:
            failed = True

    shared_ptx_totals: Dict[str, int] = collections.defaultdict(int)
    for pdir in ptx_dirs:
        ok, n_files, errs = scan_ptx_dir(
            pdir,
            max_hits=max_hits,
            allowed_manifest=ptx_manifest,
            shared_total_counts=shared_ptx_totals,
        )
        print(f"== {pdir} (ptx-dir, {n_files} file(s)): {'PASS' if ok else 'FAIL'}")
        for e in errs:
            print(f"   {e}")
        if not ok:
            failed = True

    for pfile in ptx_files:
        if not pfile.is_file():
            print(f"== {pfile} (ptx): FAIL (file not found)")
            failed = True
            continue
        ok, struct_err, hits = scan_ptx_file(
            pfile,
            max_hits=max_hits,
            allowed_manifest=ptx_manifest,
            shared_total_counts=shared_ptx_totals,
        )
        detail = struct_err if struct_err else f"{len(hits)} unreviewed 256-bit hit(s)"
        print(f"== {pfile} (ptx): {'PASS' if ok else 'FAIL'} ({detail})")
        for line_no, snippet in hits:
            print(f"   {pfile}:{line_no}: {snippet}")
        if not ok:
            failed = True

    print("sm_121 binary qualification scan " + ("FAILED" if failed else "PASSED"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
