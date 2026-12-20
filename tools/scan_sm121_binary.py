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
  2. Zero 256-bit SASS memory instructions (`LDG/STG/LD/ST...256`) via
     `cuobjdump --all-fatbin -sass` (fails closed on nonzero exit or empty/unrecognized dump).
  3. Zero 256-bit vector PTX loads/stores (`.v8.{b,s,u,f}32` and `.v4.{b,s,u,f}64`)
     across embedded PTX (`cuobjdump --all-fatbin -ptx`) and any `--ptx-dir` /
     `--ptx` files from `nvcc --keep` (fails closed on empty/malformed PTX).

Zero external dependencies (Python 3 stdlib only).

Usage examples:
  python3 tools/scan_sm121_binary.py build/libds41_fast.so
  python3 tools/scan_sm121_binary.py --require-sm121a-cubin build/libds41_fast.so --ptx-dir build/keep
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

ELF_RECORD_RE = re.compile(r"^\s*ELF\s+file\s+\d+\s*:\s*(.+?)\s*$")
PTX_RECORD_RE = re.compile(r"^\s*PTX\s+file\s+\d+\s*:\s*(.+?)\s*$")
ELF_TERMINAL_ARCH_RE = re.compile(r"\.sm_(\d+)([af]?)\.cubin$")
PTX_TERMINAL_ARCH_RE = re.compile(r"\.(?:compute|sm)_(\d+)([af]?)\.ptx$")
PTX_TARGET_DIR_RE = re.compile(r"^\s*\.target\s+(?:sm|compute)_(\d+)([af]?)\b")
PTX_VERSION_DIR_RE = re.compile(r"^\s*\.version\s+\d+\.\d+\b")

SASS_256_RE = re.compile(r"\b(?:LDG|STG|LD|ST)(?:\.[A-Z0-9_]+)*\.256\b")
SASS_INSN_RE = re.compile(r"\b[A-Z][A-Z0-9_.]*\b[^;]*;")
PTX_WIDE_256_RE = re.compile(
    r"\b(?:ld|st)(?:\.[\w:]+)*\.(?:v8\.[bsuf]32|v4\.[bsuf]64)\b"
)
PTX_INSN_RE = re.compile(r"^(?:@!?%?\w+\s+)?[a-z][a-z0-9_.]*\b[^;]*;")
PTX_FUNC_DECL_RE = re.compile(r"^(?:\.(?:visible|extern|weak)\s+)?\.(?:entry|func)\b")
SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(.+?)\s*$")
NO_DEVICE_CODE = "does not contain device code"


def strip_c_comments_preserve_lines(text: str) -> str:
    """Strip C/C++ `//` and multiline `/* ... */` comments while preserving exact line numbers."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_block = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_block:
            if ch == "*" and nxt == "/":
                out.append("  ")
                in_block = False
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            in_block = True
            i += 2
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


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
    sass_text: str, *, max_hits: int = 20, require_structure: bool = True
) -> Tuple[bool, Optional[str], List[Tuple[int, str, str]]]:
    """Scan `cuobjdump -sass` text for forbidden `.256` memory ops.

    Returns `(ok, structural_error, hits)` where each hit is `(line_no, kernel_name, line)`.
    """
    stripped = strip_c_comments_preserve_lines(sass_text)
    raw_lines = sass_text.splitlines()
    code_lines = stripped.splitlines()
    cur_func = "<unknown>"
    func_count = 0
    insn_count = 0
    hits: List[Tuple[int, str, str]] = []

    for idx, code_line in enumerate(code_lines):
        raw_line = raw_lines[idx] if idx < len(raw_lines) else code_line
        fm = SASS_FUNC_RE.match(raw_line)
        if fm:
            cur_func = fm.group(1)
            func_count += 1
            continue
        if func_count > 0 and SASS_INSN_RE.search(code_line):
            insn_count += 1
        if SASS_256_RE.search(code_line):
            hits.append((idx + 1, cur_func, raw_line.strip()))
            if len(hits) >= max_hits:
                break

    if require_structure and (func_count == 0 or insn_count == 0):
        return (
            False,
            "empty or incomplete SASS disassembly (missing 'Function :' section or decoded instructions)",
            hits,
        )
    if hits:
        return False, None, hits
    return True, None, []


def scan_ptx_text(
    ptx_text: str,
    *,
    max_hits: int = 20,
    require_structure: bool = True,
    check_targets_loadable: bool = False,
) -> Tuple[bool, Optional[str], List[Tuple[int, str]]]:
    """Scan PTX text for forbidden 256-bit `.v8.[bsuf]32` / `.v4.[bsuf]64` loads/stores."""
    stripped = strip_c_comments_preserve_lines(ptx_text)
    raw_lines = ptx_text.splitlines()
    code_lines = stripped.splitlines()

    has_version = False
    targets: List[Tuple[int, str]] = []
    has_body = False
    hits: List[Tuple[int, str]] = []

    for idx, code_line in enumerate(code_lines):
        raw_line = raw_lines[idx] if idx < len(raw_lines) else code_line
        sline = code_line.strip()
        if PTX_VERSION_DIR_RE.match(code_line):
            has_version = True
        tm = PTX_TARGET_DIR_RE.match(code_line)
        if tm:
            targets.append((int(tm.group(1)), tm.group(2)))
        elif sline and not PTX_VERSION_DIR_RE.match(code_line):
            if PTX_INSN_RE.match(sline) or PTX_FUNC_DECL_RE.match(sline):
                has_body = True
        if PTX_WIDE_256_RE.search(code_line):
            hits.append((idx + 1, raw_line.strip()))
            if len(hits) >= max_hits:
                break

    if require_structure and (not has_version or not targets or not has_body):
        return (
            False,
            "empty or incomplete PTX (requires .version, .target, and PTX body/instructions)",
            hits,
        )
    if check_targets_loadable and not any(is_loadable_ptx(n, s) for n, s in targets):
        return False, "embedded PTX .target directives are not loadable on sm_121", hits
    if hits:
        return False, None, hits
    return True, None, []


def scan_ptx_file(
    ptx_path: Path, *, max_hits: int = 20
) -> Tuple[bool, Optional[str], List[Tuple[int, str]]]:
    text = ptx_path.read_text(encoding="utf-8", errors="replace")
    return scan_ptx_text(text, max_hits=max_hits, require_structure=True)


def scan_ptx_dir(ptx_dir: Path, *, max_hits: int = 20) -> Tuple[bool, int, List[str]]:
    """Scan all `*.ptx` files under `ptx_dir`. Fails closed if zero `.ptx` files exist."""
    if not ptx_dir.is_dir():
        return False, 0, [f"PTX directory not found: {ptx_dir}"]
    ptx_files = sorted(ptx_dir.rglob("*.ptx"))
    if not ptx_files:
        return False, 0, [f"No .ptx files found in {ptx_dir} (compile with --keep --keep-dir)"]

    errors: List[str] = []
    for ptx_file in ptx_files:
        ok, struct_err, hits = scan_ptx_file(ptx_file, max_hits=max_hits)
        if struct_err:
            errors.append(f"{ptx_file}: {struct_err}")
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
        description="Qualify GB10 (sm_121a) CUDA binaries and PTX against wrong-arch, .256 SASS, and 256-bit PTX traps."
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
        help="Skip cuobjdump -sass scan for forbidden 256-bit load/store instructions.",
    )
    ap.add_argument(
        "--ptx-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="Directory of retained .ptx files (from nvcc --keep) to scan for forbidden 256-bit PTX ops.",
    )
    ap.add_argument(
        "--ptx",
        action="append",
        default=[],
        metavar="FILE",
        help="Individual .ptx file to scan for forbidden 256-bit PTX ops (repeatable).",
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
                    sass_text, max_hits=max_hits, require_structure=True
                )
                if not sass_ok:
                    ok = False
                    why = sass_struct_err or f"forbidden .256 SASS load/store instruction(s) found ({len(sass_hits)} shown)"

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
                )
                if not ptx_ok:
                    ok = False
                    why = ptx_struct_err or f"forbidden 256-bit PTX instruction(s) found ({len(ptx_hits)} shown)"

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

    for pdir in ptx_dirs:
        ok, n_files, errs = scan_ptx_dir(pdir, max_hits=max_hits)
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
        ok, struct_err, hits = scan_ptx_file(pfile, max_hits=max_hits)
        detail = struct_err if struct_err else f"{len(hits)} forbidden 256-bit hit(s)"
        print(f"== {pfile} (ptx): {'PASS' if ok else 'FAIL'} ({detail})")
        for line_no, snippet in hits:
            print(f"   {pfile}:{line_no}: {snippet}")
        if not ok:
            failed = True

    print("sm_121 binary qualification scan " + ("FAILED" if failed else "PASSED"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
