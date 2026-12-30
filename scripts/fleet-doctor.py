#!/usr/bin/env python3
"""
scripts/fleet-doctor.py — Pre-Flight Node & Cluster Health Diagnostics for ds41-fast

Credits & Attribution:
  - MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
    `scripts/fleet-doctor.py`, Apache-2.0): automated pre-flight host & RoCE check.
  - Christopher Owen (`@christopherowen`, `christopherowen/spark-ds41f`, Apache-2.0):
    original fleet-doctor and pack-header integrity verification concept.

Checks:
  1. MemAvailable >= threshold (default 3072 MiB across all topologies; override via --min-free-mib)
  2. vm.watermark_boost_factor == 0 (prevents kswapd stalls on GB10 unified RAM)
  3. RoCE interface MTU == expected MTU (default 9000 for direct dual-rail TP=2)
  4. InfiniBand / RoCE hardware & port error counters (single-snapshot nonzero check; for before/after deltas use tools/bench_full_suite.py --check-rdma-hosts)
  5. Pack & DS41EXPB expert-pack presence and header magic / layout validation
  6. Critical DS41_* runtime environment snapshot & deterministic parity digest
  7. MemTotal and Kexec HandOver (KHO): memory that the kernel keeps for itself. Only warns
  8. vm.swappiness: 0 is recommended (fewer writes to the SSD). Only a note, never a warning
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DS41EXPB_MAGIC = b"DS41EXPB"
DS41EXPB_HEADER_MIN_BYTES = 128
DS41EXPB_MIN_DATA_OFFSET = 131072  # align_up(256 + N*64, 131072); 1 MiB for 40x384

# MemTotal of a DGX Spark in MiB: 124,610 with kernel 6.17.0-1032-nvidia (read on six machines). From boot logs that other
# owners posted: about 122,600 with kernel 6.11, and about 115,200 where 7 to 9 GiB were missing. The limit lies between the
# last two, so a healthy older system gets no warning.
SPARK_MEM_TOTAL_MIB = 124610
SPARK_LOW_MEM_TOTAL_MIB = 120000

ROCE_ERROR_COUNTERS: Tuple[str, ...] = (
    "port_rcv_errors",
    "port_xmit_discards",
    "local_link_integrity_errors",
    "link_downed",
    "excessive_buffer_overrun_errors",
    "out_of_sequence",
    "packet_seq_err",
    "rnr_nak_retry_err",
)

PARITY_ENV_KEYS: Tuple[str, ...] = (
    "DS41_WORLD_SIZE",
    "DS41_MIN_FREE_MIB",
    "DS41_ROCE_TD_VERBS",
    "DS41_ROCE_NAP",
    "DS41_RDMA_PROXY_CPU",
    "DS41_DECODE_SHORT_IDX_SKIP",
    "DS41_PTX_L2_DISCARD",
    "DS41_CUDA_GRAPH",
    "DS41_BATCH_INVARIANT_EXACT",
    "MALLOC_ARENA_MAX",
    "MALLOC_MMAP_THRESHOLD_",
    "MALLOC_TRIM_THRESHOLD_",
)


def check_mem_available(meminfo_path: Path, min_free_mib: int) -> Dict[str, Any]:
    if not meminfo_path.is_file():
        return {
            "name": "mem_available",
            "status": "skip",
            "detail": f"{meminfo_path} not present (non-Linux host)",
        }
    avail_kb: Optional[int] = None
    total_kb: Optional[int] = None
    for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                avail_kb = int(parts[1])
        elif line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total_kb = int(parts[1])
    if avail_kb is None:
        return {
            "name": "mem_available",
            "status": "fail",
            "detail": f"MemAvailable missing in {meminfo_path}",
        }
    avail_mib = avail_kb // 1024
    total_mib = (total_kb // 1024) if total_kb is not None else None
    ok = avail_mib >= min_free_mib
    return {
        "name": "mem_available",
        "status": "pass" if ok else "fail",
        "mem_available_mib": avail_mib,
        "mem_total_mib": total_mib,
        "min_free_mib": min_free_mib,
        "detail": f"MemAvailable={avail_mib} MiB (min={min_free_mib} MiB)",
    }


def kho_state(release: str, cmdline: str, kernel_config: Optional[str]) -> str:
    """Whether the kernel reserves memory for Kexec HandOver (KHO): "off", or a text that says why it is or may be on."""
    enabled: Optional[bool] = None
    for value in re.findall(r"(?:^|\s)kho=(\S*)", cmdline):  # read like the kernel does (kstrtobool), the last one counts
        if re.match(r"[ety1]|on", value, re.I):
            enabled = True
        elif re.match(r"[dfn0]|of", value, re.I):
            enabled = False
    if enabled is not None:
        return "is on (kernel command line)" if enabled else "off"
    if kernel_config is not None:
        on = re.search(r"^CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y$", kernel_config, re.M)
        return "is on (default of this kernel, no kho=off on its command line)" if on else "off"
    # 7.0.0-1019-nvidia turns it on by default, 7.0.0-1025 and 7.0.0-1027 do not.
    return "may be on (default of some 7.x kernels, no kho=off on the command line)" if release.startswith("7.") else "off"


def check_kernel_reserve(meminfo_path: Path, osrelease_path: Path, cmdline_path: Path, boot_dir: Path) -> Dict[str, Any]:
    """Warns when the kernel seems to keep several GiB for itself. Never fails: its effect on ds41-fast is not measured."""
    def read(path: Path) -> Optional[str]:
        try:
            return path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None

    total = re.search(r"^MemTotal:\s+(\d+)", read(meminfo_path) or "", re.M)
    release = read(osrelease_path)
    if total is None or not release:
        return {
            "name": "kernel_reserve",
            "status": "skip",
            "detail": f"{meminfo_path} or {osrelease_path} not readable (non-Linux host)",
        }
    total_mib = int(total[1]) // 1024
    kho = kho_state(release, read(cmdline_path) or "", read(boot_dir / f"config-{release}"))
    notes: List[str] = []
    if total_mib < SPARK_LOW_MEM_TOTAL_MIB:
        notes.append(f"a DGX Spark usually has about {SPARK_MEM_TOTAL_MIB} MiB")
    if kho != "off":
        # Its own check: Linux can count the reserved memory in MemTotal although only some allocations may use it.
        notes.append(f"Kexec HandOver {kho}, and other owners report 7 to 9 GiB less memory with it")
    detail = f"MemTotal={total_mib} MiB, kernel {release}"
    if notes:
        detail += f"; {'; '.join(notes)}. Only a warning, see docs/running.md"
    return {
        "name": "kernel_reserve",
        "status": "warn" if notes else "pass",
        "mem_total_mib": total_mib,
        "kernel": release,
        "kho": kho,
        "detail": detail,
    }


def check_watermark_boost(sysctl_path: Path) -> Dict[str, Any]:
    if not sysctl_path.is_file():
        return {
            "name": "vm_watermark_boost_factor",
            "status": "skip",
            "detail": f"{sysctl_path} not present",
        }
    raw = sysctl_path.read_text(encoding="utf-8", errors="replace").strip()
    try:
        val = int(raw)
    except ValueError:
        return {
            "name": "vm_watermark_boost_factor",
            "status": "fail",
            "detail": f"unparseable value {raw!r} in {sysctl_path}",
        }
    ok = val == 0
    return {
        "name": "vm_watermark_boost_factor",
        "status": "pass" if ok else "warn",
        "value": val,
        "detail": (
            "vm.watermark_boost_factor=0"
            if ok
            else f"vm.watermark_boost_factor={val} (recommend 0 via sysctl -w vm.watermark_boost_factor=0)"
        ),
    }


def check_swappiness(sysctl_path: Path) -> Dict[str, Any]:
    """Only a note: another value costs writes to the SSD, and no server fails because of it."""
    name = "vm_swappiness"
    try:
        val = int(sysctl_path.read_text(encoding="utf-8", errors="replace").strip())
    except (OSError, ValueError):
        return {"name": name, "status": "skip", "detail": f"{sysctl_path} not readable"}
    note = "" if val == 0 else " (note: 0 writes less to the SSD: sudo sysctl vm.swappiness=0)"
    return {"name": name, "status": "pass", "value": val, "detail": f"vm.swappiness={val}{note}"}


def check_roce_mtu(
    sys_net_dir: Path,
    ifaces: Sequence[str],
    expected_mtu: int,
) -> Dict[str, Any]:
    if not sys_net_dir.is_dir():
        return {
            "name": "roce_mtu",
            "status": "skip",
            "detail": f"{sys_net_dir} not present",
        }
    target_ifaces = list(ifaces)
    if not target_ifaces:
        for entry in sorted(sys_net_dir.iterdir()):
            if entry.name.startswith(("enp", "ens", "roce", "eth")) and (entry / "mtu").is_file():
                target_ifaces.append(entry.name)
    if not target_ifaces:
        return {
            "name": "roce_mtu",
            "status": "warn",
            "detail": "no candidate network interfaces found",
        }
    results: Dict[str, Any] = {}
    all_ok = True
    for iface in target_ifaces:
        mtu_file = sys_net_dir / iface / "mtu"
        if not mtu_file.is_file():
            results[iface] = {"status": "missing"}
            all_ok = False
            continue
        raw = mtu_file.read_text(encoding="utf-8", errors="replace").strip()
        try:
            mtu = int(raw)
        except ValueError:
            results[iface] = {"status": "invalid", "raw": raw}
            all_ok = False
            continue
        ok = mtu == expected_mtu
        results[iface] = {"mtu": mtu, "expected": expected_mtu, "ok": ok}
        if not ok:
            all_ok = False
    return {
        "name": "roce_mtu",
        "status": "pass" if all_ok else "fail",
        "expected_mtu": expected_mtu,
        "interfaces": results,
        "detail": (
            f"all {len(target_ifaces)} iface(s) match MTU {expected_mtu}"
            if all_ok
            else f"MTU mismatch against expected {expected_mtu}: {results}"
        ),
    }


def check_roce_counters(sys_ib_dir: Path) -> Dict[str, Any]:
    if not sys_ib_dir.is_dir():
        return {
            "name": "roce_counters",
            "status": "skip",
            "detail": f"{sys_ib_dir} not present",
        }
    nonzero: Dict[str, int] = {}
    ports_scanned = 0
    for dev in sorted(sys_ib_dir.iterdir()):
        ports_dir = dev / "ports"
        if not ports_dir.is_dir():
            continue
        for port in sorted(ports_dir.iterdir()):
            if not port.is_dir():
                continue
            ports_scanned += 1
            for sub in ("counters", "hw_counters"):
                cdir = port / sub
                if not cdir.is_dir():
                    continue
                for cname in ROCE_ERROR_COUNTERS:
                    cfile = cdir / cname
                    if not cfile.is_file():
                        continue
                    raw = cfile.read_text(encoding="utf-8", errors="replace").strip()
                    if raw.isdigit():
                        val = int(raw)
                        if val > 0:
                            nonzero[f"{dev.name}:p{port.name}:{cname}"] = val
    if ports_scanned == 0:
        return {
            "name": "roce_counters",
            "status": "warn",
            "detail": f"no InfiniBand/RoCE ports found under {sys_ib_dir}",
        }
    return {
        "name": "roce_counters",
        "status": "pass" if not nonzero else "warn",
        "ports_scanned": ports_scanned,
        "nonzero_error_counters": nonzero,
        "detail": (
            f"{ports_scanned} RoCE port(s) clean (0 hardware/port error counters)"
            if not nonzero
            else f"non-zero RoCE error counters detected: {nonzero}"
        ),
    }


def validate_ds41expb_header(path: Path, want_rank: int, want_world: int) -> Tuple[bool, str]:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(DS41EXPB_HEADER_MIN_BYTES)
        file_bytes = path.stat().st_size
    except OSError as exc:
        return False, f"read error: {exc}"
    if len(hdr) < DS41EXPB_HEADER_MIN_BYTES:
        return False, f"truncated header ({len(hdr)} B < {DS41EXPB_HEADER_MIN_BYTES} B)"
    magic = hdr[:8]
    if magic != DS41EXPB_MAGIC:
        return False, f"bad magic {magic!r} (expected {DS41EXPB_MAGIC!r})"
    version, rank, world_size, flags = struct.unpack("<IIII", hdr[8:24])
    if version < 1:
        return False, f"invalid version {version}"
    if world_size == 0 or rank >= world_size:
        return False, f"invalid rank/world_size ({rank}/{world_size})"
    if (rank, world_size) != (want_rank, want_world):
        return False, f"made for rank {rank} of {world_size}, expected rank {want_rank} of {want_world}"
    (data_offset,) = struct.unpack("<Q", hdr[112:120])
    (total_bytes,) = struct.unpack("<Q", hdr[120:128])
    if data_offset < DS41EXPB_MIN_DATA_OFFSET or (data_offset % 4096) != 0:
        return False, f"unexpected data_offset={data_offset} (expected >= {DS41EXPB_MIN_DATA_OFFSET}, 4 KiB aligned)"
    if file_bytes != total_bytes:
        return False, f"file has {file_bytes} B, header says {total_bytes} B"
    return True, (
        f"DS41EXPB v{version} rank={rank}/{world_size} "
        f"flags=0x{flags:x} data_offset={data_offset}"
    )


def check_pack_presence(
    pack_dir: Optional[Path],
    rank: Optional[int],
    world_size: int,
) -> Dict[str, Any]:
    if pack_dir is None:
        return {
            "name": "pack_presence",
            "status": "skip",
            "detail": "no --pack-dir specified",
        }
    if not pack_dir.is_dir():
        return {
            "name": "pack_presence",
            "status": "fail",
            "detail": f"pack directory not found: {pack_dir}",
        }
    ranks = [rank] if rank is not None else list(range(world_size))
    found: Dict[str, Any] = {}
    problems: List[str] = []
    for r in ranks:
        ds41_file = pack_dir / f"rank{r}.ds41"
        exp_file = pack_dir / f"rank{r}.experts.bin"
        entry: Dict[str, Any] = {
            "ds41_exists": ds41_file.is_file(),
            "ds41_bytes": ds41_file.stat().st_size if ds41_file.is_file() else 0,
        }
        if not ds41_file.is_file():
            problems.append(f"missing {ds41_file.name}")
        if world_size in (1, 2):
            entry["experts_exists"] = exp_file.is_file()
            if not exp_file.is_file():
                problems.append(f"missing {exp_file.name} (one and two nodes read their experts from it)")
            else:
                ok_hdr, msg = validate_ds41expb_header(exp_file, r, world_size)
                entry["experts_header_ok"] = ok_hdr
                entry["experts_header"] = msg
                if not ok_hdr:
                    problems.append(f"{exp_file.name}: {msg}")
        found[f"rank{r}"] = entry
    return {
        "name": "pack_presence",
        "status": "pass" if not problems else "fail",
        "pack_dir": str(pack_dir),
        "ranks": found,
        "detail": (
            f"verified pack files for rank(s) {ranks} (WORLD={world_size})"
            if not problems
            else "; ".join(problems)
        ),
    }


def compute_env_parity_digest(env: Dict[str, str]) -> Dict[str, Any]:
    snapshot = {k: env.get(k, "<unset>") for k in PARITY_ENV_KEYS}
    payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return {
        "name": "env_parity_snapshot",
        "status": "pass",
        "digest16": digest,
        "env": snapshot,
        "detail": f"env parity digest={digest}",
    }


def run_doctor(args: argparse.Namespace) -> Tuple[int, Dict[str, Any]]:
    min_free = args.min_free_mib
    if min_free is None:
        min_free = 3072  # the default of the launcher, for every number of Sparks
    cable = args.world_size > 1 or bool(args.roce_ifaces)  # one Spark needs none

    checks: List[Dict[str, Any]] = [
        check_mem_available(Path(args.meminfo), min_free),
        check_kernel_reserve(Path(args.meminfo), Path(args.osrelease), Path(args.cmdline), Path(args.boot_dir)),
        check_watermark_boost(Path(args.watermark_boost_path)),
        check_swappiness(Path(args.swappiness_path)),
        *([check_roce_mtu(Path(args.sys_net), args.roce_ifaces, args.expected_mtu),
           check_roce_counters(Path(args.sys_ib))] if cable else []),
        check_pack_presence(Path(args.pack_dir) if args.pack_dir else None, args.rank, args.world_size),
        compute_env_parity_digest(dict(os.environ)),
    ]

    has_fail = any(c["status"] == "fail" for c in checks)
    has_warn = any(c["status"] == "warn" for c in checks)
    overall = "fail" if has_fail else ("warn" if has_warn else "pass")
    rc = 1 if has_fail else (2 if (has_warn and args.strict) else 0)
    return rc, {"overall": overall, "world_size": args.world_size, "checks": checks}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pre-flight host, RoCEv2, unified-memory, and DS41EXPB pack diagnostics."
    )
    p.add_argument("--world-size", type=int, default=2, choices=(1, 2, 3, 4))
    p.add_argument("--rank", type=int, default=None, help="Check a single rank pack file (default: all ranks)")
    p.add_argument("--pack-dir", type=str, default=None, help="Directory containing rank{r}.ds41 / rank{r}.experts.bin")
    p.add_argument("--min-free-mib", type=int, default=None, help="Minimum MemAvailable MiB (default: 3072)")
    p.add_argument("--expected-mtu", type=int, default=9000, help="Expected RoCE interface MTU (default: 9000)")
    p.add_argument("--roce-ifaces", nargs="*", default=[], help="Explicit RoCE interface names to inspect (one Spark: checked only if given)")
    p.add_argument("--meminfo", type=str, default="/proc/meminfo")
    p.add_argument("--osrelease", type=str, default="/proc/sys/kernel/osrelease")
    p.add_argument("--cmdline", type=str, default="/proc/cmdline")
    p.add_argument("--boot-dir", type=str, default="/boot", help="Directory with config-<kernel release>")
    p.add_argument("--watermark-boost-path", type=str, default="/proc/sys/vm/watermark_boost_factor")
    p.add_argument("--swappiness-path", type=str, default="/proc/sys/vm/swappiness")
    p.add_argument("--sys-net", type=str, default="/sys/class/net")
    p.add_argument("--sys-ib", type=str, default="/sys/class/infiniband")
    p.add_argument("--strict", action="store_true", help="Exit 2 on warnings")
    p.add_argument("--json", action="store_true", help="Emit JSON report")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    rc, report = run_doctor(args)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"fleet-doctor (WORLD={report['world_size']}): {report['overall'].upper()}")
        for chk in report["checks"]:
            print(f"  [{chk['status'].upper():4s}] {chk['name']}: {chk['detail']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
