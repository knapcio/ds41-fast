#!/usr/bin/env python3
"""
scripts/check_fw.py — Read-only pre-flight cluster firmware, driver, RDMA link,
and binary SHA-256 parity checker for ds41-fast (`scripts/cluster_start.sh --check-fw`).

Strictly read-only (never requires sudo, never modifies nodes, never hardcodes
private IPs or hostnames). Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


# Compact POSIX-compatible probe script sent over SSH by `cluster_start.sh --check-fw`.
# Arguments: $1 = DS41_SERVE_BIN, $2 = DS41_LIB, $3 = DS41_CUDA_LIB_DIR, $4 = REQUIRE_CUBLASLT (0|1)
PROBE_SCRIPT = r"""
BIN_IN="$1"; LIB_IN="$2"; CUDA_LIB_IN="$3"; REQ_CUBLASLT="${4:-0}"
expand_path() { case "$1" in "~/"*) printf '%s\n' "$HOME/${1#\~/}" ;; *) printf '%s\n' "$1" ;; esac; }
BIN="$(expand_path "$BIN_IN")"
LIB="$(expand_path "$LIB_IN")"
CUDA_LIB="$(expand_path "$CUDA_LIB_IN")"

sha_of() {
  if [ ! -f "$1" ]; then printf 'missing\n'; return 0; fi
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" 2>/dev/null | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" 2>/dev/null | awk '{print $1}'
  else
    printf 'unavailable\n'
  fi
}

DRIVER="missing"
CUDA_DRV="none"
if command -v nvidia-smi >/dev/null 2>&1; then
  if d_out="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)"; then
    d="$(printf '%s\n' "$d_out" | head -n 1 | tr -d ' \r\t')"
    [ -n "$d" ] && DRIVER="$d"
  else
    DRIVER="failed"
  fi
  if smi_out="$(nvidia-smi 2>/dev/null)"; then
    c="$(printf '%s\n' "$smi_out" | sed -n 's/.*CUDA Version: *\([0-9][0-9.]*\).*/\1/p' | head -n 1)"
    [ -n "$c" ] && CUDA_DRV="$c"
  fi
fi

CUDA_TK="none"
if command -v nvcc >/dev/null 2>&1; then
  if t_out="$(nvcc --version 2>/dev/null)"; then
    t="$(printf '%s\n' "$t_out" | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1)"
    [ -n "$t" ] && CUDA_TK="$t"
  fi
elif [ -n "$CUDA_LIB" ] && [ -r "$CUDA_LIB/../version.json" ]; then
  t="$(sed -n 's/.*"version" *: *"\([0-9][0-9.]*\)".*/\1/p' "$CUDA_LIB/../version.json" | head -n 1)"
  [ -n "$t" ] && CUDA_TK="$t"
fi

CUBLASLT_NAME="none"
CUBLASLT_SHA="none"
if [ -n "$CUDA_LIB" ]; then
  clt=""
  if [ -e "$CUDA_LIB/libcublasLt.so.13" ]; then
    clt="$CUDA_LIB/libcublasLt.so.13"
  elif [ -e "$CUDA_LIB/libcublasLt.so" ]; then
    clt="$CUDA_LIB/libcublasLt.so"
  fi
  if [ -n "$clt" ]; then
    if command -v readlink >/dev/null 2>&1 && resolved="$(readlink -f "$clt" 2>/dev/null)" && [ -n "$resolved" ]; then
      CUBLASLT_NAME="$(basename "$resolved")"
      CUBLASLT_SHA="$(sha_of "$resolved")"
    else
      CUBLASLT_NAME="$(basename "$clt")"
      CUBLASLT_SHA="$(sha_of "$clt")"
    fi
  elif [ "$REQ_CUBLASLT" = "1" ]; then
    CUBLASLT_NAME="missing"
    CUBLASLT_SHA="missing"
  fi
fi

KERNEL="$(uname -r 2>/dev/null || echo unknown)"
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
if [ -r /etc/os-release ]; then
  p="$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release | head -n 1 | tr -d '"')"
  [ -n "$p" ] && OS_NAME="$p"
fi

printf 'DRIVER=%s\n' "$DRIVER"
printf 'CUDA_DRIVER=%s\n' "$CUDA_DRV"
printf 'CUDA_TOOLKIT=%s\n' "$CUDA_TK"
printf 'CUBLASLT_NAME=%s\n' "$CUBLASLT_NAME"
printf 'CUBLASLT_SHA=%s\n' "$CUBLASLT_SHA"
printf 'KERNEL=%s\n' "$KERNEL"
printf 'OS=%s\n' "$OS_NAME"
printf 'BIN_SHA=%s\n' "$(sha_of "$BIN")"
printf 'LIB_SHA=%s\n' "$(sha_of "$LIB")"

# Prefer sysfs /sys/class/infiniband (zero extra tools, deterministic per-port fields);
# fall back to `ibv_devinfo -v` when sysfs is unavailable.
FOUND_SYSFS=0
if [ -d /sys/class/infiniband ]; then
  for devdir in /sys/class/infiniband/*; do
    [ -d "$devdir" ] || continue
    FOUND_SYSFS=1
    dev="$(basename "$devdir")"
    fw="$(tr -d ' \r\n' <"$devdir/fw_ver" 2>/dev/null || echo unknown)"
    bid="$(tr -d ' \r\n' <"$devdir/board_id" 2>/dev/null || echo unknown)"
    [ -n "$fw" ] || fw="unknown"
    [ -n "$bid" ] || bid="unknown"
    port_seen=0
    for pdir in "$devdir"/ports/*; do
      [ -d "$pdir" ] || continue
      port_seen=1
      pnum="$(basename "$pdir")"
      pstate="$(tr -d '\r\n' <"$pdir/state" 2>/dev/null | sed 's/^[0-9]*: *//' || echo UNKNOWN)"
      prate="$(tr -d '\r\n' <"$pdir/rate" 2>/dev/null || echo unknown)"
      printf 'IB_DEV=%s|%s|%s|%s|%s|%s\n' "$dev" "$fw" "$bid" "$pnum" "$pstate" "$prate"
    done
    if [ "$port_seen" = 0 ]; then
      printf 'IB_DEV=%s|%s|%s|0|UNKNOWN|unknown\n' "$dev" "$fw" "$bid"
    fi
  done
fi
if [ "$FOUND_SYSFS" = 0 ] && command -v ibv_devinfo >/dev/null 2>&1; then
  printf 'IBV_DEVINFO_BEGIN\n'
  ibv_devinfo -v 2>/dev/null || ibv_devinfo 2>/dev/null || true
  printf 'IBV_DEVINFO_END\n'
fi
"""


@dataclasses.dataclass(frozen=True)
class IbPortInfo:
    device: str
    fw_ver: str
    board_id: str
    port: str
    state: str
    rate: str

    @property
    def is_active(self) -> bool:
        return self.state.upper() in ("ACTIVE", "PORT_ACTIVE")


@dataclasses.dataclass
class NodeReport:
    rank: int
    host: str
    rc: int = 0
    driver: str = "missing"
    cuda_driver: str = "none"
    cuda_toolkit: str = "none"
    cublaslt_name: str = "none"
    cublaslt_sha: str = "none"
    kernel: str = "unknown"
    os_name: str = "unknown"
    bin_sha: str = "missing"
    lib_sha: str = "missing"
    ib_ports: List[IbPortInfo] = dataclasses.field(default_factory=list)
    raw_error: str = ""

    @property
    def cuda_driver_norm(self) -> str:
        return normalize_cuda_version(self.cuda_driver)

    @property
    def cuda_toolkit_norm(self) -> str:
        return normalize_cuda_version(self.cuda_toolkit)


@dataclasses.dataclass
class ParityResult:
    ok: bool
    errors: List[str]
    warnings: List[str]


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVER_VER_RE = re.compile(r"^\d+(\.\d+)+$")
_CUDA_MAJ_MIN_RE = re.compile(r"^(\d+\.\d+)(?:\.\d+)*$")


def normalize_cuda_version(raw: str) -> str:
    """Normalize a CUDA version string (e.g. '13.0.2' or '13.5.79') to 'major.minor'."""
    s = raw.strip()
    if s in ("", "none", "missing"):
        return "none"
    m = _CUDA_MAJ_MIN_RE.match(s)
    return m.group(1) if m else s


def _normalize_port_state(raw: str) -> str:
    s = raw.strip()
    m = re.match(r"^\d+:\s*(.+)$", s)
    if m:
        s = m.group(1).strip()
    # Map sysfs "ACTIVE" -> "PORT_ACTIVE", "DOWN" -> "PORT_DOWN", etc.
    u = s.upper().split()[0] if s else "UNKNOWN"
    if u in ("ACTIVE", "DOWN", "INIT", "ARMED", "NOP"):
        return f"PORT_{u}"
    return u


def _normalize_rate(raw: str) -> str:
    s = " ".join(raw.strip().split())
    return s if s else "unknown"


def parse_ibv_devinfo(text: str) -> List[IbPortInfo]:
    """Parse `ibv_devinfo` / `ibv_devinfo -v` output into normalized `IbPortInfo` entries."""
    ports: List[IbPortInfo] = []
    cur_dev: Optional[str] = None
    cur_fw = "unknown"
    cur_bid = "unknown"
    cur_port: Optional[str] = None
    cur_state = "UNKNOWN"
    cur_rate = "unknown"
    cur_width = ""
    cur_speed = ""

    def flush_port() -> None:
        nonlocal cur_port, cur_state, cur_rate, cur_width, cur_speed
        if cur_dev is not None and cur_port is not None:
            rate = cur_rate
            if rate == "unknown" and (cur_speed or cur_width):
                rate = " ".join(p for p in (cur_speed, cur_width) if p)
            ports.append(
                IbPortInfo(
                    device=cur_dev,
                    fw_ver=cur_fw,
                    board_id=cur_bid,
                    port=cur_port,
                    state=_normalize_port_state(cur_state),
                    rate=_normalize_rate(rate),
                )
            )
        cur_port = None
        cur_state = "UNKNOWN"
        cur_rate = "unknown"
        cur_width = ""
        cur_speed = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("hca_id:"):
            flush_port()
            cur_dev = line.split(":", 1)[1].strip()
            cur_fw = "unknown"
            cur_bid = "unknown"
        elif line.startswith("fw_ver:") and cur_dev is not None:
            cur_fw = line.split(":", 1)[1].strip() or "unknown"
        elif line.startswith("board_id:") and cur_dev is not None:
            cur_bid = line.split(":", 1)[1].strip() or "unknown"
        elif line.startswith("port:") and cur_dev is not None:
            flush_port()
            cur_port = line.split(":", 1)[1].strip()
        elif line.startswith("state:") and cur_port is not None:
            cur_state = line.split(":", 1)[1].strip()
        elif line.startswith("active_width:") and cur_port is not None:
            cur_width = line.split(":", 1)[1].strip()
        elif line.startswith("active_speed:") and cur_port is not None:
            cur_speed = line.split(":", 1)[1].strip()
        elif line.startswith("rate:") and cur_port is not None:
            cur_rate = line.split(":", 1)[1].strip()
    flush_port()
    return ports


def parse_node_probe(text: str, rank: int, host: str, rc: int = 0) -> NodeReport:
    """Parse structured output of `PROBE_SCRIPT` for one node."""
    rep = NodeReport(rank=rank, host=host, rc=rc)
    if rc != 0:
        rep.raw_error = text.strip()
        return rep

    in_ibv = False
    ibv_lines: List[str] = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        if line == "IBV_DEVINFO_BEGIN":
            in_ibv = True
            continue
        if line == "IBV_DEVINFO_END":
            in_ibv = False
            continue
        if in_ibv:
            ibv_lines.append(line)
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if key == "DRIVER":
            rep.driver = val or "missing"
        elif key == "CUDA_DRIVER":
            rep.cuda_driver = val or "none"
        elif key == "CUDA_TOOLKIT":
            rep.cuda_toolkit = val or "none"
        elif key == "CUBLASLT_NAME":
            rep.cublaslt_name = val or "none"
        elif key == "CUBLASLT_SHA":
            rep.cublaslt_sha = val or "none"
        elif key == "KERNEL":
            rep.kernel = val or "unknown"
        elif key == "OS":
            rep.os_name = val or "unknown"
        elif key == "BIN_SHA":
            rep.bin_sha = val or "missing"
        elif key == "LIB_SHA":
            rep.lib_sha = val or "missing"
        elif key == "IB_DEV":
            parts = val.split("|")
            if len(parts) == 6:
                dev, fw, bid, port, state, rate = parts
                rep.ib_ports.append(
                    IbPortInfo(
                        device=dev.strip(),
                        fw_ver=fw.strip() or "unknown",
                        board_id=bid.strip() or "unknown",
                        port=port.strip() or "0",
                        state=_normalize_port_state(state),
                        rate=_normalize_rate(rate),
                    )
                )

    if ibv_lines and not rep.ib_ports:
        rep.ib_ports = parse_ibv_devinfo("\n".join(ibv_lines))

    return rep


def parse_verbs_devices(verbs: str) -> List[str]:
    """Extract unique RDMA device names from `DS41_VERBS` (e.g. 'rocep1s0f0:3,roceP2p1s0f0:3')."""
    out: List[str] = []
    seen = set()
    for item in verbs.split(","):
        tok = item.strip()
        if not tok:
            continue
        dev = tok.split(":", 1)[0].strip()
        if dev and dev not in seen:
            seen.add(dev)
            out.append(dev)
    return out


def parse_sparknet_map_devices(map_path: Path) -> List[str]:
    """Extract unique RoCE HCA device names from a local `DS41_SPARKNET_MAP` JSON file."""
    try:
        data = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: List[str] = []
    seen = set()
    nodes = data.get("nodes") if isinstance(data, dict) else None
    if not isinstance(nodes, list):
        return []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        peer_hcas = node.get("roce_peer_hcas")
        if isinstance(peer_hcas, dict):
            for dev_list in peer_hcas.values():
                if isinstance(dev_list, list):
                    for dev in dev_list:
                        if isinstance(dev, str) and dev.strip() and dev.strip() not in seen:
                            seen.add(dev.strip())
                            out.append(dev.strip())
        subnets = node.get("roce_subnets")
        if isinstance(subnets, dict):
            for dev in subnets.keys():
                if isinstance(dev, str) and dev.strip() and dev.strip() not in seen:
                    seen.add(dev.strip())
                    out.append(dev.strip())
    return out


def expand_ring4_devices(verbs: Sequence[str], sparknet_map: Optional[str] = None) -> Tuple[List[str], str]:
    """Resolve the full device list for a 4-node ring (both port 0 and port 1).

    Returns `(devices, warning_note)`. If `sparknet_map` is locally readable and lists
    HCAs, those devices are used verbatim. Otherwise any `...f0` device in `verbs` is
    paired with its `...f1` port-1 counterpart so port 1 is checked as well.
    """
    if sparknet_map:
        p = Path(sparknet_map).expanduser()
        if p.is_file():
            mapped = parse_sparknet_map_devices(p)
            if mapped:
                return mapped, ""

    out = list(verbs)
    seen = set(out)
    added_port1 = False
    for dev in list(verbs):
        if dev.endswith("f0"):
            twin = dev[:-2] + "f1"
            if twin not in seen:
                seen.add(twin)
                out.append(twin)
                added_port1 = True
    if added_port1 or any(d.endswith("f1") for d in out):
        return out, ""
    return out, (
        "ring4 transport configured, but DS41_SPARKNET_MAP is not readable locally and "
        "DS41_VERBS uses non-standard names; port 1 HCAs could not be inferred automatically"
    )


def _rank_tag(r: NodeReport) -> str:
    return f"rank {r.rank} ({r.host})"


def evaluate_cluster_parity(
    reports: Sequence[NodeReport],
    expected_verbs: Sequence[str] = (),
    world_size: Optional[int] = None,
    require_cublaslt: bool = False,
    extra_warnings: Sequence[str] = (),
) -> ParityResult:
    """Compare probe reports across all ranks and return hard errors + informational warnings."""
    errors: List[str] = []
    warnings: List[str] = list(extra_warnings)

    if not reports:
        return ParityResult(ok=False, errors=["no nodes provided"], warnings=warnings)

    ws = world_size if world_size is not None else len(reports)
    ordered = sorted(reports, key=lambda r: r.rank)

    reachable: List[NodeReport] = []
    for rep in ordered:
        if rep.rc != 0:
            if rep.rc == 255:
                errors.append(f"{_rank_tag(rep)}: unreachable (ssh exit 255)")
            else:
                detail = f": {rep.raw_error.splitlines()[-1]}" if rep.raw_error else ""
                errors.append(f"{_rank_tag(rep)}: probe failed (exit {rep.rc}){detail}")
        else:
            reachable.append(rep)

    if not reachable:
        return ParityResult(ok=False, errors=errors, warnings=warnings)

    ref = reachable[0]

    # 1. NVIDIA driver version parity (strictly validate numeric driver version)
    valid_drivers: List[NodeReport] = []
    for rep in reachable:
        if not _DRIVER_VER_RE.match(rep.driver):
            errors.append(
                f"{_rank_tag(rep)}: NVIDIA driver not detected or invalid ({rep.driver!r})"
            )
        else:
            valid_drivers.append(rep)
    if valid_drivers:
        ref_drv = valid_drivers[0]
        for rep in valid_drivers[1:]:
            if rep.driver != ref_drv.driver:
                errors.append(
                    f"NVIDIA driver mismatch: {_rank_tag(ref_drv)}={ref_drv.driver} vs {_rank_tag(rep)}={rep.driver}"
                )

    # 2a. CUDA driver version parity (from nvidia-smi, normalized to major.minor)
    cuda_drv_vals = [(r, r.cuda_driver_norm) for r in reachable if r.cuda_driver_norm != "none"]
    if cuda_drv_vals:
        if len(cuda_drv_vals) < len(reachable):
            missing_tags = ", ".join(_rank_tag(r) for r in reachable if r.cuda_driver_norm == "none")
            errors.append(
                f"CUDA driver version missing on {missing_tags} "
                f"(present on {_rank_tag(cuda_drv_vals[0][0])}={cuda_drv_vals[0][1]})"
            )
        else:
            ref_r, ref_c = cuda_drv_vals[0]
            for rep, val in cuda_drv_vals[1:]:
                if val != ref_c:
                    errors.append(
                        f"CUDA driver version mismatch: {_rank_tag(ref_r)}={ref_c} vs {_rank_tag(rep)}={val}"
                    )

    # 2b. CUDA toolkit version parity (from nvcc / version.json, normalized to major.minor)
    cuda_tk_vals = [(r, r.cuda_toolkit_norm) for r in reachable if r.cuda_toolkit_norm != "none"]
    if cuda_tk_vals:
        if len(cuda_tk_vals) < len(reachable):
            missing_tags = ", ".join(_rank_tag(r) for r in reachable if r.cuda_toolkit_norm == "none")
            warnings.append(
                f"CUDA toolkit not detected on {missing_tags} "
                f"(present on {_rank_tag(cuda_tk_vals[0][0])}={cuda_tk_vals[0][1]})"
            )
        ref_r, ref_tk = cuda_tk_vals[0]
        for rep, val in cuda_tk_vals[1:]:
            if val != ref_tk:
                errors.append(
                    f"CUDA toolkit version mismatch: {_rank_tag(ref_r)}={ref_tk} vs {_rank_tag(rep)}={val}"
                )

    # 2c. libcublasLt resolved soname & SHA-256 parity in DS41_CUDA_LIB_DIR
    check_cublaslt = require_cublaslt or any(
        r.cublaslt_sha != "none" or r.cublaslt_name != "none" for r in reachable
    )
    if check_cublaslt:
        valid_clt: List[NodeReport] = []
        for rep in reachable:
            if not _SHA256_RE.match(rep.cublaslt_sha):
                errors.append(
                    f"{_rank_tag(rep)}: libcublasLt missing or unreadable in DS41_CUDA_LIB_DIR ({rep.cublaslt_sha})"
                )
            else:
                valid_clt.append(rep)
        if len(valid_clt) >= 2:
            ref_clt = valid_clt[0]
            for rep in valid_clt[1:]:
                if rep.cublaslt_sha != ref_clt.cublaslt_sha:
                    errors.append(
                        f"libcublasLt SHA-256 mismatch: "
                        f"{_rank_tag(ref_clt)}={ref_clt.cublaslt_name}({ref_clt.cublaslt_sha[:16]}) vs "
                        f"{_rank_tag(rep)}={rep.cublaslt_name}({rep.cublaslt_sha[:16]})"
                    )
                elif rep.cublaslt_name != ref_clt.cublaslt_name:
                    errors.append(
                        f"libcublasLt soname mismatch: "
                        f"{_rank_tag(ref_clt)}={ref_clt.cublaslt_name} vs {_rank_tag(rep)}={rep.cublaslt_name}"
                    )

    # 3. Binary SHA-256 parity (ds41-serve and libds41_fast.so)
    for label, attr in (("ds41-serve", "bin_sha"), ("libds41_fast.so", "lib_sha")):
        valid_shas: List[Tuple[NodeReport, str]] = []
        for rep in reachable:
            sha = getattr(rep, attr)
            if not _SHA256_RE.match(sha):
                errors.append(f"{_rank_tag(rep)}: {label} missing or unreadable ({sha})")
            else:
                valid_shas.append((rep, sha))
        if len(valid_shas) >= 2:
            ref_r, ref_sha = valid_shas[0]
            for rep, sha in valid_shas[1:]:
                if sha != ref_sha:
                    errors.append(
                        f"{label} SHA-256 mismatch: {_rank_tag(ref_r)}={ref_sha[:16]} vs {_rank_tag(rep)}={sha[:16]}"
                    )

    # 4. ConnectX-7 / InfiniBand HCA firmware, board ID, active port state, and link rate.
    # Single-node (ws == 1) with no explicit expected_verbs does not require cabled RDMA ports.
    check_rdma = (ws > 1) or bool(expected_verbs)
    if check_rdma:
        exp_devs = list(expected_verbs)
        node_devs: Dict[int, Dict[str, List[IbPortInfo]]] = {}
        for rep in reachable:
            by_dev: Dict[str, List[IbPortInfo]] = {}
            for p in rep.ib_ports:
                by_dev.setdefault(p.device, []).append(p)
            node_devs[rep.rank] = by_dev

        if exp_devs:
            devs_to_check = exp_devs
        else:
            seen_d: List[str] = []
            for rep in reachable:
                for p in rep.ib_ports:
                    if p.device not in seen_d:
                        seen_d.append(p.device)
            devs_to_check = seen_d

        if not devs_to_check and ws > 1:
            errors.append("no InfiniBand/RoCE HCA devices detected on any node")

        for dev in devs_to_check:
            present: List[Tuple[NodeReport, List[IbPortInfo]]] = []
            for rep in reachable:
                ports = node_devs[rep.rank].get(dev, [])
                if not ports:
                    errors.append(f"{_rank_tag(rep)}: RDMA device '{dev}' not found")
                    continue
                present.append((rep, ports))
                active_ports = [p for p in ports if p.is_active]
                if not active_ports:
                    states = ",".join(f"port{p.port}={p.state}" for p in ports)
                    errors.append(f"{_rank_tag(rep)}: RDMA device '{dev}' has no PORT_ACTIVE link ({states})")
                else:
                    if ports[0].fw_ver.lower() in ("", "unknown"):
                        errors.append(f"{_rank_tag(rep)}: RDMA device '{dev}' has unknown firmware version")
                    if ports[0].board_id.lower() in ("", "unknown"):
                        warnings.append(f"{_rank_tag(rep)}: RDMA device '{dev}' has unknown board_id")

            if len(present) >= 2:
                ref_r, ref_ports = present[0]
                ref_fw = ref_ports[0].fw_ver
                ref_bid = ref_ports[0].board_id
                ref_active_rates = sorted({p.rate for p in ref_ports if p.is_active})
                for rep, ports in present[1:]:
                    fw = ports[0].fw_ver
                    bid = ports[0].board_id
                    if fw != ref_fw:
                        errors.append(
                            f"RDMA firmware mismatch on '{dev}': {_rank_tag(ref_r)}={ref_fw} vs {_rank_tag(rep)}={fw}"
                        )
                    if bid != ref_bid:
                        errors.append(
                            f"RDMA board_id mismatch on '{dev}': {_rank_tag(ref_r)}={ref_bid} vs {_rank_tag(rep)}={bid}"
                        )
                    active_rates = sorted({p.rate for p in ports if p.is_active})
                    if ref_active_rates and active_rates and active_rates != ref_active_rates:
                        errors.append(
                            f"RDMA link rate mismatch on '{dev}': "
                            f"{_rank_tag(ref_r)}={','.join(ref_active_rates)} vs "
                            f"{_rank_tag(rep)}={','.join(active_rates)}"
                        )

    # 5. Kernel / OS summary (informational; warns on mismatch)
    for rep in reachable[1:]:
        if rep.kernel != ref.kernel:
            warnings.append(
                f"kernel version differs: {_rank_tag(ref)}={ref.kernel} vs {_rank_tag(rep)}={rep.kernel}"
            )
        if rep.os_name != ref.os_name:
            warnings.append(
                f"OS differs: {_rank_tag(ref)}='{ref.os_name}' vs {_rank_tag(rep)}='{rep.os_name}'"
            )

    return ParityResult(ok=(len(errors) == 0), errors=errors, warnings=warnings)


def format_report(reports: Sequence[NodeReport], result: ParityResult, expected_verbs: Sequence[str] = ()) -> str:
    """Format a human-readable per-node firmware/binary parity summary."""
    lines: List[str] = []
    ordered = sorted(reports, key=lambda r: r.rank)
    exp_set = set(expected_verbs)

    for rep in ordered:
        if rep.rc != 0:
            lines.append(f"{_rank_tag(rep)}: ERROR (rc={rep.rc})")
            continue
        ib_items: List[str] = []
        for p in rep.ib_ports:
            if exp_set and p.device not in exp_set:
                continue
            ib_items.append(f"{p.device}[fw={p.fw_ver},board={p.board_id},p{p.port}={p.state},{p.rate}]")
        ib_str = " ".join(ib_items) if ib_items else "none"
        bin_short = rep.bin_sha[:12] if _SHA256_RE.match(rep.bin_sha) else rep.bin_sha
        lib_short = rep.lib_sha[:12] if _SHA256_RE.match(rep.lib_sha) else rep.lib_sha
        clt_part = ""
        if rep.cublaslt_sha != "none" or rep.cublaslt_name != "none":
            clt_short = rep.cublaslt_sha[:12] if _SHA256_RE.match(rep.cublaslt_sha) else rep.cublaslt_sha
            clt_part = f" cublaslt={rep.cublaslt_name}({clt_short})"
        lines.append(
            f"{_rank_tag(rep)}: driver={rep.driver} cuda_drv={rep.cuda_driver_norm} "
            f"cuda_tk={rep.cuda_toolkit_norm}{clt_part} "
            f"bin={bin_short} lib={lib_short} kernel={rep.kernel} os=\"{rep.os_name}\" rdma={ib_str}"
        )

    for w in result.warnings:
        lines.append(f"WARN: {w}")
    for e in result.errors:
        lines.append(f"FAIL: {e}")

    if result.ok:
        suffix = f" ({len(result.warnings)} warning(s))" if result.warnings else ""
        lines.append(f"check-fw OK: all {len(ordered)} node(s) match{suffix}")
    else:
        lines.append(f"check-fw FAILED: {len(result.errors)} mismatch(es)/error(s)")
    return "\n".join(lines) + "\n"


_NODE_SPEC_COLON_PATH_RE = re.compile(r"^(\d+):(.+):(-?\d+):(/.*)$")


def _parse_node_arg(spec: str) -> Tuple[int, str, int, Path]:
    # Format: <rank>:<host>:<rc>:<output_file>
    # Handles IPv6 hosts containing colons (e.g. "0:2001:db8::1:0:/tmp/out.0").
    if ":" not in spec:
        raise argparse.ArgumentTypeError(f"expected rank:host:rc:path, got {spec!r}")
    rank_s, rest = spec.split(":", 1)
    tail = rest.rsplit(":", 2)
    if len(tail) == 3:
        host, rc_s, path_s = tail
        try:
            rank = int(rank_s)
            rc = int(rc_s)
            if host and path_s:
                return rank, host, rc, Path(path_s)
        except ValueError:
            pass
    m = _NODE_SPEC_COLON_PATH_RE.match(spec)
    if m:
        rank_s, host, rc_s, path_s = m.groups()
        return int(rank_s), host, int(rc_s), Path(path_s)
    raise argparse.ArgumentTypeError(f"expected rank:host:rc:path, got {spec!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-flight cluster firmware, driver, RDMA, and binary parity checker.")
    ap.add_argument("--print-probe", action="store_true", help="Print the read-only remote probe script and exit.")
    ap.add_argument("--world-size", type=int, default=0, help="Configured world size (1..4).")
    ap.add_argument("--verbs", default="", help="Comma-separated DS41_VERBS device[:gid] list.")
    ap.add_argument(
        "--ring4",
        action="store_true",
        help="4-node direct ring transport (DS41_SPARKNET_MAP / DS41_TRANSPORT=sparknet); also check port 1 HCAs.",
    )
    ap.add_argument(
        "--sparknet-map",
        default="",
        help="Optional DS41_SPARKNET_MAP JSON path for resolving exact ring4 HCAs when readable locally.",
    )
    ap.add_argument(
        "--require-cublaslt",
        action="store_true",
        help="Require libcublasLt to exist in DS41_CUDA_LIB_DIR and match across all nodes.",
    )
    ap.add_argument(
        "--node",
        action="append",
        default=[],
        help="Per-node probe result formatted as <rank>:<host>:<rc>:<output_file> (repeatable).",
    )
    args = ap.parse_args(argv)

    if args.print_probe:
        sys.stdout.write(PROBE_SCRIPT)
        return 0

    if not args.node:
        ap.error("at least one --node is required unless --print-probe is set")

    reports: List[NodeReport] = []
    for spec in args.node:
        rank, host, rc, path = _parse_node_arg(spec)
        text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
        reports.append(parse_node_probe(text, rank=rank, host=host, rc=rc))

    exp_verbs = parse_verbs_devices(args.verbs) if args.verbs else []
    extra_warnings: List[str] = []
    if args.ring4:
        exp_verbs, ring_warn = expand_ring4_devices(exp_verbs, sparknet_map=args.sparknet_map or None)
        if ring_warn:
            extra_warnings.append(ring_warn)

    ws = args.world_size if args.world_size > 0 else len(reports)
    result = evaluate_cluster_parity(
        reports,
        expected_verbs=exp_verbs,
        world_size=ws,
        require_cublaslt=args.require_cublaslt,
        extra_warnings=extra_warnings,
    )
    out = format_report(reports, result, expected_verbs=exp_verbs)
    stream = sys.stdout if result.ok else sys.stderr
    stream.write(out)
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
