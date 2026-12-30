"""±5% simulator calibration gate across 12 measured anchors.

Covers both low-level GPU step timings (M=1, 6, 16, 32, 48, 64 from TRANSPORT-RUNTIME.md)
and end-to-end throughput on 4x DGX Spark (C1 chat/code/SpeedBench, C8/C16 from stage0/RESULT.md).
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
from .hardware import DS41ModelSpec, GB10ClusterSpec, StepConfig, predict_step_ms


@dataclass(frozen=True)
class CalibrationAnchor:
    name: str
    measured: float
    unit: str
    source: str
    tol_pct: float = 5.0


PICO_V28_ANCHORS: List[CalibrationAnchor] = [
    CalibrationAnchor("gpu_step_m1",      18.65, "ms",    "TRANSPORT-RUNTIME.md direct=2 M=1"),
    CalibrationAnchor("gpu_step_m6",      32.85, "ms",    "TRANSPORT-RUNTIME.md direct=2 M=6"),
    CalibrationAnchor("wide_step_m16",    61.80, "ms",    "TRANSPORT-RUNTIME.md wide64 M=16"),
    CalibrationAnchor("wide_step_m32",    98.30, "ms",    "TRANSPORT-RUNTIME.md wide64 M=32"),
    CalibrationAnchor("wide_step_m48",   119.60, "ms",    "TRANSPORT-RUNTIME.md wide64 M=48"),
    CalibrationAnchor("wide_step_m64",   139.10, "ms",    "TRANSPORT-RUNTIME.md wide64 M=64"),
    CalibrationAnchor("c1_chat_tps",      79.50, "tok/s", "stage0/RESULT.md bench.py chat (78.5-80.4)"),
    CalibrationAnchor("c1_code_tps",     144.40, "tok/s", "stage0/RESULT.md bench.py code (143.8-144.9)"),
    CalibrationAnchor("c1_speedbench",    99.20, "tok/s", "stage0/RESULT.md speedbench quick c1"),
    CalibrationAnchor("c8_distinct_tps", 262.30, "tok/s", "stage0/RESULT.md bench.py distinct 8"),
    CalibrationAnchor("c16_distinct_tps",318.00, "tok/s", "stage0/RESULT.md bench.py distinct 16 (316-320)"),
    CalibrationAnchor("c16_copies_tps",  351.60, "tok/s", "stage0/RESULT.md bench.py copies 16 (351-353)"),
]


def evaluate_pico_baseline(
    hw: GB10ClusterSpec = GB10ClusterSpec(),
    model: DS41ModelSpec = DS41ModelSpec(),
) -> Tuple[bool, List[Dict[str, object]]]:
    preds: Dict[str, float] = {}

    # Low-level GPU step anchors (target verify only, no draft pass)
    preds["gpu_step_m1"]   = predict_step_ms(hw, model, StepConfig(rows=1,  concurrency=1, include_draft=False))["total_ms"]
    preds["gpu_step_m6"]   = predict_step_ms(hw, model, StepConfig(rows=6,  concurrency=1, skew=0.64, include_draft=False))["total_ms"]
    preds["wide_step_m16"] = predict_step_ms(hw, model, StepConfig(rows=16, concurrency=4, skew=0.73, include_draft=False))["total_ms"]
    preds["wide_step_m32"] = predict_step_ms(hw, model, StepConfig(rows=32, concurrency=8, skew=0.72, include_draft=False))["total_ms"]
    preds["wide_step_m48"] = predict_step_ms(hw, model, StepConfig(rows=48, concurrency=12, skew=0.68, include_draft=False))["total_ms"]
    preds["wide_step_m64"] = predict_step_ms(hw, model, StepConfig(rows=64, concurrency=16, skew=0.65, include_draft=False))["total_ms"]

    # End-to-end throughput anchors (full step = target verify + DSpark draft + Engram I/O)
    s_chat = predict_step_ms(hw, model, StepConfig(rows=6, concurrency=1, skew=0.64))
    preds["c1_chat_tps"] = 2.95 / (s_chat["total_ms"] / 1000.0)

    s_code = predict_step_ms(hw, model, StepConfig(rows=6, concurrency=1, skew=0.54))
    preds["c1_code_tps"] = 5.05 / (s_code["total_ms"] / 1000.0)

    s_sb = predict_step_ms(hw, model, StepConfig(rows=6, concurrency=1, skew=0.60))
    preds["c1_speedbench"] = 3.60 / (s_sb["total_ms"] / 1000.0)

    # C8 distinct (wide32: 4 rows/stream, ~26.8 tok/step across 8 streams)
    s_c8 = predict_step_ms(hw, model, StepConfig(rows=32, concurrency=8, skew=0.72))
    preds["c8_distinct_tps"] = (8 * 3.35) / (s_c8["total_ms"] / 1000.0)

    # C16 distinct (wide64: 4 rows/stream, ~46.4 tok/step across 16 streams)
    s_c16d = predict_step_ms(hw, model, StepConfig(rows=64, concurrency=16, skew=0.65))
    preds["c16_distinct_tps"] = (16 * 2.90) / (s_c16d["total_ms"] / 1000.0)

    # C16 copies (shared prompt -> tighter expert skew 0.60 + ~2.95 tok/step/req)
    s_c16c = predict_step_ms(hw, model, StepConfig(rows=64, concurrency=16, skew=0.60))
    preds["c16_copies_tps"] = (16 * 2.95) / (s_c16c["total_ms"] / 1000.0)

    rows = []
    all_pass = True
    for a in PICO_V28_ANCHORS:
        p = preds[a.name]
        err_pct = abs(p - a.measured) / a.measured * 100.0
        ok = err_pct <= a.tol_pct
        if not ok:
            all_pass = False
        rows.append({
            "anchor": a.name,
            "measured": a.measured,
            "predicted": round(p, 2),
            "unit": a.unit,
            "err_pct": round(err_pct, 2),
            "tol_pct": a.tol_pct,
            "pass": ok,
        })
    return all_pass, rows
