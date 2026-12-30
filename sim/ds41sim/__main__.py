"""CLI entrypoint for ds41-sim (offline 4x DGX Spark DeepSeek-V4.1-Flash-1214 simulator)."""

import json
import sys
from .calibrate import evaluate_pico_baseline
from .studies import run_all_studies


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    cmd = args[0] if args else "study"

    if cmd == "calibrate":
        ok, rows = evaluate_pico_baseline()
        print("=== ±5% SIMULATOR CALIBRATION GATE ===")
        for r in rows:
            mark = "PASS" if r["pass"] else "FAIL"
            print(f"  [{mark}] {r['anchor']:18s} meas={r['measured']:7.2f} pred={r['predicted']:7.2f} {r['unit']:5s} err={r['err_pct']:5.2f}%")
        print(f"Gate verdict: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1

    if cmd == "study":
        out = run_all_studies()
        print("=== ds41-fast OFFLINE FEATURE RANKING (POST-CALIBRATION) ===")
        for s in out["studies"]:
            print(
                f"  [{s['verdict']:10s}] {s['feature']:36s} | "
                f"{s['baseline']:>7} -> {s['candidate']:>7} ({s['delta_pct']:+6.2f}%) | {s['metric']}"
            )
        print("\n=== COMBINED v1 (KEPT FEATURES ONLY) PROJECTION ===")
        print(json.dumps(out["v1_kept_projection"], indent=2))
        print("\n=== LIVE-GB10-GROUNDED DE-DUPLICATED PROJECTION (GB10 / 200G RoCE RECEIPTS) ===")
        print(json.dumps(out["live_gb10_grounded_projection"], indent=2))
        return 0

    print(f"Unknown command: {cmd}. Use 'calibrate' or 'study'.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
