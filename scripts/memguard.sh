#!/usr/bin/env bash
# ============================================================================
# scripts/memguard.sh — Two-Tier Unified-Memory Watchdog for GB10 / DGX Spark
#
# Credits & Attribution:
#   - MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`,
#     `scripts/memguard.sh`, Apache-2.0): two-tier unified-memory guard design.
#   - `@krunkosaurus` (Apache-2.0): locale-safe `LC_ALL=C` arithmetic & timing.
#
# Policy (tuned for GB10 128 GB unified LPDDR5X):
#   - Tier 1 (Hard Floor, default 1024 MiB): kills target after 2 consecutive
#     samples (0.5 s at 0.25 s cadence) below hard floor to prevent kernel
#     OOM-thrash hang.
#   - Tier 2 (Soft Floor, default 3072 MiB): tolerates brief prefill workspace
#     dips; kills target only if MemAvailable stays below soft floor
#     continuously for >= 4.0 s (16 consecutive 0.25 s samples).
# ============================================================================

set -euo pipefail
export LC_ALL=C

HARD_FLOOR_MIB="${MEMGUARD_HARD_FLOOR_MIB:-1024}"
SOFT_FLOOR_MIB="${MEMGUARD_SOFT_FLOOR_MIB:-3072}"
HARD_CONSEC_LIMIT="${MEMGUARD_HARD_CONSEC:-2}"
SOFT_SUSTAIN_MS="${MEMGUARD_SOFT_SUSTAIN_MS:-4000}"
INTERVAL_MS="${MEMGUARD_INTERVAL_MS:-250}"
KILL_GRACE_S="${MEMGUARD_KILL_GRACE_S:-2}"
TARGET_PID="${MEMGUARD_TARGET_PID:-}"
TARGET_PATTERN="${MEMGUARD_TARGET_PATTERN:-^ds41-serve}"
TARGET_PATTERN_EXPLICIT=0
[[ -n "${MEMGUARD_TARGET_PATTERN:-}" ]] && TARGET_PATTERN_EXPLICIT=1
MEMINFO_PATH="${MEMGUARD_MEMINFO_PATH:-/proc/meminfo}"
DRY_RUN=0
RUN_ONCE=0

usage() {
    cat <<'EOF'
Usage: memguard.sh [options]

Two-tier unified-memory watchdog for GB10 inference processes.

Options:
  --hard-mib <int>       Hard MemAvailable floor in MiB (default: 1024)
  --soft-mib <int>       Soft MemAvailable floor in MiB (default: 3072)
  --hard-samples <int>   Consecutive samples below hard floor (default: 2)
  --sustain-ms <int>     Sustained ms below soft floor (default: 4000)
  --interval-ms <int>    Poll interval in ms (default: 250)
  --pid <pid>            Preferred: specific target PID to terminate on breach
  --pattern <regex>      Fallback process matcher when --pid is omitted (default: comm prefix ^ds41-serve via pgrep; custom regex uses pgrep -f)
  --meminfo <path>       Override /proc/meminfo path (for testing)
  --dry-run              Log breach action without sending signals
  --once                 Sample once and exit (0=ok, 1=soft breach, 2=hard breach)
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --hard-mib)      HARD_FLOOR_MIB="$2"; shift 2 ;;
        --soft-mib)      SOFT_FLOOR_MIB="$2"; shift 2 ;;
        --hard-samples)  HARD_CONSEC_LIMIT="$2"; shift 2 ;;
        --sustain-ms)    SOFT_SUSTAIN_MS="$2"; shift 2 ;;
        --interval-ms)   INTERVAL_MS="$2"; shift 2 ;;
        --pid)           TARGET_PID="$2"; shift 2 ;;
        --pattern)       TARGET_PATTERN="$2"; TARGET_PATTERN_EXPLICIT=1; shift 2 ;;
        --meminfo)       MEMINFO_PATH="$2"; shift 2 ;;
        --dry-run)       DRY_RUN=1; shift ;;
        --once)          RUN_ONCE=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "[memguard] unknown argument: $1" >&2; usage >&2; exit 64 ;;
    esac
done

for n in "$HARD_FLOOR_MIB" "$SOFT_FLOOR_MIB" "$HARD_CONSEC_LIMIT" "$SOFT_SUSTAIN_MS" "$INTERVAL_MS" "$KILL_GRACE_S"; do
    if ! [[ "$n" =~ ^[0-9]+$ ]]; then
        echo "[memguard] invalid numeric parameter: '$n'" >&2
        exit 64
    fi
done

# 0 and negative numbers are process groups for kill.
if [[ -n "$TARGET_PID" && ! "$TARGET_PID" =~ ^[1-9][0-9]*$ ]]; then
    echo "[memguard] invalid --pid: '$TARGET_PID'" >&2
    exit 64
fi

if (( INTERVAL_MS <= 0 )); then
    echo "[memguard] --interval-ms must be > 0" >&2
    exit 64
fi

SOFT_CONSEC_LIMIT=$(( (SOFT_SUSTAIN_MS + INTERVAL_MS - 1) / INTERVAL_MS ))
if (( SOFT_CONSEC_LIMIT < 1 )); then
    SOFT_CONSEC_LIMIT=1
fi

INTERVAL_S=$(awk -v ms="$INTERVAL_MS" 'BEGIN { printf "%.3f", ms / 1000.0 }')

read_mem_available_mib() {
    if [[ ! -r "$MEMINFO_PATH" ]]; then
        echo "[memguard] cannot read $MEMINFO_PATH" >&2
        return 1
    fi
    awk '/^MemAvailable:/ { printf "%d\n", int($2 / 1024); found=1; exit } END { if (!found) exit 1 }' "$MEMINFO_PATH"
}

terminate_targets() {
    local reason="$1"
    local avail_mib="$2"
    local pids=()

    if [[ -n "$TARGET_PID" ]]; then
        if kill -0 "$TARGET_PID" 2>/dev/null; then
            pids+=("$TARGET_PID")
        fi
    elif command -v pgrep >/dev/null 2>&1; then
        local self_pid="$$"
        local pgrep_cmd=(pgrep "$TARGET_PATTERN")
        if (( TARGET_PATTERN_EXPLICIT == 1 )); then
            pgrep_cmd=(pgrep -f "$TARGET_PATTERN")
        fi
        while IFS= read -r p; do
            if [[ -n "$p" && "$p" != "$self_pid" ]]; then
                pids+=("$p")
            fi
        done < <("${pgrep_cmd[@]}" 2>/dev/null || true)
    fi

    echo "[memguard] BREACH ($reason): MemAvailable=${avail_mib} MiB (hard=${HARD_FLOOR_MIB} MiB, soft=${SOFT_FLOOR_MIB} MiB); targets=(${pids[*]:-none})" >&2

    if (( DRY_RUN == 1 )); then
        echo "[memguard] dry-run active; skipping signal delivery" >&2
        return 0
    fi

    if (( ${#pids[@]} == 0 )); then
        return 0
    fi

    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep "$KILL_GRACE_S"
    for p in "${pids[@]}"; do
        if kill -0 "$p" 2>/dev/null; then
            kill -KILL "$p" 2>/dev/null || true
        fi
    done
}

hard_consec=0
soft_consec=0

while true; do
    avail_mib="$(read_mem_available_mib)"

    if (( RUN_ONCE == 1 )); then
        if (( avail_mib < HARD_FLOOR_MIB )); then
            echo "[memguard] HARD_BELOW MemAvailable=${avail_mib} MiB < ${HARD_FLOOR_MIB} MiB"
            exit 2
        elif (( avail_mib < SOFT_FLOOR_MIB )); then
            echo "[memguard] SOFT_BELOW MemAvailable=${avail_mib} MiB < ${SOFT_FLOOR_MIB} MiB"
            exit 1
        else
            echo "[memguard] OK MemAvailable=${avail_mib} MiB (soft=${SOFT_FLOOR_MIB}, hard=${HARD_FLOOR_MIB})"
            exit 0
        fi
    fi

    if (( avail_mib < HARD_FLOOR_MIB )); then
        hard_consec=$(( hard_consec + 1 ))
        soft_consec=$(( soft_consec + 1 ))
        if (( hard_consec >= HARD_CONSEC_LIMIT )); then
            terminate_targets "hard_floor_${hard_consec}x" "$avail_mib"
            exit 2
        fi
    elif (( avail_mib < SOFT_FLOOR_MIB )); then
        hard_consec=0
        soft_consec=$(( soft_consec + 1 ))
        if (( soft_consec >= SOFT_CONSEC_LIMIT )); then
            terminate_targets "soft_floor_sustained_${SOFT_SUSTAIN_MS}ms" "$avail_mib"
            exit 1
        fi
    else
        hard_consec=0
        soft_consec=0
    fi

    sleep "$INTERVAL_S"
done
