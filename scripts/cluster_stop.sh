#!/usr/bin/env bash
# cluster_stop.sh — cleanly stop ds41-serve and the per-node watchdogs of a 1-, 2-, 3-, or 4-Spark setup over SSH.
# A single host that is this machine (localhost, 127.0.0.1 or its `hostname -s`) is stopped without SSH.
#
# Usage:
#   scripts/cluster_stop.sh [options]
#
# Options:
#   --config FILE     Read DS41_* settings from FILE (parsed line by line, never executed).
#   --world-size N    1, 2, 3, or 4. Default: the number of DS41_HOSTS, or 4 if none are set. Must match them.
#   --timeout SEC     Grace period in seconds between SIGTERM and SIGKILL (default: 10).
#   --gen ID          Only stop/unlink PID files matching launch generation ID (used by rollback).
#   --dry-run         Print what would be stopped on each node without running SSH.
#   -h, --help        Show this help text.
#
# Environment / --config variables (defaults are RFC 5737 / generic placeholders — override them):
#   DS41_HOSTS        1 to 4 distinct SSH targets in rank order (default: "spark-01 spark-02 spark-03 spark-04")
#   DS41_RUN_DIR      Private remote dir containing rank<r>.pid and rank<r>-watchdog.pid
#                     (default: ~/.cache/ds41-fast-cluster)
#   DS41_STOP_TIMEOUT SIGTERM -> SIGKILL grace period in seconds (default: 10)
#   DS41_SSH          SSH command (default: "ssh -o BatchMode=yes -o ConnectTimeout=10")
#
# Safety: a PID is signalled ONLY if both its /proc/<pid>/stat start time and its argv tag still match
# the recorded pid file, so a reused PID is never signalled.

set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd -P)"
# shellcheck source=cluster_common.sh
source "$SCRIPT_DIR/cluster_common.sh"

CONFIG_FILE=""
WORLD_SIZE=""
DRY_RUN=0
CLI_TIMEOUT=""
CLI_GEN=""
SEEN_CLI_WORLD_SIZE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --world-size|--world-size=*)
      [[ "$SEEN_CLI_WORLD_SIZE" == 0 ]] || die "duplicate --world-size option"
      SEEN_CLI_WORLD_SIZE=1
      if [[ "$1" == *=* ]]; then WORLD_SIZE="${1#*=}"; shift
      else [[ $# -ge 2 ]] || die "--world-size requires 1, 2, 3, or 4"; WORLD_SIZE="$2"; shift 2; fi ;;
    --config)    [[ $# -ge 2 ]] || die "--config requires a file"; CONFIG_FILE="$2"; shift 2 ;;
    --config=*)  CONFIG_FILE="${1#*=}"; shift ;;
    --timeout)   [[ $# -ge 2 ]] || die "--timeout requires seconds"; CLI_TIMEOUT="$2"; shift 2 ;;
    --timeout=*) CLI_TIMEOUT="${1#*=}"; shift ;;
    --gen|--gen=*)
      [[ -z "$CLI_GEN" ]] || die "duplicate --gen option"
      if [[ "$1" == *=* ]]; then CLI_GEN="${1#*=}"; shift
      else [[ $# -ge 2 ]] || die "--gen requires a launch generation ID"; CLI_GEN="$2"; shift 2; fi
      [[ "$CLI_GEN" =~ ^[A-Za-z0-9._:-]+$ && "$CLI_GEN" != --* ]] || die "invalid --gen launch generation ID: '$CLI_GEN'" ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           die "unknown option: '$1' (use --help)" ;;
  esac
done

if [[ -n "$CONFIG_FILE" ]]; then load_config "$CONFIG_FILE"; fi
resolve_world_size

DS41_RUN_DIR="${DS41_RUN_DIR:-~/.cache/ds41-fast-cluster}"
DS41_STOP_TIMEOUT="${DS41_STOP_TIMEOUT:-10}"
[[ -n "$CLI_TIMEOUT" ]] && DS41_STOP_TIMEOUT="$CLI_TIMEOUT"
load_hosts_and_ssh
validate_hosts_and_ssh
[[ "$DS41_STOP_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ]] || die "DS41_STOP_TIMEOUT must be a positive integer"

if [[ "$DRY_RUN" == 1 ]]; then
  gen_note=""
  [[ -n "$CLI_GEN" ]] && gen_note=" matching gen=${CLI_GEN}"
  for idx in $RANKS; do
    echo "$(rank_label "$idx"): acquire ${DS41_RUN_DIR}/rank${idx}.lock and stop verified pids${gen_note} in ${DS41_RUN_DIR}/rank${idx}-watchdog.pid and rank${idx}.pid (SIGTERM, SIGKILL after ${DS41_STOP_TIMEOUT}s)"
  done
  exit 0
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/ds41-stop.XXXXXX")" || die "cannot create temp dir"
trap 'rm -rf "$WORK"' EXIT

# This string is expanded by the remote shell.
# shellcheck disable=SC2016
STOP_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; STOP_TIMEOUT="$3"; EXPECT_GEN="$4"
set -u
HOST_S="$(hostname -s 2>/dev/null || hostname)"
fail() { echo "ERROR $HOST_S: $*"; exit 1; }
'"$REMOTE_LIB"'
if [ ! -e "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ]; then
  if [ "$5" = snapshot ]; then echo "- -"; exit 0; fi
  echo "$HOST_S: rank $RANK not running (no $RUN_DIR)"
  exit 0
fi
if [ -L "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ] || [ ! -O "$RUN_DIR" ]; then
  echo "ERROR $HOST_S: $RUN_DIR is not a user-owned directory"
  exit 1
fi
mode="$(stat -c %a "$RUN_DIR")" || exit 1
if [ $((8#$mode & 8#077)) -ne 0 ]; then
  echo "ERROR $HOST_S: $RUN_DIR has mode $mode (expected 700)"
  exit 1
fi

command -v flock >/dev/null || fail "flock (util-linux) not installed"
if [ -L "$LOCK_FILE" ] || { [ -e "$LOCK_FILE" ] && [ ! -f "$LOCK_FILE" ]; }; then
  fail "lifecycle lock $LOCK_FILE must be a regular file, not a symlink or special file"
fi
exec 9>>"$LOCK_FILE" || fail "cannot open lifecycle lock $LOCK_FILE"
flock -x -w 10 9 || fail "rank $RANK lifecycle lock busy ($LOCK_FILE)"

# Pin both files before the leader drains. A missing file is not a wildcard,
# and even a legacy file without a generation has a PID and start time.
if [ "$5" = snapshot ]; then
  ids=()
  for f in "$WD_FILE" "$PID_FILE"; do
    if read_pidfile "$f"; then
      ids+=("$PF_PID:$PF_START:$PF_GEN")
    elif [ "$?" = 1 ]; then
      ids+=("-")
    else
      fail "rank $RANK malformed pid file $f; left untouched"
    fi
  done
  echo "${ids[0]} ${ids[1]}"
  exit 0
fi

unlink_if_unchanged() {
  local f="$1" exp_pid="$2" exp_start="$3" exp_gen="$4" exp_tag="$5"
  if read_pidfile "$f" && [ "$PF_PID" = "$exp_pid" ] && [ "$PF_START" = "$exp_start" ] && [ "$PF_GEN" = "$exp_gen" ] && [ "$PF_TAG" = "$exp_tag" ]; then
    rm -f "$f"
    return 0
  fi
  return 1
}

signal_wait() {
  local end
  same_proc "$1" "$2" "$3" || return 0
  if ! kill -s "$4" "$1" 2>/dev/null; then same_proc "$1" "$2" "$3" || return 0; return 2; fi
  end=$((SECONDS + $5))
  while same_proc "$1" "$2" "$3"; do
    [ "$SECONDS" -lt "$end" ] || return 1
    sleep 0.2
  done
  return 0
}

stop_one() {
  local f="$1" what="$2" timeout="$3" rc=0 orig_pid orig_start orig_gen orig_tag
  read_pidfile "$f" || rc=$?
  case "$rc" in
    1) return 0 ;;
    2) echo "ERROR $HOST_S: rank $RANK $what malformed pid file $f; left untouched"; return 1 ;;
  esac
  orig_pid="$PF_PID"; orig_start="$PF_START"; orig_gen="$PF_GEN"; orig_tag="$PF_TAG"
  if [ -n "$4" ] && [ "$orig_pid:$orig_start:$orig_gen" != "$4" ]; then
    echo "$HOST_S: rank $RANK $what changed since stop began; left untouched"
    return 0
  fi
  if [ -n "$EXPECT_GEN" ] && [ "$orig_gen" != "$EXPECT_GEN" ]; then
    echo "$HOST_S: rank $RANK $what belongs to gen=${orig_gen:-legacy} (expected $EXPECT_GEN); left untouched"
    return 0
  fi
  if ! same_proc "$orig_pid" "$orig_start" "$orig_tag"; then
    unlink_if_unchanged "$f" "$orig_pid" "$orig_start" "$orig_gen" "$orig_tag" || true
    echo "$HOST_S: rank $RANK $what (pid $orig_pid gen=${orig_gen:-legacy}) already exited; removed stale pid file"
    return 0
  fi
  rc=0; signal_wait "$orig_pid" "$orig_start" "$orig_tag" TERM "$timeout" || rc=$?
  if [ "$rc" -eq 1 ]; then
    echo "$HOST_S: rank $RANK $what pid $orig_pid still alive after ${timeout}s; sending SIGKILL"
    rc=0; signal_wait "$orig_pid" "$orig_start" "$orig_tag" KILL 5 || rc=$?
  fi
  case "$rc" in
    0)
      if unlink_if_unchanged "$f" "$orig_pid" "$orig_start" "$orig_gen" "$orig_tag"; then
        echo "$HOST_S: rank $RANK $what pid $orig_pid (gen=${orig_gen:-legacy}) stopped"
      else
        echo "$HOST_S: rank $RANK $what pid $orig_pid stopped; pid file changed concurrently and was preserved"
      fi
      return 0
      ;;
    2) echo "ERROR $HOST_S: cannot signal $what pid $orig_pid; pid file kept" ;;
    *) echo "ERROR $HOST_S: $what pid $orig_pid did not exit after SIGKILL; pid file kept" ;;
  esac
  return 1
}

rc=0
stop_one "$WD_FILE" watchdog "$STOP_TIMEOUT" "$5" || rc=1
stop_one "$PID_FILE" ds41-serve "$STOP_TIMEOUT" "$6" || rc=1
exit "$rc"
'

# Bound the SSH transport independently of the remote process timeouts.
# Allow 10s each for connection and flock, then TERM + 5s KILL per file.
# Give the local SSH command its own process group, including any wrapper.
bounded_remote() (
  local deadline=$((SECONDS + 30 + 2 * DS41_STOP_TIMEOUT)) child
  set -m
  remote "$@" &
  child=$!
  set +m
  while kill -0 "$child" 2>/dev/null; do
    if (( SECONDS >= deadline )); then
      echo "SSH deadline exceeded on $1" >&2
      kill -KILL -- "-$child" 2>/dev/null || true
      wait "$child" 2>/dev/null || true
      exit 124
    fi
    sleep 0.1
  done
  wait "$child"
)

run_rank() {
  local phase="$1" i="$2" wd server extra failure
  local args=("${HOSTS[$i]}" "$STOP_SCRIPT" "$DS41_RUN_DIR" "$i" "$DS41_STOP_TIMEOUT" "$CLI_GEN")
  case "$phase" in
    direct) remote "${args[@]}" "" "" ;;
    snapshot)
      bounded_remote "${args[@]}" snapshot >"$WORK/ids.$i" || {
        failure=$?
        cat "$WORK/ids.$i" >&2
        return "$failure"
      } ;;
    pinned)
      if ! read -r wd server extra <"$WORK/ids.$i" || [[ -z "$wd" || -z "$server" || -n "$extra" ]]; then
        echo "missing or invalid stop snapshot" >&2
        return 1
      fi
      bounded_remote "${args[@]}" "$wd" "$server" ;;
  esac
}

# A failed snapshot skips only that rank. Never retry it as an unscoped stop.
fanout() {
  local phase="$1" ranks="$2" i pids=()
  for i in $ranks; do
    [[ "${rank_rc[$i]:-0}" == 0 ]] || continue
    run_rank "$phase" "$i" >>"$WORK/stop.$i" 2>&1 &
    pids[i]=$!
  done
  for i in $ranks; do
    [[ -n "${pids[$i]:-}" ]] || continue
    rank_rc[i]=0
    wait "${pids[$i]}" || rank_rc[i]=$?
  done
}

rank_rc=()
if [[ -z "$CLI_GEN" && "$WORLD_SIZE" -gt 1 ]]; then
  # Workers give up six seconds after SIGTERM. Keep them alive while
  # rank 0 flushes cached prefixes and sends CMD_SHUTDOWN.
  fanout snapshot "$RANKS"
  fanout pinned 0
  fanout pinned "${RANKS#0 }"
else
  # A partially started cluster may need all ranks to roll back together.
  fanout direct "$RANKS"
fi

rc=0
for idx in $RANKS; do
  fan_rc="${rank_rc[$idx]}"
  sed "s/^/$(rank_label "$idx"): /" "$WORK/stop.$idx"
  if [[ "$fan_rc" != 0 ]]; then
    [[ "$fan_rc" == 255 ]] && echo "$(rank_label "$idx"): unreachable (ssh exit 255)" >&2
    echo "$(rank_label "$idx"): stop FAILED" >&2
    rc=1
  fi
done

if [[ "$rc" == 0 ]]; then
  echo "stop: all ${WORLD_SIZE} ranks stopped"
else
  echo "stop: FAILED on at least one rank" >&2
fi
exit "$rc"
