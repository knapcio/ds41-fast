#!/usr/bin/env bash
# cluster_4x_stop.sh — cleanly stop ds41-serve and per-node watchdogs on all 4 Sparks over SSH.
#
# Usage:
#   scripts/cluster_4x_stop.sh [options]
#
# Options:
#   --config FILE     Read DS41_* settings from FILE (parsed line by line, never executed).
#   --timeout SEC     Grace period in seconds between SIGTERM and SIGKILL (default: 10).
#   --gen ID          Only stop/unlink PID files matching launch generation ID (used by rollback).
#   --world-size N    4 (default), or 3 for the experimental 3-node ring (scripts/cluster_3x_stop.sh).
#   --dry-run         Print what would be stopped on each node without running SSH.
#   -h, --help        Show this help text.
#
# Environment / --config variables (defaults are RFC 5737 / generic placeholders — override them):
#   DS41_HOSTS        4 distinct SSH targets in rank order 0..3 (default: "spark-01 spark-02 spark-03 spark-04")
#   DS41_RUN_DIR      Private remote dir containing rank<r>.pid and rank<r>-watchdog.pid
#                     (default: ~/.cache/ds41-fast-cluster)
#   DS41_STOP_TIMEOUT SIGTERM -> SIGKILL grace period in seconds (default: 10)
#   DS41_SSH          SSH command (default: "ssh -o BatchMode=yes -o ConnectTimeout=10")
#
# Safety: a PID is signalled ONLY if both its /proc/<pid>/stat start time and its argv tag still match
# the recorded pid file, so a reused PID is never signalled.

set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
WORLD_SIZE=4
SETTINGS="DS41_HOSTS DS41_PEERS DS41_PEERS_RAIL1 DS41_VERBS DS41_SERVE_BIN DS41_LIB
  DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER DS41_GLP_FILE DS41_GLP_ALPHA DS41_MAX_SLOTS
  DS41_KV_PACKED_ONLY DS41_ENGRAM_SAFETY_FLOOR_MIB DS41_VISION DS41_VISION_PACK
  DS41_KV_TOKENS DS41_MAX_MODEL_LEN DS41_PORT DS41_MIN_FREE_MIB DS41_PREBOOT_COMPACT DS41_CUDA_LIB_DIR
  DS41_RUN_DIR DS41_HEALTH_TIMEOUT DS41_STOP_TIMEOUT DS41_SSH DS41_EXTRA_ARGS DS41_ENV DS41_TP3_SWITCHED"

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die()   { echo "$SCRIPT_NAME: $*" >&2; exit 1; }

CONFIG_FILE=""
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
      else [[ $# -ge 2 ]] || die "--world-size requires 3 or 4"; WORLD_SIZE="$2"; shift 2; fi ;;
    --config)    [[ $# -ge 2 ]] || die "--config requires a file"; CONFIG_FILE="$2"; shift 2 ;;
    --config=*)  CONFIG_FILE="${1#*=}"; shift ;;
    --timeout)   [[ $# -ge 2 ]] || die "--timeout requires seconds"; CLI_TIMEOUT="$2"; shift 2 ;;
    --timeout=*) CLI_TIMEOUT="${1#*=}"; shift ;;
    --gen)       [[ $# -ge 2 ]] || die "--gen requires a launch generation ID"; CLI_GEN="$2"; shift 2 ;;
    --gen=*)     CLI_GEN="${1#*=}"; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           die "unknown option: '$1' (use --help)" ;;
  esac
done
DEF_HOSTS="spark-01 spark-02 spark-03 spark-04"
case "$WORLD_SIZE" in
  4) RANKS="0 1 2 3" ;;
  3) RANKS="0 1 2"; DEF_HOSTS="${DEF_HOSTS% *}" ;;
  *) die "--world-size must be 3 or 4 (got '$WORLD_SIZE')" ;;
esac

CFG_SQ="'[^']*'"
CFG_DQ='"[^"$`\\]*"'
CFG_BW='[A-Za-z0-9_./:,@%+=-]+'
CFG_TOK="(${CFG_SQ}|${CFG_DQ}|${CFG_BW})+"
CFG_TAIL='([[:space:]]+(#.*)?)?$'
CFG_SCALAR_RE="^(DS41_[A-Z0-9_]+)=(${CFG_TOK})?${CFG_TAIL}"
CFG_ARRAY_RE="^(DS41_[A-Z0-9_]+)=[(]([[:space:]]*${CFG_TOK})*[[:space:]]*[)]${CFG_TAIL}"

is_setting() { case " $(echo $SETTINGS) " in *" $1 "*) return 0 ;; esac; return 1; }

load_config() {
  local file="$1" line n=0 name
  [[ -f "$file" && -r "$file" ]] || die "config file not readable: $file"
  while IFS= read -r line || [[ -n "$line" ]]; do
    n=$((n + 1))
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ $CFG_SCALAR_RE ]] || [[ "$line" =~ $CFG_ARRAY_RE ]]; then
      name="${BASH_REMATCH[1]}"
      is_setting "$name" || die "$file:$n: unknown setting '$name'"
      eval "$line"
    else
      die "$file:$n: expected DS41_NAME=value or DS41_NAME=(word ...) without \$, \`, \\, globs or braces"
    fi
  done <"$file"
}

if [[ -n "$CONFIG_FILE" ]]; then load_config "$CONFIG_FILE"; fi

get_array() {
  local name="$1" mode="${2:-strict}" decl words
  REPLY_ARR=()
  decl="$(declare -p "$name" 2>/dev/null || true)"
  case "$decl" in
    "declare -a"*) eval "REPLY_ARR=(\${${name}[@]+\"\${${name}[@]}\"})" ;;
    "") ;;
    *)
      if [[ -n "${!name}" ]]; then
        [[ "$mode" == split ]] || die "$name must be a bash array in --config"
        read -r -a words <<<"${!name}"
        REPLY_ARR=(${words[@]+"${words[@]}"})
      fi
      ;;
  esac
}

DS41_RUN_DIR="${DS41_RUN_DIR:-~/.cache/ds41-fast-cluster}"
DS41_STOP_TIMEOUT="${DS41_STOP_TIMEOUT:-10}"
[[ -n "$CLI_TIMEOUT" ]] && DS41_STOP_TIMEOUT="$CLI_TIMEOUT"
if ! declare -p DS41_HOSTS >/dev/null 2>&1; then DS41_HOSTS="$DEF_HOSTS"; fi
if ! declare -p DS41_SSH >/dev/null 2>&1; then DS41_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi

get_array DS41_HOSTS split; HOSTS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array DS41_SSH split;   SSH_CMD=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})

[[ ${#HOSTS[@]} -eq $WORLD_SIZE ]] || die "DS41_HOSTS must list exactly $WORLD_SIZE hosts (got ${#HOSTS[@]})"
for idx in $RANKS; do
  [[ "${HOSTS[$idx]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "invalid host at rank $idx: '${HOSTS[$idx]}'"
  for ((j = 0; j < idx; j++)); do
    [[ "${HOSTS[$idx]}" != "${HOSTS[$j]}" ]] || die "duplicate host '${HOSTS[$idx]}' at ranks $j and $idx"
  done
done
[[ "$DS41_STOP_TIMEOUT" =~ ^[1-9][0-9]{0,5}$ ]] || die "DS41_STOP_TIMEOUT must be a positive integer"
if [[ -n "$CLI_GEN" ]]; then
  [[ "$CLI_GEN" =~ ^[A-Za-z0-9._:-]+$ ]] || die "invalid --gen launch generation ID: '$CLI_GEN'"
fi
[[ ${#SSH_CMD[@]} -ge 1 ]] || die "DS41_SSH must not be empty"

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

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

remote() {
  local host="$1" script="$2"; shift 2
  local qargs=""
  if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
  "${SSH_CMD[@]}" "$host" "bash -s -- $qargs" <<<"$script"
}

STOP_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; STOP_TIMEOUT="$3"; EXPECT_GEN="$4"
set -u
HOST_S="$(hostname -s 2>/dev/null || hostname)"
fail() { echo "ERROR $HOST_S: $*"; exit 1; }
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
PID_FILE="$RUN_DIR/rank$RANK.pid"
WD_FILE="$RUN_DIR/rank$RANK-watchdog.pid"
LOCK_FILE="$RUN_DIR/rank${RANK}.lock"

if [ ! -e "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ]; then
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

proc_start() {
  local s f
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*) }"; read -r -a f <<<"$s"
  [ "${#f[@]}" -ge 20 ] && [ "${f[0]}" != Z ] || return 1
  printf "%s\n" "${f[19]}"
}
proc_has_arg() { { tr "\0" "\n" <"/proc/$1/cmdline" | grep -Fxq -- "$2"; } 2>/dev/null; }
same_proc() { local st; st="$(proc_start "$1")" || return 1; [ "$st" = "$2" ] && proc_has_arg "$1" "$3"; }

read_pidfile() {
  PF_PID=""; PF_START=""; PF_GEN=""; PF_TAG=""
  if [ ! -e "$1" ] && [ ! -L "$1" ]; then return 1; fi
  [ -f "$1" ] && [ ! -L "$1" ] || return 2
  local extra=""
  { IFS=" " read -r PF_PID PF_START PF_GEN extra && IFS= read -r PF_TAG; } <"$1" || return 2
  [ -z "$extra" ] || return 2
  [[ "$PF_PID" =~ ^[1-9][0-9]{0,9}$ ]] && [[ "$PF_START" =~ ^[0-9]{1,20}$ ]] && [ -n "$PF_TAG" ] || return 2
  if [ -n "$PF_GEN" ]; then
    [[ "$PF_GEN" =~ ^[A-Za-z0-9._:-]+$ ]] || return 2
  fi
  return 0
}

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
stop_one "$WD_FILE" watchdog "$STOP_TIMEOUT" || rc=1
stop_one "$PID_FILE" ds41-serve "$STOP_TIMEOUT" || rc=1
exit "$rc"
'

pids=()
for idx in $RANKS; do
  remote "${HOSTS[$idx]}" "$STOP_SCRIPT" "$DS41_RUN_DIR" "$idx" "$DS41_STOP_TIMEOUT" "$CLI_GEN" >"$WORK/stop.$idx" 2>&1 &
  pids+=($!)
done

rc=0
for idx in $RANKS; do
  if wait "${pids[$idx]}"; then fan_rc=0; else fan_rc=$?; fi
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
