#!/usr/bin/env bash
# cluster_common.sh — settings, config parser, rank count and SSH helpers of cluster_start.sh and cluster_stop.sh.
# Both scripts source it. It does nothing on its own.

SETTINGS="DS41_HOSTS DS41_PEERS DS41_PEERS_RAIL1 DS41_VERBS DS41_SERVE_BIN DS41_LIB
  DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER DS41_GLP_FILE DS41_GLP_ALPHA
  DS41_GLP_DUAL_MODEL DS41_GLP_MODEL_NAME DS41_MAX_SLOTS
  DS41_KV_PACKED_ONLY DS41_ENGRAM_SAFETY_FLOOR_MIB DS41_VISION DS41_VISION_PACK
  DS41_KV_TOKENS DS41_MAX_MODEL_LEN DS41_PORT DS41_MIN_FREE_MIB DS41_PREBOOT_COMPACT DS41_CUDA_LIB_DIR
  DS41_RUN_DIR DS41_HEALTH_TIMEOUT DS41_STOP_TIMEOUT DS41_SSH DS41_EXTRA_ARGS DS41_ENV DS41_TP3_SWITCHED DS41_TP3_CHAIN
  DS41_VERIFY_ENGRAM"

# With a full drive the server must still be stopped: if /tmp takes no file, temporary files (here-strings of bash too) go to the RAM disk of Linux.
takes_file() { # <directory>
  local f rc=0
  f="$(mktemp "$1/ds41-room.XXXXXX" 2>/dev/null)" || return 1
  { printf '%8192s' "" >"$f"; } 2>/dev/null || rc=1
  rm -f "$f"
  return "$rc"
}
if [[ -z "${TMPDIR:-}" ]] && ! takes_file /tmp && takes_file /dev/shm; then TMPDIR=/dev/shm; fi

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die()   { echo "$SCRIPT_NAME: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------
# Safe config file parser (no command substitution, no globs, no arbitrary shell execution)
# ---------------------------------------------------------------------------------------------------------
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
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "$line" || "$line" == \#* ]] && continue
    if [[ "$line" =~ $CFG_SCALAR_RE ]] || [[ "$line" =~ $CFG_ARRAY_RE ]]; then
      name="${BASH_REMATCH[1]}"
      is_setting "$name" || die "$file:$n: unknown setting '$name'"
      if [[ "$line" == "$name=("* ]]; then
        case "$name" in
          DS41_HOSTS|DS41_SSH|DS41_ENV|DS41_EXTRA_ARGS) ;;
          *) die "$file:$n: $name takes a single value" ;;
        esac
      fi
      eval "$line"
    else
      die "$file:$n: expected DS41_NAME=value or DS41_NAME=(word ...) without \$, \`, \\, globs or braces"
    fi
  done <"$file"
}

# Copies an array setting into REPLY_ARR. With `split`, a plain string is split at spaces.
get_array() {
  local name="$1" mode="${2:-strict}" decl words
  REPLY_ARR=()
  decl="$(declare -p "$name" 2>/dev/null || true)"
  case "$decl" in
    "declare -a"*) eval "REPLY_ARR=(\${${name}[@]+\"\${${name}[@]}\"})" ;;
    "") ;;
    *)
      if [[ -n "${!name}" ]]; then
        [[ "$mode" == split ]] || die "$name must be a bash array in --config, e.g. $name=(word1 word2)"
        read -r -a words <<<"${!name}"
        REPLY_ARR=(${words[@]+"${words[@]}"})
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------
# Rank count and hosts
# ---------------------------------------------------------------------------------------------------------
DEF_HOSTS="spark-01 spark-02 spark-03 spark-04"

# Sets WORLD_SIZE and RANKS: --world-size wins, then the number of DS41_HOSTS, then 4.
resolve_world_size() {
  if [[ "$SEEN_CLI_WORLD_SIZE" == 0 ]]; then
    WORLD_SIZE=4
    if declare -p DS41_HOSTS >/dev/null 2>&1; then
      get_array DS41_HOSTS split
      WORLD_SIZE="${#REPLY_ARR[@]}"
      [[ "$WORLD_SIZE" == [1234] ]] || die "DS41_HOSTS must list 1, 2, 3, or 4 hosts (got $WORLD_SIZE)"
    fi
  fi
  case "$WORLD_SIZE" in
    4) RANKS="0 1 2 3" ;;
    3) RANKS="0 1 2"; DEF_HOSTS="${DEF_HOSTS% *}" ;;
    2) RANKS="0 1";   DEF_HOSTS="spark-01 spark-02" ;;
    1) RANKS="0";     DEF_HOSTS="localhost" ;;
    *) die "--world-size must be 1, 2, 3, or 4 (got '$WORLD_SIZE')" ;;
  esac
}

load_hosts_and_ssh() {
  if ! declare -p DS41_HOSTS >/dev/null 2>&1; then DS41_HOSTS="$DEF_HOSTS"; fi
  if ! declare -p DS41_SSH >/dev/null 2>&1; then DS41_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi
  get_array DS41_HOSTS split; HOSTS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
  get_array DS41_SSH split;   SSH_CMD=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
}

validate_hosts_and_ssh() {
  local i j
  [[ ${#HOSTS[@]} -eq $WORLD_SIZE ]] || die "DS41_HOSTS must list exactly $WORLD_SIZE hosts (got ${#HOSTS[@]})"
  for i in $RANKS; do
    [[ "${HOSTS[$i]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "invalid host at rank $i: '${HOSTS[$i]}'"
    for ((j = 0; j < i; j++)); do
      [[ "${HOSTS[$i]}" != "${HOSTS[$j]}" ]] || die "duplicate host '${HOSTS[$i]}' at ranks $j and $i"
    done
  done
  [[ ${#SSH_CMD[@]} -ge 1 ]] || die "DS41_SSH must not be empty"
}

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

# ---------------------------------------------------------------------------------------------------------
# Remote execution (SSH, or local bash if the only host is this machine)
# ---------------------------------------------------------------------------------------------------------
is_local_host() {
  case "$1" in
    localhost|127.0.0.1) return 0 ;;
    *) [[ "$1" == "$(hostname -s 2>/dev/null || hostname)" ]] ;;
  esac
}

# A single host can be another machine, and user@host always means SSH.
runs_locally() { [[ "$WORLD_SIZE" == 1 ]] && is_local_host "$1"; }

remote() {
  local host="$1" script="$2"; shift 2
  if runs_locally "$host"; then
    bash -s -- "$@" <<<"$script"
    return $?
  fi
  local qargs=""
  if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
  "${SSH_CMD[@]}" "$host" "bash -s -- $qargs" <<<"$script"
}

# Sent to the nodes as text, because workers do not need a checkout. Expects RUN_DIR_IN and RANK.
# A PID counts as ours only if its /proc start time and one exact argument match the pid file.
REMOTE_LIB='
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
PID_FILE="$RUN_DIR/rank$RANK.pid"
WD_FILE="$RUN_DIR/rank$RANK-watchdog.pid"
LOCK_FILE="$RUN_DIR/rank${RANK}.lock"
proc_start() {
  local s f
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*) }"
  read -r -a f <<<"$s"
  [ "${#f[@]}" -ge 20 ] && [ "${f[0]}" != Z ] || return 1
  printf "%s\n" "${f[19]}"
}
proc_has_arg() { { tr "\0" "\n" <"/proc/$1/cmdline" | grep -Fxq -- "$2"; } 2>/dev/null; }
same_proc() {
  local st
  st="$(proc_start "$1")" || return 1
  [ "$st" = "$2" ] && proc_has_arg "$1" "$3"
}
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
'
