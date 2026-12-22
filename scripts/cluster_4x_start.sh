#!/usr/bin/env bash
# cluster_4x_start.sh — pre-flight, launch, and health-check a 4-Spark ds41-fast cluster over SSH.
#
# Usage:
#   scripts/cluster_4x_start.sh [options]
#
# Options:
#   --config FILE         Read DS41_* settings from FILE (parsed line by line, never executed).
#   --tokenizer FILE      Tokenizer JSON path on each node (default: <DS41_PACK_DIR>/tokenizer.json; verified by sha256sum across all 4 ranks).
#   --glp FILE            Opt-in Weightless GLP GGUF v3 file path on each node (verified by sha256sum across all 4 ranks; default: off).
#   --glp-alpha FLOAT     Optional GLP alpha override in [0.0, 8.0] (requires --glp; 0.0 is 0-ULP no-op).
#   --max-slots N         Maximum concurrent request slots 1..64 (default: 64).
#   --port PORT           Rank-0 loopback HTTP port strictly bound to 127.0.0.1 (default: 8199).
#   --vision              Enable native 1214 Vision across all 4 ranks (zero-copy from rank0.ds41; default ON).
#   --no-vision           Disable native 1214 Vision across all 4 ranks (text-only; saves 211.3 MiB workspace).
#   --vision-pack FILE    Optional external vision_1214.ds41 override on rank 0 (requires vision enabled).
#   --world-size N        4 (default), or 3 for the EXPERIMENTAL switchless 3-node ring (scripts/cluster_3x_start.sh).
#                         With 3: three DS41_HOSTS and DS41_PEERS, four DS41_VERBS devices, and the defaults
#                         DS41_PACK_DIR=~/models/ds41-pack-tp3, DS41_KV_TOKENS=2097152, DS41_ENGRAM_CACHE_MIB=2048,
#                         DS41_ENABLE_TP3=1. See docs/switchless-ring.md.
#                         DS41_TP3_SWITCHED=1 uses one port per node behind a RoCE switch instead of the ring:
#                         RoCE addresses in DS41_PEERS and two DS41_VERBS devices, as with four nodes.
#   --dry-run             Validate settings and print the exact 4 remote commands without running SSH.
#   -h, --help            Show this help text.
#
# Environment / --config variables (defaults are RFC 5737 documentation placeholders — override them):
#   DS41_HOSTS            4 distinct SSH targets in rank order 0..3 (default: "spark-01 spark-02 spark-03 spark-04")
#   DS41_PEERS            4 rank-ordered Rail-0 RoCE IPv4:port endpoints
#                         (switchless ring: management-LAN addresses, plus DS41_SPARKNET_MAP=/abs/path/nodes.json
#                         in DS41_ENV; see docs/switchless-ring.md)
#                         (default: "198.51.100.11:29610,198.51.100.12:29610,198.51.100.13:29610,198.51.100.14:29610")
#   DS41_PEERS_RAIL1      Legacy secondary list (unused by the engine)
#                         (default: "192.0.2.1:29611,192.0.2.2:29611,192.0.2.3:29611,192.0.2.4:29611")
#   DS41_VERBS            Two devices sharing the first GID index (default: "rocep1s0f0:3,roceP2p1s0f0:3")
#   DS41_TP3_SWITCHED     Three nodes behind a RoCE switch, one port each (0|1; default: 0, --world-size 3 only)
#   DS41_SERVE_BIN        Path to ds41-serve on each node       (default: ~/ds41-run/ds41-serve)
#   DS41_LIB              Path to libds41_fast.so on each node  (default: ~/ds41-run/libds41_fast.so)
#   DS41_PACK_DIR         Directory holding rank{0..3}.ds41     (default: ~/models/ds41-pack-tp4)
#   DS41_PACK_MANIFEST    Pack manifest verified across 4 ranks (default: <DS41_PACK_DIR>/pack_manifest.json)
#   DS41_TOKENIZER        Tokenizer JSON verified across 4 ranks (default: <DS41_PACK_DIR>/tokenizer.json)
#   DS41_GLP_FILE         Opt-in Weightless GLP GGUF v3 path on each node (default: unset / off)
#   DS41_GLP_ALPHA        Optional GLP alpha override in [0.0, 8.0] (requires DS41_GLP_FILE)
#   DS41_MAX_SLOTS        Concurrent request slots 1..64        (default: 64)
#   DS41_KV_TOKENS        Aggregate KV tokens per rank, 1024..33554432 (default: 20971520)
#   DS41_MAX_MODEL_LEN    Per-request context, 1024..1048576 and <= KV tokens (default: 1048576)
#   DS41_PORT             Rank-0 loopback HTTP port on 127.0.0.1 (default: 8199)
#   DS41_MIN_FREE_MIB     Preflight MemAvailable floor in MiB (>= 3072, default 3072)
#   DS41_ENGRAM_SAFETY_FLOOR_MIB  Post-runtime Engram reserve (>= 3072, default 4096)
#   DS41_VISION           Enable native 1214 Vision across all 4 ranks (0|1; default: 1)
#   DS41_VISION_PACK      Optional external vision_1214.ds41 override on rank 0 (requires DS41_VISION=1)
#   DS41_KV_PACKED_ONLY   Packed KV (default 1). Set 0 to allocate BF16 shadows too.
#   DS41_PREBOOT_COMPACT  Pre-boot `sync`, drop caches, and `compact_memory` (0|1; default: 1, non-fatal, skips if no passwordless sudo)
#   DS41_CUDA_LIB_DIR     CUDA shared library dir               (default: /usr/local/cuda/lib64)
#   DS41_RUN_DIR          Private remote dir (mode 700)         (default: ~/.cache/ds41-fast-cluster)
#   DS41_HEALTH_TIMEOUT   Readiness deadline in seconds         (default: 180)
#   DS41_STOP_TIMEOUT     Rollback SIGTERM->SIGKILL grace sec   (default: 10)
#   DS41_SSH              SSH command (default: "ssh -o BatchMode=yes -o ConnectTimeout=10")
#   DS41_EXTRA_ARGS       Bash array (--config only) of extra ds41-serve flags for all 4 ranks
#   DS41_ENV              One-line array of VAR=value overrides for all ranks (config only)
#                         Defaults: exact batch invariance, packed KV, 8192 MiB Engram cache,
#                         elastic VMM KV, unified concurrent decode, adaptive prefill slicing,
#                         C1 fast decode profile, both CDFP16 paths off, persistent spec mem off.
#
# Security: rank 0 strictly binds its HTTP listener to 127.0.0.1:<DS41_PORT> (never 0.0.0.0);
# ranks 1..3 bind no HTTP port. Never hardcode real hostnames, SSH keys, tokens, or secrets here.

set -euo pipefail

SCRIPT_NAME="$(basename "$0")"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd -P)"
WORLD_SIZE=4
HTTP_BIND_HOST="127.0.0.1"
HARD_MEM_FLOOR_MIB=3072

SETTINGS="DS41_HOSTS DS41_PEERS DS41_PEERS_RAIL1 DS41_VERBS DS41_SERVE_BIN DS41_LIB
  DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER DS41_GLP_FILE DS41_GLP_ALPHA DS41_MAX_SLOTS
  DS41_KV_PACKED_ONLY DS41_ENGRAM_SAFETY_FLOOR_MIB DS41_VISION DS41_VISION_PACK
  DS41_KV_TOKENS DS41_MAX_MODEL_LEN DS41_PORT DS41_MIN_FREE_MIB DS41_PREBOOT_COMPACT DS41_CUDA_LIB_DIR
  DS41_RUN_DIR DS41_HEALTH_TIMEOUT DS41_STOP_TIMEOUT DS41_SSH DS41_EXTRA_ARGS DS41_ENV DS41_TP3_SWITCHED"

usage() { awk 'NR == 1 { next } /^$/ { exit } { sub(/^# ?/, ""); print }' "$0"; }
die()   { echo "$SCRIPT_NAME: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------------------------------------
# CLI options (override --config and environment)
# ---------------------------------------------------------------------------------------------------------
CONFIG_FILE=""
DRY_RUN=0
CLI_TOKENIZER=""
CLI_GLP_FILE=""
CLI_GLP_ALPHA=""
SEEN_CLI_GLP=0
SEEN_CLI_GLP_ALPHA=0
CLI_MAX_SLOTS=""
CLI_PORT=""
CLI_VISION=""
CLI_VISION_PACK=""
SEEN_CLI_VISION=0
SEEN_CLI_NO_VISION=0
SEEN_CLI_VISION_PACK=0
SEEN_CLI_WORLD_SIZE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --world-size|--world-size=*)
      [[ "$SEEN_CLI_WORLD_SIZE" == 0 ]] || die "duplicate --world-size option"
      SEEN_CLI_WORLD_SIZE=1
      if [[ "$1" == *=* ]]; then WORLD_SIZE="${1#*=}"; shift
      else [[ $# -ge 2 ]] || die "--world-size requires 3 or 4"; WORLD_SIZE="$2"; shift 2; fi ;;
    --config)      [[ $# -ge 2 ]] || die "--config requires a file"; CONFIG_FILE="$2"; shift 2 ;;
    --config=*)    CONFIG_FILE="${1#*=}"; shift ;;
    --tokenizer)   [[ $# -ge 2 ]] || die "--tokenizer requires a file path"; CLI_TOKENIZER="$2"; shift 2 ;;
    --tokenizer=*) CLI_TOKENIZER="${1#*=}"; shift ;;
    --glp)
      [[ "$SEEN_CLI_GLP" == 0 ]] || die "duplicate --glp option"
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "--glp requires a non-empty file path"
      SEEN_CLI_GLP=1; CLI_GLP_FILE="$2"; shift 2 ;;
    --glp=*)
      [[ "$SEEN_CLI_GLP" == 0 ]] || die "duplicate --glp option"
      val="${1#*=}"
      [[ -n "$val" && "$val" != --* ]] || die "--glp requires a non-empty file path"
      SEEN_CLI_GLP=1; CLI_GLP_FILE="$val"; shift ;;
    --glp-alpha)
      [[ "$SEEN_CLI_GLP_ALPHA" == 0 ]] || die "duplicate --glp-alpha option"
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "--glp-alpha requires a non-empty float"
      SEEN_CLI_GLP_ALPHA=1; CLI_GLP_ALPHA="$2"; shift 2 ;;
    --glp-alpha=*)
      [[ "$SEEN_CLI_GLP_ALPHA" == 0 ]] || die "duplicate --glp-alpha option"
      val="${1#*=}"
      [[ -n "$val" && "$val" != --* ]] || die "--glp-alpha requires a non-empty float"
      SEEN_CLI_GLP_ALPHA=1; CLI_GLP_ALPHA="$val"; shift ;;
    --bind|--bind=*) die "HTTP is restricted to 127.0.0.1; use --port" ;;
    --max-slots)   [[ $# -ge 2 ]] || die "--max-slots requires an integer"; CLI_MAX_SLOTS="$2"; shift 2 ;;
    --max-slots=*) CLI_MAX_SLOTS="${1#*=}"; shift ;;
    --port)        [[ $# -ge 2 ]] || die "--port requires a port"; CLI_PORT="$2"; shift 2 ;;
    --port=*)      CLI_PORT="${1#*=}"; shift ;;
    --vision)
      [[ "$SEEN_CLI_VISION" == 0 ]] || die "duplicate --vision option"
      [[ "$SEEN_CLI_NO_VISION" == 0 ]] || die "cannot combine --vision and --no-vision"
      SEEN_CLI_VISION=1; CLI_VISION=1; shift ;;
    --no-vision)
      [[ "$SEEN_CLI_NO_VISION" == 0 ]] || die "duplicate --no-vision option"
      [[ "$SEEN_CLI_VISION" == 0 ]] || die "cannot combine --vision and --no-vision"
      [[ "$SEEN_CLI_VISION_PACK" == 0 ]] || die "cannot combine --no-vision and --vision-pack"
      SEEN_CLI_NO_VISION=1; CLI_VISION=0; shift ;;
    --vision-pack)
      [[ "$SEEN_CLI_VISION_PACK" == 0 ]] || die "duplicate --vision-pack option"
      [[ "$SEEN_CLI_NO_VISION" == 0 ]] || die "cannot combine --no-vision and --vision-pack"
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "--vision-pack requires a non-empty file path"
      SEEN_CLI_VISION_PACK=1; CLI_VISION_PACK="$2"; shift 2 ;;
    --vision-pack=*)
      [[ "$SEEN_CLI_VISION_PACK" == 0 ]] || die "duplicate --vision-pack option"
      [[ "$SEEN_CLI_NO_VISION" == 0 ]] || die "cannot combine --no-vision and --vision-pack"
      val="${1#*=}"
      [[ -n "$val" && "$val" != --* ]] || die "--vision-pack requires a non-empty file path"
      SEEN_CLI_VISION_PACK=1; CLI_VISION_PACK="$val"; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             die "unknown option: '$1' (use --help)" ;;
  esac
done
case "$WORLD_SIZE" in
  4) RANKS="0 1 2 3" ;;
  3) RANKS="0 1 2" ;;
  *) die "--world-size must be 3 or 4 (got '$WORLD_SIZE')" ;;
esac
LAST_RANK=$((WORLD_SIZE - 1))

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
        [[ "$mode" == split ]] || die "$name must be a bash array in --config, e.g. $name=(word1 word2)"
        read -r -a words <<<"${!name}"
        REPLY_ARR=(${words[@]+"${words[@]}"})
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------------------------------------
# Defaults & CLI overrides (RFC 5737 placeholders: 198.51.100.11..14 and 192.0.2.1..4)
# ---------------------------------------------------------------------------------------------------------
DEF_HOSTS="spark-01 spark-02 spark-03 spark-04"
DEF_PEERS="198.51.100.11:29610,198.51.100.12:29610,198.51.100.13:29610,198.51.100.14:29610"
DEF_PEERS_RAIL1="192.0.2.1:29611,192.0.2.2:29611,192.0.2.3:29611,192.0.2.4:29611"
DEF_VERBS="rocep1s0f0:3,roceP2p1s0f0:3"
DEF_KV_TOKENS=20971520
DEF_ENGRAM_CACHE_MIB=8192
DS41_TP3_SWITCHED="${DS41_TP3_SWITCHED:-0}"
if [[ "$WORLD_SIZE" == 3 ]]; then
  # Direct cables: port 0 goes to the next rank, port 1 to the previous one. Behind a switch port 0 serves both.
  # A third of the model per node leaves less memory than a quarter, so the KV pool and the Engram cache
  # start smaller.
  DEF_HOSTS="${DEF_HOSTS% *}"
  DEF_PEERS="${DEF_PEERS%,*}"
  DEF_PEERS_RAIL1="${DEF_PEERS_RAIL1%,*}"
  [[ "$DS41_TP3_SWITCHED" == 1 ]] || DEF_VERBS="${DEF_VERBS},rocep1s0f1:3,roceP2p1s0f1:3"
  DEF_KV_TOKENS=2097152
  DEF_ENGRAM_CACHE_MIB=2048
fi
DS41_PEERS="${DS41_PEERS:-$DEF_PEERS}"
DS41_PEERS_RAIL1="${DS41_PEERS_RAIL1:-$DEF_PEERS_RAIL1}"
DS41_VERBS="${DS41_VERBS:-$DEF_VERBS}"
DS41_SERVE_BIN="${DS41_SERVE_BIN:-~/ds41-run/ds41-serve}"
DS41_LIB="${DS41_LIB:-~/ds41-run/libds41_fast.so}"
DS41_PACK_DIR="${DS41_PACK_DIR:-~/models/ds41-pack-tp${WORLD_SIZE}}"
DS41_PACK_MANIFEST="${DS41_PACK_MANIFEST:-${DS41_PACK_DIR}/pack_manifest.json}"
DS41_TOKENIZER="${DS41_TOKENIZER:-${DS41_PACK_DIR}/tokenizer.json}"
[[ -n "$CLI_TOKENIZER" ]] && DS41_TOKENIZER="$CLI_TOKENIZER"

DS41_GLP_FILE="${DS41_GLP_FILE:-}"
[[ -n "$CLI_GLP_FILE" ]] && DS41_GLP_FILE="$CLI_GLP_FILE"
DS41_GLP_ALPHA="${DS41_GLP_ALPHA:-}"
[[ -n "$CLI_GLP_ALPHA" ]] && DS41_GLP_ALPHA="$CLI_GLP_ALPHA"

DS41_MAX_SLOTS="${DS41_MAX_SLOTS:-64}"
[[ -n "$CLI_MAX_SLOTS" ]] && DS41_MAX_SLOTS="$CLI_MAX_SLOTS"

DS41_KV_TOKENS="${DS41_KV_TOKENS-$DEF_KV_TOKENS}"
DS41_MAX_MODEL_LEN="${DS41_MAX_MODEL_LEN-1048576}"

DS41_PORT="${DS41_PORT:-8199}"
[[ -n "$CLI_PORT" ]] && DS41_PORT="$CLI_PORT"

DS41_VISION="${DS41_VISION:-1}"
DS41_VISION_PACK="${DS41_VISION_PACK:-}"
[[ -n "$CLI_VISION" ]] && DS41_VISION="$CLI_VISION"
[[ -n "$CLI_VISION_PACK" ]] && DS41_VISION_PACK="$CLI_VISION_PACK"
if [[ "$DS41_VISION" == 0 && -n "$DS41_VISION_PACK" ]]; then
  die "cannot combine --no-vision / DS41_VISION=0 with --vision-pack / DS41_VISION_PACK"
fi

DS41_MIN_FREE_MIB="${DS41_MIN_FREE_MIB:-3072}"
DS41_PREBOOT_COMPACT="${DS41_PREBOOT_COMPACT:-1}"
DS41_CUDA_LIB_DIR_EXPLICIT=0
[[ -n "${DS41_CUDA_LIB_DIR:-}" ]] && DS41_CUDA_LIB_DIR_EXPLICIT=1
DS41_CUDA_LIB_DIR="${DS41_CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
DS41_RUN_DIR="${DS41_RUN_DIR:-~/.cache/ds41-fast-cluster}"
DS41_HEALTH_TIMEOUT="${DS41_HEALTH_TIMEOUT:-180}"
DS41_STOP_TIMEOUT="${DS41_STOP_TIMEOUT:-10}"

if ! declare -p DS41_HOSTS >/dev/null 2>&1; then DS41_HOSTS="$DEF_HOSTS"; fi
if ! declare -p DS41_SSH >/dev/null 2>&1; then DS41_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"; fi

get_array DS41_HOSTS split; HOSTS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
IFS=',' read -r -a PEER_LIST <<<"$DS41_PEERS"
IFS=',' read -r -a PEER_LIST_R1 <<<"$DS41_PEERS_RAIL1"
get_array DS41_SSH split;   SSH_CMD=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array DS41_EXTRA_ARGS;  EXTRA_ARGS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})
get_array DS41_ENV;         ENV_WORDS=(${REPLY_ARR[@]+"${REPLY_ARR[@]}"})

# Fill missing keys individually so a partial DS41_ENV keeps the other defaults.
env_default() {
  local entry
  for entry in ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}; do
    [[ "${entry%%=*}" != "${1%%=*}" ]] || return 0
  done
  ENV_WORDS+=("$1")
}
env_default DS41_BATCH_INVARIANT_EXACT=1
env_default DS41_CDFP16_RS=0
env_default DS41_W2_DIRECT_MR_CDFP16=0
env_default "DS41_ENGRAM_CACHE_MIB=${DEF_ENGRAM_CACHE_MIB}"
env_default DS41_SPEC_K=5
env_default DS41_SPEC_MEM=0
env_default DS41_KV_VMM=1
env_default DS41_CONC_UNIFY=1
env_default DS41_PREFILL_SLICE_ADAPTIVE=1
env_default DS41_C1_TREE_COST_V2=1
env_default DS41_C1_DUAL_CONF_CUTOFF=1
env_default DS41_GRAPH_NODE_PRIO=0
env_default "DS41_KV_PACKED_ONLY=${DS41_KV_PACKED_ONLY:-1}"
env_default "DS41_ENGRAM_SAFETY_FLOOR_MIB=${DS41_ENGRAM_SAFETY_FLOOR_MIB:-4096}"
if [[ "$WORLD_SIZE" == 3 ]]; then env_default DS41_ENABLE_TP3=1; fi # the engine refuses 3 ranks without it
if [[ "$DS41_TP3_SWITCHED" == 1 ]]; then env_default DS41_TP3_SWITCHED=1; fi

# ---------------------------------------------------------------------------------------------------------
# Validation (fail closed)
# ---------------------------------------------------------------------------------------------------------
valid_ipv4() {
  local ip="$1" o
  [[ "$ip" != 0.0.0.0 ]] || return 1
  [[ "$ip" =~ ^[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}$ ]] || return 1
  for o in ${ip//./ }; do
    [[ "$o" =~ ^(0|[1-9][0-9]{0,2})$ ]] || return 1
    (( o <= 255 )) || return 1
  done
}
is_rfc5737_ip() {
  case "$1" in
    192.0.2.*|198.51.100.*|203.0.113.*) return 0 ;;
  esac
  return 1
}
valid_port()  { [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && (( $1 <= 65535 )); }
valid_uint()  { [[ "$1" =~ ^(0|[1-9][0-9]{0,9})$ ]]; }

validate_peer_list() {
  local label="$1"; shift
  local list=("$@") i j p
  [[ ${#list[@]} -eq $WORLD_SIZE ]] || die "$label must list exactly $WORLD_SIZE IPv4:port entries (got ${#list[@]})"
  for i in $RANKS; do
    p="${list[$i]}"
    [[ "$p" == *:* ]] && valid_ipv4 "${p%:*}" && valid_port "${p##*:}" \
      || die "$label entry $i must be a specific IPv4:port: '$p'"
    for ((j = 0; j < i; j++)); do
      [[ "$p" != "${list[$j]}" ]] || die "duplicate $label entry '$p' at ranks $j and $i"
    done
  done
}

validate_config() {
  local i j n p nl=$'\n'
  [[ "$DS41_TP3_SWITCHED" =~ ^[01]$ ]] || die "DS41_TP3_SWITCHED must be 0 or 1 (got '$DS41_TP3_SWITCHED')"
  [[ "$WORLD_SIZE" == 3 || "$DS41_TP3_SWITCHED" == 0 ]] || die "DS41_TP3_SWITCHED=1 needs --world-size 3"
  [[ ${#HOSTS[@]} -eq $WORLD_SIZE ]] || die "DS41_HOSTS must list exactly $WORLD_SIZE hosts (got ${#HOSTS[@]})"
  for i in $RANKS; do
    [[ "${HOSTS[$i]}" =~ ^[A-Za-z0-9_][A-Za-z0-9_.@:-]*$ ]] || die "invalid host at rank $i: '${HOSTS[$i]}'"
    for ((j = 0; j < i; j++)); do
      [[ "${HOSTS[$i]}" != "${HOSTS[$j]}" ]] || die "duplicate host '${HOSTS[$i]}' at ranks $j and $i"
    done
  done
  validate_peer_list DS41_PEERS "${PEER_LIST[@]}"
  if [[ "$DRY_RUN" == 0 ]]; then
    local addr_kind="RoCE IPv4"
    [[ "$WORLD_SIZE" == 3 && "$DS41_TP3_SWITCHED" == 0 ]] && addr_kind="management-LAN IPv4"
    for i in $RANKS; do
      p="${PEER_LIST[$i]}"
      if is_rfc5737_ip "${p%:*}"; then
        die "DS41_PEERS entry $i uses RFC 5737 documentation IP '${p%:*}'; set real ${addr_kind} addresses in cluster.conf or DS41_PEERS before launching"
      fi
    done
  fi
  validate_peer_list DS41_PEERS_RAIL1 "${PEER_LIST_R1[@]}"
  if [[ "$WORLD_SIZE" == 3 && "$DS41_TP3_SWITCHED" == 0 ]]; then
    [[ "$DS41_VERBS" =~ ^([A-Za-z0-9_]+:[0-9]+,){3}[A-Za-z0-9_]+:[0-9]+$ ]] \
      || die "DS41_VERBS must be exactly four <ib_dev>:<gid_idx> pairs with 3 ranks: two for the cable to the next rank, two for the previous one; behind a switch set DS41_TP3_SWITCHED=1 (got '$DS41_VERBS')"
  else
    [[ "$DS41_VERBS" =~ ^[A-Za-z0-9_]+:[0-9]+,[A-Za-z0-9_]+:[0-9]+$ ]] \
      || die "DS41_VERBS must be exactly two <ib_dev>:<gid_idx> pairs (got '$DS41_VERBS')"
  fi
  valid_port "$DS41_PORT" || die "DS41_PORT must be 1..65535 (got '$DS41_PORT')"
  for n in DS41_MAX_SLOTS DS41_KV_TOKENS DS41_MAX_MODEL_LEN DS41_MIN_FREE_MIB DS41_HEALTH_TIMEOUT DS41_STOP_TIMEOUT; do
    valid_uint "${!n}" || die "$n must be a non-negative decimal integer (got '${!n}')"
  done
  (( DS41_MAX_SLOTS >= 1 && DS41_MAX_SLOTS <= 64 )) \
    || die "DS41_MAX_SLOTS must be 1..64 (got $DS41_MAX_SLOTS)"
  (( DS41_KV_TOKENS >= 1024 && DS41_KV_TOKENS <= 33554432 )) \
    || die "DS41_KV_TOKENS must be 1024..33554432"
  (( DS41_MAX_MODEL_LEN >= 1024 && DS41_MAX_MODEL_LEN <= 1048576 )) \
    || die "DS41_MAX_MODEL_LEN must be 1024..1048576"
  (( DS41_MAX_MODEL_LEN <= DS41_KV_TOKENS )) \
    || die "DS41_MAX_MODEL_LEN cannot exceed DS41_KV_TOKENS"
  (( DS41_MIN_FREE_MIB >= HARD_MEM_FLOOR_MIB )) \
    || die "DS41_MIN_FREE_MIB ($DS41_MIN_FREE_MIB) must be >= hard floor ${HARD_MEM_FLOOR_MIB} MiB"
  [[ "$DS41_PREBOOT_COMPACT" =~ ^[01]$ ]] \
    || die "DS41_PREBOOT_COMPACT must be 0 or 1 (got '$DS41_PREBOOT_COMPACT')"
  [[ "$DS41_VISION" =~ ^[01]$ ]] \
    || die "DS41_VISION must be 0 or 1 (got '$DS41_VISION')"
  [[ "$DS41_VISION_PACK" != *"$nl"* ]] \
    || die "DS41_VISION_PACK must be single-line"
  if [[ -n "$DS41_VISION_PACK" && "$DS41_VISION_PACK" == --* ]]; then
    die "DS41_VISION_PACK must be a valid file path (got '$DS41_VISION_PACK')"
  fi
  (( DS41_HEALTH_TIMEOUT >= 1 && DS41_STOP_TIMEOUT >= 1 )) \
    || die "DS41_HEALTH_TIMEOUT and DS41_STOP_TIMEOUT must be >= 1"
  for n in DS41_SERVE_BIN DS41_LIB DS41_PACK_DIR DS41_PACK_MANIFEST DS41_TOKENIZER DS41_CUDA_LIB_DIR DS41_RUN_DIR; do
    [[ -n "${!n}" && "${!n}" != *"$nl"* ]] || die "$n must be non-empty and single-line"
  done
  if [[ -n "$DS41_GLP_ALPHA" && -z "$DS41_GLP_FILE" ]]; then
    die "--glp-alpha / DS41_GLP_ALPHA requires --glp / DS41_GLP_FILE"
  fi
  if [[ -n "$DS41_GLP_FILE" ]]; then
    [[ "$DS41_GLP_FILE" != *"$nl"* ]] || die "DS41_GLP_FILE must be single-line"
  fi
  if [[ -n "$DS41_GLP_ALPHA" ]]; then
    [[ "$DS41_GLP_ALPHA" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v a="$DS41_GLP_ALPHA" 'BEGIN { exit !(a >= 0.0 && a <= 8.0) }' \
      || die "DS41_GLP_ALPHA must be a non-negative decimal in [0.0, 8.0] (got '$DS41_GLP_ALPHA')"
  fi
  for p in ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}; do
    [[ "$p" =~ ^[A-Za-z_][A-Za-z0-9_]*= && "$p" != *"$nl"* ]] || die "DS41_ENV entry is not VAR=value: '$p'"
    case "$p" in
      DS41_ENABLE_TP3=*)
        [[ "${p#*=}" =~ ^[01]$ ]] || die "DS41_ENABLE_TP3 must be 0 or 1"
        [[ "$WORLD_SIZE" == 4 || "$p" == DS41_ENABLE_TP3=1 ]] || die "the engine refuses 3 ranks with DS41_ENABLE_TP3=0" ;;
      DS41_TP3_SWITCHED=*)
        [[ "$p" == "DS41_TP3_SWITCHED=$DS41_TP3_SWITCHED" && "$DS41_TP3_SWITCHED" == 1 ]] \
          || die "DS41_ENV cannot override launcher setting DS41_TP3_SWITCHED; set it on its own line or in the environment" ;;
      DS41_SPARKNET_MAP=?*|DS41_TRANSPORT=sparknet)
        [[ "$WORLD_SIZE" == 4 ]] || die "${p%%=*} selects the 4-node ring transport; remove it from DS41_ENV for 3 ranks" ;;
      DS41_GLP_FUSED=*|DS41_GLP_FUSED_FFN=*|DS41_GLP_FUSED_AG=*) ;;
      DS41_GLP_*) die "DS41_ENV cannot override launcher setting ${p%%=*}; use --glp / --glp-alpha" ;;
      DS41_VISION=*|DS41_VISION_PACK=*) die "DS41_ENV cannot override launcher setting ${p%%=*}; use --vision / --no-vision / --vision-pack" ;;
      DS41_BIND=*|DS41_HTTP_BIND=*|DS41_PORT=*|DS41_RANK=*|DS41_WORLD_SIZE=*|DS41_MAX_SLOTS=*|DS41_KV_TOKENS=*|DS41_MAX_MODEL_LEN=*|DS41_MIN_FREE_MIB=*|DS41_CUDA_LIB_DIR=*)
        die "DS41_ENV cannot override launcher setting ${p%%=*}" ;;
      DS41_ENGRAM_SAFETY_FLOOR_MIB=*)
        valid_uint "${p#*=}" && (( ${p#*=} >= HARD_MEM_FLOOR_MIB )) \
          || die "DS41_ENGRAM_SAFETY_FLOOR_MIB must be >= ${HARD_MEM_FLOOR_MIB} MiB" ;;
      DS41_ENGRAM_CACHE_MIB=*)
        [[ "${p#*=}" == auto ]] || { valid_uint "${p#*=}" && (( ${p#*=} <= 24576 )); } \
          || die "DS41_ENGRAM_CACHE_MIB must be auto or 0..24576" ;;
      DS41_KV_PACKED_ONLY=*|DS41_BATCH_INVARIANT_EXACT=*|DS41_CDFP16_RS=*|DS41_W2_DIRECT_MR_CDFP16=*|DS41_SPEC_MEM=*|DS41_WPR_NO_STALE_PROMO=*|DS41_C1_DUAL_CONF_CUTOFF=*|DS41_C1_C2T_CALIB=*|DS41_DSPARK_GUMBEL_1AG=*|DS41_DSPARK_K7_PROTECT_MASK=*|DS41_DSPARK_C8_ADAPT_BLK=*|DS41_DSPARK_C2_ADAPT_K7=*|DS41_C1_OPT_TREE=*|DS41_W4_PRUNE_STATS=*|DS41_PREFILL_SWA_BOUNDARY_AG=*|DS41_KV_VMM=*|DS41_CONC_UNIFY=*|DS41_PREFILL_SLICE_ADAPTIVE=*|DS41_C1_TREE_COST_V2=*|DS41_GRAPH_NODE_PRIO=*|DS41_LMHEAD_G16=*|DS41_L2PF_W1_WQB_TAIL=*|DS41_PREFILL_W1W3_PIPE=*|DS41_PREFILL_W1W3_PIPE_SINGLE=*|DS41_DSPARK_PREP_FAST=*|DS41_DSPARK_HEAD_G16=*)
        [[ "${p#*=}" =~ ^[01]$ ]] || die "${p%%=*} must be 0 or 1" ;;
      DS41_C1_DUAL_CONF_C=*|DS41_C1_DUAL_CONF_P=*)
        [[ "${p#*=}" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v a="${p#*=}" 'BEGIN { exit !(a >= 0.0 && a <= 1.0) }' \
          || die "${p%%=*} must be a decimal in [0.0, 1.0] (got '${p#*=}')" ;;
      DS41_C1_DUAL_CONF_MAX_TEMP=*)
        [[ "${p#*=}" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v a="${p#*=}" 'BEGIN { exit !(a >= 0.0 && a <= 10.0) }' \
          || die "${p%%=*} must be a decimal in [0.0, 10.0] (got '${p#*=}')" ;;
    esac
  done
  for p in ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}; do
    [[ "$p" != *"$nl"* ]] || die "DS41_EXTRA_ARGS entries must not contain newlines"
    case "${p%%=*}" in
      --glp|--glp-alpha) die "DS41_EXTRA_ARGS cannot override ${p%%=*}; use launcher --glp / --glp-alpha" ;;
      --vision|--no-vision|--vision-pack) die "DS41_EXTRA_ARGS cannot override ${p%%=*}; use launcher --vision / --no-vision / --vision-pack" ;;
      --bind|--worker|--rank|--world-size|--max-slots|--lib|--pack|--peers|--verbs|--tokenizer)
        die "DS41_EXTRA_ARGS cannot override ${p%%=*}; managed by cluster launcher (only rank 0 binds to 127.0.0.1)" ;;
    esac
  done
  [[ ${#SSH_CMD[@]} -ge 1 ]] || die "DS41_SSH must not be empty"
}

validate_config

make_launch_gen_id() {
  local ts rand
  ts="$(date -u +%Y%m%dT%H%M%SZ 2>/dev/null || echo 0)"
  if [[ -r /proc/sys/kernel/random/uuid ]]; then
    rand="$(tr -d '-' </proc/sys/kernel/random/uuid | cut -c1-16)"
  elif command -v uuidgen >/dev/null 2>&1; then
    rand="$(uuidgen | tr -d '-' | tr 'A-F' 'a-f' | cut -c1-16)"
  else
    rand="$(printf '%04x%04x%04x%04x' "$RANDOM" "$RANDOM" "$RANDOM" "$RANDOM")"
  fi
  printf '%s-%s-%s\n' "${ts}" "$$" "${rand}"
}
LAUNCH_GEN_ID="$(make_launch_gen_id)"
[[ "$LAUNCH_GEN_ID" =~ ^[A-Za-z0-9._:-]+$ ]] || die "failed to generate valid LAUNCH_GEN_ID"

# ---------------------------------------------------------------------------------------------------------
# Remote execution helpers
# ---------------------------------------------------------------------------------------------------------
WORK=""
make_work_dir() {
  [[ -n "$WORK" ]] && return 0
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/ds41-cluster.XXXXXX")" || die "cannot create temp dir"
  trap 'rm -rf "$WORK"' EXIT
}

remote() {
  local host="$1" script="$2"; shift 2
  local qargs=""
  if [[ $# -gt 0 ]]; then qargs="$(printf '%q ' "$@")"; fi
  "${SSH_CMD[@]}" "$host" "bash -s -- $qargs" <<<"$script"
}

FAN_RC=()
fanout() {
  local f="$1" idx pids=()
  make_work_dir
  for idx in $RANKS; do
    "$f" "$idx" >"$WORK/$f.$idx" 2>&1 &
    pids+=($!)
  done
  for idx in $RANKS; do
    if wait "${pids[$idx]}"; then FAN_RC[$idx]=0; else FAN_RC[$idx]=$?; fi
  done
}

rank_label() { printf 'rank %d (%s)' "$1" "${HOSTS[$1]}"; }

show_rank_output() {
  local f="$1" idx="$2" line
  if [[ "${FAN_RC[$idx]}" == 255 ]]; then echo "$(rank_label "$idx"): unreachable (ssh exit 255)" >&2; fi
  while IFS= read -r line; do echo "$(rank_label "$idx"): $line" >&2; done <"$WORK/$f.$idx"
}

mode_summary() {
  local compact_str="compact=off" glp_str="glp=off" vis_str=""
  [[ "$DS41_PREBOOT_COMPACT" == 1 ]] && compact_str="compact=on(non-fatal)"
  if [[ -n "$DS41_GLP_FILE" ]]; then
    glp_str="glp=${DS41_GLP_FILE}"
    [[ -n "$DS41_GLP_ALPHA" ]] && glp_str="${glp_str}(alpha=${DS41_GLP_ALPHA})"
  fi
  if [[ "$DS41_VISION" == 1 ]]; then
    if [[ -n "$DS41_VISION_PACK" ]]; then
      vis_str=" | vision=on(pack=${DS41_VISION_PACK})"
    else
      vis_str=" | vision=on(zero-copy)"
    fi
  else
    vis_str=" | vision=off"
  fi
  if [[ "$DS41_TP3_SWITCHED" == 1 ]]; then vis_str="${vis_str} | EXPERIMENTAL 3 nodes behind a switch"
  elif [[ "$WORLD_SIZE" == 3 ]]; then vis_str="${vis_str} | EXPERIMENTAL 3-node ring"; fi
  printf 'ds41-fast v0.15.0 TP%d | slots=%d | kv=%d ctx=%d | %s | %s | MemAvailable>=%d MiB%s\n' \
    "$WORLD_SIZE" "$DS41_MAX_SLOTS" "$DS41_KV_TOKENS" "$DS41_MAX_MODEL_LEN" "$compact_str" "$glp_str" "$DS41_MIN_FREE_MIB" "$vis_str"
}

warn_legacy_config() {
  local lib_lc cuda_dir_lc
  lib_lc="$(printf '%s' "$DS41_LIB" | tr '[:upper:]' '[:lower:]')"
  cuda_dir_lc="$(printf '%s' "${DS41_CUDA_LIB_DIR:-}" | tr '[:upper:]' '[:lower:]')"
  if [[ "$lib_lc" == *cuda130* || "$lib_lc" == *cu130* || "$cuda_dir_lc" == *cuda-13.0* || "$cuda_dir_lc" == *cuda130* ]]; then
    echo "WARNING: CUDA 13.0 compatibility build/runtime detected (${DS41_LIB}). Prefill and decode are slower than CUDA 13.5 on GB10; upgrade to CUDA 13.5 and libds41_fast-v0.15.0-sm121a-cuda135.so for full speed." >&2
  fi
  local old_bins=() p base
  for p in "$DS41_LIB" "$DS41_SERVE_BIN"; do
    base="$(basename "$p")"
    if [[ "$base" =~ (v0\.[6-9]|v0\.1[0-4]|v0[6-9]0|v01[0-4]) ]]; then
      old_bins+=("$base")
    fi
  done
  if (( ${#old_bins[@]} > 0 )); then
    echo "WARNING: cluster.conf points to an older ds41-fast binary (${old_bins[*]}); update both ds41-serve and libds41_fast.so to v0.15.0 on all ${WORLD_SIZE} nodes." >&2
  fi
  local disabled=() entry
  for entry in ${ENV_WORDS[@]+"${ENV_WORDS[@]}"}; do
    case "$entry" in
      DS41_SPEC_K=0|DS41_KV_VMM=0|DS41_CONC_UNIFY=0|DS41_PREFILL_SLICE_ADAPTIVE=0|DS41_C1_TREE_COST_V2=0|DS41_C1_DUAL_CONF_CUTOFF=0|DS41_C1_ADAPT_DEPTH=0|DS41_C1_PLD=0|DS41_LMHEAD_PDL=0|DS41_KV_BATCH_SNAPSHOT=0|DS41_GRAPH_NODE_PRIO=1|\
      DS41_PREFILL_SRTF=0|DS41_C64_K0_MIN_SLOTS=48|DS41_C64_COPY_ONLY=0|DS41_DECODE_MAX_M=96|DS41_PREFIX_INFLIGHT_SHARE=0|DS41_PREFIX_CLASS_MIN_M=0|DS41_PREFIX_CLASS_MIN_M=4096|\
      DS41_PREFIX_MICRO_CONT=0|DS41_CSA2_SHARED_BIGM=0|DS41_DECODE_M32_FAST=0|DS41_PREFILL_INDEXER_Q8=0|DS41_H16_HOIST_SHARED_W2_A=1|\
      DS41_C1_OPT_TREE=0|DS41_DSPARK_C8_ADAPT_BLK=0|DS41_DSPARK_C2_ADAPT_K7=0|DS41_DSPARK_K7_PROTECT_MASK=0|DS41_LMHEAD_G16=0|\
      DS41_L2PF_W1_WQB_TAIL=0|DS41_PREFILL_W1W3_PIPE=0|DS41_LMHEAD_G16_MAX_M=0|DS41_LMHEAD_G16_MAX_M=16|DS41_DECODE_M64_FAST=0|\
      DS41_FORCE_PREFILL_FAST=0|DS41_DSPARK_PREP_FAST=0|DS41_PREFILL_W1W3_PIPE_SINGLE=0|DS41_DECODE_M192_FAST=0)
        disabled+=("$entry")
        ;;
    esac
  done
  if (( ${#disabled[@]} > 0 )); then
    echo "WARNING: DS41_ENV overrides fast default(s) (${disabled[*]}); remove legacy flags from old configs for full speed unless intentionally testing or rolling back." >&2
  fi
}
warn_legacy_config

# ---------------------------------------------------------------------------------------------------------
# Dry-run preview
# ---------------------------------------------------------------------------------------------------------
if [[ "$DRY_RUN" == 1 ]]; then
  echo "dry run: nothing executed. Mode: $(mode_summary)"
  echo "launch generation: ${LAUNCH_GEN_ID} (per-rank flock: ${DS41_RUN_DIR}/rank<r>.lock)"
  echo "rank 0 HTTP bind: http://${HTTP_BIND_HOST}:${DS41_PORT} (loopback only; ranks 1..${LAST_RANK} bind no HTTP port)"
  echo "peers: ${DS41_PEERS} | verbs=${DS41_VERBS}"
  glp_preview=""
  if [[ -n "$DS41_GLP_FILE" ]]; then
    glp_preview=" --glp ${DS41_GLP_FILE}"
    [[ -n "$DS41_GLP_ALPHA" ]] && glp_preview="${glp_preview} --glp-alpha ${DS41_GLP_ALPHA}"
  fi
  for idx in $RANKS; do
    role_arg="--worker"
    [[ "$idx" == 0 ]] && role_arg="--tokenizer ${DS41_TOKENIZER} --bind ${HTTP_BIND_HOST}:${DS41_PORT}"
    vis_arg=""
    if [[ "$DS41_VISION" == 1 ]]; then
      vis_arg=" --vision"
      if [[ "$idx" == 0 && -n "$DS41_VISION_PACK" ]]; then
        vis_arg+=" --vision-pack ${DS41_VISION_PACK}"
      fi
    else
      vis_arg=" --no-vision"
    fi
    echo "  $(rank_label "$idx"):"
    echo "    env DS41_RANK=${idx} DS41_WORLD_SIZE=${WORLD_SIZE} DS41_PEERS=${DS41_PEERS} DS41_PEERS_RAIL1=${DS41_PEERS_RAIL1} DS41_VERBS=${DS41_VERBS} DS41_PACK_DIR=${DS41_PACK_DIR} DS41_PACK_MANIFEST=${DS41_PACK_MANIFEST} DS41_TOKENIZER=${DS41_TOKENIZER} DS41_MAX_SLOTS=${DS41_MAX_SLOTS} DS41_KV_TOKENS=${DS41_KV_TOKENS} DS41_MAX_MODEL_LEN=${DS41_MAX_MODEL_LEN} DS41_MIN_FREE_MIB=${DS41_MIN_FREE_MIB} ${ENV_WORDS[*]+"${ENV_WORDS[*]}"} \\"
    echo "      ${DS41_SERVE_BIN} --lib ${DS41_LIB} --rank ${idx} --world-size ${WORLD_SIZE} --pack ${DS41_PACK_DIR}/rank${idx}.ds41 --max-slots ${DS41_MAX_SLOTS} --peers ${DS41_PEERS} --verbs ${DS41_VERBS} ${role_arg}${vis_arg}${glp_preview} ${EXTRA_ARGS[*]+"${EXTRA_ARGS[*]}"}"
  done
  if [[ "$DS41_PREBOOT_COMPACT" == 1 ]]; then
    echo "pre-boot compact: sync, drop_caches (3), and compact_memory (1) (DS41_PREBOOT_COMPACT=1; non-fatal, skipped if passwordless sudo unavailable)"
  else
    echo "pre-boot compact: disabled (DS41_PREBOOT_COMPACT=0)"
  fi
  echo "pre-flight: identical sha256sum(ds41-serve, libds41_fast.so, pack_manifest, tokenizer${DS41_GLP_FILE:+, glp}) across ${WORLD_SIZE} ranks + rank packs + L1/L14 Engram + engram_hash_meta_1214.bin + MemAvailable >= ${DS41_MIN_FREE_MIB} MiB"
  exit 0
fi

# ---------------------------------------------------------------------------------------------------------
# Remote scripts
# ---------------------------------------------------------------------------------------------------------
PRELUDE='
set -u
WORLD_SIZE='"$WORLD_SIZE"'
HOST_S="$(hostname -s 2>/dev/null || hostname)"
fail() { echo "FAIL $HOST_S: $*"; exit 1; }
expand() { case "$1" in "~/"*) printf "%s\n" "$HOME/${1#\~/}" ;; *) printf "%s\n" "$1" ;; esac; }
RUN_DIR="$(expand "$RUN_DIR_IN")"
PID_FILE="$RUN_DIR/rank$RANK.pid"
WD_FILE="$RUN_DIR/rank$RANK-watchdog.pid"
LOCK_FILE="$RUN_DIR/rank${RANK}.lock"
LOG="$RUN_DIR/rank$RANK.log"
WD_TAG="ds41-fast-watchdog-rank$RANK"
avail_mib() { awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo; }
acquire_rank_lock() {
  command -v flock >/dev/null || fail "flock (util-linux) not installed"
  if [ -L "$LOCK_FILE" ] || { [ -e "$LOCK_FILE" ] && [ ! -f "$LOCK_FILE" ]; }; then
    fail "lifecycle lock $LOCK_FILE must be a regular file, not a symlink or special file"
  fi
  exec 9>>"$LOCK_FILE" || fail "cannot open lifecycle lock $LOCK_FILE"
  flock -x -n 9 || fail "rank $RANK lifecycle lock busy ($LOCK_FILE); concurrent start/stop in progress"
}
run_dir_ok() {
  local mode
  if [ ! -e "$RUN_DIR" ] && [ ! -L "$RUN_DIR" ]; then return 1; fi
  if [ -L "$RUN_DIR" ] || [ ! -d "$RUN_DIR" ] || [ ! -O "$RUN_DIR" ]; then
    fail "run directory $RUN_DIR must be a directory owned by $(id -un), not a symlink"
  fi
  mode="$(stat -c %a "$RUN_DIR")" || fail "cannot stat $RUN_DIR"
  [ $((8#$mode & 8#077)) -eq 0 ] || fail "run directory $RUN_DIR has mode $mode; must be 700"
  return 0
}
make_run_dir() {
  run_dir_ok && return 0
  mkdir -p "$(dirname "$RUN_DIR")" && mkdir -m 700 "$RUN_DIR" 2>/dev/null || [ -d "$RUN_DIR" ] || fail "cannot create $RUN_DIR"
  run_dir_ok || fail "cannot create $RUN_DIR"
}
proc_start() {
  local s f
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 1
  s="${s##*) }"
  read -r -a f <<<"$s"
  [ "${#f[@]}" -ge 20 ] && [ "${f[0]}" != Z ] || return 1
  printf "%s\n" "${f[19]}"
}
proc_arg0() { { tr "\0" "\n" <"/proc/$1/cmdline" | head -n 1; } 2>/dev/null; }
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
write_pidfile() {
  local tmp
  tmp="$(mktemp "$RUN_DIR/.pid.XXXXXX")" || return 1
  printf "%s %s %s\n%s\n" "$2" "$3" "$4" "$5" >"$tmp" && mv -f "$tmp" "$1" || { rm -f "$tmp"; return 1; }
}
unlink_owned_pidfile() {
  local f="$1" exp_pid="$2" exp_start="$3" exp_gen="$4" exp_tag="$5"
  if read_pidfile "$f" && [ "$PF_PID" = "$exp_pid" ] && [ "$PF_START" = "$exp_start" ] && [ "$PF_GEN" = "$exp_gen" ] && [ "$PF_TAG" = "$exp_tag" ]; then
    rm -f "$f"
  fi
}
pid_state() {
  local rc=0
  read_pidfile "$1" || rc=$?
  case "$rc" in
    1) PSTATE=none ;;
    2) PSTATE=invalid ;;
    *) if same_proc "$PF_PID" "$PF_START" "$PF_TAG"; then PSTATE=running; else PSTATE=stale; fi ;;
  esac
}
'

PREFLIGHT_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; BIN_IN="$3"; LIB_IN="$4"; PACK_DIR_IN="$5"; MANIFEST_IN="$6"; TOKENIZER_IN="$7"; MIN_FREE_MIB="$8"; PREBOOT_COMPACT="${9:-1}"; GLP_IN="${10:-}"; VIS_PACK_IN="${11:-}"
'"$PRELUDE"'
BIN="$(expand "$BIN_IN")"
LIB="$(expand "$LIB_IN")"
PACK_DIR="$(expand "$PACK_DIR_IN")"
MANIFEST="$(expand "$MANIFEST_IN")"
TOKENIZER="$(expand "$TOKENIZER_IN")"
GLP_FILE=""
if [ -n "$GLP_IN" ]; then
  GLP_FILE="$(expand "$GLP_IN")"
  [ -f "$GLP_FILE" ] && [ -r "$GLP_FILE" ] && [ -s "$GLP_FILE" ] || fail "missing or empty GLP file $GLP_FILE"
fi
if [ "$RANK" = "0" ] && [ -n "$VIS_PACK_IN" ]; then
  VIS_PACK_FILE="$(expand "$VIS_PACK_IN")"
  [ -f "$VIS_PACK_FILE" ] && [ -r "$VIS_PACK_FILE" ] && [ -s "$VIS_PACK_FILE" ] || fail "missing or empty vision pack $VIS_PACK_FILE"
fi
[ -f "$BIN" ] && [ -x "$BIN" ] || fail "ds41-serve not executable at $BIN"
[ -f "$LIB" ] && [ -r "$LIB" ] || fail "libds41_fast.so not readable at $LIB"
[ -f "$PACK_DIR/rank$RANK.ds41" ] && [ -r "$PACK_DIR/rank$RANK.ds41" ] || fail "missing TP$WORLD_SIZE pack $PACK_DIR/rank$RANK.ds41"
meta="$PACK_DIR/engram_hash_meta_1214.bin"
[ -f "$meta" ] && [ -r "$meta" ] && [ -s "$meta" ] || fail "missing or empty Engram hash metadata $meta"
for layer in 1 14; do
  table="$PACK_DIR/engram_L${layer}_rank${RANK}.bin"
  [ -f "$table" ] && [ -r "$table" ] && [ -s "$table" ] || fail "missing or empty Engram table $table"
done
[ -f "$MANIFEST" ] && [ -r "$MANIFEST" ] || fail "missing pack manifest $MANIFEST"
[ -f "$TOKENIZER" ] && [ -r "$TOKENIZER" ] || fail "missing tokenizer $TOKENIZER"
command -v sha256sum >/dev/null || fail "sha256sum not installed"
command -v curl >/dev/null || fail "curl not installed"
command -v setsid >/dev/null || fail "setsid (util-linux) not installed"
command -v flock >/dev/null || fail "flock (util-linux) not installed"
make_run_dir
acquire_rank_lock
for f in "$PID_FILE" "$WD_FILE"; do
  pid_state "$f"
  case "$PSTATE" in
    running) fail "rank $RANK already running (pid $PF_PID gen=${PF_GEN:-legacy}); run cluster_${WORLD_SIZE}x_stop.sh first" ;;
    invalid) fail "malformed pid file $f; inspect and remove it first" ;;
  esac
done
COMPACT_STATUS="disabled"
if [ "$PREBOOT_COMPACT" = "1" ]; then
  if [ -w /proc/sys/vm/compact_memory ]; then
    sync || true
    DROP_OK=0
    if [ -w /proc/sys/vm/drop_caches ] && printf "3\n" >/proc/sys/vm/drop_caches 2>/dev/null; then
      DROP_OK=1
    fi
    if printf "1\n" >/proc/sys/vm/compact_memory 2>/dev/null; then
      if [ "$DROP_OK" = "1" ]; then COMPACT_STATUS="ok(drop_caches+compact)"; else COMPACT_STATUS="ok"; fi
    else
      COMPACT_STATUS="skipped(write-failed)"
    fi
  elif command -v sudo >/dev/null 2>&1; then
    sync || true
    DROP_OK=0
    if printf "3\n" | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then
      DROP_OK=1
    elif sudo -n sh -c "echo 3 > /proc/sys/vm/drop_caches" 2>/dev/null; then
      DROP_OK=1
    fi
    if printf "1\n" | sudo -n tee /proc/sys/vm/compact_memory >/dev/null 2>&1; then
      if [ "$DROP_OK" = "1" ]; then COMPACT_STATUS="ok(drop_caches+compact)"; else COMPACT_STATUS="ok"; fi
    elif sudo -n sh -c "echo 1 > /proc/sys/vm/compact_memory" 2>/dev/null; then
      if [ "$DROP_OK" = "1" ]; then COMPACT_STATUS="ok(drop_caches+compact)"; else COMPACT_STATUS="ok"; fi
    else
      COMPACT_STATUS="skipped(no-passwordless-sudo)"
    fi
  else
    COMPACT_STATUS="skipped(no-sudo)"
  fi
fi
A="$(avail_mib)"
[ -n "$A" ] && [ "$A" -ge "$MIN_FREE_MIB" ] || fail "MemAvailable ${A:-0} MiB < hard floor ${MIN_FREE_MIB} MiB"
SHA_BIN="$(sha256sum "$BIN" | awk "{print \$1}")" || fail "sha256sum failed on $BIN"
SHA_LIB="$(sha256sum "$LIB" | awk "{print \$1}")" || fail "sha256sum failed on $LIB"
SHA_MAN="$(sha256sum "$MANIFEST" | awk "{print \$1}")" || fail "sha256sum failed on $MANIFEST"
SHA_TOK="$(sha256sum "$TOKENIZER" | awk "{print \$1}")" || fail "sha256sum failed on $TOKENIZER"
SHA_GLP="0000000000000000000000000000000000000000000000000000000000000000"
if [ -n "$GLP_FILE" ]; then
  SHA_GLP="$(sha256sum "$GLP_FILE" | awk "{print \$1}")" || fail "sha256sum failed on $GLP_FILE"
fi
echo "COMPACT $COMPACT_STATUS"
echo "MEM $A"
echo "PACK $PACK_DIR/rank$RANK.ds41"
echo "SHA $SHA_BIN $SHA_LIB $SHA_MAN $SHA_TOK $SHA_GLP"
'

WD_BODY='PID="$1"; START="$2"; FLOOR="$3"; LOG="$4"
alive() {
  local s f
  s="$(cat "/proc/$PID/stat" 2>/dev/null)" || return 1
  s="${s##*) }"; read -r -a f <<<"$s"
  [ "${f[0]}" != Z ] && [ "${f[19]:-}" = "$START" ]
}
LOW_STREAK=0
while alive; do
  A=$(awk "/^MemAvailable:/{print int(\$2/1024)}" /proc/meminfo)
  if [ -n "$A" ] && [ "$A" -lt "$FLOOR" ]; then
    LOW_STREAK=$((LOW_STREAK + 1))
    if [ "$LOW_STREAK" -ge 3 ]; then
      echo "WATCHDOG_KILL $(date -Iseconds) MemAvailable=${A}MiB < ${FLOOR}MiB (streak=${LOW_STREAK})" >>"$LOG"
      kill -TERM "$PID" 2>/dev/null
      sleep 3
      alive && kill -KILL "$PID" 2>/dev/null
      exit 0
    fi
  else
    LOW_STREAK=0
  fi
  sleep 1
done
'

LAUNCH_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; GEN_ID="$3"; BIN_IN="$4"; LIB_IN="$5"; PACK_DIR_IN="$6"; MANIFEST_IN="$7"; TOKENIZER_IN="$8"; CUDA_LIB="$9"; FLOOR_MIB="${10}"; MAX_SLOTS="${11}"; KV_TOKENS="${12}"; MAX_MODEL_LEN="${13}"; PEERS="${14}"; PEERS_R1="${15}"; VERBS="${16}"; GLP_IN="${17}"; GLP_ALPHA_IN="${18}"; VIS_ON="${19}"; VIS_PACK_IN="${20}"; NENV="${21}"; shift 21
'"$PRELUDE"'
'"WD_BODY=$(printf '%q' "$WD_BODY")"'
ENV_WORDS=(); i=0; while [ "$i" -lt "$NENV" ]; do ENV_WORDS+=("$1"); shift; i=$((i + 1)); done
BIN="$(expand "$BIN_IN")"
LIB="$(expand "$LIB_IN")"
PACK_DIR="$(expand "$PACK_DIR_IN")"
MANIFEST="$(expand "$MANIFEST_IN")"
TOKENIZER="$(expand "$TOKENIZER_IN")"
if [ -n "$CUDA_LIB" ]; then
  CUDA_LIB_PATH="$(expand "$CUDA_LIB")"
  CUDA_LIB_PIN=1
else
  CUDA_LIB_PATH="/usr/local/cuda/lib64"
  CUDA_LIB_PIN=0
fi
EXTRA_GLP=()
if [ -n "$GLP_IN" ]; then
  GLP_FILE="$(expand "$GLP_IN")"
  EXTRA_GLP=(--glp "$GLP_FILE")
  if [ -n "$GLP_ALPHA_IN" ]; then
    EXTRA_GLP+=(--glp-alpha "$GLP_ALPHA_IN")
  fi
fi
EXTRA_VIS=()
if [ "$VIS_ON" = "1" ]; then
  EXTRA_VIS=(--vision)
  if [ "$RANK" = "0" ] && [ -n "$VIS_PACK_IN" ]; then
    VIS_PACK_FILE="$(expand "$VIS_PACK_IN")"
    EXTRA_VIS+=(--vision-pack "$VIS_PACK_FILE")
  fi
else
  EXTRA_VIS=(--no-vision)
fi
LIB_DIR="$(dirname "$LIB")"
make_run_dir
acquire_rank_lock
for f in "$PID_FILE" "$WD_FILE"; do
  pid_state "$f"
  case "$PSTATE" in
    running) fail "rank $RANK already running (pid $PF_PID gen=${PF_GEN:-legacy}); aborting concurrent launch" ;;
    invalid) fail "malformed pid file $f; inspect and remove it first" ;;
  esac
done
RUN_ENV=(
  "LD_LIBRARY_PATH=${LIB_DIR}:${CUDA_LIB_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  "DS41_RANK=${RANK}"
  "DS41_WORLD_SIZE=${WORLD_SIZE}"
  "DS41_PEERS=${PEERS}"
  "DS41_PEERS_RAIL1=${PEERS_R1}"
  "DS41_VERBS=${VERBS}"
  "DS41_PACK_DIR=${PACK_DIR}"
  "DS41_PACK_MANIFEST=${MANIFEST}"
  "DS41_TOKENIZER=${TOKENIZER}"
  "DS41_MAX_SLOTS=${MAX_SLOTS}"
  "DS41_KV_TOKENS=${KV_TOKENS}"
  "DS41_MAX_MODEL_LEN=${MAX_MODEL_LEN}"
  "DS41_MIN_FREE_MIB=${FLOOR_MIB}"
  "DS41_LAUNCH_GEN_ID=${GEN_ID}"
)
if [ "$CUDA_LIB_PIN" = "1" ]; then
  RUN_ENV+=("DS41_CUDA_LIB_DIR=${CUDA_LIB_PATH}")
fi
EXTRA_TOK=()
if [ "$RANK" = "0" ]; then
  EXTRA_TOK=(--tokenizer "$TOKENIZER")
fi
RUN_ENV+=(${ENV_WORDS[@]+"${ENV_WORDS[@]}"})
[ -s "$LOG" ] && mv -f "$LOG" "${LOG}.prev"
setsid env -u DS41_CUDA_LIB_DIR -u DS41_VISION_PACK "${RUN_ENV[@]}" "$BIN" --lib "$LIB" --rank "$RANK" --world-size "$WORLD_SIZE" --pack "$PACK_DIR/rank$RANK.ds41" --max-slots "$MAX_SLOTS" --peers "$PEERS" --verbs "$VERBS" ${EXTRA_TOK[@]+"${EXTRA_TOK[@]}"} ${EXTRA_VIS[@]+"${EXTRA_VIS[@]}"} ${EXTRA_GLP[@]+"${EXTRA_GLP[@]}"} "$@" >"$LOG" 2>&1 </dev/null 9>&- &
PID=$!
START="$(proc_start "$PID")" || fail "rank $RANK exited immediately: $(tail -n 5 "$LOG" | tr "\n" "|")"
end=$((SECONDS + 10)); ok=0
while [ "$(proc_start "$PID" || true)" = "$START" ]; do
  if [ "$(proc_arg0 "$PID")" = "$BIN" ]; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ]; then
  [ "$(proc_start "$PID" || true)" = "$START" ] && kill -KILL "$PID" 2>/dev/null
  fail "rank $RANK did not start (pid $PID): $(tail -n 5 "$LOG" | tr "\n" "|")"
fi
write_pidfile "$PID_FILE" "$PID" "$START" "$GEN_ID" "$BIN" || { same_proc "$PID" "$START" "$BIN" && kill -KILL "$PID" 2>/dev/null; fail "cannot write $PID_FILE"; }
setsid bash -c "$WD_BODY" "$WD_TAG" "$PID" "$START" "$FLOOR_MIB" "$LOG" >/dev/null 2>&1 </dev/null 9>&- &
WPID=$!
WSTART="$(proc_start "$WPID" || true)"
end=$((SECONDS + 5)); ok=0
while [ -n "$WSTART" ]; do
  if same_proc "$WPID" "$WSTART" "$WD_TAG"; then ok=1; break; fi
  [ "$SECONDS" -lt "$end" ] && [ "$(proc_start "$WPID" || true)" = "$WSTART" ] || break
  sleep 0.1
done
if [ "$ok" != 1 ] || ! write_pidfile "$WD_FILE" "$WPID" "$WSTART" "$GEN_ID" "$WD_TAG"; then
  [ "$ok" = 1 ] && same_proc "$WPID" "$WSTART" "$WD_TAG" && kill -KILL "$WPID" 2>/dev/null
  same_proc "$PID" "$START" "$BIN" && kill -TERM "$PID" 2>/dev/null || true
  unlink_owned_pidfile "$PID_FILE" "$PID" "$START" "$GEN_ID" "$BIN"
  fail "rank $RANK watchdog failed to start; ds41-serve stopped"
fi
echo "LAUNCHED rank=$RANK gen=$GEN_ID pid=$PID watchdog=$WPID log=$LOG"
'

READY_SCRIPT='RUN_DIR_IN="$1"; RANK=0; GEN_ID="$2"; HTTP_HOST="$3"; PORT="$4"; MAXT="$5"
'"$PRELUDE"'
run_dir_ok || { echo DEAD; exit 0; }
pid_state "$PID_FILE"; [ "$PSTATE" = running ] && [ "$PF_GEN" = "$GEN_ID" ] || { echo DEAD; exit 0; }
curl -s -o /dev/null -w "%{http_code}\n" --max-time "$MAXT" "http://$HTTP_HOST:$PORT/health_generate" || echo 000
'

ALIVE_SCRIPT='RUN_DIR_IN="$1"; RANK="$2"; GEN_ID="$3"
'"$PRELUDE"'
run_dir_ok || { echo "missing $RUN_DIR"; exit 1; }
pid_state "$PID_FILE"
if [ "$PSTATE" != running ]; then echo "ds41-serve exited; see $LOG"; exit 1; fi
if [ "$PF_GEN" != "$GEN_ID" ]; then echo "rank $RANK replaced by generation ${PF_GEN:-legacy} (expected $GEN_ID)"; exit 1; fi
echo "OK MemAvailable=$(avail_mib) MiB"
'

preflight_rank() {
  remote "${HOSTS[$1]}" "$PREFLIGHT_SCRIPT" "$DS41_RUN_DIR" "$1" "$DS41_SERVE_BIN" "$DS41_LIB" \
    "$DS41_PACK_DIR" "$DS41_PACK_MANIFEST" "$DS41_TOKENIZER" "$DS41_MIN_FREE_MIB" \
    "$DS41_PREBOOT_COMPACT" "$DS41_GLP_FILE" "$DS41_VISION_PACK"
}

launch_rank() {
  local idx="$1"
  local args=()
  if [[ "$idx" == 0 ]]; then
    args+=(--bind "${HTTP_BIND_HOST}:${DS41_PORT}")
  else
    args+=(--worker)
  fi
  args+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  local cuda_lib_arg=""
  if [[ "$DS41_CUDA_LIB_DIR_EXPLICIT" == 1 ]]; then
    cuda_lib_arg="$DS41_CUDA_LIB_DIR"
  fi
  remote "${HOSTS[$idx]}" "$LAUNCH_SCRIPT" "$DS41_RUN_DIR" "$idx" "$LAUNCH_GEN_ID" "$DS41_SERVE_BIN" "$DS41_LIB" \
    "$DS41_PACK_DIR" "$DS41_PACK_MANIFEST" "$DS41_TOKENIZER" "$cuda_lib_arg" \
    "$DS41_MIN_FREE_MIB" "$DS41_MAX_SLOTS" "$DS41_KV_TOKENS" "$DS41_MAX_MODEL_LEN" \
    "$DS41_PEERS" "$DS41_PEERS_RAIL1" "$DS41_VERBS" \
    "$DS41_GLP_FILE" "$DS41_GLP_ALPHA" "$DS41_VISION" "$DS41_VISION_PACK" \
    "${#ENV_WORDS[@]}" ${ENV_WORDS[@]+"${ENV_WORDS[@]}"} "${args[@]}"
}

alive_rank() { remote "${HOSTS[$1]}" "$ALIVE_SCRIPT" "$DS41_RUN_DIR" "$1" "$LAUNCH_GEN_ID"; }

START_LAUNCHED=0
abort_start() {
  trap - INT TERM
  echo "start: $1" >&2
  if [[ "$START_LAUNCHED" == 1 && -x "$SCRIPT_DIR/cluster_4x_stop.sh" ]]; then
    wait 2>/dev/null || true
    echo "start: rolling back generation ${LAUNCH_GEN_ID} ..." >&2
    local stop_args=(--world-size "$WORLD_SIZE" --gen "$LAUNCH_GEN_ID")
    [[ -n "$CONFIG_FILE" ]] && stop_args+=(--config "$CONFIG_FILE")
    DS41_HOSTS="${HOSTS[*]}" DS41_RUN_DIR="$DS41_RUN_DIR" DS41_STOP_TIMEOUT="$DS41_STOP_TIMEOUT" \
      DS41_SSH="${SSH_CMD[*]}" "$SCRIPT_DIR/cluster_4x_stop.sh" "${stop_args[@]}" >&2 || true
  fi
  exit 1
}

# ---------------------------------------------------------------------------------------------------------
# Execute: Pre-flight -> Launch -> Readiness
# ---------------------------------------------------------------------------------------------------------
echo "mode: $(mode_summary)"
echo "pre-flight on ${WORLD_SIZE} nodes ..."
fanout preflight_rank
ref=""; rc=0
for idx in $RANKS; do
  out="$WORK/preflight_rank.$idx"
  if [[ "${FAN_RC[$idx]}" != 0 ]]; then show_rank_output preflight_rank "$idx"; rc=1; continue; fi
  sha="$(sed -n 's/^SHA //p' "$out" | tail -n 1)"
  pack="$(sed -n 's/^PACK //p' "$out" | tail -n 1)"
  mem="$(sed -n 's/^MEM //p' "$out" | tail -n 1)"
  compact="$(sed -n 's/^COMPACT //p' "$out" | tail -n 1)"
  if [[ ! "$sha" =~ ^[0-9a-f]{64}\ [0-9a-f]{64}\ [0-9a-f]{64}\ [0-9a-f]{64}\ [0-9a-f]{64}$ ]]; then
    echo "$(rank_label "$idx"): missing or malformed SHA-256 pre-flight report" >&2
    show_rank_output preflight_rank "$idx"
    rc=1
    continue
  fi
  echo "$(rank_label "$idx"): pack=$pack compact=${compact:-unknown} MemAvailable=${mem} MiB"
  if [[ -z "$ref" ]]; then
    ref="$sha"
  elif [[ "$sha" != "$ref" ]]; then
    echo "$(rank_label "$idx"): SHA-256 mismatch vs rank 0 (bin/lib/manifest/tokenizer/glp)" >&2
    echo "  rank 0: $ref" >&2
    echo "  rank $idx: $sha" >&2
    rc=1
  fi
done
[[ "$rc" == 0 && -n "$ref" ]] || die "pre-flight failed; nothing started"
read -r ref_bin ref_lib ref_man ref_tok ref_glp <<<"$ref"
echo "pre-flight OK (ds41-serve ${ref_bin}, libds41_fast.so ${ref_lib}, manifest ${ref_man}, tokenizer ${ref_tok}${DS41_GLP_FILE:+, glp ${ref_glp}})"

trap 'abort_start "interrupted"' INT TERM
START_LAUNCHED=1
echo "launching ${WORLD_SIZE} ranks (gen=${LAUNCH_GEN_ID}) ..."
fanout launch_rank
for idx in $RANKS; do
  line="$(grep '^LAUNCHED ' "$WORK/launch_rank.$idx" | tail -n 1 || true)"
  if [[ "${FAN_RC[$idx]}" == 0 && "$line" =~ ^LAUNCHED\ rank=$idx\ gen=[A-Za-z0-9._:-]+\ pid=[1-9][0-9]*\ watchdog=[1-9][0-9]*\  ]]; then
    echo "$(rank_label "$idx"): ${line#LAUNCHED }"
  else
    show_rank_output launch_rank "$idx"; echo "$(rank_label "$idx"): launch FAILED" >&2; rc=1
  fi
done
[[ "$rc" == 0 ]] || abort_start "launch failed"

echo "waiting up to ${DS41_HEALTH_TIMEOUT}s for rank 0 (${HOSTS[0]}) http://${HTTP_BIND_HOST}:${DS41_PORT}/health_generate ..."
t0=$SECONDS; deadline=$((SECONDS + DS41_HEALTH_TIMEOUT)); next_alive=$SECONDS; code=""
while :; do
  left=$((deadline - SECONDS))
  (( left > 0 )) || break
  if (( SECONDS >= next_alive )); then
    fanout alive_rank
    for idx in $RANKS; do
      if [[ "${FAN_RC[$idx]}" != 0 ]]; then
        show_rank_output alive_rank "$idx"; rc=1
      fi
    done
    [[ "$rc" == 0 ]] || break
    next_alive=$((SECONDS + 10))
  fi
  maxt=$(( left < 15 ? left : 15 ))
  code="$(remote "${HOSTS[0]}" "$READY_SCRIPT" "$DS41_RUN_DIR" "$LAUNCH_GEN_ID" "$HTTP_BIND_HOST" "$DS41_PORT" "$maxt" 2>/dev/null | tail -n 1)" || code="ssh-failed"
  [[ "$code" == 200 ]] && break
  if [[ "$code" == DEAD ]]; then echo "$(rank_label 0): ds41-serve exited" >&2; rc=1; break; fi
  sleep 2
done

if [[ "$code" != 200 || "$rc" != 0 ]]; then
  abort_start "cluster did not become healthy within $((SECONDS - t0))s (last http=${code:-none})"
fi

# Final mandatory liveness verification across ALL ranks (never ignore SSH exit 255!)
fanout alive_rank
alive_rc=0
for idx in $RANKS; do
  line="$(tail -n 1 "$WORK/alive_rank.$idx" 2>/dev/null || true)"
  if [[ "${FAN_RC[$idx]}" != 0 || "$line" != OK* ]]; then
    show_rank_output alive_rank "$idx"
    echo "$(rank_label "$idx"): final liveness check FAILED (rc=${FAN_RC[$idx]})" >&2
    alive_rc=1
  fi
done
if [[ "$alive_rc" != 0 ]]; then
  abort_start "final liveness verification failed (one or more ranks dead or unreachable)"
fi

trap - INT TERM
echo "healthy in $((SECONDS - t0))s — API listening on ${HOSTS[0]} http://${HTTP_BIND_HOST}:${DS41_PORT}/v1/chat/completions"
for idx in $RANKS; do
  echo "$(rank_label "$idx"): $(tail -n 1 "$WORK/alive_rank.$idx")"
done
