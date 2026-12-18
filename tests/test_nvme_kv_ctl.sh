#!/bin/sh
# nvme_kv_ctl.py against files written by the C++ store (test_nvme_kv_host --emit DIR).
set -eu
cd "$(dirname "$0")/.."
BIN=${1:-build/test_nvme_kv_host}
D=$(mktemp -d "${TMPDIR:-/tmp}/ds41nvkctl.XXXXXX"); D=$(cd "$D" && pwd -P); trap 'rm -rf "$D"' EXIT
fail() { echo "FAIL test_nvme_kv_ctl: $*" >&2; exit 1; }
"$BIN" --emit "$D/kv" 2>/dev/null
out=$(python3 -I scripts/nvme_kv_ctl.py status --dir "$D/kv")
for want in 'not in use, mode 0600' 'entries: 2, [0-9]* bytes .* 0.03M tokens' \
            'last used: oldest 5.0 h ago, newest 0.0 h ago' 'TTL since last use: 7.0 days' 'waiting to be erased: 0 MiB'; do
  echo "$out" | grep -q "$want" || fail "status lacks '$want': $out"
done
python3 -I scripts/nvme_kv_ctl.py wipe --dir "$D/kv" | grep -q deleted || fail "wipe"
[ ! -e "$D/kv/rank0.kv" ] || fail "file still there"
python3 -I scripts/nvme_kv_ctl.py status --dir "$D/kv" | grep -q 'no stored conversations' || fail "status after wipe"
# In use: the marker is left for the engine and the command reports it.
"$BIN" --emit "$D/kv" 2>/dev/null
python3 -I - "$D/kv" <<'PY' || fail "wipe of a file in use"
import fcntl, os, subprocess, sys
d = sys.argv[1]
f = open(d + "/rank0.kv", "rb"); fcntl.flock(f, fcntl.LOCK_EX)
r = subprocess.run([sys.executable, "-I", "scripts/nvme_kv_ctl.py", "wipe", "--dir", d, "--timeout", "0.5"], capture_output=True)
assert r.returncode == 1 and os.path.exists(d + "/rank0.wipe") and os.path.getsize(d + "/rank0.kv") > 0, r
PY
echo "PASS: test_nvme_kv_ctl"
