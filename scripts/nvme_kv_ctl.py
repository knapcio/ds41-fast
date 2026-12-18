#!/usr/bin/env python3
"""Inspect or erase the NVMe prefix-cache files (DS41_NVME_KV) of THIS node.

  nvme_kv_ctl.py status [--dir DIR]     sizes, record count, ages (no conversation content)
  nvme_kv_ctl.py wipe   [--dir DIR]     erase all stored conversations

`wipe` works with the engine running: it leaves a marker and waits until the engine, once idle, has
erased its file. With the engine stopped it deletes the file. Run it on every node. An SSD may keep
old cells until it trims them; use disk encryption if that matters. Standard library only.
"""
import argparse
import fcntl
import glob
import hashlib
import os
import re
import struct
import sys
import time

BLOCK, ENTRY, RECORDS = 1 << 20, 32768, 512


def default_dir():
    return os.environ.get("DS41_NVME_KV_DIR") or os.path.expanduser("~/.cache/ds41-fast-kv")


def files(d):
    return sorted(p for p in glob.glob(os.path.join(glob.escape(d), "rank*.kv"))
                  if re.fullmatch(r"rank\d+\.kv", os.path.basename(p)) and not os.path.islink(p))


def in_use(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def records(f):
    out = []
    for i in range(RECORDS):
        f.seek(BLOCK + i * ENTRY)
        e = f.read(ENTRY)
        if len(e) != ENTRY or e[:8] != b"DS41NKVE" or hashlib.sha256(e[:-32]).digest() != e[-32:]:
            continue
        # RecordMeta: uid, token_digest, namespace, seq (u64), created (i64), payload, ckpt_hash (u64), len (i32)
        f_ = struct.unpack_from("<QQQQqQQi", e, 16)
        out.append({"created": f_[4], "bytes": f_[5], "tokens": f_[7]})
    return out


def status(d):
    found = files(d)
    if not found:
        print(f"{d}: no stored conversations")
    for p in found:
        with open(p, "rb") as f:
            busy = in_use(f.fileno())
            st = os.fstat(f.fileno())
            r = records(f)
        ages = [(time.time() - x["created"]) / 3600 for x in r]
        print(f"{p}: {'in use by an engine' if busy else 'not in use'}, mode {st.st_mode & 0o777:04o}, "
              f"file {st.st_size / 2**30:.1f} GiB, {len(r)} conversations, "
              f"{sum(x['tokens'] for x in r) / 1e6:.2f}M tokens, {sum(x['bytes'] for x in r) / 2**30:.2f} GiB"
              + (f", age {min(ages):.1f}-{max(ages):.1f} h" if ages else ""))
    return 0


def wipe(d, timeout):
    rc = 0
    for p in files(d):
        with open(p, "r+b") as f:
            if not in_use(f.fileno()):
                f.truncate(0)
                os.fsync(f.fileno())
                os.unlink(p)
                print(f"{p}: deleted")
                continue
        marker = p[:-3] + ".wipe"
        os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600))
        end = time.monotonic() + timeout
        while os.path.exists(marker) and time.monotonic() < end:
            time.sleep(0.2)
        if os.path.exists(marker):
            print(f"{p}: NOT erased yet; the engine does it when it is idle (marker left in place)", file=sys.stderr)
            rc = 1
        else:
            print(f"{p}: erased by the running engine")
    for m in glob.glob(os.path.join(glob.escape(d), "rank*.wipe")):
        if not os.path.exists(m[:-5] + ".kv"):
            os.unlink(m)
    if rc == 0:
        print(f"{d}: no stored conversations left")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "wipe"])
    ap.add_argument("--dir", default=default_dir())
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for a running engine")
    a = ap.parse_args()
    return status(a.dir) if a.command == "status" else wipe(a.dir, a.timeout)


if __name__ == "__main__":
    sys.exit(main())
