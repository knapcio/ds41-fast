"""Offline checks of cluster_start.sh, cluster_stop.sh and their 3x/4x wrappers. No SSH or model files required."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
START = HERE / "cluster_start.sh"
STOP = HERE / "cluster_stop.sh"
COMMON = HERE / "cluster_common.sh"
START4 = HERE / "cluster_4x_start.sh"
STOP4 = HERE / "cluster_4x_stop.sh"
EXAMPLE = HERE / "cluster.conf.example"
START3 = HERE / "cluster_3x_start.sh"
STOP3 = HERE / "cluster_3x_stop.sh"
EXAMPLE3 = HERE / "cluster3.conf.example"
EXAMPLE2 = HERE / "cluster2.conf.example"
EXAMPLE1 = HERE / "cluster1.conf.example"
# The newest release in the changelog. The launcher banner must name it.
VERSION = re.search(r"^## (v[0-9.]+)", (HERE.parent / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)[1]

GEN = re.compile(r"\d{8}T\d{6}Z-\d+-[0-9a-f]{16}")

# Stands in for ssh: answers the pre-flight, fails the launch of rank 1 and records every stop request.
FAKE_SSH = r"""
host=$1; set -- $2; rank=$5; script=$(cat)
zeros=$(printf '0%.0s' {1..64})
case "$script" in
  *'STOP_TIMEOUT="$3"'*) printf '%s\n' "$host rank=$rank gen=$7" >>stops ;;
  *'GEN_ID="$3"; BIN_IN'*)
    [ "$rank" != 1 ] || { echo "FAIL $host: no GPU"; exit 1; }
    echo "LAUNCHED rank=$rank gen=$6 pid=11 watchdog=12 log=x" ;;
  *) if [ -f "warn$rank" ]; then echo "WARN $(cat "warn$rank")"; fi
     printf '%s\n' "COMPACT ok" "ENGRAM $(cat "engram$rank" 2>/dev/null || echo "- unchecked(no-manifest)")" "MEM 99999" "PACK rank$rank.ds41" "SHA $zeros $zeros $zeros $zeros $zeros" ;;
esac
"""

# Linux tools that the pre-flight needs, so that it also runs on macOS. sha256sum records what it reads,
# and with LAUNCHED it writes that file for rank 1 meanwhile.
# With FAKE_PROC, awk reads the files of that directory instead of those in /proc.
STUBS = {
    "awk": """#!/bin/bash
args=()
for a in "$@"; do
  case "$a" in /proc/*) [ -z "${FAKE_PROC:-}" ] || a="$FAKE_PROC/${a#/proc/}" ;; esac
  args+=("$a")
done
exec /usr/bin/awk "${args[@]}"
""",
    "getconf": "#!/bin/sh\necho 4096\n",
    "flock": "#!/bin/sh\nexit 0\n",
    "setsid": "#!/bin/sh\nexit 1\n",
    "stat": """#!/usr/bin/env -S python3 -IS
import os, sys
st = os.stat(sys.argv[-1])
out = sys.argv[sys.argv.index("-c") + 1]
for key, value in (("%a", oct(st.st_mode & 0o777)[2:]), ("%s", st.st_size), ("%d", st.st_dev), ("%i", st.st_ino),
                   ("%y", st.st_mtime_ns), ("%z", st.st_ctime_ns)):
    out = out.replace(key, str(value))
print(out)
""",
    "sha256sum": """#!/usr/bin/env -S python3 -IS
import hashlib, os, sys
for name in sys.argv[1:]:
    with open(os.environ["SHA_LOG"], "a") as log:
        log.write(name + "\\n")
        try: os.fstat(9), log.write("locked\\n")
        except OSError: pass
    if os.environ.get("LAUNCHED") and name.endswith("rank1.bin"):
        with open(os.environ["LAUNCHED"], "w") as pid_file: pid_file.write("x\\n")
    print(hashlib.sha256(open(name, "rb").read()).hexdigest() + "  " + name)
""",
}


class EngramShaTests(unittest.TestCase):
    """The pre-flight compares Engram tables with engram_manifest.json. No start gets past the memory floor."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        (self.work / "bin").mkdir()
        for name, text in STUBS.items():
            (self.work / "bin" / name).write_text(text)
            (self.work / "bin" / name).chmod(0o755)
        (self.work / "fake-ssh").write_text('exec bash -c "$2"\n')

    def make_pack(self, world, indent=2):
        self.world = world
        self.pack = self.work / f"pack {world}"
        self.pack.mkdir()
        layers = {}
        for layer in (1, 14):
            ranks = []
            for rank in range(world):
                (self.pack / f"rank{rank}.ds41").write_bytes(b"x")
                table = self.table(layer, rank)
                table.write_bytes(f"L{layer} rank {rank}\0".encode() * 500)
                data = table.read_bytes()
                ranks.append({"rank": rank, "filename": table.name, "start_row": rank, "file_bytes": len(data),
                              "sha256": hashlib.sha256(data).hexdigest()})
            layers[str(layer)] = {"layer_id": layer, "dim": 256, "ranks": ranks}
        for name in ("pack_manifest.json", "tokenizer.json", "engram_hash_meta_1214.bin"):
            (self.pack / name).write_text("{}")
        self.manifest = {"format": "ds41-engram-packed4k-v1", "world_size": world, "page_bytes": 4096,
                         "layers": layers, "engram_digest_u64": "0x0123456789abcdef", "elapsed_sec": 1.5}
        self.write_manifest(indent)

    def write_manifest(self, indent=2):
        (self.pack / "engram_manifest.json").write_text(json.dumps(self.manifest, indent=indent) + "\n")

    def table(self, layer, rank):
        return self.pack / f"engram_L{layer}_rank{rank}.bin"

    def preflight(self, **settings):
        """Runs the pre-flight. Returns {rank: error}."""
        log = self.work / "sha.log"
        log.write_text("")
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        env.update(PATH=f"{self.work / 'bin'}:{env['PATH']}", SHA_LOG=str(log), DS41_SSH="bash fake-ssh",
                   DS41_HOSTS=" ".join(f"node{rank}" for rank in range(self.world)),
                   DS41_PEERS=",".join(f"10.0.0.{rank + 1}:29610" for rank in range(self.world)),
                   DS41_PACK_DIR=str(self.pack), DS41_RUN_DIR=str(self.work / "run"), DS41_PREBOOT_COMPACT="0",
                   DS41_SERVE_BIN="/bin/bash", DS41_LIB="/bin/bash", **{"DS41_MIN_FREE_MIB": "9999999999", **settings})
        result = subprocess.run(["bash", START], cwd=self.work, env=env, capture_output=True, text=True, timeout=60)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nothing started", result.stderr)
        self.warnings = re.findall(r"^rank \d .*?: WARN (.*)$", result.stderr, re.M)
        return {int(rank): text for rank, text in re.findall(r"^rank (\d) .*?: FAIL \S+: (.*)$", result.stderr, re.M)}

    def start(self, **settings):
        """Returns {rank: error} and the Engram tables that were read."""
        errors = self.preflight(**settings)
        self.assertEqual(sorted(errors), list(range(self.world)))
        log = self.work / "sha.log"
        # The memory floor comes after the Engram check: whoever reaches it has passed.
        return ({rank: text for rank, text in errors.items() if "hard floor" not in text},
                sorted(name for name in log.read_text().split() if name.startswith("engram_")))

    def test_the_pack_has_to_fit(self):
        """Three and four nodes load the whole pack. A node without room for it says so before anything starts."""
        (self.work / "proc").mkdir()
        (self.work / "proc/meminfo").write_text(f"MemAvailable: {102400 * 1024} kB\n")
        for world, rest in ((3, 7152), (4, 3512)):  # with 512 MiB more, the floor of the engine
            with self.subTest(world=world):
                self.make_pack(world)
                fits = 102400 - rest - 3072
                for rank in range(world):  # sparse files: the last node has 1 MiB too much, the first ones just fit
                    os.truncate(self.pack / f"rank{rank}.ds41", (fits + (rank == world - 1)) << 20)
                errors = self.preflight(FAKE_PROC=str(self.work / "proc"), DS41_MIN_FREE_MIB="3072", DS41_VERIFY_ENGRAM="0")
                self.assertEqual(list(errors), [world - 1])
                self.assertIn(f"the pack takes {fits + 1} MiB", errors[world - 1])

    def test_small_memlock_only_warns(self):
        self.make_pack(1)
        (self.pack / "rank0.experts.bin").write_bytes(b"DS41EXPB")
        (self.work / "fake-ssh").write_text("""{ echo 'ulimit() { echo "$LIMIT"; }'; cat; } | bash -c "$2"\n""")
        for limit in ("0", "8192", "2097152", "4194304", "unlimited", ""):
            with self.subTest(limit=limit):
                self.assertEqual(self.start(LIMIT=limit, DS41_VERIFY_ENGRAM="0")[0], {})
                warnings = [w for w in self.warnings if "ulimit -l" in w]
                self.assertEqual(len(warnings), int(limit in ("0", "8192", "2097152")))
                if warnings:
                    self.assertIn(f"{limit} KiB", warnings[0])
                    self.assertIn("LimitMEMLOCK=infinity", warnings[0])

    def test_watermark_boost_only_warns(self):
        """Linux hides memory while a zone has a watermark boost. The pre-flight says so and goes on, whatever /proc holds."""
        self.make_pack(3)
        proc = self.work / "proc"
        (proc / "sys/vm").mkdir(parents=True)
        (proc / "meminfo").write_text("MemTotal: 127600812 kB\nMemAvailable: 104857600 kB\n")
        zones = ("Node 0, zone      DMA\n  pages free     875426\n        boost    {}\n        min      1\n"
                 "Node 0, zone   Normal\n  pages free     456827\n        boost    {}\n        min      123175\n"
                 "      nr_free_pages 456827\n")
        active, factor = "holds a watermark boost of {} MiB", "vm.watermark_boost_factor=15000: Linux can report"
        for setting, zoneinfo, text in (
                ("15000", zones.format(0, 111946), active.format(437)), ("0", zones.format(0, 111946), active.format(437)),
                ("15000", zones.format(512, 512), active.format(4)), ("15000", zones.format(0, 0), factor),
                ("0", zones.format(0, 0), None), ("15000", None, factor), (None, None, None), ("0", "", None),
                ("", "boost\nboost x\n", None), ("-1 x", "boost -5\n", None)):
            with self.subTest(setting=setting, zoneinfo=zoneinfo):
                for name, content in (("sys/vm/watermark_boost_factor", setting), ("zoneinfo", zoneinfo)):
                    (proc / name).unlink(missing_ok=True)
                    if content is not None:
                        (proc / name).write_text(content + "\n")
                # start() checks that every rank then stops at the memory floor, which comes after the warning.
                self.assertEqual(self.start(FAKE_PROC=str(proc), DS41_VERIFY_ENGRAM="0")[0], {})
                warnings = [w for w in self.warnings if "watermark" in w]
                self.assertEqual(len(warnings), 0 if text is None else 3, warnings)
                if text is not None:
                    self.assertIn(text, warnings[0])

    def test_verified_once_then_only_after_a_change(self):
        for world, indent in ((4, 2), (3, 2), (3, None)):
            with self.subTest(world=world, indent=indent):
                shutil.rmtree(self.work / "run", ignore_errors=True)
                shutil.rmtree(self.work / f"pack {world}", ignore_errors=True)
                self.make_pack(world, indent)
                every = sorted(self.table(layer, rank).name for layer in (1, 14) for rank in range(world))
                self.assertEqual(self.start(), ({}, every))
                # Reading takes minutes. An interrupted start must not keep the lock of the node (descriptor 9) for so long.
                self.assertNotIn("locked", (self.work / "sha.log").read_text())
                self.assertEqual(self.start(), ({}, []))
                table = self.table(14, 1)
                os.utime(table, ns=(1, 1))
                self.assertEqual(self.start(), ({}, [table.name]))
                # Same size and time as the good file, wrong bytes: still noticed, and not remembered as good.
                data = bytearray(table.read_bytes())
                data[100] ^= 1
                table.write_bytes(data)
                os.utime(table, ns=(1, 1))
                for _ in range(2):
                    errors, read = self.start()
                    self.assertEqual((list(errors), read), ([1], [table.name]))
                    self.assertIn("does not match", errors[1])

    def test_launch_while_tables_are_read(self):
        """Another start may launch in these minutes. The pre-flight then ends before it compacts the memory of a running server."""
        self.make_pack(3)
        errors, _ = self.start(LAUNCHED=str(self.work / "run" / "rank1.pid"))
        self.assertEqual(list(errors), [1])
        self.assertIn("malformed pid file", errors[1])  # as good as a running rank, which needs /proc

    def test_swapped_tables_are_named(self):
        for world in (4, 3):
            with self.subTest(world=world):
                self.make_pack(world)
                self.assertEqual(self.start()[0], {})
                a, b, spare = self.table(1, 0), self.table(1, 2), self.pack / "spare"
                a.rename(spare), b.rename(a), spare.rename(b)
                errors, read = self.start()
                self.assertEqual(read, [a.name, b.name])
                self.assertEqual(sorted(errors), [0, 2])
                self.assertIn(f"it holds the data of {b.name}", errors[0])
                self.assertIn(f"it holds the data of {a.name}", errors[2])
                self.assertEqual(self.start(DS41_VERIFY_ENGRAM="0"), ({}, []))

    def test_manifest_must_fit(self):
        self.make_pack(3)
        with self.table(14, 2).open("ab") as table:
            table.write(b"x")
        errors, _ = self.start()
        self.assertEqual(list(errors), [2])
        self.assertIn("has 5501 bytes", errors[2])
        del self.manifest["layers"]["1"]["ranks"][1]["sha256"]
        self.write_manifest()
        self.assertIn("no SHA-256 for engram_L1_rank1.bin", self.start()[0][1])
        self.manifest["world_size"] = 4
        self.write_manifest()
        errors, read = self.start()
        self.assertEqual((len(errors), read), (3, []))
        self.assertIn("is for 4 ranks, not 3", errors[0])

    def test_skipped_without_manifest_and_for_balanced_tables(self):
        self.make_pack(4)
        # rebalance_engram_shards.py --in-place changes the tables and keeps the old manifest.
        for rank in range(4):
            self.table(1, rank).write_bytes(b"DS41ENG2" + bytes(4088))
        self.assertEqual(self.start(), ({}, [self.table(14, rank).name for rank in range(4)]))
        (self.pack / "engram_manifest.json").unlink()
        shutil.rmtree(self.work / "run")
        self.assertEqual(self.start(), ({}, []))


class LauncherTests(unittest.TestCase):
    def invoke(self, *args, script=START, config="", reject="", **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "cluster.conf"
            path.write_text(config)
            result = subprocess.run(
                ["bash", script, "--dry-run", "--config", path, *args],
                env={**env, **settings}, capture_output=True, text=True, timeout=15,
            )
        if reject:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(reject, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        self.stderr = result.stderr
        return result.stdout

    def test_defaults_and_roles(self):
        for config in ("", EXAMPLE.read_text()):
            out = self.invoke("--port", "8200", config=config)
            self.assertIn("v0.22.1 TP4", out)
            self.assertIn("vision=on(zero-copy)", out)
            self.assertEqual(out.count(" --vision "), 4)
            self.assertIn("glp=off", out)
            self.assertNotIn("--glp", out)
            self.assertEqual(out.count("--bind"), 1)
            self.assertIn("--bind 127.0.0.1:8200", out)
            self.assertEqual(out.count("--worker"), 3)
            self.assertEqual(out.count("--max-slots 128 "), 4)
            for key in ("MAX_SLOTS=128", "KV_TOKENS=20971520", "MAX_MODEL_LEN=1048576",
                        "BATCH_INVARIANT_EXACT=1", "KV_PACKED_ONLY=1", "CDFP16_RS=0",
                        "W2_DIRECT_MR_CDFP16=0", "ENGRAM_CACHE_MIB=8192", "SPEC_MEM=0",
                        "ENGRAM_SAFETY_FLOOR_MIB=4096", "KV_VMM=1", "CONC_UNIFY=1",
                        "PREFILL_SLICE_ADAPTIVE=1", "C1_TREE_COST_V2=1",
                        "C1_DUAL_CONF_CUTOFF=1", "GRAPH_NODE_PRIO=0"):
                self.assertEqual(out.count("DS41_" + key + " "), 4, key)
        for flag in ("DS41_SPEC_K=5", "DS41_ENGRAM_CACHE_MIB=8192", "DS41_DRIVER_BURST_CAP_US=12000"):
            self.assertEqual(out.count(flag + " "), 4, flag)
        for promoted in ("DS41_C64_K0_MIN_SLOTS=", "DS41_C1_TREE_MAX_FORKS=",
                         "DS41_SPEC_VERIFY_MODE=", "DS41_PROFILE_SKEW="):
            self.assertNotIn(promoted, out, promoted)
        self.assertEqual(self.invoke(script=STOP, config=EXAMPLE.read_text()).count("acquire "), 4)
        # Explicit DS41_MAX_SLOTS=64 override via CLI and env; TP4 default is 128.
        out_64_cli = self.invoke("--max-slots=64")
        self.assertEqual(out_64_cli.count("--max-slots 64 "), 4)
        self.assertEqual(out_64_cli.count("DS41_MAX_SLOTS=64 "), 4)
        out_64_env = self.invoke(DS41_MAX_SLOTS="64")
        self.assertEqual(out_64_env.count("--max-slots 64 "), 4)
        self.assertEqual(out_64_env.count("DS41_MAX_SLOTS=64 "), 4)

    def check_metadata_preflight(self, start, world):
        # Run the remote preflight locally. A missing manifest stops valid cases before startup.
        with tempfile.TemporaryDirectory() as work:
            pack = Path(work)
            (pack / "fake-ssh").write_text('exec bash -c "$2"\n')
            for rank in range(world):
                (pack / f"rank{rank}.ds41").touch()
                for layer in (1, 14):
                    (pack / f"engram_L{layer}_rank{rank}.bin").write_bytes(b"x")
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(
                DS41_SSH="bash fake-ssh",
                DS41_PEERS=",".join(f"10.0.0.{rank + 1}:29610" for rank in range(world)),
                DS41_PACK_DIR=".",
                DS41_PREBOOT_COMPACT="0",
                DS41_SERVE_BIN="/bin/bash",
                DS41_LIB="/bin/bash",
            )
            meta = pack / "engram_hash_meta_1214.bin"
            for contents in (None, b"", b"x"):
                if contents is not None:
                    meta.write_bytes(contents)
                result = subprocess.run(["bash", start], cwd=work, env=env, capture_output=True,
                                        text=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"pre-flight on {world} nodes", result.stdout)
                error = "missing pack manifest" if contents else meta.name
                self.assertEqual(result.stderr.count(error), world, result.stderr)
            (pack / "rank1.ds41").unlink()
            result = subprocess.run(["bash", start], cwd=work, env=env, capture_output=True,
                                    text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stderr.count(f"missing TP{world} pack"), 1, result.stderr)

    def test_engram_metadata_preflight(self):
        self.check_metadata_preflight(START, 4)

    def test_engram_metadata_preflight_three_nodes(self):
        self.check_metadata_preflight(START3, 3)

    def test_three_node_ring(self):
        for config in ("", EXAMPLE3.read_text()):
            out = self.invoke("--port", "8200", script=START3, config=config)
            self.assertIn(f"{VERSION} TP3", out)
            self.assertIn("EXPERIMENTAL 3-node ring", out)
            self.assertNotIn("TP4", out)
            self.assertNotIn("rank3", out)
            self.assertIn("ranks 1..2 bind no HTTP port", out)
            self.assertIn("across 3 ranks", out)
            self.assertEqual(out.count("--bind"), 1)
            self.assertIn("--bind 127.0.0.1:8200", out)
            self.assertEqual(out.count("--worker"), 2)
            verbs = "rocep1s0f0:3,roceP2p1s0f0:3,rocep1s0f1:3,roceP2p1s0f1:3"
            for text in ("--world-size 3 ", f"--verbs {verbs} ", "DS41_WORLD_SIZE=3 ", "DS41_ENABLE_TP3=1 ",
                         "DS41_KV_TOKENS=8388608 ", "DS41_ENGRAM_CACHE_MIB=2048 ", "DS41_KV_PACKED_ONLY=1 ",
                         "DS41_BATCH_INVARIANT_EXACT=1 ", "DS41_PACK_DIR=~/models/ds41-pack-tp3 "):
                self.assertEqual(out.count(text), 3, text)
        # The 4-bit LM head has kernels for three ranks. An explicit setting reaches all of them, unset is the default.
        for value in ("1", "0"):
            out = self.invoke(script=START3, config=f"DS41_ENV=(DS41_LMHEAD_G16={value} DS41_DECODE_M192_FAST=94)\n")
            self.assertEqual(out.count(f"DS41_LMHEAD_G16={value} "), 3)
            self.assertEqual("overrides fast default(s) (DS41_LMHEAD_G16=0)" in self.stderr, value == "0", self.stderr)
        self.assertNotIn("DS41_LMHEAD_G16", self.invoke(script=START3))
        # Without hosts, --world-size selects the mode; the four-node defaults never enable the 3-rank engine.
        for args in (["--world-size", "3"], ["--world-size=3"]):
            self.assertIn(f"{VERSION} TP3", self.invoke(*args))
        for out in (self.invoke(), self.invoke("--world-size", "4")):
            self.assertIn(f"{VERSION} TP4", out)
            self.assertNotIn("DS41_ENABLE_TP3", out)

        for script in (STOP3, STOP):
            args = ["--world-size=3"] if script == STOP else []
            out = self.invoke(*args, script=script, config=EXAMPLE3.read_text())
            self.assertEqual(out.count("acquire "), 3)
            self.assertNotIn("rank3", out)

    def test_three_nodes_behind_a_switch(self):
        # The example documents the mode: uncommenting its two lines must be enough.
        example = re.sub(r"^#(DS41_(?:TP3_SWITCHED|VERBS)=)", r"\1", EXAMPLE3.read_text(), flags=re.M)
        self.assertNotEqual(example, EXAMPLE3.read_text())
        for config, settings in ((example, {}), ("DS41_TP3_SWITCHED=1\n", {}), ("", {"DS41_TP3_SWITCHED": "1"})):
            out = self.invoke(script=START3, config=config, **settings)
            self.assertIn("EXPERIMENTAL 3 nodes behind a switch", out)
            self.assertNotIn("3-node ring", out)
            for text in ("--world-size 3 ", "--verbs rocep1s0f0:3,roceP2p1s0f0:3 ", "DS41_TP3_SWITCHED=1 ",
                         "DS41_VERBS=rocep1s0f0:3,roceP2p1s0f0:3 ", "DS41_ENABLE_TP3=1 ", "DS41_KV_TOKENS=8388608 "):
                self.assertEqual(out.count(text), 3, text)
        self.assertEqual(self.invoke(script=STOP3, config=example).count("acquire "), 3)

        # Only three ranks have the mode, and neither the ring nor four nodes ever pass it on.
        for script, args in ((START3, []), (START, []), (START, ["--world-size", "3"])):
            for settings in ({}, {"DS41_TP3_SWITCHED": "0"}, {"DS41_TP3_SWITCHED": ""}):
                self.assertNotIn("DS41_TP3_SWITCHED", self.invoke(*args, script=script, **settings))
        plain, off = (re.sub(r"\S+Z-\d+-[0-9a-f]{16}", "GEN", self.invoke(**s)) for s in ({}, {"DS41_TP3_SWITCHED": "0"}))
        self.assertEqual(plain, off)
        self.invoke(DS41_TP3_SWITCHED="1", reject="DS41_TP3_SWITCHED=1 needs three nodes")
        for value in ("2", "yes", "01"):
            self.invoke(script=START3, DS41_TP3_SWITCHED=value, reject="DS41_TP3_SWITCHED must be 0 or 1")

        # The device count must fit the cabling.
        four = "a:3,b:3,c:3,d:3"
        self.invoke(script=START3, DS41_TP3_SWITCHED="1", DS41_VERBS=four, reject="exactly two")
        self.invoke(script=START3, DS41_TP3_SWITCHED="1", DS41_VERBS="a:3", reject="exactly two")
        self.invoke(script=START3, DS41_VERBS="a:3,b:3", reject="behind a switch set DS41_TP3_SWITCHED=1")
        # DS41_ENV would reach the engine without changing the launcher's own checks.
        for script, entry, settings in ((START3, "DS41_TP3_SWITCHED=1", {}), (START, "DS41_TP3_SWITCHED=1", {}),
                                        (START3, "DS41_TP3_SWITCHED=0", {"DS41_TP3_SWITCHED": "1"})):
            self.invoke(script=script, config=f"DS41_ENV=({entry})", reject="cannot override", **settings)

        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        result = subprocess.run(["bash", START3], env={**env, "DS41_SSH": "false", "DS41_TP3_SWITCHED": "1"},
                                capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("set real RoCE IPv4 addresses", result.stderr)

    def test_three_node_ring_rejects_bad_settings(self):
        for script in (START, STOP):
            for args in (["--world-size", "0"], ["--world-size=5"], ["--world-size="], ["--world-size", "03"]):
                self.invoke(*args, script=script, reject="--world-size must be 1, 2, 3, or 4")
            self.invoke("--world-size", script=script, reject="--world-size requires 1, 2, 3, or 4")
            self.invoke("--world-size=4", "--world-size=3", script=script, reject="duplicate --world-size")
        four_hosts = "DS41_HOSTS=(a b c d)\n"
        for script in (START3, STOP3):
            self.invoke(script=script, config=four_hosts, reject="exactly 3 hosts")
            self.invoke("--world-size=4", script=script, reject="duplicate --world-size")
        for script, args in ((START4, []), (STOP4, []), (START, ["--world-size=4"]), (STOP, ["--world-size=4"])):
            self.invoke(*args, script=script, config="DS41_HOSTS=(a b c)\n", reject="exactly 4 hosts")
        peers4 = "10.0.0.1:1,10.0.0.2:1,10.0.0.3:1,10.0.0.4:1"
        self.invoke(script=START3, DS41_PEERS=peers4, reject="exactly 3 IPv4:port")
        self.invoke(DS41_PEERS=peers4.rpartition(",")[0], reject="exactly 4 IPv4:port")
        self.invoke(script=START3, DS41_VERBS="rocep1s0f0:3,roceP2p1s0f0:3", reject="exactly four")
        self.invoke(DS41_VERBS="a:3,b:3,c:3,d:3", reject="exactly two")
        for entry, error in (("DS41_ENABLE_TP3=0", "refuses 3 ranks"), ("DS41_ENABLE_TP3=yes", "must be 0 or 1"),
                             ("DS41_TRANSPORT=sparknet", "4-node ring transport"),
                             ("DS41_SPARKNET_MAP=/tmp/map.json", "4-node ring transport")):
            self.invoke(script=START3, config=f"DS41_ENV=({entry})", reject=error)

        # The example's documentation addresses must stop a live launch before any SSH call.
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        result = subprocess.run(["bash", START3, "--config", EXAMPLE3], env={**env, "DS41_SSH": "false"},
                                capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("RFC 5737", result.stderr)
        self.assertIn("management-LAN IPv4", result.stderr)

    def test_windows_config_and_array_settings(self):
        conf = ('DS41_HOSTS=(localhost)\r\nDS41_SSH=(false)\r\nDS41_PORT=8264\r\n'
                'DS41_ENV=(DS41_SPEC_K=2)\r\nDS41_EXTRA_ARGS=()\r\nDS41_RUN_DIR="a b"\r\n')
        self.assertIn("--bind 127.0.0.1:8264", self.invoke(config=conf))
        self.assertIn("a b/rank0.lock", self.invoke(script=STOP, config=conf))
        for script in (START, STOP):
            for bad in ("DS41_PORT=(8198 8199)", "DS41_RUN_DIR=()"):
                self.invoke(script=script, config="# settings\n" + bad, reject=":2: " + bad.split("=")[0])
            self.invoke(script=script, config='DS41_PORT="$(echo 1)"\r\n', reject="expected DS41_NAME")

    def test_host_count_selects_world_size(self):
        peers = [f"10.0.0.{rank + 1}:29610" for rank in range(4)]
        for world, example in ((4, EXAMPLE), (3, EXAMPLE3)):
            names = [f"node{rank}" for rank in range(world)]
            configs = ((example.read_text(), {}), (f"DS41_HOSTS=({' '.join(names)})\n", {}),
                       ("", {"DS41_HOSTS": " ".join(names)}))
            for config, settings in configs:
                out = self.invoke(config=config, **settings)
                self.assertIn(f"{VERSION} TP{world}", out)
                self.assertEqual(out.count(f"DS41_WORLD_SIZE={world} "), world)
                self.assertEqual(out.count(f"DS41_PACK_DIR=~/models/ds41-pack-tp{world} "), world)
                self.assertEqual("DS41_ENABLE_TP3=1" in out, world == 3)
                self.assertEqual(self.invoke(script=STOP, config=config, **settings).count("acquire "), world)
            hosts = f"DS41_HOSTS=({' '.join(names)})\n"
            # A forgotten host does not silently change the mode: the peer list no longer fits.
            self.invoke(config=hosts, DS41_PEERS=",".join(peers[:7 - world]), reject=f"exactly {world} IPv4:port")
            for script in (START, STOP):
                self.invoke(f"--world-size={7 - world}", script=script, config=hosts,
                            reject=f"exactly {7 - world} hosts (got {world})")
        out2 = self.invoke(DS41_HOSTS="a b")
        self.assertIn(f"{VERSION} TP2", out2)
        self.assertEqual(out2.count("DS41_WORLD_SIZE=2 "), 2)
        out1 = self.invoke(DS41_HOSTS="a")
        self.assertIn(f"{VERSION} TP1", out1)
        self.assertEqual(out1.count("DS41_WORLD_SIZE=1 "), 1)
        for script in (START, STOP):
            for hosts in ("", "a b c d e"):
                self.invoke(script=script, DS41_HOSTS=hosts, reject="must list 1, 2, 3, or 4 hosts")

    def test_compat_wrappers(self):
        scripts = sorted(HERE.glob("cluster*.sh"))
        self.assertEqual(len(scripts), 7)
        for script in scripts:
            self.assertTrue(os.access(script, os.X_OK), f"{script.name} is not executable")
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        with tempfile.TemporaryDirectory() as work:
            for wrapper, script, world, example in ((START4, START, 4, EXAMPLE), (STOP4, STOP, 4, EXAMPLE),
                                                    (START3, START, 3, EXAMPLE3), (STOP3, STOP, 3, EXAMPLE3)):
                code = [line for line in wrapper.read_text().splitlines() if line and not line.startswith("#")]
                self.assertEqual(len(code), 1, wrapper.name)
                link = Path(work) / wrapper.name
                link.symlink_to(wrapper)
                # Run as a command, not through bash, from another directory and through a symlink.
                runs = [subprocess.run([*cmd, "--config", example, "--dry-run"], cwd=work, env=env,
                                       capture_output=True, text=True, timeout=15)
                        for cmd in ([script, "--world-size", str(world)], [script], [wrapper], [link])]
                for run in runs:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(GEN.sub("GEN", run.stdout), GEN.sub("GEN", runs[0].stdout))

    def test_failed_launch_rolls_back_every_rank(self):
        for world, start in ((4, START), (3, START), (2, START), (4, START4), (3, START3)):
            with self.subTest(start=start.name, world=world), tempfile.TemporaryDirectory() as work:
                copy = Path(work) / "scripts"
                shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("__pycache__"))
                # A checkout or an archive can lose the executable bit. The rollback must run anyway.
                (copy / "cluster_stop.sh").chmod(0o644)
                (Path(work) / "fake-ssh").write_text(FAKE_SSH)
                hosts = [f"node{rank}" for rank in range(world)]
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
                env.update(DS41_SSH="bash fake-ssh", DS41_HOSTS=" ".join(hosts), DS41_RUN_DIR="/run-dir",
                           DS41_PEERS=",".join(f"10.0.0.{rank + 1}:29610" for rank in range(world)))
                result = subprocess.run(["bash", copy / start.name], cwd=work, env=env, capture_output=True,
                                        text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("rank 1 (node1): launch FAILED", result.stderr)
                gen = GEN.search(result.stdout)[0]
                self.assertIn(f"rolling back generation {gen}", result.stderr)
                self.assertIn(f"stop: all {world} ranks stopped", result.stderr)
                self.assertEqual(sorted((Path(work) / "stops").read_text().splitlines()),
                                 [f"{host} rank={rank} gen={gen}" for rank, host in enumerate(hosts)])

    def test_preflight_warnings_do_not_stop_the_start(self):
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "fake-ssh").write_text(FAKE_SSH)
            (Path(work) / "warn1").write_text("free memory & more: 100 % 'reported' $HOME\\n")
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(DS41_SSH="bash fake-ssh", DS41_HOSTS="a b", DS41_PEERS="10.0.0.1:1,10.0.0.2:1")
            result = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=30)
            self.assertIn("launching 2 ranks", result.stdout, result.stderr)
            self.assertEqual(re.findall(r"^.*WARNING: .*memory.*$", result.stderr, re.M),
                             ["rank 1 (b): WARNING: free memory & more: 100 % 'reported' $HOME\\n"])

    def test_exit_while_waiting_for_health(self):
        # The launch replies, but the server has already gone by a later check.
        fake = FAKE_SSH.replace('case "$script" in', r"""
case "$script" in
  *'GEN_ID="$3"; BIN_IN'*)
    echo "999999999 123 ${OTHER:-$6}" >run/rank0.pid; echo server >>run/rank0.pid
    echo "LAUNCHED rank=0 gen=$6 pid=11 watchdog=12 log=x" ;;
  *'MAXT="$5"'*|*'echo "OK MemAvailable='*)
    if [[ "$CHECK" = ready && "$script" != *'MAXT="$5"'* ]]; then echo OK
    else bash "${@:2}" <<<"$script"; fi ;;
""")
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "run").mkdir(mode=0o700)
            (path / "run/rank0.log").write_text("old line\n" + "x" * 10000 + "\nlast error\x1b[0m\n")
            (path / "fake").write_text(fake)
            (path / "stat").write_text(STUBS["stat"])
            (path / "stat").chmod(0o755)
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(DS41_HOSTS="node0", DS41_RUN_DIR="run", DS41_SSH="bash fake", PATH=f"{path}:{env['PATH']}")
            for check, other in (("alive", ""), ("ready", ""), ("alive", "older"), ("ready", "older")):
                with self.subTest(check=check, other=other):
                    result = subprocess.run(["bash", START], cwd=work, capture_output=True, text=True, timeout=15,
                                            env={**env, "CHECK": check, "OTHER": other})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("rolling back generation", result.stderr)
                    self.assertEqual(result.stderr.count("last error"), int(not other), result.stderr[-500:])
                    self.assertNotIn("old line", result.stderr)
                    self.assertNotIn("\x1b", result.stderr)
                    self.assertLess(len(result.stderr), 4096)

    def test_engram_exports_must_agree(self):
        good, other = "0x00000000000000aa ok(sha256)", "0x00000000000000bb ok(unchanged)"
        for states, passes in (([good, good, good], True), ([good, other, good], False),
                               ([good, "- unchecked(no-manifest)", "- balanced-v2(checked-by-engine)"], True)):
            with self.subTest(states=states), tempfile.TemporaryDirectory() as work:
                (Path(work) / "fake-ssh").write_text(FAKE_SSH)
                for rank, state in enumerate(states):
                    (Path(work) / f"engram{rank}").write_text(state)
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
                env.update(DS41_SSH="bash fake-ssh", DS41_HOSTS="a b c",
                           DS41_PEERS="10.0.0.1:1,10.0.0.2:1,10.0.0.3:1")
                result = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual("launching 3 ranks" in result.stdout, passes, result.stderr)
                self.assertEqual("rank 1 (b): engram_manifest.json is from another export" in result.stderr, not passes)
                for rank, state in enumerate(states):
                    self.assertRegex(result.stdout, rf"rank {rank} .* engram={re.escape(state.split()[1])} MemAvailable=")

    def test_verify_engram_setting(self):
        self.assertEqual(self.invoke().count("L1/L14 Engram (SHA-256 if engram_manifest.json exists)"), 1)
        for config in ("DS41_VERIFY_ENGRAM=0\n", EXAMPLE3.read_text() + "DS41_VERIFY_ENGRAM=0\n"):
            self.assertNotIn("engram_manifest", self.invoke(config=config))
            self.invoke(script=STOP, config=config)
        self.invoke(DS41_VERIFY_ENGRAM="yes", reject="DS41_VERIFY_ENGRAM must be 0 or 1")
        self.invoke(config="DS41_ENV=(DS41_VERIFY_ENGRAM=0)", reject="cannot override launcher setting DS41_VERIFY_ENGRAM")

    def test_limits(self):
        self.invoke(DS41_PEERS="0.0.0.0:1,192.0.2.2:1,192.0.2.3:1,192.0.2.4:1", reject="DS41_PEERS")
        for port, reject in ((65432, None), (65433, "ports up to 103 above it")): # other ranks may use any port
            self.invoke(DS41_PEERS=f"10.0.0.1:{port},10.0.0.2:65535,10.0.0.3:1,10.0.0.4:1", reject=reject)
        self.invoke(DS41_ENGRAM_SAFETY_FLOOR_MIB="3071", reject="SAFETY_FLOOR_MIB")
        self.invoke(DS41_KV_TOKENS="1024", DS41_MAX_MODEL_LEN="1024")
        for key, upper in (("DS41_KV_TOKENS", 33554432), ("DS41_MAX_MODEL_LEN", 1048576)):
            for value in ("", "1023", "-1", "1M", "01024", str(upper + 1), "4294967296"):
                with self.subTest(key=key, value=value):
                    self.invoke(reject=key, **{key: value})
            self.invoke(config=f"DS41_ENV=({key}=1)", reject=key)
        self.invoke(DS41_KV_TOKENS="2048", DS41_MAX_MODEL_LEN="2049", reject="cannot exceed")

    def test_unsupported_and_reserved_flags(self):
        for args in (["--bind", "0.0.0.0:8199"], ["--bind=0.0.0.0:8199"]):
            self.invoke(*args, reject="127.0.0.1")
            self.invoke(config=f"DS41_EXTRA_ARGS=({' '.join(args)})", reject="127.0.0.1")
        for args in (["--glp", "vector"], ["--glp=vector"], ["--glp-alpha", "1"], ["--glp-alpha=1"],
                     ["--glp-dual-model"], ["--glp-model-name", "alt"], ["--glp-model-name=alt"]):
            self.invoke(config=f"DS41_EXTRA_ARGS=({' '.join(args)})", reject="cannot override")
        for key in ("DS41_GLP_FILE", "DS41_GLP_ALPHA", "DS41_GLP_DUAL_MODEL", "DS41_GLP_MODEL_NAME",
                    "DS41_VISION", "DS41_VISION_PACK"):
            self.invoke(config=f"DS41_ENV=({key}=1)", reject="cannot override")
        for flag in ("--worker", "--rank=1", "--world-size=1", "--max-slots=0", "--max-slots=129",
                     "--lib=/tmp/a.so", "--pack=/tmp/r.ds41", "--peers=10.0.0.1:1",
                     "--verbs=roce", "--tokenizer=/tmp/tok.json"):
            self.invoke(config=f"DS41_EXTRA_ARGS=({flag})", reject="cannot override")

    def test_glp_opt_in_and_validation(self):
        # 1. Valid CLI opt-in GLP (with and without spaces, ~/..., and --glp-alpha)
        out = self.invoke("--glp", "/path/with spaces/my vector.gguf", "--glp-alpha", "0")
        self.assertIn("glp=/path/with spaces/my vector.gguf(alpha=0)", out)
        self.assertEqual(out.count("--glp /path/with spaces/my vector.gguf --glp-alpha 0"), 4)

        out = self.invoke("--glp=~/my vectors/v3.gguf", "--glp-alpha=0.65")
        self.assertIn("glp=~/my vectors/v3.gguf(alpha=0.65)", out)
        self.assertEqual(out.count("--glp ~/my vectors/v3.gguf --glp-alpha 0.65"), 4)

        out = self.invoke(DS41_GLP_FILE="/opt/glp/dir.gguf", DS41_GLP_ALPHA="1.25")
        self.assertIn("glp=/opt/glp/dir.gguf(alpha=1.25)", out)
        self.assertEqual(out.count("--glp /opt/glp/dir.gguf --glp-alpha 1.25"), 4)

        out = self.invoke(config='DS41_GLP_FILE="~/vectors/a b.gguf"\nDS41_GLP_ALPHA=0.5\n')
        self.assertIn("glp=~/vectors/a b.gguf(alpha=0.5)", out)
        self.assertEqual(out.count("--glp ~/vectors/a b.gguf --glp-alpha 0.5"), 4)

        # 2. Reject empty values, flag-like values, duplicates, and --glp-alpha without --glp
        for bad_args, err_sub in (
            (["--glp", ""], "--glp requires"),
            (["--glp="], "--glp requires"),
            (["--glp", "--glp-alpha=0.5"], "--glp requires"),
            (["--glp=--dry-run"], "--glp requires"),
            (["--glp", "a.gguf", "--glp", "b.gguf"], "duplicate --glp"),
            (["--glp=a.gguf", "--glp=b.gguf"], "duplicate --glp"),
            (["--glp", "a.gguf", "--glp=b.gguf"], "duplicate --glp"),
            (["--glp", "a.gguf", "--glp-alpha", ""], "--glp-alpha requires"),
            (["--glp", "a.gguf", "--glp-alpha="], "--glp-alpha requires"),
            (["--glp", "a.gguf", "--glp-alpha", "--port"], "--glp-alpha requires"),
            (["--glp", "a.gguf", "--glp-alpha=--dry-run"], "--glp-alpha requires"),
            (["--glp", "a.gguf", "--glp-alpha", "0", "--glp-alpha", "1"], "duplicate --glp-alpha"),
            (["--glp", "a.gguf", "--glp-alpha=0", "--glp-alpha=1"], "duplicate --glp-alpha"),
            (["--glp-alpha", "0.5"], "requires --glp"),
            (["--glp-alpha=0"], "requires --glp"),
            (["--glp", "a.gguf", "--glp-alpha", "-0.1"], "DS41_GLP_ALPHA"),
            (["--glp", "a.gguf", "--glp-alpha", "8.1"], "DS41_GLP_ALPHA"),
            (["--glp", "a.gguf", "--glp-alpha", "nan"], "DS41_GLP_ALPHA"),
        ):
            with self.subTest(bad_args=bad_args):
                self.invoke(*bad_args, reject=err_sub)

        self.invoke(DS41_GLP_ALPHA="0.5", reject="requires --glp")
        self.invoke(config="DS41_GLP_ALPHA=0.5\n", reject="requires --glp")

        # 3. Missing value before --dry-run MUST fail at CLI parse without ever touching SSH!
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        base_env["DS41_SSH"] = "false"
        base_env["DS41_PEERS"] = "10.0.0.1:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610"
        for bad_cli, err_sub in (
            (["--glp", "--dry-run"], "--glp requires"),
            (["--glp", "vec.gguf", "--glp-alpha", "--dry-run"], "--glp-alpha requires"),
        ):
            res = subprocess.run(["bash", START, *bad_cli], env=base_env,
                                 capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(err_sub, res.stderr)

        # 4. Verify remote LAUNCH_SCRIPT expands ~/... GLP and vision-pack paths identically to
        #    PREFLIGHT_SCRIPT while preserving spaces as a single argument!
        start_src = START.read_text()
        self.assertIn(
            'GLP_IN="${17}"; GLP_ALPHA_IN="${18}"; VIS_ON="${19}"; VIS_PACK_IN="${20}"; ENGINE_FLOOR_MIB="${21}"; NENV="${22}"; shift 22',
            start_src,
        )
        self.assertIn('GLP_FILE="$(expand "$GLP_IN")"', start_src)
        self.assertIn('VIS_PACK_FILE="$(expand "$VIS_PACK_IN")"', start_src)
        with tempfile.TemporaryDirectory() as work:
            home = Path(work) / "remote home"
            glp_rel = "~/my vectors/glp v3.gguf"
            glp_abs = home / "my vectors" / "glp v3.gguf"
            glp_abs.parent.mkdir(parents=True)
            glp_abs.write_bytes(b"GLP-TEST")
            probe = (
                'expand() { case "$1" in "~/"*) printf "%s\\n" "$HOME/${1#\\~/}" ;; *) printf "%s\\n" "$1" ;; esac; }\n'
                'GLP_IN="$1"; GLP_ALPHA_IN="$2"\n'
                'EXTRA_GLP=()\n'
                'if [ -n "$GLP_IN" ]; then\n'
                '  GLP_FILE="$(expand "$GLP_IN")"\n'
                '  EXTRA_GLP=(--glp "$GLP_FILE")\n'
                '  if [ -n "$GLP_ALPHA_IN" ]; then EXTRA_GLP+=(--glp-alpha "$GLP_ALPHA_IN"); fi\n'
                'fi\n'
                'printf "<%s>\\n" ${EXTRA_GLP[@]+"${EXTRA_GLP[@]}"}\n'
            )
            env = {**base_env, "HOME": str(home)}
            res = subprocess.run(
                ["bash", "-c", probe, "probe", glp_rel, "0.65"],
                env=env, capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                res.stdout.splitlines(),
                ["<--glp>", f"<{glp_abs}>", "<--glp-alpha>", "<0.65>"],
            )

    def test_glp_dual_model_serving_and_validation(self):
        # 1. Valid CLI opt-in dual-model (default steered name and custom --glp-model-name)
        out = self.invoke("--glp", "~/vec.gguf", "--glp-dual-model")
        self.assertIn("glp=~/vec.gguf(dual=deepseek-v4.1-flash-1214-weightless)", out)
        # Only rank 0 receives HTTP-routing flags; all 4 ranks receive --glp
        self.assertEqual(out.count("--glp ~/vec.gguf"), 4)
        self.assertEqual(out.count("--glp-dual-model"), 1)
        self.assertNotIn("--glp-model-name", out)

        out = self.invoke("--glp", "~/vec.gguf", "--glp-alpha", "0.65", "--glp-model-name", "my-weightless")
        self.assertIn("glp=~/vec.gguf(alpha=0.65,dual=my-weightless)", out)
        self.assertEqual(out.count("--glp ~/vec.gguf --glp-alpha 0.65"), 4)
        self.assertEqual(out.count("--glp-dual-model --glp-model-name my-weightless"), 1)

        out = self.invoke("--glp=~/vec.gguf", "--glp-dual-model", "--glp-model-name=custom-glp")
        self.assertIn("glp=~/vec.gguf(dual=custom-glp)", out)
        self.assertEqual(out.count("--glp-dual-model --glp-model-name custom-glp"), 1)

        # 2. Environment and config file variants
        out = self.invoke(DS41_GLP_FILE="/opt/glp/v3.gguf", DS41_GLP_DUAL_MODEL="1")
        self.assertIn("glp=/opt/glp/v3.gguf(dual=deepseek-v4.1-flash-1214-weightless)", out)
        self.assertEqual(out.count("--glp-dual-model"), 1)

        out = self.invoke(config=(
            'DS41_GLP_FILE="~/vec.gguf"\n'
            "DS41_GLP_ALPHA=1.0\n"
            "DS41_GLP_DUAL_MODEL=1\n"
            'DS41_GLP_MODEL_NAME="deepseek-weightless"\n'
        ))
        self.assertIn("glp=~/vec.gguf(alpha=1.0,dual=deepseek-weightless)", out)
        self.assertEqual(out.count("--glp-dual-model --glp-model-name deepseek-weightless"), 1)

        # 3. Fail-closed validation
        for bad_args, err_sub in (
            (["--glp-dual-model"], "requires --glp"),
            (["--glp-model-name", "alt"], "requires --glp"),
            (["--glp-model-name=alt"], "requires --glp"),
            (["--glp", "a.gguf", "--glp-dual-model", "--glp-dual-model"], "duplicate --glp-dual-model"),
            (["--glp", "a.gguf", "--glp-model-name", ""], "--glp-model-name requires"),
            (["--glp", "a.gguf", "--glp-model-name="], "--glp-model-name requires"),
            (["--glp", "a.gguf", "--glp-model-name", "--dry-run"], "--glp-model-name requires"),
            (["--glp", "a.gguf", "--glp-model-name", "a", "--glp-model-name", "b"], "duplicate --glp-model-name"),
            (["--glp", "a.gguf", "--glp-model-name=a", "--glp-model-name=b"], "duplicate --glp-model-name"),
            (["--glp", "a.gguf", "--glp-model-name", "deepseek-v4.1-flash-1214"], "cannot equal"),
        ):
            with self.subTest(bad_args=bad_args):
                self.invoke(*bad_args, reject=err_sub)

        self.invoke(DS41_GLP_DUAL_MODEL="1", reject="requires --glp")
        self.invoke(DS41_GLP_MODEL_NAME="alt", reject="requires --glp")
        self.invoke(DS41_GLP_FILE="a.gguf", DS41_GLP_DUAL_MODEL="2", reject="DS41_GLP_DUAL_MODEL")
        self.invoke(config="DS41_GLP_FILE=a.gguf\nDS41_GLP_MODEL_NAME=deepseek-v4.1-flash-1214\n", reject="cannot equal")

    def test_cache_size(self):
        for value in ("auto", "0", "16384", "24576"):
            self.invoke(config=f"DS41_ENV=(DS41_ENGRAM_CACHE_MIB={value})")
        for value in ("-1", "24577", "8GB"):
            self.invoke(config=f"DS41_ENV=(DS41_ENGRAM_CACHE_MIB={value})", reject="CACHE_MIB")

    def test_partial_overrides(self):
        out = self.invoke(DS41_ENGRAM_SAFETY_FLOOR_MIB="5120")
        self.assertEqual(out.count("DS41_ENGRAM_SAFETY_FLOOR_MIB=5120"), 4)
        out = self.invoke(config="DS41_ENV=(DS41_SPEC_K=0 DS41_ENGRAM_CACHE_MIB=4096)")
        self.assertEqual(out.count("DS41_ENGRAM_CACHE_MIB=4096"), 4)
        self.assertNotIn("DS41_ENGRAM_CACHE_MIB=8192", out)
        self.assertEqual(out.count("DS41_SPEC_MEM=0"), 4)
        out = self.invoke(config="DS41_ENV=(DS41_KV_PACKED_ONLY=1)", DS41_KV_PACKED_ONLY="0")
        self.assertEqual(out.count("DS41_KV_PACKED_ONLY="), 4)
        self.assertNotIn("DS41_KV_PACKED_ONLY=0", out)

    def test_lock_file_lives_in_private_run_dir(self):
        custom_dir = "/var/tmp/ds41-private-run"
        start_out = self.invoke(DS41_RUN_DIR=custom_dir)
        self.assertIn(f"{custom_dir}/rank<r>.lock", start_out)
        self.assertNotIn("/tmp/ds41_cluster_rank", start_out)

        stop_out = self.invoke(script=STOP, DS41_RUN_DIR=custom_dir)
        for rank in range(4):
            self.assertIn(f"acquire {custom_dir}/rank{rank}.lock", stop_out)
        self.assertNotIn("/tmp/ds41_cluster_rank", stop_out)

        self.assertIn('LOCK_FILE="$RUN_DIR/rank${RANK}.lock"', COMMON.read_text())
        start_src = START.read_text()
        self.assertIn('\'"$REMOTE_LIB"\'', start_src)
        self.assertNotIn("/tmp/ds41_cluster_rank", start_src)
        self.assertEqual(start_src.count("make_run_dir\nacquire_rank_lock"), 1)
        self.assertEqual(start_src.count("make_run_dir\nlock_idle_rank"), 1)
        # The pre-flight gives the lock back while it reads the Engram files. It takes it and looks again before it compacts memory.
        self.assertIn("lock_idle_rank() {\n  acquire_rank_lock\n  for f in \"$PID_FILE\" \"$WD_FILE\"; do\n", start_src)
        self.assertIn("\nexec 9>&-\ncheck_engram\nlock_idle_rank\nCOMPACT_STATUS=", start_src)

        stop_src = STOP.read_text()
        self.assertIn('\'"$REMOTE_LIB"\'', stop_src)
        self.assertNotIn("/tmp/ds41_cluster_rank", stop_src)
        self.assertLess(
            stop_src.index("mode=\"$(stat -c %a \"$RUN_DIR\")\""),
            stop_src.index('exec 9>>"$LOCK_FILE"'),
        )

    def test_rfc5737_peers_rejected_on_live_launch_but_allowed_in_dry_run(self):
        cases = [
            "192.0.2.11:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610",
            "10.0.0.1:29610,198.51.100.12:29610,10.0.0.3:29610,10.0.0.4:29610",
            "10.0.0.1:29610,10.0.0.2:29610,203.0.113.13:29610,10.0.0.4:29610",
        ]
        # Dry-run must keep passing for cluster.conf.example and all RFC 5737 doc ranges.
        self.invoke(config=EXAMPLE.read_text())
        for peers in cases:
            self.invoke(DS41_PEERS=peers)

        # Live launch (without --dry-run) must fail closed before any SSH call.
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        base_env["DS41_SSH"] = "false"
        example_res = subprocess.run(
            ["bash", START, "--config", EXAMPLE],
            env=base_env, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(example_res.returncode, 0)
        self.assertIn("RFC 5737", example_res.stderr)
        self.assertIn("RoCE IPv4", example_res.stderr)

        for peers in cases:
            with self.subTest(peers=peers):
                res = subprocess.run(
                    ["bash", START],
                    env={**base_env, "DS41_PEERS": peers},
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("RFC 5737", res.stderr)
                self.assertIn("RoCE IPv4", res.stderr)

    def test_log_rotation_and_watchdog_streak(self):
        start_src = START.read_text()
        self.assertIn('[ -s "$LOG" ] && mv -f "$LOG" "${LOG}.prev"', start_src)
        self.assertIn('LOW_STREAK=0', start_src)
        self.assertIn('if [ "$LOW_STREAK" -ge 3 ]; then', start_src)
        # Both write to the end of the log, so the server cannot overwrite WATCHDOG_KILL.
        self.assertIn('"$@" >>"$LOG" 2>&1 </dev/null 9>&- &', start_src)
        self.assertIn('>>"$LOG"\n      kill -TERM "$PID"', start_src)

    def test_engine_floor_above_watchdog_floor(self):
        """The engine stops growing 512 MiB above the floor of the watchdog, with any number of nodes."""
        for hosts in ("spark-01", "spark-01 spark-02", "a b c", "a b c d"):
            out = self.invoke(config=f"DS41_HOSTS=({hosts})\n")
            self.assertEqual(out.count("DS41_MIN_FREE_MIB=3584 "), len(hosts.split()))
            self.assertIn("MemAvailable>=3072 MiB", out)
        out = self.invoke(config="DS41_HOSTS=(spark-01 spark-02)\nDS41_MIN_FREE_MIB=4096\n")
        self.assertEqual(out.count("DS41_MIN_FREE_MIB=4608 "), 2)
        start_src = START.read_text()
        self.assertIn('"DS41_MIN_FREE_MIB=${ENGINE_FLOOR_MIB}"', start_src)
        self.assertIn('KEEP_MIB=$((MIN_FREE_MIB + 512))\n', start_src)
        self.assertIn('"$WD_TAG" "$PID" "$START" "$FLOOR_MIB" "$LOG"', start_src)

    def test_vision_default_on_and_flags(self):
        # Default: vision is ON (zero-copy across all 4 ranks)
        out_default = self.invoke()
        self.assertIn("vision=on(zero-copy)", out_default)
        self.assertEqual(out_default.count(" --vision "), 4)
        self.assertNotIn("--no-vision", out_default)
        self.assertNotIn("--vision-pack", out_default)

        # --no-vision and DS41_VISION=0 disable vision explicitly on all 4 ranks
        for out_off in (self.invoke("--no-vision"), self.invoke(config="DS41_VISION=0\n")):
            self.assertIn("vision=off", out_off)
            self.assertEqual(out_off.count(" --no-vision "), 4)
            self.assertNotIn(" --vision ", out_off)
            self.assertNotIn("--vision-pack", out_off)

        # --vision remains accepted for backwards compatibility
        out_on = self.invoke("--vision")
        self.assertIn("vision=on(zero-copy)", out_on)
        self.assertEqual(out_on.count(" --vision "), 4)
        self.assertNotIn("--vision-pack", out_on)

        # --vision-pack uses external pack on rank 0 and enables vision across all 4 ranks
        out_pack = self.invoke("--vision-pack", "/tmp/vision_1214.ds41")
        self.assertIn("vision=on(pack=/tmp/vision_1214.ds41)", out_pack)
        self.assertEqual(out_pack.count(" --vision "), 4)
        self.assertEqual(out_pack.count("--vision-pack"), 1)
        self.assertEqual(out_pack.count(" --vision --vision-pack /tmp/vision_1214.ds41"), 1)

        # DS41_EXTRA_ARGS cannot bypass managed --vision / --no-vision / --vision-pack
        self.invoke(config="DS41_EXTRA_ARGS=(--vision)", reject="cannot override")
        self.invoke(config="DS41_EXTRA_ARGS=(--no-vision)", reject="cannot override")
        self.invoke(config="DS41_EXTRA_ARGS=(--vision-pack=/tmp/v.ds41)", reject="cannot override")

        # Reject duplicate, conflicting, or empty/--flag values on vision flags
        for bad_args, err_sub in (
            (["--vision", "--vision"], "duplicate --vision"),
            (["--no-vision", "--no-vision"], "duplicate --no-vision"),
            (["--vision", "--no-vision"], "cannot combine --vision and --no-vision"),
            (["--no-vision", "--vision"], "cannot combine --vision and --no-vision"),
            (["--no-vision", "--vision-pack", "/tmp/v.ds41"], "cannot combine --no-vision and --vision-pack"),
            (["--vision-pack", "/tmp/v.ds41", "--no-vision"], "cannot combine --no-vision and --vision-pack"),
            (["--vision-pack", ""], "--vision-pack requires"),
            (["--vision-pack="], "--vision-pack requires"),
            (["--vision-pack", "--glp"], "--vision-pack requires"),
            (["--vision-pack=--dry-run"], "--vision-pack requires"),
            (["--vision-pack", "a.ds41", "--vision-pack", "b.ds41"], "duplicate --vision-pack"),
            (["--vision-pack=a.ds41", "--vision-pack=b.ds41"], "duplicate --vision-pack"),
        ):
            with self.subTest(bad_args=bad_args):
                self.invoke(*bad_args, reject=err_sub)

        # Reject conflicting config/env/CLI combinations with DS41_VISION=0 + vision-pack, and invalid DS41_VISION_PACK
        self.invoke(config='DS41_VISION=0\nDS41_VISION_PACK="/tmp/v.ds41"\n', reject="cannot combine")
        self.invoke("--no-vision", config='DS41_VISION_PACK="/tmp/v.ds41"\n', reject="cannot combine")
        self.invoke("--vision-pack", "/tmp/v.ds41", config="DS41_VISION=0\n", reject="cannot combine")
        self.invoke("--vision-pack=/tmp/v.ds41", config="DS41_VISION=0\n", reject="cannot combine")
        self.invoke("--vision-pack", "/tmp/v.ds41", DS41_VISION="0", reject="cannot combine")
        self.invoke(config='DS41_VISION_PACK="--no-vision"\n', reject="DS41_VISION_PACK must be a valid file path")
        self.assertIn("env -u DS41_CUDA_LIB_DIR -u DS41_VISION_PACK", START.read_text())

    def test_vision_tp_doc_snippet(self):
        # docs/vision.md shows a cluster.conf line. The launcher must accept it and pass it to all four ranks.
        doc = (HERE.parent / "docs" / "vision.md").read_text(encoding="utf-8")
        lines = [line for line in doc.splitlines() if line.startswith("DS41_ENV")]
        self.assertEqual(lines, ["DS41_ENV=(DS41_VISION_TP=1)", "DS41_ENV=(DS41_VISION_DP=1)",
                                 "DS41_ENV=(DS41_VISION_VIT_MMA=0)",
                                 "DS41_ENV=(DS41_VISION_ASYNC=0)"])
        self.assertEqual(self.invoke(config=lines[0] + "\n").count("DS41_VISION_TP=1 "), 4)
        self.assertNotIn("DS41_VISION_TP=", self.invoke())
        for script, ranks in ((START, 4), (START3, 3)):
            for line, name, val in ((lines[1], "DS41_VISION_DP", "1"),
                                    (lines[2], "DS41_VISION_VIT_MMA", "0"),
                                    (lines[3], "DS41_VISION_ASYNC", "0"),
                                    ("DS41_ENV=(DS41_VISION_HOST_MIB=512)", "DS41_VISION_HOST_MIB", "512")):
                out = self.invoke(script=script, config=line + "\n")
                self.assertEqual(out.count(f"{name}={val} "), ranks)
                self.assertEqual(out.count(" --vision "), ranks)
                self.assertNotIn(f"{name}=", self.invoke(script=script))
        self.invoke(config="DS41_ENV+=(DS41_VISION_TP=1)\n", reject="expected DS41_NAME=value")

    def test_legacy_config_warnings(self):
        older, disabled = "points to an older ds41-fast binary", "overrides fast default(s)"
        self.invoke(config=EXAMPLE.read_text())
        self.assertNotIn(older, self.stderr)
        self.assertNotIn(disabled, self.stderr)
        for version, old in (("v0.9.0", True), ("v0.10.1", True), ("v0.11.0", True), ("v0.11.1", True),
                             ("v0110", True), ("v0.12.0", True), ("v0120", True), ("v0.13.0", True), ("v0130", True),
                             ("v0.13.1", True), ("v0131", True),
                             ("v0.14.0", True), ("v0140", True),
                             ("v0.15.0", True), ("v0150", True),
                             ("v0.16.0", True), ("v0160", True),
                             ("v0.17.0", True), ("v0170", True),
                             ("v0.18.0", True), ("v0180", True),
                             ("v0.19.0", True), ("v0190", True),
                             ("v0.20.0", True), ("v0200", True),
                             ("v0.20.1", True), ("v0201", True),
                             ("v0.20.2", True), ("v0202", True),
                             ("v0.20.3", True), ("v0203", True),
                             ("v0.20.4", True), ("v0204", True), ("v0.21.0", True), ("v0210", True), ("v0.22.0", True), ("v0220", True), ("v0.22.1", False), ("v0221", False)):
            with self.subTest(version=version):
                lib = f"libds41_fast-{version}-sm121a-cuda135.so"
                self.invoke(config=f"DS41_LIB=/opt/{lib}\n")
                self.assertEqual(f"{older} ({lib})" in self.stderr, old, self.stderr)
        for version, old in (("v0.9.0", True), ("v0190", True), ("v0.20.0", True), ("v0200", True), ("v0.20.2", True),
                             ("v0202", True), ("v0.20.3", True), ("v0203", True), ("v0.20.4", True), ("v0204", True),
                             ("v0.21.0", True), ("v0210", True), ("v0.22.0", True), ("v0220", True), ("v0.22.1", False), ("v0221", False)):
            with self.subTest(server=version):
                self.invoke(config=f"DS41_SERVE_BIN=/opt/ds41-serve-{version}\nDS41_LIB=/opt/libds41_fast-v0.22.1.so\n")
                self.assertEqual(f"{older} (ds41-serve-{version})" in self.stderr, old, self.stderr)
        for flag in ("DS41_PREFILL_SRTF", "DS41_C64_COPY_ONLY", "DS41_PREFIX_INFLIGHT_SHARE", "DS41_PREFIX_CLASS_MIN_M",
                     "DS41_PREFIX_MICRO_CONT", "DS41_CSA2_SHARED_BIGM", "DS41_DECODE_M32_FAST",
                     "DS41_PREFILL_INDEXER_Q8", "DS41_C1_OPT_TREE", "DS41_DSPARK_C8_ADAPT_BLK",
                     "DS41_DSPARK_C2_ADAPT_K7", "DS41_DSPARK_K7_PROTECT_MASK", "DS41_LMHEAD_G16",
                     "DS41_L2PF_W1_WQB_TAIL", "DS41_PREFILL_W1W3_PIPE", "DS41_LMHEAD_G16_MAX_M", "DS41_DECODE_M64_FAST",
                     "DS41_FORCE_PREFILL_FAST", "DS41_DSPARK_PREP_FAST", "DS41_PREFILL_W1W3_PIPE_SINGLE",
                     "DS41_DECODE_M192_FAST"):
            with self.subTest(flag=flag):
                self.invoke(config=f"DS41_ENV=({flag}=0)\n")
                self.assertIn(f"{disabled} ({flag}=0)", self.stderr)
        legacy = ("DS41_C64_K0_MIN_SLOTS=48 DS41_DECODE_MAX_M=96 DS41_PREFIX_CLASS_MIN_M=4096 "
                  "DS41_LMHEAD_G16_MAX_M=16")
        self.invoke(config=f"DS41_ENV=({legacy})\n")
        self.assertIn(f"{disabled} ({legacy})", self.stderr)
        for env in ("DS41_C64_K0_MIN_SLOTS=0 DS41_PREFIX_CLASS_MIN_M=7168 DS41_PREFIX_MICRO_CONT=1",
                    "DS41_CSA2_SHARED_BIGM=1",
                    "DS41_DECODE_M32_FAST=14 DS41_PREFILL_INDEXER_Q8=1",
                    "DS41_C1_OPT_TREE=1 DS41_DSPARK_C8_ADAPT_BLK=1 DS41_DSPARK_C2_ADAPT_K7=1 DS41_DSPARK_K7_PROTECT_MASK=1",
                    "DS41_C1_RDMA_STRIPE=0 DS41_LMHEAD_G16=1 DS41_LMHEAD_G16_MAX_M=64 DS41_L2PF_W1_WQB_TAIL=1",
                    "DS41_PREFILL_W1W3_PIPE=1 DS41_DECODE_M64_FAST=14 DS41_FORCE_PREFILL_FAST=15 DS41_DSPARK_PREP_FAST=1 DS41_DSPARK_HEAD_G16=0",
                    "DS41_PREFILL_W1W3_PIPE_SINGLE=1 DS41_DECODE_M192_FAST=94", "DS41_DECODE_M192_FAST=222"):
            with self.subTest(env=env):
                self.invoke(config=f"DS41_ENV=({env})\n")
                self.assertNotIn(disabled, self.stderr)

    def test_combined_vision_and_glp_dry_run(self):
        # Combined --vision + --glp + --glp-alpha
        out = self.invoke("--vision", "--glp", "~/vec.gguf", "--glp-alpha", "0.5")
        self.assertIn("v0.22.1 TP4", out)
        self.assertIn("glp=~/vec.gguf(alpha=0.5)", out)
        self.assertIn("vision=on(zero-copy)", out)
        self.assertEqual(out.count(" --vision --glp ~/vec.gguf --glp-alpha 0.5"), 4)
        self.assertNotIn("--vision-pack", out)

        # Combined --vision-pack + --glp + --glp-alpha
        out_vp = self.invoke(
            "--vision-pack", "~/models/vision 1214.ds41", "--glp", "~/vec.gguf", "--glp-alpha", "0.5"
        )
        self.assertIn("glp=~/vec.gguf(alpha=0.5)", out_vp)
        self.assertIn("vision=on(pack=~/models/vision 1214.ds41)", out_vp)
        self.assertEqual(out_vp.count(" --vision "), 4)
        self.assertEqual(out_vp.count(" --vision --vision-pack ~/models/vision 1214.ds41 --glp ~/vec.gguf --glp-alpha 0.5"), 1)
        self.assertEqual(out_vp.count(" --vision --glp ~/vec.gguf --glp-alpha 0.5"), 3)

        # Both cluster_start.sh --dry-run and cluster_stop.sh --dry-run must accept
        # the exact same combined config file with DS41_VISION, DS41_VISION_PACK, DS41_GLP_FILE, DS41_GLP_ALPHA.
        combined_cfg = (
            "DS41_VISION=1\n"
            'DS41_VISION_PACK="~/models/vision 1214.ds41"\n'
            'DS41_GLP_FILE="~/vec.gguf"\n'
            "DS41_GLP_ALPHA=0.5\n"
        )
        start_cfg_out = self.invoke(config=combined_cfg)
        self.assertIn("vision=on(pack=~/models/vision 1214.ds41)", start_cfg_out)
        self.assertIn("glp=~/vec.gguf(alpha=0.5)", start_cfg_out)
        self.assertEqual(start_cfg_out.count(" --vision "), 4)
        self.assertEqual(start_cfg_out.count("--vision-pack ~/models/vision 1214.ds41"), 1)
        self.assertEqual(start_cfg_out.count("--glp ~/vec.gguf --glp-alpha 0.5"), 4)

        stop_cfg_out = self.invoke(script=STOP, config=combined_cfg)
        self.assertEqual(stop_cfg_out.count("acquire "), 4)

    def test_examples_set_the_network_limit(self):
        # Up to v0.19.0 the built-in limit is 10 (4 ms), which a short pause of a peer exceeds.
        for example, nodes in ((EXAMPLE2, 2), (EXAMPLE3, 3), (EXAMPLE, 4)):
            out = self.invoke(config=example.read_text())
            self.assertEqual(out.count("DS41_ROCE_QP_TIMEOUT=14 "), nodes, example.name)

    def test_two_node_config_and_dry_run(self):
        for config in ("DS41_HOSTS=(spark-01 spark-02)\n", EXAMPLE2.read_text()):
            out = self.invoke("--port", "8200", config=config)
            self.assertIn(f"{VERSION} TP2", out)
            self.assertIn("2-node TP2", out)
            self.assertNotIn("TP4", out)
            self.assertNotIn("rank2", out)
            self.assertIn("ranks 1..1 bind no HTTP port", out)
            self.assertIn("across 2 ranks", out)
            self.assertIn("rank<r>.experts.bin (DS41EXPB)", out)
            self.assertEqual(out.count("--bind"), 1)
            self.assertIn("--bind 127.0.0.1:8200", out)
            self.assertEqual(out.count("--worker"), 1)
            for text in ("--world-size 2 ", "DS41_WORLD_SIZE=2 ", "DS41_MAX_SLOTS=16 ",
                         "DS41_KV_TOKENS=4194304 ", "DS41_MAX_MODEL_LEN=1048576 ",
                         "DS41_ENGRAM_CACHE_MIB=384 ", "DS41_ENGRAM_SAFETY_FLOOR_MIB=3072 ",
                         "DS41_TP2_AVG_CAP=auto ", "DS41_TP2_CUDA_GRAPH=1 ",
                         "DS41_PREFIX_MICRO_CONT=1 ", "DS41_Z2B_MXFP8=0 ",
                         "MALLOC_ARENA_MAX=2 ", "MALLOC_MMAP_THRESHOLD_=131072 ",
                         "DS41_PACK_DIR=~/models/ds41-pack-tp2 "):
                self.assertEqual(out.count(text), 2, text)
            self.assertNotIn("DS41_ENABLE_TP3", out)

        # Quad-rail 400G verbs (4 devices) is accepted on TP=2; 1 or 3 devices are rejected.
        quad = "rocep1s0f0:3,roceP2p1s0f0:3,rocep1s0f1:3,roceP2p1s0f1:3"
        out_q = self.invoke("--world-size", "2", DS41_VERBS=quad)
        self.assertEqual(out_q.count(f"--verbs {quad} "), 2)
        for bad_verbs in ("rocep1s0f0:3", "a:3,b:3,c:3"):
            self.invoke("--world-size=2", DS41_VERBS=bad_verbs, reject="two (200G dual-rail) or four (400G quad-rail)")

        # TP=3 / TP=4-only settings must be rejected cleanly on TP=2.
        self.invoke("--world-size=2", DS41_TP3_SWITCHED="1", reject="needs three nodes")
        self.invoke("--world-size=2", config="DS41_ENV=(DS41_TRANSPORT=sparknet)\n", reject="4-node ring transport")

        # cluster_stop.sh supports 2 nodes via --world-size=2 and cluster2.conf.example.
        for args, cfg in ((["--world-size=2"], ""), ([], EXAMPLE2.read_text())):
            out_stop = self.invoke(*args, script=STOP, config=cfg)
            self.assertEqual(out_stop.count("acquire "), 2)
            self.assertNotIn("rank2", out_stop)

        # Live launch with RFC 5737 placeholders in cluster2.conf.example fails closed before SSH.
        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        res = subprocess.run(["bash", START, "--config", EXAMPLE2], env={**env, "DS41_SSH": "false"},
                             capture_output=True, text=True, timeout=15)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("RFC 5737", res.stderr)

    def test_normal_stop_waits_for_rank_zero_but_rollback_does_not(self):
        # The fake leader models a final flush. On rollback it needs the
        # worker to enter stop concurrently, like a partially started cluster.
        fake = r"""
cat >/dev/null
if [[ $2 == *" snapshot "* ]]; then
    [[ $MODE != probe_failed || $1 != node1 ]] || exit 255
    echo "- -"
    exit 0
fi
if [[ $1 == node0 ]]; then
    if [[ $MODE == rollback ]]; then
        for i in {1..200}; do
            [[ -f worker ]] && exit 0
            sleep 0.01
        done
        exit 1
    fi
    sleep 0.2
    touch flushed
    [[ $MODE != unreachable ]] || exit 255
else
    touch worker
    [[ $MODE == rollback || -f flushed ]] || exit 1
fi
"""
        for mode in ("stop", "rollback", "unreachable", "probe_failed"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                (Path(work) / "fake-ssh").write_text(fake)
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
                env.update(DS41_SSH="bash fake-ssh", DS41_HOSTS="node0 node1", MODE=mode)
                args = ["--gen", "test"] if mode == "rollback" else []
                run = subprocess.run(["bash", STOP, *args], cwd=work, env=env, capture_output=True,
                                     text=True, timeout=15)
                self.assertEqual(run.returncode, int(mode in ("unreachable", "probe_failed")), run.stderr)
                self.assertEqual((Path(work) / "worker").exists(), mode != "probe_failed")
                if mode == "probe_failed":
                    self.assertIn("rank 1 (node1): unreachable", run.stderr)
                    self.assertTrue((Path(work) / "flushed").exists())
                if mode == "unreachable":
                    self.assertIn("unreachable (ssh exit 255)", run.stderr)
                    self.assertNotIn("rank 1 (node1): stop FAILED", run.stderr)

    def test_stalled_leader_does_not_block_worker_cleanup(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            # Shorten only the local transport budget, not the simulated stall.
            shutil.copy(COMMON, root)
            script = STOP.read_text().replace("30 + 2 * DS41_STOP_TIMEOUT", "2")
            (root / STOP.name).write_text(script)
            (root / "fake-ssh").write_text(r"""
cat >/dev/null
if [[ $2 == *" snapshot "* ]]; then echo "- -"; exit 0; fi
if [[ $1 == node0 ]]; then
    trap '' TERM
    exec sleep 30
fi
touch "$1"
""")
            env = dict(os.environ, DS41_HOSTS="node0 node1 node2", DS41_SSH="bash fake-ssh")
            run = subprocess.run(["bash", STOP.name], cwd=root, env=env, capture_output=True,
                                 text=True, timeout=10)
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn("SSH deadline exceeded on node0", run.stdout)
            self.assertIn("rank 0 (node0): stop FAILED", run.stderr)
            for worker in ("node1", "node2"):
                self.assertTrue((root / worker).exists(), run.stderr)

    def test_normal_stop_preserves_replacement_generation(self):
        # Run the actual remote script against stale PID files. An unguarded
        # pass would unlink them, even though it cannot signal a live process.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            for name in ("stat", "flock"):
                (root / name).write_text(STUBS[name])
                (root / name).chmod(0o755)
            (root / "fake-ssh").write_text(r"""
if [[ $1 == node0 && $2 != *" snapshot "* ]]; then
    for f in rank1.pid rank1-watchdog.pid rank2.pid; do
        printf '99999999 42 replacement\nmock\n' >"$f"
    done
fi
exec bash -c "$2"
""")
            for name in ("rank1.pid", "rank1-watchdog.pid", "rank2-watchdog.pid"):
                (root / name).write_text("99999999 42 original\nmock\n")
            env = dict(os.environ, DS41_HOSTS="node0 node1 node2", DS41_SSH="bash fake-ssh",
                       DS41_RUN_DIR=str(root), PATH=f"{root}:{os.environ['PATH']}")
            run = subprocess.run(["bash", STOP], cwd=root, env=env, capture_output=True,
                                 text=True, timeout=10)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            for name in ("rank1.pid", "rank1-watchdog.pid", "rank2.pid"):
                self.assertEqual((root / name).read_text(), "99999999 42 replacement\nmock\n")
            self.assertFalse((root / "rank2-watchdog.pid").exists())

    def test_stop_generation_must_have_a_value(self):
        for args in (("--gen", ""), ("--gen=",), ("--gen=chosen", "--gen", "another")):
            self.invoke(*args, script=STOP, reject="--gen")
        for args in (("--gen", "one:2"), ("--gen=one:2",)):
            self.assertEqual(self.invoke(*args, script=STOP).count("matching gen=one:2"), 4)
        self.assertNotIn("matching gen=", self.invoke(script=STOP))

    def test_single_node_config_and_dry_run(self):
        for config in ("DS41_HOSTS=(localhost)\n", EXAMPLE1.read_text()):
            out = self.invoke("--port", "8201", config=config)
            self.assertIn(f"{VERSION} TP1", out)
            self.assertIn("1-node TP1", out)
            self.assertNotIn("2-node TP2", out)
            self.assertNotIn("rank1", out)
            self.assertIn("single-node local", out)
            self.assertIn("no RDMA peers/verbs", out)
            self.assertIn("across 1 ranks", out)
            self.assertIn("rank<r>.experts.bin (DS41EXPB)", out)
            self.assertEqual(out.count("--bind"), 1)
            self.assertIn("--bind 127.0.0.1:8201", out)
            self.assertEqual(out.count("--worker"), 0)
            self.assertNotIn("--peers", out)
            self.assertNotIn("--verbs", out)
            for text in ("--world-size 1 ", "DS41_WORLD_SIZE=1 ", "DS41_MAX_SLOTS=16 ",
                         "DS41_KV_TOKENS=4194304 ", "DS41_MAX_MODEL_LEN=1048576 ",
                         "DS41_ENGRAM_CACHE_MIB=384 ", "DS41_ENGRAM_SAFETY_FLOOR_MIB=3072 ",
                         "DS41_TP2_AVG_CAP=auto ", "DS41_TP2_CUDA_GRAPH=1 ",
                         "DS41_PREFIX_MICRO_CONT=1 ", "DS41_Z2B_MXFP8=0 ",
                         "MALLOC_ARENA_MAX=2 ", "MALLOC_MMAP_THRESHOLD_=131072 ",
                         "DS41_PACK_DIR=~/models/ds41-pack-tp1 "):
                self.assertEqual(out.count(text), 1, text)

        # TP=3 / TP=4-only settings must still be rejected cleanly on TP=1.
        self.invoke("--world-size=1", DS41_TP3_SWITCHED="1", reject="needs three nodes")
        self.invoke("--world-size=1", config="DS41_ENV=(DS41_TRANSPORT=sparknet)\n", reject="4-node ring transport")

        # cluster_stop.sh supports 1 node via --world-size=1 and cluster1.conf.example.
        for args, cfg in ((["--world-size=1"], ""), ([], EXAMPLE1.read_text())):
            out_stop = self.invoke(*args, script=STOP, config=cfg)
            self.assertEqual(out_stop.count("acquire "), 1)
            self.assertNotIn("rank1", out_stop)

    @unittest.skipUnless(os.access("/dev/shm", os.W_OK), "needs the RAM disk of Linux")
    def test_stop_with_full_drive(self):
        for room in ("/dev/shm", "/tmp"):  # the only place that still takes a file
            with self.subTest(room=room), tempfile.TemporaryDirectory(dir=room) as work:
                full = Path(work) / "mktemp"
                full.write_text(f'#!/bin/sh\ncase "$*" in *{room}/ds41-*) exec /usr/bin/mktemp "$@" ;; esac\n'
                                'echo "No space left on device" >&2; exit 1\n')
                full.chmod(0o755)
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_") and k != "TMPDIR"}
                env.update(PATH=f"{work}:{env['PATH']}", DS41_RUN_DIR=f"{work}/none")
                out = subprocess.run(["bash", str(STOP), "--world-size=1"], env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn("not running", out.stdout)

    def test_expert_pool_size_setting(self):
        for world in ("1", "2"):
            args = ("--world-size", world)
            for value in ("auto", "1", "267", "384"):
                out = self.invoke(*args, config=f"DS41_ENV=(DS41_TP2_AVG_CAP={value})\n")
                self.assertEqual(out.count(f"DS41_TP2_AVG_CAP={value} "), int(world))
                self.assertEqual(out.count("DS41_TP2_AVG_CAP="), int(world))
            self.assertEqual(self.invoke(*args).count("DS41_TP2_AVG_CAP=auto "), int(world))
            for bad in ("0", "385", "Auto", "-1", ""):
                self.invoke(*args, config=f"DS41_ENV=(DS41_TP2_AVG_CAP={bad})\n", reject="must be auto or 1..384")

    def test_single_node_local_preflight_without_ssh(self):
        with tempfile.TemporaryDirectory() as work:
            pack = Path(work)
            (pack / "rank0.ds41").write_bytes(b"pack")
            (pack / "rank0.experts.bin").write_bytes(b"DS41EXPB" + bytes(248))
            for layer in (1, 14):
                (pack / f"engram_L{layer}_rank0.bin").write_bytes(b"eng")
            (pack / "engram_hash_meta_1214.bin").write_bytes(b"meta")
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(
                DS41_SSH="false",  # a call would fail: localhost must not go through SSH
                DS41_HOSTS="localhost",
                DS41_PACK_DIR=".",
                DS41_PREBOOT_COMPACT="0",
                DS41_SERVE_BIN="/bin/bash",
                DS41_LIB="/bin/bash",
            )
            res_ok = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_ok.returncode, 0)
            self.assertIn("pre-flight on 1 nodes", res_ok.stdout)
            self.assertIn("missing pack manifest", res_ok.stderr)

            (pack / "rank0.experts.bin").write_bytes(b"BADMAGIC" + bytes(248))
            res_bad = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("invalid TP1 expert offload magic", res_bad.stderr)

    def test_single_node_uses_ssh_unless_the_host_is_this_machine(self):
        self_name = subprocess.run(["hostname", "-s"], capture_output=True, text=True, check=True).stdout.strip()
        hosts = {"localhost": False, "127.0.0.1": False, self_name: False,
                 "node0": True, "user@localhost": True, "10.0.0.1": True}
        for host, over_ssh in hosts.items():
            with self.subTest(host=host), tempfile.TemporaryDirectory() as work:
                calls = Path(work) / "calls"
                # Records the target, then runs the script here, like a real node would.
                (Path(work) / "fake-ssh").write_text('printf "%s\\n" "$1" >>calls\nexec bash -c "$2"\n')
                env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
                env.update(DS41_SSH="bash fake-ssh", DS41_HOSTS=host, DS41_RUN_DIR=str(Path(work) / "run"),
                           DS41_PACK_DIR=work, DS41_SERVE_BIN="/bin/bash", DS41_LIB="/bin/bash")
                for script, text in ((START, "missing TP1 pack"), (STOP, "rank 0 not running")):
                    calls.unlink(missing_ok=True)
                    result = subprocess.run(["bash", script], cwd=work, env=env, capture_output=True, text=True, timeout=30)
                    self.assertIn(text, result.stdout + result.stderr)
                    self.assertEqual(calls.read_text().split() if calls.exists() else [], [host] if over_ssh else [])
                out = self.invoke(DS41_HOSTS=host)
                self.assertIn("single-node over SSH" if over_ssh else "single-node local, no SSH", out)

    def test_two_node_preflight_experts_bin_and_engram(self):
        with tempfile.TemporaryDirectory() as work:
            pack = Path(work)
            (pack / "fake-ssh").write_text('exec bash -c "$2"\n')
            for rank in range(2):
                (pack / f"rank{rank}.ds41").write_bytes(b"pack")
                (pack / f"rank{rank}.experts.bin").write_bytes(b"DS41EXPB" + bytes(248))
                for layer in (1, 14):
                    (pack / f"engram_L{layer}_rank{rank}.bin").write_bytes(b"eng")
            (pack / "engram_hash_meta_1214.bin").write_bytes(b"meta")
            env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
            env.update(
                DS41_SSH="bash fake-ssh",
                DS41_HOSTS="node0 node1",
                DS41_PEERS="10.0.0.1:29610,10.0.0.2:29610",
                DS41_PACK_DIR=".",
                DS41_PREBOOT_COMPACT="0",
                DS41_SERVE_BIN="/bin/bash",
                DS41_LIB="/bin/bash",
            )
            # 1. Valid DS41EXPB + Engram passes straight through to missing pack manifest.
            res_ok = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_ok.returncode, 0)
            self.assertIn("pre-flight on 2 nodes", res_ok.stdout)
            self.assertEqual(res_ok.stderr.count("missing pack manifest"), 2, res_ok.stderr)

            # 2. Corrupt experts.bin magic on rank 1 fails closed.
            (pack / "rank1.experts.bin").write_bytes(b"DS41EXP1" + bytes(248))
            res_magic = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_magic.returncode, 0)
            self.assertEqual(res_magic.stderr.count("invalid TP2 expert offload magic"), 1, res_magic.stderr)

            # 3. Empty experts.bin on rank 0 fails closed.
            (pack / "rank1.experts.bin").write_bytes(b"DS41EXPB" + bytes(248))
            (pack / "rank0.experts.bin").write_bytes(b"")
            res_empty = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_empty.returncode, 0)
            self.assertEqual(res_empty.stderr.count("missing or empty TP2 expert offload file"), 1, res_empty.stderr)

            # 4. Missing experts.bin on rank 0 fails closed.
            (pack / "rank0.experts.bin").unlink()
            res_miss = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_miss.returncode, 0)
            self.assertEqual(res_miss.stderr.count("missing or empty TP2 expert offload file"), 1, res_miss.stderr)

            # 5. Missing Engram L14 table on rank 1 fails closed once experts.bin is restored.
            (pack / "rank0.experts.bin").write_bytes(b"DS41EXPB" + bytes(248))
            (pack / "engram_L14_rank1.bin").unlink()
            res_eng = subprocess.run(["bash", START], cwd=work, env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(res_eng.returncode, 0)
            self.assertEqual(res_eng.stderr.count("missing or empty Engram table"), 1, res_eng.stderr)


if __name__ == "__main__":
    unittest.main()
