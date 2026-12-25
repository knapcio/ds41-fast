"""Offline checks of the memory warning in fleet-doctor.py. All system files are faked."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


DOCTOR = Path(__file__).resolve().parent / "fleet-doctor.py"
SPARK_KB = 127600812  # MemTotal of a DGX Spark with kernel 6.17.0-1032-nvidia
DEFAULT_ON = "CONFIG_KEXEC_HANDOVER=y\nCONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT=y\n"
DEFAULT_OFF = "CONFIG_KEXEC_HANDOVER=y\n# CONFIG_KEXEC_HANDOVER_ENABLE_DEFAULT is not set\n"


class KernelReserveTest(unittest.TestCase):
    def doctor(self, release, total_kb=SPARK_KB, cmdline="ro quiet", config=None, args=()):
        """Runs the doctor on faked files. Returns its exit code, its overall result and the check of this file."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if total_kb is not None:
                (root / "meminfo").write_text(f"MemTotal:       {total_kb} kB\nMemAvailable:   100000000 kB\n")
            (root / "osrelease").write_text(release + "\n")
            (root / "cmdline").write_text(cmdline + "\n")
            if config is not None:
                (root / f"config-{release}").write_text(config)
            res = subprocess.run(
                [sys.executable, "-B", DOCTOR, "--json", "--world-size", "1", "--meminfo", root / "meminfo",
                 "--osrelease", root / "osrelease", "--cmdline", root / "cmdline", "--boot-dir", root,
                 "--watermark-boost-path", root / "none", "--sys-net", root / "none", "--sys-ib", root / "none", *args],
                capture_output=True, text=True, timeout=15)
            self.assertEqual(res.stderr, "")
            report = json.loads(res.stdout)
            check, = [c for c in report["checks"] if c["name"] == "kernel_reserve"]
            return res.returncode, report["overall"], check

    def test_no_warning(self):
        for name, kwargs in {
            "verified stack": {"release": "6.17.0-1032-nvidia", "config": "CONFIG_KEXEC_HANDOVER=y\n"},
            "verified stack, config not readable": {"release": "6.17.0-1032-nvidia"},
            "older kernel with 2 GiB less": {"release": "6.11.0-1016-nvidia", "total_kb": 125522228},
            "7.0 that leaves it off": {"release": "7.0.0-1027-nvidia", "config": DEFAULT_OFF},
            "7.0 with kho=off": {"release": "7.0.0-1019-nvidia", "config": DEFAULT_ON, "cmdline": "ro kho=off quiet"},
            "7.0 with kho=0, config not readable": {"release": "7.0.0-1019-nvidia", "cmdline": "kho=0"},
            "the last value counts": {"release": "7.0.0-1019-nvidia", "cmdline": "kho=on ro kho=off"},
        }.items():
            with self.subTest(name):
                rc, overall, check = self.doctor(**kwargs)
                self.assertEqual((rc, overall, check["status"]), (0, "pass", "pass"), check)

    def test_warns_but_never_stops(self):
        kho, low = "Kexec HandOver", "usually has about 124610 MiB"
        for name, kwargs, wanted, unwanted in (
            ("7.0 that turns it on", {"release": "7.0.0-1019-nvidia", "config": DEFAULT_ON}, [kho, "is on"], [low]),
            ("7.x, config not readable", {"release": "7.1.0-1001-nvidia"}, [kho, "may be on"], [low]),
            ("turned on by hand", {"release": "6.17.0-1032-nvidia", "cmdline": "kho=on"}, [kho, "is on"], [low]),
            ("other option names", {"release": "7.0.0-1019-nvidia", "cmdline": "nokho=off kho_scratch=0"}, [kho], [low]),
            ("much less memory", {"release": "6.17.0-1032-nvidia", "total_kb": 117976248}, [low], [kho]),
            ("both", {"release": "7.0.0-1019-nvidia", "config": DEFAULT_ON, "total_kb": 117976248}, [low, kho], []),
        ):
            with self.subTest(name):
                rc, overall, check = self.doctor(**kwargs)
                self.assertEqual((rc, overall, check["status"]), (0, "warn", "warn"), check)
                for text in wanted:
                    self.assertIn(text, check["detail"])
                for text in unwanted + ["sudo"]:
                    self.assertNotIn(text, check["detail"])

    def test_limit(self):
        for mib, status in ((119999, "warn"), (120000, "pass")):
            self.assertEqual(self.doctor("6.17.0-1032-nvidia", total_kb=mib * 1024)[2]["status"], status)

    def test_strict_and_other_systems(self):
        self.assertEqual(self.doctor("7.0.0-1019-nvidia", args=["--strict"])[0], 2)  # only when asked for
        rc, _, check = self.doctor("6.17.0-1032-nvidia", total_kb=None)  # no /proc, for example macOS
        self.assertEqual((rc, check["status"]), (0, "skip"))


if __name__ == "__main__":
    unittest.main()
