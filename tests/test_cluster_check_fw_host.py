#!/usr/bin/env python3
"""Offline host unit tests for `scripts/check_fw.py` and `scripts/cluster_start.sh --check-fw`."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent
CHECK_FW_PATH = ROOT / "scripts" / "check_fw.py"
CLUSTER_START = ROOT / "scripts" / "cluster_start.sh"


def _load_check_fw():
    spec = importlib.util.spec_from_file_location("check_fw", CHECK_FW_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CFW = _load_check_fw()

BIN_SHA_A = "a" * 64
BIN_SHA_B = "b" * 64
LIB_SHA_A = "c" * 64
LIB_SHA_B = "d" * 64
CLT_SHA_A = "e" * 64
CLT_SHA_B = "f" * 64


def make_probe_text(
    driver: str = "580.95.05",
    cuda_driver: str = "13.0",
    cuda_toolkit: str = "13.5",
    cublaslt_name: str = "none",
    cublaslt_sha: str = "none",
    kernel: str = "6.17.0-1032-nvidia",
    os_name: str = "Ubuntu 24.04.3 LTS",
    bin_sha: str = BIN_SHA_A,
    lib_sha: str = LIB_SHA_A,
    ib_lines: tuple[str, ...] = (
        "rocep1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
        "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    ),
) -> str:
    lines = [
        f"DRIVER={driver}",
        f"CUDA_DRIVER={cuda_driver}",
        f"CUDA_TOOLKIT={cuda_toolkit}",
        f"CUBLASLT_NAME={cublaslt_name}",
        f"CUBLASLT_SHA={cublaslt_sha}",
        f"KERNEL={kernel}",
        f"OS={os_name}",
        f"BIN_SHA={bin_sha}",
        f"LIB_SHA={lib_sha}",
    ]
    for ib in ib_lines:
        lines.append(f"IB_DEV={ib}")
    return "\n".join(lines) + "\n"


def make_4node_reports(per_rank_overrides=None):
    overrides = per_rank_overrides or {}
    reports = []
    for r in range(4):
        ov = dict(overrides.get(r, {}))
        rc = ov.pop("rc", 0)
        text = ov.pop("raw_text", None)
        if text is None:
            text = make_probe_text(**ov)
        reports.append(CFW.parse_node_probe(text, rank=r, host=f"node-{r}", rc=rc))
    return reports


class CheckFwParserAndParityTests(unittest.TestCase):
    VERBS = ("rocep1s0f0", "roceP2p1s0f0")

    def test_exact_match_4_nodes(self):
        reports = make_4node_reports()
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertTrue(res.ok, f"expected OK, got errors={res.errors}")
        self.assertEqual(res.errors, [])
        self.assertEqual(res.warnings, [])
        rendered = CFW.format_report(reports, res, expected_verbs=self.VERBS)
        self.assertIn("check-fw OK: all 4 node(s) match", rendered)

    def test_single_node_all_connectx7_ports_down_passes(self):
        # Single Spark without QSFP cables must pass when no --verbs are specified.
        text = make_probe_text(
            ib_lines=(
                "rocep1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
                "roceP2p1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
                "rocep1s0f1|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
                "roceP2p1s0f1|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
            )
        )
        rep = CFW.parse_node_probe(text, rank=0, host="solo-0")
        res = CFW.evaluate_cluster_parity([rep], expected_verbs=(), world_size=1)
        self.assertTrue(res.ok, f"expected 1-node uncabled PASS, got errors={res.errors}")
        self.assertEqual(res.errors, [])

    def test_driver_mismatch_fails(self):
        reports = make_4node_reports({2: {"driver": "580.82.07"}})
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("NVIDIA driver mismatch" in e and "rank 2" in e for e in res.errors), res.errors)

    def test_broken_nvidia_smi_on_all_nodes_fails(self):
        err_msg = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
        reports = make_4node_reports({r: {"driver": err_msg, "cuda_driver": "none"} for r in range(4)})
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertEqual(len([e for e in res.errors if "NVIDIA driver not detected or invalid" in e]), 4, res.errors)

    def test_cuda_driver_and_toolkit_separated_and_normalized(self):
        # 13.0 vs 13.0.2 and 13.5 vs 13.5.79 normalize to major.minor and pass.
        reports = make_4node_reports({
            0: {"cuda_driver": "13.0", "cuda_toolkit": "13.0"},
            1: {"cuda_driver": "13.0.2", "cuda_toolkit": "13.0.2"},
            2: {"cuda_driver": "13.0", "cuda_toolkit": "13.0.2"},
            3: {"cuda_driver": "13.0.2", "cuda_toolkit": "13.0"},
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertTrue(res.ok, f"expected normalized CUDA match, got errors={res.errors}")
        self.assertEqual(res.warnings, [])

        # Toolkit present only on rank 0 while driver CUDA matches on all 4 ranks: warns, does not falsely fail.
        reports_rt = make_4node_reports({
            0: {"cuda_driver": "13.0", "cuda_toolkit": "13.5.79"},
            1: {"cuda_driver": "13.0", "cuda_toolkit": "none"},
            2: {"cuda_driver": "13.0", "cuda_toolkit": "none"},
            3: {"cuda_driver": "13.0", "cuda_toolkit": "none"},
        })
        res_rt = CFW.evaluate_cluster_parity(reports_rt, expected_verbs=self.VERBS, world_size=4)
        self.assertTrue(res_rt.ok, f"expected OK with toolkit warning, got errors={res_rt.errors}")
        self.assertTrue(any("CUDA toolkit not detected" in w for w in res_rt.warnings), res_rt.warnings)

        # Driver CUDA mismatch fails.
        reports_drv_bad = make_4node_reports({2: {"cuda_driver": "13.1"}})
        res_drv_bad = CFW.evaluate_cluster_parity(reports_drv_bad, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res_drv_bad.ok)
        self.assertTrue(
            any("CUDA driver version mismatch" in e and "rank 2" in e for e in res_drv_bad.errors),
            res_drv_bad.errors,
        )

        # Toolkit CUDA mismatch fails.
        reports_tk_bad = make_4node_reports({1: {"cuda_toolkit": "13.0.2"}})
        res_tk_bad = CFW.evaluate_cluster_parity(reports_tk_bad, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res_tk_bad.ok)
        self.assertTrue(
            any("CUDA toolkit version mismatch" in e and "rank 1" in e for e in res_tk_bad.errors),
            res_tk_bad.errors,
        )

    def test_cublaslt_match_mismatch_and_missing(self):
        # Exact match passes.
        ok_reports = make_4node_reports({
            r: {"cublaslt_name": "libcublasLt.so.13.11.0.59", "cublaslt_sha": CLT_SHA_A}
            for r in range(4)
        })
        res_ok = CFW.evaluate_cluster_parity(
            ok_reports, expected_verbs=self.VERBS, world_size=4, require_cublaslt=True
        )
        self.assertTrue(res_ok.ok, res_ok.errors)

        # SHA-256 mismatch fails.
        bad_sha = make_4node_reports({
            r: {
                "cublaslt_name": "libcublasLt.so.13.11.0.59" if r != 2 else "libcublasLt.so.13.1.1.3",
                "cublaslt_sha": CLT_SHA_A if r != 2 else CLT_SHA_B,
            }
            for r in range(4)
        })
        res_sha = CFW.evaluate_cluster_parity(
            bad_sha, expected_verbs=self.VERBS, world_size=4, require_cublaslt=True
        )
        self.assertFalse(res_sha.ok)
        self.assertTrue(any("libcublasLt SHA-256 mismatch" in e and "rank 2" in e for e in res_sha.errors), res_sha.errors)

        # Soname mismatch fails even if SHA matched.
        bad_name = make_4node_reports({
            r: {
                "cublaslt_name": "libcublasLt.so.13.11.0.59" if r != 1 else "libcublasLt.so.13.1.1.3",
                "cublaslt_sha": CLT_SHA_A,
            }
            for r in range(4)
        })
        res_name = CFW.evaluate_cluster_parity(
            bad_name, expected_verbs=self.VERBS, world_size=4, require_cublaslt=True
        )
        self.assertFalse(res_name.ok)
        self.assertTrue(any("libcublasLt soname mismatch" in e for e in res_name.errors), res_name.errors)

        # Required but missing fails.
        missing_reports = make_4node_reports({
            r: {"cublaslt_name": "missing", "cublaslt_sha": "missing"}
            for r in range(4)
        })
        res_missing = CFW.evaluate_cluster_parity(
            missing_reports, expected_verbs=self.VERBS, world_size=4, require_cublaslt=True
        )
        self.assertFalse(res_missing.ok)
        self.assertTrue(any("libcublasLt missing" in e for e in res_missing.errors), res_missing.errors)

    def test_connectx7_firmware_mismatch_fails(self):
        reports = make_4node_reports({
            3: {
                "ib_lines": (
                    "rocep1s0f0|28.43.1014|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("RDMA firmware mismatch" in e and "rocep1s0f0" in e for e in res.errors), res.errors)

    def test_connectx7_unknown_fw_and_board_id_do_not_silently_match(self):
        # All 4 nodes reporting unknown fw_ver on active checked HCA must fail.
        reports_fw = make_4node_reports({
            r: {
                "ib_lines": (
                    "rocep1s0f0|unknown|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
            for r in range(4)
        })
        res_fw = CFW.evaluate_cluster_parity(reports_fw, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res_fw.ok)
        self.assertTrue(any("unknown firmware version" in e and "rocep1s0f0" in e for e in res_fw.errors), res_fw.errors)

        # All 4 nodes reporting unknown board_id on active checked HCA must warn (not silently match).
        reports_bid = make_4node_reports({
            r: {
                "ib_lines": (
                    "rocep1s0f0|28.44.1036|unknown|1|ACTIVE|200 Gb/sec (4X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
            for r in range(4)
        })
        res_bid = CFW.evaluate_cluster_parity(reports_bid, expected_verbs=self.VERBS, world_size=4)
        self.assertTrue(res_bid.ok, res_bid.errors)
        self.assertTrue(any("unknown board_id" in w and "rocep1s0f0" in w for w in res_bid.warnings), res_bid.warnings)

    def test_connectx7_board_id_mismatch_fails(self):
        reports = make_4node_reports({
            1: {
                "ib_lines": (
                    "rocep1s0f0|28.44.1036|MT_0000000999|1|ACTIVE|200 Gb/sec (4X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("RDMA board_id mismatch" in e for e in res.errors), res.errors)

    def test_connectx7_port_down_fails(self):
        reports = make_4node_reports({
            2: {
                "ib_lines": (
                    "rocep1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("no PORT_ACTIVE link" in e and "PORT_DOWN" in e for e in res.errors), res.errors)

    def test_connectx7_link_rate_mismatch_fails(self):
        reports = make_4node_reports({
            1: {
                "ib_lines": (
                    "rocep1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|100 Gb/sec (2X NDR)",
                    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("RDMA link rate mismatch" in e for e in res.errors), res.errors)

    def test_missing_rdma_device_fails(self):
        reports = make_4node_reports({
            3: {
                "ib_lines": (
                    "rocep1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
                )
            }
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("roceP2p1s0f0" in e and "not found" in e for e in res.errors), res.errors)

    def test_binary_and_lib_sha_mismatch_fail(self):
        reports_bin = make_4node_reports({1: {"bin_sha": BIN_SHA_B}})
        res_bin = CFW.evaluate_cluster_parity(reports_bin, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res_bin.ok)
        self.assertTrue(any("ds41-serve SHA-256 mismatch" in e for e in res_bin.errors), res_bin.errors)

        reports_lib = make_4node_reports({3: {"lib_sha": LIB_SHA_B}})
        res_lib = CFW.evaluate_cluster_parity(reports_lib, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res_lib.ok)
        self.assertTrue(any("libds41_fast.so SHA-256 mismatch" in e for e in res_lib.errors), res_lib.errors)

    def test_kernel_and_os_mismatch_warns_only(self):
        reports = make_4node_reports({
            2: {"kernel": "6.17.0-1035-nvidia", "os_name": "Ubuntu 24.04.4 LTS"}
        })
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertTrue(res.ok, f"kernel/OS mismatch should warn only, got errors={res.errors}")
        self.assertEqual(len(res.warnings), 2)
        self.assertTrue(any("kernel version differs" in w for w in res.warnings))
        self.assertTrue(any("OS differs" in w for w in res.warnings))

    def test_unreachable_node_fails(self):
        reports = make_4node_reports({2: {"rc": 255, "raw_text": ""}})
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=4)
        self.assertFalse(res.ok)
        self.assertTrue(any("unreachable" in e and "rank 2" in e for e in res.errors), res.errors)

    def test_ibv_devinfo_verbose_fallback_parser(self):
        self.assertIn("ibv_devinfo -v", CFW.PROBE_SCRIPT)
        ibv_text = """
DRIVER=580.95.05
CUDA_DRIVER=13.0
CUDA_TOOLKIT=13.5
KERNEL=6.17.0-1032-nvidia
OS=Ubuntu 24.04.3 LTS
BIN_SHA={bin_sha}
LIB_SHA={lib_sha}
IBV_DEVINFO_BEGIN
hca_id:	rocep1s0f0
	fw_ver:				28.44.1036
	board_id:			MT_0000000834
		port:	1
			state:			PORT_ACTIVE (4)
			active_width:		4X (2)
			active_speed:		50.0 Gbps (NDR)
hca_id:	roceP2p1s0f0
	fw_ver:				28.44.1036
	board_id:			MT_0000000834
		port:	1
			state:			PORT_ACTIVE (4)
			active_width:		4X (2)
			active_speed:		50.0 Gbps (NDR)
IBV_DEVINFO_END
""".format(bin_sha=BIN_SHA_A, lib_sha=LIB_SHA_A)
        reports = [CFW.parse_node_probe(ibv_text, rank=r, host=f"node-{r}") for r in range(2)]
        res = CFW.evaluate_cluster_parity(reports, expected_verbs=self.VERBS, world_size=2)
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(len(reports[0].ib_ports), 2)
        self.assertTrue(all(p.is_active for p in reports[0].ib_ports))
        self.assertEqual(reports[0].ib_ports[0].fw_ver, "28.44.1036")
        self.assertEqual(reports[0].ib_ports[0].board_id, "MT_0000000834")
        self.assertIn("50.0 Gbps (NDR)", reports[0].ib_ports[0].rate)
        self.assertIn("4X (2)", reports[0].ib_ports[0].rate)

    def test_verbs_device_and_ring4_expansion(self):
        self.assertEqual(
            CFW.parse_verbs_devices("rocep1s0f0:3, roceP2p1s0f0:3, rocep1s0f0:3"),
            ["rocep1s0f0", "roceP2p1s0f0"],
        )
        expanded, warn = CFW.expand_ring4_devices(["rocep1s0f0", "roceP2p1s0f0"])
        self.assertEqual(expanded, ["rocep1s0f0", "roceP2p1s0f0", "rocep1s0f1", "roceP2p1s0f1"])
        self.assertEqual(warn, "")

        # Non-standard device names without a readable map emit an explicit warning.
        custom, warn2 = CFW.expand_ring4_devices(["mlx5_0", "mlx5_1"], sparknet_map="/nonexistent/map.json")
        self.assertEqual(custom, ["mlx5_0", "mlx5_1"])
        self.assertIn("port 1", warn2)

        # Readable DS41_SPARKNET_MAP JSON supplies exact HCAs.
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "nodes.json"
            mp.write_text(
                json.dumps({
                    "schema_version": 1,
                    "nodes": [{
                        "rank": 0,
                        "roce_peer_hcas": {"1": ["mlx5_0", "mlx5_1"], "3": ["mlx5_2", "mlx5_3"]},
                        "roce_subnets": {"mlx5_0": "10.12.1.0/24", "mlx5_2": "10.14.1.0/24"},
                    }],
                }),
                encoding="utf-8",
            )
            mapped, warn3 = CFW.expand_ring4_devices(["mlx5_0", "mlx5_1"], sparknet_map=str(mp))
            self.assertEqual(mapped, ["mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3"])
            self.assertEqual(warn3, "")

    def test_parse_node_arg_ipv6_and_invalid(self):
        self.assertEqual(
            CFW._parse_node_arg("0:2001:db8::1:0:/tmp/work/check_fw_rank.0"),
            (0, "2001:db8::1", 0, Path("/tmp/work/check_fw_rank.0")),
        )
        self.assertEqual(
            CFW._parse_node_arg("2:[fe80::1]:255:/tmp/work/check_fw_rank.2"),
            (2, "[fe80::1]", 255, Path("/tmp/work/check_fw_rank.2")),
        )
        self.assertEqual(
            CFW._parse_node_arg("1:2001:db8::2:0:/tmp/dir:1/check_fw_rank.1"),
            (1, "2001:db8::2", 0, Path("/tmp/dir:1/check_fw_rank.1")),
        )
        with self.assertRaises(argparse.ArgumentTypeError):
            CFW._parse_node_arg("badspec")
        with self.assertRaises(argparse.ArgumentTypeError):
            CFW._parse_node_arg("notanint:host:0:/tmp/out")

    def test_probe_script_captures_failed_nvidia_smi_and_cublaslt_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            fake_bin_dir = work / "bin"
            fake_bin_dir.mkdir()
            # Fake nvidia-smi that prints failure message to stdout and exits 9.
            smi = fake_bin_dir / "nvidia-smi"
            smi.write_text(
                "#!/bin/sh\necho \"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\"\nexit 9\n",
                encoding="utf-8",
            )
            smi.chmod(0o755)

            serve_bin = work / "ds41-serve"
            serve_bin.write_bytes(b"serve-bin")
            lib_so = work / "libds41_fast.so"
            lib_so.write_bytes(b"lib-so")
            cuda_dir = work / "cuda-lib"
            cuda_dir.mkdir()
            real_clt = cuda_dir / "libcublasLt.so.13.11.0.59"
            real_clt.write_bytes(b"cublaslt-13.5-payload")
            (cuda_dir / "libcublasLt.so.13").symlink_to(real_clt.name)

            env = dict(os.environ)
            env["PATH"] = f"{fake_bin_dir}:{env.get('PATH', '/usr/bin:/bin')}"
            proc = subprocess.run(
                ["sh", "-s", str(serve_bin), str(lib_so), str(cuda_dir), "1"],
                input=CFW.PROBE_SCRIPT,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rep = CFW.parse_node_probe(proc.stdout, rank=0, host="probe-test")
            self.assertEqual(rep.driver, "failed")
            self.assertEqual(rep.cublaslt_name, "libcublasLt.so.13.11.0.59")
            self.assertEqual(rep.cublaslt_sha, hashlib.sha256(b"cublaslt-13.5-payload").hexdigest())
            res = CFW.evaluate_cluster_parity([rep], world_size=1, require_cublaslt=True)
            self.assertFalse(res.ok)
            self.assertTrue(any("NVIDIA driver not detected or invalid" in e for e in res.errors), res.errors)


class ClusterStartCheckFwCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)

    def _run_cluster_check_fw(
        self,
        fake_ssh_body: str,
        extra_args: tuple[str, ...] = (),
        env_overrides: dict[str, str] | None = None,
        config_text: str | None = None,
    ) -> subprocess.CompletedProcess:
        ssh_stub = self.work / "fake-ssh.sh"
        ssh_stub.write_text("#!/usr/bin/env bash\n" + fake_ssh_body + "\n", encoding="utf-8")
        ssh_stub.chmod(0o755)

        env = {k: v for k, v in os.environ.items() if not k.startswith("DS41_")}
        env.update(
            DS41_HOSTS="node-0 node-1 node-2 node-3",
            DS41_PEERS="10.0.0.1:29610,10.0.0.2:29610,10.0.0.3:29610,10.0.0.4:29610",
            DS41_VERBS="rocep1s0f0:3,roceP2p1s0f0:3",
            DS41_SSH=f"bash {ssh_stub}",
        )
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v

        args = ["bash", str(CLUSTER_START), "--check-fw"]
        if config_text is not None:
            cfg = self.work / "cluster.conf"
            cfg.write_text(config_text, encoding="utf-8")
            args.extend(["--config", str(cfg)])
        args.extend(extra_args)

        return subprocess.run(
            args,
            cwd=self.work,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_cluster_start_check_fw_dry_run_skips_ssh(self):
        res = self._run_cluster_check_fw("echo SHOULD_NOT_RUN >&2; exit 99", extra_args=("--dry-run",))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("check-fw dry-run: world_size=4", res.stdout)
        self.assertNotIn("SHOULD_NOT_RUN", res.stderr)

    def test_cluster_start_check_fw_single_node_uncabled_passes(self):
        body = f"""
cat >/dev/null
cat <<'EOF'
{make_probe_text(ib_lines=(
    "rocep1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
))}EOF
"""
        res = self._run_cluster_check_fw(
            body,
            extra_args=("--world-size", "1"),
            env_overrides={"DS41_HOSTS": "solo-0", "DS41_PEERS": "", "DS41_VERBS": ""},
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("check-fw OK: all 1 node(s) match", res.stdout)

    def test_cluster_start_check_fw_ring4_checks_port1(self):
        # With DS41_TRANSPORT=sparknet in DS41_ENV, port 1 (rocep1s0f1 / roceP2p1s0f1) must also be active.
        ring4_port1_down = f"""
host="$1"
cat >/dev/null
if [ "$host" = "node-2" ]; then
cat <<'EOF'
{make_probe_text(ib_lines=(
    "rocep1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "rocep1s0f1|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
    "roceP2p1s0f1|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
))}EOF
else
cat <<'EOF'
{make_probe_text(ib_lines=(
    "rocep1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "rocep1s0f1|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "roceP2p1s0f1|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
))}EOF
fi
"""
        cfg = "DS41_ENV=(DS41_TRANSPORT=sparknet)\n"
        res_fail = self._run_cluster_check_fw(ring4_port1_down, config_text=cfg)
        self.assertNotEqual(res_fail.returncode, 0)
        self.assertIn("rocep1s0f1", res_fail.stderr)
        self.assertIn("no PORT_ACTIVE link", res_fail.stderr)

    def test_cluster_start_check_fw_explicit_cuda_lib_dir_checks_cublaslt(self):
        clt_mismatch = f"""
host="$1"
cat >/dev/null
if [ "$host" = "node-1" ]; then
cat <<'EOF'
{make_probe_text(cublaslt_name="libcublasLt.so.13.1.1.3", cublaslt_sha=CLT_SHA_B)}EOF
else
cat <<'EOF'
{make_probe_text(cublaslt_name="libcublasLt.so.13.11.0.59", cublaslt_sha=CLT_SHA_A)}EOF
fi
"""
        res = self._run_cluster_check_fw(
            clt_mismatch,
            env_overrides={"DS41_CUDA_LIB_DIR": "/opt/cuda-13.5/lib64"},
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("libcublasLt SHA-256 mismatch", res.stderr)

    def test_cluster_start_check_fw_end_to_end_match_and_mismatches(self):
        ok_body = f"""
host="$1"
cat >/dev/null
cat <<'EOF'
{make_probe_text()}EOF
"""
        res_ok = self._run_cluster_check_fw(ok_body)
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
        self.assertIn("check-fw OK: all 4 node(s) match", res_ok.stdout)

        # Broken nvidia-smi on all 4 nodes -> non-zero exit
        broken_drv_body = f"""
cat >/dev/null
cat <<'EOF'
{make_probe_text(driver="NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", cuda_driver="none")}EOF
"""
        res_drv = self._run_cluster_check_fw(broken_drv_body)
        self.assertNotEqual(res_drv.returncode, 0)
        self.assertIn("NVIDIA driver not detected or invalid", res_drv.stderr)

        # Firmware mismatch on node-3 -> non-zero exit
        fw_mismatch_body = f"""
host="$1"
cat >/dev/null
if [ "$host" = "node-3" ]; then
cat <<'EOF'
{make_probe_text(ib_lines=(
    "rocep1s0f0|28.42.1000|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
))}EOF
else
cat <<'EOF'
{make_probe_text()}EOF
fi
"""
        res_fw = self._run_cluster_check_fw(fw_mismatch_body)
        self.assertNotEqual(res_fw.returncode, 0)
        self.assertIn("RDMA firmware mismatch", res_fw.stderr)

        # Port down on node-1 -> non-zero exit
        port_down_body = f"""
host="$1"
cat >/dev/null
if [ "$host" = "node-1" ]; then
cat <<'EOF'
{make_probe_text(ib_lines=(
    "rocep1s0f0|28.44.1036|MT_0000000834|1|DOWN|200 Gb/sec (4X NDR)",
    "roceP2p1s0f0|28.44.1036|MT_0000000834|1|ACTIVE|200 Gb/sec (4X NDR)",
))}EOF
else
cat <<'EOF'
{make_probe_text()}EOF
fi
"""
        res_down = self._run_cluster_check_fw(port_down_body)
        self.assertNotEqual(res_down.returncode, 0)
        self.assertIn("no PORT_ACTIVE link", res_down.stderr)

        # Binary SHA mismatch on node-2 -> non-zero exit
        sha_mismatch_body = f"""
host="$1"
cat >/dev/null
if [ "$host" = "node-2" ]; then
cat <<'EOF'
{make_probe_text(lib_sha=LIB_SHA_B)}EOF
else
cat <<'EOF'
{make_probe_text()}EOF
fi
"""
        res_sha = self._run_cluster_check_fw(sha_mismatch_body)
        self.assertNotEqual(res_sha.returncode, 0)
        self.assertIn("libds41_fast.so SHA-256 mismatch", res_sha.stderr)


if __name__ == "__main__":
    unittest.main()
