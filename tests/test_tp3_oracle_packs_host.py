"""The pack reader of the TP3 shard oracle against the real packer.

Packs a small checkpoint for three and for four ranks, lets test_tp3_shard_oracle_host join the shards
again, and compares every tensor with the checkpoint. Also checks that damaged pack sets are refused.

    python3 -B tests/test_tp3_oracle_packs_host.py build/test_tp3_shard_oracle_host
"""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pack"))
import pack_model_1214 as pm  # noqa: E402
from test_pack_roundtrip import _write_safetensors  # noqa: E402

H, I = 64, 384  # 384 splits into 3 x 128 and 4 x 96
VOCAB = 512


def checkpoint():
    rng = random.Random(7)
    data = lambda n: bytes(rng.randrange(256) for _ in range(n))
    # All three row codes of the hybrid scales: 1 bit, 2 bits and raw.
    scale = lambda rows, cols: bytes(110 + rng.randrange((2, 4, 9)[r % 3]) for r in range(rows) for _ in range(cols))
    t = {"embed.weight": ("BF16", [VOCAB, H], data(VOCAB * H * 2)), "head.weight": ("BF16", [VOCAB, H], data(VOCAB * H * 2))}

    def fp8(name, rows, cols):
        t[name + ".weight"] = ("F8_E4M3", [rows, cols], data(rows * cols))
        t[name + ".scale"] = ("F8_E8M0", [rows // 32, cols // 32], scale(rows // 32, cols // 32))

    def fp4(name, rows, cols):
        t[name + ".weight"] = ("I8", [rows, cols // 2], data(rows * cols // 2))
        t[name + ".scale"] = ("F8_E8M0", [rows, cols // 32], scale(rows, cols // 32))

    a, f = "layers.0.attn.", "layers.0.ffn."
    for name, rows, cols in (("wq_a", 32, H), ("wkv", 32, H), ("wq_b", 128, 32), ("wo_a", 64, 128), ("wo_b", H, 64)):
        fp8(a + name, rows, cols)
    t[a + "q_norm.weight"] = ("BF16", [32], data(64))
    t[a + "kv_norm.weight"] = ("BF16", [32], data(64))
    t[a + "attn_sink"] = ("F32", [64], data(256))
    fp8(f + "shared_experts.w1", I, H)
    fp8(f + "shared_experts.w3", I, H)
    fp8(f + "shared_experts.w2", H, I)
    for e in (0, 5):
        fp4(f + f"experts.{e}.w1", I, H)
        fp4(f + f"experts.{e}.w3", I, H)
        fp4(f + f"experts.{e}.w2", H, I)
    return t


def main():
    binary = os.path.abspath(sys.argv[1])
    tensors = checkpoint()
    with tempfile.TemporaryDirectory() as td:
        shard = "model-00001-of-00001.safetensors"
        _write_safetensors(os.path.join(td, shard), tensors)
        with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": {k: shard for k in tensors}}, f)

        def join(packs, world):
            out = tempfile.mkdtemp(dir=td)
            p = subprocess.run([binary, "--join", packs, str(world), out, str(I)], capture_output=True, text=True)
            return p, out

        for world in (3, 4):
            packs = os.path.join(td, f"tp{world}")
            pm.pack_all_ranks(td, packs, world_size=world, verbose=False)
            p, out = join(packs, world)
            assert p.returncode == 0, p.stderr
            names = sorted(k for k in tensors if k.startswith("layers.0."))
            assert sorted(os.listdir(out)) == sorted(n[len("layers.0."):] for n in names)
            for name in names:
                with open(os.path.join(out, name[len("layers.0."):]), "rb") as f:
                    assert f.read() == tensors[name][2], f"world_size {world}: {name}"
            print(f"[PASS] {len(names)} tensors joined from {world} rank packs equal the checkpoint")

        def refused(why, change, world=3):
            bad = os.path.join(td, "bad")
            shutil.rmtree(bad, ignore_errors=True)
            shutil.copytree(os.path.join(td, "tp3"), bad)
            change(lambda r: os.path.join(bad, f"rank{r}.ds41"))
            p, _ = join(bad, world)
            assert p.returncode == 2 and why in p.stderr, (why, p.returncode, p.stderr)

        def swap(path):
            os.rename(path(1), path(9))
            os.rename(path(2), path(1))
            os.rename(path(9), path(2))

        def flip_replicated(path):
            with open(path(2), "r+b") as f:
                blob = f.read()
                at = blob.index(tensors["layers.0.attn.wo_b.weight"][2])
                f.seek(at)
                f.write(bytes([blob[at] ^ 1]))

        refused("expected rank 1 of 3", swap)
        refused("cannot open", lambda path: os.remove(path(2)))
        refused("expected rank 0 of 4", lambda path: None, world=4)
        refused("is truncated", lambda path: os.truncate(path(2), 70000))
        refused("layers.0.attn.wo_b differs between the ranks", flip_replicated)
        print("[PASS] swapped, missing, foreign, truncated and differing packs are refused")


if __name__ == "__main__":
    main()
