#!/usr/bin/env python3
"""Unit tests for pack/pack_vision_1214.py (synthetic & mock co-sharded checkpoint tests)."""

import contextlib
import hashlib
import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp
import pack_vision_1214 as pv


def _write_safetensors(path: str, tensors: dict) -> None:
    """Write a minimal safetensors file: tensors[name] = (dtype_str, shape_list, raw_bytes)."""
    hdr = {}
    body = bytearray()
    for name, (dt, sh, raw) in tensors.items():
        s0 = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dt, "shape": list(sh), "data_offsets": [s0, len(body)]}
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


@contextlib.contextmanager
def _mini_vision_checkpoint():
    """All 266 vision tensors with small dimensions, in one safetensors shard. Yields (directory, specs)."""
    small = {"VISION_HIDDEN": 16, "VISION_INTER": 32, "VISION_PATCH_DIM": 12, "ALIGNER_IN_DIM": 16 * 9, "TEXT_HIDDEN": 32}
    orig = {k: getattr(pv, k) for k in small}
    try:
        for k, v in small.items():
            setattr(pv, k, v)
        specs = pv.expected_vision_tensor_specs()
        with tempfile.TemporaryDirectory() as td:
            shname = "model-00001-of-00001.safetensors"
            _write_safetensors(os.path.join(td, shname), {
                name: ("BF16", sh, pv._deterministic_bf16_tensor(name, sh, seed=55)) for name, sh in specs
            })
            with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"weight_map": {name: shname for name, _ in specs}}, f)
            yield td, specs
    finally:
        for k, v in orig.items():
            setattr(pv, k, v)


def test_expected_specs_inventory():
    specs = pv.expected_vision_tensor_specs()
    assert len(specs) == 266
    names = [n for n, _ in specs]
    assert len(set(names)) == 266
    assert pv.expected_total_bf16_bytes() == 970536960  # 925.58 MiB exact
    for n, _ in specs:
        assert dp.classify_section(n) == 6, f"{n} must classify as SEC_VISION_VIT (6)"


def test_synthetic_pack_and_corrupt_detection():
    # Override small shapes? No — synthetic 963 MiB takes ~1.5s, or let's test the real 266-tensor
    # checkpoint audit + roundtrip using real dimensions with sparse/fast payload?
    # Actually 1 GB write in /tmp on APFS is ~0.3s, let's check; or better, test full 266-tensor
    # audit + mock packer with a helper! Wait — let's test real pack_vision_from_checkpoint
    # on a full 266-tensor synthetic safetensors dir? No, 1 GB in every make test-pack is wasteful
    # on CI disks; instead test:
    # 1. Inventory & section classification for all 266 real 1214 tensors.
    # 2. Full safetensors -> StreamingPackWriter -> verify_vision_pack roundtrip on a patched
    #    mini-config (same 266 tensor names & co-sharded layout across 34 shards!) PLUS corruption tests!
    orig_h = pv.VISION_HIDDEN
    orig_inter = pv.VISION_INTER
    orig_patch = pv.VISION_PATCH_DIM
    orig_ain = pv.ALIGNER_IN_DIM
    orig_th = pv.TEXT_HIDDEN
    try:
        # Shrink dims 64x for lightning-fast (<50ms) unit testing while keeping ALL 266 tensor names & 34 co-sharded files!
        pv.VISION_HIDDEN = 16
        pv.VISION_INTER = 32
        pv.VISION_PATCH_DIM = 12
        pv.ALIGNER_IN_DIM = 16 * 9
        pv.TEXT_HIDDEN = 32

        specs = pv.expected_vision_tensor_specs()
        assert len(specs) == 266

        with tempfile.TemporaryDirectory() as td:
            wm = {}
            shard_tensors = {}
            # Replicate 1214 co-sharded layout:
            # shard 01: patch_embed, vision.norm, aligner
            # shard 02: image_start/newline/end
            # shards 03..34: vision.blocks.{0..31} co-sharded with layers.{0..31}.attn_norm.weight
            for name, sh in specs:
                if name.startswith("vision.blocks."):
                    blk = int(name.split(".")[2])
                    shname = f"model-{blk + 3:05d}-of-00048.safetensors"
                elif name in ("image_start", "image_newline", "image_end"):
                    shname = "model-00002-of-00048.safetensors"
                else:
                    shname = "model-00001-of-00048.safetensors"
                wm[name] = shname
                raw = pv._deterministic_bf16_tensor(name, sh, seed=77)
                shard_tensors.setdefault(shname, {})[name] = ("BF16", sh, raw)

            # Add dummy text tensors to prove packer ignores them and detects co-sharded layout!
            wm["layers.0.attn_norm.weight"] = "model-00003-of-00048.safetensors"
            shard_tensors["model-00003-of-00048.safetensors"]["layers.0.attn_norm.weight"] = (
                "BF16",
                (pv.TEXT_HIDDEN,),
                b"\x80\x3f" * pv.TEXT_HIDDEN,
            )

            for shname, tdict in shard_tensors.items():
                _write_safetensors(os.path.join(td, shname), tdict)
            with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
                json.dump({"weight_map": wm}, f)

            # 1. Audit
            audit = pv.audit_vision_checkpoint(td)
            assert audit["num_tensors"] == 266
            assert audit["num_shards"] == 34
            assert audit["cosharded_vit"] is True

            # 2. Pack + verify
            out_pack = os.path.join(td, "vision_1214.ds41")
            res = pv.pack_vision_from_checkpoint(td, out_pack, verify=True)
            assert res["verified"] is True
            assert res["num_tensors"] == 266
            assert res["num_shards_read"] == 34

            # 3. Verify bit-exact tensor roundtrip
            hdr, entries = pv.read_pack_index(out_pack)
            assert hdr["flags"] & dp.PACK_FLAG_COSHARDED_VIT_1214
            by_name = {e["name"]: e for e in entries}
            with open(out_pack, "rb") as f:
                for name, sh in specs:
                    e = by_name[name]
                    f.seek(e["data_offset"])
                    got = f.read(e["stored_len"])
                    exp = pv._deterministic_bf16_tensor(name, sh, seed=77)
                    assert got == exp, f"Mismatch for {name}"

            # 4. Fail-closed on 1-bit payload corruption
            data = bytearray(open(out_pack, "rb").read())
            first_off = entries[0]["data_offset"]
            data[first_off] ^= 0x01
            bad_pack = os.path.join(td, "vision_bad.ds41")
            with open(bad_pack, "wb") as f:
                f.write(data)
            try:
                pv.verify_vision_pack(bad_pack)
                raise AssertionError("verify_vision_pack should fail on corrupted payload")
            except ValueError as exc:
                assert "SHA-256 mismatch" in str(exc)

            # 5. Synthetic pack helper
            syn_pack = os.path.join(td, "vision_syn.ds41")
            syn = pv.pack_synthetic_vision(syn_pack, seed=99, verify=True)
            assert syn["verified"] is True
            assert syn["num_tensors"] == 266
    finally:
        pv.VISION_HIDDEN = orig_h
        pv.VISION_INTER = orig_inter
        pv.VISION_PATCH_DIM = orig_patch
        pv.ALIGNER_IN_DIM = orig_ain
        pv.TEXT_HIDDEN = orig_th


def test_shard_vision_tp4_roundtrip():
    import pack_model_1214 as pm

    specs = pv.expected_vision_tensor_specs()
    total_sharded = 0
    for name, sh in specs:
        pol = pm.tp4_shard_policy(name, shard_vision=True)
        nbytes = 2
        for d in sh:
            nbytes *= d
        if pol == "rep":
            total_sharded += nbytes
        else:
            assert pol in ("row", "row2", "row3", "col")
            total_sharded += nbytes // 4
    assert total_sharded == 243718656, f"unexpected TP4 vision bytes: {total_sharded}"

    # Verify exact byte-for-byte reconstruction of row3 (1D+2D), row2 (2D), row (1D+2D), col (2D)
    cases = [
        ("vision.blocks.0.attn.wqkv.weight", [3 * 16, 16], "row3"),
        ("vision.blocks.0.attn.wqkv.bias", [3 * 16], "row3"),
        ("vision.blocks.0.attn.wo.weight", [16, 16], "col"),
        ("vision.blocks.0.mlp.w1.weight", [2 * 32, 16], "row2"),
        ("vision.blocks.0.mlp.w2.weight", [16, 32], "col"),
        ("aligner.w1.weight", [32, 64], "row"),
        ("aligner.w1.bias", [32], "row"),
        ("aligner.w2.weight", [32, 32], "col"),
    ]
    for name, sh, expected_pol in cases:
        assert pm.tp4_shard_policy(name, shard_vision=True) == expected_pol
        assert pm.tp4_shard_policy(name, shard_vision=False) == "rep"
        raw = pv._deterministic_bf16_tensor(name, tuple(sh), seed=123)
        shards = [pm.slice_tensor_2d(raw, sh, 2, expected_pol, r, 4, name) for r in range(4)]
        if expected_pol == "row":
            rebuilt = b"".join(b for _, b in shards)
        elif expected_pol in ("row2", "row3"):
            parts = 3 if expected_pol == "row3" else 2
            cols = sh[1] if len(sh) == 2 else 1
            part_per_rank = (sh[0] // parts // 4) * cols * 2
            rebuilt = b"".join(
                b"".join(shards[r][1][p * part_per_rank : (p + 1) * part_per_rank] for r in range(4))
                for p in range(parts)
            )
        else:  # col
            rows, cols = sh
            c_per_b = (cols // 4) * 2
            rebuilt = b"".join(
                b"".join(shards[r][1][row * c_per_b : (row + 1) * c_per_b] for r in range(4))
                for row in range(rows)
            )
        assert rebuilt == raw, f"TP4 shard roundtrip mismatch for {name} ({expected_pol})"

    # Mini 4-rank streaming pack with --shard-vision=True
    with _mini_vision_checkpoint() as (td, _):
        out_dir = os.path.join(td, "pack_tp4")
        res = pm.pack_all_ranks(td, out_dir, world_size=4, shard_vision=True, verbose=False)
        assert res["manifest"]["shard_vision"] is True
        for r in range(4):
            _, entries = pv.read_pack_index(os.path.join(out_dir, f"rank{r}.ds41"))
            by_name = {e["name"]: e for e in entries}
            assert by_name["vision.blocks.0.attn.wqkv.weight"]["shape"][:2] == [12, 16]
            assert by_name["vision.blocks.0.attn.wqkv.bias"]["shape"][:1] == [12]
            assert by_name["vision.blocks.0.attn.wo.weight"]["shape"][:2] == [16, 4]
            assert by_name["vision.blocks.0.mlp.w1.weight"]["shape"][:2] == [16, 16]
            assert by_name["vision.blocks.0.mlp.w2.weight"]["shape"][:2] == [16, 8]
            assert by_name["aligner.w1.weight"]["shape"][:2] == [8, 144]
            assert by_name["aligner.w1.bias"]["shape"][:1] == [8]
            assert by_name["aligner.w2.weight"]["shape"][:2] == [32, 8]
            assert by_name["image_start"]["shape"][:1] == [32]


def test_every_rank_has_full_vision_weights():
    # Default packs: any rank can encode a whole image (DS41_VISION_DP), with three ranks as with four.
    import pack_model_1214 as pm

    with _mini_vision_checkpoint() as (td, specs):
        for world in (3, 4):
            out_dir = os.path.join(td, f"pack_tp{world}")
            res = pm.pack_all_ranks(td, out_dir, world_size=world, verbose=False)
            assert res["manifest"]["shard_vision"] is False
            for r in range(world):
                path = os.path.join(out_dir, f"rank{r}.ds41")
                _, entries = pv.read_pack_index(path)
                by_name = {e["name"]: e for e in entries}
                with open(path, "rb") as f:
                    for name, sh in specs:
                        e = by_name[name]
                        assert list(e["shape"][: len(sh)]) == list(sh), (world, r, name)
                        f.seek(e["data_offset"])
                        assert f.read(e["stored_len"]) == pv._deterministic_bf16_tensor(name, sh, seed=55), (world, r, name)


def test_vit_does_not_split_by_three():
    import pack_model_1214 as pm

    heads = pv.VISION_HIDDEN // 64
    dims = (heads, pv.VISION_HIDDEN, pv.VISION_INTER, pv.TEXT_HIDDEN)
    assert dims == (16, 1024, 2816, 5120)
    assert [d % 3 for d in dims] == [1, 1, 2, 2] and all(d % 4 == 0 for d in dims)
    for name, sh in pv.expected_vision_tensor_specs():
        policy = pm.tp4_shard_policy(name, shard_vision=True)
        if policy == "rep" or len(sh) != 1:
            continue
        raw = bytes(2 * sh[0])
        assert pm.slice_tensor_2d(raw, list(sh), 2, policy, 0, 4, name)[0] == [sh[0] // 4]
        try:
            pm.slice_tensor_2d(raw, list(sh), 2, policy, 0, 3, name)
        except ValueError as exc:
            assert "not divisible" in str(exc)
        else:
            raise AssertionError(f"{name} {sh} was split by three")


def test_packer_positional_calls_unchanged():
    # Parameter order of v0.14.0. shard_vision came later and must not shift it: a sharded pack turns TP4 vision on.
    import inspect

    import pack_model_1214 as pm

    v014 = {
        pm.pack_model: ["model_dir", "out_path", "rank", "world_size", "replicate_shared", "only_layers",
                        "dry_run", "shard_embed", "use_scale_hybrid", "verbose"],
        pm.pack_all_ranks: ["model_dir", "out_dir", "world_size", "replicate_shared", "only_layers",
                            "dry_run", "shard_embed", "use_scale_hybrid", "verbose"],
        pm._stream_pack_ranks: ["model_dir", "ranks", "out_paths", "world_size", "replicate_shared", "shard_embed",
                                "only_layers", "use_scale_hybrid", "dry_run", "verbose"],
    }
    for fn, expected in v014.items():
        params = inspect.signature(fn).parameters
        positional = [n for n, p in params.items() if p.kind is p.POSITIONAL_OR_KEYWORD]
        assert positional == expected, f"{fn.__name__}: {positional}"
        assert params["shard_vision"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["shard_vision"].default is False

    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"weight_map": {"image_start": "model-00001-of-00001.safetensors"}}, f)
        # Every argument positional, use_scale_hybrid=True last but one, dry_run=True.
        res = pm.pack_all_ranks(td, td, 4, False, None, True, False, True, False)
        assert res["shard_vision"] is False
        res = pm.pack_model(td, os.path.join(td, "r0.ds41"), 0, 4, False, None, True, False, True, False)
        assert res["shard_vision"] is False
        assert pm.pack_all_ranks(td, td, dry_run=True, shard_vision=True, verbose=False)["shard_vision"] is True


def test_shard_vision_needs_four_ranks():
    import pack_model_1214 as pm

    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"weight_map": {"image_start": "model-00001-of-00001.safetensors"}}, f)
        out = os.path.join(td, "out")
        for world in (1, 2, 3):
            for call in (
                lambda: pm.pack_all_ranks(td, out, world_size=world, shard_vision=True, verbose=False),
                lambda: pm.pack_all_ranks(td, out, world_size=world, shard_vision=True, dry_run=True, verbose=False),
                lambda: pm.pack_model(td, os.path.join(out, "r0.ds41"), 0, world, shard_vision=True, verbose=False),
            ):
                try:
                    call()
                except ValueError as exc:
                    assert f"--shard-vision needs world_size=4, got {world}" in str(exc), exc
                else:
                    raise AssertionError(f"--shard-vision accepted at world_size={world}")
            assert not os.path.exists(out), "a rejected pack must not create files"
            res = pm.pack_all_ranks(td, out, world_size=world, dry_run=True, verbose=False)
            assert res["shard_vision"] is False and res["world_size"] == world


if __name__ == "__main__":
    test_expected_specs_inventory()
    test_synthetic_pack_and_corrupt_detection()
    test_shard_vision_tp4_roundtrip()
    test_packer_positional_calls_unchanged()
    test_shard_vision_needs_four_ranks()
    test_every_rank_has_full_vision_weights()
    test_vit_does_not_split_by_three()
    print("[PASS] test_pack_vision_1214: 266-tensor inventory, co-sharded pack/verify, TP4 --shard-vision roundtrip, full vision weights on 3 and 4 ranks")
