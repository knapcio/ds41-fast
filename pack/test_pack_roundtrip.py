"""Offline round-trip test suite for ds41_pack.py, pack_model_1214.py, and export_aux_tables_1214.py:
1. Exhaustive hybrid 1-bit/2-bit/raw UE8M0 scale round-trip + 0-byte diff between NumPy and pure-Python.
2. Detects 1214 co-sharded ViT layout.
3. Proves StreamingPackWriter produces a byte-for-byte identical .ds41 file to write_pack_file
   (both via add_tensor() and chunked begin_raw_tensor()/write_raw_chunk()/end_raw_tensor()).
4. Emits build/test_rank0.ds41 (4 tensors) + build/test_stream_rank0.ds41 for C++ test_pack verification.
5. End-to-end synthetic 1214 multi-shard safetensors tests for pack_model_1214.py (--all-ranks,
   --shard-embed, w1/w3/w2 weight+scale TP4 sharding) and export_aux_tables_1214.py
   (--cert-int8, --svd, --split-engram with non-divisible L14 part_rows + 4 KiB NVMe page packing).
"""

import hashlib
import json
import math
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_pack as dp
import export_aux_tables_1214 as aux
import pack_model_1214 as pm


def _write_safetensors(path: str, tensors: dict) -> None:
    """Write a valid safetensors file from {name: (dtype_str, shape, bytes)}."""
    hdr = {}
    offset = 0
    blobs = []
    for name in sorted(tensors.keys()):
        dt, sh, blob = tensors[name]
        hdr[name] = {
            "dtype": dt,
            "shape": list(sh),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _read_ds41_tensors(path: str) -> dict:
    """Parse a .ds41 file and return {name: (dtype_id, shape, logical_bytes)}."""
    with open(path, "rb") as f:
        hdr = struct.unpack(dp.HEADER_FMT, f.read(dp.HEADER_SIZE))
        magic, ver, rank, world, flags, num_t, tbl_off, data_off, total_b, ckpt_sha, _ = hdr
        assert magic == dp.PACK_MAGIC and ver == dp.PACK_VERSION
        assert data_off % dp.PACK_ALIGN == 0 and total_b % dp.PACK_ALIGN == 0
        f.seek(tbl_off)
        out = {}
        entries = [struct.unpack(dp.ENTRY_FMT, f.read(dp.ENTRY_SIZE)) for _ in range(num_t)]
        for e in entries:
            name_raw, dt, sec, ndim, eflags, s0, s1, s2, s3, d_off, d_len, l_len, sha = e
            name = name_raw.split(b"\x00", 1)[0].decode("utf-8")
            shape = [s0, s1, s2, s3][:ndim]
            f.seek(d_off)
            stored = f.read(d_len)
            if dt == dp.DTYPE_MAP["SCALE_HYB"]:
                logical = dp.decode_scales_hybrid(stored, shape[0], shape[1])
            else:
                logical = stored
            assert len(logical) == l_len
            assert hashlib.sha256(logical).digest() == sha
            out[name] = (dt, shape, logical)
        return out


def _f32_to_bf16_bytes(vals) -> bytes:
    out = bytearray(len(vals) * 2)
    for i, v in enumerate(vals):
        u32 = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        # Round-to-nearest-even to BF16
        lsb = (u32 >> 16) & 1
        u32_r = u32 + 0x7FFF + lsb
        struct.pack_into("<H", out, i * 2, (u32_r >> 16) & 0xFFFF)
    return bytes(out)


def test_scale_hybrid_and_numpy_parity() -> bytes:
    rows, cols = 60, 160
    raw = bytearray(rows * cols)
    for r in range(rows):
        for c in range(cols):
            if r < 40:
                raw[r * cols + c] = 123 + ((r * 3 + c) & 1)       # 1-bit (span=1)
            elif r == 40:
                raw[r * cols + c] = 254 + (c & 1)                 # 1-bit edge max
            elif r == 41:
                raw[r * cols + c] = 0 + (c & 1)                   # 1-bit edge 0
            elif r < 54:
                raw[r * cols + c] = 120 + ((r + c) % 4)           # 2-bit (span=3)
            else:
                raw[r * cols + c] = (r * 19 + c * 7) % 256        # raw fallback (span>3)
    raw_b = bytes(raw)

    enc, c1, c2, raw_c = dp.encode_scales_hybrid(raw_b, rows, cols)
    assert c1 == 42 and c2 == 12 and raw_c == 6, (c1, c2, raw_c)
    dec = dp.decode_scales_hybrid(enc, rows, cols)
    assert dec == raw_b, "Hybrid scale round-trip mismatch!"

    # Test edge widths (non-multiples of 4 and 8) and homogeneous fast paths + NumPy vs pure-Python parity
    for test_cols in (1, 3, 4, 5, 7, 8, 9, 18, 72, 160):
        for kind in ("all1", "all2", "allraw", "mixed"):
            tr = 11
            buf = bytearray(tr * test_cols)
            for r in range(tr):
                for c in range(test_cols):
                    if kind == "all1" or (kind == "mixed" and r % 3 == 0):
                        buf[r * test_cols + c] = 100 + ((r + c) & 1)
                    elif kind == "all2" or (kind == "mixed" and r % 3 == 1):
                        buf[r * test_cols + c] = 100 + ((r * 3 + c) % 4)
                    else:
                        buf[r * test_cols + c] = (r * 29 + c * 17 + (10 if c == test_cols - 1 else 0)) % 256
            b_in = bytes(buf)
            ep = dp.encode_scales_hybrid_py(b_in, tr, test_cols)
            assert dp.decode_scales_hybrid(ep[0], tr, test_cols) == b_in
            if dp._HAS_NUMPY:
                en = dp.encode_scales_hybrid_numpy(b_in, tr, test_cols)
                assert en == ep, f"NumPy vs Python mismatch for cols={test_cols}, kind={kind}!"

    return raw_b


def test_streaming_writer_byte_exact(raw_scale: bytes, build_dir: str) -> None:
    rows, cols = 60, 160
    ckpt_sha = hashlib.sha256(b"DeepSeek-V4.1-Flash-1214").digest()
    tensors = [
        ("layers.0.ffn.experts.0.w1.scale", "F8_E8M0", [rows, cols], raw_scale),
        ("layers.0.attn.attn_sink", "F32", [64], bytes(range(256))),
        ("vision.blocks.0.norm1.weight", "BF16", [1024], bytes([0x3F, 0x80] * 1024)),
        ("mtp.2.confidence_head.proj.weight", "BF16", [64, 64], bytes([(i * 17) & 0xFF for i in range(64 * 64 * 2)])),
    ]

    ref_path = os.path.join(build_dir, "test_rank0.ds41")
    stats_ref = dp.write_pack_file(
        ref_path, rank=0, world_size=4, tensors=tensors,
        checkpoint_sha256=ckpt_sha, use_scale_hybrid=True, cosharded_vit=True,
    )
    assert stats_ref["total_file_bytes"] % 65536 == 0

    with tempfile.TemporaryDirectory() as td:
        stream_path = os.path.join(td, "stream_rank0.ds41")
        with dp.StreamingPackWriter(
            stream_path, rank=0, world_size=4, expected_num_tensors=len(tensors),
            checkpoint_sha256=ckpt_sha, use_scale_hybrid=True, cosharded_vit=True,
        ) as w:
            for name, dt, sh, blob in tensors:
                w.add_tensor(name, dt, sh, blob)
            stats_stream = w.finalize()
        assert stats_stream == stats_ref, (stats_stream, stats_ref)
        with open(ref_path, "rb") as f1, open(stream_path, "rb") as f2:
            b1, b2 = f1.read(), f2.read()
        assert b1 == b2, "StreamingPackWriter output differs from write_pack_file!"

        # Also verify chunked begin_raw_tensor / write_raw_chunk / end_raw_tensor produces 0-byte diff!
        chunked_path = os.path.join(td, "chunked_rank0.ds41")
        with dp.StreamingPackWriter(
            chunked_path, rank=0, world_size=4, expected_num_tensors=len(tensors),
            checkpoint_sha256=ckpt_sha, use_scale_hybrid=True, cosharded_vit=True,
        ) as w:
            for name, dt, sh, blob in tensors:
                if dt == "F8_E8M0" and len(sh) == 2:
                    w.add_tensor(name, dt, sh, blob)
                else:
                    w.begin_raw_tensor(name, dt, sh, len(blob))
                    for off in range(0, len(blob), 113):
                        w.write_raw_chunk(blob[off : off + 113])
                    w.end_raw_tensor()
            stats_chunk = w.finalize()
        assert stats_chunk == stats_ref
        with open(chunked_path, "rb") as f3:
            assert b1 == f3.read(), "Chunked StreamingPackWriter output differs from write_pack_file!"

        # Fail-closed guard checks: exceeding expected_num_tensors & duplicate names
        try:
            with dp.StreamingPackWriter(
                os.path.join(td, "bad_count.ds41"), rank=0, world_size=4,
                expected_num_tensors=1, checkpoint_sha256=ckpt_sha,
            ) as w:
                w.add_tensor("a", "F32", [4], b"\x00" * 16)
                w.add_tensor("b", "F32", [4], b"\x00" * 16)
            raise AssertionError("Expected ValueError when exceeding expected_num_tensors")
        except ValueError:
            pass

        try:
            with dp.StreamingPackWriter(
                os.path.join(td, "bad_dup.ds41"), rank=0, world_size=4,
                expected_num_tensors=2, checkpoint_sha256=ckpt_sha,
            ) as w:
                w.add_tensor("dup", "F32", [4], b"\x00" * 16)
                w.add_tensor("dup", "F32", [4], b"\x00" * 16)
            raise AssertionError("Expected ValueError on duplicate tensor name")
        except ValueError:
            pass


def test_pack_model_and_aux_tables_e2e(build_dir: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        model_dir = os.path.join(td, "ckpt1214")
        os.makedirs(model_dir, exist_ok=True)

        V, H = 64, 32
        I_full = 16  # divisible by 4 -> 4/rank
        # Build synthetic BF16 embed.weight and head.weight with realistic non-trivial values
        embed_vals = [math.sin((r * 37 + c * 13) * 0.07) * 0.3 for r in range(V) for c in range(H)]
        head_vals = [math.cos((r * 23 + c * 19) * 0.05) * 0.4 + 0.05 * ((r % 7) - 3) for r in range(V) for c in range(H)]
        embed_b = _f32_to_bf16_bytes(embed_vals)
        head_b = _f32_to_bf16_bytes(head_vals)
        norm_b = _f32_to_bf16_bytes([1.0 + 0.01 * i for i in range(H)])

        # Routed expert tensors (w1/w3 row-sharded, w2 col-sharded) + paired F8_E8M0 scales
        e_w1_w = bytes((r * 17 + c * 3) & 0xFF for r in range(I_full) for c in range(H // 2))
        e_w1_s = bytes(124 + ((r + c) & 1) for r in range(I_full) for c in range(8))
        e_w3_w = bytes((r * 19 + c * 5) & 0xFF for r in range(I_full) for c in range(H // 2))
        e_w3_s = bytes(122 + ((r + c) % 4) for r in range(I_full) for c in range(8))
        e_w2_w = bytes((r * 11 + c * 7) & 0xFF for r in range(H) for c in range(I_full // 2))
        e_w2_s = bytes(125 + ((r + c) & 1) for r in range(H) for c in range(4))

        # Shared expert tensors (FP8 + block scales)
        s_w1_w = bytes((r * 13 + c) & 0xFF for r in range(I_full) for c in range(H))
        s_w1_s = bytes(126 + ((r + c) & 1) for r in range(4) for c in range(8))
        s_w2_w = bytes((r * 7 + c * 3) & 0xFF for r in range(H) for c in range(I_full))
        s_w2_s = bytes(126 + ((r + c) & 1) for r in range(8) for c in range(4))

        # External Engram shards: L1 has 120 rows (divisible by 4), L14 has 101 rows (NON-divisible by 4!)
        l1_rows, l14_rows = 120, 101
        eng_dim, eng_sc = 256, 8
        l1_w = bytes((r * 31 + c * 7) & 0xFF for r in range(l1_rows) for c in range(eng_dim))
        l1_s = bytes(120 + ((r + c) & 7) for r in range(l1_rows) for c in range(eng_sc))
        l14_w = bytes((r * 41 + c * 11 + 3) & 0xFF for r in range(l14_rows) for c in range(eng_dim))
        l14_s = bytes(118 + ((r * 3 + c) & 7) for r in range(l14_rows) for c in range(eng_sc))

        shard02 = "model-00002-of-00048.safetensors"
        shard03 = "model-00003-of-00048.safetensors"
        shard43 = "model-00043-of-00048.safetensors"
        shard47 = "model-00047-of-00048.safetensors"
        shard48 = "model-00048-of-00048.safetensors"

        t02 = {"embed.weight": ("BF16", [V, H], embed_b)}
        t03 = {
            "layers.0.attn_norm.weight": ("BF16", [H], norm_b),
            "vision.blocks.0.norm1.weight": ("BF16", [H], norm_b),
            "layers.0.attn.attn_sink": ("F32", [16], bytes(range(64))),
            "layers.0.hc_alpha": ("F32", [4], bytes(range(16))),
            "layers.0.ffn.experts.0.w1.weight": ("I8", [I_full, H // 2], e_w1_w),
            "layers.0.ffn.experts.0.w1.scale": ("F8_E8M0", [I_full, 8], e_w1_s),
            "layers.0.ffn.experts.0.w3.weight": ("I8", [I_full, H // 2], e_w3_w),
            "layers.0.ffn.experts.0.w3.scale": ("F8_E8M0", [I_full, 8], e_w3_s),
            "layers.0.ffn.experts.0.w2.weight": ("I8", [H, I_full // 2], e_w2_w),
            "layers.0.ffn.experts.0.w2.scale": ("F8_E8M0", [H, 4], e_w2_s),
            "layers.0.ffn.shared_experts.w1.weight": ("F8_E4M3", [I_full, H], s_w1_w),
            "layers.0.ffn.shared_experts.w1.scale": ("F8_E8M0", [4, 8], s_w1_s),
            "layers.0.ffn.shared_experts.w2.weight": ("F8_E4M3", [H, I_full], s_w2_w),
            "layers.0.ffn.shared_experts.w2.scale": ("F8_E8M0", [8, 4], s_w2_s),
        }
        t43 = {
            "norm.weight": ("BF16", [H], norm_b),
            "head.weight": ("BF16", [V, H], head_b),
            "mtp.0.ffn.experts.0.w2.weight": ("I8", [H, I_full // 2], e_w2_w),
            "mtp.0.ffn.experts.0.w2.scale": ("F8_E8M0", [H, 4], e_w2_s),
        }
        t47 = {
            "layers.1.engram.embed.weight": ("F8_E4M3", [l1_rows, eng_dim], l1_w),
            "layers.1.engram.embed.scale": ("F8_E8M0", [l1_rows, eng_sc], l1_s),
        }
        t48 = {
            "layers.14.engram.embed.weight": ("F8_E4M3", [l14_rows, eng_dim], l14_w),
            "layers.14.engram.embed.scale": ("F8_E8M0", [l14_rows, eng_sc], l14_s),
        }

        _write_safetensors(os.path.join(model_dir, shard02), t02)
        _write_safetensors(os.path.join(model_dir, shard03), t03)
        _write_safetensors(os.path.join(model_dir, shard43), t43)
        _write_safetensors(os.path.join(model_dir, shard47), t47)
        _write_safetensors(os.path.join(model_dir, shard48), t48)

        wm = {}
        for sh_name, tdict in ((shard02, t02), (shard03, t03), (shard43, t43), (shard47, t47), (shard48, t48)):
            for k in tdict:
                wm[k] = sh_name
        with open(os.path.join(model_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)

        # A. Test pack_model_1214.py --all-ranks (default replicated embed) + --dry-run
        dry = pm.pack_all_ranks(model_dir, os.path.join(td, "dry"), world_size=4, dry_run=True, verbose=False)
        assert dry["cosharded_vit_1214"] is True
        assert dry["engram_tables_external"] == 4
        assert dry["tensors_packable"] == len(t02) + len(t03) + len(t43)

        pack_dir = os.path.join(td, "pack_rep")
        res_all = pm.pack_all_ranks(model_dir, pack_dir, world_size=4, shard_embed=False, verbose=False)
        assert os.path.exists(res_all["manifest_path"])
        manifest = res_all["manifest"]
        assert manifest["cosharded_vit_1214"] is True
        assert manifest["shard_embed"] is False
        assert manifest["engram_tables_external"] == 4
        assert len(manifest["ranks"]) == 4

        # Verify single-rank pack_model matches rank0.ds41 from pack_all_ranks byte-for-byte!
        single_r0 = os.path.join(build_dir, "test_stream_rank0.ds41")
        pm.pack_model(model_dir, single_r0, rank=0, world_size=4, shard_embed=False, verbose=False)
        with open(os.path.join(pack_dir, "rank0.ds41"), "rb") as fa, open(single_r0, "rb") as fb:
            assert fa.read() == fb.read(), "pack_all_ranks rank0.ds41 != pack_model rank0!"

        # Parse all 4 rank packs & verify exact row/col sharding reconstruction
        parsed = [_read_ds41_tensors(os.path.join(pack_dir, f"rank{r}.ds41")) for r in range(4)]
        for r in range(4):
            assert "layers.1.engram.embed.weight" not in parsed[r]
            assert parsed[r]["embed.weight"][1] == [V, H]
            assert parsed[r]["embed.weight"][2] == embed_b
            assert parsed[r]["head.weight"][1] == [V // 4, H]
            assert parsed[r]["layers.0.ffn.experts.0.w1.weight"][1] == [I_full // 4, H // 2]
            assert parsed[r]["layers.0.ffn.experts.0.w1.scale"][1] == [I_full // 4, 8]
            assert parsed[r]["layers.0.ffn.experts.0.w2.weight"][1] == [H, (I_full // 2) // 4]
            assert parsed[r]["layers.0.ffn.experts.0.w2.scale"][1] == [H, 1]
            assert parsed[r]["layers.0.ffn.shared_experts.w1.scale"][1] == [1, 8]
            assert parsed[r]["layers.0.ffn.shared_experts.w2.scale"][1] == [8, 1]

        # Reconstruct row-sharded head.weight & w1.{weight,scale}
        assert b"".join(parsed[r]["head.weight"][2] for r in range(4)) == head_b
        assert b"".join(parsed[r]["layers.0.ffn.experts.0.w1.weight"][2] for r in range(4)) == e_w1_w
        assert b"".join(parsed[r]["layers.0.ffn.experts.0.w1.scale"][2] for r in range(4)) == e_w1_s

        # Reconstruct col-sharded w2.{weight,scale}
        recon_w2_w = bytearray()
        recon_w2_s = bytearray()
        w2_col_r = (I_full // 2) // 4
        for row in range(H):
            for r in range(4):
                w_slice = parsed[r]["layers.0.ffn.experts.0.w2.weight"][2]
                recon_w2_w.extend(w_slice[row * w2_col_r : (row + 1) * w2_col_r])
                s_slice = parsed[r]["layers.0.ffn.experts.0.w2.scale"][2]
                recon_w2_s.extend(s_slice[row : row + 1])
        assert bytes(recon_w2_w) == e_w2_w, "w2.weight col-shard reconstruction mismatch!"
        assert bytes(recon_w2_s) == e_w2_s, "w2.scale col-shard reconstruction mismatch!"

        # B. Test --shard-embed option (+0.993 GiB/rank ShardedEmbed)
        pack_se_dir = os.path.join(td, "pack_shard_embed")
        pm.pack_all_ranks(model_dir, pack_se_dir, world_size=4, shard_embed=True, verbose=False)
        parsed_se = [_read_ds41_tensors(os.path.join(pack_se_dir, f"rank{r}.ds41")) for r in range(4)]
        for r in range(4):
            assert parsed_se[r]["embed.weight"][1] == [V // 4, H]
        assert b"".join(parsed_se[r]["embed.weight"][2] for r in range(4)) == embed_b

        # C. Test export_aux_tables_1214.py: --cert-int8, --svd, --split-engram
        aux_dir = os.path.join(td, "aux")
        cert_m = aux.export_cert_int8_heads(model_dir, aux_dir, world_size=4, verbose=False)
        assert cert_m["vocab_total"] == V and cert_m["vocab_local"] == V // 4

        # Verify NumPy vs pure-Python bit-exactness on cert_int8 chunk quantizer
        if aux._HAS_NUMPY:
            n_w, n_sc, n_wn, n_bd, _, _ = aux._cert_int8_quantize_chunk_numpy(head_b, V, H)
            p_w, p_sc, p_wn, p_bd, _, _ = aux._cert_int8_quantize_chunk_py(head_b, V, H)
            assert n_w == p_w, "cert_int8 W_int8 NumPy vs Python mismatch!"
            assert n_sc.tobytes() == p_sc, "cert_int8 row_scale NumPy vs Python mismatch!"
            assert n_wn.tobytes() == p_wn, "cert_int8 row_wnorm NumPy vs Python mismatch!"
            assert n_bd.tobytes() == p_bd, "cert_int8 row_bound NumPy vs Python mismatch!"

        # Verify certified Cauchy-Schwarz bound holds for every vocab row!
        q_vec = [math.sin(d * 0.31) * 1.5 for d in range(H)]
        q_norm = math.sqrt(sum(x * x for x in q_vec))
        for r in range(4):
            p = os.path.join(aux_dir, f"ds41_cert_int8_head_rank{r}.bin")
            with open(p, "rb") as f:
                hdr = struct.unpack(aux.CERT_INT8_HDR_FMT, f.read(aux.CERT_INT8_HDR_SIZE))
                (magic, ver, rk, ws, vt, vl, voff, hdim, _, w_off, sc_off, wn_off, bd_off, tot_b, sha, _) = hdr
                assert magic == aux.CERT_INT8_MAGIC and ver == 1 and rk == r and vl == V // 4 and voff == r * (V // 4)
                assert tot_b % 65536 == 0 and os.path.getsize(p) == tot_b
                f.seek(w_off); w_i8 = f.read(vl * hdim)
                f.seek(sc_off); sc_b = f.read(vl * 4)
                f.seek(wn_off); wn_b = f.read(vl * 4)
                f.seek(bd_off); bd_b = f.read(vl * 4)
                assert hashlib.sha256(w_i8 + sc_b + wn_b + bd_b).digest() == sha
                for lv in range(vl):
                    gv = voff + lv
                    sc = struct.unpack_from("<f", sc_b, lv * 4)[0]
                    bd = struct.unpack_from("<f", bd_b, lv * 4)[0]
                    dot_bf16 = 0.0
                    dot_i8 = 0.0
                    for d in range(H):
                        b16 = struct.unpack_from("<H", head_b, (gv * H + d) * 2)[0]
                        wf = struct.unpack("<f", struct.pack("<I", b16 << 16))[0]
                        qi = struct.unpack_from("<b", w_i8, lv * H + d)[0]
                        dot_bf16 += wf * q_vec[d]
                        dot_i8 += float(qi) * q_vec[d]
                    err = abs(dot_bf16 - dot_i8 * sc)
                    assert err <= q_norm * bd, f"Cert INT8 bound violated at row {gv}: err={err} > {q_norm * bd}"

        # D. Test Rank-R SVD drafter head export
        svd_m = aux.export_dspark_svd256(model_dir, aux_dir, world_size=4, rank_svd=16, oversample=4, verbose=False)
        svd_path = os.path.join(aux_dir, svd_m["filename"])
        with open(svd_path, "rb") as f:
            shdr = struct.unpack(aux.SVD256_HDR_FMT, f.read(aux.SVD256_HDR_SIZE))
            smagic, sver, sv, sh_d, sr, sws, vt_off, uq_off, usc_off, stot, ssha, _ = shdr
            assert smagic == aux.SVD256_MAGIC and sver == 1 and sv == V and sh_d == H and sr == 16
            assert stot % 65536 == 0 and os.path.getsize(svd_path) == stot
            f.seek(vt_off); vt_b = f.read(sr * sh_d * 2)
            f.seek(uq_off); uq_b = f.read(sv * sr)
            f.seek(usc_off); usc_b = f.read(sv * 4)
            assert hashlib.sha256(vt_b + uq_b + usc_b).digest() == ssha

        # E. Test TP4 Engram Shard Splitter (including non-divisible L14 = 101 rows!)
        eng_m = aux.split_engram_shards(model_dir, aux_dir, world_size=4, engram_layers=(1, 14), chunk_mib=1, verbose=False)
        assert eng_m["row_bytes"] == 264 and eng_m["rows_per_page"] == 15 and eng_m["page_pad_bytes"] == 136
        assert eng_m["layers"]["1"]["part_rows"] == 30
        assert eng_m["layers"]["14"]["part_rows"] == 26  # ceil(101 / 4) = 26 -> ranks get 26, 26, 26, 23!
        assert [r["local_rows"] for r in eng_m["layers"]["14"]["ranks"]] == [26, 26, 26, 23]

        for lid, orig_w, orig_s, total_rows in ((1, l1_w, l1_s, l1_rows), (14, l14_w, l14_s, l14_rows)):
            lmeta = eng_m["layers"][str(lid)]
            part_rows = lmeta["part_rows"]
            # Check file SHA-256 and 136B zero page padding on every rank shard
            for rinfo in lmeta["ranks"]:
                epath = os.path.join(aux_dir, rinfo["filename"])
                raw_file = open(epath, "rb").read()
                assert len(raw_file) == rinfo["file_bytes"] and len(raw_file) % 4096 == 0
                assert hashlib.sha256(raw_file).hexdigest() == rinfo["sha256"]
                for p_idx in range(rinfo["num_pages"]):
                    pad_slice = raw_file[p_idx * 4096 + 3960 : (p_idx + 1) * 4096]
                    assert pad_slice == b"\x00" * 136, f"Non-zero page pad in {rinfo['filename']} page {p_idx}"

            # Recover EVERY global row via exact owner = g // part_rows, local = g - owner * part_rows!
            for g in range(total_rows):
                owner = g // part_rows
                local = g - owner * part_rows
                epath = os.path.join(aux_dir, f"engram_L{lid}_rank{owner}.bin")
                rw, rs = aux.unpack_engram_row_from_packed4k(epath, local, eng_dim, eng_sc)
                assert rw == orig_w[g * eng_dim : (g + 1) * eng_dim], f"L{lid} weight mismatch at row {g}"
                assert rs == orig_s[g * eng_sc : (g + 1) * eng_sc], f"L{lid} scale mismatch at row {g}"


def test_tp6_pack_and_aux_end_to_end():
    """Verify TP6 packing with 64-aligned uneven vocab split, MoE/6 sharding, cert-int8, and Engram."""
    # Exact 129280 vocab partitioning check matching ds41_config.h
    ranges_4 = [pm.vocab_row_range(129280, r, 4) for r in range(4)]
    assert [r1 - r0 for r0, r1 in ranges_4] == [32320, 32320, 32320, 32320]
    ranges_6 = [pm.vocab_row_range(129280, r, 6) for r in range(6)]
    assert [r1 - r0 for r0, r1 in ranges_6] == [21568, 21568, 21568, 21568, 21504, 21504]
    assert ranges_6[0][0] == 0 and ranges_6[-1][1] == 129280
    for i in range(5):
        assert ranges_6[i][1] == ranges_6[i + 1][0]

    with tempfile.TemporaryDirectory(prefix="ds41_tp6_test_") as td:
        model_dir = os.path.join(td, "model")
        pack_dir = os.path.join(td, "pack_tp6")
        aux_dir = os.path.join(td, "aux_tp6")
        os.makedirs(model_dir, exist_ok=True)

        # V=256 is NOT divisible by 6 (256 % 6 == 4; 32-aligned -> [64,64,32,32,32,32])
        V, H, I_full = 256, 32, 24
        embed_b = bytes(((i * 37 + 5) & 0xFF) for i in range(V * H * 2))
        head_vals = [struct.pack("<H", 0x3D80 + ((r * 13 + c * 7) % 128)) for r in range(V) for c in range(H)]
        head_b = b"".join(head_vals)
        w1_b = bytes(((i * 19 + 3) & 0xFF) for i in range(I_full * (H // 2)))
        w1_s = bytes((120 + (i % 3)) for i in range(I_full * (H // 32)))
        w2_b = bytes(((i * 29 + 11) & 0xFF) for i in range(H * (I_full // 2)))
        w2_s = bytes((118 + (i % 2)) for i in range(H * 6))  # 6 scale cols -> 1/rank for TP6
        l1_rows, l14_rows, eng_dim, eng_sc = 120, 101, 256, 8
        l1_w = bytes(((i * 41 + 9) & 0xFF) for i in range(l1_rows * eng_dim))
        l1_s = bytes((124 + (i % 3)) for i in range(l1_rows * eng_sc))
        l14_w = bytes(((i * 43 + 7) & 0xFF) for i in range(l14_rows * eng_dim))
        l14_s = bytes((122 + (i % 3)) for i in range(l14_rows * eng_sc))

        s1 = "model-00001-of-00003.safetensors"
        s2 = "model-00002-of-00003.safetensors"
        s3 = "model-00003-of-00003.safetensors"
        _write_safetensors(
            os.path.join(model_dir, s1),
            {
                "embed.weight": ("BF16", [V, H], embed_b),
                "head.weight": ("BF16", [V, H], head_b),
            },
        )
        _write_safetensors(
            os.path.join(model_dir, s2),
            {
                "layers.0.ffn.experts.0.w1.weight": ("I8", [I_full, H // 2], w1_b),
                "layers.0.ffn.experts.0.w1.scale": ("F8_E8M0", [I_full, H // 32], w1_s),
                "layers.0.ffn.experts.0.w2.weight": ("I8", [H, I_full // 2], w2_b),
                "layers.0.ffn.experts.0.w2.scale": ("F8_E8M0", [H, 6], w2_s),
            },
        )
        _write_safetensors(
            os.path.join(model_dir, s3),
            {
                "layers.1.engram.embed.weight": ("F8_E4M3", [l1_rows, eng_dim], l1_w),
                "layers.1.engram.embed.scale": ("F8_E8M0", [l1_rows, eng_sc], l1_s),
                "layers.14.engram.embed.weight": ("F8_E4M3", [l14_rows, eng_dim], l14_w),
                "layers.14.engram.embed.scale": ("F8_E8M0", [l14_rows, eng_sc], l14_s),
            },
        )
        wm = {
            "embed.weight": s1,
            "head.weight": s1,
            "layers.0.ffn.experts.0.w1.weight": s2,
            "layers.0.ffn.experts.0.w1.scale": s2,
            "layers.0.ffn.experts.0.w2.weight": s2,
            "layers.0.ffn.experts.0.w2.scale": s2,
            "layers.1.engram.embed.weight": s3,
            "layers.1.engram.embed.scale": s3,
            "layers.14.engram.embed.weight": s3,
            "layers.14.engram.embed.scale": s3,
        }
        with open(os.path.join(model_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)

        # Pack all 6 ranks (with --shard-embed too)
        res = pm.pack_all_ranks(model_dir, pack_dir, world_size=6, shard_embed=True, verbose=False)
        assert res["manifest"]["world_size"] == 6 and len(res["manifest"]["ranks"]) == 6
        head_reconstructed = bytearray()
        embed_reconstructed = bytearray()
        parsed = [_read_ds41_tensors(os.path.join(pack_dir, f"rank{r}.ds41")) for r in range(6)]
        for r in range(6):
            exp_r0, exp_r1 = pm.vocab_row_range(V, r, 6)
            assert parsed[r]["head.weight"][1] == [exp_r1 - exp_r0, H]
            assert parsed[r]["embed.weight"][1] == [exp_r1 - exp_r0, H]
            assert parsed[r]["layers.0.ffn.experts.0.w1.weight"][1] == [I_full // 6, H // 2]
            assert parsed[r]["layers.0.ffn.experts.0.w2.weight"][1] == [H, (I_full // 2) // 6]
            head_reconstructed.extend(parsed[r]["head.weight"][2])
            embed_reconstructed.extend(parsed[r]["embed.weight"][2])
        assert bytes(head_reconstructed) == head_b
        assert bytes(embed_reconstructed) == embed_b

        # Certified INT8 head export for TP6 (uneven 32-aligned shards)
        cert_m = aux.export_cert_int8_heads(model_dir, aux_dir, world_size=6, chunk_rows=16, verbose=False)
        assert cert_m["world_size"] == 6 and cert_m["vocab_total"] == V and len(cert_m["ranks"]) == 6
        covered = 0
        for r in range(6):
            rinfo = cert_m["ranks"][r]
            exp_r0, exp_r1 = pm.vocab_row_range(V, r, 6)
            assert rinfo["vocab_offset"] == exp_r0 and rinfo["vocab_local"] == exp_r1 - exp_r0
            covered += rinfo["vocab_local"]
            cpath = os.path.join(aux_dir, rinfo["filename"])
            with open(cpath, "rb") as f:
                chdr = struct.unpack(aux.CERT_INT8_HDR_FMT, f.read(aux.CERT_INT8_HDR_SIZE))
                _, _, cr, cws, cv, cvl, cvoff, cd, _, w_off, sc_off, wn_off, bd_off, ctot, csha, _ = chdr
                assert cr == r and cws == 6 and cv == V and cvl == exp_r1 - exp_r0 and cvoff == exp_r0 and cd == H
                assert ctot % 65536 == 0 and os.path.getsize(cpath) == ctot
                f.seek(w_off); wi = f.read(cvl * cd)
                f.seek(sc_off); sc = f.read(cvl * 4)
                f.seek(wn_off); wn = f.read(cvl * 4)
                f.seek(bd_off); bd = f.read(cvl * 4)
                assert hashlib.sha256(wi + sc + wn + bd).digest() == csha
        assert covered == V

        # Engram split for TP6
        eng_m = aux.split_engram_shards(model_dir, aux_dir, world_size=6, engram_layers=(1, 14), chunk_mib=1, verbose=False)
        assert eng_m["world_size"] == 6
        assert [r["local_rows"] for r in eng_m["layers"]["1"]["ranks"]] == [20, 20, 20, 20, 20, 20]
        assert [r["local_rows"] for r in eng_m["layers"]["14"]["ranks"]] == [17, 17, 17, 17, 17, 16]


def test_unknown_dtype():
    with tempfile.TemporaryDirectory() as directory:
        shard = "model.safetensors"
        _write_safetensors(os.path.join(directory, shard), {"norm.weight": ("UNKNOWN", [1], b"x")})
        try:
            pm._prescan_shards(directory, {shard: ["norm.weight"]}, 4, False, False)
        except ValueError as exc:
            assert all(detail in str(exc) for detail in ("UNKNOWN", "norm.weight", shard))
        else:
            raise AssertionError("Prescan accepted an unknown dtype")


def main():
    test_unknown_dtype()
    test_tp6_pack_and_aux_end_to_end()
    raw_scale = test_scale_hybrid_and_numpy_parity()

    # Verify 1214 co-sharded ViT detector
    wm_1017 = {
        "vision.blocks.0.norm1.weight": "model-00001-of-00048.safetensors",
        "layers.0.attn_norm.weight": "model-00003-of-00048.safetensors",
    }
    wm_1214 = {
        "vision.blocks.0.norm1.weight": "model-00003-of-00048.safetensors",
        "layers.0.attn_norm.weight": "model-00003-of-00048.safetensors",
    }
    assert not dp.detect_1214_cosharded_vit(wm_1017)
    assert dp.detect_1214_cosharded_vit(wm_1214)

    build_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build")
    os.makedirs(build_dir, exist_ok=True)
    test_streaming_writer_byte_exact(raw_scale, build_dir)
    test_pack_model_and_aux_tables_e2e(build_dir)

    print(
        f"[PASS] test_pack_roundtrip.py (numpy={dp._HAS_NUMPY}): "
        "hybrid scales + StreamingPackWriter byte-exact + pack_model_1214 --all-ranks/--shard-embed + "
        "export_aux_tables_1214 (cert-int8, svd, split-engram 4KiB) ALL PASSED!"
    )


if __name__ == "__main__":
    main()
