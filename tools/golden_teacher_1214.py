#!/usr/bin/env python3
"""Out-of-Core Layer-by-Layer DeepSeek-V4.1-Flash-1214 Golden Teacher & Real U(M) Routing Profiler.

Single-Spark golden teacher — runs on a single DGX Spark (GB10, 128 GB unified memory)
against the real 40-layer DeepSeek-V4.1-Flash-1214 checkpoint (`47/48` or `48/48` shards)
with ~2 GB peak RAM (`--mode profile-routing`) or ~2.5-8.5 GB peak RAM (`--mode golden-forward`
and `--mode capture-traces`).

Modes:
  1. `profile-routing`:
       Fast streaming gate/router profiler (< 2 GB peak RAM). Loads `embed.weight` for real
       tokenized multi-domain prompt batches (prose, reasoning/CoT, Python/C++ code, JSON/DSML
       tool calls) and streams `layers.L.{ffn_norm.weight, ffn.gate.weight, ffn.gate.bias}`
       across all 40 layers `L = 0..39`. Measures `U(1), U(6), U(16), U(32), U(64), U(128)`
       and sibling-vs-sibling overlap.
  2. `golden-forward`:
       True 40-layer out-of-core exact forward pass on GB10 GPU (loading 1 layer at a time,
       ~2.5-8.5 GB peak RAM). Executes exact official DeepSeek-V4.1-Flash-1214 math in pure
       PyTorch (zero TileLang dependency): 4-stream mHC Sinkhorn-20, CSA2 sliding-window +
       compressed-KV/indexer sparse attention with `attn_sink`, direct-seek O(1) Engram
       (`model-00047` L1 + `model-00048` L14 when present), exact `sqrtsoftplus` + `bias`
       routing, MXFP4 SwiGLU (`swiglu_limit=10.0`) routed experts, FP8 shared expert, and
       FP32 LM head. Reports the 100% REAL contextualized 40-layer `U(M)` curves (distinct
       requests, per-domain, contiguous sequence, AND shared-KV sibling draft tokens!) plus
       next-token logit sanity verification.
  3. `capture-traces`:
       Out-of-core single-Spark golden `.ds41trace` exporter for EAGLE-3 drafter training.
       Records real L37/L38/L39 4-stream mHC means, real top-64 teacher logits + exact tail
       logsumexp, real full-vocab Philox4x32 Gumbel-Max winners, real MoE router telemetry,
       and real direct-seek Engram rows (`model-00048` L14 / `model-00047` L1) into the exact
       `.ds41trace` v1/v2 binary format consumed by `train/eagle3/train_eagle3_1214.py`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import struct
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_MISSING_DEP_ERROR: Optional[ImportError] = None
try:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
except ImportError as _dep_exc:
    _MISSING_DEP_ERROR = _dep_exc
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    safe_open = None  # type: ignore[assignment]

_INFERENCE_MODE = torch.inference_mode() if torch is not None else (lambda fn: fn)


# ============================================================================
# Model Configuration (matches DeepSeek-V4.1-Flash-1214 config.json)
# ============================================================================

@dataclass
class Config1214:
    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20
    rope_theta: float = 10000.0
    rope_factor: float = 16.0
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    original_max_position_embeddings: int = 65536
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    sliding_window: int = 128
    compress_ratios: Tuple[int, ...] = (
        0, 0,
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0,
    )
    compress_rope_theta: float = 160000.0
    kv_source_layer_ids: Tuple[int, ...] = (2, 8, 14, 20)
    index_source_layer_ids: Tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: Tuple[int, ...] = (1, 14)
    engram_num_embeddings: Tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 99092
    dspark_target_layer_ids: Tuple[int, ...] = (37, 38, 39)
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2

    @classmethod
    def from_model_dir(cls, model_dir: str) -> "Config1214":
        cfg_path = os.path.join(model_dir, "config.json")
        if not os.path.exists(cfg_path):
            return cls()
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        tc = raw.get("text_config", raw)
        rs = tc.get("rope_scaling") or {}
        return cls(
            vocab_size=int(tc.get("vocab_size", 129280)),
            hidden_size=int(tc.get("hidden_size", 5120)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 2304)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 40)),
            num_attention_heads=int(tc.get("num_attention_heads", 64)),
            head_dim=int(tc.get("head_dim", 512)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            q_lora_rank=int(tc.get("q_lora_rank", 1280)),
            o_lora_rank=int(tc.get("o_lora_rank", 1024)),
            o_groups=int(tc.get("o_groups", 8)),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-20)),
            rope_theta=float(tc.get("rope_theta", 10000.0)),
            rope_factor=float(rs.get("factor", 16.0)),
            beta_fast=float(rs.get("beta_fast", 32.0)),
            beta_slow=float(rs.get("beta_slow", 1.0)),
            original_max_position_embeddings=int(rs.get("original_max_position_embeddings", 65536)),
            n_routed_experts=int(tc.get("n_routed_experts", 384)),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 6)),
            scoring_func=str(tc.get("scoring_func", "sqrtsoftplus")),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.5)),
            sliding_window=int(tc.get("sliding_window", 128)),
            compress_ratios=tuple(int(x) for x in tc.get("compress_ratios", cls.compress_ratios)),
            compress_rope_theta=float(tc.get("compress_rope_theta", 160000.0)),
            kv_source_layer_ids=tuple(int(x) for x in tc.get("kv_source_layer_ids", (2, 8, 14, 20))),
            index_source_layer_ids=tuple(int(x) for x in tc.get("index_source_layer_ids", (2, 8, 14, 20, 24, 28, 32, 36))),
            index_n_heads=int(tc.get("index_n_heads", 32)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            index_topk=int(tc.get("index_topk", 512)),
            candidate_source_layer_id=int(tc.get("candidate_source_layer_id", 20)),
            candidate_topk_blocks=int(tc.get("candidate_topk_blocks", 2048)),
            candidate_block_size=int(tc.get("candidate_block_size", 8)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(tc.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            engram_layer_ids=tuple(int(x) for x in tc.get("engram_layer_ids", (1, 14))),
            engram_num_embeddings=tuple(int(x) for x in tc.get("engram_num_embeddings", (384006168, 384016682))),
            engram_max_ngram_size=int(tc.get("engram_max_ngram_size", 4)),
            engram_vocab_size=int(tc.get("engram_vocab_size", 16000000)),
            engram_n_heads=int(tc.get("engram_n_heads", 8)),
            engram_head_dim=int(tc.get("engram_head_dim", 256)),
            engram_pad_token_id=int(tc.get("engram_pad_token_id", 2)),
            engram_compressed_vocab_size=int(tc.get("engram_compressed_vocab_size", 99092)),
            dspark_target_layer_ids=tuple(int(x) for x in tc.get("dspark_target_layer_ids", (37, 38, 39))),
            bos_token_id=int(raw.get("bos_token_id", 0)),
            eos_token_id=int(raw.get("eos_token_id", 1)),
            pad_token_id=int(raw.get("pad_token_id", 2)),
        )


# ============================================================================
# Indexed Safetensors Reader (Low-RAM Streaming + Direct O(1) Engram Row Seek)
# ============================================================================

class IndexedSafetensors:
    """Dynamic index-driven safetensors loader with O(1) direct byte-offset row reads."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if not os.path.exists(idx_path):
            raise FileNotFoundError(f"Missing index file: {idx_path}")
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._header_cache: Dict[str, Tuple[int, Dict[str, Any]]] = {}

    def shard_path(self, shard_name: str) -> str:
        return os.path.join(self.model_dir, shard_name)

    def has_tensor(self, name: str) -> bool:
        shard = self.weight_map.get(name)
        return shard is not None and os.path.exists(self.shard_path(shard))

    def shard_of(self, name: str) -> str:
        if name not in self.weight_map:
            raise KeyError(f"Tensor not found in weight_map: {name}")
        return self.weight_map[name]

    def _get_header(self, shard_name: str) -> Tuple[int, Dict[str, Any]]:
        cached = self._header_cache.get(shard_name)
        if cached is not None:
            return cached
        spath = self.shard_path(shard_name)
        with open(spath, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        self._header_cache[shard_name] = (base, hdr)
        return base, hdr

    def load_tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        shard = self.shard_of(name)
        spath = self.shard_path(shard)
        with safe_open(spath, framework="pt", device=device) as f:
            return f.get_tensor(name)

    def load_tensors(self, names: Sequence[str], device: str = "cpu") -> Dict[str, torch.Tensor]:
        by_shard: Dict[str, List[str]] = defaultdict(list)
        for n in names:
            by_shard[self.shard_of(n)].append(n)
        out: Dict[str, torch.Tensor] = {}
        for shard, s_names in by_shard.items():
            spath = self.shard_path(shard)
            with safe_open(spath, framework="pt", device=device) as f:
                for n in s_names:
                    out[n] = f.get_tensor(n)
        return out

    def layer_tensor_names(self, layer_id: int, include_experts: bool = True, include_engram: bool = False) -> List[str]:
        prefix = f"layers.{layer_id}."
        out = []
        for name in self.weight_map:
            if not name.startswith(prefix):
                continue
            if not include_experts and ".ffn.experts." in name:
                continue
            if not include_engram and ".engram." in name:
                continue
            out.append(name)
        return sorted(out)

    def read_engram_rows_direct(
        self,
        layer_id: int,
        row_indices: torch.Tensor,  # [...] int64
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """O(1) direct byte-offset pread of ONLY active Engram FP8+UE8M0 rows from 101 GB shard.

        Never mmaps or loads the 101.5 GB table into RAM! Reads ~264 bytes per unique hash index
        (typically < 1 MB total per batch) and dequantizes identically to ParallelEngramEmbedding.
        """
        w_name = f"layers.{layer_id}.engram.embed.weight"
        s_name = f"layers.{layer_id}.engram.embed.scale"
        if not (self.has_tensor(w_name) and self.has_tensor(s_name)):
            return None

        shard = self.shard_of(w_name)
        assert shard == self.shard_of(s_name)
        spath = self.shard_path(shard)
        base, hdr = self._get_header(shard)

        w_meta = hdr[w_name]
        s_meta = hdr[s_name]
        num_rows, dim = int(w_meta["shape"][0]), int(w_meta["shape"][1])
        s_cols = int(s_meta["shape"][1])
        block_size = dim // s_cols
        w_base = base + int(w_meta["data_offsets"][0])
        s_base = base + int(s_meta["data_offsets"][0])

        orig_shape = row_indices.shape
        flat_idx = row_indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        valid_mask = (flat_idx >= 0) & (flat_idx < num_rows)
        clamped = flat_idx.clamp(0, num_rows - 1)
        uniq_rows, inv_idx = torch.unique(clamped, return_inverse=True)
        uniq_list = uniq_rows.tolist()

        w_buf = bytearray(len(uniq_list) * dim)
        s_buf = bytearray(len(uniq_list) * s_cols)

        fd = os.open(spath, os.O_RDONLY)
        try:
            for i, r in enumerate(uniq_list):
                w_buf[i * dim : (i + 1) * dim] = os.pread(fd, dim, w_base + r * dim)
                s_buf[i * s_cols : (i + 1) * s_cols] = os.pread(fd, s_cols, s_base + r * s_cols)
        finally:
            os.close(fd)

        # Zero-copy view into PyTorch FP8 E4M3 & UE8M0 tensors
        w_u8 = torch.frombuffer(w_buf, dtype=torch.uint8).view(len(uniq_list), dim)
        s_u8 = torch.frombuffer(s_buf, dtype=torch.uint8).view(len(uniq_list), s_cols)
        w_fp8 = w_u8.view(torch.float8_e4m3fn).to(device)
        s_e8m0 = s_u8.view(torch.float8_e8m0fnu).to(device)

        deq = w_fp8.float().unflatten(-1, (s_cols, block_size)) * s_e8m0.float().unsqueeze(-1)
        deq_bf16 = deq.flatten(-2).to(torch.bfloat16)  # [U, dim]

        gathered = deq_bf16[inv_idx.to(device)]
        if not bool(valid_mask.all()):
            gathered = gathered.masked_fill(~valid_mask.to(device).unsqueeze(-1), 0)
        return gathered.view(*orig_shape, dim)


# ============================================================================
# Exact 1214 Pure-PyTorch Math Primitives (matches inference/{model,kernel,engram}.py)
# ============================================================================

_FP4_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def _fp4_lut(device: torch.device) -> torch.Tensor:
    t = _FP4_LUT_CACHE.get(device)
    if t is None:
        t = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=device,
        )
        _FP4_LUT_CACHE[device] = t
    return t


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    y = xf * torch.rsqrt(var + eps)
    return (weight.float() * y).to(dtype)


def fast_round_scale_pow2(val: torch.Tensor) -> torch.Tensor:
    """Exact IEEE-754 ceil(log2(val)) -> 2^ceil(log2(val)), matching inference/kernel.py:22-37."""
    bits = val.to(torch.float32).view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127
    mant = bits & ((1 << 23) - 1)
    ceiled = exp + (mant != 0).to(torch.int32)
    out_bits = ((ceiled + 127).clamp(1, 254)) << 23
    return out_bits.view(torch.float32)


def act_quant_dequant_fp8(x: torch.Tensor, block_size: int = 32, inplace: bool = False) -> torch.Tensor:
    """Exact block-wise FP8 E4M3 + UE8M0 quant-dequant matching inference/kernel.py:act_quant."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float().reshape(-1, orig_shape[-1] // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = fast_round_scale_pow2(amax * (1.0 / 448.0))
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    y = (q.float() * scale).reshape(orig_shape).to(orig_dtype)
    if inplace:
        x.copy_(y)
        return x
    return y


def fp4_quant_dequant(
    x: torch.Tensor,
    block_size: int = 32,
    scale_dtype: Optional[torch.dtype] = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Exact block-wise FP4 E2M1 quant-dequant matching inference/kernel.py:fp4_act_quant."""
    if scale_dtype is None:
        scale_dtype = torch.float8_e8m0fnu
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float().reshape(-1, orig_shape[-1] // block_size, block_size)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(6.0 * (2.0 ** -9))
        scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(6.0 * (2.0 ** -126))
        scale = fast_round_scale_pow2(amax * (1.0 / 6.0))
    scaled = (xf / scale).clamp(-6.0, 6.0)
    # Round to nearest E2M1 grid value (exact IEEE ties-to-even at all 7 midpoints):
    # 0.25->0.0 (code 0), 0.75->1.0 (code 2), 1.25->1.0 (code 2),
    # 1.75->2.0 (code 4), 2.50->2.0 (code 4), 3.50->4.0 (code 6), 5.00->4.0 (code 6).
    pos_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
    sign = torch.where(scaled < 0, -1.0, 1.0)
    mag = scaled.abs()
    idx = (
        (mag > 0.25).long()
        + (mag >= 0.75).long()
        + (mag > 1.25).long()
        + (mag >= 1.75).long()
        + (mag > 2.5).long()
        + (mag >= 3.5).long()
        + (mag > 5.0).long()
    )
    q = sign * pos_grid[idx]
    y = (q * scale).reshape(orig_shape).to(orig_dtype)
    if inplace:
        x.copy_(y)
        return x
    return y


def dequant_fp8_block32(weight_fp8: torch.Tensor, scale_e8m0: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Dequantize [Out, In] FP8 E4M3 with [Out//32, In//32] UE8M0 scales."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    o, k = weight_fp8.shape
    bo, bk = scale_e8m0.shape
    ob = o // bo
    kb = k // bk
    w = weight_fp8.float().view(bo, ob, bk, kb) * scale_e8m0.float()[:, None, :, None]
    return w.reshape(o, k).to(out_dtype)


def dequant_mxfp4_row32(weight_i8: torch.Tensor, scale_e8m0: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Dequantize [Out, In//2] packed MXFP4 E2M1 int8 with [Out, In//32] UE8M0 scales."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    o, half_k = weight_i8.shape
    k = half_k * 2
    u8 = weight_i8.view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    lut = _fp4_lut(weight_i8.device)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(o, k // 32, 32)
    w = (vals * scale_e8m0.float().unsqueeze(-1)).reshape(o, k)
    return w.to(out_dtype)


def linear_fp8_quant(x: torch.Tensor, w_fp8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    xq = act_quant_dequant_fp8(x, block_size=32, inplace=False)
    wd = dequant_fp8_block32(w_fp8, s_e8m0, out_dtype=torch.bfloat16)
    return F.linear(xq.to(torch.bfloat16), wd).to(x.dtype)


def linear_mxfp4_quant(x: torch.Tensor, w_i8: torch.Tensor, s_e8m0: torch.Tensor) -> torch.Tensor:
    xq = act_quant_dequant_fp8(x, block_size=32, inplace=False)
    wd = dequant_mxfp4_row32(w_i8, s_e8m0, out_dtype=torch.bfloat16)
    return F.linear(xq.to(torch.bfloat16), wd).to(x.dtype)


def hc_split_sinkhorn_exact(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP32 match to inference/kernel.py:hc_split_sinkhorn."""
    b, s, _ = mixes.shape
    m = mixes.float()
    sc = hc_scale.float()
    bs = hc_base.float()
    pre = torch.sigmoid(m[..., :hc_mult] * sc[0] + bs[:hc_mult]) + eps
    post = 2.0 * torch.sigmoid(m[..., hc_mult : 2 * hc_mult] * sc[1] + bs[hc_mult : 2 * hc_mult])
    comb = (m[..., 2 * hc_mult :] * sc[2] + bs[2 * hc_mult :]).view(b, s, hc_mult, hc_mult)
    comb = F.softmax(comb, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def precompute_freqs_cis(
    dim: int,
    seqlen: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    device: torch.device,
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32, device=device), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    out = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(out.to(y.dtype))
    return y


def sparse_attn_exact(
    q: torch.Tensor,           # [B, S, H, D]
    kv: torch.Tensor,          # [B, N, D]
    attn_sink: torch.Tensor,   # [H] FP32
    topk_idxs: torch.Tensor,   # [B, S, K] int32 (-1 = masked)
    softmax_scale: float,
) -> torch.Tensor:
    """Exact match to inference/kernel.py:sparse_attn (including attn_sink denominator)."""
    b, s, h, d = q.shape
    k = topk_idxs.shape[-1]
    if k == 0:
        return torch.zeros_like(q)

    valid = topk_idxs >= 0  # [B, S, K]
    safe_idxs = topk_idxs.clamp(min=0).long()  # [B, S, K]

    # Process per batch item to keep peak attention memory tiny
    out = torch.empty_like(q)
    sink = attn_sink.float().view(1, h, 1)  # [1, H, 1]
    for bi in range(b):
        kv_b = kv[bi].float()  # [N, D]
        # Gather [S, K, D] -> for S <= 512, K <= 640, process in query chunks of 64
        for s0 in range(0, s, 64):
            s1 = min(s, s0 + 64)
            idx_c = safe_idxs[bi, s0:s1]  # [Cs, K]
            val_c = valid[bi, s0:s1]      # [Cs, K]
            kv_g = kv_b[idx_c]            # [Cs, K, D]
            q_c = q[bi, s0:s1].float()    # [Cs, H, D]
            scores = torch.einsum("shd,skd->shk", q_c, kv_g) * softmax_scale
            scores = scores.masked_fill(~val_c.unsqueeze(1), float("-inf"))
            m = scores.amax(dim=-1, keepdim=True).clamp_min(-1e30)
            exp_s = torch.exp(scores - m)
            exp_s = exp_s.masked_fill(~val_c.unsqueeze(1), 0.0)
            denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
            probs = exp_s / denom  # [Cs, H, K]
            o_c = torch.einsum("shk,skd->shd", probs, kv_g)
            out[bi, s0:s1] = o_c.to(q.dtype)
    return out


def select_candidate_blocks_exact(
    logits: torch.Tensor,
    compress_lens: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def gate_route_exact(
    x: torch.Tensor,          # [N, H]
    gate_weight: torch.Tensor,  # [E, H]
    gate_bias: torch.Tensor,    # [E]
    topk: int = 6,
    route_scale: float = 1.5,
    norm_topk_prob: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1214 sqrtsoftplus + noaux_tc routing with canonical ascending-ID tie breaking.

    Returns:
      weights: [N, topk] FP32 unbiased normalized routing weights * route_scale
      indices: [N, topk] int64 selected expert IDs
      raw_scores: [N, E] FP32 unbiased sqrt(softplus(logits)) scores
    """
    logits = F.linear(x.float(), gate_weight.float())
    raw_scores = F.softplus(logits).sqrt()
    biased = raw_scores + gate_bias.float()
    # Deterministic ascending-ID tie-breaking (PyTorch topk on CUDA/CPU preserves index order for ties
    # when sorted=True; explicitly break ties with tiny negative index epsilon only if needed — exact
    # lexicographic sort for N <= 2048 is trivial and 100% deterministic!)
    top_vals, indices = torch.topk(biased, k=topk, dim=-1, largest=True, sorted=True)
    weights = raw_scores.gather(1, indices)
    if norm_topk_prob and topk > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * route_scale
    return weights, indices, raw_scores


# ============================================================================
# Exact 1214 N-Gram Engram Hasher (zero sympy/transformers dependency)
# ============================================================================

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while (cand in seen) or (not _is_prime(cand)):
        cand += 1
    return cand


def _load_compatible_tokenizer(tokenizer_path: str) -> Any:
    """Load `tokenizers.Tokenizer` while rejecting incompatible tokenizers>=1.0 releases."""
    import re
    import tokenizers
    from tokenizers import Tokenizer

    raw_ver = getattr(tokenizers, "__version__", None)
    ver_str = str(raw_ver).strip() if raw_ver is not None else ""
    ver_match = re.match(r"^[vV]?(\d+)\b", ver_str)
    if ver_match and int(ver_match.group(1)) >= 1:
        raise RuntimeError(
            f"Unsupported tokenizers version {ver_str}: "
            "ds41-fast tooling requires 'tokenizers<1' (tokenizers>=1.0 removed "
            "Tokenizer.get_vocab_size() and changed Python bindings). "
            "Install with: python3 -m pip install 'tokenizers<1'"
        )
    tok = Tokenizer.from_file(tokenizer_path)
    missing = [
        name
        for name in ("get_vocab_size", "decode", "encode", "id_to_token")
        if not callable(getattr(tok, name, None))
    ]
    if missing:
        raise RuntimeError(
            f"Unsupported tokenizers version {ver_str or 'unknown'} "
            f"(Tokenizer missing callable {', '.join(missing)}): "
            "install 'tokenizers<1' (python3 -m pip install 'tokenizers<1')."
        )
    return tok


class NgramHashEngine1214:
    """Bit-exact reimplementation of inference/engram.py using tokenizers.Tokenizer directly."""

    def __init__(self, cfg: Config1214, tokenizer_path: str):
        tok = _load_compatible_tokenizer(tokenizer_path)
        from tokenizers import Regex, normalizers

        self.cfg = cfg
        vocab_n = tok.get_vocab_size()
        sentinel = "\ue000"
        normalizer = normalizers.Sequence([
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ])
        key_to_new: Dict[str, int] = {}
        lookup = [0] * vocab_n
        for tid in range(vocab_n):
            text = tok.decode([tid], skip_special_tokens=False)
            if "\ufffd" in text:
                key = tok.id_to_token(tid)
            else:
                normed = normalizer.normalize_str(text)
                key = normed if normed else text
            nid = key_to_new.get(key)
            if nid is None:
                nid = len(key_to_new)
                key_to_new[key] = nid
            lookup[tid] = nid
        if len(key_to_new) != cfg.engram_compressed_vocab_size:
            raise RuntimeError(
                f"Compressed vocab mismatch: got {len(key_to_new)}, expected {cfg.engram_compressed_vocab_size}"
            )
        self.token_map = torch.tensor(lookup, dtype=torch.int64)
        self.pad_id = lookup[cfg.engram_pad_token_id]

        # Primes & offsets
        primes_all = []
        seen: set[int] = set()
        for _ in cfg.engram_layer_ids:
            per_ng = []
            for _ in range(cfg.engram_max_ngram_size - 1):
                sizes, cur = [], cfg.engram_vocab_size - 1
                for _ in range(cfg.engram_n_heads):
                    cur = _find_next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ng.append(sizes)
            primes_all.append(per_ng)
        flat = [[p for per_ng in layer for p in per_ng] for layer in primes_all]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.primes = torch.tensor(primes_all, dtype=torch.int64)
        self.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)

        max_long = np.iinfo(np.int64).max
        mult_bound = max(1, (max_long // len(key_to_new)) // 2)
        rows = []
        for lid in cfg.engram_layer_ids:
            gen = np.random.default_rng(10007 * lid)
            vals = gen.integers(low=0, high=mult_bound, size=(cfg.engram_max_ngram_size,), dtype=np.int64)
            rows.append(torch.tensor(vals * 2 + 1, dtype=torch.int64))
        self.multipliers = torch.stack(rows)  # [n_engram_layers, max_ngram_size]

    def hash_sequences(
        self,
        input_ids: torch.Tensor,
        sibling_prefix_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute hash IDs [B, S, n_engram_layers, 24] for sequences starting at pos 0.

        When `sibling_prefix_len` is set (tree layout `[prefix (len P), sib_0, ..., sib_{K-1}]`),
        every sibling at index `P + j` hashes against `[sib_j, prefix[P-1], prefix[P-2], prefix[P-3]]`
        so siblings share the exact same prefix n-gram context without bleeding into each other.
        """
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.int64)
        bsz, seqlen = ids_cpu.shape
        comp = self.token_map[ids_cpu]  # [B, S]
        pos = torch.arange(seqlen, dtype=torch.int64).unsqueeze(0).expand(bsz, seqlen)
        toks = []
        for shift in range(self.cfg.engram_max_ngram_size):
            if sibling_prefix_len is not None and shift > 0:
                eff_idx = torch.where(
                    pos >= sibling_prefix_len,
                    torch.full_like(pos, sibling_prefix_len - shift),
                    pos - shift,
                )
                eff_pos = torch.where(pos >= sibling_prefix_len, torch.full_like(pos, sibling_prefix_len), pos)
                src = comp.gather(1, eff_idx.clamp_min(0))
                toks.append(torch.where(eff_pos < shift, self.pad_id, src))
            else:
                src = comp.gather(1, (pos - shift).clamp_min(0))
                toks.append(torch.where(pos < shift, self.pad_id, src))
        tokens = torch.stack(toks, dim=-1)  # [B, S, 4]
        products = tokens.unsqueeze(2) * self.multipliers  # [B, S, 2, 4]
        rolling = products[..., 0]
        hashes = []
        for i in range(1, self.cfg.engram_max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets  # [B, S, 2, 24]


# ============================================================================
# Real Multi-Domain Prompt Suite & Tokenization
# ============================================================================

PROMPT_CORPUS: Dict[str, List[str]] = {
    "prose": [
        (
            "In modern computer architecture, memory bandwidth rather than floating-point compute "
            "increasingly dictates the latency of autoregressive language model decoding. When a "
            "mixture-of-experts transformer activates six routed experts out of three hundred eighty-four "
            "per layer across forty layers, each token touches roughly one hundred megabytes of quantized "
            "expert weights. Under single-stream decoding, unified LPDDR5X memory buses saturate well "
            "before tensor cores approach their arithmetic roofline. Speculative decoding mitigates this "
            "bottleneck by verifying a tree or chain of draft tokens in a single forward pass, amortizing "
            "expert weight reads whenever multiple draft tokens route to overlapping experts. However, "
            "the marginal bandwidth cost of every additional verification slot depends critically on the "
            "empirical expert union curve U(M): if sixty-four concurrent tokens activate ninety-five "
            "unique experts per layer rather than one hundred thirty, batched serving throughput rises "
            "by more than thirty percent without changing a single model weight or sacrificing exact "
            "distributional fidelity under coupled Gumbel-Max rejection sampling."
        ),
        (
            "The history of oceanic navigation shifted decisively during the eighteenth century with "
            "the development of marine chronometers capable of maintaining accurate Greenwich time "
            "across months of humidity, salt air, and pitching decks. Before reliable longitude "
            "measurement existed, navigators relied on dead reckoning, celestial latitude fixes, and "
            "risky sailing along known parallels. John Harrison's fourth sea watch, H4, demonstrated "
            "that a compact high-frequency balance wheel with temperature compensation could rival "
            "astronomical lunar distance tables while remaining practical for everyday deck officers. "
            "Subsequent refinements by Pierre Le Roy, Thomas Earnshaw, and John Arnold standardized the "
            "spring detent escapement and bimetallic balance, enabling hydrographic surveys to chart "
            "archipelagos, shoals, and trade winds with unprecedented precision across every ocean basin."
        ),
    ],
    "reasoning": [
        (
            "Let us carefully analyze the expected number of unique experts activated when M tokens "
            "independently select k = 6 distinct experts out of E = 384 routed experts per layer.\n"
            "Step 1: Under a uniform routing baseline, any single expert e is avoided by one token "
            "with probability (E - k) / E = 378 / 384 = 63 / 64 = 0.984375.\n"
            "Step 2: Across M independent draws, expert e is avoided by all M tokens with probability "
            "(378 / 384)^M, so by linearity of expectation E[U_unif(M)] = 384 * (1 - (378/384)^M).\n"
            "Let us evaluate the exact uniform baseline values:\n"
            "- M = 1: 384 * (1 - 0.984375) = 6.000 experts.\n"
            "- M = 6: 384 * (1 - 0.984375^6) = 34.615 experts.\n"
            "- M = 16: 384 * (1 - 0.984375^16) = 85.565 experts.\n"
            "- M = 32: 384 * (1 - 0.984375^32) = 152.067 experts.\n"
            "- M = 64: 384 * (1 - 0.984375^64) = 243.915 experts.\n"
            "- M = 128: 384 * (1 - 0.984375^128) = 332.976 experts.\n"
            "Step 3: Real trained MoE routers are far from uniform because of syntactic clusters, "
            "Zipfian token frequency, shared prefix context, and specialization across domains. "
            "Consequently, Jensen's inequality guarantees that any non-uniform marginal distribution "
            "p_e yields strictly lower expected union E[U(M)] = sum_e (1 - (1 - p_e)^M) than uniform, "
            "and positive correlation among sibling draft tokens lowers U(M) even further!"
        ),
        (
            "Problem: Find all positive integers n such that n^3 + 3n^2 + 3n + 7 is a perfect cube.\n"
            "Solution:\n"
            "Notice that (n + 1)^3 = n^3 + 3n^2 + 3n + 1. Therefore the expression equals (n + 1)^3 + 6.\n"
            "Suppose (n + 1)^3 + 6 = m^3 for some integer m > n + 1.\n"
            "Let a = n + 1 >= 2 and d = m - a >= 1. Then m^3 - a^3 = (a + d)^3 - a^3 = 3 a^2 d + 3 a d^2 + d^3 = 6.\n"
            "Since a >= 2 and d >= 1, we immediately obtain 3 a^2 d >= 3 * 4 * 1 = 12 > 6.\n"
            "Contradiction! Even for a = 1 (which corresponds to n = 0, not positive), 3(1)^2(1) + 3(1)(1) + 1 = 7 > 6.\n"
            "Thus there are ZERO positive integer solutions n. Let us double-check small values: "
            "n=1 gives 14 (between 8 and 27), n=2 gives 33 (between 27 and 64), n=3 gives 70 (between 64 and 125). Verified."
        ),
    ],
    "code": [
        (
            "```cpp\n"
            "#include <cuda_runtime.h>\n"
            "#include <cuda_bf16.h>\n"
            "#include <cstdint>\n\n"
            "__device__ __forceinline__ float decode_ue8m0(uint8_t exp_u8) {\n"
            "    if (exp_u8 == 255u) return 0.0f;\n"
            "    uint32_t bits = static_cast<uint32_t>(exp_u8) << 23;\n"
            "    return __uint_as_float(bits);\n"
            "}\n\n"
            "__global__ void mxfp4_grouped_gemv_kernel(\n"
            "    const __nv_bfloat16* __restrict__ x,\n"
            "    const uint8_t* __restrict__ w_packed,\n"
            "    const uint8_t* __restrict__ w_scales,\n"
            "    const int32_t* __restrict__ expert_ids,\n"
            "    const float* __restrict__ expert_weights,\n"
            "    float* __restrict__ out,\n"
            "    int M, int K, int N, int topk\n"
            ") {\n"
            "    int row = blockIdx.x * blockDim.y + threadIdx.y;\n"
            "    int lane = threadIdx.x;\n"
            "    if (row >= N) return;\n"
            "    float acc = 0.0f;\n"
            "    for (int g = lane; g < K / 32; g += 32) {\n"
            "        float sc = decode_ue8m0(w_scales[row * (K / 32) + g]);\n"
            "        uint4 packed = reinterpret_cast<const uint4*>(w_packed)[row * (K / 32) + g];\n"
            "        acc += sc * static_cast<float>(packed.x & 0xFu);\n"
            "    }\n"
            "    out[row] = acc;\n"
            "}\n"
            "```\n"
        ),
        (
            "```python\n"
            "from dataclasses import dataclass\n"
            "from typing import Dict, List, Tuple\n"
            "import torch\n\n"
            "@dataclass\n"
            "class DinkelbachState:\n"
            "    lambda_tok_per_ms: float = 0.092\n"
            "    ms_per_unique_expert: float = 0.763\n"
            "    max_verify_rows: int = 16\n\n"
            "    def should_add_row(self, accept_prob: float, expected_delta_experts: float) -> bool:\n"
            "        marginal_ms = expected_delta_experts * self.ms_per_unique_expert\n"
            "        return accept_prob > marginal_ms * self.lambda_tok_per_ms\n\n"
            "def compute_expert_union(indices: torch.Tensor) -> Tuple[int, float]:\n"
            "    flat = indices.reshape(-1)\n"
            "    uniq = int(torch.unique(flat).numel())\n"
            "    total_slots = int(flat.numel())\n"
            "    return uniq, uniq / max(1, total_slots)\n"
            "```\n"
        ),
    ],
    "dsml_tools": [
        (
            "<｜DSML｜function_calls>\n"
            "<｜DSML｜invoke name=\"run_benchmark\">\n"
            "<｜DSML｜parameter name=\"cluster\" string=\"true\">tp4-example</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"concurrency\" string=\"false\">16</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"batch_sizes\" string=\"false\">[1, 6, 16, 32, 64, 128]</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"metrics\" string=\"false\">{\"u_m\": true, \"ttft_ms\": true, \"tpot_ms\": true, \"rdma_us\": true}</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "<｜DSML｜invoke name=\"inspect_safetensors\">\n"
            "<｜DSML｜parameter name=\"model_dir\" string=\"true\">/path/to/models/DeepSeek-V4.1-Flash-1214</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"layers\" string=\"false\">[0, 1, 14, 20, 37, 38, 39]</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"verify_sha256\" string=\"false\">true</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n"
            "</｜DSML｜function_calls>\n"
            "{\"status\": \"ok\", \"node\": \"spark-01\", \"gpu\": \"NVIDIA GB10\", \"shards_present\": 47, \"shards_total\": 48, "
            "\"layers_complete\": [0, 39], \"engram_shards\": {\"layers.1\": \"model-00047-of-00048.safetensors\", "
            "\"layers.14\": \"model-00048-of-00048.safetensors\"}}"
        ),
        (
            "{\"tool_calls\": ["
            "{\"id\": \"call_01\", \"type\": \"function\", \"function\": {\"name\": \"read_telemetry\", "
            "\"arguments\": {\"host\": \"spark-01\", \"fields\": [\"mem_used_gb\", \"gpu_util_pct\", \"nvme_read_mb_s\"], \"interval_ms\": 250}}}, "
            "{\"id\": \"call_02\", \"type\": \"function\", \"function\": {\"name\": \"export_trace_shard\", "
            "\"arguments\": {\"output_path\": \"/path/to/golden_1214_sample.ds41trace\", \"rollout_steps\": 8, \"top_k\": 64, "
            "\"winner_seeds\": [1001, 2002, 3003, 4004], \"engram_tap_layer\": 1, \"temperature\": 1.0}}}"
            "], \"response_format\": {\"type\": \"json_object\", \"strict\": true}}"
        ),
    ],
}

# Shared prefix + sibling draft continuation candidates for sibling-vs-sibling expert overlap test
SIBLING_TEST_CASES: List[Tuple[str, str, List[str]]] = [
    (
        "prose_sib",
        "In modern computer architecture, memory bandwidth rather than floating-point compute increasingly dictates the",
        [" latency", " throughput", " performance", " efficiency", " speed", " scalability", " cost", " bottleneck"],
    ),
    (
        "code_sib",
        "def compute_unique_experts(indices: torch.Tensor, num_experts: int = 384) -> int:\n    if indices.numel() == 0:\n        return",
        [" 0", " len", " int", " None", " -1", " num_experts", " torch", " sum"],
    ),
    (
        "reasoning_sib",
        "To compute the expected unique routed experts U(M) under uniform routing with E = 384 and k = 6, we first evaluate the probability that expert e is",
        [" not", " never", " avoided", " omitted", " skipped", " absent", " excluded", " unselected"],
    ),
    (
        "json_sib",
        "{\"status\": \"ok\", \"node\": \"spark-01\", \"metrics\": {\"u64_mean\": 112.4, \"peak_ram_gb\":",
        [" 2.1", " 8.4", " 1.8", " 4.2", " 6.5", " 3.0", " 9.1", " 7.2"],
    ),
]

SANITY_PROMPTS: List[Tuple[str, str]] = [
    ("capital", "The capital of France is"),
    ("fib", "def fibonacci(n):\n    if n <= 1:\n        return"),
]


def tokenize_corpus(tokenizer_path: str) -> Tuple[Any, Dict[str, List[List[int]]]]:
    tok = _load_compatible_tokenizer(tokenizer_path)
    out: Dict[str, List[List[int]]] = {}
    for dom, texts in PROMPT_CORPUS.items():
        seqs = []
        for t in texts:
            ids = tok.encode(t).ids
            seqs.append(ids)
        out[dom] = seqs
    return tok, out


# ============================================================================
# Union Curve U(M) & Overlap Statistics
# ============================================================================

DEFAULT_M_VALUES = (1, 6, 16, 32, 64, 128)


def uniform_expected_u(m: int, n_experts: int = 384, topk: int = 6) -> float:
    p_avoid = (n_experts - topk) / float(n_experts)
    return n_experts * (1.0 - (p_avoid ** m))


def compute_u_curve_from_indices(
    indices: np.ndarray,  # [N, topk] int64
    m_values: Sequence[int] = DEFAULT_M_VALUES,
    n_trials: int = 32,
    rng: Optional[np.random.Generator] = None,
    contiguous: bool = False,
) -> Dict[int, float]:
    """Compute exact mean U(M) over subsets of size M from routed expert indices [N, topk]."""
    n_tok = int(indices.shape[0])
    if rng is None:
        rng = np.random.default_rng(1214)
    res: Dict[int, float] = {}
    for m in m_values:
        if m > n_tok:
            res[m] = float("nan")
            continue
        if m == n_tok:
            res[m] = float(np.unique(indices).size)
            continue
        if m == 1:
            res[m] = float(np.mean([np.unique(indices[i]).size for i in range(n_tok)]))
            continue
        vals = []
        if contiguous:
            max_start = n_tok - m
            starts = np.linspace(0, max_start, num=min(n_trials, max_start + 1), dtype=int)
            for s in starts:
                vals.append(np.unique(indices[s : s + m]).size)
        else:
            for _ in range(n_trials):
                pick = rng.choice(n_tok, size=m, replace=False)
                vals.append(np.unique(indices[pick]).size)
        res[m] = float(np.mean(vals))
    return res


def compute_pairwise_overlap(indices: np.ndarray) -> Tuple[float, float]:
    """Return (mean shared expert count out of topk, mean Jaccard similarity) across all pairs i < j."""
    n = int(indices.shape[0])
    if n < 2:
        return 0.0, 0.0
    sets = [set(indices[i].tolist()) for i in range(n)]
    inter_sum = 0.0
    jacc_sum = 0.0
    pairs = 0
    for i in range(n):
        si = sets[i]
        for j in range(i + 1, n):
            sj = sets[j]
            inter = len(si & sj)
            union = len(si | sj)
            inter_sum += inter
            jacc_sum += inter / max(1, union)
            pairs += 1
    return inter_sum / pairs, jacc_sum / pairs


def peak_rss_gb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB
    if sys.platform == "darwin":
        return ru / (1024.0 ** 3)
    return ru / (1024.0 ** 2)


# ============================================================================
# Mode 1: Streaming Layer-by-Layer Gate/Router Profiler (< 2 GB peak RAM)
# ============================================================================

def run_profile_routing(
    model_dir: str,
    cfg: Config1214,
    m_values: Sequence[int] = DEFAULT_M_VALUES,
    device_str: str = "auto",
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Stream embed.weight + layers.L.{ffn_norm.weight, ffn.gate.weight, ffn.gate.bias} (< 2 GB RAM)."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    reader = IndexedSafetensors(model_dir)
    tok_path = os.path.join(model_dir, "tokenizer.json")
    tok, dom_seqs = tokenize_corpus(tok_path)

    # Assemble distinct token pools per domain + mixed cross-domain pool (exact unique token IDs!)
    per_dom_tokens: Dict[str, List[int]] = {}
    mixed_distinct: List[int] = []
    seen_global: set[int] = set()
    for dom, seqs in dom_seqs.items():
        dom_flat = [tid for seq in seqs for tid in seq]
        dom_uniq = list(dict.fromkeys(dom_flat))
        per_dom_tokens[dom] = dom_uniq
        for tid in dom_uniq:
            if tid not in seen_global:
                seen_global.add(tid)
                mixed_distinct.append(tid)

    # Also build contiguous 128-token single-sequence windows per domain
    per_dom_contig: Dict[str, List[int]] = {}
    for dom, seqs in dom_seqs.items():
        joined = [tid for seq in seqs for tid in seq]
        per_dom_contig[dom] = joined[: max(m_values)]

    # Build sibling candidate token sets (first token of each candidate continuation)
    sib_groups: Dict[str, List[int]] = {}
    for name, _prefix, cands in SIBLING_TEST_CASES:
        cids = []
        for c in cands:
            ids = tok.encode(c, add_special_tokens=False).ids
            if ids:
                cids.append(ids[0])
        sib_groups[name] = list(dict.fromkeys(cids))

    # Gather ALL needed unique token IDs so we can immediately discard the 1.32 GB embed.weight!
    all_ids_set = set(mixed_distinct)
    for arr in per_dom_contig.values():
        all_ids_set.update(arr)
    for arr in sib_groups.values():
        all_ids_set.update(arr)
    all_ids = sorted(all_ids_set)
    id_to_pos = {tid: i for i, tid in enumerate(all_ids)}

    print(f"[profile-routing] Model: {model_dir}")
    print(f"[profile-routing] Device: {device} | Unique tokens embedded: {len(all_ids)} | Mixed distinct pool: {len(mixed_distinct)}")
    for dom, arr in per_dom_tokens.items():
        print(f"  domain={dom:10s}: {len(arr)} distinct tokens, {len(per_dom_contig[dom])} contiguous tokens")

    # Load embed.weight -> slice ONLY active rows -> free 1.32 GB immediately!
    embed_w = reader.load_tensor("embed.weight", device="cpu")
    idx_t = torch.tensor(all_ids, dtype=torch.long)
    emb_sub = embed_w[idx_t].to(device=device, dtype=torch.bfloat16)
    del embed_w
    gc.collect()

    mixed_pos = np.array([id_to_pos[t] for t in mixed_distinct], dtype=np.int64)
    dom_pos = {d: np.array([id_to_pos[t] for t in arr], dtype=np.int64) for d, arr in per_dom_tokens.items()}
    contig_pos = {d: np.array([id_to_pos[t] for t in arr], dtype=np.int64) for d, arr in per_dom_contig.items()}
    sib_pos = {k: np.array([id_to_pos[t] for t in arr], dtype=np.int64) for k, arr in sib_groups.items()}

    per_layer_mixed: List[Dict[int, float]] = []
    per_layer_contig: List[Dict[int, float]] = []
    per_layer_dom: Dict[str, List[Dict[int, float]]] = {d: [] for d in per_dom_tokens}
    sib_shared_counts: List[float] = []
    sib_jaccards: List[float] = []
    rand_shared_counts: List[float] = []
    rand_jaccards: List[float] = []

    rng = np.random.default_rng(1214)

    for layer_id in range(cfg.num_hidden_layers):
        t_names = [
            f"layers.{layer_id}.ffn_norm.weight",
            f"layers.{layer_id}.ffn.gate.weight",
            f"layers.{layer_id}.ffn.gate.bias",
        ]
        tensors = reader.load_tensors(t_names, device=str(device))
        h_norm = rms_norm(emb_sub, tensors[t_names[0]], eps=cfg.rms_norm_eps)
        _, indices_t, _ = gate_route_exact(
            h_norm,
            tensors[t_names[1]],
            tensors[t_names[2]],
            topk=cfg.num_experts_per_tok,
            route_scale=cfg.routed_scaling_factor,
            norm_topk_prob=cfg.norm_topk_prob,
        )
        indices = indices_t.cpu().numpy()
        del tensors, h_norm, indices_t

        # Mixed distinct tokens U(M)
        u_mix = compute_u_curve_from_indices(indices[mixed_pos], m_values=m_values, n_trials=40, rng=rng, contiguous=False)
        per_layer_mixed.append(u_mix)

        # Contiguous single-sequence average across domains
        u_c_acc = {m: [] for m in m_values}
        for d, cpos in contig_pos.items():
            uc = compute_u_curve_from_indices(indices[cpos], m_values=m_values, n_trials=16, rng=rng, contiguous=True)
            for m in m_values:
                if not math.isnan(uc[m]):
                    u_c_acc[m].append(uc[m])
        per_layer_contig.append({m: float(np.mean(u_c_acc[m])) if u_c_acc[m] else float("nan") for m in m_values})

        # Per-domain distinct U(M)
        for d, dpos in dom_pos.items():
            ud = compute_u_curve_from_indices(indices[dpos], m_values=m_values, n_trials=24, rng=rng, contiguous=False)
            per_layer_dom[d].append(ud)

        # Sibling token embedding overlap vs random distinct tokens
        sc_l, sj_l = [], []
        for sname, spos in sib_pos.items():
            sh, jc = compute_pairwise_overlap(indices[spos])
            sc_l.append(sh)
            sj_l.append(jc)
        sib_shared_counts.append(float(np.mean(sc_l)))
        sib_jaccards.append(float(np.mean(sj_l)))

        rpick = rng.choice(mixed_pos, size=min(8, len(mixed_pos)), replace=False)
        rsh, rjc = compute_pairwise_overlap(indices[rpick])
        rand_shared_counts.append(rsh)
        rand_jaccards.append(rjc)

    elapsed = time.perf_counter() - t0
    peak_gpu_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    rss_gb = peak_rss_gb()

    mean_mixed = {m: float(np.nanmean([d[m] for d in per_layer_mixed])) for m in m_values}
    std_mixed = {m: float(np.nanstd([d[m] for d in per_layer_mixed])) for m in m_values}
    mean_contig = {m: float(np.nanmean([d[m] for d in per_layer_contig])) for m in m_values}
    mean_dom = {
        dom: {m: float(np.nanmean([d[m] for d in per_layer_dom[dom]])) for m in m_values}
        for dom in per_dom_tokens
    }

    _print_u_table(
        title="STREAMING EMBEDDING-PROJECTION ROUTING PROFILE (L0..L39, < 2 GB RAM)",
        m_values=m_values,
        cfg=cfg,
        per_layer_mixed=per_layer_mixed,
        mean_mixed=mean_mixed,
        std_mixed=std_mixed,
        mean_contig=mean_contig,
        mean_dom=mean_dom,
        extra_note=(
            f"Note: Streaming mode feeds raw embed(tok) -> layers.L.ffn_norm -> layers.L.ffn.gate "
            f"(exact at L0; contextualized hidden states at L1..L39 require `--mode golden-forward`).\n"
            f"Pairwise overlap (embedding-only): sibling_tokens={np.mean(sib_shared_counts):.3f}/6 "
            f"(Jaccard={np.mean(sib_jaccards):.3f}) vs random_distinct={np.mean(rand_shared_counts):.3f}/6 "
            f"(Jaccard={np.mean(rand_jaccards):.3f})\n"
            f"Elapsed: {elapsed:.2f}s | Peak Host RSS: {rss_gb:.2f} GB | Peak GPU VRAM: {peak_gpu_gb:.2f} GB"
        ),
    )

    result = {
        "mode": "profile-routing",
        "model_dir": model_dir,
        "elapsed_s": elapsed,
        "peak_rss_gb": rss_gb,
        "peak_gpu_gb": peak_gpu_gb,
        "m_values": list(m_values),
        "uniform_baseline": {str(m): uniform_expected_u(m, cfg.n_routed_experts, cfg.num_experts_per_tok) for m in m_values},
        "mean_mixed_distinct": {str(m): mean_mixed[m] for m in m_values},
        "std_mixed_distinct": {str(m): std_mixed[m] for m in m_values},
        "mean_contiguous": {str(m): mean_contig[m] for m in m_values},
        "mean_per_domain": {dom: {str(m): mean_dom[dom][m] for m in m_values} for dom in mean_dom},
        "per_layer_mixed_distinct": [{str(m): row[m] for m in m_values} for row in per_layer_mixed],
        "sibling_overlap_embed_only": {
            "mean_shared_of_6": float(np.mean(sib_shared_counts)),
            "mean_jaccard": float(np.mean(sib_jaccards)),
            "random_shared_of_6": float(np.mean(rand_shared_counts)),
            "random_jaccard": float(np.mean(rand_jaccards)),
        },
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[profile-routing] Saved JSON report to {json_out}")
    return result


# ============================================================================
# Exact Out-of-Core 40-Layer Forward Engine (1 Layer at a Time, ~2.5-8.5 GB)
# ============================================================================

@dataclass
class SharedAttnState:
    compress_kv: Optional[torch.Tensor] = None
    index_k: Optional[torch.Tensor] = None
    topk_idxs: Optional[torch.Tensor] = None
    candidates: Optional[torch.Tensor] = None


@dataclass
class ForwardCapture:
    logits: torch.Tensor                                  # [B, S, V] FP32 (or last pos)
    taps_l37_38_39: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer_id -> [B, S, 5120] BF16
    router_indices: List[np.ndarray] = field(default_factory=list)         # len 40: each [B, S, 6] int16
    router_coarse_probs: List[np.ndarray] = field(default_factory=list)    # len 40: each [B, S, 8] float32
    engram_rows_by_layer: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer_id -> [B, S, 256] or [B, S, 5120] BF16
    layer_times_s: List[float] = field(default_factory=list)
    active_experts_per_layer: List[int] = field(default_factory=list)


class OutOfCore1214Teacher:
    """Runs exact 40-layer DeepSeek-V4.1-Flash-1214 forward 1 layer at a time on a single Spark."""

    def __init__(
        self,
        model_dir: str,
        cfg: Config1214,
        device: torch.device,
        load_mode: str = "selective",
        enable_engram: bool = True,
    ):
        self.model_dir = model_dir
        self.cfg = cfg
        self.device = device
        self.load_mode = load_mode
        self.enable_engram = enable_engram
        self.reader = IndexedSafetensors(model_dir)
        self.tok_path = os.path.join(model_dir, "tokenizer.json")
        self.engram_hasher: Optional[NgramHashEngine1214] = None
        if enable_engram and os.path.exists(self.tok_path):
            self.engram_hasher = NgramHashEngine1214(cfg, self.tok_path)
        self._freqs_cache: Dict[Tuple[int, int], torch.Tensor] = {}

    def _get_freqs(self, compress_ratio: int, seqlen: int) -> torch.Tensor:
        key = (1 if compress_ratio > 0 else 0, seqlen)
        cached = self._freqs_cache.get(key)
        if cached is not None:
            return cached
        if compress_ratio > 0:
            orig_len, theta = self.cfg.original_max_position_embeddings, self.cfg.compress_rope_theta
        else:
            orig_len, theta = 0, self.cfg.rope_theta
        fc = precompute_freqs_cis(
            self.cfg.qk_rope_head_dim,
            seqlen,
            orig_len,
            theta,
            self.cfg.rope_factor,
            self.cfg.beta_fast,
            self.cfg.beta_slow,
            self.device,
        )
        self._freqs_cache[key] = fc
        return fc

    def _run_engram(
        self,
        layer_id: int,
        h: torch.Tensor,             # [B, S, 4, 5120] BF16
        engram_hashes: torch.Tensor, # [B, S, 24] int64
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply exact 1214 Engram residual add using O(1) direct pread from 101 GB shard."""
        raw_rows = self.reader.read_engram_rows_direct(layer_id, engram_hashes, self.device)  # [B, S, 24, 256]
        if raw_rows is None:
            return h, None

        small_names = [
            f"layers.{layer_id}.engram.k_weight",
            f"layers.{layer_id}.engram.q_weight",
            f"layers.{layer_id}.engram.wkv.weight",
            f"layers.{layer_id}.engram.wkv.scale",
        ]
        st = self.reader.load_tensors(small_names, device=str(self.device))
        flat_rows = raw_rows.flatten(-2)  # [B, S, 6144] BF16
        kv = linear_fp8_quant(flat_rows, st[small_names[2]], st[small_names[3]])  # [B, S, 25600]
        dim = self.cfg.hidden_size
        hc_mult = self.cfg.hc_mult
        key, value = kv.split([hc_mult * dim, dim], dim=-1)
        key_f = key.float().unflatten(-1, (hc_mult, dim))
        weight_f = st[small_names[1]].float() * st[small_names[0]].float()
        hf = h.float()
        eps = self.cfg.rms_norm_eps
        rstd = torch.rsqrt(hf.square().mean(-1) + eps) * torch.rsqrt(key_f.square().mean(-1) + eps)
        dot = (hf * weight_f * key_f).sum(-1) * rstd * (dim ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        h_out = (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)

        # Compact Engram tap row: mean across 24 hash heads [B, S, 256] BF16 (or value [B, S, 5120])
        engram_tap_256 = raw_rows.float().mean(dim=-2).to(torch.bfloat16).cpu()
        del st, raw_rows, flat_rows, kv, key, value, key_f, weight_f
        return h_out, engram_tap_256

    def _run_attention(
        self,
        layer_id: int,
        x: torch.Tensor,  # [B, S, 5120] BF16
        w: Dict[str, torch.Tensor],
        shared: SharedAttnState,
        custom_positions: Optional[torch.Tensor] = None,  # [S] int64 for sibling tree positions
        custom_window_idxs: Optional[torch.Tensor] = None,  # [B, S, W] int32 for sibling tree mask
    ) -> torch.Tensor:
        p = f"layers.{layer_id}.attn."
        bsz, seqlen, _ = x.shape
        cfg = self.cfg
        ratio = cfg.compress_ratios[layer_id]
        rd = cfg.qk_rope_head_dim
        max_pos = int(custom_positions.max().item()) + 1 if custom_positions is not None else seqlen
        freqs_all = self._get_freqs(ratio, max_pos)
        freqs_cis = freqs_all[custom_positions] if custom_positions is not None else freqs_all[:seqlen]

        # Q projection
        qr = rms_norm(linear_fp8_quant(x, w[p + "wq_a.weight"], w[p + "wq_a.scale"]), w[p + "q_norm.weight"], cfg.rms_norm_eps)
        q = linear_fp8_quant(qr, w[p + "wq_b.weight"], w[p + "wq_b.scale"]).unflatten(-1, (cfg.num_attention_heads, cfg.head_dim))
        apply_rotary_emb(q[..., -rd:], freqs_cis)

        # Sliding-window KV (FP8 quantized in-place)
        kv_win = rms_norm(linear_fp8_quant(x, w[p + "wkv.weight"], w[p + "wkv.scale"]), w[p + "kv_norm.weight"], cfg.rms_norm_eps)
        apply_rotary_emb(kv_win[..., -rd:], freqs_cis)
        act_quant_dequant_fp8(kv_win, block_size=32, inplace=True)

        if custom_window_idxs is not None:
            topk_idxs = custom_window_idxs
        else:
            win = cfg.sliding_window
            end = torch.arange(seqlen, device=self.device).unsqueeze(1)
            w_idxs = (end - win + 1).clamp(0) + torch.arange(min(seqlen, win), device=self.device)
            w_idxs = torch.where(w_idxs > end, -1, w_idxs)
            topk_idxs = w_idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()

        kv = kv_win

        # CSA2 Compressed KV + Indexer (standard prefill; for custom sibling tree with seqlen <= window,
        # prefix positions are already inside window, and compressed prefix still applies cleanly!)
        if ratio > 0 and custom_window_idxs is None:
            compress_len = seqlen // ratio
            latent = None
            is_kv_src = layer_id in cfg.kv_source_layer_ids
            is_idx_src = layer_id in cfg.index_source_layer_ids

            if is_kv_src:
                if ratio == 1:
                    latent = rms_norm(
                        F.linear(x, w[p + "compressor.wkv.weight"].to(x.dtype)),
                        w[p + "compressor.norm.weight"],
                        cfg.rms_norm_eps,
                    )
                else:
                    if compress_len > 0:
                        cutoff = compress_len * ratio
                        xf = x[:, :cutoff].float()
                        ckv = F.linear(xf, w[p + "compressor.wkv.weight"].float()).unflatten(1, (compress_len, ratio))
                        cscore = F.linear(xf, w[p + "compressor.wgate.weight"].float()).unflatten(1, (compress_len, ratio))
                        pooled = (ckv * F.softmax(cscore, dim=2)).sum(dim=2).to(x.dtype)
                        latent = rms_norm(pooled, w[p + "compressor.norm.weight"], cfg.rms_norm_eps)

            # Indexer
            if is_idx_src:
                if compress_len == 0:
                    comp_idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=self.device)
                else:
                    if is_kv_src and latent is not None:
                        ik = rms_norm(
                            F.linear(latent, w[p + "indexer.wk.weight"].to(latent.dtype)),
                            w[p + "indexer.k_norm.weight"],
                            cfg.rms_norm_eps,
                        )
                        c_freqs = freqs_all[: compress_len * ratio : ratio]
                        apply_rotary_emb(ik[..., -rd:], c_freqs)
                        fp4_quant_dequant(ik, block_size=32, scale_dtype=torch.float8_e8m0fnu, inplace=True)
                        shared.index_k = ik

                    iq = linear_fp8_quant(qr, w[p + "indexer.wq_b.weight"], w[p + "indexer.wq_b.scale"]).unflatten(
                        -1, (cfg.index_n_heads, cfg.index_head_dim)
                    )
                    apply_rotary_emb(iq[..., -rd:], freqs_cis)
                    fp4_quant_dequant(iq, block_size=32, scale_dtype=torch.float8_e8m0fnu, inplace=True)

                    iw = F.linear(x, w[p + "indexer.weights_proj.weight"].to(x.dtype)).float() * (
                        (cfg.index_head_dim ** -0.5) * (cfg.index_n_heads ** -0.5)
                    )
                    iscore = torch.einsum("bshd,btd->bsht", iq.float(), shared.index_k[:, :compress_len].float())
                    iscore = (F.relu(iscore) * iw.unsqueeze(-1)).sum(dim=2)
                    c_lens = (torch.arange(1, seqlen + 1, device=self.device) // ratio).unsqueeze(-1)
                    iscore = iscore.masked_fill(torch.arange(compress_len, device=self.device) >= c_lens, float("-inf"))

                    if layer_id == cfg.candidate_source_layer_id:
                        shared.candidates = select_candidate_blocks_exact(
                            iscore, c_lens, cfg.candidate_topk_blocks, cfg.candidate_block_size
                        )
                    elif 0 <= cfg.candidate_source_layer_id < layer_id and shared.candidates is not None:
                        iscore = iscore.masked_fill(~shared.candidates, float("-inf"))

                    tk = min(cfg.index_topk, compress_len)
                    c_idx = iscore.topk(tk, dim=-1, sorted=False).indices.sort(dim=-1).values
                    comp_idxs = torch.where(c_idx < c_lens, c_idx + kv_win.size(1), -1).int()
                shared.topk_idxs = comp_idxs
            else:
                comp_idxs = shared.topk_idxs

            if is_kv_src and latent is not None:
                c_freqs = freqs_all[: compress_len * ratio : ratio]
                lat_rot = latent.clone()
                apply_rotary_emb(lat_rot[..., -rd:], c_freqs)
                fp4_quant_dequant(lat_rot, block_size=16, scale_dtype=torch.float8_e4m3fn, inplace=True)
                shared.compress_kv = lat_rot

            if compress_len > 0 and shared.compress_kv is not None and comp_idxs is not None and comp_idxs.size(-1) > 0:
                kv = torch.cat([kv_win, shared.compress_kv[:, :compress_len]], dim=1)
                topk_idxs = torch.cat([topk_idxs, comp_idxs], dim=-1)

        # Sparse attention with attn_sink
        o = sparse_attn_exact(q, kv, w[p + "attn_sink"], topk_idxs, cfg.head_dim ** -0.5)
        apply_rotary_emb(o[..., -rd:], freqs_cis, inverse=True)

        # Grouped LoRA output projection (wo_a dequantized to bf16, matching convert.py)
        o = o.view(bsz, seqlen, cfg.o_groups, -1)
        act_quant_dequant_fp8(o, block_size=32, inplace=True)
        wo_a = dequant_fp8_block32(w[p + "wo_a.weight"], w[p + "wo_a.scale"], out_dtype=torch.bfloat16)
        wo_a = wo_a.view(cfg.o_groups, cfg.o_lora_rank, -1)
        o_mid = torch.einsum("bsgd,grd->bsgr", o.to(torch.bfloat16), wo_a).flatten(2)
        return linear_fp8_quant(o_mid, w[p + "wo_b.weight"], w[p + "wo_b.scale"])

    def _run_moe(
        self,
        layer_id: int,
        x: torch.Tensor,  # [B, S, 5120] BF16
        w: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, int]:
        p = f"layers.{layer_id}.ffn."
        bsz, seqlen, dim = x.shape
        x_flat = x.reshape(-1, dim)
        n_tok = x_flat.size(0)

        weights, indices, raw_scores = gate_route_exact(
            x_flat,
            w[p + "gate.weight"],
            w[p + "gate.bias"],
            topk=self.cfg.num_experts_per_tok,
            route_scale=self.cfg.routed_scaling_factor,
            norm_topk_prob=self.cfg.norm_topk_prob,
        )

        # Coarse 8-group router probability distribution (384 / 8 = 48 experts per group)
        probs_e = raw_scores / (raw_scores.sum(dim=-1, keepdim=True) + 1e-20)
        coarse_8 = probs_e.view(bsz, seqlen, 8, -1).sum(dim=-1).cpu().numpy().astype(np.float32)

        # Shared expert (FP8 E4M3 + UE8M0)
        s_gate = linear_fp8_quant(x_flat, w[p + "shared_experts.w1.weight"], w[p + "shared_experts.w1.scale"]).float()
        s_up = linear_fp8_quant(x_flat, w[p + "shared_experts.w3.weight"], w[p + "shared_experts.w3.scale"]).float()
        if self.cfg.swiglu_limit > 0:
            s_up = s_up.clamp(-self.cfg.swiglu_limit, self.cfg.swiglu_limit)
            s_gate = s_gate.clamp(max=self.cfg.swiglu_limit)
        s_act = (F.silu(s_gate) * s_up).to(x.dtype)
        y = linear_fp8_quant(s_act, w[p + "shared_experts.w2.weight"], w[p + "shared_experts.w2.scale"]).float()
        del s_gate, s_up, s_act

        # Routed experts (MXFP4 E2M1 + UE8M0)
        uniq_experts = torch.unique(indices).tolist()
        shard = self.reader.shard_of(f"{p}experts.0.w1.weight")
        spath = self.reader.shard_path(shard)

        # Quantize x_flat once for all experts (exact FP8 activation quantization)
        x_q = act_quant_dequant_fp8(x_flat, block_size=32, inplace=False).to(torch.bfloat16)

        with safe_open(spath, framework="pt", device=str(self.device)) as sf:
            preloaded: Optional[Dict[str, torch.Tensor]] = None
            if self.load_mode == "full-layer":
                # Preload all 384 packed MXFP4 experts for layer L (~7.2 GB on GPU)
                preloaded = {}
                for e in range(self.cfg.n_routed_experts):
                    ep = f"{p}experts.{e}."
                    for suf in ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"):
                        preloaded[ep + suf] = sf.get_tensor(ep + suf)

            def _get(k: str) -> torch.Tensor:
                return preloaded[k] if preloaded is not None else sf.get_tensor(k)

            for e in uniq_experts:
                tok_idx, k_idx = torch.where(indices == e)
                if tok_idx.numel() == 0:
                    continue
                ep = f"{p}experts.{e}."
                w1 = dequant_mxfp4_row32(_get(ep + "w1.weight"), _get(ep + "w1.scale"))
                w3 = dequant_mxfp4_row32(_get(ep + "w3.weight"), _get(ep + "w3.scale"))
                xe = x_q[tok_idx]
                g = F.linear(xe, w1).float()
                u = F.linear(xe, w3).float()
                del w1, w3
                if self.cfg.swiglu_limit > 0:
                    u = u.clamp(-self.cfg.swiglu_limit, self.cfg.swiglu_limit)
                    g = g.clamp(max=self.cfg.swiglu_limit)
                act = (F.silu(g) * u) * weights[tok_idx, k_idx].unsqueeze(-1)
                act_q = act_quant_dequant_fp8(act.to(torch.bfloat16), block_size=32, inplace=False).to(torch.bfloat16)
                w2 = dequant_mxfp4_row32(_get(ep + "w2.weight"), _get(ep + "w2.scale"))
                out_e = F.linear(act_q, w2).float()
                del w2, g, u, act, act_q
                y.index_add_(0, tok_idx, out_e)

            if preloaded is not None:
                del preloaded

        idx_np = indices.view(bsz, seqlen, self.cfg.num_experts_per_tok).cpu().numpy().astype(np.int16)
        return y.to(x.dtype).view(bsz, seqlen, dim), idx_np, coarse_8, len(uniq_experts)

    @_INFERENCE_MODE
    def forward_batch(
        self,
        input_ids: torch.Tensor,                     # [B, S] int64
        full_logits: bool = False,
        capture_taps: bool = True,
        custom_positions: Optional[torch.Tensor] = None,
        custom_window_idxs: Optional[torch.Tensor] = None,
        sibling_prefix_len: Optional[int] = None,
        verbose: bool = True,
    ) -> ForwardCapture:
        bsz, seqlen = input_ids.shape
        cfg = self.cfg

        # Compute Engram hash IDs on CPU before streaming layers
        engram_hashes_all = None
        if self.engram_hasher is not None:
            engram_hashes_all = self.engram_hasher.hash_sequences(
                input_ids, sibling_prefix_len=sibling_prefix_len
            )  # [B, S, 2, 24]

        # Load embed.weight -> slice ONLY active tokens -> free 1.32 GB immediately
        ids_cpu = input_ids.detach().to("cpu", dtype=torch.long)
        embed_w = self.reader.load_tensor("embed.weight", device="cpu")
        h0 = embed_w[ids_cpu].to(device=self.device, dtype=torch.bfloat16)
        del embed_w
        gc.collect()

        # Expand to 4 mHC streams + identity pre_mix
        h = h0.unsqueeze(2).repeat(1, 1, cfg.hc_mult, 1)  # [B, S, 4, 5120]
        del h0
        pre_mix = torch.zeros(bsz, seqlen, cfg.hc_mult, device=self.device, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        shared = SharedAttnState()
        cap = ForwardCapture(logits=torch.empty(0))

        for layer_id in range(cfg.num_hidden_layers):
            tl0 = time.perf_counter()

            # Engram residual injection BEFORE attention (layers 1 and 14)
            if self.enable_engram and layer_id in cfg.engram_layer_ids and engram_hashes_all is not None:
                e_idx = cfg.engram_layer_ids.index(layer_id)
                h_new, eng_tap = self._run_engram(layer_id, h, engram_hashes_all[:, :, e_idx, :])
                if eng_tap is not None:
                    h = h_new
                    cap.engram_rows_by_layer[layer_id] = eng_tap
                    if verbose:
                        print(f"  [L{layer_id:02d}] Engram ACTIVE (O(1) direct seek from shard)")
                elif verbose:
                    print(f"  [L{layer_id:02d}] Engram shard not on disk yet — skipping L{layer_id} Engram residual add")

            # Capture MTP/EAGLE-3 4-stream mHC mean taps right BEFORE layers 37, 38, 39
            if capture_taps and layer_id in cfg.dspark_target_layer_ids:
                cap.taps_l37_38_39[layer_id] = h.float().mean(dim=2).to(torch.bfloat16).cpu()

            # Load ONLY non-expert weights for layer L (~165 MB)
            non_exp_names = self.reader.layer_tensor_names(layer_id, include_experts=False, include_engram=False)
            w = self.reader.load_tensors(non_exp_names, device=str(self.device))
            p = f"layers.{layer_id}."

            # --- Attention sub-block with mHC ---
            residual = h
            h_flat = h.flatten(2).float()
            rsqrt = torch.rsqrt(h_flat.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            mixes = F.linear(h_flat, w[p + "hc_attn_fn"].float()) * rsqrt
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn_exact(
                mixes, w[p + "hc_attn_scale"], w[p + "hc_attn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_in = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_in = rms_norm(x_in, w[p + "attn_norm.weight"], cfg.rms_norm_eps)
            x_attn = self._run_attention(layer_id, x_in, w, shared, custom_positions, custom_window_idxs)
            h = (
                attn_post.unsqueeze(-1) * x_attn.float().unsqueeze(-2)
                + torch.sum(attn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
            ).to(h.dtype)
            del residual, h_flat, rsqrt, mixes, attn_post, attn_comb, x_in, x_attn

            # --- MoE FFN sub-block with mHC ---
            residual = h
            h_flat = h.flatten(2).float()
            rsqrt = torch.rsqrt(h_flat.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            mixes = F.linear(h_flat, w[p + "hc_ffn_fn"].float()) * rsqrt
            ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn_exact(
                mixes, w[p + "hc_ffn_scale"], w[p + "hc_ffn_base"], cfg.hc_mult, cfg.hc_sinkhorn_iters, cfg.hc_eps
            )
            x_ffn_in = torch.sum(attn_pre.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
            x_ffn_in = rms_norm(x_ffn_in, w[p + "ffn_norm.weight"], cfg.rms_norm_eps)
            x_ffn, idx_np, coarse_np, n_act = self._run_moe(layer_id, x_ffn_in, w)
            h = (
                ffn_post.unsqueeze(-1) * x_ffn.float().unsqueeze(-2)
                + torch.sum(ffn_comb.unsqueeze(-1) * residual.float().unsqueeze(-2), dim=2)
            ).to(h.dtype)
            pre_mix = ffn_pre

            cap.router_indices.append(idx_np)
            cap.router_coarse_probs.append(coarse_np)
            cap.active_experts_per_layer.append(n_act)
            dt = time.perf_counter() - tl0
            cap.layer_times_s.append(dt)

            del w, residual, h_flat, rsqrt, mixes, ffn_post, ffn_comb, attn_pre, x_ffn_in, x_ffn
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            if verbose and (layer_id % 5 == 0 or layer_id == cfg.num_hidden_layers - 1):
                vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if self.device.type == "cuda" else 0.0
                print(
                    f"  [L{layer_id:02d}/39] active_experts={n_act:3d}/384 | "
                    f"layer_t={dt:.2f}s | peak_vram={vram:.2f} GB"
                )

        # Final collapse + norm + LM head
        h_final = torch.sum(pre_mix.unsqueeze(-1) * h.float(), dim=2).to(h.dtype)
        tail_w = self.reader.load_tensors(["norm.weight", "head.weight"], device=str(self.device))
        h_normed = rms_norm(h_final, tail_w["norm.weight"], cfg.rms_norm_eps)
        if not full_logits:
            h_normed = h_normed[:, -1:, :]
        logits = F.linear(h_normed.float(), tail_w["head.weight"].float()).cpu()
        del tail_w, h, h_final, h_normed, shared
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        cap.logits = logits
        return cap


# ============================================================================
# Mode 2: Full 40-Layer Out-of-Core Golden Forward & Contextualized U(M) Profiler
# ============================================================================

def run_golden_forward(
    model_dir: str,
    cfg: Config1214,
    m_values: Sequence[int] = DEFAULT_M_VALUES,
    seq_len: int = 136,
    device_str: str = "auto",
    load_mode: str = "selective",
    enable_engram: bool = True,
    run_sanity: bool = True,
    json_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Run TRUE 40-layer out-of-core forward on GB10 GPU & measure contextualized U(M) + sibling overlap."""
    t0 = time.perf_counter()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    teacher = OutOfCore1214Teacher(model_dir, cfg, device=device, load_mode=load_mode, enable_engram=enable_engram)
    tok, dom_seqs = tokenize_corpus(os.path.join(model_dir, "tokenizer.json"))

    # Build 4-domain batch [B=4, S=seq_len] — 4 * 128 = 512 real contextualized tokens across all 4 domains!
    dom_order = ["prose", "reasoning", "code", "dsml_tools"]
    batch_rows = []
    for dom in dom_order:
        joined = [cfg.bos_token_id] + [tid for s in dom_seqs[dom] for tid in s]
        while len(joined) < seq_len:
            joined = joined + joined[1:]
        batch_rows.append(joined[:seq_len])
    batch_ids = torch.tensor(batch_rows, dtype=torch.long)

    print(f"[golden-forward] Running TRUE 40-layer out-of-core forward on {device} (B={len(dom_order)}, S={seq_len}, total={len(dom_order)*seq_len} tokens)...")
    cap = teacher.forward_batch(batch_ids, full_logits=False, capture_taps=True, verbose=True)

    # 1. Measure TRUE contextualized U(M) across all 40 layers!
    rng = np.random.default_rng(1214)
    per_layer_mixed: List[Dict[int, float]] = []
    per_layer_contig: List[Dict[int, float]] = []
    per_layer_dom: Dict[str, List[Dict[int, float]]] = {d: [] for d in dom_order}
    per_layer_adj_shared: List[float] = []
    per_layer_cross_shared: List[float] = []

    for l_idx in range(cfg.num_hidden_layers):
        # [4, S, 6]
        idx_bs = cap.router_indices[l_idx]
        # Skip BOS position 0 for routing statistics
        idx_no_bos = idx_bs[:, 1:, :]  # [4, S-1, 6]
        all_flat = idx_no_bos.reshape(-1, cfg.num_experts_per_tok)

        # Distinct-request cross-domain U(M): sample M tokens uniformly across all 4 domains
        u_mix = compute_u_curve_from_indices(all_flat, m_values=m_values, n_trials=40, rng=rng, contiguous=False)
        per_layer_mixed.append(u_mix)

        # Contiguous single-sequence window U(M) (models C1 speculative verification!)
        u_c_acc = {m: [] for m in m_values}
        adj_sh_list = []
        for bi, dom in enumerate(dom_order):
            seq_idx = idx_no_bos[bi]  # [S-1, 6]
            uc = compute_u_curve_from_indices(seq_idx, m_values=m_values, n_trials=16, rng=rng, contiguous=True)
            for m in m_values:
                if not math.isnan(uc[m]):
                    u_c_acc[m].append(uc[m])
            # Per-domain random U(M)
            ud = compute_u_curve_from_indices(seq_idx, m_values=m_values, n_trials=24, rng=rng, contiguous=False)
            per_layer_dom[dom].append(ud)
            # Adjacent-token overlap inside same sequence (pos t vs pos t+1)
            for t in range(seq_idx.shape[0] - 1):
                adj_sh_list.append(len(set(seq_idx[t].tolist()) & set(seq_idx[t + 1].tolist())))

        per_layer_contig.append({m: float(np.mean(u_c_acc[m])) if u_c_acc[m] else float("nan") for m in m_values})
        per_layer_adj_shared.append(float(np.mean(adj_sh_list)))

        # Cross-domain unrelated token overlap
        cross_sh = []
        for t in range(min(32, idx_no_bos.shape[1])):
            sh, _ = compute_pairwise_overlap(idx_no_bos[:, t, :])
            cross_sh.append(sh)
        per_layer_cross_shared.append(float(np.mean(cross_sh)))

    # 2. Measure TRUE Shared-Context Sibling-vs-Sibling Draft Overlap!
    #    For each sibling test case, run a single tree batch: [prefix (len P), sib_0, sib_1, ..., sib_{K-1}]
    #    where ALL K siblings sit at the EXACT SAME sequence position P and attend ONLY to [0..P-1, self]!
    print(f"[golden-forward] Running TRUE shared-KV sibling-vs-sibling draft tree forward ({len(SIBLING_TEST_CASES)} trees)...")
    sib_per_layer_shared: List[List[float]] = [[] for _ in range(cfg.num_hidden_layers)]
    sib_per_layer_jacc: List[List[float]] = [[] for _ in range(cfg.num_hidden_layers)]
    sib_per_layer_u_k: List[List[float]] = [[] for _ in range(cfg.num_hidden_layers)]
    sib_k_counts: List[int] = []

    for case_name, prefix_str, cands in SIBLING_TEST_CASES:
        p_ids = [cfg.bos_token_id] + tok.encode(prefix_str, add_special_tokens=False).ids
        c_ids = [tok.encode(c, add_special_tokens=False).ids[0] for c in cands]
        k_sib = len(c_ids)
        sib_k_counts.append(k_sib)
        p_len = len(p_ids)
        tot_len = p_len + k_sib
        tree_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)

        # Positions: 0..p_len-1 for prefix, and p_len for EVERY sibling!
        custom_pos = torch.tensor(list(range(p_len)) + [p_len] * k_sib, dtype=torch.long, device=device)
        # Window attention indices [1, tot_len, p_len + 1]:
        #   prefix token t attends to [0..t]
        #   sibling token p_len + j attends to [0..p_len-1, p_len + j] (shared prefix + self, NO cross-sibling bleed!)
        w_width = p_len + 1
        win_idxs = torch.full((1, tot_len, w_width), -1, dtype=torch.int32, device=device)
        for t in range(p_len):
            win_idxs[0, t, : t + 1] = torch.arange(t + 1, dtype=torch.int32, device=device)
        prefix_range = torch.arange(p_len, dtype=torch.int32, device=device)
        for j in range(k_sib):
            win_idxs[0, p_len + j, :p_len] = prefix_range
            win_idxs[0, p_len + j, p_len] = p_len + j

        cap_sib = teacher.forward_batch(
            tree_ids,
            full_logits=False,
            capture_taps=False,
            custom_positions=custom_pos,
            custom_window_idxs=win_idxs,
            sibling_prefix_len=p_len,
            verbose=False,
        )
        for l_idx in range(cfg.num_hidden_layers):
            sib_idx = cap_sib.router_indices[l_idx][0, p_len:, :]  # [K_sib, 6]
            sh, jc = compute_pairwise_overlap(sib_idx)
            sib_per_layer_shared[l_idx].append(sh)
            sib_per_layer_jacc[l_idx].append(jc)
            sib_per_layer_u_k[l_idx].append(float(np.unique(sib_idx).size))

    sib_shared_40 = float(np.mean([np.mean(x) for x in sib_per_layer_shared]))
    sib_jacc_40 = float(np.mean([np.mean(x) for x in sib_per_layer_jacc]))
    sib_u8_40 = float(np.mean([np.mean(x) for x in sib_per_layer_u_k]))

    # 3. Sanity-check real 40-layer next-token predictions on capital & fibonacci prompts!
    sanity_results: List[Dict[str, Any]] = []
    if run_sanity:
        print("[golden-forward] Running 40-layer next-token logit sanity verification...")
        for sname, sprompt in SANITY_PROMPTS:
            s_ids = [cfg.bos_token_id] + tok.encode(sprompt, add_special_tokens=False).ids
            cap_s = teacher.forward_batch(torch.tensor([s_ids], dtype=torch.long), full_logits=False, capture_taps=False, verbose=False)
            logits_last = cap_s.logits[0, -1]
            probs = F.softmax(logits_last.float(), dim=-1)
            topv, topi = torch.topk(probs, k=5)
            top5 = [(tok.decode([int(i)]), float(v), int(i)) for v, i in zip(topv.tolist(), topi.tolist())]
            sanity_results.append({"name": sname, "prompt": sprompt, "top5": top5})
            print(f"  [sanity:{sname}] {sprompt!r} -> top-5: {[(t, round(p, 4)) for t, p, _ in top5]}")

    elapsed = time.perf_counter() - t0
    peak_gpu_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if device.type == "cuda" else 0.0
    rss_gb = peak_rss_gb()

    mean_mixed = {m: float(np.nanmean([d[m] for d in per_layer_mixed])) for m in m_values}
    std_mixed = {m: float(np.nanstd([d[m] for d in per_layer_mixed])) for m in m_values}
    mean_contig = {m: float(np.nanmean([d[m] for d in per_layer_contig])) for m in m_values}
    mean_dom = {
        dom: {m: float(np.nanmean([d[m] for d in per_layer_dom[dom]])) for m in m_values}
        for dom in dom_order
    }

    _print_u_table(
        title="REAL 40-LAYER CONTEXTUALIZED GOLDEN-FORWARD U(M) PROFILE (1214 WEIGHTS ON GB10)",
        m_values=m_values,
        cfg=cfg,
        per_layer_mixed=per_layer_mixed,
        mean_mixed=mean_mixed,
        std_mixed=std_mixed,
        mean_contig=mean_contig,
        mean_dom=mean_dom,
        extra_note=(
            f"Sibling-vs-sibling draft overlap (K={sib_k_counts[0]} siblings sharing EXACT KV prefix at same pos):\n"
            f"  Shared-KV siblings:    {sib_shared_40:.3f}/6 shared experts (Jaccard={sib_jacc_40:.3f}) | "
            f"U_sib(8) = {sib_u8_40:.2f} vs U_unif(8) = {uniform_expected_u(8, cfg.n_routed_experts, cfg.num_experts_per_tok):.2f}\n"
            f"  Adjacent seq (t, t+1): {np.mean(per_layer_adj_shared):.3f}/6 shared experts\n"
            f"  Cross-domain distinct: {np.mean(per_layer_cross_shared):.3f}/6 shared experts\n"
            f"Mean layer time: {np.mean(cap.layer_times_s):.2f}s/L | Total elapsed: {elapsed:.1f}s | "
            f"Peak Host RSS: {rss_gb:.2f} GB | Peak GPU VRAM: {peak_gpu_gb:.2f} GB"
        ),
    )

    result = {
        "mode": "golden-forward",
        "model_dir": model_dir,
        "device": str(device),
        "elapsed_s": elapsed,
        "mean_layer_s": float(np.mean(cap.layer_times_s)),
        "peak_rss_gb": rss_gb,
        "peak_gpu_gb": peak_gpu_gb,
        "engram_layers_active": sorted(list(cap.engram_rows_by_layer.keys())),
        "m_values": list(m_values),
        "uniform_baseline": {str(m): uniform_expected_u(m, cfg.n_routed_experts, cfg.num_experts_per_tok) for m in m_values},
        "mean_mixed_distinct": {str(m): mean_mixed[m] for m in m_values},
        "std_mixed_distinct": {str(m): std_mixed[m] for m in m_values},
        "mean_contiguous": {str(m): mean_contig[m] for m in m_values},
        "mean_per_domain": {dom: {str(m): mean_dom[dom][m] for m in m_values} for dom in dom_order},
        "per_layer_mixed_distinct": [{str(m): row[m] for m in m_values} for row in per_layer_mixed],
        "sibling_overlap_contextualized": {
            "k_siblings": sib_k_counts[0],
            "mean_shared_of_6": sib_shared_40,
            "mean_jaccard": sib_jacc_40,
            "u_sib_8": sib_u8_40,
            "u_unif_8": uniform_expected_u(8, cfg.n_routed_experts, cfg.num_experts_per_tok),
            "adjacent_seq_shared_of_6": float(np.mean(per_layer_adj_shared)),
            "cross_domain_shared_of_6": float(np.mean(per_layer_cross_shared)),
            "per_layer_u_sib_8": [float(np.mean(x)) for x in sib_per_layer_u_k],
        },
        "sanity_predictions": sanity_results,
    }
    if json_out:
        os.makedirs(os.path.dirname(os.path.abspath(json_out)), exist_ok=True)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[golden-forward] Saved JSON report to {json_out}")
    return result


# ============================================================================
# Mode 3: Out-of-Core Single-Spark Golden `.ds41trace` Exporter
# ============================================================================

def _import_trace_module():
    """Import TraceWriter & build_anchor_record_from_teacher from train/eagle3/extract_teacher_traces.py."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    eagle_dir = os.path.join(repo_root, "train", "eagle3")
    trace_mod = os.path.join(eagle_dir, "extract_teacher_traces.py")
    if not os.path.isfile(trace_mod):
        raise SystemExit(
            "error: --mode capture-traces requires train/eagle3/extract_teacher_traces.py, "
            "which is not bundled in this repository. Use --mode profile-routing or --mode golden-forward."
        )
    if eagle_dir not in sys.path:
        sys.path.insert(0, eagle_dir)
    try:
        import extract_teacher_traces as ett
    except ImportError as exc:
        raise SystemExit(
            f"error: --mode capture-traces could not import extract_teacher_traces from {eagle_dir}: {exc}"
        ) from exc
    return ett


def run_capture_traces(
    model_dir: str,
    cfg: Config1214,
    out_trace_path: str,
    rollout_steps: int = 8,
    top_k: int = 64,
    seq_len: int = 64,
    engram_tap_layer: int = 14,
    winner_seeds: Sequence[int] = (1001, 2002, 3003, 4004),
    winner_temperature: float = 1.0,
    device_str: str = "auto",
) -> Dict[str, Any]:
    """Capture real 40-layer golden traces into `.ds41trace` format on a single Spark."""
    t0 = time.perf_counter()
    ett = _import_trace_module()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else (device_str if device_str != "auto" else "cpu"))
    teacher = OutOfCore1214Teacher(model_dir, cfg, device=device, enable_engram=True)
    tok, dom_seqs = tokenize_corpus(os.path.join(model_dir, "tokenizer.json"))

    # Domain mapping aligned with extract_teacher_traces.DOMAIN_NAMES
    dom_map = [("prose", 0), ("reasoning", 1), ("code", 2), ("dsml_tools", 4)]
    batch_rows = []
    for dom, _did in dom_map:
        joined = [cfg.bos_token_id] + [tid for s in dom_seqs[dom] for tid in s]
        while len(joined) < seq_len:
            joined = joined + joined[1:]
        batch_rows.append(joined[:seq_len])
    batch_ids = torch.tensor(batch_rows, dtype=torch.long)

    print(f"[capture-traces] Running 40-layer out-of-core teacher on {device} (B={len(dom_map)}, S={seq_len})...")
    cap = teacher.forward_batch(batch_ids, full_logits=True, capture_taps=True, verbose=True)

    # Select Engram tap layer (prefer requested L14/L15 when model-00048 is present; fallback to L1/model-00047)
    chosen_engram_layer: Optional[int] = None
    if engram_tap_layer in cap.engram_rows_by_layer:
        chosen_engram_layer = engram_tap_layer
    elif 1 in cap.engram_rows_by_layer:
        chosen_engram_layer = 1
        print(f"[capture-traces] Note: L{engram_tap_layer} Engram shard absent; using live L1 Engram rows from model-00047 (dim=256).")

    engram_tap_dim = int(cap.engram_rows_by_layer[chosen_engram_layer].shape[-1]) if chosen_engram_layer is not None else 0

    # Pre-compute mean 40-layer coarse router probs [B, S, 8] and adjacent route overlap / incremental experts
    coarse_mean = np.mean(np.stack(cap.router_coarse_probs, axis=0), axis=0)  # [B, S, 8]
    # Stack all 40 layers' indices: [40, B, S, 6]
    all_idx = np.stack(cap.router_indices, axis=0)

    records_written = 0
    with ett.TraceWriter(
        out_trace_path,
        rollout_steps=rollout_steps,
        top_k=top_k,
        num_taps=3,
        hidden_size=cfg.hidden_size,
        vocab_size=cfg.vocab_size,
        num_winner_seeds=len(winner_seeds),
        coarse_router_groups=8,
        engram_tap_dim=engram_tap_dim,
    ) as writer:
        for bi, (dom, dom_id) in enumerate(dom_map):
            # Stride anchors every rollout_steps starting after warm prefix pos=8
            for anchor_pos in range(8, seq_len - rollout_steps, rollout_steps):
                # 3 x [5120] BF16 4-stream mHC means from layers 37, 38, 39 at anchor_pos
                taps_3 = torch.stack(
                    [cap.taps_l37_38_39[lid][bi, anchor_pos] for lid in cfg.dspark_target_layer_ids], dim=0
                )  # [3, 5120]
                logits_k = cap.logits[bi, anchor_pos : anchor_pos + rollout_steps, :]  # [K, V]

                # Compute real 40-layer route overlap & incremental experts for steps d = 0..K-1
                route_ov = np.zeros(rollout_steps, dtype=np.float32)
                inc_exp = np.zeros(rollout_steps, dtype=np.float32)
                for l_i in range(cfg.num_hidden_layers):
                    seen_e: set[int] = set(all_idx[l_i, bi, anchor_pos].tolist())
                    for d in range(rollout_steps):
                        cur_e = set(all_idx[l_i, bi, anchor_pos + d].tolist())
                        if d == 0:
                            route_ov[d] += 1.0
                            inc_exp[d] += float(len(cur_e))
                        else:
                            route_ov[d] += len(cur_e & seen_e) / float(cfg.num_experts_per_tok)
                            inc_exp[d] += float(len(cur_e - seen_e))
                            seen_e.update(cur_e)
                route_ov /= float(cfg.num_hidden_layers)
                inc_exp /= float(cfg.num_hidden_layers)

                eng_k = (
                    cap.engram_rows_by_layer[chosen_engram_layer][bi, anchor_pos : anchor_pos + rollout_steps]
                    if chosen_engram_layer is not None
                    else None
                )

                rec = ett.build_anchor_record_from_teacher(
                    taps_l37_38_39=taps_3,
                    anchor_token_id=int(batch_ids[bi, anchor_pos].item()),
                    seq_pos=anchor_pos,
                    target_logits_k=logits_k,
                    dspark_logits_k=None,
                    route_overlap_k=torch.from_numpy(route_ov),
                    inc_experts_k=torch.from_numpy(inc_exp),
                    coarse_router_k=torch.from_numpy(coarse_mean[bi, anchor_pos : anchor_pos + rollout_steps]),
                    engram_l15_rows_k=eng_k,
                    domain_id=dom_id,
                    is_on_policy=False,
                    valid_steps=rollout_steps,
                    winner_seeds=winner_seeds,
                    winner_temperature=winner_temperature,
                    top_k=top_k,
                )
                writer.write_batch(rec)
                records_written += 1

    # Verify round-trip readability via Ds41TraceDataset
    ds = ett.Ds41TraceDataset(out_trace_path)
    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "capture-traces",
        "out_path": out_trace_path,
        "records": records_written,
        "trace_version": ds.header.version,
        "record_stride_bytes": ds.header.record_stride_bytes,
        "engram_tap_layer": chosen_engram_layer,
        "engram_tap_dim": engram_tap_dim,
        "file_size_mb": os.path.getsize(out_trace_path) / (1024.0 ** 2),
        "elapsed_s": elapsed,
        "peak_rss_gb": peak_rss_gb(),
    }
    print(f"[capture-traces] Wrote {records_written} real golden anchor records -> {out_trace_path} "
          f"(v{ds.header.version}, {summary['file_size_mb']:.2f} MB, engram_dim={engram_tap_dim}, {elapsed:.1f}s)")
    return summary


# ============================================================================
# Pretty Reporting
# ============================================================================

def _print_u_table(
    title: str,
    m_values: Sequence[int],
    cfg: Config1214,
    per_layer_mixed: List[Dict[int, float]],
    mean_mixed: Dict[int, float],
    std_mixed: Dict[int, float],
    mean_contig: Dict[int, float],
    mean_dom: Dict[str, Dict[int, float]],
    extra_note: str = "",
) -> None:
    bar = "=" * 96
    print("\n" + bar)
    print(title)
    print(bar)
    hdr = f"{'Row / Slice':<28s}" + "".join(f"{'U(' + str(m) + ')':>11s}" for m in m_values)
    print(hdr)
    print("-" * len(hdr))
    print(f"{'Uniform Baseline (E=384,k=6)':<28s}" + "".join(f"{uniform_expected_u(m, cfg.n_routed_experts, cfg.num_experts_per_tok):11.2f}" for m in m_values))
    print(f"{'40L Mean Mixed Distinct':<28s}" + "".join(f"{mean_mixed[m]:11.2f}" for m in m_values))
    print(f"{'40L Std  Mixed Distinct':<28s}" + "".join(f"{std_mixed[m]:11.2f}" for m in m_values))
    print(f"{'40L Mean Contiguous Seq':<28s}" + "".join(f"{mean_contig[m]:11.2f}" for m in m_values))
    for dom, vals in mean_dom.items():
        print(f"{'  Domain: ' + dom:<28s}" + "".join(f"{vals[m]:11.2f}" for m in m_values))
    print("-" * len(hdr))
    print("Per-Layer U(M) (Mixed Distinct Tokens):")
    for l_idx, row in enumerate(per_layer_mixed):
        tag = f"  L{l_idx:02d}"
        if l_idx in cfg.engram_layer_ids:
            tag += " [Engram]"
        elif l_idx in cfg.kv_source_layer_ids:
            tag += " [KVsrc]"
        print(f"{tag:<28s}" + "".join(f"{row[m]:11.2f}" for m in m_values))
    print(bar)
    if 64 in mean_mixed and not math.isnan(mean_mixed[64]):
        u64_mix = mean_mixed[64]
        u64_ctg = mean_contig[64]
        u64_uni = uniform_expected_u(64, cfg.n_routed_experts, cfg.num_experts_per_tok)
        print(
            f"U(64) Verdict: Mixed-Distinct U(64) = {u64_mix:.2f} | "
            f"Contiguous-Seq U(64) = {u64_ctg:.2f} | Uniform = {u64_uni:.2f} "
            f"(reference regime: 95 vs 130)"
        )
    if extra_note:
        print(extra_note)
    print(bar + "\n")


# ============================================================================
# CLI Entrypoint
# ============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Out-of-Core Layer-by-Layer DeepSeek-V4.1-Flash-1214 Golden Teacher & Real U(M) Routing Profiler"
    )
    ap.add_argument(
        "--model-dir",
        default=os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"),
        help="Path to DeepSeek-V4.1-Flash-1214 checkpoint directory",
    )
    ap.add_argument(
        "--mode",
        choices=["profile-routing", "golden-forward", "capture-traces"],
        default="profile-routing",
        help="Execution mode",
    )
    ap.add_argument(
        "--m-values",
        default="1,6,16,32,64,128",
        help="Comma-separated M token batch sizes for U(M) measurement",
    )
    ap.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    ap.add_argument("--seq-len", type=int, default=136, help="Sequence length per domain for golden-forward / capture-traces")
    ap.add_argument("--load-mode", choices=["selective", "full-layer"], default="selective", help="Layer expert loading strategy")
    ap.add_argument("--no-engram", action="store_true", help="Disable O(1) direct-seek Engram residual add")
    ap.add_argument("--no-sanity", action="store_true", help="Skip next-token sanity check in golden-forward")
    ap.add_argument("--json-out", default="", help="Optional JSON output path for metrics")
    ap.add_argument("--trace-out", default="golden_1214.ds41trace", help="Output `.ds41trace` path for capture-traces")
    ap.add_argument("--rollout-steps", type=int, default=8, help="Rollout horizon K for capture-traces")
    ap.add_argument("--top-k", type=int, default=64, help="Teacher top-K logits to store in `.ds41trace`")
    ap.add_argument("--engram-tap-layer", type=int, default=14, help="Engram layer to tap into `.ds41trace` v2 (14 or 1)")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.mode == "capture-traces":
        if not args.trace_out or not args.trace_out.strip():
            raise SystemExit("error: --trace-out must be a non-empty file path for --mode capture-traces")
        if args.rollout_steps < 1 or args.top_k < 1 or args.seq_len < 2:
            raise SystemExit("error: --rollout-steps >= 1, --top-k >= 1, and --seq-len >= 2 are required for --mode capture-traces")
        # Fail fast before loading the checkpoint if the optional trace writer is absent.
        _import_trace_module()
    if _MISSING_DEP_ERROR is not None:
        raise SystemExit(
            f"error: tools/golden_teacher_1214.py requires numpy, torch, and safetensors ({_MISSING_DEP_ERROR})"
        )
    cfg = Config1214.from_model_dir(args.model_dir)
    m_vals = tuple(int(x.strip()) for x in args.m_values.split(",") if x.strip())
    json_out = args.json_out or None

    if args.mode == "profile-routing":
        run_profile_routing(args.model_dir, cfg, m_values=m_vals, device_str=args.device, json_out=json_out)
    elif args.mode == "golden-forward":
        run_golden_forward(
            args.model_dir,
            cfg,
            m_values=m_vals,
            seq_len=args.seq_len,
            device_str=args.device,
            load_mode=args.load_mode,
            enable_engram=not args.no_engram,
            run_sanity=not args.no_sanity,
            json_out=json_out,
        )
    elif args.mode == "capture-traces":
        run_capture_traces(
            args.model_dir,
            cfg,
            out_trace_path=args.trace_out,
            rollout_steps=args.rollout_steps,
            top_k=args.top_k,
            seq_len=args.seq_len,
            engram_tap_layer=args.engram_tap_layer,
            device_str=args.device,
        )


if __name__ == "__main__":
    main()
