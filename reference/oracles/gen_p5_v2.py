#!/usr/bin/env python3
"""Generate Wave P5 ``bml.conformance.v2`` oracle cassettes (7 fixtures).

Expands the conformance suite from 417 to 424 pinned oracle cassettes:
  1. array/npy_roundtrip              - NumPy .npy (v1.0 C/F-order f64/f32/i64/bool) + .npz round-trip
  2. torch/gguf_kquants               - GGML Q4_K, Q5_K, Q6_K, Q8_K super-block dequant + PyTorch matmul/backward
  3. torch/safetensors_roundtrip      - HuggingFace safetensors v1 (F64/F32/F16/BF16/I64/U8 + __metadata__)
  4. torch/rmsnorm_rope_swiglu_gqa    - RmsNorm (fwd+bwd), RoPE (NeoX & Interleaved), SwiGLU MLP, GQA (prefill & KV-cache)
  5. sci/linprog_ipm_large            - 30x60 coupled resource-allocation LP vs SciPy HiGHS
  6. sci/linprog_ipm_eq_bounds        - Mixed ub + redundant eq + negative/finite/unbounded box bounds vs SciPy HiGHS
  7. frame/bsqlite_sql_queries        - SQL WHERE/GROUP BY/HAVING, LEFT JOIN with NULLs, and window functions vs Python sqlite3
"""

from __future__ import annotations

import argparse
import io
import json
import sqlite3
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

ORACLES_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ORACLES_DIR.parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import (  # noqa: E402
    FIXTURES_DIR,
    SCHEMA_V2,
    arr,
    make_fixture,
    scalar,
)

GENERATOR = "reference/oracles/gen_p5_v2.py"
GENERATED_ON_P5 = "2026-12-31"
TOL_TIGHT = {"rtol": 1e-11, "atol": 1e-11}
TOL_F32 = {"rtol": 1e-6, "atol": 1e-6}
TOL_LP = {"rtol": 1e-6, "atol": 1e-6}


def _load_pinned_versions() -> tuple[dict[str, str], dict[str, str]]:
    s1 = json.loads((REFERENCE_DIR / "versions-stage1.json").read_text(encoding="utf-8"))
    ext = json.loads((REFERENCE_DIR / "versions-external.json").read_text(encoding="utf-8"))
    return (
        {str(k): str(v) for k, v in s1.get("packages", {}).items()},
        {str(k): str(v) for k, v in ext.get("packages", {}).items()},
    )


def _det_array(shape: tuple[int, ...], seed_offset: int, scale: float = 0.5) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    raw = (((idx * 19 + seed_offset * 13 + 11) % 37) - 18).astype(np.float64) / 18.0
    return (raw * scale).reshape(shape)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align_bytes(buf: bytearray, alignment: int = 32) -> None:
    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))


# ===========================================================================
# 1. array/npy_roundtrip
# ===========================================================================

def fixture_array_npy_roundtrip(s1_ver: dict[str, str]) -> dict[str, Any]:
    a_f64 = np.array([[1.25, -2.5, 3.75], [0.0, 42.125, -0.0625]], dtype="<f8")
    a_f32_f = np.asfortranarray(
        np.arange(1, 13, dtype="<f4").reshape(2, 2, 3) * np.float32(0.25) - np.float32(1.0)
    )
    a_i64 = np.array([-9000000001, -1, 0, 7, 12345678901], dtype="<i8")
    a_bool = np.array([True, False, True, True, False, False], dtype="|b1")

    def to_npy_hex(x: np.ndarray) -> str:
        bio = io.BytesIO()
        np.save(bio, x, allow_pickle=False)
        return bio.getvalue().hex()

    npz_a = np.array([[10.5, -3.25], [7.0, 0.5]], dtype="<f8")
    npz_b = np.array([100, -200, 300], dtype="<i8")
    bio_npz = io.BytesIO()
    np.savez(bio_npz, alpha=npz_a, beta=npz_b)
    npz_hex = bio_npz.getvalue().hex()

    return make_fixture(
        id="array/npy_roundtrip",
        schema=SCHEMA_V2,
        upstream_package="numpy",
        upstream_version=s1_ver["numpy"],
        upstream_function="numpy.save",
        operation="npy_npz_roundtrip",
        inputs={
            "f64_c_hex": to_npy_hex(a_f64),
            "f32_f_hex": to_npy_hex(a_f32_f),
            "i64_1d_hex": to_npy_hex(a_i64),
            "bool_1d_hex": to_npy_hex(a_bool),
            "npz_hex": npz_hex,
        },
        options={},
        outputs={
            "f64_c": arr(a_f64, "f64"),
            "f32_f": arr(a_f32_f.astype(np.float64), "f64"),
            "i64_1d": arr(a_i64, "i64"),
            "bool_1d": arr(a_bool.astype(np.int64), "i64"),
            "npz_a": arr(npz_a, "f64"),
            "npz_b": arr(npz_b, "i64"),
            "roundtrip_ok": 1,
        },
        comparators={
            "f64_c": {"kind": "close", **TOL_TIGHT},
            "f32_f": {"kind": "close", **TOL_F32},
            "i64_1d": {"kind": "int_exact"},
            "bool_1d": {"kind": "int_exact"},
            "npz_a": {"kind": "close", **TOL_TIGHT},
            "npz_b": {"kind": "int_exact"},
            "roundtrip_ok": {"kind": "int_exact"},
        },
        tolerance=TOL_TIGHT,
        generator=GENERATOR,
        recipe="NumPy .npy v1.0 (f64 C-order, 3D f32 F-order, i64, bool) and STORE .npz bidirectional decode/re-encode round-trip.",
        notes=f"Generated on runtime numpy {np.__version__} against pinned stage1 manifest.",
        generated_on=GENERATED_ON_P5,
    )


# ===========================================================================
# 2. torch/gguf_kquants (Q4_K, Q5_K, Q6_K, Q8_K)
# ===========================================================================

def _make_q4_k_blocks(n_blocks: int, seed: int) -> bytes:
    out = bytearray()
    for b in range(n_blocks):
        # f16 d = 0.03125 (0x2800), dmin = 0.015625 (0x2400)
        out.extend(struct.pack("<HH", 0x2800, 0x2400))
        for s in range(12):
            out.append(((b * 17 + s * 11 + seed) % 61) + 1)
        for q in range(128):
            lo = (b * 5 + q * 3 + seed) & 0x0F
            hi = (b * 7 + q * 5 + seed + 3) & 0x0F
            out.append(lo | (hi << 4))
    return bytes(out)


def _make_q5_k_blocks(n_blocks: int, seed: int) -> bytes:
    out = bytearray()
    for b in range(n_blocks):
        out.extend(struct.pack("<HH", 0x2400, 0x2000))
        for s in range(12):
            out.append(((b * 13 + s * 7 + seed) % 59) + 1)
        for h in range(32):
            out.append((b * 29 + h * 19 + seed) & 0xFF)
        for q in range(128):
            lo = (b * 3 + q * 7 + seed) & 0x0F
            hi = (b * 11 + q * 2 + seed + 1) & 0x0F
            out.append(lo | (hi << 4))
    return bytes(out)


def _make_q6_k_blocks(n_blocks: int, seed: int) -> bytes:
    out = bytearray()
    for b in range(n_blocks):
        for i in range(128):
            out.append((b * 17 + i * 5 + seed) & 0xFF)
        for i in range(64):
            out.append((b * 23 + i * 7 + seed) & 0xFF)
        for s in range(16):
            sc = ((b * 5 + s * 3 + seed) % 15) - 7
            out.extend(struct.pack("<b", sc))
        # f16 d = 0.0078125 (0x2000)
        out.extend(struct.pack("<H", 0x2000))
    return bytes(out)


def _make_q8_k_blocks(n_blocks: int, seed: int) -> bytes:
    out = bytearray()
    for b in range(n_blocks):
        out.extend(struct.pack("<f", 0.005 if b % 2 == 0 else -0.0075))
        qs = []
        for j in range(256):
            q = ((b * 19 + j * 11 + seed) % 25) - 12
            qs.append(q)
            out.extend(struct.pack("<b", q))
        for g in range(16):
            bsum = sum(qs[g * 16 : (g + 1) * 16])
            out.extend(struct.pack("<h", bsum))
    return bytes(out)


def fixture_torch_gguf_kquants(ext_ver: dict[str, str]) -> dict[str, Any]:
    import gguf
    import torch
    import torch.nn.functional as F

    # 2 super-blocks = 512 elements -> shape [2, 256] row-major (inner-first dims [256, 2])
    q4k_raw = _make_q4_k_blocks(2, 11)
    q5k_raw = _make_q5_k_blocks(2, 23)
    q6k_raw = _make_q6_k_blocks(2, 37)
    q8k_raw = _make_q8_k_blocks(2, 53)

    specs = [
        ("w_q4_k", 12, q4k_raw),
        ("w_q5_k", 13, q5k_raw),
        ("w_q6_k", 14, q6k_raw),
        ("w_q8_k", 15, q8k_raw),
    ]

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(specs), 1))
    buf.extend(_gguf_str("general.architecture"))
    buf.extend(struct.pack("<I", 8))
    buf.extend(_gguf_str("bml-kquant"))

    offset = 0
    for name, qtype, raw in specs:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<IQQIQ", 2, 256, 2, qtype, offset))
        aligned = ((len(raw) + 31) // 32) * 32
        offset += aligned
    _align_bytes(buf, 32)
    for _, _, raw in specs:
        buf.extend(raw)
        _align_bytes(buf, 32)

    gguf_bytes = bytes(buf)

    # Canonical GGML dequantization via official `gguf.dequantize` (Q4_K/Q5_K/Q6_K)
    # and exact GGML block_q8_K formula (f32 d + 256 x i8 qs + 16 x i16 bsums = 292 B/block)
    w4k = gguf.dequantize(np.frombuffer(q4k_raw, dtype=np.uint8), gguf.GGMLQuantizationType.Q4_K).astype(np.float64).reshape(2, 256)
    w5k = gguf.dequantize(np.frombuffer(q5k_raw, dtype=np.uint8), gguf.GGMLQuantizationType.Q5_K).astype(np.float64).reshape(2, 256)
    w6k = gguf.dequantize(np.frombuffer(q6k_raw, dtype=np.uint8), gguf.GGMLQuantizationType.Q6_K).astype(np.float64).reshape(2, 256)
    w8k_rows = []
    for blk in range(2):
        off = blk * 292
        d_val = np.float32(struct.unpack_from("<f", q8k_raw, off)[0])
        qs_i8 = np.frombuffer(q8k_raw, dtype="<i1", count=256, offset=off + 4).astype(np.float32)
        w8k_rows.append((d_val * qs_i8).astype(np.float64))
    w8k = np.stack(w8k_rows, axis=0)

    x_np = _det_array((256, 3), 311, scale=0.25)
    tgt_np = _det_array((2, 3), 313, scale=0.5)

    t4 = torch.tensor(w4k, dtype=torch.float64, requires_grad=True)
    t5 = torch.tensor(w5k, dtype=torch.float64, requires_grad=False)
    t6 = torch.tensor(w6k, dtype=torch.float64, requires_grad=False)
    t8 = torch.tensor(w8k, dtype=torch.float64, requires_grad=False)
    tx = torch.tensor(x_np, dtype=torch.float64)
    tt = torch.tensor(tgt_np, dtype=torch.float64)

    out_t = (t4 @ tx) + (t5 @ tx) + (t6 @ tx) + (t8 @ tx)
    loss_t = F.mse_loss(out_t, tt)
    loss_t.backward()

    return make_fixture(
        id="torch/gguf_kquants",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.matmul",
        operation="gguf_kquants_decode",
        inputs={
            "gguf_hex": gguf_bytes.hex(),
            "X": arr(x_np, "f64"),
            "target": arr(tgt_np, "f64"),
        },
        options={},
        outputs={
            "w_q4_k": arr(w4k, "f64"),
            "w_q5_k": arr(w5k, "f64"),
            "w_q6_k": arr(w6k, "f64"),
            "w_q8_k": arr(w8k, "f64"),
            "out": arr(out_t.detach().numpy(), "f64"),
            "loss": scalar(float(loss_t.item()), "f64"),
            "grad_q4_k": arr(t4.grad.detach().numpy(), "f64"),
        },
        comparators={
            "w_q4_k": {"kind": "close", **TOL_F32},
            "w_q5_k": {"kind": "close", **TOL_F32},
            "w_q6_k": {"kind": "close", **TOL_F32},
            "w_q8_k": {"kind": "close", **TOL_F32},
            "out": {"kind": "close", **TOL_F32},
            "loss": {"kind": "close", **TOL_F32},
            "grad_q4_k": {"kind": "close", **TOL_F32},
        },
        tolerance=TOL_F32,
        generator=GENERATOR,
        recipe="GGUF v3 binary with 2-superblock [2, 256] Q4_K, Q5_K, Q6_K, Q8_K tensors verified against gguf.dequantize + PyTorch matmul/MSE backward.",
        notes=f"Generated on runtime torch {torch.__version__} and gguf {getattr(gguf, '__version__', 'installed')}.",
        generated_on=GENERATED_ON_P5,
    )


# ===========================================================================
# 3. torch/safetensors_roundtrip
# ===========================================================================

def fixture_torch_safetensors_roundtrip(ext_ver: dict[str, str]) -> dict[str, Any]:
    import safetensors
    import safetensors.torch as st_torch
    import torch

    t_f64 = torch.tensor([[1.5, -2.25, 0.125], [3.0, -0.5, 4.75]], dtype=torch.float64)
    t_f32 = torch.tensor([[0.25, -1.5], [2.75, 0.0]], dtype=torch.float32)
    t_f16 = torch.tensor([1.0, -0.5, 0.25, 3.5], dtype=torch.float16)
    t_bf16 = torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=torch.bfloat16)
    t_i64 = torch.tensor([-100000000000, 0, 42, 99999999999], dtype=torch.int64)
    t_u8 = torch.tensor([0, 17, 128, 255], dtype=torch.uint8)

    raw = st_torch.save(
        {
            "t_f64": t_f64,
            "t_f32": t_f32,
            "t_f16": t_f16,
            "t_bf16": t_bf16,
            "t_i64": t_i64,
            "t_u8": t_u8,
        },
        metadata={"format": "pt", "source": "bml-p5"},
    )

    return make_fixture(
        id="torch/safetensors_roundtrip",
        schema=SCHEMA_V2,
        upstream_package="safetensors",
        upstream_version=ext_ver["safetensors"],
        upstream_function="safetensors.torch.save",
        operation="safetensors_roundtrip",
        inputs={"st_hex": raw.hex()},
        options={},
        outputs={
            "t_f64": arr(t_f64.numpy(), "f64"),
            "t_f32": arr(t_f32.double().numpy(), "f64"),
            "t_f16": arr(t_f16.double().numpy(), "f64"),
            "t_bf16": arr(t_bf16.float().double().numpy(), "f64"),
            "t_i64": arr(t_i64.numpy(), "i64"),
            "t_u8": arr(t_u8.to(torch.int64).numpy(), "i64"),
            "meta_format": "pt",
            "meta_source": "bml-p5",
            "roundtrip_ok": 1,
        },
        comparators={
            "t_f64": {"kind": "close", **TOL_TIGHT},
            "t_f32": {"kind": "close", **TOL_F32},
            "t_f16": {"kind": "close", **TOL_F32},
            "t_bf16": {"kind": "close", **TOL_F32},
            "t_i64": {"kind": "int_exact"},
            "t_u8": {"kind": "int_exact"},
            "meta_format": {"kind": "exact"},
            "meta_source": {"kind": "exact"},
            "roundtrip_ok": {"kind": "int_exact"},
        },
        tolerance=TOL_TIGHT,
        generator=GENERATOR,
        recipe="HuggingFace safetensors v1 buffer with F64, F32, F16, BF16, I64, U8 tensors and __metadata__ decoded and re-encoded round-trip.",
        notes=f"Generated with safetensors {safetensors.__version__} and torch {torch.__version__}.",
        generated_on=GENERATED_ON_P5,
    )


# ===========================================================================
# 4. torch/rmsnorm_rope_swiglu_gqa
# ===========================================================================

def fixture_torch_rmsnorm_rope_swiglu_gqa(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    # Dimensions: seq=3, hidden=8, inter=12, n_heads=4, n_kv_heads=2, head_dim=2, eps=1e-5, theta=100000.0
    # Also test RoPE with head_dim=4 so NeoX vs Interleaved are distinct!
    eps = 1e-5
    theta = 100000.0

    # 1) RmsNorm forward + backward on [2, 8]
    x_rms_np = _det_array((2, 8), 401, scale=1.2)
    w_rms_np = _det_array((8,), 409, scale=0.8) + 1.0
    dy_rms_np = _det_array((2, 8), 419, scale=0.7)

    x_rms = torch.tensor(x_rms_np, dtype=torch.float64, requires_grad=True)
    w_rms = torch.tensor(w_rms_np, dtype=torch.float64, requires_grad=True)
    dy_rms = torch.tensor(dy_rms_np, dtype=torch.float64)
    y_rms = x_rms * torch.rsqrt(x_rms.pow(2).mean(-1, keepdim=True) + eps) * w_rms
    (y_rms * dy_rms).sum().backward()

    # 2) RoPE NeoX & Interleaved on [3, 2, 4] (seq=3, heads=2, head_dim=4)
    x_rope_np = _det_array((3, 2, 4), 421, scale=1.0)
    x_rope = torch.tensor(x_rope_np, dtype=torch.float64)
    pos = torch.arange(3, dtype=torch.float64)
    freqs = 1.0 / (theta ** (torch.arange(0, 2, dtype=torch.float64) * 2.0 / 4.0))
    angles = pos[:, None] * freqs[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]

    rope_neox = torch.cat(
        [x_rope[..., :2] * cos - x_rope[..., 2:] * sin, x_rope[..., :2] * sin + x_rope[..., 2:] * cos],
        dim=-1,
    )
    rope_inter = torch.empty_like(x_rope)
    rope_inter[..., 0::2] = x_rope[..., 0::2] * cos - x_rope[..., 1::2] * sin
    rope_inter[..., 1::2] = x_rope[..., 0::2] * sin + x_rope[..., 1::2] * cos

    # 3) SwiGLU MLP on [2, 8] -> inter=12 -> [2, 8]
    w_gate_np = _det_array((12, 8), 431, scale=0.4)
    w_up_np = _det_array((12, 8), 433, scale=0.4)
    w_down_np = _det_array((8, 12), 439, scale=0.4)
    x_mlp = torch.tensor(x_rms_np, dtype=torch.float64)
    y_swiglu = (
        F.silu(x_mlp @ torch.tensor(w_gate_np, dtype=torch.float64).T)
        * (x_mlp @ torch.tensor(w_up_np, dtype=torch.float64).T)
    ) @ torch.tensor(w_down_np, dtype=torch.float64).T

    # 4) GroupedQueryAttention (hidden=16, n_heads=4, n_kv_heads=2, head_dim=4, seq=3, NeoX RoPE, causal)
    x_gqa_np = _det_array((3, 16), 443, scale=0.6)
    wq_np = _det_array((16, 16), 449, scale=0.35)
    wk_np = _det_array((8, 16), 457, scale=0.35)
    wv_np = _det_array((8, 16), 461, scale=0.35)
    wo_np = _det_array((16, 16), 463, scale=0.35)

    xg = torch.tensor(x_gqa_np, dtype=torch.float64)
    q = (xg @ torch.tensor(wq_np, dtype=torch.float64).T).view(3, 4, 4)
    k = (xg @ torch.tensor(wk_np, dtype=torch.float64).T).view(3, 2, 4)
    v = (xg @ torch.tensor(wv_np, dtype=torch.float64).T).view(3, 2, 4)

    q_rot = torch.cat([q[..., :2] * cos - q[..., 2:] * sin, q[..., :2] * sin + q[..., 2:] * cos], dim=-1)
    k_rot = torch.cat([k[..., :2] * cos - k[..., 2:] * sin, k[..., :2] * sin + k[..., 2:] * cos], dim=-1)
    k_rep = k_rot.repeat_interleave(2, dim=1)
    v_rep = v.repeat_interleave(2, dim=1)
    scores = torch.einsum("shd,thd->hst", q_rot, k_rep) / (4.0 ** 0.5)
    mask = torch.triu(torch.full((3, 3), float("-inf"), dtype=torch.float64), diagonal=1)
    probs = torch.softmax(scores + mask[None, :, :], dim=-1)
    ctx = torch.einsum("hst,thd->shd", probs, v_rep).reshape(3, 16)
    y_gqa = ctx @ torch.tensor(wo_np, dtype=torch.float64).T

    return make_fixture(
        id="torch/rmsnorm_rope_swiglu_gqa",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.nn.functional.scaled_dot_product_attention",
        operation="rmsnorm_rope_swiglu_gqa",
        inputs={
            "x_rms": arr(x_rms_np, "f64"),
            "w_rms": arr(w_rms_np, "f64"),
            "dy_rms": arr(dy_rms_np, "f64"),
            "x_rope": arr(x_rope_np, "f64"),
            "w_gate": arr(w_gate_np, "f64"),
            "w_up": arr(w_up_np, "f64"),
            "w_down": arr(w_down_np, "f64"),
            "x_gqa": arr(x_gqa_np, "f64"),
            "w_q": arr(wq_np, "f64"),
            "w_k": arr(wk_np, "f64"),
            "w_v": arr(wv_np, "f64"),
            "w_o": arr(wo_np, "f64"),
        },
        options={"eps": eps, "rope_theta": theta},
        outputs={
            "rms_y": arr(y_rms.detach().numpy(), "f64"),
            "rms_dx": arr(x_rms.grad.detach().numpy(), "f64"),
            "rms_dw": arr(w_rms.grad.detach().numpy(), "f64"),
            "rope_neox": arr(rope_neox.numpy(), "f64"),
            "rope_interleaved": arr(rope_inter.numpy(), "f64"),
            "swiglu_y": arr(y_swiglu.numpy(), "f64"),
            "gqa_prefill": arr(y_gqa.numpy(), "f64"),
            "gqa_cached": arr(y_gqa.numpy(), "f64"),
        },
        comparators={
            "rms_y": {"kind": "close", **TOL_TIGHT},
            "rms_dx": {"kind": "close", **TOL_TIGHT},
            "rms_dw": {"kind": "close", **TOL_TIGHT},
            "rope_neox": {"kind": "close", **TOL_TIGHT},
            "rope_interleaved": {"kind": "close", **TOL_TIGHT},
            "swiglu_y": {"kind": "close", **TOL_TIGHT},
            "gqa_prefill": {"kind": "close", **TOL_TIGHT},
            "gqa_cached": {"kind": "close", **TOL_TIGHT},
        },
        tolerance=TOL_TIGHT,
        generator=GENERATOR,
        recipe="PyTorch float64 parity for RmsNorm forward/backward, RoPE NeoX & Interleaved (theta=100000), SwiGLU MLP, and GQA causal prefill + KV-cache decode.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P5,
    )


# ===========================================================================
# 5 & 6. sci/linprog_ipm_large & sci/linprog_ipm_eq_bounds
# ===========================================================================

def fixture_sci_linprog_ipm_large(s1_ver: dict[str, str]) -> dict[str, Any]:
    # 30 constraints x 60 variables coupled LP with unique strictly interior-bounded optimum
    m_ub, n = 30, 60
    c = np.array([-2.0 - ((j * 7 + 3) % 13) * 0.25 + (j % 5) * 0.3 for j in range(n)], dtype=np.float64)
    A_ub = np.zeros((m_ub, n), dtype=np.float64)
    b_ub = np.zeros(m_ub, dtype=np.float64)
    for i in range(m_ub):
        for k in range(6):
            col = (i * 2 + k * 9) % n
            A_ub[i, col] += 1.0 + ((i + k) % 4) * 0.5
        b_ub[i] = 10.0 + (i % 5) * 1.5
    lb = np.zeros(n, dtype=np.float64)
    ub = np.full(n, 3.0, dtype=np.float64)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
    assert res.success, f"HiGHS failed: {res.message}"

    import scipy
    return make_fixture(
        id="sci/linprog_ipm_large",
        schema=SCHEMA_V2,
        upstream_package="scipy",
        upstream_version=s1_ver["scipy"],
        upstream_function="scipy.optimize.linprog",
        operation="linprog_ipm_large",
        inputs={
            "c": arr(c, "f64"),
            "A_ub": arr(A_ub, "f64"),
            "b_ub": arr(b_ub, "f64"),
            "lb": arr(lb, "f64"),
            "ub": arr(ub, "f64"),
        },
        options={"max_iter": 200},
        outputs={
            "fun": scalar(float(res.fun), "f64"),
            "status": 0,
            "max_ub_violation": 0.0,
            "max_bound_violation": 0.0,
        },
        comparators={
            "fun": {"kind": "close", **TOL_LP},
            "status": {"kind": "int_exact"},
            "max_ub_violation": {"kind": "close", "rtol": 0.0, "atol": 1e-6},
            "max_bound_violation": {"kind": "close", "rtol": 0.0, "atol": 1e-6},
        },
        tolerance=TOL_LP,
        generator=GENERATOR,
        recipe="30x60 coupled inequality-constrained box-bounded LP verified against SciPy HiGHS (objective parity + primal feasibility).",
        notes=f"Generated on runtime scipy {scipy.__version__}.",
        generated_on=GENERATED_ON_P5,
    )


def fixture_sci_linprog_ipm_eq_bounds(s1_ver: dict[str, str]) -> dict[str, Any]:
    # 12 variables, 4 inequalities, 4 equalities (4th row is redundant sum of rows 0+1 to test lp_reduce_equalities),
    # mixed negative lower bounds, finite upper bounds, and unbounded variables.
    c = np.array([1.5, -2.2, 0.8, -1.4, 2.0, -0.9, 1.1, -1.7, 0.6, -2.5, 1.3, -0.7], dtype=np.float64)
    A_ub = np.array(
        [
            [1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.5, 0.0, 1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 1.5, 0.0, 0.0, 2.0],
            [0.5, 0.5, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    b_ub = np.array([6.0, 7.0, 8.0, 10.0], dtype=np.float64)

    A_eq = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            # Redundant row = row0 + row1
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    b_eq = np.array([4.0, 5.0, 3.0, 9.0], dtype=np.float64)

    lb = np.array([-2.0, -1.0, 0.0, 0.0, -1.5, 0.0, 0.0, -0.5, 0.0, -1.0, 0.0, 0.0], dtype=np.float64)
    ub = np.array([4.0, 3.5, 4.0, 5.0, 4.0, 3.0, 5.0, 4.0, 4.0, 3.5, 4.0, 4.0], dtype=np.float64)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lb, ub)), method="highs")
    assert res.success, f"HiGHS failed: {res.message}"

    import scipy
    return make_fixture(
        id="sci/linprog_ipm_eq_bounds",
        schema=SCHEMA_V2,
        upstream_package="scipy",
        upstream_version=s1_ver["scipy"],
        upstream_function="scipy.optimize.linprog",
        operation="linprog_ipm_eq_bounds",
        inputs={
            "c": arr(c, "f64"),
            "A_ub": arr(A_ub, "f64"),
            "b_ub": arr(b_ub, "f64"),
            "A_eq": arr(A_eq, "f64"),
            "b_eq": arr(b_eq, "f64"),
            "lb": arr(lb, "f64"),
            "ub": arr(ub, "f64"),
        },
        options={"max_iter": 200},
        outputs={
            "fun": scalar(float(res.fun), "f64"),
            "status": 0,
            "max_ub_violation": 0.0,
            "max_eq_violation": 0.0,
            "max_bound_violation": 0.0,
        },
        comparators={
            "fun": {"kind": "close", **TOL_LP},
            "status": {"kind": "int_exact"},
            "max_ub_violation": {"kind": "close", "rtol": 0.0, "atol": 1e-6},
            "max_eq_violation": {"kind": "close", "rtol": 0.0, "atol": 1e-6},
            "max_bound_violation": {"kind": "close", "rtol": 0.0, "atol": 1e-6},
        },
        tolerance=TOL_LP,
        generator=GENERATOR,
        recipe="12-var LP with inequalities, 4 equalities including a linearly dependent redundant row, and mixed negative/positive box bounds vs SciPy HiGHS.",
        notes=f"Generated on runtime scipy {scipy.__version__}.",
        generated_on=GENERATED_ON_P5,
    )


# ===========================================================================
# 7. frame/bsqlite_sql_queries
# ===========================================================================

def fixture_frame_bsqlite_sql_queries() -> dict[str, Any]:
    orders_spec = {
        "columns": [
            {"name": "order_id", "dtype": "i64", "data": [1, 2, 3, 4, 5, 6]},
            {"name": "cust_id", "dtype": "i64", "data": [10, 20, 10, 30, 20, 99]},
            {"name": "region", "dtype": "str", "data": ["east", "west", "east", "west", "east", "north"]},
            {
                "name": "amount",
                "dtype": "f64",
                "data": [120.0, 80.5, 45.0, 0.0, 210.0, 50.0],
                "valid": [True, True, True, False, True, True],
            },
            {"name": "paid", "dtype": "bool", "data": [True, True, False, True, True, True]},
        ]
    }
    customers_spec = {
        "columns": [
            {"name": "cust_id", "dtype": "i64", "data": [10, 20, 30]},
            {"name": "tier", "dtype": "str", "data": ["gold", "silver", "bronze"]},
        ]
    }

    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE orders (order_id INTEGER, cust_id INTEGER, region TEXT, amount DOUBLE, paid BOOLEAN)")
    for i in range(6):
        amt = orders_spec["columns"][3]["data"][i] if orders_spec["columns"][3]["valid"][i] else None
        cur.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
            (
                orders_spec["columns"][0]["data"][i],
                orders_spec["columns"][1]["data"][i],
                orders_spec["columns"][2]["data"][i],
                amt,
                1 if orders_spec["columns"][4]["data"][i] else 0,
            ),
        )
    cur.execute("CREATE TABLE customers (cust_id INTEGER, tier TEXT)")
    for i in range(3):
        cur.execute(
            "INSERT INTO customers VALUES (?, ?)",
            (customers_spec["columns"][0]["data"][i], customers_spec["columns"][1]["data"][i]),
        )

    q1 = (
        "SELECT region, COUNT(*) AS cnt, SUM(amount) AS total_amt "
        "FROM orders WHERE amount IS NOT NULL "
        "GROUP BY region HAVING SUM(amount) >= 80.0 ORDER BY total_amt DESC"
    )
    r1 = cur.execute(q1).fetchall()

    q2 = (
        "SELECT o.order_id, c.tier, o.amount "
        "FROM orders o LEFT JOIN customers c ON o.cust_id = c.cust_id "
        "ORDER BY o.order_id ASC"
    )
    r2 = cur.execute(q2).fetchall()

    q3 = (
        "SELECT order_id, region, "
        "ROW_NUMBER() OVER (PARTITION BY region ORDER BY amount DESC, order_id ASC) AS rn, "
        "SUM(amount) OVER (PARTITION BY region) AS reg_sum "
        "FROM orders WHERE amount IS NOT NULL "
        "ORDER BY region ASC, rn ASC"
    )
    r3 = cur.execute(q3).fetchall()
    conn.close()

    return make_fixture(
        id="frame/bsqlite_sql_queries",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="sqlite3.connect",
        operation="bsqlite_sql_queries",
        inputs={
            "left": json.dumps(orders_spec, separators=(",", ":")),
            "right": json.dumps(customers_spec, separators=(",", ":")),
        },
        options={"q1": q1, "q2": q2, "q3": q3},
        outputs={
            "q1_regions": "|".join(str(row[0]) for row in r1),
            "q1_counts": arr([int(row[1]) for row in r1], "i64"),
            "q1_totals": arr([float(row[2]) for row in r1], "f64"),
            "q2_order_ids": arr([int(row[0]) for row in r2], "i64"),
            "q2_tiers": "|".join("" if row[1] is None else str(row[1]) for row in r2),
            "q2_tier_valid": "|".join("0" if row[1] is None else "1" for row in r2),
            "q2_amount_valid": "|".join("0" if row[2] is None else "1" for row in r2),
            "q3_order_ids": arr([int(row[0]) for row in r3], "i64"),
            "q3_rn": arr([int(row[2]) for row in r3], "i64"),
            "q3_reg_sum": arr([float(row[3]) for row in r3], "f64"),
        },
        comparators={
            "q1_regions": {"kind": "exact"},
            "q1_counts": {"kind": "int_exact"},
            "q1_totals": {"kind": "close", **TOL_TIGHT},
            "q2_order_ids": {"kind": "int_exact"},
            "q2_tiers": {"kind": "exact"},
            "q2_tier_valid": {"kind": "exact"},
            "q2_amount_valid": {"kind": "exact"},
            "q3_order_ids": {"kind": "int_exact"},
            "q3_rn": {"kind": "int_exact"},
            "q3_reg_sum": {"kind": "close", **TOL_TIGHT},
        },
        tolerance=TOL_TIGHT,
        generator=GENERATOR,
        recipe="bml.sql bsqlite DataFrame bridge verified against Python stdlib sqlite3 across WHERE/GROUP BY/HAVING, LEFT JOIN NULL preservation, and ROW_NUMBER/SUM OVER window queries.",
        notes=f"Generated against Python stdlib sqlite3 {sqlite3.sqlite_version}.",
        generated_on=GENERATED_ON_P5,
    )


def write_additive(fixtures: list[dict[str, Any]], fixtures_dir: Path | None = None) -> int:
    base = Path(fixtures_dir) if fixtures_dir is not None else FIXTURES_DIR
    count = 0
    for fixture in fixtures:
        module, case = fixture["id"].split("/", 1)
        module_dir = base / module
        module_dir.mkdir(parents=True, exist_ok=True)
        path = module_dir / f"{case}.json"
        text = json.dumps(fixture, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures-dir", type=Path, default=FIXTURES_DIR)
    args = parser.parse_args(argv)

    s1_ver, ext_ver = _load_pinned_versions()
    fixtures = [
        fixture_array_npy_roundtrip(s1_ver),
        fixture_torch_gguf_kquants(ext_ver),
        fixture_torch_safetensors_roundtrip(ext_ver),
        fixture_torch_rmsnorm_rope_swiglu_gqa(ext_ver),
        fixture_sci_linprog_ipm_large(s1_ver),
        fixture_sci_linprog_ipm_eq_bounds(s1_ver),
        fixture_frame_bsqlite_sql_queries(),
    ]
    n = write_additive(fixtures, fixtures_dir=args.fixtures_dir)
    print(f"TOTAL {n} Wave P5 v2 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
