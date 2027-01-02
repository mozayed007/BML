#!/usr/bin/env python3
"""Generate Wave P7 ``bml.conformance.v2`` oracle cassettes (10 fixtures).

Expands the conformance suite from 434 to 444 pinned oracle cassettes:
  1. torch/llm_kquant_q4k_q6k_forward            - 2-layer Llama GGUF v3 (hidden=256) mixed Q4_K/Q6_K/F16 QuantLlamaModel prefill, KV-step, L2 embed
  2. torch/llm_lora_bmlr_merge_parity            - Rank-4 BMLR LoraAdapter merge into LlamaModel & QuantLlamaModel vs PyTorch W + (alpha/rank)*B@A
  3. torch/llm_stream_utf8_stop_chunks           - TextGenerator & QuantTextGenerator generate_streamed UTF-8 split BPE + stop-string holdback
  4. torch/flash_sdpa_causal_and_noncausal_lse   - bml.torch SDPA fwd & bwd (dQ, dK, dV) causal & unmasked on [2, 3, 19, 32] vs PyTorch
  5. vision/avi_raw_rgb24_roundtrip              - 3-frame 6x4 RGB clip (24/1 fps) RawRgb24 AVI encode/decode vs Python RIFF/BMP oracle
  6. vision/avi_multistream_pcm16_audio          - Python-muxed RIFF AVI (00db BGR24 + 01wb stereo 16 kHz PCM16 + JUNK + idx1) decode parity
  7. vision/error_avi_corrupt_riff               - Invalid/truncated RIFF AVI bytes -> InvalidFormat
  8. audio/mu_law_and_alaw_wav_roundtrip         - mu_law_encode/decode vs torchaudio + ITU-T G.711 A-law (0x0006) & mu-law (0x0007) WAV parity
  9. audio/ima_adpcm_and_ogg_flac_roundtrip      - 4-bit IMA-ADPCM (0x0011) WAV decode + Ogg-FLAC round-trip + RFC 3533 ogg_crc32 vectors
 10. audio/error_ogg_bad_crc32                   - Single-byte corrupted RFC 3533 OggS page -> InvalidFormat
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ORACLES_DIR = Path(__file__).resolve().parent
REFERENCE_DIR = ORACLES_DIR.parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import (  # noqa: E402
    FIXTURES_DIR,
    SCHEMA_V2,
    TOL_EXACT_COPY,
    arr,
    make_fixture,
    scalar,
)

GENERATOR = "reference/oracles/gen_p7_wave.py"
GENERATED_ON_P7 = "2027-01-02"


def _load_versions() -> tuple[dict[str, str], dict[str, str]]:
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


# ===========================================================================
# Exact SplitMix64 mirror of bml.core.SplitMix64
# ===========================================================================

class SplitMix64:
    """Bit-exact mirror of bml.core.SplitMix64."""

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_f64(self) -> float:
        bits = self.next_u64() >> 11
        return float(bits) * (1.0 / 9007199254740992.0)


def _gen_splitmix_array(shape: tuple[int, ...], seed: int, scale: float) -> np.ndarray:
    rng = SplitMix64(seed)
    n = int(np.prod(shape))
    vals = [(2.0 * rng.next_f64() - 1.0) * scale for _ in range(n)]
    return np.array(vals, dtype=np.float64).reshape(shape)


# ===========================================================================
# GGUF v3 helpers & GGML super-block (Q4_K, Q6_K, Q8_0, Q4_0, F16) builders
# ===========================================================================

def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align_bytes(buf: bytearray, alignment: int = 32) -> None:
    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))


def _f16_to_f32(bits: int) -> np.float32:
    return np.frombuffer(struct.pack("<H", bits & 0xFFFF), dtype="<f2")[0].astype(np.float32)


def _make_f16_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    # Small exact normal f16 bit patterns in [-0.25, +0.25]
    table = [0x3000, 0xB000, 0x2C00, 0xAC00, 0x2800, 0xA800, 0x3200, 0xB200]
    n = rows * cols
    buf = bytearray()
    vals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        bits = table[(i * 7 + seed * 13 + (i // max(1, cols)) * 3) % len(table)]
        buf.extend(struct.pack("<H", bits))
        vals[i] = float(_f16_to_f32(bits))
    return bytes(buf), vals.reshape(rows, cols)


def _make_q8_0_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    assert cols % 32 == 0
    n_blocks = (rows * cols) // 32
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    scale_bits_table = [0x2C00, 0xAC00, 0x2800, 0xA800, 0x3000, 0xB000]
    for blk in range(n_blocks):
        d_bits = scale_bits_table[(blk + seed) % len(scale_bits_table)]
        d_f32 = _f16_to_f32(d_bits)
        buf.extend(struct.pack("<H", d_bits))
        for j in range(32):
            q = ((blk * 17 + j * 11 + seed * 7 + 3) % 25) - 12
            buf.extend(struct.pack("<b", q))
            vals[blk * 32 + j] = float(d_f32 * np.float32(q))
    return bytes(buf), vals.reshape(rows, cols)


def _make_q4_0_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    assert cols % 32 == 0
    n_blocks = (rows * cols) // 32
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    scale_bits_table = [0x2C00, 0xA800, 0x2800, 0xAC00]
    for blk in range(n_blocks):
        d_bits = scale_bits_table[(blk + seed) % len(scale_bits_table)]
        d_f32 = _f16_to_f32(d_bits)
        buf.extend(struct.pack("<H", d_bits))
        for j in range(16):
            lo = ((blk * 5 + j * 3 + seed + 1) % 15) + 1
            hi = ((blk * 7 + j * 5 + seed + 4) % 15) + 1
            buf.append((lo & 0x0F) | ((hi & 0x0F) << 4))
            vals[blk * 32 + j] = float(d_f32 * np.float32(lo - 8))
            vals[blk * 32 + 16 + j] = float(d_f32 * np.float32(hi - 8))
    return bytes(buf), vals.reshape(rows, cols)


def _q4_k_scale_min(j: int, scales: bytes) -> tuple[int, int]:
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return sc, mn


def _make_q4_k_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    """Build exact GGML Q4_K super-blocks (144 B / 256 elems) and dequantize."""
    assert cols % 256 == 0
    n_blocks = (rows * cols) // 256
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    for b in range(n_blocks):
        d_bits = 0x2000 if (b + seed) % 2 == 0 else 0x1C00   # 0.0078125 / 0.00390625
        dm_bits = 0x1C00 if (b + seed) % 2 == 0 else 0x1800  # 0.00390625 / 0.001953125
        d = _f16_to_f32(d_bits)
        dmin = _f16_to_f32(dm_bits)
        scales = bytes([((b * 13 + s * 7 + seed) % 45) + 1 for s in range(12)])
        qs = bytes([
            ((b * 5 + q * 3 + seed) & 0x0F) | (((b * 7 + q * 5 + seed + 3) & 0x0F) << 4)
            for q in range(128)
        ])
        buf.extend(struct.pack("<HH", d_bits, dm_bits))
        buf.extend(scales)
        buf.extend(qs)

        base_out = b * 256
        for chunk in range(4):
            sc1, m1 = _q4_k_scale_min(chunk * 2, scales)
            sc2, m2 = _q4_k_scale_min(chunk * 2 + 1, scales)
            d1 = np.float32(d * np.float32(sc1))
            min1 = np.float32(dmin * np.float32(m1))
            d2 = np.float32(d * np.float32(sc2))
            min2 = np.float32(dmin * np.float32(m2))
            for l in range(32):
                qv = qs[chunk * 32 + l]
                vals[base_out + chunk * 64 + l] = float(d1 * np.float32(qv & 0x0F) - min1)
                vals[base_out + chunk * 64 + 32 + l] = float(d2 * np.float32(qv >> 4) - min2)
    return bytes(buf), vals.reshape(rows, cols)


def _make_q6_k_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    """Build exact GGML Q6_K super-blocks (210 B / 256 elems) and dequantize."""
    assert cols % 256 == 0
    n_blocks = (rows * cols) // 256
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    for b in range(n_blocks):
        ql = bytes([(b * 17 + i * 5 + seed) & 0xFF for i in range(128)])
        qh = bytes([(b * 23 + i * 7 + seed) & 0xFF for i in range(64)])
        sc_i8 = [((b * 5 + s * 3 + seed) % 11) - 5 for s in range(16)]
        sc_bytes = struct.pack("<16b", *sc_i8)
        d_bits = 0x1C00 if (b + seed) % 2 == 0 else 0x2000
        d = _f16_to_f32(d_bits)
        buf.extend(ql)
        buf.extend(qh)
        buf.extend(sc_bytes)
        buf.extend(struct.pack("<H", d_bits))

        base_out = b * 256
        for half in range(2):
            ql_off = half * 64
            qh_off = half * 32
            sc_off = half * 8
            y_off = base_out + half * 128
            for l in range(32):
                is_ = l // 16
                ql0 = ql[ql_off + l]
                ql1 = ql[ql_off + l + 32]
                qhv = qh[qh_off + l]
                q1 = ((ql0 & 0x0F) | ((qhv & 3) << 4)) - 32
                q2 = ((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32
                q3 = ((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32
                q4 = ((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32
                vals[y_off + l] = float(d * np.float32(sc_i8[sc_off + is_]) * np.float32(q1))
                vals[y_off + l + 32] = float(d * np.float32(sc_i8[sc_off + is_ + 2]) * np.float32(q2))
                vals[y_off + l + 64] = float(d * np.float32(sc_i8[sc_off + is_ + 4]) * np.float32(q3))
                vals[y_off + l + 96] = float(d * np.float32(sc_i8[sc_off + is_ + 6]) * np.float32(q4))
    return bytes(buf), vals.reshape(rows, cols)


def _pack_gguf_v3(
    kv_entries: list[tuple[str, str, Any]],
    tensor_specs: list[tuple[str, list[int], int, bytes]],
) -> bytes:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensor_specs), len(kv_entries)))

    for key, kind, val in kv_entries:
        buf.extend(_gguf_str(key))
        if kind == "str":
            buf.extend(struct.pack("<I", 8))
            buf.extend(_gguf_str(val))
        elif kind == "u32":
            buf.extend(struct.pack("<II", 4, int(val)))
        elif kind == "f32":
            buf.extend(struct.pack("<If", 6, float(val)))
        elif kind == "arr_str":
            buf.extend(struct.pack("<IIQ", 9, 8, len(val)))
            for s in val:
                buf.extend(_gguf_str(s))
        elif kind == "arr_u32":
            buf.extend(struct.pack("<IIQ", 9, 4, len(val)))
            for x in val:
                buf.extend(struct.pack("<I", int(x)))
        else:
            raise ValueError(f"unsupported kv kind {kind}")

    offset = 0
    for name, dims, qtype, raw in tensor_specs:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", qtype, offset))
        aligned = ((len(raw) + 31) // 32) * 32
        offset += aligned
    _align_bytes(buf, 32)
    for _, _, _, raw in tensor_specs:
        buf.extend(raw)
        _align_bytes(buf, 32)
    return bytes(buf)


def _torch_apply_rope(x: Any, start_pos: int, theta: float, mode: str) -> Any:
    import torch

    seq_len, _n_heads, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(start_pos, start_pos + seq_len, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / float(head_dim)))
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[:, None, :]
    sin = torch.sin(angles)[:, None, :]
    if mode == "neox":
        x0 = x[..., :half]
        x1 = x[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)
    if mode == "interleaved":
        out = torch.empty_like(x)
        x0 = x[..., 0::2]
        x1 = x[..., 1::2]
        out[..., 0::2] = x0 * cos - x1 * sin
        out[..., 1::2] = x0 * sin + x1 * cos
        return out
    raise ValueError(f"unknown rope mode {mode}")


def _torch_rmsnorm(x: Any, weight: Any, eps: float) -> Any:
    import torch

    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def _torch_llama_forward_with_embed(
    token_ids: list[int],
    token_emb: np.ndarray,
    layers: list[dict[str, Any]],
    output_norm: np.ndarray,
    lm_head: np.ndarray | None,
    *,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    rms_norm_eps: float,
    rope_theta: float,
    rope_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F

    seq_len = len(token_ids)
    emb_t = torch.tensor(token_emb, dtype=torch.float64)
    h = emb_t[torch.tensor(token_ids, dtype=torch.long)]
    repeat = n_heads // n_kv_heads
    mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float64), diagonal=1)

    for layer in layers:
        h_in = _torch_rmsnorm(h, torch.tensor(layer["attn_norm"], dtype=torch.float64), rms_norm_eps)
        q = h_in @ torch.tensor(layer["w_q"], dtype=torch.float64).T
        k = h_in @ torch.tensor(layer["w_k"], dtype=torch.float64).T
        v = h_in @ torch.tensor(layer["w_v"], dtype=torch.float64).T

        q = _torch_apply_rope(q.view(seq_len, n_heads, head_dim), 0, rope_theta, rope_mode)
        k = _torch_apply_rope(k.view(seq_len, n_kv_heads, head_dim), 0, rope_theta, rope_mode)
        v = v.view(seq_len, n_kv_heads, head_dim)

        k_rep = k.repeat_interleave(repeat, dim=1)
        v_rep = v.repeat_interleave(repeat, dim=1)
        scores = torch.einsum("shd,thd->hst", q, k_rep) / math.sqrt(float(head_dim))
        probs = torch.softmax(scores + mask[None, :, :], dim=-1)
        ctx = torch.einsum("hst,thd->shd", probs, v_rep).reshape(seq_len, n_heads * head_dim)
        attn_out = ctx @ torch.tensor(layer["w_o"], dtype=torch.float64).T
        h = h + attn_out

        h_ffn = _torch_rmsnorm(h, torch.tensor(layer["ffn_norm"], dtype=torch.float64), rms_norm_eps)
        gate = h_ffn @ torch.tensor(layer["w_gate"], dtype=torch.float64).T
        up = h_ffn @ torch.tensor(layer["w_up"], dtype=torch.float64).T
        mlp_out = (F.silu(gate) * up) @ torch.tensor(layer["w_down"], dtype=torch.float64).T
        h = h + mlp_out

    h_norm = _torch_rmsnorm(h, torch.tensor(output_norm, dtype=torch.float64), rms_norm_eps)
    head_w = emb_t if lm_head is None else torch.tensor(lm_head, dtype=torch.float64)
    logits = h_norm @ head_w.T
    mean_emb = h_norm.mean(dim=0)
    l2_emb = mean_emb / torch.linalg.vector_norm(mean_emb)
    return logits.detach().numpy(), l2_emb.detach().numpy()


def _bml_seal(payload: bytes) -> bytes:
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return b"BML1" + struct.pack("<IQI", 1, len(payload), crc) + payload


def _encode_bmlr_bytes(
    rank: int,
    alpha: float,
    dropout_p: float,
    entries: list[tuple[str, int, int, int, float, np.ndarray, np.ndarray]],
) -> bytes:
    payload = bytearray()
    payload.extend(b"BMLR")
    payload.extend(struct.pack("<IQddQ", 1, rank, float(alpha), float(dropout_p), len(entries)))
    for name, in_f, out_f, r, e_alpha, lora_a, lora_b in entries:
        nb = name.encode("utf-8")
        payload.extend(struct.pack("<Q", len(nb)))
        payload.extend(nb)
        payload.extend(struct.pack("<QQQd", in_f, out_f, r, float(e_alpha)))
        payload.extend(np.asarray(lora_a, dtype="<f8").ravel().tobytes())
        payload.extend(np.asarray(lora_b, dtype="<f8").ravel().tobytes())
    return _bml_seal(bytes(payload))


def _gpt2_byte_to_unicode(b: int) -> int:
    if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
        return b
    if b <= 32:
        return 256 + b
    if 127 <= b <= 160:
        return 256 + 33 + (b - 127)
    return 323


def _gpt2_encode_bytes(raw: bytes) -> str:
    return "".join(chr(_gpt2_byte_to_unicode(b)) for b in raw)


# ===========================================================================
# 1. torch/llm_kquant_q4k_q6k_forward
# ===========================================================================

def fixture_llm_kquant_q4k_q6k_forward(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-4, "atol": 1e-4}
    vocab_size = 6
    hidden = 256
    inter = 4
    n_layers = 2
    n_heads = 2
    n_kv_heads = 1
    head_dim = 4
    q_dim = n_heads * head_dim      # 8
    kv_dim = n_kv_heads * head_dim  # 4
    max_seq_len = 16
    rms_eps = 1e-5
    rope_theta = 10000.0

    def _f32_norm(seed: int) -> tuple[bytes, np.ndarray]:
        v32 = (_det_array((hidden,), seed, scale=0.2) + 1.0).astype(np.float32)
        return v32.astype("<f4").tobytes(), v32.astype(np.float64)

    emb_raw, emb_np = _make_f16_tensor(vocab_size, hidden, 101)
    out_norm_raw, out_norm_np = _f32_norm(103)
    out_raw, out_np = _make_q6_k_tensor(vocab_size, hidden, 107)

    # GGUF types: F32=0, F16=1, Q4_K=12, Q6_K=14
    tensor_specs: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [hidden, vocab_size], 1, emb_raw),
        ("output_norm.weight", [hidden], 0, out_norm_raw),
        ("output.weight", [hidden, vocab_size], 14, out_raw),
    ]
    layers: list[dict[str, Any]] = []
    for li in range(n_layers):
        s_base = 200 + li * 50
        an_raw, an_np = _f32_norm(s_base + 1)
        wq_raw, wq_np = _make_q4_k_tensor(q_dim, hidden, s_base + 3)
        wk_raw, wk_np = _make_q6_k_tensor(kv_dim, hidden, s_base + 5)
        wv_raw, wv_np = _make_q4_k_tensor(kv_dim, hidden, s_base + 7)
        wo_raw, wo_np = _make_f16_tensor(hidden, q_dim, s_base + 11)
        fn_raw, fn_np = _f32_norm(s_base + 13)
        wg_raw, wg_np = _make_q4_k_tensor(inter, hidden, s_base + 17)
        wu_raw, wu_np = _make_q6_k_tensor(inter, hidden, s_base + 19)
        wd_raw, wd_np = _make_f16_tensor(hidden, inter, s_base + 23)

        tensor_specs.extend([
            (f"blk.{li}.attn_norm.weight", [hidden], 0, an_raw),
            (f"blk.{li}.attn_q.weight", [hidden, q_dim], 12, wq_raw),
            (f"blk.{li}.attn_k.weight", [hidden, kv_dim], 14, wk_raw),
            (f"blk.{li}.attn_v.weight", [hidden, kv_dim], 12, wv_raw),
            (f"blk.{li}.attn_output.weight", [q_dim, hidden], 1, wo_raw),
            (f"blk.{li}.ffn_norm.weight", [hidden], 0, fn_raw),
            (f"blk.{li}.ffn_gate.weight", [hidden, inter], 12, wg_raw),
            (f"blk.{li}.ffn_up.weight", [hidden, inter], 14, wu_raw),
            (f"blk.{li}.ffn_down.weight", [inter, hidden], 1, wd_raw),
        ])
        layers.append({
            "attn_norm": an_np,
            "w_q": wq_np,
            "w_k": wk_np,
            "w_v": wv_np,
            "w_o": wo_np,
            "ffn_norm": fn_np,
            "w_gate": wg_np,
            "w_up": wu_np,
            "w_down": wd_np,
        })

    kv_entries = [
        ("general.architecture", "str", "llama"),
        ("llama.block_count", "u32", n_layers),
        ("llama.embedding_length", "u32", hidden),
        ("llama.feed_forward_length", "u32", inter),
        ("llama.attention.head_count", "u32", n_heads),
        ("llama.attention.head_count_kv", "u32", n_kv_heads),
        ("llama.attention.key_length", "u32", head_dim),
        ("llama.context_length", "u32", max_seq_len),
        ("llama.attention.layer_norm_rms_epsilon", "f32", rms_eps),
        ("llama.rope.freq_base", "f32", rope_theta),
    ]
    gguf_bytes = _pack_gguf_v3(kv_entries, tensor_specs)

    prompt_tokens = [1, 4]
    step_token = 2
    all_tokens = prompt_tokens + [step_token]

    full_logits, embed_l2 = _torch_llama_forward_with_embed(
        all_tokens,
        emb_np,
        layers,
        out_norm_np,
        out_np,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=float(np.float32(rms_eps)),
        rope_theta=float(np.float32(rope_theta)),
        rope_mode="interleaved",
    )

    return make_fixture(
        id="torch/llm_kquant_q4k_q6k_forward",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.matmul",
        operation="llm_kquant_q4k_q6k_forward",
        inputs={
            "gguf_hex": gguf_bytes.hex(),
            "prompt_tokens": arr(prompt_tokens, "i64"),
            "step_token": step_token,
        },
        options={},
        outputs={
            "prefill_logits": arr(full_logits, "f64"),
            "prefill_cached_logits": arr(full_logits[:2], "f64"),
            "step_logits": arr(full_logits[2], "f64"),
            "embed_l2": arr(embed_l2, "f64"),
        },
        comparators={
            "prefill_logits": {"kind": "close", **tol},
            "prefill_cached_logits": {"kind": "close", **tol},
            "step_logits": {"kind": "close", **tol},
            "embed_l2": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="2-layer Llama GGUF v3 model (hidden=256, n_heads=2, n_kv_heads=1, head_dim=4, inter=4) with mixed Q4_K, Q6_K, and F16 weights verifying QuantLlamaModel prefill, KV-cached step, and L2 embed_tokens against GGML super-block dequant + PyTorch.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P7,
    )


# ===========================================================================
# 2. torch/llm_lora_bmlr_merge_parity
# ===========================================================================

def fixture_llm_lora_bmlr_merge_parity(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-5, "atol": 1e-5}
    vocab_size = 8
    hidden = 32
    inter = 32
    n_layers = 1
    n_heads = 4
    n_kv_heads = 2
    head_dim = 8
    q_dim = n_heads * head_dim      # 32
    kv_dim = n_kv_heads * head_dim  # 16
    max_seq_len = 16
    rms_eps = 1e-5
    rope_theta = 10000.0

    def _f32_norm(seed: int) -> tuple[bytes, np.ndarray]:
        v32 = (_det_array((hidden,), seed, scale=0.25) + 1.0).astype(np.float32)
        return v32.astype("<f4").tobytes(), v32.astype(np.float64)

    emb_raw, emb_np = _make_q8_0_tensor(vocab_size, hidden, 301)
    out_raw, out_np = _make_q8_0_tensor(vocab_size, hidden, 307)
    wq_raw, wq_np = _make_q8_0_tensor(q_dim, hidden, 311)
    wk_raw, wk_np = _make_q4_0_tensor(kv_dim, hidden, 313)
    wv_raw, wv_np = _make_q4_0_tensor(kv_dim, hidden, 317)
    wo_raw, wo_np = _make_q8_0_tensor(hidden, q_dim, 331)
    wg_raw, wg_np = _make_q4_0_tensor(inter, hidden, 337)
    wu_raw, wu_np = _make_q4_0_tensor(inter, hidden, 347)
    wd_raw, wd_np = _make_q8_0_tensor(hidden, inter, 349)
    out_norm_raw, out_norm_np = _f32_norm(353)
    attn_norm_raw, attn_norm_np = _f32_norm(359)
    ffn_norm_raw, ffn_norm_np = _f32_norm(367)

    tensor_specs: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [hidden, vocab_size], 8, emb_raw),
        ("output_norm.weight", [hidden], 0, out_norm_raw),
        ("output.weight", [hidden, vocab_size], 8, out_raw),
        ("blk.0.attn_norm.weight", [hidden], 0, attn_norm_raw),
        ("blk.0.attn_q.weight", [hidden, q_dim], 8, wq_raw),
        ("blk.0.attn_k.weight", [hidden, kv_dim], 2, wk_raw),
        ("blk.0.attn_v.weight", [hidden, kv_dim], 2, wv_raw),
        ("blk.0.attn_output.weight", [q_dim, hidden], 8, wo_raw),
        ("blk.0.ffn_norm.weight", [hidden], 0, ffn_norm_raw),
        ("blk.0.ffn_gate.weight", [hidden, inter], 2, wg_raw),
        ("blk.0.ffn_up.weight", [hidden, inter], 2, wu_raw),
        ("blk.0.ffn_down.weight", [inter, hidden], 8, wd_raw),
    ]
    kv_entries = [
        ("general.architecture", "str", "llama"),
        ("llama.block_count", "u32", n_layers),
        ("llama.embedding_length", "u32", hidden),
        ("llama.feed_forward_length", "u32", inter),
        ("llama.attention.head_count", "u32", n_heads),
        ("llama.attention.head_count_kv", "u32", n_kv_heads),
        ("llama.context_length", "u32", max_seq_len),
        ("llama.attention.layer_norm_rms_epsilon", "f32", rms_eps),
        ("llama.rope.freq_base", "f32", rope_theta),
    ]
    gguf_bytes = _pack_gguf_v3(kv_entries, tensor_specs)

    # Rank-4 BMLR LoRA adapter targeting blk.0.attn_q.weight, blk.0.ffn_down.weight, output.weight.
    # In Blood BMLR format, lora_a is [in_features, rank] and lora_b is [rank, out_features],
    # applied to row-major GGUF [out_features, in_features] weight W as:
    #   W_eff = W + (alpha / rank) * (lora_a @ lora_b).T = W + (alpha / rank) * B_col @ A_col.
    rank = 4
    alpha = 8.0
    scale = alpha / float(rank)

    a_q = _gen_splitmix_array((hidden, rank), 401, 0.2)
    b_q = _gen_splitmix_array((rank, q_dim), 402, 0.2)
    a_down = _gen_splitmix_array((inter, rank), 403, 0.2)
    b_down = _gen_splitmix_array((rank, hidden), 404, 0.2)
    a_out = _gen_splitmix_array((hidden, rank), 405, 0.2)
    b_out = _gen_splitmix_array((rank, vocab_size), 406, 0.2)

    bmlr_bytes = _encode_bmlr_bytes(
        rank,
        alpha,
        0.0,
        [
            ("blk.0.attn_q.weight", hidden, q_dim, rank, alpha, a_q, b_q),
            ("blk.0.ffn_down.weight", inter, hidden, rank, alpha, a_down, b_down),
            ("output.weight", hidden, vocab_size, rank, alpha, a_out, b_out),
        ],
    )

    wq_merged = wq_np + scale * (b_q.T @ a_q.T)
    wd_merged = wd_np + scale * (b_down.T @ a_down.T)
    out_merged = out_np + scale * (b_out.T @ a_out.T)

    prompt_tokens = [1, 5]
    step_token = 3
    all_tokens = prompt_tokens + [step_token]

    full_logits, _ = _torch_llama_forward_with_embed(
        all_tokens,
        emb_np,
        [
            {
                "attn_norm": attn_norm_np,
                "w_q": wq_merged,
                "w_k": wk_np,
                "w_v": wv_np,
                "w_o": wo_np,
                "ffn_norm": ffn_norm_np,
                "w_gate": wg_np,
                "w_up": wu_np,
                "w_down": wd_merged,
            }
        ],
        out_norm_np,
        out_merged,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=float(np.float32(rms_eps)),
        rope_theta=float(np.float32(rope_theta)),
        rope_mode="interleaved",
    )

    return make_fixture(
        id="torch/llm_lora_bmlr_merge_parity",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.matmul",
        operation="llm_lora_bmlr_merge_parity",
        inputs={
            "gguf_hex": gguf_bytes.hex(),
            "bmlr_hex": bmlr_bytes.hex(),
            "prompt_tokens": arr(prompt_tokens, "i64"),
            "step_token": step_token,
        },
        options={"rank": rank, "alpha": alpha},
        outputs={
            "dense_applied": 3,
            "quant_applied": 3,
            "dense_prefill_logits": arr(full_logits, "f64"),
            "quant_prefill_logits": arr(full_logits, "f64"),
            "dense_step_logits": arr(full_logits[2], "f64"),
            "quant_step_logits": arr(full_logits[2], "f64"),
        },
        comparators={
            "dense_applied": {"kind": "int_exact"},
            "quant_applied": {"kind": "int_exact"},
            "dense_prefill_logits": {"kind": "close", **tol},
            "quant_prefill_logits": {"kind": "close", **tol},
            "dense_step_logits": {"kind": "close", **tol},
            "quant_step_logits": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="Rank-4 BMLR LoraAdapter (blk.0.attn_q.weight, blk.0.ffn_down.weight, output.weight) merged into both LlamaModel and QuantLlamaModel and verified on prefill + KV-step logits against PyTorch W + (alpha/rank) * B @ A.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P7,
    )


# ===========================================================================
# 3. torch/llm_stream_utf8_stop_chunks
# ===========================================================================

def fixture_llm_stream_utf8_stop_chunks(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    # Deterministic residual-passthrough F32 GGUF v3 model (qwen2 + gpt2 BPE)
    # emitting split multi-byte UTF-8 tokens:
    # prompt "a"(2) -> "x"(3) -> emoji_hi(4) -> emoji_lo(5) -> euro_0(6) -> euro_1(7) -> euro_2(8) -> "!"(9) -> <eos>(1)
    emoji_bytes = bytes([0xF0, 0x9F, 0x98, 0x80])  # U+1F600
    euro_bytes = bytes([0xE2, 0x82, 0xAC])         # U+20AC
    emoji_hi = _gpt2_encode_bytes(emoji_bytes[:2])
    emoji_lo = _gpt2_encode_bytes(emoji_bytes[2:])
    euro_0 = _gpt2_encode_bytes(euro_bytes[0:1])
    euro_1 = _gpt2_encode_bytes(euro_bytes[1:2])
    euro_2 = _gpt2_encode_bytes(euro_bytes[2:3])

    vocab = ["<bos>", "<eos>", "a", "x", emoji_hi, emoji_lo, euro_0, euro_1, euro_2, "!"]
    ttypes = [3, 3, 1, 1, 1, 1, 1, 1, 1, 1]
    chain = [2, 3, 4, 5, 6, 7, 8, 9, 1]

    vlen = len(vocab)
    hidden = 16
    inter = 16
    n_heads = 2
    n_kv_heads = 1
    kv_dim = 8

    emb = np.zeros((vlen, hidden), dtype=np.float32)
    head = np.zeros((vlen, hidden), dtype=np.float32)
    for step, tok in enumerate(chain):
        emb[tok, step] = 1.0
        if step + 1 < len(chain):
            head[chain[step + 1], step] = 10.0

    ones_f32 = np.ones(hidden, dtype="<f4").tobytes()
    zeros_hh = np.zeros(hidden * hidden, dtype="<f4").tobytes()
    zeros_hk = np.zeros(hidden * kv_dim, dtype="<f4").tobytes()
    zeros_hi = np.zeros(hidden * inter, dtype="<f4").tobytes()

    tensor_specs: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [hidden, vlen], 0, emb.astype("<f4").tobytes()),
        ("output_norm.weight", [hidden], 0, ones_f32),
        ("output.weight", [hidden, vlen], 0, head.astype("<f4").tobytes()),
        ("blk.0.attn_norm.weight", [hidden], 0, ones_f32),
        ("blk.0.attn_q.weight", [hidden, hidden], 0, zeros_hh),
        ("blk.0.attn_k.weight", [hidden, kv_dim], 0, zeros_hk),
        ("blk.0.attn_v.weight", [hidden, kv_dim], 0, zeros_hk),
        ("blk.0.attn_output.weight", [hidden, hidden], 0, zeros_hh),
        ("blk.0.ffn_norm.weight", [hidden], 0, ones_f32),
        ("blk.0.ffn_gate.weight", [hidden, inter], 0, zeros_hi),
        ("blk.0.ffn_up.weight", [hidden, inter], 0, zeros_hi),
        ("blk.0.ffn_down.weight", [inter, hidden], 0, zeros_hi),
    ]
    kv_entries = [
        ("general.architecture", "str", "qwen2"),
        ("qwen2.block_count", "u32", 1),
        ("qwen2.embedding_length", "u32", hidden),
        ("qwen2.feed_forward_length", "u32", inter),
        ("qwen2.attention.head_count", "u32", n_heads),
        ("qwen2.attention.head_count_kv", "u32", n_kv_heads),
        ("qwen2.context_length", "u32", 64),
        ("qwen2.attention.layer_norm_rms_epsilon", "f32", 1e-5),
        ("qwen2.rope.freq_base", "f32", 10000.0),
        ("tokenizer.ggml.model", "str", "gpt2"),
        ("tokenizer.ggml.tokens", "arr_str", vocab),
        ("tokenizer.ggml.merges", "arr_str", []),
        ("tokenizer.ggml.token_type", "arr_u32", ttypes),
        ("tokenizer.ggml.bos_token_id", "u32", 0),
        ("tokenizer.ggml.eos_token_id", "u32", 1),
    ]
    gguf_bytes = _pack_gguf_v3(kv_entries, tensor_specs)

    emoji_str = emoji_bytes.decode("utf-8")
    euro_str = euro_bytes.decode("utf-8")
    full_text = "x" + emoji_str + euro_str + "!"
    full_deltas = "|".join(["x", emoji_str, euro_str, "!"])
    stop_string = euro_str + "!"
    stop_text = "x" + emoji_str
    stop_deltas = "|".join(["x", emoji_str])

    return make_fixture(
        id="torch/llm_stream_utf8_stop_chunks",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.tensor",
        operation="llm_stream_utf8_stop_chunks",
        inputs={
            "gguf_hex": gguf_bytes.hex(),
            "prompt": "a",
            "stop_string": stop_string,
        },
        options={"max_new_tokens": 10},
        outputs={
            "dense_full_text": full_text,
            "quant_full_text": full_text,
            "dense_full_deltas": full_deltas,
            "quant_full_deltas": full_deltas,
            "dense_full_hit_stop": 1,
            "quant_full_hit_stop": 1,
            "dense_stop_text": stop_text,
            "quant_stop_text": stop_text,
            "dense_stop_deltas": stop_deltas,
            "quant_stop_deltas": stop_deltas,
            "dense_stop_hit_stop": 1,
            "quant_stop_hit_stop": 1,
            "concat_and_utf8_ok": 1,
        },
        comparators={
            "dense_full_text": {"kind": "exact"},
            "quant_full_text": {"kind": "exact"},
            "dense_full_deltas": {"kind": "exact"},
            "quant_full_deltas": {"kind": "exact"},
            "dense_full_hit_stop": {"kind": "int_exact"},
            "quant_full_hit_stop": {"kind": "int_exact"},
            "dense_stop_text": {"kind": "exact"},
            "quant_stop_text": {"kind": "exact"},
            "dense_stop_deltas": {"kind": "exact"},
            "quant_stop_deltas": {"kind": "exact"},
            "dense_stop_hit_stop": {"kind": "int_exact"},
            "quant_stop_hit_stop": {"kind": "int_exact"},
            "concat_and_utf8_ok": {"kind": "int_exact"},
        },
        tolerance=TOL_EXACT_COPY,
        generator=GENERATOR,
        recipe="Deterministic F32 GGUF v3 streaming across TextGenerator.generate_streamed and QuantTextGenerator.generate_streamed verifying split multi-byte UTF-8 Byte-Level BPE reconstruction (U+1F600 + U+20AC), stop-string holdback, hit_stop, zero U+FFFD, and concat(deltas) == text.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P7,
    )


# ===========================================================================
# 4. torch/flash_sdpa_causal_and_noncausal_lse
# ===========================================================================

def fixture_flash_sdpa_causal_and_noncausal_lse(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    tol = {"rtol": 1e-6, "atol": 1e-6}
    B, H, S_q, S_k, D = 2, 3, 19, 19, 32
    seeds = [101, 202, 303, 404]
    scale = 0.5

    q_np = _gen_splitmix_array((B, H, S_q, D), seeds[0], scale)
    k_np = _gen_splitmix_array((B, H, S_k, D), seeds[1], scale)
    v_np = _gen_splitmix_array((B, H, S_k, D), seeds[2], scale)
    t_np = _gen_splitmix_array((B, H, S_q, D), seeds[3], scale)

    def _run(is_causal: bool) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
        q = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
        k = torch.tensor(k_np, dtype=torch.float64, requires_grad=True)
        v = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)
        t = torch.tensor(t_np, dtype=torch.float64)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        loss = F.mse_loss(out, t)
        loss.backward()
        return (
            out.detach().numpy(),
            float(loss.item()),
            q.grad.detach().numpy(),
            k.grad.detach().numpy(),
            v.grad.detach().numpy(),
        )

    c_out, c_loss, c_dq, c_dk, c_dv = _run(True)
    u_out, u_loss, u_dq, u_dk, u_dv = _run(False)

    return make_fixture(
        id="torch/flash_sdpa_causal_and_noncausal_lse",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.nn.functional.scaled_dot_product_attention",
        operation="flash_sdpa_causal_and_noncausal_lse",
        inputs={"seeds": arr(seeds, "i64")},
        options={"B": B, "H": H, "S_q": S_q, "S_k": S_k, "D": D, "scale": scale},
        outputs={
            "causal_out": arr(c_out, "f64"),
            "causal_loss": scalar(c_loss, "f64"),
            "causal_dQ": arr(c_dq, "f64"),
            "causal_dK": arr(c_dk, "f64"),
            "causal_dV": arr(c_dv, "f64"),
            "noncausal_out": arr(u_out, "f64"),
            "noncausal_loss": scalar(u_loss, "f64"),
            "noncausal_dQ": arr(u_dq, "f64"),
            "noncausal_dK": arr(u_dk, "f64"),
            "noncausal_dV": arr(u_dv, "f64"),
        },
        comparators={
            "causal_out": {"kind": "close", **tol},
            "causal_loss": {"kind": "close", **tol},
            "causal_dQ": {"kind": "close", **tol},
            "causal_dK": {"kind": "close", **tol},
            "causal_dV": {"kind": "close", **tol},
            "noncausal_out": {"kind": "close", **tol},
            "noncausal_loss": {"kind": "close", **tol},
            "noncausal_dQ": {"kind": "close", **tol},
            "noncausal_dK": {"kind": "close", **tol},
            "noncausal_dV": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="bml.torch SDPA forward and backward (dQ, dK, dV) across causal and non-causal masks on non-multiple-of-16 shapes (B=2, H=3, S_q=19, S_k=19, D=32) vs torch.nn.functional.scaled_dot_product_attention.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P7,
    )


# ===========================================================================
# 5, 6, 7. Vision AVI fixtures
# ===========================================================================

def _riff_chunk(tag: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if (len(payload) % 2 == 1) else b""
    return tag + struct.pack("<I", len(payload)) + payload + pad


def _riff_list(list_type: bytes, body: bytes) -> bytes:
    total = 4 + len(body)
    pad = b"\x00" if (total % 2 == 1) else b""
    return b"LIST" + struct.pack("<I", total) + list_type + body + pad


def _encode_dib_bgr24_bottom_up(img_chw: np.ndarray) -> bytes:
    _, h, w = img_chw.shape
    stride = ((w * 3 + 3) // 4) * 4
    pad = b"\x00" * (stride - w * 3)
    out = bytearray()
    for row in range(h):
        y = h - 1 - row
        for x in range(w):
            r = int(math.floor(min(1.0, max(0.0, float(img_chw[0, y, x]))) * 255.0 + 0.5))
            g = int(math.floor(min(1.0, max(0.0, float(img_chw[1, y, x]))) * 255.0 + 0.5))
            b = int(math.floor(min(1.0, max(0.0, float(img_chw[2, y, x]))) * 255.0 + 0.5))
            out.extend((b, g, r))
        out.extend(pad)
    return bytes(out)


def _decode_dib_bgr24_bottom_up(dib: bytes, h: int, w: int) -> np.ndarray:
    stride = ((w * 3 + 3) // 4) * 4
    out = np.zeros((3, h, w), dtype=np.float64)
    for row in range(h):
        y = h - 1 - row
        base = row * stride
        for x in range(w):
            px = base + x * 3
            out[2, y, x] = dib[px] / 255.0
            out[1, y, x] = dib[px + 1] / 255.0
            out[0, y, x] = dib[px + 2] / 255.0
    return out


def fixture_vision_avi_raw_rgb24_roundtrip() -> dict[str, Any]:
    tol = {"rtol": 1e-5, "atol": 1e-5}
    h, w = 4, 6
    frames_in: list[np.ndarray] = []
    frames_exp: list[np.ndarray] = []
    for t in range(3):
        u8 = np.zeros((3, h, w), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                u8[0, y, x] = (20 + x * 31 + y * 13 + t * 29) % 256
                u8[1, y, x] = (50 + x * 17 + y * 37 + t * 19) % 256
                u8[2, y, x] = (90 + x * 23 + y * 11 + t * 41) % 256
        f_in = u8.astype(np.float64) / 255.0
        dib = _encode_dib_bgr24_bottom_up(f_in)
        f_exp = _decode_dib_bgr24_bottom_up(dib, h, w)
        frames_in.append(f_in)
        frames_exp.append(f_exp)

    return make_fixture(
        id="vision/avi_raw_rgb24_roundtrip",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="struct.pack",
        operation="avi_raw_rgb24_roundtrip",
        inputs={
            "frame0": arr(frames_in[0], "f64"),
            "frame1": arr(frames_in[1], "f64"),
            "frame2": arr(frames_in[2], "f64"),
        },
        options={"fps_num": 24, "fps_den": 1},
        outputs={
            "num_frames": 3,
            "fps_num": 24,
            "fps_den": 1,
            "frame0": arr(frames_exp[0], "f64"),
            "frame1": arr(frames_exp[1], "f64"),
            "frame2": arr(frames_exp[2], "f64"),
            "header_ok": 1,
        },
        comparators={
            "num_frames": {"kind": "int_exact"},
            "fps_num": {"kind": "int_exact"},
            "fps_den": {"kind": "int_exact"},
            "frame0": {"kind": "close", **tol},
            "frame1": {"kind": "close", **tol},
            "frame2": {"kind": "close", **tol},
            "header_ok": {"kind": "int_exact"},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="3-frame 6x4 RGB VideoClip (24/1 fps) encoded via encode_avi(..., .RawRgb24, .None) and decoded via decode_avi_video against Python bottom-up BGR24 DIB oracle.",
        notes="Exercises 4-byte DIB row stride padding (6 * 3 = 18 -> stride 20).",
        generated_on=GENERATED_ON_P7,
    )


def fixture_vision_avi_multistream_pcm16_audio() -> dict[str, Any]:
    tol_vid = {"rtol": 1e-5, "atol": 1e-5}
    tol_aud = {"rtol": 1e-4, "atol": 1e-4}
    h, w = 3, 5  # stride = 16 (1 pad byte/row)
    fps_num, fps_den = 25, 1
    sr, ch, a_frames = 16000, 2, 16

    frames_u8 = []
    frames_dib = []
    frames_exp = []
    for t in range(2):
        u8 = np.zeros((3, h, w), dtype=np.uint8)
        for y in range(h):
            for x in range(w):
                u8[0, y, x] = (15 + x * 41 + y * 29 + t * 53) % 256
                u8[1, y, x] = (60 + x * 19 + y * 31 + t * 37) % 256
                u8[2, y, x] = (110 + x * 23 + y * 17 + t * 43) % 256
        frames_u8.append(u8)
        f_f64 = u8.astype(np.float64) / 255.0
        dib = _encode_dib_bgr24_bottom_up(f_f64)
        frames_dib.append(dib)
        frames_exp.append(_decode_dib_bgr24_bottom_up(dib, h, w))

    # Deterministic stereo 16 kHz PCM16 audio including boundary values (-32768, 0, 32767)
    pcm_i16 = np.zeros((ch, a_frames), dtype=np.int16)
    pcm_i16[0, 0] = -32768
    pcm_i16[0, 1] = 0
    pcm_i16[0, 2] = 32767
    for i in range(3, a_frames):
        pcm_i16[0, i] = int(round(24000.0 * math.sin(2.0 * math.pi * 440.0 * i / sr)))
    for i in range(a_frames):
        pcm_i16[1, i] = int(round(20000.0 * math.cos(2.0 * math.pi * 880.0 * i / sr)))

    audio_exp = np.zeros((ch, a_frames), dtype=np.float64)
    for c in range(ch):
        for i in range(a_frames):
            s = int(pcm_i16[c, i])
            audio_exp[c, i] = -1.0 if s <= -32768 else float(s) / 32767.0

    def _pack_pcm_slice(start: int, count: int) -> bytes:
        b = bytearray()
        for f in range(start, start + count):
            for c in range(ch):
                b.extend(struct.pack("<h", int(pcm_i16[c, f])))
        return bytes(b)

    aud_chunk0 = _pack_pcm_slice(0, 8)
    aud_chunk1 = _pack_pcm_slice(8, 8)

    movi_body = bytearray()
    idx1_body = bytearray()

    def _append_movi(tag: bytes, payload: bytes, indexed: bool = True) -> None:
        off = 4 + len(movi_body)
        if indexed:
            idx1_body.extend(tag + struct.pack("<III", 0x10, off, len(payload)))
        movi_body.extend(_riff_chunk(tag, payload))

    _append_movi(b"00db", frames_dib[0], indexed=True)
    _append_movi(b"01wb", aud_chunk0, indexed=True)
    _append_movi(b"JUNK", b"oddjunk", indexed=False)
    _append_movi(b"00db", frames_dib[1], indexed=True)
    _append_movi(b"01wb", aud_chunk1, indexed=True)

    avih = struct.pack(
        "<14I",
        40000,            # dwMicroSecPerFrame
        64000 + 48 * 25,  # dwMaxBytesPerSec
        0,
        0x10,             # AVIF_HASINDEX
        2,                # dwTotalFrames
        0,
        2,                # dwStreams
        48,               # dwSuggestedBufferSize
        w,
        h,
        0, 0, 0, 0,
    )
    v_strh = (
        b"vids"
        + struct.pack("<IIHHIIIIIIII", 0, 0, 0, 0, 0, fps_den, fps_num, 0, 2, 48, 0xFFFFFFFF, 0)
        + struct.pack("<HHHH", 0, 0, w, h)
    )
    v_strf = struct.pack("<IiiHHIIiiii", 40, w, h, 1, 24, 0, 48, 0, 0, 0, 0)
    v_strl = _riff_list(b"strl", _riff_chunk(b"strh", v_strh) + _riff_chunk(b"strf", v_strf))

    block_align = ch * 2
    byte_rate = sr * block_align
    a_strh = (
        b"auds"
        + struct.pack("<IIHHIIIIIIII", 0, 0, 0, 0, 0, 1, sr, 0, a_frames, len(aud_chunk0), 0xFFFFFFFF, block_align)
        + struct.pack("<HHHH", 0, 0, 0, 0)
    )
    a_strf = struct.pack("<HHIIHH", 1, ch, sr, byte_rate, block_align, 16)
    a_strl = _riff_list(b"strl", _riff_chunk(b"strh", a_strh) + _riff_chunk(b"strf", a_strf))

    hdrl = _riff_list(b"hdrl", _riff_chunk(b"avih", avih) + v_strl + a_strl)
    top_junk = _riff_chunk(b"JUNK", b"bml-p7-junk13")
    movi = _riff_list(b"movi", bytes(movi_body))
    idx1 = _riff_chunk(b"idx1", bytes(idx1_body))
    riff_body = b"AVI " + hdrl + top_junk + movi + idx1
    avi_bytes = b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body

    return make_fixture(
        id="vision/avi_multistream_pcm16_audio",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="struct.pack",
        operation="avi_multistream_pcm16_audio",
        inputs={"avi_hex": avi_bytes.hex()},
        options={},
        outputs={
            "num_frames": 2,
            "fps_num": fps_num,
            "fps_den": fps_den,
            "frame0": arr(frames_exp[0], "f64"),
            "frame1": arr(frames_exp[1], "f64"),
            "audio_sample_rate": sr,
            "audio_channels": ch,
            "audio_samples": arr(audio_exp, "f64"),
        },
        comparators={
            "num_frames": {"kind": "int_exact"},
            "fps_num": {"kind": "int_exact"},
            "fps_den": {"kind": "int_exact"},
            "frame0": {"kind": "close", **tol_vid},
            "frame1": {"kind": "close", **tol_vid},
            "audio_sample_rate": {"kind": "int_exact"},
            "audio_channels": {"kind": "int_exact"},
            "audio_samples": {"kind": "close", **tol_aud},
        },
        tolerance=tol_aud,
        generator=GENERATOR,
        recipe="Python-muxed multi-stream RIFF AVI (00db BGR24 + 01wb stereo 16 kHz PCM16 + odd-length JUNK + idx1) decoded via bml.vision.decode_avi verifying video pixels, fps, and planar audio samples.",
        notes="Exercises odd-width BGR24 stride padding, odd-length JUNK skipping inside top-level and movi, and stereo PCM16 deinterleaving.",
        generated_on=GENERATED_ON_P7,
    )


def fixture_vision_error_avi_corrupt_riff() -> dict[str, Any]:
    bad_avi = b"RIFF" + struct.pack("<I", 4096) + b"AVI LIST\x10\x00\x00\x00hdrl"
    return make_fixture(
        id="vision/error_avi_corrupt_riff",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="struct.pack",
        operation="error_avi_corrupt_riff",
        inputs={"avi_hex": bad_avi.hex()},
        options={},
        outputs=None,
        comparators={},
        tolerance=TOL_EXACT_COPY,
        expected_status="error",
        error_category="InvalidFormat",
        generator=GENERATOR,
        recipe="Truncated RIFF AVI container whose declared RIFF length exceeds the byte buffer is rejected with InvalidFormat.",
        notes="Adversarial RIFF AVI container bounds check.",
        generated_on=GENERATED_ON_P7,
    )


# ===========================================================================
# 8, 9, 10. Audio compressed codecs & Ogg fixtures
# ===========================================================================

def _g711_alaw_encode_i16(sample: int) -> int:
    mask = 0xD5 if sample >= 0 else 0x55
    mag = sample if sample >= 0 else (-sample - 1)
    if mag < 256:
        seg = 0
    elif mag < 512:
        seg = 1
    elif mag < 1024:
        seg = 2
    elif mag < 2048:
        seg = 3
    elif mag < 4096:
        seg = 4
    elif mag < 8192:
        seg = 5
    elif mag < 16384:
        seg = 6
    else:
        seg = 7
    shift = 4 if seg == 0 else (seg + 3)
    mant = (mag >> shift) & 0x0F
    return ((seg << 4) | mant) ^ mask


def _g711_alaw_decode_i16(code: int) -> int:
    a = code ^ 0x55
    seg = (a >> 4) & 0x07
    mant = a & 0x0F
    if seg == 0:
        mag = (mant << 4) + 8
    else:
        mag = ((mant << 4) + 0x108) << (seg - 1)
    return mag if (a & 0x80) else -mag


def _g711_ulaw_encode_i16(sample: int) -> int:
    sign = 0x80 if sample < 0 else 0x00
    mag = -sample if sample < 0 else sample
    if mag > 32635:
        mag = 32635
    biased = mag + 132
    if biased < 0x0100:
        seg = 0
    elif biased < 0x0200:
        seg = 1
    elif biased < 0x0400:
        seg = 2
    elif biased < 0x0800:
        seg = 3
    elif biased < 0x1000:
        seg = 4
    elif biased < 0x2000:
        seg = 5
    elif biased < 0x4000:
        seg = 6
    else:
        seg = 7
    mant = (biased >> (seg + 3)) & 0x0F
    return (sign | (seg << 4) | mant) ^ 0xFF


def _g711_ulaw_decode_i16(code: int) -> int:
    u = code ^ 0xFF
    seg = (u >> 4) & 0x07
    mant = u & 0x0F
    mag = (((mant << 3) + 132) << seg) - 132
    return -mag if (u & 0x80) else mag


def _build_g711_wav(codes_interleaved: bytes, sr: int, ch: int, fmt_tag: int) -> bytes:
    n_frames = len(codes_interleaved) // ch
    pad = b"\x00" if (len(codes_interleaved) % 2 == 1) else b""
    fmt = struct.pack("<HHIIHHH", fmt_tag, ch, sr, sr * ch, ch, 8, 0)
    fact = struct.pack("<I", n_frames)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", len(fact)) + fact
        + b"data" + struct.pack("<I", len(codes_interleaved)) + codes_interleaved + pad
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


def fixture_audio_mu_law_and_alaw_wav_roundtrip(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch
    import torchaudio
    import torchaudio.functional as AF

    tol_mu = {"rtol": 1e-6, "atol": 1e-6}
    tol_g711 = {"rtol": 1e-4, "atol": 1e-4}
    q_ch = 256
    sr_mu = 16000

    # Continuous mu-law samples matching torchaudio.functional.mu_law_encoding / decoding
    wf_np = np.array(
        [[
            -1.0, -0.82, -0.5, -0.23, -0.07, -0.01, 0.0, 0.015,
            0.09, 0.25, 0.43, 0.61, 0.75, 0.88, 0.96, 1.0,
        ]],
        dtype=np.float64,
    )
    wf_t = torch.tensor(wf_np, dtype=torch.float64)
    mu_codes_t = AF.mu_law_encoding(wf_t, quantization_channels=q_ch)
    mu_dec_t = AF.mu_law_decoding(mu_codes_t, quantization_channels=q_ch)
    mu_codes_1d = mu_codes_t.reshape(-1).to(torch.int64).numpy()

    # ITU-T G.711 A-law (0x0006) stereo 8 kHz WAV (24 frames)
    sr_g, ch_a, n_a = 8000, 2, 24
    alaw_codes = bytearray()
    alaw_exp = np.zeros((ch_a, n_a), dtype=np.float64)
    for t in range(n_a):
        s0 = int(round(22000.0 * math.sin(2.0 * math.pi * 400.0 * t / sr_g)))
        s1 = int(round(18000.0 * math.cos(2.0 * math.pi * 700.0 * t / sr_g)))
        c0 = _g711_alaw_encode_i16(s0)
        c1 = _g711_alaw_encode_i16(s1)
        alaw_codes.extend((c0, c1))
        alaw_exp[0, t] = _g711_alaw_decode_i16(c0) / 32768.0
        alaw_exp[1, t] = _g711_alaw_decode_i16(c1) / 32768.0
    alaw_wav = _build_g711_wav(bytes(alaw_codes), sr_g, ch_a, 0x0006)

    # ITU-T G.711 mu-law (0x0007) mono 8 kHz WAV (25 frames -> odd byte count + RIFF pad)
    ch_u, n_u = 1, 25
    ulaw_codes = bytearray()
    ulaw_exp = np.zeros((ch_u, n_u), dtype=np.float64)
    for t in range(n_u):
        s0 = int(round(24000.0 * math.sin(2.0 * math.pi * 550.0 * t / sr_g + 0.3)))
        c0 = _g711_ulaw_encode_i16(s0)
        ulaw_codes.append(c0)
        ulaw_exp[0, t] = _g711_ulaw_decode_i16(c0) / 32768.0
    ulaw_wav = _build_g711_wav(bytes(ulaw_codes), sr_g, ch_u, 0x0007)

    return make_fixture(
        id="audio/mu_law_and_alaw_wav_roundtrip",
        schema=SCHEMA_V2,
        upstream_package="torchaudio",
        upstream_version=ext_ver["torchaudio"],
        upstream_function="torchaudio.functional.mu_law_encoding",
        operation="mu_law_and_alaw_wav_roundtrip",
        inputs={
            "waveform": arr(wf_np, "f64"),
            "alaw_wav_hex": alaw_wav.hex(),
            "ulaw_wav_hex": ulaw_wav.hex(),
        },
        options={"sample_rate": sr_mu, "quantization_channels": q_ch},
        outputs={
            "mu_law_codes": arr(mu_codes_1d, "i64"),
            "mu_law_decoded": arr(mu_dec_t.numpy(), "f64"),
            "alaw_decoded": arr(alaw_exp, "f64"),
            "ulaw_decoded": arr(ulaw_exp, "f64"),
            "alaw_roundtrip": arr(alaw_exp, "f64"),
            "ulaw_roundtrip": arr(ulaw_exp, "f64"),
        },
        comparators={
            "mu_law_codes": {"kind": "int_exact"},
            "mu_law_decoded": {"kind": "close", **tol_mu},
            "alaw_decoded": {"kind": "close", **tol_g711},
            "ulaw_decoded": {"kind": "close", **tol_g711},
            "alaw_roundtrip": {"kind": "close", **tol_g711},
            "ulaw_roundtrip": {"kind": "close", **tol_g711},
        },
        tolerance=tol_g711,
        generator=GENERATOR,
        recipe="bml.audio.mu_law_encode/mu_law_decode (quantization_channels=256) vs torchaudio.functional.mu_law_encoding/decoding plus ITU-T G.711 A-law (0x0006) stereo and mu-law (0x0007) mono WAV decode/round-trip parity.",
        notes=f"Generated on runtime torchaudio {torchaudio.__version__} and torch {torch.__version__}.",
        generated_on=GENERATED_ON_P7,
    )


_IMA_STEP_TABLE = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
]
_IMA_INDEX_TABLE = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8]


def _ima_decode_nibble(nibble: int, predictor: int, step_index: int) -> tuple[int, int]:
    nib = nibble & 0x0F
    step = _IMA_STEP_TABLE[step_index]
    vpdiff = step >> 3
    if nib & 4:
        vpdiff += step
    if nib & 2:
        vpdiff += step >> 1
    if nib & 1:
        vpdiff += step >> 2
    if nib & 8:
        predictor -= vpdiff
    else:
        predictor += vpdiff
    predictor = max(-32768, min(32767, predictor))
    step_index = max(0, min(88, step_index + _IMA_INDEX_TABLE[nib]))
    return predictor, step_index


def _ogg_crc32(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= (b & 0xFF) << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def fixture_audio_ima_adpcm_and_ogg_flac_roundtrip() -> dict[str, Any]:
    tol = {"rtol": 1e-4, "atol": 1e-4}
    sr = 16000
    ch = 2
    spb = 17  # 1 header sample + 2 * 8 nibble samples per channel per block
    words_per_ch = (spb - 1) // 8  # 2
    block_align = ch * 4 + ch * words_per_ch * 4  # 24
    num_blocks = 2
    fact_samples = 29  # < 34 to exercise fact-chunk trimming

    # Build deterministic 2-block stereo IMA-ADPCM payload and decode with exact Python IMA reference
    data_buf = bytearray()
    decoded_pcm = np.zeros((ch, fact_samples), dtype=np.float64)

    for b in range(num_blocks):
        f0 = b * spb
        pred0 = 1200 if b == 0 else -1800
        idx0 = 12 if b == 0 else 18
        pred1 = -900 if b == 0 else 1500
        idx1 = 15 if b == 0 else 10
        data_buf.extend(struct.pack("<hBB", pred0, idx0, 0))
        data_buf.extend(struct.pack("<hBB", pred1, idx1, 0))
        if f0 < fact_samples:
            decoded_pcm[0, f0] = pred0 / 32768.0
            decoded_pcm[1, f0] = pred1 / 32768.0

        for g in range(words_per_ch):
            base_f = f0 + 1 + g * 8
            # Channel 0: 4 bytes (8 nibbles)
            for bi in range(4):
                n_lo = (b * 5 + g * 3 + bi * 7 + 1) & 0x0F
                n_hi = (b * 3 + g * 5 + bi * 11 + 4) & 0x0F
                data_buf.append(n_lo | (n_hi << 4))
                pred0, idx0 = _ima_decode_nibble(n_lo, pred0, idx0)
                if base_f + bi * 2 < fact_samples:
                    decoded_pcm[0, base_f + bi * 2] = pred0 / 32768.0
                pred0, idx0 = _ima_decode_nibble(n_hi, pred0, idx0)
                if base_f + bi * 2 + 1 < fact_samples:
                    decoded_pcm[0, base_f + bi * 2 + 1] = pred0 / 32768.0
            # Channel 1: 4 bytes (8 nibbles)
            for bi in range(4):
                n_lo = (b * 7 + g * 11 + bi * 5 + 9) & 0x0F
                n_hi = (b * 13 + g * 2 + bi * 3 + 6) & 0x0F
                data_buf.append(n_lo | (n_hi << 4))
                pred1, idx1 = _ima_decode_nibble(n_lo, pred1, idx1)
                if base_f + bi * 2 < fact_samples:
                    decoded_pcm[1, base_f + bi * 2] = pred1 / 32768.0
                pred1, idx1 = _ima_decode_nibble(n_hi, pred1, idx1)
                if base_f + bi * 2 + 1 < fact_samples:
                    decoded_pcm[1, base_f + bi * 2 + 1] = pred1 / 32768.0

    byte_rate = (sr * block_align) // spb
    fmt = struct.pack("<HHIIHHHH", 0x0011, ch, sr, byte_rate, block_align, 4, 2, spb)
    fact = struct.pack("<I", fact_samples)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<I", len(fact)) + fact
        + b"data" + struct.pack("<I", len(data_buf)) + bytes(data_buf)
    )
    ima_wav = b"RIFF" + struct.pack("<I", len(body)) + body

    # Stereo waveform [2, 48] for Ogg-FLAC lossless round-trip
    flac_frames = 48
    flac_wf = np.zeros((2, flac_frames), dtype=np.float64)
    for t in range(flac_frames):
        flac_wf[0, t] = round(20000.0 * math.sin(2.0 * math.pi * 440.0 * t / sr)) / 32768.0
        flac_wf[1, t] = round(18000.0 * math.cos(2.0 * math.pi * 660.0 * t / sr)) / 32768.0

    # RFC 3533 Ogg CRC-32 vectors
    crc_msgs = [b"123456789", b"OggS", b""]
    crc_vals = [_ogg_crc32(m) for m in crc_msgs]
    assert crc_vals[0] == 0x89A1897F

    return make_fixture(
        id="audio/ima_adpcm_and_ogg_flac_roundtrip",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="struct.pack",
        operation="ima_adpcm_and_ogg_flac_roundtrip",
        inputs={
            "ima_wav_hex": ima_wav.hex(),
            "flac_waveform": arr(flac_wf, "f64"),
            "crc_msg0_hex": crc_msgs[0].hex(),
            "crc_msg1_hex": crc_msgs[1].hex(),
            "crc_msg2_hex": crc_msgs[2].hex(),
        },
        options={"flac_sr": sr},
        outputs={
            "ima_sample_rate": sr,
            "ima_decoded": arr(decoded_pcm, "f64"),
            "ogg_magic_ok": 1,
            "ogg_flac_decoded": arr(flac_wf, "f64"),
            "ogg_crc32_vectors": arr(crc_vals, "i64"),
        },
        comparators={
            "ima_sample_rate": {"kind": "int_exact"},
            "ima_decoded": {"kind": "close", **tol},
            "ogg_magic_ok": {"kind": "int_exact"},
            "ogg_flac_decoded": {"kind": "close", **tol},
            "ogg_crc32_vectors": {"kind": "int_exact"},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="4-bit Microsoft IMA-ADPCM (0x0011) stereo WAV decode with fact-chunk trimming against exact Python IMA reference, RFC 9639 Ogg-FLAC round-trip, and RFC 3533 ogg_crc32 test vectors.",
        notes="Verifies exact non-reflected MSB-first polynomial 0x04C11DB7 Ogg CRC-32 (123456789 -> 0x89A1897F).",
        generated_on=GENERATED_ON_P7,
    )


def fixture_audio_error_ogg_bad_crc32() -> dict[str, Any]:
    payload = b"hello ogg crc32 verification"
    header_zero_crc = (
        b"OggS"
        + bytes([0, 0x06])              # version=0, BOS|EOS
        + struct.pack("<QIII", 48000, 0x11223344, 0, 0)
        + bytes([1, len(payload)])
    )
    page = bytearray(header_zero_crc + payload)
    crc = _ogg_crc32(bytes(page))
    struct.pack_into("<I", page, 22, crc)
    # Flip a single bit in the payload so CRC-32 verification fails
    page[-3] ^= 0x01

    return make_fixture(
        id="audio/error_ogg_bad_crc32",
        schema=SCHEMA_V2,
        upstream_package="python",
        upstream_version="3.12",
        upstream_function="struct.pack",
        operation="error_ogg_bad_crc32",
        inputs={"ogg_hex": bytes(page).hex()},
        options={},
        outputs=None,
        comparators={},
        tolerance=TOL_EXACT_COPY,
        expected_status="error",
        error_category="InvalidFormat",
        generator=GENERATOR,
        recipe="Single-bit corrupted RFC 3533 OggS page is rejected by demux_ogg_packets with InvalidFormat.",
        notes="Adversarial RFC 3533 Ogg CRC-32 tamper detection check.",
        generated_on=GENERATED_ON_P7,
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

    _, ext_ver = _load_versions()
    fixtures = [
        fixture_llm_kquant_q4k_q6k_forward(ext_ver),
        fixture_llm_lora_bmlr_merge_parity(ext_ver),
        fixture_llm_stream_utf8_stop_chunks(ext_ver),
        fixture_flash_sdpa_causal_and_noncausal_lse(ext_ver),
        fixture_vision_avi_raw_rgb24_roundtrip(),
        fixture_vision_avi_multistream_pcm16_audio(),
        fixture_vision_error_avi_corrupt_riff(),
        fixture_audio_mu_law_and_alaw_wav_roundtrip(ext_ver),
        fixture_audio_ima_adpcm_and_ogg_flac_roundtrip(),
        fixture_audio_error_ogg_bad_crc32(),
    ]
    n = write_additive(fixtures, fixtures_dir=args.fixtures_dir)
    print(f"TOTAL {n} Wave P7 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
