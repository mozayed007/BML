#!/usr/bin/env python3
"""Generate Wave P6 LLM & Tokenizer ``bml.conformance.v2`` oracle cassettes (10 fixtures).

Expands the conformance suite from 424 to 434 pinned oracle cassettes:
  1. torch/tokenizer_bpe_utf8_and_specials          - Byte-Level BPE ASCII, Arabic + emoji UTF-8, special tokens
  2. torch/tokenizer_unigram_viterbi_dp             - SentencePiece Unigram exact Viterbi DP + metaspace + <unk>
  3. torch/tokenizer_hf_json_and_gguf_vocab         - HF tokenizer.json BPE + GGUF v3 metadata BPE load/encode/decode parity
  4. torch/llm_rope_interleaved_vs_neox             - RoPE Interleaved vs NeoX with nonzero start_pos=3 [3, 2, 4]
  5. torch/llm_gqa_kv_cache_prefill_step_parity     - 2-layer tied Qwen2-bias Interleaved GQA prefill + 2-step ModelKvCache
  6. torch/llm_untied_head_and_rmsnorm              - 2-layer untied NeoX decoder + standalone RmsNorm forward/backward
  7. torch/llm_gguf_q8_0_and_q4_0_model_parity      - Synthetic GGUF v3 Q8_0 + Q4_0 LlamaModel.from_gguf prefill + step
  8. torch/llm_lora_adapter_forward_backward_merge  - LoraAdapter forward, 2-step AdamW with frozen base, merge_into_base
  9. torch/llm_error_token_out_of_vocab             - IndexOutOfBounds when token_id >= vocab_size
 10. torch/tokenizer_error_malformed_hf_json        - InvalidFormat on malformed HF tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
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

GENERATOR = "reference/oracles/gen_p6_llm_tok.py"
GENERATED_ON_P6 = "2026-12-23"


def _load_external_versions() -> dict[str, str]:
    ext = json.loads((REFERENCE_DIR / "versions-external.json").read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in ext.get("packages", {}).items()}


def _det_array(shape: tuple[int, ...], seed_offset: int, scale: float = 0.5) -> np.ndarray:
    n = int(np.prod(shape))
    idx = np.arange(n, dtype=np.int64)
    raw = (((idx * 19 + seed_offset * 13 + 11) % 37) - 18).astype(np.float64) / 18.0
    return (raw * scale).reshape(shape)


# ===========================================================================
# Exact SplitMix64 + Xavier mirror of bml.core / bml.llm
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


def _init_xavier(rng: SplitMix64, rows: int, cols: int) -> np.ndarray:
    limit = math.sqrt(6.0 / float(rows + cols)) * 0.5
    vals = [(2.0 * rng.next_f64() - 1.0) * limit for _ in range(rows * cols)]
    return np.array(vals, dtype=np.float64).reshape(rows, cols)


# ===========================================================================
# Pure-Python GPT-2 Byte-Level BPE + SentencePiece Unigram Reference Oracles
# ===========================================================================

def _gpt2_byte_to_unicode(b: int) -> int:
    if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255):
        return b
    if b <= 32:
        return 256 + b
    if 127 <= b <= 160:
        return 256 + 33 + (b - 127)
    return 323


def _gpt2_unicode_to_byte(cp: int) -> int | None:
    if (33 <= cp <= 126) or (161 <= cp <= 172) or (174 <= cp <= 255):
        return cp
    if 256 <= cp <= 288:
        return cp - 256
    if 289 <= cp <= 322:
        return 127 + (cp - 289)
    if cp == 323:
        return 173
    return None


def _gpt2_byte_str(b: int) -> str:
    return chr(_gpt2_byte_to_unicode(b))


def _split_special_tokens(text: str, specials: list[tuple[int, str]]) -> list[tuple[bool, int, str]]:
    if not text:
        return []
    if not specials:
        return [(False, 0, text)]
    raw = text.encode("utf-8")
    sp_encoded = [(sid, s.encode("utf-8")) for sid, s in specials]
    out: list[tuple[bool, int, str]] = []
    n = len(raw)
    seg_start = 0
    pos = 0
    while pos < n:
        best_len = 0
        best_id = 0
        for sid, sp_b in sp_encoded:
            if len(sp_b) > best_len and raw[pos : pos + len(sp_b)] == sp_b:
                best_len = len(sp_b)
                best_id = sid
        if best_len > 0:
            if pos > seg_start:
                out.append((False, 0, raw[seg_start:pos].decode("utf-8")))
            out.append((True, best_id, raw[pos : pos + best_len].decode("utf-8")))
            pos += best_len
            seg_start = pos
        else:
            pos += 1
    if seg_start < n:
        out.append((False, 0, raw[seg_start:n].decode("utf-8")))
    return out


def _pretokenize_byte_chunks(raw: bytes) -> list[bytes]:
    def is_letter(b: int) -> bool:
        return (65 <= b <= 90) or (97 <= b <= 122)

    def is_digit(b: int) -> bool:
        return 48 <= b <= 57

    def is_space(b: int) -> bool:
        return b in (32, 9)

    def is_nl(b: int) -> bool:
        return b in (10, 13)

    chunks: list[bytes] = []
    n = len(raw)
    i = 0
    while i < n:
        start = i
        b = raw[i]
        if is_nl(b):
            i += 1
            while i < n and is_nl(raw[i]):
                i += 1
        elif b == 32 and i + 1 < n and not is_space(raw[i + 1]) and not is_nl(raw[i + 1]):
            nb = raw[i + 1]
            i += 2
            if is_letter(nb) or nb >= 0x80:
                while i < n and (is_letter(raw[i]) or raw[i] >= 0x80):
                    i += 1
            elif is_digit(nb):
                while i < n and is_digit(raw[i]):
                    i += 1
            else:
                while (
                    i < n
                    and not is_letter(raw[i])
                    and not is_digit(raw[i])
                    and not is_space(raw[i])
                    and not is_nl(raw[i])
                    and raw[i] < 0x80
                ):
                    i += 1
        elif is_space(b):
            i += 1
            while i < n and is_space(raw[i]):
                if raw[i] == 32 and i + 1 < n and not is_space(raw[i + 1]) and not is_nl(raw[i + 1]):
                    break
                i += 1
        elif is_letter(b) or b >= 0x80:
            i += 1
            while i < n and (is_letter(raw[i]) or raw[i] >= 0x80):
                i += 1
        elif is_digit(b):
            i += 1
            while i < n and is_digit(raw[i]):
                i += 1
        else:
            i += 1
            while (
                i < n
                and not is_letter(raw[i])
                and not is_digit(raw[i])
                and not is_space(raw[i])
                and not is_nl(raw[i])
                and raw[i] < 0x80
            ):
                i += 1
        chunks.append(raw[start:i])
    return chunks


class RefBpeTokenizer:
    def __init__(
        self,
        vocab: list[str],
        merges: list[tuple[str, str]],
        specials: list[tuple[int, str]],
        bos_id: int | None,
        eos_id: int | None,
        unk_id: int | None,
        pad_id: int | None,
    ) -> None:
        self.vocab = list(vocab)
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.merge_ranks = {(a, b): r for r, (a, b) in enumerate(merges)}
        self.special_map: dict[int, str] = {}
        self.specials: list[tuple[int, str]] = []
        for sid, s in specials:
            if s:
                self.special_map[sid] = s
                self.specials.append((sid, s))
        for opt_id in (bos_id, eos_id, pad_id):
            if opt_id is not None and opt_id not in self.special_map:
                s = self.vocab[opt_id]
                if s:
                    self.special_map[opt_id] = s
                    self.specials.append((opt_id, s))
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.pad_id = pad_id

    def _merge(self, syms: list[str]) -> list[str]:
        cur = list(syms)
        while len(cur) >= 2:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(cur) - 1):
                pair = (cur[i], cur[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            nxt: list[str] = []
            i = 0
            while i < len(cur):
                if i + 1 < len(cur) and (cur[i], cur[i + 1]) == best_pair:
                    nxt.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        out: list[int] = []
        if add_special_tokens and self.bos_id is not None:
            out.append(self.bos_id)
        for is_sp, sid, seg in _split_special_tokens(text, self.specials):
            if is_sp:
                out.append(sid)
            else:
                for ch in _pretokenize_byte_chunks(seg.encode("utf-8")):
                    syms = [_gpt2_byte_str(b) for b in ch]
                    for sym in self._merge(syms):
                        tid = self.tok2id.get(sym, self.unk_id)
                        assert tid is not None, f"missing token {sym!r}"
                        out.append(tid)
        if add_special_tokens and self.eos_id is not None:
            out.append(self.eos_id)
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        out_parts: list[str] = []
        pending = bytearray()
        for tid in ids:
            if tid in self.special_map:
                if not skip_special_tokens:
                    if pending:
                        out_parts.append(bytes(pending).decode("utf-8", errors="replace"))
                        pending.clear()
                    out_parts.append(self.special_map[tid])
            else:
                piece = self.vocab[tid]
                for ch in piece:
                    b = _gpt2_unicode_to_byte(ord(ch))
                    if b is not None:
                        pending.append(b)
                    else:
                        pending.extend(ch.encode("utf-8"))
        if pending:
            out_parts.append(bytes(pending).decode("utf-8", errors="replace"))
        return "".join(out_parts)


class RefUnigramTokenizer:
    def __init__(
        self,
        vocab: list[str],
        scores: list[float],
        bos_id: int | None,
        eos_id: int | None,
        unk_id: int,
        add_dummy_prefix: bool = True,
    ) -> None:
        self.vocab = list(vocab)
        self.scores = list(scores)
        self.tok2id = {t: i for i, t in enumerate(self.vocab)}
        self.special_map: dict[int, str] = {}
        self.specials: list[tuple[int, str]] = []
        for opt_id in (bos_id, eos_id):
            if opt_id is not None:
                self.special_map[opt_id] = self.vocab[opt_id]
                self.specials.append((opt_id, self.vocab[opt_id]))
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.add_dummy_prefix = add_dummy_prefix
        self.unk_penalty = min(scores) - 10.0

    def _viterbi(self, segment: str) -> list[int]:
        m = len(segment)
        if m == 0:
            return []
        neg_inf = -1.0e300
        best_score = [neg_inf] * (m + 1)
        best_prev = [0] * (m + 1)
        best_id = [-1] * (m + 1)
        best_score[0] = 0.0
        for i in range(m):
            if best_score[i] <= neg_inf * 0.5:
                continue
            matched_single = False
            for j in range(i + 1, m + 1):
                sub = segment[i:j]
                tid = self.tok2id.get(sub)
                if tid is not None and tid not in self.special_map:
                    cand = best_score[i] + self.scores[tid]
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_id[j] = tid
                    if j == i + 1:
                        matched_single = True
            if not matched_single:
                cand = best_score[i] + self.unk_penalty
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_id[i + 1] = -1
        out: list[int] = []
        cur = m
        while cur > 0:
            tid = best_id[cur]
            out.append(self.unk_id if tid < 0 else tid)
            cur = best_prev[cur]
        out.reverse()
        return out

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        out: list[int] = []
        if add_special_tokens and self.bos_id is not None:
            out.append(self.bos_id)
        first_plain = True
        for is_sp, sid, seg in _split_special_tokens(text, self.specials):
            if is_sp:
                out.append(sid)
            else:
                norm = ("\u2581" if (self.add_dummy_prefix and first_plain and seg) else "") + seg.replace(" ", "\u2581")
                first_plain = False
                out.extend(self._viterbi(norm))
        if add_special_tokens and self.eos_id is not None:
            out.append(self.eos_id)
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        out_parts: list[str] = []
        pending: list[str] = []
        strip_leading = self.add_dummy_prefix
        for tid in ids:
            if tid in self.special_map:
                if not skip_special_tokens:
                    if pending:
                        seg = "".join(pending).replace("\u2581", " ")
                        if strip_leading and seg.startswith(" "):
                            seg = seg[1:]
                            strip_leading = False
                        elif seg:
                            strip_leading = False
                        out_parts.append(seg)
                        pending.clear()
                    out_parts.append(self.special_map[tid])
            else:
                pending.append(self.vocab[tid])
        if pending:
            seg = "".join(pending).replace("\u2581", " ")
            if strip_leading and seg.startswith(" "):
                seg = seg[1:]
            out_parts.append(seg)
        return "".join(out_parts)


# ===========================================================================
# GGUF v3 binary writers + PyTorch float64 Llama/Qwen2 decoder reference
# ===========================================================================

def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align_bytes(buf: bytearray, alignment: int = 32) -> None:
    rem = len(buf) % alignment
    if rem:
        buf.extend(b"\x00" * (alignment - rem))


def _f16_to_f32(bits: int) -> float:
    return float(np.frombuffer(struct.pack("<H", bits & 0xFFFF), dtype="<f2")[0].astype(np.float32))


def _make_q8_0_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    assert (rows * cols) % 32 == 0
    n_blocks = (rows * cols) // 32
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    scale_bits_table = [0x2C00, 0xAC00, 0x2800, 0xA800, 0x3000, 0xB000]  # +-0.0625, +-0.03125, +-0.125
    for blk in range(n_blocks):
        d_bits = scale_bits_table[(blk + seed) % len(scale_bits_table)]
        d_f32 = np.float32(_f16_to_f32(d_bits))
        buf.extend(struct.pack("<H", d_bits))
        for j in range(32):
            q = ((blk * 17 + j * 11 + seed * 7 + 3) % 25) - 12
            buf.extend(struct.pack("<b", q))
            vals[blk * 32 + j] = float(d_f32 * np.float32(q))
    return bytes(buf), vals.reshape(rows, cols)


def _make_q4_0_tensor(rows: int, cols: int, seed: int) -> tuple[bytes, np.ndarray]:
    assert (rows * cols) % 32 == 0
    n_blocks = (rows * cols) // 32
    buf = bytearray()
    vals = np.zeros(rows * cols, dtype=np.float64)
    scale_bits_table = [0x2C00, 0xA800, 0x2800, 0xAC00]  # 0.0625, -0.03125, 0.03125, -0.0625
    for blk in range(n_blocks):
        d_bits = scale_bits_table[(blk + seed) % len(scale_bits_table)]
        d_f32 = np.float32(_f16_to_f32(d_bits))
        buf.extend(struct.pack("<H", d_bits))
        for j in range(16):
            lo = ((blk * 5 + j * 3 + seed + 1) % 15) + 1
            hi = ((blk * 7 + j * 5 + seed + 4) % 15) + 1
            buf.append((lo & 0x0F) | ((hi & 0x0F) << 4))
            vals[blk * 32 + j] = float(d_f32 * np.float32(lo - 8))
            vals[blk * 32 + 16 + j] = float(d_f32 * np.float32(hi - 8))
    return bytes(buf), vals.reshape(rows, cols)


def _torch_apply_rope(
    x: Any,
    start_pos: int,
    theta: float,
    mode: str,
) -> Any:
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


def _torch_llama_forward(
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
) -> np.ndarray:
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
        if layer.get("b_q") is not None:
            q = q + torch.tensor(layer["b_q"], dtype=torch.float64)
        if layer.get("b_k") is not None:
            k = k + torch.tensor(layer["b_k"], dtype=torch.float64)
        if layer.get("b_v") is not None:
            v = v + torch.tensor(layer["b_v"], dtype=torch.float64)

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
    return logits.detach().numpy()


def _init_splitmix_llama_weights(
    *,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    tie_word_embeddings: bool,
    attention_bias: bool,
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray, np.ndarray | None]:
    rng = SplitMix64(seed)
    token_emb = _init_xavier(rng, vocab_size, hidden_size)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    layers: list[dict[str, Any]] = []
    for _ in range(n_layers):
        s_attn = rng.next_u64()
        s_mlp = rng.next_u64()
        rng_a = SplitMix64(s_attn)
        w_q = _init_xavier(rng_a, q_dim, hidden_size)
        w_k = _init_xavier(rng_a, kv_dim, hidden_size)
        w_v = _init_xavier(rng_a, kv_dim, hidden_size)
        w_o = _init_xavier(rng_a, hidden_size, q_dim)
        b_q = _init_xavier(rng_a, 1, q_dim).reshape(q_dim) if attention_bias else None
        b_k = _init_xavier(rng_a, 1, kv_dim).reshape(kv_dim) if attention_bias else None
        b_v = _init_xavier(rng_a, 1, kv_dim).reshape(kv_dim) if attention_bias else None
        rng_m = SplitMix64(s_mlp)
        w_gate = _init_xavier(rng_m, intermediate_size, hidden_size)
        w_up = _init_xavier(rng_m, intermediate_size, hidden_size)
        w_down = _init_xavier(rng_m, hidden_size, intermediate_size)
        layers.append(
            {
                "attn_norm": np.ones(hidden_size, dtype=np.float64),
                "w_q": w_q,
                "w_k": w_k,
                "w_v": w_v,
                "w_o": w_o,
                "b_q": b_q,
                "b_k": b_k,
                "b_v": b_v,
                "ffn_norm": np.ones(hidden_size, dtype=np.float64),
                "w_gate": w_gate,
                "w_up": w_up,
                "w_down": w_down,
            }
        )
    output_norm = np.ones(hidden_size, dtype=np.float64)
    lm_head = None if tie_word_embeddings else _init_xavier(rng, vocab_size, hidden_size)
    return token_emb, layers, output_norm, lm_head


# ===========================================================================
# 1. torch/tokenizer_bpe_utf8_and_specials
# ===========================================================================

def fixture_tokenizer_bpe_utf8_and_specials(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    base_vocab = [_gpt2_byte_str(b) for b in range(256)]
    g_sp = _gpt2_byte_str(32)
    ar_bytes = "مر".encode("utf-8")
    ar_b = [_gpt2_byte_str(b) for b in ar_bytes]

    extra_vocab = [
        "he",              # 256
        "ll",              # 257
        "hell",            # 258
        "hello",           # 259
        g_sp + "w",        # 260
        g_sp + "wo",       # 261
        g_sp + "wor",      # 262
        g_sp + "worl",     # 263
        g_sp + "world",    # 264
        g_sp + "B",        # 265
        g_sp + "BM",       # 266
        g_sp + "BML",      # 267
        ar_b[0] + ar_b[1],                         # 268
        ar_b[2] + ar_b[3],                         # 269
        ar_b[0] + ar_b[1] + ar_b[2] + ar_b[3],     # 270
        "<|bos|>",         # 271
        "<|eos|>",         # 272
        "<|unk|>",         # 273
        "<|sep|>",         # 274
        "<|sep_long|>",    # 275
    ]
    merges = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        (g_sp, "w"),
        (g_sp + "w", "o"),
        (g_sp + "wo", "r"),
        (g_sp + "wor", "l"),
        (g_sp + "worl", "d"),
        (g_sp, "B"),
        (g_sp + "B", "M"),
        (g_sp + "BM", "L"),
        (ar_b[0], ar_b[1]),
        (ar_b[2], ar_b[3]),
        (ar_b[0] + ar_b[1], ar_b[2] + ar_b[3]),
    ]
    specials = [(274, "<|sep|>"), (275, "<|sep_long|>")]
    tok = RefBpeTokenizer(
        base_vocab + extra_vocab,
        merges,
        specials,
        bos_id=271,
        eos_id=272,
        unk_id=273,
        pad_id=None,
    )

    ascii_text = "hello world BML"
    utf8_text = "مرحبا 🌍 hello world 🚀"
    special_text = "hello<|sep_long|>مرحبا<|sep|> world"

    ascii_ids = tok.encode(ascii_text, False)
    ascii_ids_special = tok.encode(ascii_text, True)
    ascii_dec_skip = tok.decode(ascii_ids_special, True)
    ascii_dec_keep = tok.decode(ascii_ids_special, False)

    utf8_ids = tok.encode(utf8_text, False)
    utf8_roundtrip = tok.decode(utf8_ids, False)
    assert utf8_roundtrip == utf8_text

    special_ids = tok.encode(special_text, True)
    special_dec_skip = tok.decode(special_ids, True)
    special_dec_keep = tok.decode(special_ids, False)

    return make_fixture(
        id="torch/tokenizer_bpe_utf8_and_specials",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.tensor",
        operation="tokenizer_bpe_utf8_and_specials",
        inputs={
            "ascii_text": ascii_text,
            "utf8_text": utf8_text,
            "special_text": special_text,
        },
        options={
            "extra_vocab": extra_vocab,
            "merges": [[a, b] for a, b in merges],
            "specials": [[sid, s] for sid, s in specials],
            "bos_id": 271,
            "eos_id": 272,
            "unk_id": 273,
        },
        outputs={
            "ascii_ids": arr(ascii_ids, "i64"),
            "ascii_ids_special": arr(ascii_ids_special, "i64"),
            "ascii_dec_skip": ascii_dec_skip,
            "ascii_dec_keep": ascii_dec_keep,
            "utf8_ids": arr(utf8_ids, "i64"),
            "utf8_roundtrip": utf8_roundtrip,
            "special_ids": arr(special_ids, "i64"),
            "special_dec_skip": special_dec_skip,
            "special_dec_keep": special_dec_keep,
        },
        comparators={
            "ascii_ids": {"kind": "int_exact"},
            "ascii_ids_special": {"kind": "int_exact"},
            "ascii_dec_skip": {"kind": "exact"},
            "ascii_dec_keep": {"kind": "exact"},
            "utf8_ids": {"kind": "int_exact"},
            "utf8_roundtrip": {"kind": "exact"},
            "special_ids": {"kind": "int_exact"},
            "special_dec_skip": {"kind": "exact"},
            "special_dec_keep": {"kind": "exact"},
        },
        tolerance=TOL_EXACT_COPY,
        generator=GENERATOR,
        recipe="Byte-Level BPE encode/decode across ASCII, multibyte UTF-8 (Arabic + emoji), and overlapping special tokens with add_special_tokens and skip_special_tokens toggles.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 2. torch/tokenizer_unigram_viterbi_dp
# ===========================================================================

def fixture_tokenizer_unigram_viterbi_dp(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    ms = "\u2581"
    vocab = [
        "<unk>",      # 0
        "<s>",        # 1
        "</s>",       # 2
        ms,           # 3
        "h",          # 4
        "e",          # 5
        "l",          # 6
        "o",          # 7
        "w",          # 8
        "r",          # 9
        "d",          # 10
        "a",          # 11
        "b",          # 12
        "c",          # 13
        "lo",         # 14
        "rld",        # 15
        ms + "hel",   # 16
        ms + "hello", # 17
        ms + "wo",    # 18
        ms + "world", # 19
        ms + "a",     # 20
        ms + "ab",    # 21
        "cd",         # 22
        "bcd",        # 23
    ]
    scores = [
        0.0, 0.0, 0.0, -5.0,
        -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0, -6.0,
        -2.5, -0.4, -2.5, -1.0, -0.4, -2.0, -1.5, -1.0, -3.0, -0.5,
    ]
    tok = RefUnigramTokenizer(vocab, scores, bos_id=1, eos_id=2, unk_id=0, add_dummy_prefix=True)

    viterbi_text = "hello world abcd"
    unk_text = "hello z world"

    viterbi_ids = tok.encode(viterbi_text, False)
    viterbi_ids_special = tok.encode(viterbi_text, True)
    viterbi_roundtrip = tok.decode(viterbi_ids, False)
    viterbi_dec_skip = tok.decode(viterbi_ids_special, True)
    viterbi_dec_keep = tok.decode(viterbi_ids_special, False)
    assert viterbi_ids == [17, 18, 15, 20, 23]
    assert viterbi_roundtrip == viterbi_text

    unk_ids = tok.encode(unk_text, False)
    unk_decoded = tok.decode(unk_ids, False)
    assert unk_ids == [17, 3, 0, 18, 15]
    assert unk_decoded == "hello <unk> world"

    return make_fixture(
        id="torch/tokenizer_unigram_viterbi_dp",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.tensor",
        operation="tokenizer_unigram_viterbi_dp",
        inputs={
            "viterbi_text": viterbi_text,
            "unk_text": unk_text,
        },
        options={
            "vocab": vocab,
            "scores": scores,
            "bos_id": 1,
            "eos_id": 2,
            "unk_id": 0,
            "add_dummy_prefix": True,
        },
        outputs={
            "viterbi_ids": arr(viterbi_ids, "i64"),
            "viterbi_ids_special": arr(viterbi_ids_special, "i64"),
            "viterbi_roundtrip": viterbi_roundtrip,
            "viterbi_dec_skip": viterbi_dec_skip,
            "viterbi_dec_keep": viterbi_dec_keep,
            "unk_ids": arr(unk_ids, "i64"),
            "unk_decoded": unk_decoded,
        },
        comparators={
            "viterbi_ids": {"kind": "int_exact"},
            "viterbi_ids_special": {"kind": "int_exact"},
            "viterbi_roundtrip": {"kind": "exact"},
            "viterbi_dec_skip": {"kind": "exact"},
            "viterbi_dec_keep": {"kind": "exact"},
            "unk_ids": {"kind": "int_exact"},
            "unk_decoded": {"kind": "exact"},
        },
        tolerance=TOL_EXACT_COPY,
        generator=GENERATOR,
        recipe="SentencePiece Unigram exact Viterbi DP segmentation (beating greedy left-to-right on 'world' and 'abcd'), metaspace U+2581 prefix round-trip, and <unk> fallback.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 3. torch/tokenizer_hf_json_and_gguf_vocab
# ===========================================================================

def fixture_tokenizer_hf_json_and_gguf_vocab(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    g_sp = _gpt2_byte_str(32)
    vocab = [_gpt2_byte_str(b) for b in range(256)] + [
        "he",               # 256
        "ll",               # 257
        "hell",             # 258
        "hello",            # 259
        g_sp + "w",         # 260
        g_sp + "wo",        # 261
        g_sp + "wor",       # 262
        g_sp + "worl",      # 263
        g_sp + "world",     # 264
        "<|begin_of_text|>",# 265
        "<|end_of_text|>",  # 266
        "<|unk|>",          # 267
        "<|pad|>",          # 268
    ]
    merges = [
        ("h", "e"),
        ("l", "l"),
        ("he", "ll"),
        ("hell", "o"),
        (g_sp, "w"),
        (g_sp + "w", "o"),
        (g_sp + "wo", "r"),
        (g_sp + "wor", "l"),
        (g_sp + "worl", "d"),
    ]
    bos_id, eos_id, unk_id, pad_id = 265, 266, 267, 268

    hf_obj = {
        "version": "1.0",
        "added_tokens": [
            {"id": bos_id, "content": "<|begin_of_text|>", "special": True},
            {"id": eos_id, "content": "<|end_of_text|>", "special": True},
            {"id": unk_id, "content": "<|unk|>", "special": False},
            {"id": pad_id, "content": "<|pad|>", "special": True},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "model": {
            "type": "BPE",
            "vocab": {tok: i for i, tok in enumerate(vocab)},
            "merges": [[a, b] for a, b in merges],
            "unk_token": "<|unk|>",
        },
    }
    hf_json = json.dumps(hf_obj, ensure_ascii=True, separators=(",", ":"))

    # Build matching GGUF v3 binary (0 tensors, 8 KV pairs)
    token_types = [1] * len(vocab)
    token_types[bos_id] = 3
    token_types[eos_id] = 3
    token_types[unk_id] = 2
    token_types[pad_id] = 3

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, 8))

    # 1. tokenizer.ggml.model = "gpt2"
    buf.extend(_gguf_str("tokenizer.ggml.model"))
    buf.extend(struct.pack("<I", 8))
    buf.extend(_gguf_str("gpt2"))

    # 2. tokenizer.ggml.tokens = Array<String>
    buf.extend(_gguf_str("tokenizer.ggml.tokens"))
    buf.extend(struct.pack("<IIQ", 9, 8, len(vocab)))
    for t in vocab:
        buf.extend(_gguf_str(t))

    # 3. tokenizer.ggml.merges = Array<String>
    buf.extend(_gguf_str("tokenizer.ggml.merges"))
    buf.extend(struct.pack("<IIQ", 9, 8, len(merges)))
    for a, b in merges:
        buf.extend(_gguf_str(f"{a} {b}"))

    # 4. tokenizer.ggml.token_type = Array<Uint32>
    buf.extend(_gguf_str("tokenizer.ggml.token_type"))
    buf.extend(struct.pack("<IIQ", 9, 4, len(token_types)))
    for tt in token_types:
        buf.extend(struct.pack("<I", tt))

    # 5-8. bos / eos / unk / pad IDs
    for key, val in (
        ("tokenizer.ggml.bos_token_id", bos_id),
        ("tokenizer.ggml.eos_token_id", eos_id),
        ("tokenizer.ggml.unknown_token_id", unk_id),
        ("tokenizer.ggml.padding_token_id", pad_id),
    ):
        buf.extend(_gguf_str(key))
        buf.extend(struct.pack("<II", 4, val))

    _align_bytes(buf, 32)
    gguf_hex = bytes(buf).hex()

    ref_tok = RefBpeTokenizer(
        vocab,
        merges,
        [(bos_id, "<|begin_of_text|>"), (eos_id, "<|end_of_text|>"), (pad_id, "<|pad|>")],
        bos_id=bos_id,
        eos_id=eos_id,
        unk_id=unk_id,
        pad_id=pad_id,
    )
    text = "hello world 🌍"
    ids = ref_tok.encode(text, False)
    ids_special = ref_tok.encode(text, True)
    dec_skip = ref_tok.decode(ids_special, True)
    dec_keep = ref_tok.decode(ids_special, False)
    assert dec_skip == text
    assert dec_keep == "<|begin_of_text|>hello world 🌍<|end_of_text|>"

    return make_fixture(
        id="torch/tokenizer_hf_json_and_gguf_vocab",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.tensor",
        operation="tokenizer_hf_json_and_gguf_vocab",
        inputs={
            "hf_json": hf_json,
            "gguf_hex": gguf_hex,
            "text": text,
        },
        options={},
        outputs={
            "hf_ids": arr(ids, "i64"),
            "gguf_ids": arr(ids, "i64"),
            "hf_ids_special": arr(ids_special, "i64"),
            "gguf_ids_special": arr(ids_special, "i64"),
            "hf_decoded": dec_skip,
            "gguf_decoded": dec_skip,
            "hf_decoded_keep": dec_keep,
            "gguf_decoded_keep": dec_keep,
            "parity_ok": 1,
        },
        comparators={
            "hf_ids": {"kind": "int_exact"},
            "gguf_ids": {"kind": "int_exact"},
            "hf_ids_special": {"kind": "int_exact"},
            "gguf_ids_special": {"kind": "int_exact"},
            "hf_decoded": {"kind": "exact"},
            "gguf_decoded": {"kind": "exact"},
            "hf_decoded_keep": {"kind": "exact"},
            "gguf_decoded_keep": {"kind": "exact"},
            "parity_ok": {"kind": "int_exact"},
        },
        tolerance=TOL_EXACT_COPY,
        generator=GENERATOR,
        recipe="HuggingFace tokenizer.json BPE loader and GGUF v3 metadata BPE loader exact encode/decode parity across ASCII, emoji UTF-8, and special tokens.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 4. torch/llm_rope_interleaved_vs_neox
# ===========================================================================

def fixture_llm_rope_interleaved_vs_neox(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-9, "atol": 1e-12}
    theta = 500000.0
    start_pos = 3
    x_np = _det_array((3, 2, 4), 601, scale=1.1)
    x_t = torch.tensor(x_np, dtype=torch.float64)

    y_neox = _torch_apply_rope(x_t, start_pos, theta, "neox").numpy()
    y_inter = _torch_apply_rope(x_t, start_pos, theta, "interleaved").numpy()

    return make_fixture(
        id="torch/llm_rope_interleaved_vs_neox",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.cos",
        operation="llm_rope_interleaved_vs_neox",
        inputs={"x": arr(x_np, "f64")},
        options={
            "seq_len": 3,
            "n_heads": 2,
            "head_dim": 4,
            "max_seq_len": 16,
            "start_pos": start_pos,
            "rope_theta": theta,
        },
        outputs={
            "rope_neox": arr(y_neox, "f64"),
            "rope_interleaved": arr(y_inter, "f64"),
        },
        comparators={
            "rope_neox": {"kind": "close", **tol},
            "rope_interleaved": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="PyTorch float64 exact RoPE reference for RopeMode.NeoX and RopeMode.Interleaved with start_pos=3 on [seq=3, n_heads=2, head_dim=4].",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 5. torch/llm_gqa_kv_cache_prefill_step_parity
# ===========================================================================

def fixture_llm_gqa_kv_cache_prefill_step_parity(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-9, "atol": 1e-11}
    cfg = {
        "architecture": "qwen2",
        "vocab_size": 24,
        "hidden_size": 16,
        "intermediate_size": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "max_seq_len": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "seed": 202605,
    }
    prompt_tokens = [2, 7, 15]
    step_tokens = [4, 19]
    all_tokens = prompt_tokens + step_tokens

    token_emb, layers, output_norm, lm_head = _init_splitmix_llama_weights(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
        head_dim=cfg["head_dim"],
        tie_word_embeddings=True,
        attention_bias=True,
        seed=cfg["seed"],
    )
    full_logits = _torch_llama_forward(
        all_tokens,
        token_emb,
        layers,
        output_norm,
        lm_head,
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_theta=cfg["rope_theta"],
        rope_mode="interleaved",
    )

    return make_fixture(
        id="torch/llm_gqa_kv_cache_prefill_step_parity",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.nn.functional.scaled_dot_product_attention",
        operation="llm_gqa_kv_cache_prefill_step_parity",
        inputs={
            "prompt_tokens": arr(prompt_tokens, "i64"),
            "step_tokens": arr(step_tokens, "i64"),
        },
        options=cfg,
        outputs={
            "prefill_logits": arr(full_logits, "f64"),
            "prefill_cached_logits": arr(full_logits[:3], "f64"),
            "step1_logits": arr(full_logits[3], "f64"),
            "step2_logits": arr(full_logits[4], "f64"),
        },
        comparators={
            "prefill_logits": {"kind": "close", **tol},
            "prefill_cached_logits": {"kind": "close", **tol},
            "step1_logits": {"kind": "close", **tol},
            "step2_logits": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="PyTorch float64 2-layer Llama/Qwen2 decoder (n_heads=4, n_kv_heads=2, head_dim=4, hidden=16, inter=32, Qwen2 biases, tied lm_head, Interleaved RoPE) full prefill + 2-step ModelKvCache decode parity.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 6. torch/llm_untied_head_and_rmsnorm
# ===========================================================================

def fixture_llm_untied_head_and_rmsnorm(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-9, "atol": 1e-11}
    cfg = {
        "architecture": "llama",
        "vocab_size": 20,
        "hidden_size": 16,
        "intermediate_size": 24,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 4,
        "max_seq_len": 16,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "seed": 202606,
    }
    tokens = [1, 11, 6, 17]
    token_emb, layers, output_norm, lm_head = _init_splitmix_llama_weights(
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        intermediate_size=cfg["intermediate_size"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
        head_dim=cfg["head_dim"],
        tie_word_embeddings=False,
        attention_bias=False,
        seed=cfg["seed"],
    )
    prefill_logits = _torch_llama_forward(
        tokens,
        token_emb,
        layers,
        output_norm,
        lm_head,
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
        head_dim=cfg["head_dim"],
        rms_norm_eps=cfg["rms_norm_eps"],
        rope_theta=cfg["rope_theta"],
        rope_mode="neox",
    )

    x_rms_np = _det_array((3, 8), 611, scale=1.3)
    w_rms_np = _det_array((8,), 613, scale=0.7) + 1.0
    dy_rms_np = _det_array((3, 8), 617, scale=0.9)

    x_rms = torch.tensor(x_rms_np, dtype=torch.float64, requires_grad=True)
    w_rms = torch.tensor(w_rms_np, dtype=torch.float64, requires_grad=True)
    dy_rms = torch.tensor(dy_rms_np, dtype=torch.float64)
    y_rms = _torch_rmsnorm(x_rms, w_rms, cfg["rms_norm_eps"])
    (y_rms * dy_rms).sum().backward()

    return make_fixture(
        id="torch/llm_untied_head_and_rmsnorm",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.rsqrt",
        operation="llm_untied_head_and_rmsnorm",
        inputs={
            "tokens": arr(tokens, "i64"),
            "x_rms": arr(x_rms_np, "f64"),
            "w_rms": arr(w_rms_np, "f64"),
            "dy_rms": arr(dy_rms_np, "f64"),
        },
        options=cfg,
        outputs={
            "prefill_logits": arr(prefill_logits, "f64"),
            "rms_y": arr(y_rms.detach().numpy(), "f64"),
            "rms_dx": arr(x_rms.grad.detach().numpy(), "f64"),
            "rms_dw": arr(w_rms.grad.detach().numpy(), "f64"),
        },
        comparators={
            "prefill_logits": {"kind": "close", **tol},
            "rms_y": {"kind": "close", **tol},
            "rms_dx": {"kind": "close", **tol},
            "rms_dw": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="PyTorch float64 2-layer untied-lm_head decoder (NeoX RoPE) forward_prefill + standalone RmsNorm forward and analytic backward (dx, dw).",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 7. torch/llm_gguf_q8_0_and_q4_0_model_parity
# ===========================================================================

def fixture_llm_gguf_q8_0_and_q4_0_model_parity(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    tol = {"rtol": 1e-5, "atol": 1e-6}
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

    # Quantized weight tensors (Q8_0 tag=8, Q4_0 tag=2, F32 tag=0)
    emb_raw, emb_np = _make_q8_0_tensor(vocab_size, hidden, 11)
    out_raw, out_np = _make_q8_0_tensor(vocab_size, hidden, 13)
    wq_raw, wq_np = _make_q8_0_tensor(q_dim, hidden, 17)
    wk_raw, wk_np = _make_q4_0_tensor(kv_dim, hidden, 19)
    wv_raw, wv_np = _make_q4_0_tensor(kv_dim, hidden, 23)
    wo_raw, wo_np = _make_q8_0_tensor(hidden, q_dim, 29)
    wg_raw, wg_np = _make_q4_0_tensor(inter, hidden, 31)
    wu_raw, wu_np = _make_q4_0_tensor(inter, hidden, 37)
    wd_raw, wd_np = _make_q8_0_tensor(hidden, inter, 41)

    def _f32_norm(seed: int) -> tuple[bytes, np.ndarray]:
        v32 = (_det_array((hidden,), seed, scale=0.25) + 1.0).astype(np.float32)
        return v32.astype("<f4").tobytes(), v32.astype(np.float64)

    out_norm_raw, out_norm_np = _f32_norm(43)
    attn_norm_raw, attn_norm_np = _f32_norm(47)
    ffn_norm_raw, ffn_norm_np = _f32_norm(53)

    # GGUF inner-first dimensions: (cols, rows) for 2D row-major [rows, cols]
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

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensor_specs), 9))

    def push_kv_str(k: str, v: str) -> None:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<I", 8))
        buf.extend(_gguf_str(v))

    def push_kv_u32(k: str, v: int) -> None:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<II", 4, v))

    def push_kv_f32(k: str, v: float) -> None:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<If", 6, v))

    push_kv_str("general.architecture", "llama")
    push_kv_u32("llama.block_count", n_layers)
    push_kv_u32("llama.embedding_length", hidden)
    push_kv_u32("llama.feed_forward_length", inter)
    push_kv_u32("llama.attention.head_count", n_heads)
    push_kv_u32("llama.attention.head_count_kv", n_kv_heads)
    push_kv_u32("llama.context_length", max_seq_len)
    push_kv_f32("llama.attention.layer_norm_rms_epsilon", rms_eps)
    push_kv_f32("llama.rope.freq_base", rope_theta)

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

    gguf_hex = bytes(buf).hex()

    # LlamaModel.from_gguf uses Interleaved RoPE for general.architecture == "llama"
    prompt_tokens = [1, 5]
    step_token = 3
    all_tokens = prompt_tokens + [step_token]
    full_logits = _torch_llama_forward(
        all_tokens,
        emb_np,
        [
            {
                "attn_norm": attn_norm_np,
                "w_q": wq_np,
                "w_k": wk_np,
                "w_v": wv_np,
                "w_o": wo_np,
                "ffn_norm": ffn_norm_np,
                "w_gate": wg_np,
                "w_up": wu_np,
                "w_down": wd_np,
            }
        ],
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
        id="torch/llm_gguf_q8_0_and_q4_0_model_parity",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.matmul",
        operation="llm_gguf_q8_0_and_q4_0_model_parity",
        inputs={
            "gguf_hex": gguf_hex,
            "prompt_tokens": arr(prompt_tokens, "i64"),
            "step_token": step_token,
        },
        options={},
        outputs={
            "prefill_logits": arr(full_logits, "f64"),
            "prefill_cached_logits": arr(full_logits[:2], "f64"),
            "step_logits": arr(full_logits[2], "f64"),
        },
        comparators={
            "prefill_logits": {"kind": "close", **tol},
            "prefill_cached_logits": {"kind": "close", **tol},
            "step_logits": {"kind": "close", **tol},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="Synthetic GGUF v3 binary with Q8_0 and Q4_0 layer weights (hidden=32, inter=32, n_heads=4, n_kv_heads=2, head_dim=8) loaded via LlamaModel.from_gguf and compared on prefill + 1-step KV-cached logits against PyTorch float64.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 8. torch/llm_lora_adapter_forward_backward_merge
# ===========================================================================

def fixture_llm_lora_adapter_forward_backward_merge(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    tol = {"rtol": 1e-8, "atol": 1e-10}
    rank = 2
    alpha = 4.0
    scale = alpha / float(rank)
    lr = 0.05
    weight_decay = 0.01
    seed0, seed1 = 101, 202

    x_np = _det_array((3, 6), 701, scale=0.8)
    y_np = _det_array((3, 3), 709, scale=0.7)
    w0_np = _det_array((6, 4), 719, scale=0.4)
    b0_np = _det_array((4,), 727, scale=0.15)
    w1_np = _det_array((4, 3), 733, scale=0.4)

    def _init_lora_a(in_f: int, r: int, seed: int) -> np.ndarray:
        rng = SplitMix64(seed)
        bound = 1.0 / math.sqrt(float(in_f))
        return np.array([(2.0 * rng.next_f64() - 1.0) * bound for _ in range(in_f * r)], dtype=np.float64).reshape(in_f, r)

    a0_init = _init_lora_a(6, rank, seed0)
    b0_init = np.zeros((rank, 4), dtype=np.float64)
    a1_init = _init_lora_a(4, rank, seed1)
    b1_init = np.zeros((rank, 3), dtype=np.float64)

    x_t = torch.tensor(x_np, dtype=torch.float64)
    y_t = torch.tensor(y_np, dtype=torch.float64)
    w0_t = torch.tensor(w0_np, dtype=torch.float64, requires_grad=False)
    bias0_t = torch.tensor(b0_np, dtype=torch.float64, requires_grad=False)
    w1_t = torch.tensor(w1_np, dtype=torch.float64, requires_grad=False)

    la0_t = torch.tensor(a0_init, dtype=torch.float64, requires_grad=True)
    lb0_t = torch.tensor(b0_init, dtype=torch.float64, requires_grad=True)
    la1_t = torch.tensor(a1_init, dtype=torch.float64, requires_grad=True)
    lb1_t = torch.tensor(b1_init, dtype=torch.float64, requires_grad=True)

    def forward_unmerged() -> Any:
        h0 = (x_t @ w0_t + bias0_t) + scale * ((x_t @ la0_t) @ lb0_t)
        h = F.silu(h0)
        return (h @ w1_t) + scale * ((h @ la1_t) @ lb1_t)

    with torch.no_grad():
        initial_out = forward_unmerged().numpy().copy()

    opt = torch.optim.AdamW([la0_t, lb0_t, la1_t, lb1_t], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    losses: list[float] = []
    for _ in range(2):
        opt.zero_grad()
        out = forward_unmerged()
        loss = F.mse_loss(out, y_t)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    with torch.no_grad():
        unmerged_out = forward_unmerged().numpy().copy()
        w0_merged = w0_t + scale * (la0_t @ lb0_t)
        w1_merged = w1_t + scale * (la1_t @ lb1_t)
        merged_out = (F.silu(x_t @ w0_merged + bias0_t) @ w1_merged).numpy().copy()

    return make_fixture(
        id="torch/llm_lora_adapter_forward_backward_merge",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.optim.AdamW",
        operation="llm_lora_adapter_forward_backward_merge",
        inputs={
            "X": arr(x_np, "f64"),
            "Y": arr(y_np, "f64"),
            "w0": arr(w0_np, "f64"),
            "b0": arr(b0_np, "f64"),
            "w1": arr(w1_np, "f64"),
        },
        options={
            "rank": rank,
            "alpha": alpha,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed0": seed0,
            "seed1": seed1,
        },
        outputs={
            "initial_out": arr(initial_out, "f64"),
            "loss_step0": scalar(losses[0], "f64"),
            "loss_step1": scalar(losses[1], "f64"),
            "unmerged_out": arr(unmerged_out, "f64"),
            "merged_out": arr(merged_out, "f64"),
            "lora_a0": arr(la0_t.detach().numpy(), "f64"),
            "lora_b0": arr(lb0_t.detach().numpy(), "f64"),
            "base_frozen_ok": 1,
        },
        comparators={
            "initial_out": {"kind": "close", **tol},
            "loss_step0": {"kind": "close", **tol},
            "loss_step1": {"kind": "close", **tol},
            "unmerged_out": {"kind": "close", **tol},
            "merged_out": {"kind": "close", **tol},
            "lora_a0": {"kind": "close", **tol},
            "lora_b0": {"kind": "close", **tol},
            "base_frozen_ok": {"kind": "int_exact"},
        },
        tolerance=tol,
        generator=GENERATOR,
        recipe="PyTorch float64 reference for 2-layer LoraAdapter forward, 2-step AdamW update on LoRA factors with frozen base weights, and merge_into_base forward equivalence.",
        notes=f"Generated on runtime torch {torch.__version__}.",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 9. torch/llm_error_token_out_of_vocab
# ===========================================================================

def fixture_llm_error_token_out_of_vocab(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    return make_fixture(
        id="torch/llm_error_token_out_of_vocab",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.nn.functional.embedding",
        operation="llm_error_token_out_of_vocab",
        inputs={"tokens": arr([1, 8], "i64")},
        options={"vocab_size": 8},
        outputs=None,
        comparators={},
        tolerance=TOL_EXACT_COPY,
        expected_status="error",
        error_category="IndexOutOfBounds",
        generator=GENERATOR,
        recipe="LlamaModel.forward_prefill rejects token_id >= vocab_size (8 >= 8) with IndexOutOfBounds.",
        notes=f"Adversarial out-of-vocab token bounds check (torch {torch.__version__}).",
        generated_on=GENERATED_ON_P6,
    )


# ===========================================================================
# 10. torch/tokenizer_error_malformed_hf_json
# ===========================================================================

def fixture_tokenizer_error_malformed_hf_json(ext_ver: dict[str, str]) -> dict[str, Any]:
    import torch

    return make_fixture(
        id="torch/tokenizer_error_malformed_hf_json",
        schema=SCHEMA_V2,
        upstream_package="torch",
        upstream_version=ext_ver["torch"],
        upstream_function="torch.tensor",
        operation="tokenizer_error_malformed_hf_json",
        inputs={"malformed_json": "{\"model\":{\"type\":\"BPE\",\"vocab\":["},
        options={},
        outputs=None,
        comparators={},
        tolerance=TOL_EXACT_COPY,
        expected_status="error",
        error_category="InvalidFormat",
        generator=GENERATOR,
        recipe="load_hf_tokenizer_json rejects truncated/malformed JSON with InvalidFormat.",
        notes=f"Adversarial HF tokenizer.json parser check (torch {torch.__version__}).",
        generated_on=GENERATED_ON_P6,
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

    ext_ver = _load_external_versions()
    fixtures = [
        fixture_tokenizer_bpe_utf8_and_specials(ext_ver),
        fixture_tokenizer_unigram_viterbi_dp(ext_ver),
        fixture_tokenizer_hf_json_and_gguf_vocab(ext_ver),
        fixture_llm_rope_interleaved_vs_neox(ext_ver),
        fixture_llm_gqa_kv_cache_prefill_step_parity(ext_ver),
        fixture_llm_untied_head_and_rmsnorm(ext_ver),
        fixture_llm_gguf_q8_0_and_q4_0_model_parity(ext_ver),
        fixture_llm_lora_adapter_forward_backward_merge(ext_ver),
        fixture_llm_error_token_out_of_vocab(ext_ver),
        fixture_tokenizer_error_malformed_hf_json(ext_ver),
    ]
    n = write_additive(fixtures, fixtures_dir=args.fixtures_dir)
    print(f"TOTAL {n} Wave P6 LLM/tokenizer v2 fixtures written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
