#!/usr/bin/env python3
"""Pure-numpy CPU numerical oracle for `Qwen4DSpine2DraftModel`.

Implements the exact forward math from `sglang_dspine/models/qwen4_dspine2.py`,
`kernels.py`, and `tail_and_commit.py` with zero PyTorch/CUDA/Triton dependencies:
  - Entry & 5-layer target context conditioning (`aux_fusion`, `mtp_slot0`,
    `slot_init`, `context_proj`, `layer_fusion_weights`, `ctx_inject_*`).
  - 5-layer backbone:
    * `DFlashConv2` dynamic grouped causal depthwise conv (group size 16, k=2)
    * Target QSA KV reader (`N_QH`, `N_KVH`, interleaved `[q, gate]` per head,
      zero-centered `1+q_norm`, `1+k_norm`, `1+q_scale`, partial NeoX split-half
      RoPE, prefix + causal 7x7 block attn with learned `sink_logits`, `o_adapt`,
      and `stats = [p_sink, 2*sigmoid(0.2*lse_kv) - 1]`)
    * CLSM GDN reader (`none` / `readonly` / `inblock_wy`: Conv4 + SiLU + L2-norm
      Q/K, `K_LAST` SSM state read, exact 7x7 nilpotent WY solve `(I-L)(I+L^2)(I+L^4)`,
      standard RMSNorm * `sigmoid(z)`, CLSM dynamic gate)
    * Dense SwiGLU MLP
    * QSP-Bridge hops (`L0->L1 .. L3->L4`): core + top-k cluster dynamic readout,
      joint softmax at `beta = 0.5 + 11.5 * sigmoid(raw_inv_temp[hop])`, 8-head
      causal ALiBi spine, recurrent state `u`, RMS-scaled writeback, and `q_steer`
      (`1.0x` to QSA Q & GDN Q, `0.5x` to QSA K/V, `0.0x` to GDN Z/KV/AB)
  - Pass-1 LM-head top-`K_cand` shortlist
  - 7-step `CausalTailCorrector` (tail innovation, SwiGLU over `[hn, en, wn]`,
    16-head causal ALiBi prefix attn, candidate rescoring + greedy rollout)

Subtle math details faithfully replicated from Triton kernels:
  1. ALiBi slopes (both QSP 8-head and Tail 16-head):
       `slope[i] = -0.25 * (2.0 ** (i / max(1, n_heads - 1)))`
  2. QSA RoPE: partial rotary on first `qsa_rotary_dim` (64 of 256) dims using
     NeoX split-half pairs (`x[:32]`, `x[32:64]`), dims `[64:256]` pass through.
  3. QSA `q_norm`, `k_norm`, and `q_scale` are Gemma-style zero-centered (`1 + w`).
  4. QSA `tanh_lse` stat exported to CLSM gate in `_qsa_combine_blk7_sink_gate_kernel`:
       `2.0 * sigmoid(0.2 * lse_kv) - 1.0`  (== `tanh(0.1 * lse_kv)`).
  5. GDN Q/K use L2 norm `x * rsqrt(sum(x^2) + 1e-6)` (no `/D`), V has no norm,
     GDN output RMSNorm is standard (`w`, NOT `1+w`), GDN gate is `sigmoid(z)`.
  6. `q_steer` scaling: `qsa_q` & `gdn_q` add `+1.0 * q_steer`, `qsa_kv` adds
     `+0.5 * q_steer`, `gdn_z` / `gdn_kvzab` add `0.0 * q_steer`.
  7. `anc_rms = sqrt(max(mean(e_a^2), 1e-6))`; QSP writeback `rms = sqrt(max(mean(h^2), 1e-30))`.
  8. `bridge.rec_gate_biases` is indexed by `max(0, hop - 1)` and applied when `hop >= 1`.
  9. `DFlashConv2` reuses `kernel_projection(hn)` from prep inside finish.
 10. Optional `--bf16-rounding` simulates BF16 truncation/rounding boundaries to
     mirror GPU kernel precision closely.

Usage:
  C:\\Python314\\python.exe test_dspine2_oracle.py --self-test
  C:\\Python314\\python.exe test_dspine2_oracle.py --hf-dir <dir> --target-npz <vocab.npz> --dump <out.npz>
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Reuse safetensors/GGUF/quant helpers from sibling convert_dspine2_to_gguf.py
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import convert_dspine2_to_gguf as conv  # noqa: E402


# ---------------------------------------------------------------------------
# Basic numerical primitives
# ---------------------------------------------------------------------------

def _bf16_round(x: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return np.asarray(x, dtype=np.float32)
    return conv.bf16_to_f32(conv.f32_to_bf16_u16(x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(np.asarray(x, dtype=np.float32), -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def silu(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    return x_f * sigmoid(x_f)


def softplus(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    return np.where(x_f > 20.0, x_f, np.log1p(np.exp(np.clip(x_f, -88.0, 20.0))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    m = np.max(x_f, axis=axis, keepdims=True)
    e = np.exp(np.clip(x_f - m, -88.0, 0.0))
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-30)


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    m = np.max(x_f, axis=axis, keepdims=True)
    safe_m = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(x_f - safe_m), axis=axis, keepdims=True)
    out = np.where(s > 0.0, safe_m + np.log(np.maximum(s, 1e-30)), -1e30)
    return out if keepdims else np.squeeze(out, axis=axis)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, bf16: bool = False) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    w_f = np.asarray(w, dtype=np.float32)
    ms = np.mean(x_f * x_f, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(ms + eps)
    return _bf16_round(x_f * inv * w_f, bf16)


def l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    ss = np.sum(x_f * x_f, axis=-1, keepdims=True)
    return x_f / np.sqrt(ss + eps)


def linear(x: np.ndarray, w: np.ndarray, bias: np.ndarray | None = None, bf16: bool = False) -> np.ndarray:
    out = np.matmul(np.asarray(x, dtype=np.float32), np.asarray(w, dtype=np.float32).T)
    if bias is not None:
        out = out + np.asarray(bias, dtype=np.float32)
    return _bf16_round(out, bf16)


def make_alibi_bias(num_heads: int, block_len: int) -> np.ndarray:
    """Exact DSpine2 ALiBi bias `[num_heads, block_len, block_len]` (causal mask applied separately)."""
    slopes = np.array(
        [-0.25 * (2.0 ** (i / max(1, num_heads - 1))) for i in range(num_heads)],
        dtype=np.float32,
    )
    i = np.arange(block_len, dtype=np.float32)[:, None]
    j = np.arange(block_len, dtype=np.float32)[None, :]
    dist = np.maximum(0.0, i - j)
    return slopes[:, None, None] * dist[None, :, :]


def apply_partial_neox_rope(
    x: np.ndarray,      # [..., B, D]
    pos: np.ndarray,    # [..., B]
    rotary_dim: int,
    rope_theta: float,
    bf16: bool = False,
) -> np.ndarray:
    """Partial NeoX split-half RoPE on first `rotary_dim` dims."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(rotary_dim))
    )
    ang = pos[..., None].astype(np.float32) * inv_freq
    cos_v = np.cos(ang)
    sin_v = np.sin(ang)
    x1 = x[..., :half]
    x2 = x[..., half:rotary_dim]
    r1 = _bf16_round(x1 * cos_v - x2 * sin_v, bf16)
    r2 = _bf16_round(x2 * cos_v + x1 * sin_v, bf16)
    return np.concatenate([r1, r2, x[..., rotary_dim:]], axis=-1)


# ---------------------------------------------------------------------------
# Weight loading from HF safetensors or Valinor GGUF
# ---------------------------------------------------------------------------

def load_weights_from_hf(hf_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    hf_cfg = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    cfg = conv.parse_dspine2_config(hf_cfg)
    wfiles = conv.find_weights_files(hf_dir, "")
    raw: dict[str, np.ndarray] = {}
    for wf in wfiles:
        with conv.SafetensorsFile(wf) as sf:
            for k in sf.keys:
                st_dt, arr = sf.get_array(k)
                mapped = conv.map_hf_key(k)
                if mapped is None:
                    continue
                gname, _policy = mapped
                if st_dt in ("I32", "I64"):
                    raw[gname] = arr.astype(np.int32)
                elif st_dt == "BOOL":
                    raw[gname] = (arr.astype(np.uint8) != 0).astype(np.int8)
                else:
                    raw[gname] = conv.to_f32(st_dt, arr)
    return cfg, raw


def load_weights_from_gguf(gguf_path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    reader = conv.GGUFReader(str(gguf_path), "r")

    def gv(k: str, default: Any = None) -> Any:
        f = reader.fields.get(k)
        if f is None:
            return default
        return conv.gguf_reader_copy_value(f)[0]

    p = "dspine2"
    cfg: dict[str, Any] = {
        "hidden_size": int(gv(f"{p}.embedding_length")),
        "vocab_size": int(gv(f"{p}.vocab_size")),
        "max_position_embeddings": int(gv(f"{p}.context_length")),
        "num_hidden_layers": int(gv(f"{p}.block_count")),
        "dense_intermediate_size": int(gv(f"{p}.feed_forward_length")),
        "num_proposals": int(gv(f"{p}.num_proposals")),
        "block_size": int(gv(f"{p}.block_size")),
        "rms_norm_eps": float(gv(f"{p}.attention.layer_norm_rms_eps")),
        "rope_theta": float(gv(f"{p}.rope.freq_base")),
        "target_layer_ids": [int(x) for x in gv(f"{p}.target_layers")],
        "qsa_target_layers": [int(x) for x in gv(f"{p}.qsa_target_layers")],
        "qsa_head_dim": int(gv(f"{p}.attention.key_length")),
        "qsa_rotary_dim": int(gv(f"{p}.qsa_rotary_dim")),
        "qsa_num_heads": int(gv(f"{p}.attention.head_count")),
        "qsa_num_kv_heads": int(gv(f"{p}.attention.head_count_kv")),
        "conv_kernel_size": int(gv(f"{p}.conv_kernel_size")),
        "conv_group_size": int(gv(f"{p}.conv_group_size")),
        "enable_clsm_gdn": bool(gv(f"{p}.enable_clsm_gdn")),
        "gdn_layer_map": [int(x) for x in gv(f"{p}.gdn_layer_map")],
        "gdn_modes": [str(x) for x in gv(f"{p}.gdn_modes")],
        "gdn_num_k_heads": int(gv(f"{p}.gdn_num_k_heads")),
        "gdn_num_v_heads": int(gv(f"{p}.gdn_num_v_heads")),
        "gdn_head_dim": int(gv(f"{p}.gdn_head_dim")),
        "enable_qsp_bridge": bool(gv(f"{p}.enable_qsp_bridge")),
        "qsp_core_k": int(gv(f"{p}.qsp.core_k")),
        "qsp_num_clusters": int(gv(f"{p}.qsp.num_clusters")),
        "qsp_cluster_cap": int(gv(f"{p}.qsp.cluster_cap")),
        "qsp_top_clusters": int(gv(f"{p}.qsp.top_clusters")),
        "qsp_translator_rank": int(gv(f"{p}.qsp.translator_rank")),
        "qsp_spine_dim": int(gv(f"{p}.qsp.spine_dim")),
        "qsp_num_heads": int(gv(f"{p}.qsp.num_heads")),
        "qsp_enable_dynamic_clusters": bool(gv(f"{p}.qsp.enable_dynamic_clusters")),
        "qsp_enable_query_steer": bool(gv(f"{p}.qsp.enable_query_steer")),
        "qsp_enable_tail_innovation": bool(gv(f"{p}.qsp.enable_tail_innovation")),
        "tail_intermediate_size": int(gv(f"{p}.tail.intermediate_size")),
        "tail_num_heads": int(gv(f"{p}.tail.num_heads")),
        "k_sel": int(gv(f"{p}.k_sel")),
        "w_loc": int(gv(f"{p}.w_loc")),
        "pass1_topk_cand": int(gv(f"{p}.pass1_topk_cand")),
        "mask_token_id": int(gv("tokenizer.ggml.mask_token_id", 248077)),
    }

    w: dict[str, np.ndarray] = {}
    for t in reader.tensors:
        np_shape = tuple(int(x) for x in reversed(t.shape))
        dt = conv.GGMLQuantizationType(t.tensor_type)
        if dt == conv.GGMLQuantizationType.F32:
            w[t.name] = np.frombuffer(t.data.tobytes(), dtype="<f4").copy().reshape(np_shape)
        elif dt == conv.GGMLQuantizationType.F16:
            w[t.name] = np.frombuffer(t.data.tobytes(), dtype="<f2").astype(np.float32).reshape(np_shape)
        elif dt == conv.GGMLQuantizationType.BF16:
            u16 = np.frombuffer(t.data.tobytes(), dtype="<u2").copy().reshape(np_shape)
            w[t.name] = conv.bf16_to_f32(u16)
        elif dt == conv.GGMLQuantizationType.Q8_0:
            w[t.name] = conv.dequantize_q8_0(t.data, np_shape)
        elif dt == conv.GGMLQuantizationType.I32:
            w[t.name] = np.frombuffer(t.data.tobytes(), dtype="<i4").copy().reshape(np_shape)
        elif dt == conv.GGMLQuantizationType.I8:
            w[t.name] = np.frombuffer(t.data.tobytes(), dtype=np.int8).copy().reshape(np_shape)
        else:
            raise ValueError(f"Unsupported GGUF tensor dtype {dt.name} for {t.name}")
    conv._close_gguf_reader(reader)
    del reader
    return cfg, w


# ---------------------------------------------------------------------------
# Sub-block reference functions
# ---------------------------------------------------------------------------

def dflash_conv2_prep(
    hn: np.ndarray,           # [C, B, H]
    base_kernel: np.ndarray,  # [2, 2, H]
    proj_w: np.ndarray,       # [4 * n_groups, H]
    group_size: int,
    bf16: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(hn_conv [C, B, H], c [C, B, 4*n_groups])`."""
    C, B, H = hn.shape
    n_groups = H // group_size
    c = linear(hn, proj_w, bf16=bf16)  # [C, B, 4*n_groups]
    d0 = np.repeat(c[..., :n_groups], group_size, axis=-1)
    d1 = np.repeat(c[..., n_groups : 2 * n_groups], group_size, axis=-1)
    b0 = base_kernel[0, 0]
    b1 = base_kernel[0, 1]
    out = (b0 + d0) * hn
    if B > 1:
        out[:, 1:, :] = out[:, 1:, :] + (b1 + d1[:, 1:, :]) * hn[:, :-1, :]
    return _bf16_round(out, bf16), c


def dflash_conv2_finish(
    sub: np.ndarray,          # [C, B, H]
    c: np.ndarray,            # [C, B, 4*n_groups] (reused from prep!)
    base_kernel: np.ndarray,  # [2, 2, H]
    residual: np.ndarray,     # [C, B, H]
    group_size: int,
    bf16: bool = False,
) -> np.ndarray:
    C, B, H = sub.shape
    n_groups = H // group_size
    d0 = np.repeat(c[..., 2 * n_groups : 3 * n_groups], group_size, axis=-1)
    d1 = np.repeat(c[..., 3 * n_groups : 4 * n_groups], group_size, axis=-1)
    b0 = base_kernel[1, 0]
    b1 = base_kernel[1, 1]
    delta = (b0 + d0) * sub
    if B > 1:
        delta[:, 1:, :] = delta[:, 1:, :] + (b1 + d1[:, 1:, :]) * sub[:, :-1, :]
    delta = _bf16_round(delta, bf16)
    return _bf16_round(residual + delta, bf16)


def gdn_conv4_prep(
    q_draft: np.ndarray,      # [C, B, N_HK*HD]
    k_draft: np.ndarray | None,
    v_draft: np.ndarray | None,
    qkv_bnd: np.ndarray,      # [C, 3, (N_HK or 2*N_HK+N_HV)*HD]
    bnd_valid: np.ndarray,    # [C, 3] bool
    conv_q_w: np.ndarray,     # [N_HK*HD, 4]
    conv_kv_w: np.ndarray | None,
    n_hk: int,
    n_hv: int,
    hd: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Causal Conv4 + SiLU + L2-norm (Q/K) or SiLU (V); repeats K/Q heads from N_HK -> N_HV."""
    C, B, _ = q_draft.shape
    k_dim = n_hk * hd
    rep = n_hv // n_hk

    def _run_conv4(draft: np.ndarray, bnd: np.ndarray, cw: np.ndarray, do_l2: bool) -> np.ndarray:
        mask = bnd_valid[:, :, None].astype(np.float32)
        seq = np.concatenate([bnd * mask, draft], axis=1)  # [C, 3+B, D]
        out = (
            cw[:, 3] * seq[:, 3 : 3 + B, :]
            + cw[:, 2] * seq[:, 2 : 2 + B, :]
            + cw[:, 1] * seq[:, 1 : 1 + B, :]
            + cw[:, 0] * seq[:, 0 : B, :]
        )
        out = silu(out)
        if do_l2:
            out = out.reshape(C, B, -1, hd)
            out = l2norm(out, eps=1e-6).reshape(C, B, -1)
        return out

    q_c = _run_conv4(q_draft, qkv_bnd[:, :, :k_dim], conv_q_w, do_l2=True)
    q_hv = np.repeat(q_c.reshape(C, B, n_hk, hd), rep, axis=2).transpose(0, 2, 1, 3)  # [C, N_HV, B, HD]

    if k_draft is None or v_draft is None or conv_kv_w is None:
        return q_hv, None, None

    k_c = _run_conv4(k_draft, qkv_bnd[:, :, k_dim : 2 * k_dim], conv_kv_w[:k_dim], do_l2=True)
    v_c = _run_conv4(v_draft, qkv_bnd[:, :, 2 * k_dim :], conv_kv_w[k_dim:], do_l2=False)
    k_hv = np.repeat(k_c.reshape(C, B, n_hk, hd), rep, axis=2).transpose(0, 2, 1, 3)
    v_hv = v_c.reshape(C, B, n_hv, hd).transpose(0, 2, 1, 3)
    return q_hv, k_hv, v_hv


def gdn_wy_solve_block(
    q: np.ndarray,       # [B, HD]
    k: np.ndarray,       # [B, HD]
    v: np.ndarray,       # [B, HD]
    g: np.ndarray,       # [B]
    beta: np.ndarray,    # [B]
    s_kv: np.ndarray,    # [HD, HD] (key x value)
    scale: float,
) -> np.ndarray:
    """Exact 7x7 nilpotent WY solve matching `_gdn_state_wy7_gated_norm_kernel`."""
    B = q.shape[0]
    r_q = q @ s_kv  # [B, HD]
    r_k = k @ s_kv  # [B, HD]

    cg = np.cumsum(g, axis=0)
    diff_g = cg[:, None] - cg[None, :]
    strict_tril = np.tril(np.ones((B, B), dtype=bool), k=-1)
    pd = np.where(strict_tril, np.exp(np.clip(diff_g, -88.0, 88.0)), 0.0).astype(np.float32)
    eye = np.eye(B, dtype=np.float32)

    kkT = k @ k.T
    qkT = (q * scale) @ k.T
    L = (kkT * beta[:, None]) * pd
    # Exact inverse of (I + L) for strictly lower triangular L with B <= 8
    # (I - L)(I + L^2)(I + L^4) = I - L + L^2 - L^3 + L^4 - L^5 + L^6 - L^7
    L2 = L @ L
    L4 = L2 @ L2
    inv_ut = (eye - L) @ (eye + L2) @ (eye + L4)

    exp_cg = np.exp(np.clip(cg, -88.0, 88.0))
    rhs = (v - r_k * exp_cg[:, None]) * beta[:, None]
    delta = inv_ut @ rhs
    qk_mat = qkT * (pd + eye)
    return (r_q * scale) * exp_cg[:, None] + qk_mat @ delta


def gdn_sequential_deltanet_block(
    q: np.ndarray,       # [B, HD]
    k: np.ndarray,       # [B, HD]
    v: np.ndarray,       # [B, HD]
    g: np.ndarray,       # [B]
    beta: np.ndarray,    # [B]
    s_kv: np.ndarray,    # [HD, HD]
    scale: float,
) -> np.ndarray:
    """Sequential DeltaNet recurrence (used in self-test to prove WY equivalence)."""
    B, HD = q.shape
    S = np.array(s_kv, dtype=np.float32, copy=True)
    out = np.zeros((B, HD), dtype=np.float32)
    for t in range(B):
        S = S * np.exp(float(g[t]))
        pred = k[t] @ S
        delta = float(beta[t]) * (v[t] - pred)
        S = S + np.outer(k[t], delta)
        out[t] = (q[t] * scale) @ S
    return out


# ---------------------------------------------------------------------------
# Full Qwen4DSpine2DraftModel forward oracle
# ---------------------------------------------------------------------------

def forward_dspine2_oracle(
    cfg: dict[str, Any],
    w: dict[str, np.ndarray],
    *,
    anc_tok: np.ndarray,                # [C] int32/int64
    anc_pos: np.ndarray,                # [C] int64
    valid_prev: np.ndarray,             # [C] bool
    h_prev: np.ndarray,                 # [C, H] float32
    aux_prev: np.ndarray,               # [C, 5, H] float32
    embed_w: np.ndarray,                # [V, H] float32
    lm_head_w: np.ndarray,              # [V, H] float32
    qsa_k_pools: dict[int, np.ndarray], # lid -> [slots, N_KVH, QSA_HD] float32
    qsa_v_pools: dict[int, np.ndarray], # lid -> [slots, N_KVH, QSA_HD] float32
    qsa_sel_slots: dict[int, np.ndarray],  # lid -> [C, K_sel] int32
    qsa_sel_cnts: dict[int, np.ndarray],   # lid -> [C] int32
    gdn_ssm_pools: dict[int, np.ndarray],  # lid -> [slots, N_HV, GDN_HD, GDN_HD] float32
    gdn_mamba_slots: np.ndarray | None,    # [C] int32 (None = direct batch slot = c)
    gdn_bnd_x: dict[int, np.ndarray],      # lid -> [C, 3, H] float32
    gdn_bnd_valid: np.ndarray,             # [C, 3] bool
    gdn_k_last: bool = True,
    pass1_topk_override: int | None = None,
    bf16_rounding: bool = False,
) -> dict[str, Any]:
    """Run exact DSpine2 draft step and return final outputs + intermediate activation dump."""
    C = int(anc_tok.shape[0])
    B = int(cfg["num_proposals"])
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    eps = float(cfg["rms_norm_eps"])
    n_layers = int(cfg["num_hidden_layers"])
    n_qh = int(cfg["qsa_num_heads"])
    n_kvh = int(cfg["qsa_num_kv_heads"])
    qsa_hd = int(cfg["qsa_head_dim"])
    qsa_rot = int(cfg["qsa_rotary_dim"])
    rope_theta = float(cfg["rope_theta"])
    g_per_kv = n_qh // n_kvh
    group_size = int(cfg["conv_group_size"])
    n_hk = int(cfg["gdn_num_k_heads"])
    n_hv = int(cfg["gdn_num_v_heads"])
    gdn_hd = int(cfg["gdn_head_dim"])
    k_dim_gdn = n_hk * gdn_hd
    v_dim_gdn = n_hv * gdn_hd
    gdn_scale = gdn_hd ** -0.5
    qsa_scale = qsa_hd ** -0.5
    bf = bf16_rounding

    dump: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. Entry & 5-Layer Target Context Conditioning
    # ------------------------------------------------------------------
    raw_e_a = _bf16_round(embed_w[anc_tok], bf)  # [C, H]
    anc_rms = np.sqrt(np.maximum(np.mean(raw_e_a * raw_e_a, axis=-1), 1e-6))  # [C]
    vp = valid_prev.astype(bool)
    vp_f = vp[:, None].astype(np.float32)

    aux_normed = []
    for t in range(5):
        at = rmsnorm(aux_prev[:, t, :], w[f"aux_fusion.norms.{t}.weight"], eps, bf)
        at = at * vp_f
        aux_normed.append(at)
    aux_cat = np.concatenate(aux_normed, axis=-1)  # [C, 5*H]
    aux_lat = _bf16_round(silu(linear(aux_cat, w["aux_fusion.down.weight"], bf16=bf)), bf)
    h_fused = _bf16_round(h_prev + linear(aux_lat, w["aux_fusion.up.weight"], bf16=bf), bf)

    ea_mtp = rmsnorm(raw_e_a, w["mtp_slot0.enorm.weight"], eps, bf)
    hf_mtp = rmsnorm(h_fused, w["mtp_slot0.hnorm.weight"], eps, bf) * vp_f
    mtp_cat = np.concatenate([ea_mtp, hf_mtp], axis=-1)
    mtp_eh_gated = w["mtp_slot0.eh_proj.weight"] * w["mtp_slot0.gate"][:, None]
    mtp_delta = linear(mtp_cat, mtp_eh_gated, bf16=bf)

    ea_si = rmsnorm(raw_e_a, w["slot_init.enorm.weight"], eps, bf)
    hf_si = rmsnorm(h_fused, w["slot_init.hnorm.weight"], eps, bf) * vp_f
    si_cat = np.concatenate([ea_si, hf_si], axis=-1)
    si_lat = _bf16_round(silu(linear(si_cat, w["slot_init.down.weight"], bf16=bf)), bf)
    n_snd = B - 1
    ctx_slot_rank = si_lat.shape[-1] // n_snd
    si_lat_3 = si_lat.reshape(C, n_snd, ctx_slot_rank)
    si_up = w["slot_init.up.weight"]  # [n_snd, ctx_slot_rank, H]
    tail_delta = np.einsum("csr,srh->csh", si_lat_3, si_up)

    # 5-layer context deltas
    taps6 = np.concatenate(
        [aux_prev * vp_f[:, None, :], (h_prev * vp_f)[:, None, :]],
        axis=1,
    )  # [C, 6, H]
    base_ctx = linear(taps6.reshape(C, 6 * H), w["context_proj.weight"], bf16=bf)  # [C, H]
    probs_5x6 = softmax(w["layer_fusion_weights"], axis=-1)  # [n_layers, 6]
    res_ctx_5 = np.einsum("cth,lt->lch", taps6, probs_5x6)  # [n_layers, C, H]
    raw_ctx_5 = base_ctx[None, :, :] + res_ctx_5
    ctx5_n = rmsnorm(raw_ctx_5, w["context_norm.weight"], eps, bf)  # [n_layers, C, H]
    all_ctx_deltas = np.zeros((n_layers, C, H), dtype=np.float32)
    for li in range(n_layers):
        w_ci = w[f"blk.{li}.ctx_inject_proj.weight"] * w[f"blk.{li}.ctx_inject_gate"][:, None]
        all_ctx_deltas[li] = linear(ctx5_n[li], w_ci, bf16=bf)

    # Assemble slot 0..B-1 initial hidden state + ctx0
    h = np.zeros((C, B, H), dtype=np.float32)
    h[:, 0, :] = np.where(vp_f > 0.5, _bf16_round(raw_e_a + mtp_delta, bf), raw_e_a)
    si_embed = w["slot_init.slot_embed.weight"]  # [B-1, H]
    for s in range(1, B):
        val = np.where(
            vp_f > 0.5,
            anc_rms[:, None] * (si_embed[s - 1] + tail_delta[:, s - 1, :]),
            anc_rms[:, None] * si_embed[s - 1],
        )
        h[:, s, :] = _bf16_round(val, bf)
    h = _bf16_round(h + all_ctx_deltas[0][:, None, :] * vp_f[:, None, :], bf)
    hn = rmsnorm(h, w["blk.0.attn_norm.weight"], eps, bf)

    dump["h_entry"] = h.copy()
    dump["hn_entry"] = hn.copy()
    dump["all_ctx_deltas"] = all_ctx_deltas.copy()

    # ------------------------------------------------------------------
    # 2. Five-Layer Backbone (`QSA` + `CLSM GDN` + `DenseSwiGLU` + `QSP-Bridge`)
    # ------------------------------------------------------------------
    qsp_enabled = bool(cfg["enable_qsp_bridge"])
    qsp_nh = int(cfg["qsp_num_heads"])
    qsp_spine_dim = int(cfg["qsp_spine_dim"])
    qsp_hd = qsp_spine_dim // qsp_nh
    qsp_alibi = make_alibi_bias(qsp_nh, B)

    # Pre-project GDN boundary inputs per (target_lid, mode)
    gdn_bnd_cache: dict[tuple[int, str], np.ndarray] = {}
    if cfg["enable_clsm_gdn"]:
        for li in range(n_layers):
            glid = int(cfg["gdn_layer_map"][li])
            gmode = str(cfg["gdn_modes"][li])
            if glid < 0 or gmode not in ("readonly", "inblock_wy"):
                continue
            key_b = (glid, gmode)
            if key_b not in gdn_bnd_cache:
                bx = gdn_bnd_x[glid]
                if gmode == "readonly":
                    gdn_bnd_cache[key_b] = linear(bx, w[f"blk.{li}.gdn_q.weight"], bf16=bf)
                else:
                    w_qkv_b = np.concatenate([w[f"blk.{li}.gdn_q.weight"], w[f"blk.{li}.gdn_kv.weight"]], axis=0)
                    gdn_bnd_cache[key_b] = linear(bx, w_qkv_b, bf16=bf)

    q_steer: np.ndarray | None = None
    u_spine: np.ndarray | None = None
    e_in_last: np.ndarray | None = None
    core_ids = w["qsp.core_ids"].astype(np.int64) if qsp_enabled else None
    cluster_token_ids = w["qsp.cluster_token_ids"].astype(np.int64) if qsp_enabled else None
    cluster_is_novel = (w["qsp.cluster_is_novel"].astype(np.int8) != 0) if qsp_enabled else None
    lm_core_w = lm_head_w[core_ids] if qsp_enabled else None
    emb_core_w = embed_w[core_ids] if qsp_enabled else None

    for li in range(n_layers):
        lp = f"blk.{li}"
        res_attn = h.copy()
        hn_conv, ak = dflash_conv2_prep(hn, w[f"{lp}.attn_conv_base"], w[f"{lp}.attn_conv_proj"], group_size, bf)

        # Apply q_steer scaling: Q gets 1.0x, KV gets 0.5x, GDN Z/KV/AB get 0.0x
        if q_steer is None:
            h_q_in = hn_conv
            h_kv_in = hn_conv
        else:
            h_q_in = _bf16_round(hn_conv + q_steer, bf)
            h_kv_in = _bf16_round(hn_conv + 0.5 * q_steer, bf)

        # --- 2A. Target QSA Reader ---
        q_raw = linear(h_q_in, w[f"{lp}.attn_q.weight"], bf16=bf).reshape(C, B, n_qh, 2 * qsa_hd)
        q_pre = q_raw[..., :qsa_hd]
        q_gate = q_raw[..., qsa_hd:]
        k_pre = linear(h_kv_in, w[f"{lp}.attn_k.weight"], bf16=bf).reshape(C, B, n_kvh, qsa_hd)
        v_blk = linear(h_kv_in, w[f"{lp}.attn_v.weight"], bf16=bf).reshape(C, B, n_kvh, qsa_hd)

        q_norm_1p = 1.0 + w[f"{lp}.attn_q_norm.weight"]
        k_norm_1p = 1.0 + w[f"{lp}.attn_k_norm.weight"]
        q_scale_1p = (1.0 + w[f"{lp}.attn_q_scale"]).reshape(n_qh, qsa_hd)
        sink_logits = w[f"{lp}.attn_sink_logits"]

        pos = anc_pos[:, None] + np.arange(B, dtype=np.int64)[None, :]  # [C, B]
        pos_q = np.broadcast_to(pos[:, None, :], (C, n_qh, B))
        pos_kv = np.broadcast_to(pos[:, None, :], (C, n_kvh, B))

        qn = rmsnorm(q_pre, q_norm_1p, eps, bf).transpose(0, 2, 1, 3)  # [C, N_QH, B, HD]
        qr = apply_partial_neox_rope(qn, pos_q, qsa_rot, rope_theta, bf)
        q_fin = _bf16_round(qr * q_scale_1p[None, :, None, :], bf)

        kn = rmsnorm(k_pre, k_norm_1p, eps, bf).transpose(0, 2, 1, 3)  # [C, N_KVH, B, HD]
        k_blk = apply_partial_neox_rope(kn, pos_kv, qsa_rot, rope_theta, bf)
        v_blk_h = v_blk.transpose(0, 2, 1, 3)  # [C, N_KVH, B, HD]

        qsa_lid = int(cfg["qsa_target_layers"][li])
        k_pool = qsa_k_pools[qsa_lid]
        v_pool = qsa_v_pools[qsa_lid]
        sel_slots = qsa_sel_slots[qsa_lid]
        sel_cnts = qsa_sel_cnts[qsa_lid]

        ao_heads = np.zeros((C, B, n_qh, qsa_hd), dtype=np.float32)
        qsa_stats = np.zeros((C, B, 2 * n_qh), dtype=np.float32)
        for ci in range(C):
            cnt = int(sel_cnts[ci])
            slots = sel_slots[ci, :cnt]
            valid_s = slots >= 0
            slots_ok = slots[valid_s]
            has_pre = slots_ok.size > 0
            if has_pre:
                kp = k_pool[slots_ok]  # [M_pre, N_KVH, HD]
                vp_kv = v_pool[slots_ok]
            for qh in range(n_qh):
                kvh = qh // g_per_kv
                s_sink = float(sink_logits[qh])
                for s in range(B):
                    qs = q_fin[ci, qh, s]  # [HD]
                    # Causal in-block keys/values 0..s
                    kb_s = k_blk[ci, kvh, : s + 1]  # [s+1, HD]
                    vb_s = v_blk_h[ci, kvh, : s + 1]
                    sc_blk = (kb_s @ qs) * qsa_scale
                    if has_pre:
                        kp_h = kp[:, kvh, :]
                        vp_h = vp_kv[:, kvh, :]
                        sc_pre = (kp_h @ qs) * qsa_scale
                        sc_all = np.concatenate([sc_pre, sc_blk], axis=0)
                        v_all = np.concatenate([vp_h, vb_s], axis=0)
                    else:
                        sc_all = sc_blk
                        v_all = vb_s
                    lse_kv = float(logsumexp(sc_all))
                    p_sink = float(sigmoid(np.float32(s_sink - lse_kv)))
                    lse_all = float(np.logaddexp(lse_kv, s_sink))
                    wt = np.exp(sc_all - lse_all)
                    ctx_v = wt @ v_all
                    ao_heads[ci, s, qh] = ctx_v * sigmoid(q_gate[ci, s, qh])
                    qsa_stats[ci, s, qh] = p_sink
                    # EXACT match to _qsa_combine_blk7_sink_gate_kernel line 1016-1017:
                    # x2 = 0.2 * lse_kv; tanh_lse = 2.0 * sigmoid(x2) - 1.0  (== tanh(0.1 * lse_kv))
                    qsa_stats[ci, s, n_qh + qh] = float(2.0 * sigmoid(np.float32(0.2 * lse_kv)) - 1.0)

        ao_heads = _bf16_round(ao_heads, bf)
        ao = linear(ao_heads.reshape(C, B, n_qh * qsa_hd), w[f"{lp}.attn_output.weight"], bf16=bf)

        # --- 2B. CLSM GDN Reader (`readonly` on L2, `inblock_wy` on L3/L4) ---
        glid = int(cfg["gdn_layer_map"][li]) if cfg["enable_clsm_gdn"] else -1
        gmode = str(cfg["gdn_modes"][li]) if cfg["enable_clsm_gdn"] else "none"
        has_gdn = glid >= 0 and gmode in ("readonly", "inblock_wy")

        if not has_gdn:
            o_ad = _bf16_round(silu(linear(ao, w[f"{lp}.attn_o_adapt_down.weight"], bf16=bf)), bf)
            ao = _bf16_round(ao + linear(o_ad, w[f"{lp}.attn_o_adapt_up.weight"], bf16=bf), bf)
        else:
            qkv_bnd = gdn_bnd_cache[(glid, gmode)]
            ssm_pool = gdn_ssm_pools[glid]
            q_d = linear(h_q_in, w[f"{lp}.gdn_q.weight"], bf16=bf)
            z_d = linear(hn_conv, w[f"{lp}.gdn_z.weight"], bf16=bf).reshape(C, B, n_hv, gdn_hd)
            if gmode == "readonly":
                q_hv, _k_hv, _v_hv = gdn_conv4_prep(
                    q_d, None, None, qkv_bnd, gdn_bnd_valid,
                    w[f"{lp}.gdn_conv_q"], None, n_hk, n_hv, gdn_hd,
                )
                o_gdn = np.zeros((C, n_hv, B, gdn_hd), dtype=np.float32)
                for ci in range(C):
                    raw_slot = ci if gdn_mamba_slots is None else int(gdn_mamba_slots[ci])
                    if not vp[ci] or raw_slot < 0:
                        continue
                    for hv in range(n_hv):
                        st = ssm_pool[raw_slot, hv]
                        s_kv = st.T if gdn_k_last else st
                        o_gdn[ci, hv] = (q_hv[ci, hv] @ s_kv) * gdn_scale
            else:
                kv_d = linear(hn_conv, w[f"{lp}.gdn_kv.weight"], bf16=bf)
                k_d = kv_d[..., :k_dim_gdn]
                v_d = kv_d[..., k_dim_gdn:]
                a_d = linear(hn_conv, w[f"{lp}.gdn_a.weight"], bf16=bf)  # [C, B, N_HV]
                b_d = linear(hn_conv, w[f"{lp}.gdn_b.weight"], bf16=bf)  # [C, B, N_HV]
                q_hv, k_hv, v_hv = gdn_conv4_prep(
                    q_d, k_d, v_d, qkv_bnd, gdn_bnd_valid,
                    w[f"{lp}.gdn_conv_q"], w[f"{lp}.gdn_conv_kv"], n_hk, n_hv, gdn_hd,
                )
                exp_a = np.exp(w[f"{lp}.gdn_a_log"])  # [N_HV]
                dt_bias = w[f"{lp}.gdn_dt_bias"]      # [N_HV]
                o_gdn = np.zeros((C, n_hv, B, gdn_hd), dtype=np.float32)
                for ci in range(C):
                    raw_slot = ci if gdn_mamba_slots is None else int(gdn_mamba_slots[ci])
                    s_valid = bool(vp[ci]) and raw_slot >= 0
                    for hv in range(n_hv):
                        if s_valid:
                            st = ssm_pool[raw_slot, hv]
                            s_kv = st.T if gdn_k_last else st
                        else:
                            s_kv = np.zeros((gdn_hd, gdn_hd), dtype=np.float32)
                        g_seq = -exp_a[hv] * softplus(a_d[ci, :, hv] + dt_bias[hv])
                        bt_seq = sigmoid(b_d[ci, :, hv])
                        o_gdn[ci, hv] = gdn_wy_solve_block(
                            q_hv[ci, hv], k_hv[ci, hv], v_hv[ci, hv],
                            g_seq, bt_seq, s_kv, gdn_scale,
                        )
            dump[f"blk.{li}.gdn_o_pre_norm"] = o_gdn.copy()

            # Standard RMSNorm (NOT 1+w) * sigmoid(z)
            o_t = o_gdn.transpose(0, 2, 1, 3)  # [C, B, N_HV, HD]
            o_norm = rmsnorm(o_t, w[f"{lp}.gdn_norm.weight"], eps, bf16=False)
            o_gated = _bf16_round(o_norm * sigmoid(z_d), bf).reshape(C, B, v_dim_gdn)
            go = linear(o_gated, w[f"{lp}.gdn_out.weight"], bf16=bf)

            # o_adapt on QSA output before adding CLSM-gated GDN output
            o_ad = _bf16_round(silu(linear(ao, w[f"{lp}.attn_o_adapt_down.weight"], bf16=bf)), bf)
            ao = _bf16_round(ao + linear(o_ad, w[f"{lp}.attn_o_adapt_up.weight"], bf16=bf), bf)

            # CLSM dynamic gate
            s_lat = linear(qsa_stats, w[f"{lp}.clsm_gate_s_down.weight"], w[f"{lp}.clsm_gate_s_down.bias"])
            h_lat = linear(hn_conv, w[f"{lp}.clsm_gate_h_down.weight"], bf16=bf)
            lat_g = _bf16_round(silu(h_lat + s_lat), bf)
            dyn_g = linear(lat_g, w[f"{lp}.clsm_gate_up.weight"], bf16=bf)
            gate = w[f"{lp}.clsm_gate_base_scale"] + 0.5 * np.tanh(dyn_g)
            ao = _bf16_round(ao + _bf16_round(go * gate, bf), bf)

        # --- 2C. Attn-Conv Finish + Post-Attn Norm + MLP-Conv + DenseSwiGLU ---
        h = dflash_conv2_finish(ao, ak, w[f"{lp}.attn_conv_base"], res_attn, group_size, bf)
        hn = rmsnorm(h, w[f"{lp}.ffn_norm.weight"], eps, bf)
        res_mlp = h.copy()
        hn_m, mk = dflash_conv2_prep(hn, w[f"{lp}.ffn_conv_base"], w[f"{lp}.ffn_conv_proj"], group_size, bf)
        mg = linear(hn_m, w[f"{lp}.ffn_gate.weight"], bf16=bf)
        mu = linear(hn_m, w[f"{lp}.ffn_up.weight"], bf16=bf)
        m_act = _bf16_round(silu(mg) * mu, bf)
        mo = linear(m_act, w[f"{lp}.ffn_down.weight"], bf16=bf)

        is_last = li == (n_layers - 1)
        has_hop = qsp_enabled and (not is_last)
        h = dflash_conv2_finish(mo, mk, w[f"{lp}.ffn_conv_base"], res_mlp, group_size, bf)
        if not has_hop:
            if not is_last:
                h = _bf16_round(h + all_ctx_deltas[li + 1][:, None, :] * vp_f[:, None, :], bf)
                hn = rmsnorm(h, w[f"blk.{li + 1}.attn_norm.weight"], eps, bf)
            else:
                hn = rmsnorm(h, w["output_norm.weight"], eps, bf)

        dump[f"blk.{li}.h_out"] = h.copy()

        # --- 2D. Inter-Layer QSP-Bridge Hop ---
        if has_hop:
            hp = f"qsp.hop.{li}"
            hq_n = rmsnorm(h[:, : B - 1, :], w[f"{hp}.read_norm.weight"], eps, bf)  # [C, B-1, H]
            rg = linear(hq_n, w[f"{hp}.read_gate.weight"], bf16=bf)
            rd = linear(hq_n, w[f"{hp}.read_down.weight"], bf16=bf)
            v_act = _bf16_round(silu(rg) * rd, bf)
            res_sc = float(w["qsp.read_res_scales"][li])
            h_q = _bf16_round(hq_n + linear(v_act, w[f"{hp}.read_up.weight"] * res_sc, bf16=bf), bf)

            # Core logits + dynamic cluster top-k logits
            logits_core = linear(h_q, lm_core_w, bf16=bf)  # [C, B-1, K_core]
            c_logits = linear(h_q, w[f"{hp}.cluster_router.weight"], bf16=bf)  # [C, B-1, num_clusters]
            top_k_c = int(cfg["qsp_top_clusters"])
            c_cap = int(cfg["qsp_cluster_cap"])
            K_dyn = top_k_c * c_cap
            beta = float(0.5 + 11.5 * sigmoid(w["qsp.raw_inv_temp"][li]))

            e_pred = np.zeros((C, B - 1, H), dtype=np.float32)
            for ci in range(C):
                for s in range(B - 1):
                    top_c = np.argsort(-c_logits[ci, s], kind="stable")[:top_k_c]
                    dyn_ids = cluster_token_ids[top_c].reshape(K_dyn)
                    dyn_nov = cluster_is_novel[top_c].reshape(K_dyn)
                    # Dot with lm_head rows for novel cluster tokens
                    l_dyn = lm_head_w[dyn_ids] @ h_q[ci, s]
                    l_dyn = np.where(dyn_nov, l_dyn, -1e9)
                    l_all = np.concatenate([logits_core[ci, s], l_dyn], axis=0) * beta
                    p_all = softmax(l_all)
                    p_c = _bf16_round(p_all[: len(core_ids)], bf)
                    p_d = _bf16_round(p_all[len(core_ids) :], bf)
                    e_c = p_c @ emb_core_w
                    e_d = p_d @ embed_w[dyn_ids]
                    e_pred[ci, s] = _bf16_round(e_c + e_d, bf)

            e_in_7 = np.concatenate([raw_e_a[:, None, :], e_pred], axis=1)  # [C, B, H]
            e_in_last = e_in_7

            en_7 = rmsnorm(e_in_7, w[f"{hp}.emb_norm.weight"], eps, bf)
            hn_7 = rmsnorm(h, w[f"{hp}.state_norm.weight"], eps, bf)

            q_p = linear(hn_7, w["qsp.pfx_q.weight"], bf16=bf)
            gq_p = linear(hn_7, w["qsp.gate_q.weight"], bf16=bf)
            cx_p = linear(hn_7, w[f"{hp}.ctx_mod.weight"], bf16=bf)

            k_p = linear(en_7, w["qsp.pfx_k.weight"], bf16=bf)
            v_p = linear(en_7, w["qsp.pfx_v.weight"], bf16=bf)
            adj_p = linear(en_7, w["qsp.adj_v.weight"], bf16=bf)
            ge_p = linear(en_7, w["qsp.gate_e.weight"], bf16=bf)
            elat_p = linear(en_7, w[f"{hp}.steer_e.weight"], bf16=bf)

            q_h = q_p.reshape(C, B, qsp_nh, qsp_hd)
            k_h = k_p.reshape(C, B, qsp_nh, qsp_hd)
            v_h = v_p.reshape(C, B, qsp_nh, qsp_hd)
            g_bias = w["qsp.gate_biases"][li]
            rec_g = sigmoid(w["qsp.rec_gate_biases"][max(0, li - 1)]) if li > 0 else None

            u_next = np.zeros((C, B, qsp_spine_dim), dtype=np.float32)
            u_mod = np.zeros((C, B, qsp_spine_dim), dtype=np.float32)
            spine_scale = qsp_hd ** -0.5
            for i in range(B):
                # Causal ALiBi attention over j = 0..i
                sc = np.einsum("chd,cjhd->chj", q_h[:, i], k_h[:, : i + 1]) * spine_scale
                sc = sc + qsp_alibi[None, :, i, : i + 1]
                wt = softmax(sc, axis=-1)  # [C, nh, i+1]
                agg = np.einsum("chj,cjhd->chd", wt, v_h[:, : i + 1]).reshape(C, qsp_spine_dim)
                gate_i = sigmoid(gq_p[:, i] + ge_p[:, i] + g_bias)
                msg_i = gate_i * (agg + adj_p[:, i])
                if li > 0 and u_spine is not None and rec_g is not None:
                    u_i = rec_g * u_spine[:, i] + msg_i
                else:
                    u_i = msg_i
                u_next[:, i] = u_i
                ctx_m = 2.0 * sigmoid(2.0 * cx_p[:, i]) - 1.0  # == tanh(cx_p[:, i])
                u_mod[:, i] = _bf16_round(u_i * (1.0 + ctx_m), bf)

            u_spine = u_next
            wproj_out = linear(u_mod, w[f"{hp}.write_proj.weight"], bf16=bf)
            w_sc = float(w["qsp.write_scales"][li])
            rms_h = np.sqrt(np.maximum(np.mean(h * h, axis=-1, keepdims=True), 1e-30))
            h = _bf16_round(h + rms_h * w_sc * wproj_out, bf)
            h = _bf16_round(h + all_ctx_deltas[li + 1][:, None, :] * vp_f[:, None, :], bf)
            hn = rmsnorm(h, w[f"blk.{li + 1}.attn_norm.weight"], eps, bf)

            st_sc = float(w["qsp.steer_scales"][li])
            steer_in = np.concatenate([elat_p, _bf16_round(u_next, bf)], axis=-1)
            q_steer = linear(steer_in, w[f"{hp}.steer_out.weight"] * st_sc, bf16=bf)
            dump[f"qsp.hop.{li}.u_next"] = u_next.copy()
            dump[f"qsp.hop.{li}.q_steer"] = q_steer.copy()
            dump[f"qsp.hop.{li}.e_pred"] = e_pred.copy()

    h_raw = hn
    dump["h_raw"] = h_raw.copy()

    # ------------------------------------------------------------------
    # 3. Pass-1 Full-Vocab Logits & Top-K Candidate Shortlist
    # ------------------------------------------------------------------
    k_cand = int(pass1_topk_override) if pass1_topk_override is not None else int(cfg["pass1_topk_cand"])
    k_cand = min(k_cand, V)
    p1_logits = linear(h_raw, lm_head_w, bf16=bf)  # [C, B, V]
    cand_ids = np.argsort(-p1_logits, axis=-1, kind="stable")[..., :k_cand].astype(np.int32)
    dump["p1_logits"] = p1_logits.copy()
    dump["p1_cand_ids"] = cand_ids.copy()

    # ------------------------------------------------------------------
    # 4. L2-Resident 7-Step `CausalTailCorrector`
    # ------------------------------------------------------------------
    tail_nh = int(cfg["tail_num_heads"])
    tail_hd = H // tail_nh
    tail_scale = tail_hd ** -0.5
    tail_alibi = make_alibi_bias(tail_nh, B)
    use_innov = (u_spine is not None) and (e_in_last is not None) and bool(cfg.get("qsp_enable_tail_innovation", True))

    k_cache = np.zeros((C, tail_nh, B, tail_hd), dtype=np.float32)
    v_cache = np.zeros((C, tail_nh, B, tail_hd), dtype=np.float32)
    cur_tok = anc_tok.astype(np.int64).copy()
    out_toks = np.zeros((C, B), dtype=np.int64)
    tail_cand_logits = np.zeros((C, B, k_cand), dtype=np.float32)
    tail_full_logits = np.zeros((C, B, V), dtype=np.float32)

    for s in range(B):
        hs = h_raw[:, s, :]
        e_t = _bf16_round(embed_w[cur_tok], bf)
        w_t = _bf16_round(lm_head_w[cur_tok], bf)
        en = rmsnorm(e_t, w["tail.embed_norm.weight"], eps, bf)
        wn = rmsnorm(w_t, w["tail.lm_norm.weight"], eps, bf)

        if use_innov:
            diff = _bf16_round(e_t - e_in_last[:, s, :], bf)
            diff_n = rmsnorm(diff, w["qsp.innov_norm.weight"], eps, bf)
            u_n = rmsnorm(_bf16_round(u_spine[:, s, :], bf), w["qsp.spine_norm.weight"], eps, bf)
            in_cat = np.concatenate([diff_n, u_n], axis=-1)
            in_lat = _bf16_round(silu(linear(in_cat, w["qsp.innov_down.weight"], bf16=bf)), bf)
            in_delta = linear(in_lat, w["qsp.innov_up.weight"], bf16=bf)
            h_base = _bf16_round(hs + in_delta, bf)
        else:
            h_base = hs

        hn_t = rmsnorm(h_base, w["tail.h_norm.weight"], eps, bf)
        t_cat = np.concatenate([hn_t, en, wn], axis=-1)  # [C, 3*H]
        tg = linear(t_cat, w["tail.gate.weight"], bf16=bf)
        tu = linear(t_cat, w["tail.up.weight"], bf16=bf)
        sw = _bf16_round(silu(tg) * tu, bf)
        m = _bf16_round(h_base + linear(sw, w["tail.down.weight"], bf16=bf), bf)

        mn = rmsnorm(m, w["tail.pfx_norm.weight"], eps, bf)
        q_t = linear(mn, w["tail.pfx_q.weight"], bf16=bf).reshape(C, tail_nh, tail_hd)
        k_t = linear(mn, w["tail.pfx_k.weight"], bf16=bf).reshape(C, tail_nh, tail_hd)
        v_t = linear(mn, w["tail.pfx_v.weight"], bf16=bf).reshape(C, tail_nh, tail_hd)
        k_cache[:, :, s, :] = k_t
        v_cache[:, :, s, :] = v_t

        if s == 0:
            ao_t = _bf16_round(v_t.reshape(C, H), bf)
        else:
            sc_t = np.einsum("chd,chjd->chj", q_t, k_cache[:, :, : s + 1, :]) * tail_scale
            sc_t = sc_t + tail_alibi[None, :, s, : s + 1]
            wt_t = softmax(sc_t, axis=-1)
            ao_t = _bf16_round(
                np.einsum("chj,chjd->chd", wt_t, v_cache[:, :, : s + 1, :]).reshape(C, H),
                bf,
            )

        pfx_delta = linear(ao_t, w["tail.pfx_o.weight"], bf16=bf)
        h_fin = _bf16_round(m + pfx_delta, bf)
        full_lg = h_fin @ lm_head_w.T
        tail_full_logits[:, s, :] = full_lg
        for ci in range(C):
            c_s = cand_ids[ci, s]
            c_lg = full_lg[ci, c_s]
            tail_cand_logits[ci, s] = c_lg
            best_i = int(np.argmax(c_lg))
            cur_tok[ci] = int(c_s[best_i])
            out_toks[ci, s] = cur_tok[ci]

    dump["out_toks"] = out_toks
    dump["tail_cand_logits"] = tail_cand_logits
    dump["tail_full_logits"] = tail_full_logits
    return dump


# ---------------------------------------------------------------------------
# Synthetic runtime inputs & self-test
# ---------------------------------------------------------------------------

def make_synthetic_inputs(rng: np.random.Generator, cfg: dict[str, Any], C: int = 2, valid_flags: list[bool] | None = None) -> dict[str, Any]:
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    n_kvh = int(cfg["qsa_num_kv_heads"])
    qsa_hd = int(cfg["qsa_head_dim"])
    n_hv = int(cfg["gdn_num_v_heads"])
    gdn_hd = int(cfg["gdn_head_dim"])
    k_sel = int(cfg["k_sel"])
    pool_size = k_sel + 16
    mamba_slots = C + 2

    if valid_flags is None:
        valid_flags = [True] * C

    qsa_k_pools = {}
    qsa_v_pools = {}
    qsa_sel_slots = {}
    qsa_sel_cnts = {}
    for lid in cfg["qsa_target_layers"]:
        qsa_k_pools[int(lid)] = rng.normal(0.0, 0.2, (pool_size, n_kvh, qsa_hd)).astype(np.float32)
        qsa_v_pools[int(lid)] = rng.normal(0.0, 0.2, (pool_size, n_kvh, qsa_hd)).astype(np.float32)
        slots = np.full((C, k_sel), -1, dtype=np.int32)
        cnts = np.zeros((C,), dtype=np.int32)
        for ci in range(C):
            cnt = max(4, k_sel - ci * 7)
            slots[ci, :cnt] = rng.choice(pool_size, size=cnt, replace=False).astype(np.int32)
            cnts[ci] = cnt
        qsa_sel_slots[int(lid)] = slots
        qsa_sel_cnts[int(lid)] = cnts

    gdn_ssm_pools = {}
    gdn_bnd_x = {}
    for glid in sorted({int(x) for x in cfg["gdn_layer_map"] if int(x) >= 0}):
        gdn_ssm_pools[glid] = rng.normal(0.0, 0.05, (mamba_slots, n_hv, gdn_hd, gdn_hd)).astype(np.float32)
        gdn_bnd_x[glid] = rng.normal(0.0, 0.2, (C, 3, H)).astype(np.float32)

    return {
        "anc_tok": rng.integers(0, V, size=(C,), dtype=np.int64),
        "anc_pos": np.array([17 + ci * 13 for ci in range(C)], dtype=np.int64),
        "valid_prev": np.array(valid_flags, dtype=bool),
        "h_prev": rng.normal(0.0, 0.2, (C, H)).astype(np.float32),
        "aux_prev": rng.normal(0.0, 0.2, (C, 5, H)).astype(np.float32),
        "embed_w": rng.normal(0.0, 0.05, (V, H)).astype(np.float32),
        "lm_head_w": rng.normal(0.0, 0.05, (V, H)).astype(np.float32),
        "qsa_k_pools": qsa_k_pools,
        "qsa_v_pools": qsa_v_pools,
        "qsa_sel_slots": qsa_sel_slots,
        "qsa_sel_cnts": qsa_sel_cnts,
        "gdn_ssm_pools": gdn_ssm_pools,
        "gdn_mamba_slots": np.arange(C, dtype=np.int32),
        "gdn_bnd_x": gdn_bnd_x,
        "gdn_bnd_valid": np.ones((C, 3), dtype=bool),
    }


def run_self_test() -> int:
    rng = np.random.default_rng(12345)

    # 1. Exact algebraic check: 7x7 nilpotent WY solve == sequential DeltaNet recurrence
    B, HD = 7, 32
    q_t = l2norm(rng.normal(0, 1, (B, HD)).astype(np.float32))
    k_t = l2norm(rng.normal(0, 1, (B, HD)).astype(np.float32))
    v_t = rng.normal(0, 1, (B, HD)).astype(np.float32)
    g_t = -np.abs(rng.normal(0, 0.2, (B,)).astype(np.float32))
    bt_t = sigmoid(rng.normal(0, 0.5, (B,)).astype(np.float32))
    s_t = rng.normal(0, 0.1, (HD, HD)).astype(np.float32)
    o_wy = gdn_wy_solve_block(q_t, k_t, v_t, g_t, bt_t, s_t, HD ** -0.5)
    o_seq = gdn_sequential_deltanet_block(q_t, k_t, v_t, g_t, bt_t, s_t, HD ** -0.5)
    wy_err = float(np.max(np.abs(o_wy - o_seq)))
    assert wy_err < 1e-6, f"WY vs sequential DeltaNet mismatch: {wy_err}"

    # 2. Full end-to-end parity: HF safetensors vs BF16 GGUF vs Q8_0 GGUF
    with tempfile.TemporaryDirectory(prefix="dspine2_oracle_test_") as td:
        tmp = Path(td)
        hf_dir = tmp / "dspine2_hf"
        conv.make_synthetic_dspine2_hf(hf_dir, rng)
        bf16_gguf = tmp / "dspine2_bf16.gguf"
        q8_gguf = tmp / "dspine2_q8_0.gguf"
        conv.convert_dspine2(hf_dir, outfile=bf16_gguf, outtype="bf16", verify=True)
        conv.convert_dspine2(hf_dir, outfile=q8_gguf, outtype="q8_0", verify=True)

        cfg_hf, w_hf = load_weights_from_hf(hf_dir)
        cfg_bf, w_bf = load_weights_from_gguf(bf16_gguf)
        cfg_q8, w_q8 = load_weights_from_gguf(q8_gguf)

        inp = make_synthetic_inputs(rng, cfg_hf, C=2, valid_flags=[True, False])

        # Test FP32 oracle on HF vs BF16 GGUF (must be bit-exact 0.0 diff!)
        d_hf = forward_dspine2_oracle(cfg_hf, w_hf, **inp, gdn_k_last=True, bf16_rounding=False)
        d_bf = forward_dspine2_oracle(cfg_bf, w_bf, **inp, gdn_k_last=True, bf16_rounding=False)
        d_q8 = forward_dspine2_oracle(cfg_q8, w_q8, **inp, gdn_k_last=True, bf16_rounding=False)

        # Test BF16-rounding mode and K_LAST=False
        d_bf_round = forward_dspine2_oracle(cfg_bf, w_bf, **inp, gdn_k_last=False, bf16_rounding=True)

        for k, v in d_hf.items():
            assert np.all(np.isfinite(v)), f"Non-finite value in {k}"
        for k, v in d_bf_round.items():
            assert np.all(np.isfinite(v)), f"Non-finite value in bf16_round {k}"

        hf_bf_diff = float(np.max(np.abs(d_hf["tail_full_logits"] - d_bf["tail_full_logits"])))
        assert hf_bf_diff == 0.0, f"HF vs BF16 GGUF mismatch: {hf_bf_diff}"
        assert np.array_equal(d_hf["out_toks"], d_bf["out_toks"])

        # Check Q8_0 GGUF vs BF16 GGUF logit cosine similarity & max error
        a = d_bf["tail_full_logits"].reshape(-1)
        b = d_q8["tail_full_logits"].reshape(-1)
        q8_cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        q8_max = float(np.max(np.abs(a - b)))
        assert q8_cos > 0.9999, f"Q8_0 logit cosine too low: {q8_cos}"

        # Dump reference .npz and verify reload
        dump_path = tmp / "oracle_ref.npz"
        np.savez(dump_path, **d_hf)
        with np.load(dump_path) as reloaded:
            assert "tail_full_logits" in reloaded and "blk.4.h_out" in reloaded and "qsp.hop.3.u_next" in reloaded

        # Check valid_prev=False row skips ctx deltas cleanly
        assert np.allclose(d_hf["all_ctx_deltas"][:, 1, :], 0.0, atol=1e-7)

        print("test_dspine2_oracle --self-test PASSED!")
        print(f"  WY vs sequential DeltaNet max_abs_err = {wy_err:.3e}")
        print(f"  HF vs BF16-GGUF tail_full_logits max_abs_err = {hf_bf_diff:.3e} (bit-exact)")
        print(f"  BF16-GGUF vs Q8_0-GGUF tail_full_logits: cos={q8_cos:.8f}, max_abs_err={q8_max:.3e}")
        print(f"  BF16-rounded K_LAST=False out_toks shape={d_bf_round['out_toks'].shape}, finite=True")
        print(f"  Dumped {len(d_hf)} oracle tensors: {sorted(d_hf.keys())}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", type=Path, default=None, help="HF directory with config.json + model.safetensors")
    ap.add_argument("--gguf", type=Path, default=None, help="Converted Valinor GGUF file")
    ap.add_argument("--inputs-npz", type=Path, default=None, help="Optional NPZ containing runtime inputs (otherwise synthetic)")
    ap.add_argument("--dump", type=Path, default=None, help="Output NPZ path for reference activations/logits")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--bf16-rounding", action="store_true", help="Simulate BF16 rounding boundaries")
    ap.add_argument("--no-k-last", action="store_true", help="Use [K, V] SSM layout instead of [V, K]")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if (args.hf_dir is None) == (args.gguf is None):
        ap.error("Specify exactly one of --hf-dir or --gguf (or --self-test)")

    cfg, w = load_weights_from_hf(args.hf_dir) if args.hf_dir else load_weights_from_gguf(args.gguf)
    if args.inputs_npz is not None:
        raw_in = np.load(args.inputs_npz, allow_pickle=False)
        qsa_lids = [int(x) for x in cfg["qsa_target_layers"]]
        gdn_lids = sorted({int(x) for x in cfg["gdn_layer_map"] if int(x) >= 0})
        inp = {
            "anc_tok": raw_in["anc_tok"],
            "anc_pos": raw_in["anc_pos"],
            "valid_prev": raw_in["valid_prev"].astype(bool),
            "h_prev": raw_in["h_prev"],
            "aux_prev": raw_in["aux_prev"],
            "embed_w": raw_in["embed_w"],
            "lm_head_w": raw_in["lm_head_w"],
            "qsa_k_pools": {lid: raw_in[f"qsa_k_pool_{lid}"] for lid in qsa_lids},
            "qsa_v_pools": {lid: raw_in[f"qsa_v_pool_{lid}"] for lid in qsa_lids},
            "qsa_sel_slots": {lid: raw_in[f"qsa_sel_slots_{lid}"] for lid in qsa_lids},
            "qsa_sel_cnts": {lid: raw_in[f"qsa_sel_cnts_{lid}"] for lid in qsa_lids},
            "gdn_ssm_pools": {lid: raw_in[f"gdn_ssm_pool_{lid}"] for lid in gdn_lids},
            "gdn_mamba_slots": raw_in["gdn_mamba_slots"] if "gdn_mamba_slots" in raw_in else None,
            "gdn_bnd_x": {lid: raw_in[f"gdn_bnd_x_{lid}"] for lid in gdn_lids},
            "gdn_bnd_valid": raw_in["gdn_bnd_valid"].astype(bool),
        }
    else:
        rng = np.random.default_rng(args.seed)
        inp = make_synthetic_inputs(rng, cfg, C=args.batch_size)

    dump = forward_dspine2_oracle(
        cfg, w, **inp,
        gdn_k_last=not args.no_k_last,
        bf16_rounding=args.bf16_rounding,
    )
    if args.dump is not None:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.dump, **dump)
    print(json.dumps({
        "out_toks": dump["out_toks"].tolist(),
        "n_tensors_dumped": len(dump),
        "dump": str(args.dump) if args.dump else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
