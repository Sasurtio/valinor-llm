#!/usr/bin/env python3
"""
End-to-end offline parity test harness for DSpine (Phases 0 + 1) — zero PyTorch required.

Tests:
  1. NemoChonk post_wres_read (pre-attn_norm) tap extraction (tail=0 and tail=3).
  2. SpecForge DSpine full-vocab forward + serial refinement lattice parity vs NumPy reference.
  3. SpecForge DSpine cut-vocab (d2t) lattice parity with an out-of-cut-vocab anchor token!
  4. llama-quantize Q8_0 dtype preservation rules + quantized DSpine load & parity check.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "gguf-py"))
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter  # noqa: E402
from convert_dspine_to_gguf import (  # noqa: E402
    bf16_to_f32,
    f32_to_bf16_u16,
    validate_and_convert,
    write_safetensors,
)


def rms_norm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    return y * w if w is not None else y


def l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    n = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return x / np.maximum(n, eps)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def silu(x: np.ndarray) -> np.ndarray:
    return x * sigmoid(x)


def relu2_clamped(x: np.ndarray, clamp: float = 16.0) -> np.ndarray:
    y = np.tanh(x / clamp) * clamp if clamp > 0.0 else x
    y = np.maximum(y, 0.0)
    return y * y


def apply_rope_neox(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """x: [T, H, D], pos: [T] -> NeoX rotate-half RoPE."""
    D = x.shape[-1]
    half = D // 2
    freqs = theta ** (-2.0 * np.arange(half, dtype=np.float32) / D)
    ang = pos[:, None].astype(np.float32) * freqs[None, :]
    c = np.cos(ang)[:, None, :]
    s = np.sin(ang)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


def make_tiny_nemochonk_and_taps(
    rng: np.random.Generator,
    out_gguf: Path,
    n_layer: int,
    n_embd: int,
    vocab: int,
    tap_layers: list[int],
    tokens: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a minimal NemoChonk (all MQA + dense FFN) GGUF and return (tok_embd, lm_head, expected_taps[L_tap, T, D])."""
    hc = 3
    n_head = 4
    n_head_kv = 1
    hd = n_embd // n_head
    n_ff = 256
    eps = 1e-6

    tok_embd = rng.normal(0.0, 0.1, (vocab, n_embd)).astype(np.float32)
    lm_head = rng.normal(0.0, 0.1, (vocab, n_embd)).astype(np.float32)
    output_norm = np.ones((n_embd,), dtype=np.float32)
    hc_head_read = np.array([0.4, 0.3, 0.3], dtype=np.float32)

    w = GGUFWriter(str(out_gguf), arch="nemochonk")
    w.add_name("tiny-nemochonk")
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_context_length(128)
    w.add_block_count(n_layer)
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_key_value("nemochonk.attention.head_count_kv", [n_head_kv] * n_layer, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_layer_norm_rms_eps(eps)
    w.add_layer_norm_eps(eps)
    w.add_key_value("nemochonk.attention.indexer.head_count", 4, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.attention.indexer.key_length", 32, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.attention.indexer.top_k", 64, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.ssm.conv_kernel", 4, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.ssm.inner_size", 64, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.ssm.state_size", 128, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.ssm.time_step_rank", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.ssm.group_count", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.hyper_connection.count", hc, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.moe_latent_size", 64, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.expert_shared_count", 1, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.expert_weights_scale", 1.0, gguf.GGUFValueType.FLOAT32)
    w.add_key_value("nemochonk.expert_weights_norm", True, gguf.GGUFValueType.BOOL)
    w.add_key_value("nemochonk.expert_gating_func", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.expert_feed_forward_length", [0] * n_layer, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    w.add_key_value("nemochonk.router_bias_space", "score", gguf.GGUFValueType.STRING)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"t{i}" for i in range(vocab)])
    w.add_token_types([1] * vocab)
    w.add_token_merges(["t0 t1"])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)

    w.add_tensor("token_embd.weight", tok_embd)
    w.add_tensor("output.weight", lm_head)
    w.add_tensor("output_norm.weight", output_norm)
    w.add_tensor("hc_head_read.weight", hc_head_read)

    layers = []
    for il in range(n_layer):
        ld = {
            "attn_norm": rng.uniform(0.8, 1.2, (n_embd,)).astype(np.float32),
            "hc_attn_read": rng.normal(0.3, 0.2, (hc,)).astype(np.float32),
            "hc_attn_write": rng.normal(0.3, 0.2, (hc,)).astype(np.float32),
            "hc_attn_mix": np.eye(hc, dtype=np.float32) + rng.normal(0.0, 0.05, (hc, hc)).astype(np.float32),
            "wq": rng.normal(0.0, 0.08, (n_embd, n_embd)).astype(np.float32),
            "wk": rng.normal(0.0, 0.08, (hd, n_embd)).astype(np.float32),
            "wv": rng.normal(0.0, 0.08, (hd, n_embd)).astype(np.float32),
            "wo": rng.normal(0.0, 0.08, (n_embd, n_embd)).astype(np.float32),
            "ffn_norm": rng.uniform(0.8, 1.2, (n_embd,)).astype(np.float32),
            "hc_ffn_read": rng.normal(0.3, 0.2, (hc,)).astype(np.float32),
            "hc_ffn_write": rng.normal(0.3, 0.2, (hc,)).astype(np.float32),
            "hc_ffn_mix": np.eye(hc, dtype=np.float32) + rng.normal(0.0, 0.05, (hc, hc)).astype(np.float32),
            "ffn_up": rng.normal(0.0, 0.08, (n_ff, n_embd)).astype(np.float32),
            "ffn_down": rng.normal(0.0, 0.08, (n_embd, n_ff)).astype(np.float32),
        }
        layers.append(ld)
        p = f"blk.{il}."
        w.add_tensor(p + "attn_norm.weight", ld["attn_norm"])
        w.add_tensor(p + "hc_attn_read.weight", ld["hc_attn_read"])
        w.add_tensor(p + "hc_attn_write.weight", ld["hc_attn_write"])
        w.add_tensor(p + "hc_attn_mix.weight", ld["hc_attn_mix"])
        w.add_tensor(p + "attn_q.weight", ld["wq"])
        w.add_tensor(p + "attn_k.weight", ld["wk"])
        w.add_tensor(p + "attn_v.weight", ld["wv"])
        w.add_tensor(p + "attn_output.weight", ld["wo"])
        # Unused indexer tensors (n_kv <= top_k -> dense)
        w.add_tensor(p + "indexer.q_norm.weight", np.ones((n_embd,), dtype=np.float32))
        w.add_tensor(p + "indexer.q_norm.bias", np.zeros((n_embd,), dtype=np.float32))
        w.add_tensor(p + "indexer.k_norm.weight", np.ones((32,), dtype=np.float32))
        w.add_tensor(p + "indexer.k_norm.bias", np.zeros((32,), dtype=np.float32))
        w.add_tensor(p + "indexer.attn_q_b.weight", np.zeros((128, n_embd), dtype=np.float32))
        w.add_tensor(p + "indexer.attn_k.weight", np.zeros((32, n_embd), dtype=np.float32))
        w.add_tensor(p + "indexer.proj.weight", np.zeros((4, n_embd), dtype=np.float32))
        w.add_tensor(p + "ffn_norm.weight", ld["ffn_norm"])
        w.add_tensor(p + "hc_ffn_read.weight", ld["hc_ffn_read"])
        w.add_tensor(p + "hc_ffn_write.weight", ld["hc_ffn_write"])
        w.add_tensor(p + "hc_ffn_mix.weight", ld["hc_ffn_mix"])
        w.add_tensor(p + "ffn_up.weight", ld["ffn_up"])
        w.add_tensor(p + "ffn_down.weight", ld["ffn_down"])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    # Exact forward pass mirroring nemochonk.cpp build_trunk()
    T = len(tokens)
    x = tok_embd[tokens]  # [T, D]
    streams = np.repeat(x[:, :, None], hc, axis=2)  # [T, D, hc]
    taps_out = {}
    for il, ld in enumerate(layers):
        # pre-attn_norm post_wres_read!
        sum_2d = np.einsum("c,tdc->td", ld["hc_attn_read"], streams)
        if il in tap_layers:
            taps_out[il] = sum_2d.copy()
        cur = rms_norm(sum_2d, ld["attn_norm"], eps)
        # Causal MQA without RoPE
        q = (cur @ ld["wq"].T).reshape(T, n_head, hd)
        k = (cur @ ld["wk"].T).reshape(T, 1, hd)
        v = (cur @ ld["wv"].T).reshape(T, 1, hd)
        scores = np.einsum("thd,skd->hts", q, k) / np.sqrt(hd)
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn_out = np.einsum("hts,skd->thd", probs, v).reshape(T, n_embd) @ ld["wo"].T
        streams = np.einsum("sc,tdc->tds", ld["hc_attn_mix"], streams) + attn_out[:, :, None] * ld["hc_attn_write"][None, None, :]

        # Dense FFN
        cur = rms_norm(np.einsum("c,tdc->td", ld["hc_ffn_read"], streams), ld["ffn_norm"], eps)
        ffn_out = relu2_clamped(cur @ ld["ffn_up"].T, 16.0) @ ld["ffn_down"].T
        streams = np.einsum("sc,tdc->tds", ld["hc_ffn_mix"], streams) + ffn_out[:, :, None] * ld["hc_ffn_write"][None, None, :]

    expected = np.stack([taps_out[il] for il in tap_layers], axis=0).astype(np.float32)
    return tok_embd, lm_head, expected


def dspine_reference_forward(
    sd: dict[str, tuple[str, np.ndarray]],
    cfg: dict,
    tok_embd: np.ndarray,
    lm_head: np.ndarray,
    ctx_taps: np.ndarray,
    block_toks: np.ndarray,
    d2t_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reference implementing SpecForge DSpineDraftModel.forward() + transition_scores() + select_cached()."""
    def getf(k: str) -> np.ndarray:
        dt, arr = sd[k]
        return bf16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)

    n_layer = cfg["num_hidden_layers"]
    n_embd = cfg["hidden_size"]
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    top_k = int(cfg["dspine_config"]["top_k"])
    code = int(cfg["dspine_config"]["transfer_rank"])
    gqa = n_head // n_head_kv

    T_ctx = ctx_taps.shape[0]
    B = len(block_toks)
    n_pos = B - 1

    # Context encoder
    ctx_h = rms_norm(ctx_taps @ getf("fc.weight").T, getf("hidden_norm.weight"), eps)
    pos_ctx = np.arange(T_ctx, dtype=np.float32)
    pos_blk = np.arange(T_ctx, T_ctx + B, dtype=np.float32)

    # Code bridge params
    cb = getf("transfer_codes")  # [V, code]
    Wg = getf("injection.receiver_gate.weight")
    Wp = getf("injection.predecessor_gate.weight")
    Wv = getf("injection.message.weight")
    bg = getf("injection.bias")
    sqrt_code = np.float32(np.sqrt(code))

    # Block forward
    h = tok_embd[block_toks].astype(np.float32)
    anchor_id = int(block_toks[0])

    stash_raw = None
    stash_rms = None
    stash_q = None

    for il in range(n_layer):
        p = f"layers.{il}."
        # Context K/V
        kc = (ctx_h @ getf(p + "self_attn.k_proj.weight").T).reshape(T_ctx, n_head_kv, hd)
        vc = (ctx_h @ getf(p + "self_attn.v_proj.weight").T).reshape(T_ctx, n_head_kv, hd)
        kc = apply_rope_neox(rms_norm(kc, getf(p + "self_attn.k_norm.weight"), eps), pos_ctx, theta)

        # Block Q/K/V
        xn = rms_norm(h, getf(p + "input_layernorm.weight"), eps)
        qb = (xn @ getf(p + "self_attn.q_proj.weight").T).reshape(B, n_head, hd)
        kb = (xn @ getf(p + "self_attn.k_proj.weight").T).reshape(B, n_head_kv, hd)
        vb = (xn @ getf(p + "self_attn.v_proj.weight").T).reshape(B, n_head_kv, hd)
        qb = apply_rope_neox(rms_norm(qb, getf(p + "self_attn.q_norm.weight"), eps), pos_blk, theta)
        kb = apply_rope_neox(rms_norm(kb, getf(p + "self_attn.k_norm.weight"), eps), pos_blk, theta)

        k_all = np.concatenate([kc, kb], axis=0)  # [T_ctx + B, n_head_kv, hd]
        v_all = np.concatenate([vc, vb], axis=0)
        k_rep = np.repeat(k_all, gqa, axis=1)
        v_rep = np.repeat(v_all, gqa, axis=1)

        scores = np.einsum("thd,shd->hts", qb, k_rep) / np.sqrt(hd)
        # Causal mask within block; all context keys visible
        cmask = np.zeros((B, T_ctx + B), dtype=np.float32)
        cmask[:, T_ctx:] = np.triu(np.full((B, B), -1e9, dtype=np.float32), k=1)
        scores = scores + cmask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        ao = np.einsum("hts,shd->thd", probs, v_rep).reshape(B, n_embd) @ getf(p + "self_attn.o_proj.weight").T
        h = h + ao

        # FFN
        fn = rms_norm(h, getf(p + "post_attention_layernorm.weight"), eps)
        gate_f = fn @ getf(p + "mlp.gate_proj.weight").T
        up_f = fn @ getf(p + "mlp.up_proj.weight").T
        h = h + (silu(gate_f) * up_f) @ getf(p + "mlp.down_proj.weight").T

        # AdjacentInjection (SpecForge exact math)
        Wr = getf(f"injection.readouts.{il}.weight")
        Ww = getf(f"injection.writes.{il}.weight")
        rms_b = np.sqrt(np.mean(h * h, axis=-1, keepdims=True))  # [B, 1]
        codes = sqrt_code * l2_norm(h @ Wr.T, eps)  # [B, code]
        codes[0] = sqrt_code * cb[anchor_id]
        q_c = codes @ Wg.T  # [B, rank]
        s_c = codes @ Wp.T
        v_c = codes @ Wv.T

        if il == n_layer - 1:
            stash_raw = h.copy()
            stash_rms = rms_b.copy()
            stash_q = q_c.copy()

        g_m = sigmoid(q_c[1:] + s_c[:-1] + bg[None, :])
        delta = (g_m * v_c[:-1]) @ Ww.T
        h = h.copy()
        h[1:] = h[1:] + rms_b[1:] * delta

    # Pass 1 logits on draft rows 1..B-1
    norm_w = getf("norm.weight")
    h_norm = rms_norm(h[1:], norm_w, eps)
    head = lm_head[d2t_ids] if d2t_ids is not None else lm_head
    logits = h_norm @ head.T  # [n_pos, V_draft]

    # Top-k descending (matches ggml_top_k)
    cand_draft = np.argsort(-logits, axis=-1, kind="stable")[:, :top_k].astype(np.int32)
    cand_tgt = d2t_ids[cand_draft].astype(np.int32) if d2t_ids is not None else cand_draft

    # Pass 2 serial refinement lattice: table[p, j (pred), i (cand)]
    Ww_last = getf(f"injection.writes.{n_layer - 1}.weight")
    table = np.zeros((n_pos, top_k, top_k), dtype=np.float32)
    for p in range(n_pos):
        if p == 0:
            pred_ids = np.full((top_k,), anchor_id, dtype=np.int32)
        else:
            pred_ids = cand_tgt[p - 1]
        pred_codes = sqrt_code * cb[pred_ids]  # [k, code]
        gp = pred_codes @ Wp.T
        pv = pred_codes @ Wv.T
        gate_r = sigmoid(gp + stash_q[p + 1][None, :] + bg[None, :])
        delta_r = (gate_r * pv) @ Ww_last.T
        refined = rms_norm(stash_raw[p + 1][None, :] + stash_rms[p + 1] * delta_r, norm_w, eps)  # [k, D]
        cand_w = head[cand_draft[p]]  # [k, D]
        table[p] = refined @ cand_w.T  # [j, i]

    # select_cached
    pred = 0
    selected = []
    for p in range(n_pos):
        pred = int(np.argmax(table[p, pred]))
        selected.append(int(cand_tgt[p, pred]))
    return cand_tgt, table, np.array(selected, dtype=np.int32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path, required=True, help="Directory containing test-dspine and llama-quantize")
    args = ap.parse_args()

    exe_suffix = ".exe" if sys.platform == "win32" else ""
    test_bin = args.build_dir / f"test-dspine{exe_suffix}"
    quant_bin = args.build_dir / f"llama-quantize{exe_suffix}"
    assert test_bin.is_file(), f"Missing {test_bin}"
    assert quant_bin.is_file(), f"Missing {quant_bin}"

    rng = np.random.default_rng(1234)
    n_layer_tgt = 4
    n_layer_dft = 2
    n_embd = 128
    vocab = 512
    tap_layers = [1, 3]
    block_size = 8
    top_k = 8
    code = 64
    rank = 32
    mask_id = 11

    with tempfile.TemporaryDirectory(prefix="dspine_parity_") as td:
        tmp = Path(td)

        # ---- Test 1: NemoChonk post_wres_read tap parity (tail=0 and tail=3)
        tgt_tokens = np.array([5, 17, 42, 100, 200, 311], dtype=np.int32)
        tgt_gguf = tmp / "tiny_nemochonk.gguf"
        tok_embd, lm_head, expected_taps = make_tiny_nemochonk_and_taps(
            rng, tgt_gguf, n_layer_tgt, n_embd, vocab, tap_layers, tgt_tokens
        )
        (tmp / "tgt_tokens.bin").write_bytes(tgt_tokens.tobytes())
        (tmp / "tap_ids.bin").write_bytes(np.array(tap_layers, dtype=np.int32).tobytes())
        (tmp / "expected_taps.bin").write_bytes(expected_taps.tobytes())

        for tail in (0, 3):
            cmd = [
                str(test_bin), "--mode", "nemochonk-tap",
                "--target", str(tgt_gguf),
                "--tokens", str(tmp / "tgt_tokens.bin"),
                "--taps", str(tmp / "tap_ids.bin"),
                "--expected", str(tmp / "expected_taps.bin"),
                "--tail", str(tail),
            ]
            subprocess.run(cmd, check=True)

        # ---- Synthesize SpecForge DSpine checkpoint (realistic non-zero writes!)
        sf_dir = tmp / "sf_ckpt"
        sf_dir.mkdir()
        sf_cfg = {
            "architectures": ["DSpineDraftModel"],
            "model_type": "qwen3",
            "hidden_size": n_embd,
            "intermediate_size": 256,
            "num_hidden_layers": n_layer_dft,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "max_position_embeddings": 128,
            "is_causal": True,
            "vocab_size": vocab,
            "block_size": block_size,
            "dflash_config": {"mask_token_id": mask_id, "target_layer_ids": tap_layers},
            "dspine_config": {"transfer_rank": code, "message_size": rank, "top_k": top_k},
        }
        (sf_dir / "config.json").write_text(json.dumps(sf_cfg, indent=2), encoding="utf-8")
        (sf_dir / "pipeline_meta.json").write_text(json.dumps({"tap_point": "post_wres_read"}), encoding="utf-8")

        def rbf16(rows: int, cols: int, scale: float = 0.08) -> tuple[str, np.ndarray]:
            return ("BF16", f32_to_bf16_u16(rng.normal(0.0, scale, (rows, cols)).astype(np.float32)))

        def rf32(n: int, lo: float = 0.8, hi: float = 1.2) -> tuple[str, np.ndarray]:
            return ("F32", rng.uniform(lo, hi, (n,)).astype(np.float32))

        sd: dict[str, tuple[str, np.ndarray]] = {
            "fc.weight": rbf16(n_embd, len(tap_layers) * n_embd, 0.05),
            "hidden_norm.weight": rf32(n_embd),
            "norm.weight": rf32(n_embd),
        }
        for il in range(n_layer_dft):
            p = f"layers.{il}."
            sd[p + "input_layernorm.weight"] = rf32(n_embd)
            sd[p + "post_attention_layernorm.weight"] = rf32(n_embd)
            sd[p + "self_attn.q_proj.weight"] = rbf16(n_embd, n_embd)
            sd[p + "self_attn.k_proj.weight"] = rbf16(64, n_embd)
            sd[p + "self_attn.v_proj.weight"] = rbf16(64, n_embd)
            sd[p + "self_attn.o_proj.weight"] = rbf16(n_embd, n_embd)
            sd[p + "self_attn.q_norm.weight"] = rf32(32)
            sd[p + "self_attn.k_norm.weight"] = rf32(32)
            sd[p + "mlp.gate_proj.weight"] = rbf16(256, n_embd)
            sd[p + "mlp.up_proj.weight"] = rbf16(256, n_embd)
            sd[p + "mlp.down_proj.weight"] = rbf16(n_embd, 256)
            sd[f"injection.readouts.{il}.weight"] = rbf16(code, n_embd, 0.08)
            sd[f"injection.writes.{il}.weight"] = rbf16(n_embd, rank, 0.15)  # strong write so refinement matters!

        cb = rng.normal(0.0, 1.0, (vocab, code)).astype(np.float32)
        cb /= np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8
        sd["transfer_codes"] = ("BF16", f32_to_bf16_u16(cb))
        sd["transfer_ready"] = ("BOOL", np.array(True, dtype=np.bool_))
        sd["injection.receiver_gate.weight"] = rbf16(rank, code, 0.15)
        sd["injection.predecessor_gate.weight"] = rbf16(rank, code, 0.15)
        sd["injection.message.weight"] = rbf16(rank, code, 0.15)
        sd["injection.bias"] = ("F32", rng.normal(0.0, 0.2, (rank,)).astype(np.float32))
        write_safetensors(sf_dir / "model-000500.safetensors", sd)

        # Shared inputs: 4 context rows + 8-token block (anchor 499 intentionally excluded from cut vocab!)
        ctx_taps = rng.normal(0.0, 0.5, (4, len(tap_layers) * n_embd)).astype(np.float32)
        anchor_id = 499
        block_toks = np.array([anchor_id] + [mask_id] * (block_size - 1), dtype=np.int32)
        (tmp / "ctx_taps.bin").write_bytes(ctx_taps.tobytes())
        (tmp / "block_toks.bin").write_bytes(block_toks.tobytes())

        # ---- Test 2: Full-vocab DSpine parity
        dft_full = tmp / "dspine_full_bf16.gguf"
        validate_and_convert(sf_dir, "", dft_full, "bf16", target_gguf=tgt_gguf)
        ref_cand_f, ref_tbl_f, ref_sel_f = dspine_reference_forward(sd, sf_cfg, tok_embd, lm_head, ctx_taps, block_toks, None)
        (tmp / "ref_cand_f.bin").write_bytes(ref_cand_f.tobytes())
        (tmp / "ref_tbl_f.bin").write_bytes(ref_tbl_f.tobytes())
        (tmp / "ref_sel_f.bin").write_bytes(ref_sel_f.tobytes())
        subprocess.run([
            str(test_bin), "--mode", "dspine",
            "--target", str(tgt_gguf), "--draft", str(dft_full),
            "--ctx-taps", str(tmp / "ctx_taps.bin"), "--block", str(tmp / "block_toks.bin"),
            "--ref-cand", str(tmp / "ref_cand_f.bin"), "--ref-table", str(tmp / "ref_tbl_f.bin"), "--ref-sel", str(tmp / "ref_sel_f.bin"),
            "--tol", "2e-2", "--min-sel", "7",
        ], check=True)

        # ---- Test 3: Cut-vocab (d2t) FR128 DSpine parity (anchor 499 NOT in d2t!)
        d2t_ids = np.arange(128, dtype=np.int64)
        assert anchor_id not in d2t_ids
        fr_bin = tmp / "fr128.bin"
        fr_bin.write_bytes(d2t_ids.astype("<i4").tobytes())
        dft_cut = tmp / "dspine_cut_bf16.gguf"
        validate_and_convert(sf_dir, "", dft_cut, "bf16", target_gguf=tgt_gguf, splice_fr65k=fr_bin)
        ref_cand_c, ref_tbl_c, ref_sel_c = dspine_reference_forward(sd, sf_cfg, tok_embd, lm_head, ctx_taps, block_toks, d2t_ids)
        (tmp / "ref_cand_c.bin").write_bytes(ref_cand_c.tobytes())
        (tmp / "ref_tbl_c.bin").write_bytes(ref_tbl_c.tobytes())
        (tmp / "ref_sel_c.bin").write_bytes(ref_sel_c.tobytes())
        subprocess.run([
            str(test_bin), "--mode", "dspine",
            "--target", str(tgt_gguf), "--draft", str(dft_cut),
            "--ctx-taps", str(tmp / "ctx_taps.bin"), "--block", str(tmp / "block_toks.bin"),
            "--ref-cand", str(tmp / "ref_cand_c.bin"), "--ref-table", str(tmp / "ref_tbl_c.bin"), "--ref-sel", str(tmp / "ref_sel_c.bin"),
            "--tol", "2e-2", "--min-sel", "7", "--min-cand-ov", "7",
        ], check=True)

        # ---- Test 4: Quantize Q8_0 dtype preservation + quantized DSpine parity
        dft_q8 = tmp / "dspine_full_q8_0.gguf"
        subprocess.run([str(quant_bin), str(dft_full), str(dft_q8), "Q8_0"], check=True)
        qreader = GGUFReader(str(dft_q8), "r")
        qtmap = {t.name: GGMLQuantizationType(t.tensor_type) for t in qreader.tensors}
        assert qtmap["dspine_codebook.weight"] == GGMLQuantizationType.Q8_0, f"codebook={qtmap['dspine_codebook.weight']}"
        for k in ("dspine_gate.weight", "dspine_pred_gate.weight", "dspine_prev.weight",
                  "blk.0.dspine_read.weight", "blk.0.dspine_write.weight",
                  "blk.1.dspine_read.weight", "blk.1.dspine_write.weight"):
            assert qtmap[k] == GGMLQuantizationType.BF16, f"{k} was quantized to {qtmap[k]}"
        assert qtmap["dspine_gate.bias"] == GGMLQuantizationType.F32
        assert qtmap["blk.0.attn_q.weight"] == GGMLQuantizationType.Q8_0
        if getattr(qreader.data, "_mmap", None) is not None:
            qreader.data._mmap.close()
        del qreader
        print("[quantize Q8_0] dtype rules PASSED (bridge weights kept BF16/F32, backbone + codebook Q8_0)")

        subprocess.run([
            str(test_bin), "--mode", "dspine",
            "--target", str(tgt_gguf), "--draft", str(dft_q8),
            "--ctx-taps", str(tmp / "ctx_taps.bin"), "--block", str(tmp / "block_toks.bin"),
            "--ref-cand", str(tmp / "ref_cand_f.bin"), "--ref-table", str(tmp / "ref_tbl_f.bin"), "--ref-sel", str(tmp / "ref_sel_f.bin"),
            "--tol", "0.20", "--min-sel", "6", "--min-cand-ov", "6",
        ], check=True)

    print("ALL DSPINE PARITY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
