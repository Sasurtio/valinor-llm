#!/usr/bin/env python3
"""Standalone offline Qwen4-DSpine2 -> Valinor GGUF converter (pure Python + numpy).

Converts `tencent/Qwen4-35B-A3B-DSpine2-b8` HF safetensors (`config.json` +
`model.safetensors` + optional `export_manifest.json`) into Valinor GGUF format
with `general.architecture = "dspine2"` and `dspine2.*` metadata keys.

Features:
  - Pure Python + numpy (no PyTorch or `safetensors` package required).
  - Supports `--outtype bf16` (default), `--outtype q8_0`, `--outtype f16`, `--outtype f32`.
  - Pure-numpy GGML `Q8_0` block quantizer (uses `gguf.quants.Q8_0` when available,
    with identical bit-exact built-in fallback matching `ggml-quants.c`).
  - Preserves exact integer/mask QSP-Bridge buffers (`I32` / `I8`), norms/biases/scales/
    gates/conv/tiny-matrices (`F32`), and centroid/slot embeddings (`BF16`/`F32`).
  - Supports `--verify-manifest` (SHA256 + byte size + tensor count check).
  - Supports `--dry-run` (validates config + tensors + prints full mapping table & byte sizes).
  - Optional `--target-gguf` to copy `tokenizer.*` metadata verbatim (setting
    `tokenizer.ggml.mask_token_id` to `248077` / config value).
  - Verifies written GGUF via `gguf.GGUFReader`.
  - `--self-test` builds a synthetic tiny HF export matching `Qwen4DSpine2DraftModel`,
    runs `--dry-run`, `--verify-manifest`, converts both `--outtype bf16` and
    `--outtype q8_0`, validates both GGUFs, and checks Q8_0 dequant error bounds.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Locate gguf-py automatically
# ---------------------------------------------------------------------------

def _ensure_gguf_importable(gguf_py_arg: str = "") -> None:
    if gguf_py_arg:
        sys.path.insert(0, str(Path(gguf_py_arg).resolve()))
    try:
        import gguf  # noqa: F401
        return
    except ImportError:
        pass
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "gguf-py",
        Path(r"C:\Users\Chris\Documents\GitHub\valinor-llm\gguf-py"),
        Path(r"C:\Users\Chris\Documents\GitHub\Valinor\gguf-py"),
    ]
    for cand in candidates:
        if (cand / "gguf" / "__init__.py").is_file():
            sys.path.insert(0, str(cand))
            return


# Initial import attempt with default search paths (CLI --gguf-py can override)
_ensure_gguf_importable()

import gguf  # noqa: E402
from gguf import (  # noqa: E402
    GGMLQuantizationType,
    GGUFReader,
    GGUFValueType,
    GGUFWriter,
    LlamaFileType,
)


# ---------------------------------------------------------------------------
# Pure-Python safetensors reader / writer & dtype helpers
# ---------------------------------------------------------------------------

_ST_DTYPES: dict[str, tuple[str, int]] = {
    "BOOL": ("u1", 1),
    "U8":   ("u1", 1),
    "I8":   ("i1", 1),
    "I16":  ("i2", 2),
    "I32":  ("i4", 4),
    "I64":  ("i8", 8),
    "F16":  ("f2", 2),
    "F32":  ("f4", 4),
    "F64":  ("f8", 8),
    "BF16": ("bf16", 2),
}


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert BF16 stored as uint16 to float32."""
    return (np.asarray(raw_u16, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 (stored as uint16)."""
    f = np.asarray(arr, dtype=np.float32)
    u = f.view(np.uint32)
    # Preserve NaNs by setting quiet bit; RNE for finite values
    rounding_bias = ((u >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    out = ((u + rounding_bias) >> 16).astype(np.uint16)
    nan_mask = np.isnan(f)
    if np.any(nan_mask):
        out = np.where(nan_mask, np.uint16(0x7FC0), out)
    return out


def to_f32(st_dtype: str, arr: np.ndarray) -> np.ndarray:
    if st_dtype == "BF16":
        return bf16_to_f32(arr)
    return np.asarray(arr, dtype=np.float32)


def np_roundf_ggml(x: np.ndarray) -> np.ndarray:
    """Match C `roundf` (half away from zero) used in `ggml-quants.c`."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def quantize_q8_0(arr_f32: np.ndarray) -> np.ndarray:
    """Quantize float32 array with last dim divisible by 32 into packed GGML Q8_0 bytes.

    Returns uint8 array of shape `(*shape[:-1], (shape[-1] // 32) * 34)`.
    Each 32-element block is: 2 bytes fp16 scale `d`, followed by 32 bytes int8 `qs`.
    Matches `ggml_quantize_row_q8_0_ref` and `gguf.quants.Q8_0.quantize_blocks`.
    """
    x = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if x.ndim < 1 or x.shape[-1] % 32 != 0:
        raise ValueError(f"Q8_0 requires last dim divisible by 32, got shape {x.shape}")
    out_shape = (*x.shape[:-1], (x.shape[-1] // 32) * 34)
    blocks = x.reshape(-1, 32)
    try:
        packed = gguf.quants.Q8_0.quantize_blocks(blocks)
        return np.ascontiguousarray(packed, dtype=np.uint8).reshape(out_shape)
    except Exception:
        amax = np.abs(blocks).max(axis=1, keepdims=True)
        d = amax / np.float32(127.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = np.where(d == 0.0, np.float32(0.0), np.float32(1.0) / d)
        qs = np.clip(np_roundf_ggml(blocks * inv_d), -127, 127).astype(np.int8)
        d_bytes = d.astype(np.float16).view(np.uint8)
        q_bytes = qs.view(np.uint8)
        return np.ascontiguousarray(np.concatenate([d_bytes, q_bytes], axis=1)).reshape(out_shape)


def dequantize_q8_0(packed_u8: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize packed Q8_0 bytes back to float32 with `orig_shape`."""
    blocks = np.asarray(packed_u8, dtype=np.uint8).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(orig_shape)


class SafetensorsFile:
    """Minimal zero-dependency safetensors reader supporting BF16/F16/F32/F64/I*/U8/BOOL."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        hdr_len_bytes = self._fp.read(8)
        if len(hdr_len_bytes) != 8:
            self._fp.close()
            raise ValueError(f"Truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_raw = self._fp.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            self._fp.close()
            raise ValueError(f"Truncated safetensors JSON header in {path}")
        self.header = json.loads(hdr_raw.decode("utf-8"))
        self.data_offset = 8 + hdr_len
        self.metadata = self.header.get("__metadata__", {})
        self.keys = [k for k in self.header.keys() if k != "__metadata__"]

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._fp.close()

    def get_info(self, key: str) -> tuple[str, list[int], int]:
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        return dtype, shape, int(end - start)

    def get_array(self, key: str) -> tuple[str, np.ndarray]:
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        nbytes = int(end - start)
        if dtype not in _ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
        self._fp.seek(self.data_offset + start)
        data = self._fp.read(nbytes)
        if len(data) != nbytes:
            raise ValueError(f"Truncated tensor {key!r} in {self.path}")
        if dtype == "BF16":
            arr = np.frombuffer(data, dtype="<u2").copy().reshape(shape)
            return "BF16", arr
        if dtype == "BOOL":
            arr = np.frombuffer(data, dtype=np.uint8).copy().astype(np.bool_).reshape(shape)
            return "BOOL", arr
        np_dt = np.dtype("<" + _ST_DTYPES[dtype][0])
        arr = np.frombuffer(data, dtype=np_dt).copy().reshape(shape)
        return dtype, arr


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]], metadata: dict[str, str] | None = None) -> None:
    """Minimal zero-dependency safetensors writer (for --self-test)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    blobs: list[bytes] = []
    offset = 0
    for name, (st_dtype, arr) in tensors.items():
        if st_dtype == "BF16":
            if arr.dtype == np.uint16:
                raw = np.ascontiguousarray(arr, dtype="<u2").tobytes()
            else:
                raw = f32_to_bf16_u16(arr).astype("<u2", copy=False).tobytes()
        elif st_dtype == "BOOL":
            raw = np.ascontiguousarray(arr, dtype=np.bool_).view(np.uint8).tobytes()
        else:
            np_dt = np.dtype(_ST_DTYPES[st_dtype][0])
            if np_dt.itemsize > 1:
                np_dt = np_dt.newbyteorder("<")
            raw = np.ascontiguousarray(arr, dtype=np_dt).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": [int(x) for x in arr.shape],
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


# ---------------------------------------------------------------------------
# Tensor policy & mapping (HF Qwen4DSpine2DraftModel -> Valinor GGUF)
# ---------------------------------------------------------------------------

# Policy classes control target GGML dtype under --outtype q8_0 vs bf16/f16/f32:
#   "int32"    -> always GGML I32 (token IDs)
#   "int8"     -> always GGML I8  (boolean masks as 0/1)
#   "f32"      -> always GGML F32 (norms, biases, scales, gates, tiny/conv weights)
#   "keep_bf"  -> BF16 under bf16/q8_0, F16 under f16, F32 under f32 (centroids, slot_embed)
#   "weight"   -> Q8_0 under q8_0 (if inner dim % 32 == 0, else BF16 fallback),
#                 BF16 under bf16, F16 under f16, F32 under f32

@dataclass(frozen=True)
class MappedTensor:
    hf_name: str
    gguf_name: str
    policy: str
    st_dtype: str
    shape: tuple[int, ...]


def _strip_model_prefix(name: str) -> str:
    return name[len("model."):] if name.startswith("model.") else name


def map_hf_key(orig_key: str) -> tuple[str, str] | None:
    """Map an HF `Qwen4DSpine2DraftModel` tensor key -> `(gguf_name, policy)`.

    Returns `None` for training-only tensors that should be skipped.
    Raises `ValueError` for unrecognized keys so silent drops cannot happen.
    """
    rel = _strip_model_prefix(orig_key)

    # Training-only buffer excluded by export_qwen4_dspine2_hf.py
    if rel == "bridge.token_to_cluster":
        return None

    # --- Entry & 5-Layer Target Context Conditioning ---
    m = re.match(r"^aux_fusion\.norms\.(\d+)\.weight$", rel)
    if m:
        return (f"aux_fusion.norms.{m.group(1)}.weight", "f32")

    exact_table: dict[str, tuple[str, str]] = {
        "aux_fusion.down.weight":           ("aux_fusion.down.weight", "weight"),
        "aux_fusion.up.weight":             ("aux_fusion.up.weight", "weight"),

        "mtp_slot0.enorm.weight":           ("mtp_slot0.enorm.weight", "f32"),
        "mtp_slot0.hnorm.weight":           ("mtp_slot0.hnorm.weight", "f32"),
        "mtp_slot0.eh_proj.weight":         ("mtp_slot0.eh_proj.weight", "weight"),
        "mtp_slot0.gate":                   ("mtp_slot0.gate", "f32"),

        "slot_init.enorm.weight":           ("slot_init.enorm.weight", "f32"),
        "slot_init.hnorm.weight":           ("slot_init.hnorm.weight", "f32"),
        "slot_init.down.weight":            ("slot_init.down.weight", "weight"),
        "slot_init.up":                     ("slot_init.up.weight", "weight"),
        "slot_init.slot_embed":             ("slot_init.slot_embed.weight", "keep_bf"),

        "context_proj.weight":              ("context_proj.weight", "weight"),
        "context_norm.weight":              ("context_norm.weight", "f32"),
        "layer_fusion_weights":             ("layer_fusion_weights", "f32"),

        "norm.weight":                      ("output_norm.weight", "f32"),

        # --- QSP-Bridge static buffers (NEVER quantize!) ---
        "bridge.core_ids":                  ("qsp.core_ids", "int32"),
        "bridge.centroids_unit":            ("qsp.centroids_unit", "keep_bf"),
        "bridge.centroids_raw":             ("qsp.centroids_raw", "keep_bf"),
        "bridge.cluster_token_ids":         ("qsp.cluster_token_ids", "int32"),
        "bridge.cluster_valid_mask":        ("qsp.cluster_valid_mask", "int8"),
        "bridge.cluster_is_novel":          ("qsp.cluster_is_novel", "int8"),

        # --- QSP-Bridge shared weights & scalars ---
        "bridge.pfx_q.weight":              ("qsp.pfx_q.weight", "weight"),
        "bridge.pfx_k.weight":              ("qsp.pfx_k.weight", "weight"),
        "bridge.pfx_v.weight":              ("qsp.pfx_v.weight", "weight"),
        "bridge.adj_v.weight":              ("qsp.adj_v.weight", "weight"),
        "bridge.gate_q.weight":             ("qsp.gate_q.weight", "weight"),
        "bridge.gate_e.weight":             ("qsp.gate_e.weight", "weight"),
        "bridge.raw_inv_temp":              ("qsp.raw_inv_temp", "f32"),
        "bridge.write_scales":              ("qsp.write_scales", "f32"),
        "bridge.steer_scales":              ("qsp.steer_scales", "f32"),
        "bridge.read_res_scales":           ("qsp.read_res_scales", "f32"),
        "bridge.gate_biases":               ("qsp.gate_biases", "f32"),
        "bridge.rec_gate_biases":           ("qsp.rec_gate_biases", "f32"),

        # --- QSP-Bridge tail innovation ---
        "bridge.innov_norm.weight":         ("qsp.innov_norm.weight", "f32"),
        "bridge.spine_norm.weight":         ("qsp.spine_norm.weight", "f32"),
        "bridge.innov_down.weight":         ("qsp.innov_down.weight", "weight"),
        "bridge.innov_up.weight":           ("qsp.innov_up.weight", "weight"),

        # --- CausalTailCorrector ---
        "tail_corrector.h_norm.weight":     ("tail.h_norm.weight", "f32"),
        "tail_corrector.embed_norm.weight": ("tail.embed_norm.weight", "f32"),
        "tail_corrector.lm_norm.weight":    ("tail.lm_norm.weight", "f32"),
        "tail_corrector.gate_proj.weight":  ("tail.gate.weight", "weight"),
        "tail_corrector.up_proj.weight":    ("tail.up.weight", "weight"),
        "tail_corrector.down_proj.weight":  ("tail.down.weight", "weight"),
        "tail_corrector.pfx_norm.weight":   ("tail.pfx_norm.weight", "f32"),
        "tail_corrector.pfx_q.weight":      ("tail.pfx_q.weight", "weight"),
        "tail_corrector.pfx_k.weight":      ("tail.pfx_k.weight", "weight"),
        "tail_corrector.pfx_v.weight":      ("tail.pfx_v.weight", "weight"),
        "tail_corrector.pfx_o.weight":      ("tail.pfx_o.weight", "weight"),
    }
    if rel in exact_table:
        return exact_table[rel]

    # --- Per-layer Decoder (`layers.{li}.*`) ---
    m = re.match(r"^layers\.(\d+)\.(.+)$", rel)
    if m:
        li = m.group(1)
        sub = m.group(2)
        layer_table: dict[str, tuple[str, str]] = {
            "input_layernorm.weight":                (f"blk.{li}.attn_norm.weight", "f32"),
            "post_attention_layernorm.weight":       (f"blk.{li}.ffn_norm.weight", "f32"),
            "ctx_inject_proj.weight":                (f"blk.{li}.ctx_inject_proj.weight", "weight"),
            "ctx_inject_gate":                       (f"blk.{li}.ctx_inject_gate", "f32"),

            # DFlash2 sublayer dynamic conv2
            "attn_conv.base_kernel":                 (f"blk.{li}.attn_conv_base", "f32"),
            "attn_conv.kernel_projection.weight":    (f"blk.{li}.attn_conv_proj", "weight"),
            "mlp_conv.base_kernel":                  (f"blk.{li}.ffn_conv_base", "f32"),
            "mlp_conv.kernel_projection.weight":     (f"blk.{li}.ffn_conv_proj", "weight"),

            # QSA reader (shares target KV cache; q_proj is interleaved [q(256), gate(256)] per head)
            "qsa_reader.q_proj.weight":              (f"blk.{li}.attn_q.weight", "weight"),
            "qsa_reader.k_proj.weight":              (f"blk.{li}.attn_k.weight", "weight"),
            "qsa_reader.v_proj.weight":              (f"blk.{li}.attn_v.weight", "weight"),
            "qsa_reader.o_proj.weight":              (f"blk.{li}.attn_output.weight", "weight"),
            "qsa_reader.q_norm.weight":              (f"blk.{li}.attn_q_norm.weight", "f32"),
            "qsa_reader.k_norm.weight":              (f"blk.{li}.attn_k_norm.weight", "f32"),
            "qsa_reader.q_scale":                    (f"blk.{li}.attn_q_scale", "f32"),
            "qsa_reader.sink_logits":                (f"blk.{li}.attn_sink_logits", "f32"),
            "qsa_reader.o_adapt_down.weight":        (f"blk.{li}.attn_o_adapt_down.weight", "weight"),
            "qsa_reader.o_adapt_up.weight":          (f"blk.{li}.attn_o_adapt_up.weight", "weight"),

            # Dense SwiGLU MLP
            "mlp.gate_proj.weight":                  (f"blk.{li}.ffn_gate.weight", "weight"),
            "mlp.up_proj.weight":                    (f"blk.{li}.ffn_up.weight", "weight"),
            "mlp.down_proj.weight":                  (f"blk.{li}.ffn_down.weight", "weight"),

            # CLSM GDN reader (L2: readonly, L3/L4: inblock_wy)
            "gdn_reader.q_proj.weight":              (f"blk.{li}.gdn_q.weight", "weight"),
            "gdn_reader.kv_proj.weight":             (f"blk.{li}.gdn_kv.weight", "weight"),
            "gdn_reader.in_proj_z.weight":           (f"blk.{li}.gdn_z.weight", "weight"),
            "gdn_reader.in_proj_a.weight":           (f"blk.{li}.gdn_a.weight", "f32"),
            "gdn_reader.in_proj_b.weight":           (f"blk.{li}.gdn_b.weight", "f32"),
            "gdn_reader.out_proj.weight":            (f"blk.{li}.gdn_out.weight", "weight"),
            "gdn_reader.conv_q_weight":              (f"blk.{li}.gdn_conv_q", "f32"),
            "gdn_reader.conv_kv_weight":             (f"blk.{li}.gdn_conv_kv", "f32"),
            "gdn_reader.dt_bias":                    (f"blk.{li}.gdn_dt_bias", "f32"),
            "gdn_reader.A_log":                      (f"blk.{li}.gdn_a_log", "f32"),
            "gdn_reader.norm.weight":                (f"blk.{li}.gdn_norm.weight", "f32"),

            # CLSM GDN-vs-QSA dynamic gate
            "clsm_gate.base_scale":                  (f"blk.{li}.clsm_gate_base_scale", "f32"),
            "clsm_gate.h_down.weight":               (f"blk.{li}.clsm_gate_h_down.weight", "weight"),
            "clsm_gate.s_down.weight":               (f"blk.{li}.clsm_gate_s_down.weight", "f32"),
            "clsm_gate.s_down.bias":                 (f"blk.{li}.clsm_gate_s_down.bias", "f32"),
            "clsm_gate.gate_up.weight":              (f"blk.{li}.clsm_gate_up.weight", "weight"),
        }
        if sub in layer_table:
            return layer_table[sub]
        raise ValueError(f"Unrecognized DSpine2 layer tensor key: {orig_key!r}")

    # --- QSP-Bridge per-hop (`bridge.<field>.{hop}.weight`) ---
    m = re.match(r"^bridge\.([a-z_]+)\.(\d+)\.weight$", rel)
    if m:
        field, hop = m.group(1), m.group(2)
        hop_table: dict[str, tuple[str, str]] = {
            "read_norms":       (f"qsp.hop.{hop}.read_norm.weight", "f32"),
            "read_gate":        (f"qsp.hop.{hop}.read_gate.weight", "weight"),
            "read_down":        (f"qsp.hop.{hop}.read_down.weight", "weight"),
            "read_up":          (f"qsp.hop.{hop}.read_up.weight", "weight"),
            "cluster_routers":  (f"qsp.hop.{hop}.cluster_router.weight", "weight"),
            "emb_norms":        (f"qsp.hop.{hop}.emb_norm.weight", "f32"),
            "state_norms":      (f"qsp.hop.{hop}.state_norm.weight", "f32"),
            "ctx_mods":         (f"qsp.hop.{hop}.ctx_mod.weight", "weight"),
            "steer_e_projs":    (f"qsp.hop.{hop}.steer_e.weight", "weight"),
            "steer_out_projs":  (f"qsp.hop.{hop}.steer_out.weight", "weight"),
            "write_projs":      (f"qsp.hop.{hop}.write_proj.weight", "weight"),
        }
        if field in hop_table:
            return hop_table[field]

    raise ValueError(f"Unrecognized DSpine2 tensor key: {orig_key!r}")


def resolve_ggml_dtype_and_nbytes(
    policy: str,
    shape: tuple[int, ...],
    outtype: str,
) -> tuple[GGMLQuantizationType, int, bool]:
    """Return `(target_ggml_dtype, estimated_nbytes, fell_back_from_q8)`."""
    numel = int(np.prod(shape)) if shape else 1
    if policy == "int32":
        return GGMLQuantizationType.I32, numel * 4, False
    if policy == "int8":
        return GGMLQuantizationType.I8, numel, False
    if policy == "f32" or outtype == "f32":
        return GGMLQuantizationType.F32, numel * 4, False
    if policy == "keep_bf":
        if outtype == "f16":
            return GGMLQuantizationType.F16, numel * 2, False
        return GGMLQuantizationType.BF16, numel * 2, False
    # policy == "weight"
    if outtype == "q8_0":
        if len(shape) >= 2 and shape[-1] % 32 == 0:
            nbytes = (numel // 32) * 34
            return GGMLQuantizationType.Q8_0, nbytes, False
        return GGMLQuantizationType.BF16, numel * 2, True
    if outtype == "f16":
        return GGMLQuantizationType.F16, numel * 2, False
    return GGMLQuantizationType.BF16, numel * 2, False


def convert_tensor_data(
    st_dtype: str,
    arr: np.ndarray,
    policy: str,
    outtype: str,
) -> tuple[np.ndarray, GGMLQuantizationType, tuple[int, ...] | None, bool]:
    """Convert raw numpy array into `(payload, ggml_dtype, raw_shape_override, fell_back_from_q8)`."""
    shape = tuple(int(x) for x in arr.shape)
    ggml_dt, _nbytes, fell_back = resolve_ggml_dtype_and_nbytes(policy, shape, outtype)

    if ggml_dt == GGMLQuantizationType.I32:
        if arr.dtype == np.int64:
            if arr.size > 0 and (arr.min() < -(1 << 31) or arr.max() >= (1 << 31)):
                raise ValueError(f"I64 tensor overflows I32 range: min={arr.min()}, max={arr.max()}")
        return np.ascontiguousarray(arr, dtype=np.int32), GGMLQuantizationType.I32, None, False
    if ggml_dt == GGMLQuantizationType.I8:
        return np.ascontiguousarray(arr.astype(np.uint8) != 0, dtype=np.int8), GGMLQuantizationType.I8, None, False
    if ggml_dt == GGMLQuantizationType.F32:
        return np.ascontiguousarray(to_f32(st_dtype, arr), dtype=np.float32), GGMLQuantizationType.F32, None, False
    if ggml_dt == GGMLQuantizationType.F16:
        return np.ascontiguousarray(to_f32(st_dtype, arr), dtype=np.float16), GGMLQuantizationType.F16, None, False
    if ggml_dt == GGMLQuantizationType.BF16:
        if st_dtype == "BF16":
            return np.ascontiguousarray(arr, dtype=np.uint16), GGMLQuantizationType.BF16, None, fell_back
        return np.ascontiguousarray(f32_to_bf16_u16(to_f32(st_dtype, arr)), dtype=np.uint16), GGMLQuantizationType.BF16, None, fell_back
    if ggml_dt == GGMLQuantizationType.Q8_0:
        packed = quantize_q8_0(to_f32(st_dtype, arr))
        # gguf-py derives logical element shape from byte shape via
        # `quant_shape_from_byte_shape` when `raw_shape=None`.
        return packed, GGMLQuantizationType.Q8_0, None, False
    raise ValueError(f"Unhandled GGML dtype: {ggml_dt}")


# ---------------------------------------------------------------------------
# Config & manifest validation
# ---------------------------------------------------------------------------

def parse_dspine2_config(hf_cfg: dict[str, Any]) -> dict[str, Any]:
    raw = hf_cfg.get("dspine2_config") if isinstance(hf_cfg.get("dspine2_config"), dict) else {}
    dflash = hf_cfg.get("dflash_config") if isinstance(hf_cfg.get("dflash_config"), dict) else {}

    def _get(key: str, default: Any) -> Any:
        if key in raw and raw[key] is not None:
            return raw[key]
        val = hf_cfg.get(key)
        return default if val is None else val

    num_proposals = int(_get("num_proposals", 7))
    block_size = int(_get("block_size", num_proposals + 1))
    if block_size != num_proposals + 1:
        num_proposals = block_size - 1

    gdn_map_raw = list(_get("gdn_layer_map", [None, None, 34, 34, 38]))
    gdn_layer_map = [-1 if x is None else int(x) for x in gdn_map_raw]
    gdn_modes = [str(x) for x in _get("gdn_modes", ["none", "none", "readonly", "inblock_wy", "inblock_wy"])]
    target_layer_ids = [int(x) for x in _get("target_layer_ids", dflash.get("target_layer_ids", [19, 23, 27, 31, 35]))]
    qsa_target_layers = [int(x) for x in _get("qsa_target_layers", [23, 27, 31, 35, 39])]

    return {
        "hidden_size": int(_get("hidden_size", 2048)),
        "vocab_size": int(_get("vocab_size", 248320)),
        "max_position_embeddings": int(hf_cfg.get("max_position_embeddings", 1048576)),
        "num_hidden_layers": int(_get("num_hidden_layers", 5)),
        "dense_intermediate_size": int(_get("intermediate_size", _get("dense_intermediate_size", 6144))),
        "num_proposals": num_proposals,
        "block_size": block_size,
        "rms_norm_eps": float(_get("rms_norm_eps", 1e-6)),
        "rope_theta": float(_get("rope_theta", 10_000_000.0)),
        "partial_rotary_factor": float(hf_cfg.get("partial_rotary_factor", 0.25)),
        "target_layer_ids": target_layer_ids,
        "qsa_target_layers": qsa_target_layers,
        "qsa_head_dim": int(_get("qsa_head_dim", 256)),
        "qsa_rotary_dim": int(_get("qsa_rotary_dim", 64)),
        "qsa_num_heads": int(_get("qsa_num_heads", 16)),
        "qsa_num_kv_heads": int(_get("qsa_num_kv_heads", 2)),
        "qsa_use_qo_adapter": bool(_get("qsa_use_qo_adapter", True)),
        "use_sublayer_conv": bool(_get("use_sublayer_conv", True)),
        "conv_kernel_size": int(_get("conv_kernel_size", 2)),
        "conv_group_size": int(_get("conv_group_size", 16)),
        "aux_fusion_rank": int(_get("aux_fusion_rank", 512)),
        "ctx_slot_rank": int(_get("ctx_slot_rank", 512)),
        "enable_clsm_gdn": bool(_get("enable_clsm_gdn", True)),
        "gdn_layer_map": gdn_layer_map,
        "gdn_modes": gdn_modes,
        "gdn_num_k_heads": int(_get("gdn_num_k_heads", 16)),
        "gdn_num_v_heads": int(_get("gdn_num_v_heads", 32)),
        "gdn_head_dim": int(_get("gdn_head_dim", 128)),
        "gdn_conv_kernel": int(_get("gdn_conv_kernel", 4)),
        "gdn_use_conv_silu": bool(_get("gdn_use_conv_silu", True)),
        "clsm_use_sink_gate": bool(_get("clsm_use_sink_gate", True)),
        "enable_qsp_bridge": bool(_get("enable_qsp_bridge", True)),
        "qsp_core_k": int(_get("qsp_core_k", 8192)),
        "qsp_num_clusters": int(_get("qsp_num_clusters", 1024)),
        "qsp_cluster_cap": int(_get("qsp_cluster_cap", 256)),
        "qsp_top_clusters": int(_get("qsp_top_clusters", 2)),
        "qsp_translator_rank": int(_get("qsp_translator_rank", 384)),
        "qsp_spine_dim": int(_get("qsp_spine_dim", 512)),
        "qsp_num_heads": int(_get("qsp_num_heads", 8)),
        "qsp_enable_dynamic_clusters": bool(_get("qsp_enable_dynamic_clusters", True)),
        "qsp_enable_query_steer": bool(_get("qsp_enable_query_steer", True)),
        "qsp_enable_tail_innovation": bool(_get("qsp_enable_tail_innovation", True)),
        "tail_mode": str(_get("tail_mode", "causal_dual")),
        "tail_intermediate_size": int(_get("tail_intermediate_size", 2048)),
        "tail_num_heads": int(_get("tail_num_heads", 16)),
        "k_sel": int(_get("k_sel", 2048)),
        "w_loc": int(_get("w_loc", 512)),
        "pass1_topk_cand": int(_get("pass1_topk_cand", 1024)),
        "source_arm": str(_get("source_arm", "M3_clsm_qsp_nolex")),
        "mask_token_id": int(dflash.get("mask_token_id", hf_cfg.get("mask_token_id", 248077))),
        "has_embed_tokens": bool(hf_cfg.get("has_embed_tokens", False)),
        "tie_word_embeddings": bool(hf_cfg.get("tie_word_embeddings", False)),
        "base_model_name": str(hf_cfg.get("base_model_name_or_path", "Qwen/Qwen4-35B-A3B")),
    }


def verify_export_manifest(ckpt_dir: Path, weight_files: list[Path], num_export_tensors: int) -> dict[str, Any]:
    manifest_path = ckpt_dir / "export_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing export_manifest.json in {ckpt_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(weight_files) == 1:
        st_path = weight_files[0]
        actual_bytes = st_path.stat().st_size
        if "safetensors_bytes" in manifest and actual_bytes != int(manifest["safetensors_bytes"]):
            raise ValueError(f"Size mismatch: {actual_bytes} != manifest {manifest['safetensors_bytes']}")
        if "num_tensors" in manifest and num_export_tensors != int(manifest["num_tensors"]):
            raise ValueError(f"Tensor count mismatch: {num_export_tensors} != manifest {manifest['num_tensors']}")
        if "safetensors_sha256" in manifest:
            h = hashlib.sha256()
            with open(st_path, "rb") as f:
                for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                    h.update(chunk)
            actual_sha = h.hexdigest()
            if actual_sha.lower() != str(manifest["safetensors_sha256"]).lower():
                raise ValueError(f"SHA256 mismatch: {actual_sha} != manifest {manifest['safetensors_sha256']}")
    return manifest


def expected_required_tensors(cfg: dict[str, Any]) -> list[str]:
    n_layer = cfg["num_hidden_layers"]
    req = [
        "aux_fusion.down.weight",
        "aux_fusion.up.weight",
        "mtp_slot0.enorm.weight",
        "mtp_slot0.hnorm.weight",
        "mtp_slot0.eh_proj.weight",
        "mtp_slot0.gate",
        "slot_init.enorm.weight",
        "slot_init.hnorm.weight",
        "slot_init.down.weight",
        "slot_init.up.weight",
        "slot_init.slot_embed.weight",
        "context_proj.weight",
        "context_norm.weight",
        "layer_fusion_weights",
        "output_norm.weight",
    ]
    for i in range(len(cfg["target_layer_ids"])):
        req.append(f"aux_fusion.norms.{i}.weight")
    for li in range(n_layer):
        req.extend([
            f"blk.{li}.attn_norm.weight",
            f"blk.{li}.ffn_norm.weight",
            f"blk.{li}.ctx_inject_proj.weight",
            f"blk.{li}.ctx_inject_gate",
            f"blk.{li}.attn_conv_base",
            f"blk.{li}.attn_conv_proj",
            f"blk.{li}.ffn_conv_base",
            f"blk.{li}.ffn_conv_proj",
            f"blk.{li}.attn_q.weight",
            f"blk.{li}.attn_k.weight",
            f"blk.{li}.attn_v.weight",
            f"blk.{li}.attn_output.weight",
            f"blk.{li}.attn_q_norm.weight",
            f"blk.{li}.attn_k_norm.weight",
            f"blk.{li}.attn_q_scale",
            f"blk.{li}.attn_sink_logits",
            f"blk.{li}.attn_o_adapt_down.weight",
            f"blk.{li}.attn_o_adapt_up.weight",
            f"blk.{li}.ffn_gate.weight",
            f"blk.{li}.ffn_up.weight",
            f"blk.{li}.ffn_down.weight",
        ])
        if cfg["enable_clsm_gdn"] and cfg["gdn_layer_map"][li] >= 0:
            mode = cfg["gdn_modes"][li]
            if mode in ("readonly", "inblock_wy"):
                req.extend([
                    f"blk.{li}.gdn_q.weight",
                    f"blk.{li}.gdn_z.weight",
                    f"blk.{li}.gdn_out.weight",
                    f"blk.{li}.gdn_conv_q",
                    f"blk.{li}.gdn_norm.weight",
                    f"blk.{li}.clsm_gate_base_scale",
                    f"blk.{li}.clsm_gate_h_down.weight",
                    f"blk.{li}.clsm_gate_s_down.weight",
                    f"blk.{li}.clsm_gate_s_down.bias",
                    f"blk.{li}.clsm_gate_up.weight",
                ])
            if mode == "inblock_wy":
                req.extend([
                    f"blk.{li}.gdn_kv.weight",
                    f"blk.{li}.gdn_conv_kv",
                    f"blk.{li}.gdn_a.weight",
                    f"blk.{li}.gdn_b.weight",
                    f"blk.{li}.gdn_dt_bias",
                    f"blk.{li}.gdn_a_log",
                ])
    if cfg["enable_qsp_bridge"]:
        req.extend([
            "qsp.core_ids",
            "qsp.centroids_unit",
            "qsp.centroids_raw",
            "qsp.cluster_token_ids",
            "qsp.cluster_valid_mask",
            "qsp.cluster_is_novel",
            "qsp.pfx_q.weight",
            "qsp.pfx_k.weight",
            "qsp.pfx_v.weight",
            "qsp.adj_v.weight",
            "qsp.gate_q.weight",
            "qsp.gate_e.weight",
            "qsp.raw_inv_temp",
            "qsp.write_scales",
            "qsp.steer_scales",
            "qsp.read_res_scales",
            "qsp.gate_biases",
            "qsp.rec_gate_biases",
            "qsp.innov_norm.weight",
            "qsp.spine_norm.weight",
            "qsp.innov_down.weight",
            "qsp.innov_up.weight",
        ])
        for hop in range(max(0, n_layer - 1)):
            req.extend([
                f"qsp.hop.{hop}.read_norm.weight",
                f"qsp.hop.{hop}.read_gate.weight",
                f"qsp.hop.{hop}.read_down.weight",
                f"qsp.hop.{hop}.read_up.weight",
                f"qsp.hop.{hop}.cluster_router.weight",
                f"qsp.hop.{hop}.emb_norm.weight",
                f"qsp.hop.{hop}.state_norm.weight",
                f"qsp.hop.{hop}.ctx_mod.weight",
                f"qsp.hop.{hop}.steer_e.weight",
                f"qsp.hop.{hop}.steer_out.weight",
                f"qsp.hop.{hop}.write_proj.weight",
            ])
    req.extend([
        "tail.h_norm.weight",
        "tail.embed_norm.weight",
        "tail.lm_norm.weight",
        "tail.gate.weight",
        "tail.up.weight",
        "tail.down.weight",
        "tail.pfx_norm.weight",
        "tail.pfx_q.weight",
        "tail.pfx_k.weight",
        "tail.pfx_v.weight",
        "tail.pfx_o.weight",
    ])
    return req


def find_weights_files(ckpt_dir: Path, weights_arg: str) -> list[Path]:
    if weights_arg:
        matches = sorted(glob.glob(weights_arg))
        if not matches:
            p = Path(weights_arg)
            if p.is_file():
                return [p]
            raise FileNotFoundError(f"Weights file not found: {weights_arg}")
        return [Path(m) for m in matches]
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        return [ckpt_dir / fn for fn in sorted(set(wmap.values()))]
    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        return [single]
    ckpts = sorted(ckpt_dir.glob("model-*.safetensors"))
    if ckpts:
        return [ckpts[-1]]
    raise FileNotFoundError(f"No .safetensors weights found in {ckpt_dir}")


# ---------------------------------------------------------------------------
# GGUF metadata & tokenizer helpers
# ---------------------------------------------------------------------------

def gguf_reader_copy_value(field: Any) -> tuple[Any, GGUFValueType | None]:
    vtype = field.types[0]
    if vtype == GGUFValueType.ARRAY:
        sub = field.types[1]
        if sub == GGUFValueType.STRING:
            vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
        else:
            vals = [field.parts[idx].tolist()[0] for idx in field.data]
        return vals, sub
    if vtype == GGUFValueType.STRING:
        return bytes(field.parts[field.data[0]]).decode("utf-8"), None
    return field.parts[field.data[0]].tolist()[0], None


def _close_gguf_reader(reader: GGUFReader) -> None:
    """Release numpy memmap held by GGUFReader (required for temp cleanup on Windows)."""
    data = getattr(reader, "data", None)
    if data is not None:
        mm = getattr(data, "base", None)
        if hasattr(mm, "close"):
            try:
                mm.close()
            except Exception:
                pass
        mm2 = getattr(data, "_mmap", None)
        if hasattr(mm2, "close"):
            try:
                mm2.close()
            except Exception:
                pass


def copy_tokenizer_from_gguf(writer: GGUFWriter, reader: GGUFReader, mask_token_id: int) -> None:
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id":
            continue
        vtype = field.types[0]
        val, sub = gguf_reader_copy_value(field)
        writer.add_key_value(key, val, vtype, sub_type=sub)
    writer.add_mask_token_id(int(mask_token_id))


def build_metadata_kv_list(cfg: dict[str, Any], name: str, outtype: str, clsm_gate_rank: int) -> list[tuple[str, Any, GGUFValueType]]:
    """Build exact `dspine2.*` KV list (also printed in --dry-run)."""
    p = "dspine2"
    ftype = {
        "bf16": LlamaFileType.MOSTLY_BF16,
        "q8_0": LlamaFileType.MOSTLY_Q8_0,
        "f16":  LlamaFileType.MOSTLY_F16,
        "f32":  LlamaFileType.ALL_F32,
    }[outtype]
    kvs: list[tuple[str, Any, GGUFValueType]] = [
        ("general.name",                       name,                             GGUFValueType.STRING),
        ("general.file_type",                  int(ftype),                       GGUFValueType.UINT32),
        (f"{p}.source_arm",                    cfg["source_arm"],                GGUFValueType.STRING),
        (f"{p}.base_model_name",               cfg["base_model_name"],           GGUFValueType.STRING),
        (f"{p}.block_count",                   cfg["num_hidden_layers"],         GGUFValueType.UINT32),
        (f"{p}.context_length",                cfg["max_position_embeddings"],   GGUFValueType.UINT32),
        (f"{p}.embedding_length",              cfg["hidden_size"],               GGUFValueType.UINT32),
        (f"{p}.feed_forward_length",           cfg["dense_intermediate_size"],   GGUFValueType.UINT32),
        (f"{p}.vocab_size",                    cfg["vocab_size"],                GGUFValueType.UINT32),
        (f"{p}.attention.head_count",          cfg["qsa_num_heads"],             GGUFValueType.UINT32),
        (f"{p}.attention.head_count_kv",       cfg["qsa_num_kv_heads"],          GGUFValueType.UINT32),
        (f"{p}.attention.key_length",          cfg["qsa_head_dim"],              GGUFValueType.UINT32),
        (f"{p}.attention.value_length",        cfg["qsa_head_dim"],              GGUFValueType.UINT32),
        (f"{p}.attention.layer_norm_rms_eps",  cfg["rms_norm_eps"],              GGUFValueType.FLOAT32),
        (f"{p}.attention.causal",              True,                             GGUFValueType.BOOL),
        (f"{p}.rope.freq_base",                cfg["rope_theta"],                GGUFValueType.FLOAT32),
        (f"{p}.rope.dimension_count",          cfg["qsa_rotary_dim"],            GGUFValueType.UINT32),
        (f"{p}.partial_rotary_factor",         cfg["partial_rotary_factor"],     GGUFValueType.FLOAT32),
        (f"{p}.block_size",                    cfg["block_size"],                GGUFValueType.UINT32),
        (f"{p}.num_proposals",                 cfg["num_proposals"],             GGUFValueType.UINT32),
        (f"{p}.target_layers",                 cfg["target_layer_ids"],          GGUFValueType.ARRAY),
        (f"{p}.qsa_target_layers",             cfg["qsa_target_layers"],         GGUFValueType.ARRAY),
        (f"{p}.qsa_rotary_dim",                cfg["qsa_rotary_dim"],            GGUFValueType.UINT32),
        (f"{p}.qsa_use_qo_adapter",            cfg["qsa_use_qo_adapter"],        GGUFValueType.BOOL),
        (f"{p}.use_sublayer_conv",             cfg["use_sublayer_conv"],         GGUFValueType.BOOL),
        (f"{p}.conv_kernel_size",              cfg["conv_kernel_size"],          GGUFValueType.UINT32),
        (f"{p}.conv_group_size",               cfg["conv_group_size"],           GGUFValueType.UINT32),
        (f"{p}.aux_fusion_rank",               cfg["aux_fusion_rank"],           GGUFValueType.UINT32),
        (f"{p}.ctx_slot_rank",                 cfg["ctx_slot_rank"],             GGUFValueType.UINT32),
        (f"{p}.enable_clsm_gdn",               cfg["enable_clsm_gdn"],           GGUFValueType.BOOL),
        (f"{p}.gdn_layer_map",                 cfg["gdn_layer_map"],             GGUFValueType.ARRAY),
        (f"{p}.gdn_modes",                     cfg["gdn_modes"],                 GGUFValueType.ARRAY),
        (f"{p}.gdn_num_k_heads",               cfg["gdn_num_k_heads"],           GGUFValueType.UINT32),
        (f"{p}.gdn_num_v_heads",               cfg["gdn_num_v_heads"],           GGUFValueType.UINT32),
        (f"{p}.gdn_head_dim",                  cfg["gdn_head_dim"],              GGUFValueType.UINT32),
        (f"{p}.gdn_conv_kernel",               cfg["gdn_conv_kernel"],           GGUFValueType.UINT32),
        (f"{p}.gdn_use_conv_silu",             cfg["gdn_use_conv_silu"],         GGUFValueType.BOOL),
        (f"{p}.clsm_use_sink_gate",            cfg["clsm_use_sink_gate"],        GGUFValueType.BOOL),
        (f"{p}.clsm_gate_rank",                clsm_gate_rank,                   GGUFValueType.UINT32),
        (f"{p}.enable_qsp_bridge",             cfg["enable_qsp_bridge"],         GGUFValueType.BOOL),
        (f"{p}.qsp.core_k",                    cfg["qsp_core_k"],                GGUFValueType.UINT32),
        (f"{p}.qsp.num_clusters",              cfg["qsp_num_clusters"],          GGUFValueType.UINT32),
        (f"{p}.qsp.cluster_cap",               cfg["qsp_cluster_cap"],           GGUFValueType.UINT32),
        (f"{p}.qsp.top_clusters",              cfg["qsp_top_clusters"],          GGUFValueType.UINT32),
        (f"{p}.qsp.translator_rank",           cfg["qsp_translator_rank"],       GGUFValueType.UINT32),
        (f"{p}.qsp.spine_dim",                 cfg["qsp_spine_dim"],             GGUFValueType.UINT32),
        (f"{p}.qsp.num_heads",                 cfg["qsp_num_heads"],             GGUFValueType.UINT32),
        (f"{p}.qsp.enable_dynamic_clusters",   cfg["qsp_enable_dynamic_clusters"], GGUFValueType.BOOL),
        (f"{p}.qsp.enable_query_steer",        cfg["qsp_enable_query_steer"],    GGUFValueType.BOOL),
        (f"{p}.qsp.enable_tail_innovation",    cfg["qsp_enable_tail_innovation"], GGUFValueType.BOOL),
        (f"{p}.tail.mode",                     cfg["tail_mode"],                 GGUFValueType.STRING),
        (f"{p}.tail.intermediate_size",        cfg["tail_intermediate_size"],    GGUFValueType.UINT32),
        (f"{p}.tail.num_heads",                cfg["tail_num_heads"],            GGUFValueType.UINT32),
        (f"{p}.k_sel",                         cfg["k_sel"],                     GGUFValueType.UINT32),
        (f"{p}.w_loc",                         cfg["w_loc"],                     GGUFValueType.UINT32),
        (f"{p}.pass1_topk_cand",               cfg["pass1_topk_cand"],           GGUFValueType.UINT32),
        (f"{p}.has_embed_tokens",              cfg["has_embed_tokens"],          GGUFValueType.BOOL),
        (f"{p}.tie_word_embeddings",           cfg["tie_word_embeddings"],       GGUFValueType.BOOL),
    ]
    return kvs


def _add_metadata_to_writer(writer: GGUFWriter, kvs: list[tuple[str, Any, GGUFValueType]]) -> None:
    for key, val, vtype in kvs:
        if vtype == GGUFValueType.ARRAY:
            if len(val) > 0 and isinstance(val[0], str):
                writer.add_key_value(key, list(val), GGUFValueType.ARRAY, sub_type=GGUFValueType.STRING)
            else:
                writer.add_key_value(key, [int(x) for x in val], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
        else:
            writer.add_key_value(key, val, vtype)


# ---------------------------------------------------------------------------
# Main conversion & verification pipeline
# ---------------------------------------------------------------------------

def convert_dspine2(
    ckpt_dir: Path,
    weights_arg: str = "",
    outfile: Path | None = None,
    outtype: str = "bf16",
    target_gguf: Path | None = None,
    dry_run: bool = False,
    verify_manifest: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = parse_dspine2_config(hf_cfg)
    weight_files = find_weights_files(ckpt_dir, weights_arg)

    # Phase 1: inspect headers (zero bulk RAM needed for dry-run)
    key_to_file: dict[str, Path] = {}
    planned: list[MappedTensor] = []
    skipped: list[str] = []
    total_hf_tensors = 0

    for wf in weight_files:
        with SafetensorsFile(wf) as sf:
            for k in sf.keys:
                total_hf_tensors += 1
                res = map_hf_key(k)
                if res is None:
                    skipped.append(k)
                    continue
                gname, policy = res
                st_dt, shape, _nb = sf.get_info(k)
                if gname in {p.gguf_name for p in planned}:
                    raise ValueError(f"Duplicate mapped GGUF tensor name: {gname} (from {k})")
                planned.append(MappedTensor(k, gname, policy, st_dt, tuple(shape)))
                key_to_file[k] = wf

    if verify_manifest:
        verify_export_manifest(ckpt_dir, weight_files, total_hf_tensors)

    # Check required tensors
    have = {p.gguf_name for p in planned}
    req = expected_required_tensors(cfg)
    missing = [r for r in req if r not in have]
    if missing:
        raise ValueError(f"DSpine2 checkpoint missing required tensors ({len(missing)}): {missing}")

    # Infer CLSM gate rank dynamically from s_down.bias if present
    clsm_gate_rank = 128
    for p in planned:
        if p.gguf_name.endswith(".clsm_gate_s_down.bias"):
            clsm_gate_rank = int(p.shape[0])
            break

    # Summarize dtype & byte plan
    planned_sorted = sorted(planned, key=lambda x: x.gguf_name)
    type_counts: dict[str, int] = {}
    type_bytes: dict[str, int] = {}
    fallbacks: list[str] = []
    total_bytes = 0
    for p in planned_sorted:
        dt, nb, fb = resolve_ggml_dtype_and_nbytes(p.policy, p.shape, outtype)
        type_counts[dt.name] = type_counts.get(dt.name, 0) + 1
        type_bytes[dt.name] = type_bytes.get(dt.name, 0) + nb
        total_bytes += nb
        if fb:
            fallbacks.append(f"{p.gguf_name} {p.shape}")

    kvs = build_metadata_kv_list(cfg, name=hf_cfg.get("name", ckpt_dir.name), outtype=outtype, clsm_gate_rank=clsm_gate_rank)

    summary: dict[str, Any] = {
        "ckpt_dir": str(ckpt_dir),
        "outfile": str(outfile) if outfile else None,
        "outtype": outtype,
        "dry_run": dry_run,
        "manifest_verified": verify_manifest,
        "n_hf_tensors": total_hf_tensors,
        "n_skipped": len(skipped),
        "skipped": skipped,
        "n_gguf_tensors": len(planned_sorted),
        "type_counts": type_counts,
        "type_bytes": type_bytes,
        "estimated_tensor_bytes": total_bytes,
        "estimated_tensor_mb": round(total_bytes / (1024 * 1024), 2),
        "q8_fallbacks": fallbacks,
        "clsm_gate_rank": clsm_gate_rank,
        "n_metadata_keys": len(kvs) + 2,  # + general.architecture + tokenizer.ggml.mask_token_id
    }

    if dry_run:
        return summary

    if outfile is None:
        raise ValueError("--outfile is required unless --dry-run is specified")

    # Phase 2: stream tensors from safetensors -> GGUFWriter
    outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(path=str(outfile), arch="dspine2")
    _add_metadata_to_writer(writer, kvs)

    if target_gguf is not None:
        tgt_reader = GGUFReader(str(target_gguf), "r")
        try:
            copy_tokenizer_from_gguf(writer, tgt_reader, cfg["mask_token_id"])
        finally:
            _close_gguf_reader(tgt_reader)
            del tgt_reader
    else:
        writer.add_mask_token_id(int(cfg["mask_token_id"]))

    # Group reads per safetensors file to avoid repeated open/close
    open_files: dict[Path, SafetensorsFile] = {}
    try:
        for p in planned_sorted:
            wf = key_to_file[p.hf_name]
            sf = open_files.get(wf)
            if sf is None:
                sf = SafetensorsFile(wf)
                open_files[wf] = sf
            st_dt, arr = sf.get_array(p.hf_name)
            payload, ggml_dt, raw_shape, _fb = convert_tensor_data(st_dt, arr, p.policy, outtype)
            writer.add_tensor(p.gguf_name, payload, raw_shape=raw_shape, raw_dtype=ggml_dt)
    finally:
        for sf in open_files.values():
            sf.__exit__(None, None, None)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    summary["file_bytes"] = outfile.stat().st_size
    summary["file_mb"] = round(summary["file_bytes"] / (1024 * 1024), 2)

    if verify:
        verify_gguf(outfile, cfg, outtype, planned_sorted)
        summary["verified"] = True
    return summary


def verify_gguf(
    outfile: Path,
    cfg: dict[str, Any],
    outtype: str,
    planned: list[MappedTensor],
) -> None:
    reader = GGUFReader(str(outfile), "r")
    try:
        _verify_gguf_reader(reader, cfg, outtype, planned)
    finally:
        _close_gguf_reader(reader)
        del reader


def _verify_gguf_reader(
    reader: GGUFReader,
    cfg: dict[str, Any],
    outtype: str,
    planned: list[MappedTensor],
) -> None:

    def get_val(k: str) -> Any:
        f = reader.fields.get(k)
        if f is None:
            raise AssertionError(f"Missing GGUF KV: {k}")
        return gguf_reader_copy_value(f)[0]

    assert get_val("general.architecture") == "dspine2"
    assert int(get_val("dspine2.block_count")) == cfg["num_hidden_layers"]
    assert int(get_val("dspine2.embedding_length")) == cfg["hidden_size"]
    assert int(get_val("dspine2.feed_forward_length")) == cfg["dense_intermediate_size"]
    assert int(get_val("dspine2.block_size")) == cfg["block_size"]
    assert int(get_val("dspine2.num_proposals")) == cfg["num_proposals"]
    assert int(get_val("dspine2.rope.dimension_count")) == cfg["qsa_rotary_dim"]
    assert list(get_val("dspine2.target_layers")) == cfg["target_layer_ids"]
    assert list(get_val("dspine2.qsa_target_layers")) == cfg["qsa_target_layers"]
    assert list(get_val("dspine2.gdn_layer_map")) == cfg["gdn_layer_map"]
    assert list(get_val("dspine2.gdn_modes")) == cfg["gdn_modes"]
    assert int(get_val("dspine2.qsp.core_k")) == cfg["qsp_core_k"]
    assert int(get_val("dspine2.qsp.num_clusters")) == cfg["qsp_num_clusters"]
    assert int(get_val("dspine2.qsp.cluster_cap")) == cfg["qsp_cluster_cap"]
    assert int(get_val("dspine2.qsp.top_clusters")) == cfg["qsp_top_clusters"]
    assert int(get_val("dspine2.qsp.num_heads")) == cfg["qsp_num_heads"]
    assert int(get_val("dspine2.tail.num_heads")) == cfg["tail_num_heads"]
    assert int(get_val("tokenizer.ggml.mask_token_id")) == cfg["mask_token_id"]

    tmap = {t.name: t for t in reader.tensors}
    assert len(tmap) == len(planned), f"GGUF tensor count {len(tmap)} != planned {len(planned)}"

    for p in planned:
        assert p.gguf_name in tmap, f"Missing tensor in GGUF: {p.gguf_name}"
        t = tmap[p.gguf_name]
        exp_dt, exp_nb, _fb = resolve_ggml_dtype_and_nbytes(p.policy, p.shape, outtype)
        got_dt = GGMLQuantizationType(t.tensor_type)
        assert got_dt == exp_dt, f"{p.gguf_name}: got dtype {got_dt.name} != expected {exp_dt.name}"
        # GGUFReader reports tensor shape reversed (ne0 = innermost dim)
        expected_ggml_shape = tuple(reversed(p.shape))
        got_shape = tuple(int(x) for x in t.shape)
        assert got_shape == expected_ggml_shape, (
            f"{p.gguf_name}: got ggml shape {got_shape} != expected {expected_ggml_shape}"
        )
        assert int(t.data.nbytes) == exp_nb, (
            f"{p.gguf_name}: got {t.data.nbytes} bytes != expected {exp_nb}"
        )


# ---------------------------------------------------------------------------
# Synthetic tiny fixture & self-test
# ---------------------------------------------------------------------------

def make_synthetic_dspine2_hf(
    out_dir: Path,
    rng: np.random.Generator,
    *,
    H: int = 128,
    V: int = 512,
    n_layers: int = 5,
    n_ff: int = 256,
    n_qh: int = 4,
    n_kvh: int = 2,
    qsa_hd: int = 64,
    qsa_rot: int = 16,
    gdn_hk: int = 4,
    gdn_hv: int = 8,
    gdn_hd: int = 32,
    clsm_gate_rank: int = 32,
    qsp_core_k: int = 64,
    qsp_num_clusters: int = 16,
    qsp_cluster_cap: int = 8,
    qsp_top_clusters: int = 2,
    qsp_trans_rank: int = 32,
    qsp_spine_dim: int = 64,
    qsp_num_heads: int = 4,
    tail_ff: int = 128,
    tail_nh: int = 4,
    aux_rank: int = 32,
    ctx_slot_rank: int = 32,
    o_adapt_rank: int = 32,
    innov_rank: int = 32,
    conv_group_size: int = 16,
    block_size: int = 8,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    num_proposals = block_size - 1
    n_snd = num_proposals - 1
    gdn_modes = ["none", "none", "readonly", "inblock_wy", "inblock_wy"][:n_layers]
    gdn_map = [None, None, 34, 34, 38][:n_layers]
    target_layers = [19, 23, 27, 31, 35]
    qsa_layers = [23, 27, 31, 35, 39][:n_layers]

    hf_cfg: dict[str, Any] = {
        "architectures": ["Qwen4DSpine2DraftModel"],
        "model_type": "qwen3",
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "hidden_size": H,
        "vocab_size": V,
        "draft_vocab_size": V,
        "max_position_embeddings": 1048576,
        "num_hidden_layers": n_layers,
        "intermediate_size": n_ff,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "has_embed_tokens": False,
        "num_attention_heads": n_qh,
        "num_key_value_heads": n_kvh,
        "head_dim": qsa_hd,
        "rope_theta": 10000000,
        "partial_rotary_factor": qsa_rot / qsa_hd,
        "is_causal": True,
        "block_size": block_size,
        "num_proposals": num_proposals,
        "torch_dtype": "bfloat16",
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": target_layers,
            "num_target_layers": 40,
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": conv_group_size,
            "zero_draft_kv": True,
        },
        "dspine2_config": {
            "version": 2,
            "source_arm": "M3_clsm_qsp_nolex",
            "block_size": block_size,
            "num_proposals": num_proposals,
            "target_layer_ids": target_layers,
            "qsa_target_layers": qsa_layers,
            "qsa_head_dim": qsa_hd,
            "qsa_rotary_dim": qsa_rot,
            "qsa_num_heads": n_qh,
            "qsa_num_kv_heads": n_kvh,
            "qsa_use_qo_adapter": True,
            "use_sublayer_conv": True,
            "conv_kernel_size": 2,
            "conv_group_size": conv_group_size,
            "aux_fusion_rank": aux_rank,
            "ctx_slot_rank": ctx_slot_rank,
            "enable_clsm_gdn": True,
            "gdn_layer_map": gdn_map,
            "gdn_modes": gdn_modes,
            "gdn_num_k_heads": gdn_hk,
            "gdn_num_v_heads": gdn_hv,
            "gdn_head_dim": gdn_hd,
            "gdn_use_conv_silu": True,
            "clsm_use_sink_gate": True,
            "enable_qsp_bridge": True,
            "qsp_core_k": qsp_core_k,
            "qsp_num_clusters": qsp_num_clusters,
            "qsp_cluster_cap": qsp_cluster_cap,
            "qsp_top_clusters": qsp_top_clusters,
            "qsp_translator_rank": qsp_trans_rank,
            "qsp_spine_dim": qsp_spine_dim,
            "qsp_num_heads": qsp_num_heads,
            "qsp_enable_dynamic_clusters": True,
            "qsp_enable_query_steer": True,
            "qsp_enable_tail_innovation": True,
            "tail_mode": "causal_dual",
            "tail_intermediate_size": tail_ff,
            "tail_num_heads": tail_nh,
            "k_sel": 64,
            "w_loc": 16,
            "pass1_topk_cand": 32,
        },
    }

    def bf(shape: tuple[int, ...], std: float = 0.02) -> tuple[str, np.ndarray]:
        return ("BF16", f32_to_bf16_u16(rng.normal(0.0, std, shape).astype(np.float32)))

    def f32(shape: tuple[int, ...], val: float | None = None, std: float = 0.02) -> tuple[str, np.ndarray]:
        if val is not None:
            return ("F32", np.full(shape, val, dtype=np.float32))
        return ("F32", rng.normal(0.0, std, shape).astype(np.float32))

    sd: dict[str, tuple[str, np.ndarray]] = {}
    for i in range(len(target_layers)):
        sd[f"aux_fusion.norms.{i}.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32) + rng.normal(0, 0.01, H).astype(np.float32)))
    sd["aux_fusion.down.weight"] = bf((aux_rank, 5 * H))
    sd["aux_fusion.up.weight"] = bf((H, aux_rank))

    sd["mtp_slot0.enorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["mtp_slot0.hnorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["mtp_slot0.eh_proj.weight"] = bf((H, 2 * H))
    sd["mtp_slot0.gate"] = f32((H,), std=0.1)

    sd["slot_init.enorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["slot_init.hnorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["slot_init.down.weight"] = bf((n_snd * ctx_slot_rank, 2 * H))
    sd["slot_init.up"] = bf((n_snd, ctx_slot_rank, H))
    sd["slot_init.slot_embed"] = bf((n_snd, H))

    sd["context_proj.weight"] = bf((H, 6 * H))
    sd["context_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["layer_fusion_weights"] = f32((n_layers, 6), std=0.1)
    sd["norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))

    n_conv_groups = H // conv_group_size
    k_dim_gdn = gdn_hk * gdn_hd
    v_dim_gdn = gdn_hv * gdn_hd

    for li in range(n_layers):
        p = f"layers.{li}"
        sd[f"{p}.input_layernorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
        sd[f"{p}.post_attention_layernorm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
        sd[f"{p}.ctx_inject_proj.weight"] = bf((H, H))
        sd[f"{p}.ctx_inject_gate"] = f32((H,), std=0.1)

        sd[f"{p}.attn_conv.base_kernel"] = bf((2, 2, H), std=0.05)
        sd[f"{p}.attn_conv.kernel_projection.weight"] = bf((4 * n_conv_groups, H))
        sd[f"{p}.mlp_conv.base_kernel"] = bf((2, 2, H), std=0.05)
        sd[f"{p}.mlp_conv.kernel_projection.weight"] = bf((4 * n_conv_groups, H))

        sd[f"{p}.qsa_reader.q_proj.weight"] = bf((n_qh * 2 * qsa_hd, H))
        sd[f"{p}.qsa_reader.k_proj.weight"] = bf((n_kvh * qsa_hd, H))
        sd[f"{p}.qsa_reader.v_proj.weight"] = bf((n_kvh * qsa_hd, H))
        sd[f"{p}.qsa_reader.o_proj.weight"] = bf((H, n_qh * qsa_hd))
        sd[f"{p}.qsa_reader.q_norm.weight"] = f32((qsa_hd,), std=0.01)   # zero-centered (1 + w)
        sd[f"{p}.qsa_reader.k_norm.weight"] = f32((qsa_hd,), std=0.01)   # zero-centered (1 + w)
        sd[f"{p}.qsa_reader.q_scale"] = f32((n_qh, qsa_hd), std=0.01)    # zero-centered (1 + s)
        sd[f"{p}.qsa_reader.sink_logits"] = f32((n_qh,), std=0.5)
        sd[f"{p}.qsa_reader.o_adapt_down.weight"] = bf((o_adapt_rank, H))
        sd[f"{p}.qsa_reader.o_adapt_up.weight"] = bf((H, o_adapt_rank))

        sd[f"{p}.mlp.gate_proj.weight"] = bf((n_ff, H))
        sd[f"{p}.mlp.up_proj.weight"] = bf((n_ff, H))
        sd[f"{p}.mlp.down_proj.weight"] = bf((H, n_ff))

        gm = gdn_modes[li]
        if gm in ("readonly", "inblock_wy"):
            sd[f"{p}.gdn_reader.q_proj.weight"] = bf((k_dim_gdn, H))
            sd[f"{p}.gdn_reader.in_proj_z.weight"] = bf((v_dim_gdn, H))
            sd[f"{p}.gdn_reader.out_proj.weight"] = bf((H, v_dim_gdn))
            sd[f"{p}.gdn_reader.conv_q_weight"] = bf((k_dim_gdn, 4), std=0.1)
            sd[f"{p}.gdn_reader.norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(gdn_hd, np.float32)))
            sd[f"{p}.clsm_gate.base_scale"] = f32((H,), val=0.15)
            sd[f"{p}.clsm_gate.h_down.weight"] = bf((clsm_gate_rank, H))
            sd[f"{p}.clsm_gate.s_down.weight"] = f32((clsm_gate_rank, 2 * n_qh), std=0.05)
            sd[f"{p}.clsm_gate.s_down.bias"] = f32((clsm_gate_rank,), std=0.02)
            sd[f"{p}.clsm_gate.gate_up.weight"] = bf((H, clsm_gate_rank))
        if gm == "inblock_wy":
            sd[f"{p}.gdn_reader.kv_proj.weight"] = bf((k_dim_gdn + v_dim_gdn, H))
            sd[f"{p}.gdn_reader.conv_kv_weight"] = bf((k_dim_gdn + v_dim_gdn, 4), std=0.1)
            sd[f"{p}.gdn_reader.in_proj_a.weight"] = bf((gdn_hv, H))
            sd[f"{p}.gdn_reader.in_proj_b.weight"] = bf((gdn_hv, H))
            sd[f"{p}.gdn_reader.dt_bias"] = f32((gdn_hv,), std=0.1)
            sd[f"{p}.gdn_reader.A_log"] = f32((gdn_hv,), val=-1.0)

    # QSP-Bridge
    core_ids = np.sort(rng.choice(V, size=qsp_core_k, replace=False).astype(np.int64))
    core_set = set(core_ids.tolist())
    non_core = [t for t in range(V) if t not in core_set]
    cluster_ids = rng.choice(V, size=(qsp_num_clusters, qsp_cluster_cap), replace=True).astype(np.int32)
    cluster_valid = np.ones((qsp_num_clusters, qsp_cluster_cap), dtype=np.bool_)
    cluster_novel = np.isin(cluster_ids, non_core)
    # Include training-only tensor to test skip logic
    sd["bridge.token_to_cluster"] = ("I32", rng.integers(0, qsp_num_clusters, size=(V,), dtype=np.int32))
    sd["bridge.core_ids"] = ("I64", core_ids)
    cu = rng.normal(0.0, 1.0, (qsp_num_clusters, H)).astype(np.float32)
    cu /= np.linalg.norm(cu, axis=-1, keepdims=True) + 1e-8
    sd["bridge.centroids_unit"] = ("BF16", f32_to_bf16_u16(cu))
    sd["bridge.centroids_raw"] = bf((qsp_num_clusters, H), std=0.1)
    sd["bridge.cluster_token_ids"] = ("I32", cluster_ids)
    sd["bridge.cluster_valid_mask"] = ("BOOL", cluster_valid)
    sd["bridge.cluster_is_novel"] = ("BOOL", cluster_novel)

    n_hops = n_layers - 1
    for hop in range(n_hops):
        sd[f"bridge.read_norms.{hop}.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
        sd[f"bridge.read_gate.{hop}.weight"] = bf((qsp_trans_rank, H))
        sd[f"bridge.read_down.{hop}.weight"] = bf((qsp_trans_rank, H))
        sd[f"bridge.read_up.{hop}.weight"] = bf((H, qsp_trans_rank))
        sd[f"bridge.cluster_routers.{hop}.weight"] = bf((qsp_num_clusters, H))
        sd[f"bridge.emb_norms.{hop}.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
        sd[f"bridge.state_norms.{hop}.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
        sd[f"bridge.ctx_mods.{hop}.weight"] = bf((qsp_spine_dim, H))
        sd[f"bridge.steer_e_projs.{hop}.weight"] = bf((qsp_spine_dim, H))
        sd[f"bridge.steer_out_projs.{hop}.weight"] = bf((H, 2 * qsp_spine_dim))
        sd[f"bridge.write_projs.{hop}.weight"] = bf((H, qsp_spine_dim))

    sd["bridge.pfx_q.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.pfx_k.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.pfx_v.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.adj_v.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.gate_q.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.gate_e.weight"] = bf((qsp_spine_dim, H))
    sd["bridge.raw_inv_temp"] = f32((n_hops,), std=0.5)
    sd["bridge.write_scales"] = f32((n_hops,), val=0.2)
    sd["bridge.steer_scales"] = f32((n_hops,), val=0.1)
    sd["bridge.read_res_scales"] = f32((n_hops,), val=0.3)
    sd["bridge.gate_biases"] = f32((n_hops, qsp_spine_dim), std=0.1)
    sd["bridge.rec_gate_biases"] = f32((n_hops - 1, qsp_spine_dim), std=0.1)
    sd["bridge.innov_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["bridge.spine_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(qsp_spine_dim, np.float32)))
    sd["bridge.innov_down.weight"] = bf((innov_rank, H + qsp_spine_dim))
    sd["bridge.innov_up.weight"] = bf((H, innov_rank))

    # CausalTailCorrector
    sd["tail_corrector.h_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["tail_corrector.embed_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["tail_corrector.lm_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["tail_corrector.gate_proj.weight"] = bf((tail_ff, 3 * H))
    sd["tail_corrector.up_proj.weight"] = bf((tail_ff, 3 * H))
    sd["tail_corrector.down_proj.weight"] = bf((H, tail_ff))
    sd["tail_corrector.pfx_norm.weight"] = ("BF16", f32_to_bf16_u16(np.ones(H, np.float32)))
    sd["tail_corrector.pfx_q.weight"] = bf((H, H))
    sd["tail_corrector.pfx_k.weight"] = bf((H, H))
    sd["tail_corrector.pfx_v.weight"] = bf((H, H))
    sd["tail_corrector.pfx_o.weight"] = bf((H, H))

    st_path = out_dir / "model.safetensors"
    write_safetensors(st_path, sd, metadata={"format": "pt", "arch": "Qwen4DSpine2DraftModel"})
    (out_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2) + "\n", encoding="utf-8")
    sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    manifest = {
        "source_ckpt": "synthetic_test.pt",
        "safetensors_sha256": sha,
        "safetensors_bytes": st_path.stat().st_size,
        "num_tensors": len(sd),
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return hf_cfg


def run_self_test() -> int:
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="dspine2_conv_test_") as td:
        tmp = Path(td)
        hf_dir = tmp / "dspine2_hf"
        make_synthetic_dspine2_hf(hf_dir, rng)

        # 1. Dry-run + manifest check
        r_dry = convert_dspine2(hf_dir, outtype="q8_0", dry_run=True, verify_manifest=True)
        assert r_dry["n_skipped"] == 1 and r_dry["skipped"] == ["bridge.token_to_cluster"]
        assert r_dry["manifest_verified"] is True
        assert r_dry["q8_fallbacks"] == [], f"Unexpected Q8 fallbacks: {r_dry['q8_fallbacks']}"

        # 2. BF16 conversion + GGUFReader verification
        bf16_path = tmp / "dspine2_bf16.gguf"
        r_bf16 = convert_dspine2(hf_dir, outfile=bf16_path, outtype="bf16", verify_manifest=True, verify=True)
        assert r_bf16["verified"] is True

        # 3. Q8_0 conversion + GGUFReader verification + numerical round-trip check
        q8_path = tmp / "dspine2_q8_0.gguf"
        r_q8 = convert_dspine2(hf_dir, outfile=q8_path, outtype="q8_0", verify_manifest=True, verify=True)
        assert r_q8["verified"] is True
        assert r_q8["file_bytes"] < r_bf16["file_bytes"]

        # Verify Q8_0 weight accuracy against original safetensors
        with SafetensorsFile(hf_dir / "model.safetensors") as sf:
            orig_dt, orig_arr = sf.get_array("layers.0.mlp.gate_proj.weight")
            orig_f32 = to_f32(orig_dt, orig_arr)
        qr = GGUFReader(str(q8_path), "r")
        tmap = {t.name: t for t in qr.tensors}
        t_gate = tmap["blk.0.ffn_gate.weight"]
        deq_gate = dequantize_q8_0(t_gate.data, orig_f32.shape)
        max_abs_err = float(np.max(np.abs(deq_gate - orig_f32)))
        rel_l2_err = float(np.linalg.norm(deq_gate - orig_f32) / (np.linalg.norm(orig_f32) + 1e-12))
        assert max_abs_err < 1e-3, f"Q8_0 max_abs_err too high: {max_abs_err}"
        assert rel_l2_err < 0.02, f"Q8_0 rel_l2_err too high: {rel_l2_err}"

        # Verify exact integer/mask buffer preservation
        assert int(GGMLQuantizationType(tmap["qsp.core_ids"].tensor_type)) == int(GGMLQuantizationType.I32)
        assert int(GGMLQuantizationType(tmap["qsp.cluster_token_ids"].tensor_type)) == int(GGMLQuantizationType.I32)
        assert int(GGMLQuantizationType(tmap["qsp.cluster_valid_mask"].tensor_type)) == int(GGMLQuantizationType.I8)
        assert int(GGMLQuantizationType(tmap["qsp.cluster_is_novel"].tensor_type)) == int(GGMLQuantizationType.I8)
        _close_gguf_reader(qr)
        del t_gate, tmap, qr

        print("convert_dspine2_to_gguf --self-test PASSED!")
        print("  dry_run :", json.dumps({k: r_dry[k] for k in ("n_hf_tensors", "n_gguf_tensors", "n_skipped", "type_counts", "estimated_tensor_mb")}))
        print("  bf16    :", json.dumps({k: r_bf16[k] for k in ("file_bytes", "type_counts", "verified")}))
        print("  q8_0    :", json.dumps({k: r_q8[k] for k in ("file_bytes", "type_counts", "verified")}))
        print(f"  q8_0 blk.0.ffn_gate error: max_abs={max_abs_err:.6e}, rel_l2={rel_l2_err:.6e}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", type=Path, help="HF directory containing config.json and model.safetensors")
    ap.add_argument("--weights", default="", help="Optional explicit safetensors path or glob")
    ap.add_argument("--outfile", type=Path, default=None, help="Output GGUF file path")
    ap.add_argument("--outtype", choices=["bf16", "q8_0", "f16", "f32"], default="bf16")
    ap.add_argument("--target-gguf", type=Path, default=None, help="Optional target GGUF to copy tokenizer.* metadata from")
    ap.add_argument("--gguf-py", default="", help="Optional path to gguf-py directory")
    ap.add_argument("--dry-run", action="store_true", help="Validate config/tensors and print conversion plan without writing GGUF")
    ap.add_argument("--verify-manifest", action="store_true", help="Verify model.safetensors against export_manifest.json (SHA256/size/count)")
    ap.add_argument("--no-verify", action="store_true", help="Skip GGUFReader post-write verification")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip tests (bf16 + q8_0 + dry-run + manifest)")
    args = ap.parse_args()

    if args.gguf_py:
        _ensure_gguf_importable(args.gguf_py)

    if args.self_test:
        return run_self_test()
    if not args.ckpt_dir:
        ap.error("--ckpt-dir is required (unless --self-test)")
    if not args.dry_run and args.outfile is None:
        ap.error("--outfile is required (unless --dry-run or --self-test)")

    res = convert_dspine2(
        ckpt_dir=args.ckpt_dir,
        weights_arg=args.weights,
        outfile=args.outfile,
        outtype=args.outtype,
        target_gguf=args.target_gguf,
        dry_run=args.dry_run,
        verify_manifest=args.verify_manifest,
        verify=not args.no_verify,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
