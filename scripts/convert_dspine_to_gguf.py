#!/usr/bin/env python3
"""
Standalone offline DSpine -> GGUF converter (no PyTorch or safetensors package required).

Supports BOTH:
  - SpecForge DSpineDraftModel checkpoints (transfer_codes, transfer_ready, injection.*)
  - Tencent HF selected_prefix_code_bridge checkpoints (model.selected_prefix_bridge.*)

Features:
  - Pure-Python safetensors reader/writer (BF16, F16, F32, I64, I32, U8, BOOL).
  - Copies all tokenizer.* metadata verbatim from --target-gguf and sets tokenizer.ggml.mask_token_id.
  - Optional --splice-fr65k <ids.bin> --target-gguf <trunk.gguf> to embed d2t (I64) and cut
    output.weight rows directly from the target GGUF, preserving exact raw quantized bytes & dtype.
  - Auto-detects exact target layer tap convention (post_wres_read -> offset 0, standard HF -> +1).
  - Verifies the written GGUF via gguf.GGUFReader.
  - --self-test runs synthetic round-trip tests for SpecForge, FR65k-spliced, and Tencent HF exports.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo gguf-py is importable when invoked from anywhere
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-Python safetensors reader / writer
# ---------------------------------------------------------------------------

_ST_DTYPES: dict[str, tuple[str, int]] = {
    "BOOL": ("bool", 1),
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
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 -> BF16 (stored as uint16)."""
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding_bias) >> 16).astype(np.uint16)


class SafetensorsFile:
    """Minimal zero-dependency safetensors reader."""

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
        self.keys = [k for k in self.header.keys() if k != "__metadata__"]

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._fp.close()

    def get_raw(self, key: str) -> tuple[str, list[int], bytes]:
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        self._fp.seek(self.data_offset + start)
        data = self._fp.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"Truncated tensor {key!r} in {self.path}")
        return dtype, shape, data

    def get_array(self, key: str) -> tuple[str, np.ndarray]:
        dtype, shape, data = self.get_raw(key)
        if dtype not in _ST_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {key!r}")
        if dtype == "BF16":
            arr = np.frombuffer(data, dtype="<u2").copy().reshape(shape)
            return "BF16", arr
        np_dt = np.bool_ if dtype == "BOOL" else np.dtype("<" + _ST_DTYPES[dtype][0])
        arr = np.frombuffer(data, dtype=np_dt).copy().reshape(shape)
        return dtype, arr


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Minimal zero-dependency safetensors writer (for --self-test and parity harness)."""
    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (st_dtype, arr) in tensors.items():
        if st_dtype == "BF16":
            if arr.dtype == np.uint16:
                raw = arr.astype("<u2", copy=False).tobytes()
            else:
                raw = f32_to_bf16_u16(arr).astype("<u2", copy=False).tobytes()
        else:
            np_dt = np.dtype(_ST_DTYPES[st_dtype][0])
            if np_dt.itemsize > 1:
                np_dt = np_dt.newbyteorder("<")
            raw = np.asarray(arr, dtype=np_dt).tobytes()
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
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
# Tensor dtype conversion helpers
# ---------------------------------------------------------------------------

def to_f32(st_dtype: str, arr: np.ndarray) -> np.ndarray:
    if st_dtype == "BF16":
        return bf16_to_f32(arr)
    return arr.astype(np.float32, copy=False)


def convert_tensor_for_gguf(st_dtype: str, arr: np.ndarray, outtype: str, force_f32: bool = False) -> tuple[np.ndarray, GGMLQuantizationType]:
    """Convert a row-major tensor into numpy array + GGMLQuantizationType ready for GGUFWriter.add_tensor."""
    if force_f32 or outtype == "f32":
        return to_f32(st_dtype, arr).astype(np.float32, copy=False), GGMLQuantizationType.F32
    if outtype == "bf16":
        if st_dtype == "BF16":
            return np.asarray(arr, dtype=np.uint16), GGMLQuantizationType.BF16
        return f32_to_bf16_u16(to_f32(st_dtype, arr)), GGMLQuantizationType.BF16
    if outtype == "f16":
        return to_f32(st_dtype, arr).astype(np.float16), GGMLQuantizationType.F16
    raise ValueError(f"Unsupported outtype: {outtype}")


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


def copy_tokenizer_from_gguf(writer: GGUFWriter, reader: GGUFReader, mask_token_id: int | None) -> None:
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id" and mask_token_id is not None:
            continue
        vtype = field.types[0]
        val, sub = gguf_reader_copy_value(field)
        writer.add_key_value(key, val, vtype, sub_type=sub)
    if mask_token_id is not None:
        writer.add_mask_token_id(int(mask_token_id))


def read_fr65k_ids(path: Path, vocab_size: int) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) == 0:
        raise ValueError(f"FR65k vocab file is empty: {path}")
    # Auto-detect int32 vs int64 (most Valinor *.bin files are int32; support int64 cleanly too)
    if len(raw) % 4 != 0:
        raise ValueError(f"FR65k vocab file size ({len(raw)}) is not a multiple of 4 bytes")
    ids32 = np.frombuffer(raw, dtype="<i4")
    if len(raw) % 8 == 0:
        # Heuristic: if interpreting as i32 has zero-valued odd entries (classic little-endian i64), treat as i64
        n_pairs = len(ids32) // 2
        if n_pairs > 0 and np.all(ids32[1::2] == 0) and np.any(ids32[0::2] > 0):
            ids = np.frombuffer(raw, dtype="<i8").astype(np.int64)
        else:
            ids = ids32.astype(np.int64)
    else:
        ids = ids32.astype(np.int64)
    if np.any(ids < 0) or np.any(ids >= vocab_size):
        raise ValueError(f"FR65k IDs out of bounds [0, {vocab_size}): min={ids.min()}, max={ids.max()}")
    if np.unique(ids).size != ids.size:
        raise ValueError("FR65k vocab file contains duplicate token IDs")
    return np.sort(ids)


def slice_target_output_rows(reader: GGUFReader, ids: np.ndarray, expected_n_embd: int, expected_vocab: int) -> tuple[np.ndarray, GGMLQuantizationType, tuple[int, ...]]:
    """Slice raw quantized rows from target GGUF's output.weight without dequantizing."""
    target_t = None
    for t in reader.tensors:
        if t.name == "output.weight":
            target_t = t
            break
    if target_t is None:
        raise ValueError("Target GGUF does not contain 'output.weight'")
    ne0 = int(target_t.shape[0])
    ne1 = int(target_t.shape[1])
    if ne0 != expected_n_embd or ne1 != expected_vocab:
        raise ValueError(f"Target output.weight shape [{ne0}, {ne1}] != expected [{expected_n_embd}, {expected_vocab}]")
    row_bytes = int(target_t.data.nbytes) // ne1
    if row_bytes * ne1 != int(target_t.data.nbytes):
        raise ValueError("Target output.weight byte size is not divisible by vocab rows")
    raw_2d = target_t.data.view(np.uint8).reshape(ne1, row_bytes)
    cut_2d = np.ascontiguousarray(raw_2d[ids])
    # gguf-py expects raw quantized tensors shaped as (n_rows, row_bytes) when dtype is quantized,
    # or exact dtype array for F32/F16/BF16.
    tt = GGMLQuantizationType(target_t.tensor_type)
    if tt == GGMLQuantizationType.F32:
        return cut_2d.view(np.float32).reshape(len(ids), ne0), tt, (len(ids), ne0)
    if tt == GGMLQuantizationType.F16:
        return cut_2d.view(np.float16).reshape(len(ids), ne0), tt, (len(ids), ne0)
    if tt == GGMLQuantizationType.BF16:
        return cut_2d.view(np.uint16).reshape(len(ids), ne0), tt, (len(ids), ne0)
    return cut_2d, tt, (len(ids), ne0)


# ---------------------------------------------------------------------------
# Key normalization (SpecForge + Tencent HF -> GGUF names)
# ---------------------------------------------------------------------------

def detect_checkpoint_kind(hparams: dict[str, Any], keys: list[str]) -> str:
    if "selected_prefix_code_bridge" in hparams.get("dflash_config", {}) or any(
        k.startswith("model.selected_prefix_bridge.") or k.startswith("selected_prefix_bridge.") for k in keys
    ):
        return "tencent"
    if "dspine_config" in hparams or "DSpineDraftModel" in (hparams.get("architectures") or []) or any(
        k.startswith("injection.") or k.startswith("model.injection.") or k in ("transfer_codes", "model.transfer_codes") for k in keys
    ):
        return "specforge"
    raise ValueError("Could not detect DSpine checkpoint format (expected SpecForge or Tencent HF keys)")


def resolve_target_layers_offset(hparams: dict[str, Any], ckpt_dir: Path, mode: str) -> int:
    if mode in ("0", "1"):
        return int(mode)
    tap_point = hparams.get("tap_point") or hparams.get("dflash_config", {}).get("tap_point")
    if tap_point is None:
        meta_path = ckpt_dir / "pipeline_meta.json"
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                tap_point = json.load(f).get("tap_point")
    if tap_point in ("post_wres_read", "layer_input", "exact"):
        return 0
    return 1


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
        wmap = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]
        return [ckpt_dir / fn for fn in sorted(set(wmap.values()))]
    single = ckpt_dir / "model.safetensors"
    if single.is_file():
        return [single]
    ckpts = sorted(ckpt_dir.glob("model-*.safetensors"))
    if ckpts:
        return [ckpts[-1]]
    raise FileNotFoundError(f"No .safetensors weights found in {ckpt_dir}")


def map_layer_backbone_key(rel: str) -> tuple[int, str] | None:
    m = re.match(r"^layers\.(\d+)\.(.+)$", rel)
    if not m:
        return None
    bid = int(m.group(1))
    sub = m.group(2)
    table = {
        "input_layernorm.weight":          f"blk.{bid}.attn_norm.weight",
        "post_attention_layernorm.weight": f"blk.{bid}.ffn_norm.weight",
        "self_attn.q_proj.weight":         f"blk.{bid}.attn_q.weight",
        "self_attn.k_proj.weight":         f"blk.{bid}.attn_k.weight",
        "self_attn.v_proj.weight":         f"blk.{bid}.attn_v.weight",
        "self_attn.o_proj.weight":         f"blk.{bid}.attn_output.weight",
        "self_attn.q_norm.weight":         f"blk.{bid}.attn_q_norm.weight",
        "self_attn.k_norm.weight":         f"blk.{bid}.attn_k_norm.weight",
        "mlp.gate_proj.weight":            f"blk.{bid}.ffn_gate.weight",
        "mlp.up_proj.weight":              f"blk.{bid}.ffn_up.weight",
        "mlp.down_proj.weight":            f"blk.{bid}.ffn_down.weight",
    }
    if sub in table:
        return bid, table[sub]
    return None


def validate_and_convert(
    ckpt_dir: Path,
    weights_arg: str,
    outfile: Path,
    outtype: str = "bf16",
    target_gguf: Path | None = None,
    splice_fr65k: Path | None = None,
    target_layers_offset: str = "auto",
    verify: bool = True,
) -> dict[str, Any]:
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt_dir}")
    hparams = json.load(open(cfg_path, "r", encoding="utf-8"))

    weight_files = find_weights_files(ckpt_dir, weights_arg)
    raw_tensors: dict[str, tuple[str, np.ndarray]] = {}
    for wf in weight_files:
        with SafetensorsFile(wf) as sf:
            for k in sf.keys:
                raw_tensors[k] = sf.get_array(k)

    kind = detect_checkpoint_kind(hparams, list(raw_tensors.keys()))
    dflash_cfg = hparams.get("dflash_config", {})
    n_layer = int(hparams["num_hidden_layers"])
    n_embd = int(hparams["hidden_size"])
    n_ff = int(hparams["intermediate_size"])
    n_head = int(hparams["num_attention_heads"])
    n_head_kv = int(hparams.get("num_key_value_heads", n_head))
    head_dim = int(hparams.get("head_dim", n_embd // n_head))
    vocab_size = int(hparams["vocab_size"])
    ctx_len = int(hparams.get("max_position_embeddings", 65536))
    rms_eps = float(hparams.get("rms_norm_eps", 1e-6))
    rope_theta = float(hparams.get("rope_theta", (hparams.get("rope_parameters") or {}).get("rope_theta", 1e6)))
    block_size = int(dflash_cfg.get("block_size", hparams.get("block_size", 8)))
    mask_token_id = dflash_cfg.get("mask_token_id", hparams.get("mask_token_id"))
    raw_taps = list(dflash_cfg.get("target_layer_ids", hparams.get("target_layer_ids", [])))
    if not raw_taps:
        raise ValueError("DSpine config missing target_layer_ids")
    offset = resolve_target_layers_offset(hparams, ckpt_dir, target_layers_offset)
    target_layers = [int(i) + offset for i in raw_taps]

    if kind == "specforge":
        if hparams.get("is_causal") is False:
            raise ValueError("DSpine requires causal attention (is_causal=True)")
        top_k = int((hparams.get("dspine_config") or {}).get("top_k", 16))
    else:
        if dflash_cfg.get("selected_prefix_terminal", True) or dflash_cfg.get("selected_prefix_terminal_residual_rank", 0):
            raise ValueError("DSpine: only terminal-disabled code bridges are supported")
        if dflash_cfg.get("selected_prefix_feature_write_mode") != "independent" or dflash_cfg.get("selected_prefix_feature_writes") is not True:
            raise ValueError("DSpine: only independent learned feature writes are supported")
        if not dflash_cfg.get("draft_block_causal") or not hparams.get("is_causal", True):
            raise ValueError("DSpine: the draft block must be causal")
        if dflash_cfg.get("selected_prefix_feature_next_token_rows", False):
            raise ValueError("DSpine: next-token rows are not supported")
        if list(dflash_cfg.get("selected_prefix_feature_layers", [])) != list(range(1, n_layer + 1)):
            raise ValueError("DSpine: every draft layer must carry a bridge write")
        second = hparams.get("code_bridge_second_pass", {})
        if second.get("mode") != "serial_table" or int(second.get("first_exact", -1)) != n_layer - 1:
            raise ValueError("DSpine: only serial_table refinement of the last write is supported")
        top_k = int(second["head_topk"])
        refine = dflash_cfg.get("selected_prefix_last_write_refine")
        if refine is not None and (refine.get("kind") != "exact_sender" or int(refine.get("head_topk", top_k)) != top_k):
            raise ValueError("DSpine: unsupported selected_prefix_last_write_refine")

    if top_k < 2 or top_k * (top_k + 1) > n_embd:
        raise ValueError(f"DSpine: top_k={top_k} does not fit hidden_size={n_embd}")
    if block_size < 2:
        raise ValueError(f"DSpine: block_size={block_size} must be >= 2")

    # Map checkpoint keys -> GGUF tensors
    mapped: dict[str, tuple[str, np.ndarray, bool]] = {}  # gguf_name -> (st_dtype, array, force_f32)
    for orig_key, (st_dt, arr) in raw_tensors.items():
        rel = orig_key[len("model."):] if orig_key.startswith("model.") else orig_key

        # Common DFlash backbone tensors
        if rel == "fc.weight":
            mapped["fc.weight"] = (st_dt, arr, False)
            continue
        if rel == "hidden_norm.weight":
            mapped["enc.output_norm.weight"] = (st_dt, arr, True)
            continue
        if rel == "norm.weight":
            mapped["output_norm.weight"] = (st_dt, arr, True)
            continue
        if rel == "embed_tokens.weight":
            mapped["token_embd.weight"] = (st_dt, arr, False)
            continue
        if rel == "lm_head.weight":
            if splice_fr65k is None:
                mapped["output.weight"] = (st_dt, arr, False)
            continue

        blk_res = map_layer_backbone_key(rel)
        if blk_res is not None:
            _bid, gname = blk_res
            is_norm = gname.endswith("_norm.weight")
            mapped[gname] = (st_dt, arr, is_norm)
            continue

        # SpecForge keys
        if rel == "transfer_ready":
            val = bool(np.asarray(arr).item())
            if not val:
                raise ValueError("DSpine: SpecForge checkpoint has transfer_ready=False")
            continue
        if rel == "transfer_codes":
            mapped["dspine_codebook.weight"] = (st_dt, arr, False)
            continue
        if rel == "injection.receiver_gate.weight":
            mapped["dspine_gate.weight"] = (st_dt, arr, False)
            continue
        if rel == "injection.bias":
            mapped["dspine_gate.bias"] = (st_dt, arr, True)
            continue
        if rel == "injection.predecessor_gate.weight":
            mapped["dspine_pred_gate.weight"] = (st_dt, arr, False)
            continue
        if rel == "injection.message.weight":
            mapped["dspine_prev.weight"] = (st_dt, arr, False)
            continue
        m_r = re.match(r"^injection\.readouts\.(\d+)\.weight$", rel)
        if m_r:
            mapped[f"blk.{int(m_r.group(1))}.dspine_read.weight"] = (st_dt, arr, False)
            continue
        m_w = re.match(r"^injection\.writes\.(\d+)\.weight$", rel)
        if m_w:
            mapped[f"blk.{int(m_w.group(1))}.dspine_write.weight"] = (st_dt, arr, False)
            continue

        # Tencent HF keys
        if rel in (
            "draft_block_causal_version",
            "last_write_refine_version",
            "selected_prefix_bridge.independent_write_version",
            "selected_prefix_bridge.terminal_disabled_version",
        ):
            if int(np.asarray(arr).item()) != 1:
                raise ValueError(f"DSpine: unsupported version marker {orig_key}")
            continue
        if rel == "selected_prefix_bridge.out.weight":
            if np.count_nonzero(to_f32(st_dt, arr)) != 0:
                raise ValueError("DSpine: terminal-disabled checkpoint has a nonzero out.weight")
            continue
        if rel == "selected_prefix_bridge.codebook":
            mapped["dspine_codebook.weight"] = (st_dt, arr, False)
            continue
        if rel == "selected_prefix_bridge.gate.weight":
            mapped["dspine_gate.weight"] = (st_dt, arr, False)
            continue
        if rel == "selected_prefix_bridge.gate.bias":
            mapped["dspine_gate.bias"] = (st_dt, arr, True)
            continue
        if rel == "selected_prefix_bridge.predecessor_gate.weight":
            mapped["dspine_pred_gate.weight"] = (st_dt, arr, False)
            continue
        if rel == "selected_prefix_bridge.prev.weight":
            mapped["dspine_prev.weight"] = (st_dt, arr, False)
            continue
        if rel == "selected_prefix_bridge.early_read_weights":
            for il in range(n_layer - 1):
                mapped[f"blk.{il}.dspine_read.weight"] = (st_dt, arr[il], False)
            continue
        if rel == "selected_prefix_bridge.read_weight":
            mapped[f"blk.{n_layer - 1}.dspine_read.weight"] = (st_dt, arr, False)
            continue
        if rel == "selected_prefix_bridge.feature_write_weights":
            for il in range(n_layer):
                mapped[f"blk.{il}.dspine_write.weight"] = (st_dt, arr[il], False)
            continue

        raise ValueError(f"Unrecognized DSpine tensor key: {orig_key!r}")

    # Validate required tensors
    required = [
        "fc.weight",
        "enc.output_norm.weight",
        "output_norm.weight",
        "dspine_codebook.weight",
        "dspine_gate.weight",
        "dspine_gate.bias",
        "dspine_pred_gate.weight",
        "dspine_prev.weight",
    ]
    for il in range(n_layer):
        required.extend([
            f"blk.{il}.attn_norm.weight",
            f"blk.{il}.attn_q.weight",
            f"blk.{il}.attn_k.weight",
            f"blk.{il}.attn_v.weight",
            f"blk.{il}.attn_output.weight",
            f"blk.{il}.attn_q_norm.weight",
            f"blk.{il}.attn_k_norm.weight",
            f"blk.{il}.ffn_norm.weight",
            f"blk.{il}.ffn_gate.weight",
            f"blk.{il}.ffn_up.weight",
            f"blk.{il}.ffn_down.weight",
            f"blk.{il}.dspine_read.weight",
            f"blk.{il}.dspine_write.weight",
        ])
    missing = [k for k in required if k not in mapped]
    if missing:
        raise ValueError(f"DSpine checkpoint missing required tensors: {missing}")

    # Write GGUF
    outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(path=str(outfile), arch="dflash")
    writer.add_name(hparams.get("name", ckpt_dir.name))
    writer.add_file_type(
        gguf.LlamaFileType.MOSTLY_BF16 if outtype == "bf16"
        else gguf.LlamaFileType.MOSTLY_F16 if outtype == "f16"
        else gguf.LlamaFileType.ALL_F32
    )
    writer.add_block_count(n_layer)
    writer.add_context_length(ctx_len)
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_rope_freq_base(rope_theta)
    writer.add_rope_dimension_count(head_dim)
    writer.add_block_size(block_size)
    writer.add_selector_top_k(top_k)
    writer.add_target_layers(target_layers)
    writer.add_causal_attention(True)

    tgt_reader: GGUFReader | None = None
    if target_gguf is not None:
        tgt_reader = GGUFReader(str(target_gguf), "r")
        copy_tokenizer_from_gguf(writer, tgt_reader, int(mask_token_id) if mask_token_id is not None else None)
    else:
        if mask_token_id is not None:
            writer.add_mask_token_id(int(mask_token_id))
        writer.add_tokenizer_model("gpt2")
        writer.add_token_list([f"<tok_{i}>" for i in range(vocab_size)])
        writer.add_token_types([1] * vocab_size)
        writer.add_token_merges(["<tok_0> <tok_1>"])

    # Add optional FR65k spliced head
    spliced_info: dict[str, Any] | None = None
    if splice_fr65k is not None:
        if tgt_reader is None:
            raise ValueError("--splice-fr65k requires --target-gguf to supply output.weight rows")
        fr_ids = read_fr65k_ids(splice_fr65k, vocab_size)
        cut_data, cut_dtype, _cut_shape = slice_target_output_rows(tgt_reader, fr_ids, n_embd, vocab_size)
        writer.add_tensor("d2t", fr_ids, raw_dtype=GGMLQuantizationType.I64)
        writer.add_tensor("output.weight", cut_data, raw_dtype=cut_dtype)
        spliced_info = {"n_draft_vocab": int(fr_ids.size), "output_dtype": cut_dtype.name}

    # Add all model tensors
    for gname, (st_dt, arr, force_f32) in sorted(mapped.items()):
        data, raw_dt = convert_tensor_for_gguf(st_dt, arr, outtype, force_f32=force_f32)
        writer.add_tensor(gname, data, raw_dtype=raw_dt)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    result: dict[str, Any] = {
        "kind": kind,
        "outfile": str(outfile),
        "n_tensors": len(mapped) + (2 if spliced_info else 0),
        "target_layers": target_layers,
        "target_layers_offset": offset,
        "block_size": block_size,
        "top_k": top_k,
        "spliced": spliced_info,
    }

    if verify:
        verify_gguf(outfile, hparams, target_layers, top_k, block_size, mask_token_id, spliced_info)

    return result


def verify_gguf(
    outfile: Path,
    hparams: dict[str, Any],
    expected_taps: list[int],
    expected_top_k: int,
    expected_block: int,
    expected_mask: int | None,
    spliced_info: dict[str, Any] | None,
) -> None:
    reader = GGUFReader(str(outfile), "r")
    def get_val(k: str) -> Any:
        f = reader.fields.get(k)
        if f is None:
            raise AssertionError(f"Missing GGUF KV: {k}")
        return gguf_reader_copy_value(f)[0]

    assert get_val("general.architecture") == "dflash"
    assert int(get_val("dflash.block_size")) == expected_block
    assert int(get_val("dflash.selector_top_k")) == expected_top_k
    assert list(get_val("dflash.target_layers")) == expected_taps
    assert bool(get_val("dflash.attention.causal")) is True
    if expected_mask is not None:
        assert int(get_val("tokenizer.ggml.mask_token_id")) == int(expected_mask)

    n_embd = int(hparams["hidden_size"])
    n_layer = int(hparams["num_hidden_layers"])
    vocab_size = int(hparams["vocab_size"])
    tmap = {t.name: t for t in reader.tensors}

    cb = tmap["dspine_codebook.weight"]
    code = int(cb.shape[0])
    assert int(cb.shape[1]) == vocab_size, f"codebook vocab {cb.shape[1]} != {vocab_size}"
    gate = tmap["dspine_gate.weight"]
    rank = int(gate.shape[1])
    assert int(gate.shape[0]) == code
    assert tuple(int(x) for x in tmap["dspine_gate.bias"].shape) == (rank,)
    assert GGMLQuantizationType(tmap["dspine_gate.bias"].tensor_type) == GGMLQuantizationType.F32
    assert tuple(int(x) for x in tmap["dspine_pred_gate.weight"].shape) == (code, rank)
    assert tuple(int(x) for x in tmap["dspine_prev.weight"].shape) == (code, rank)
    assert tuple(int(x) for x in tmap["fc.weight"].shape) == (len(expected_taps) * n_embd, n_embd)
    for il in range(n_layer):
        assert tuple(int(x) for x in tmap[f"blk.{il}.dspine_read.weight"].shape) == (n_embd, code)
        assert tuple(int(x) for x in tmap[f"blk.{il}.dspine_write.weight"].shape) == (rank, n_embd)
    if spliced_info is not None:
        nd = spliced_info["n_draft_vocab"]
        assert tuple(int(x) for x in tmap["d2t"].shape) == (nd,)
        assert GGMLQuantizationType(tmap["d2t"].tensor_type) == GGMLQuantizationType.I64
        assert tuple(int(x) for x in tmap["output.weight"].shape) == (n_embd, nd)


def make_synthetic_weights(rng: np.random.Generator, cfg: dict[str, Any], kind: str) -> dict[str, tuple[str, np.ndarray]]:
    n_layer = cfg["num_hidden_layers"]
    n_embd = cfg["hidden_size"]
    n_ff = cfg["intermediate_size"]
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    vocab = cfg["vocab_size"]
    n_taps = len(cfg["dflash_config"]["target_layer_ids"])
    if kind == "specforge":
        code = cfg["dspine_config"]["transfer_rank"]
        rank = cfg["dspine_config"]["message_size"]
    else:
        code = 64
        rank = 32

    def rmat(rows: int, cols: int) -> tuple[str, np.ndarray]:
        return ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.02, (rows, cols)).astype(np.float32)))

    def rvec(n: int, val: float | None = None) -> tuple[str, np.ndarray]:
        if val is None:
            return ("F32", rng.normal(0.0, 0.02, (n,)).astype(np.float32))
        return ("F32", np.full((n,), val, dtype=np.float32))

    sd: dict[str, tuple[str, np.ndarray]] = {
        "fc.weight": rmat(n_embd, n_taps * n_embd),
        "hidden_norm.weight": rvec(n_embd, 1.0),
        "norm.weight": rvec(n_embd, 1.0),
    }
    for il in range(n_layer):
        p = f"layers.{il}."
        sd[p + "input_layernorm.weight"] = rvec(n_embd, 1.0)
        sd[p + "post_attention_layernorm.weight"] = rvec(n_embd, 1.0)
        sd[p + "self_attn.q_proj.weight"] = rmat(n_head * hd, n_embd)
        sd[p + "self_attn.k_proj.weight"] = rmat(n_head_kv * hd, n_embd)
        sd[p + "self_attn.v_proj.weight"] = rmat(n_head_kv * hd, n_embd)
        sd[p + "self_attn.o_proj.weight"] = rmat(n_embd, n_head * hd)
        sd[p + "self_attn.q_norm.weight"] = rvec(hd, 1.0)
        sd[p + "self_attn.k_norm.weight"] = rvec(hd, 1.0)
        sd[p + "mlp.gate_proj.weight"] = rmat(n_ff, n_embd)
        sd[p + "mlp.up_proj.weight"] = rmat(n_ff, n_embd)
        sd[p + "mlp.down_proj.weight"] = rmat(n_embd, n_ff)

    cb = rng.normal(0.0, 1.0, (vocab, code)).astype(np.float32)
    cb /= np.linalg.norm(cb, axis=-1, keepdims=True) + 1e-8
    if kind == "specforge":
        sd["transfer_codes"] = ("BF16", f32_to_bf16_u16(cb))
        sd["transfer_ready"] = ("BOOL", np.array(True, dtype=np.bool_))
        sd["injection.receiver_gate.weight"] = rmat(rank, code)
        sd["injection.predecessor_gate.weight"] = rmat(rank, code)
        sd["injection.message.weight"] = rmat(rank, code)
        sd["injection.bias"] = rvec(rank, 0.0)
        for il in range(n_layer):
            sd[f"injection.readouts.{il}.weight"] = rmat(code, n_embd)
            sd[f"injection.writes.{il}.weight"] = rmat(n_embd, rank)
    else:
        sd["model.draft_block_causal_version"] = ("I64", np.array(1, dtype=np.int64))
        sd["model.last_write_refine_version"] = ("I64", np.array(1, dtype=np.int64))
        sd["model.selected_prefix_bridge.independent_write_version"] = ("I64", np.array(1, dtype=np.int64))
        sd["model.selected_prefix_bridge.terminal_disabled_version"] = ("I64", np.array(1, dtype=np.int64))
        sd["model.selected_prefix_bridge.out.weight"] = ("BF16", np.zeros((n_embd, rank), dtype=np.uint16))
        sd["model.selected_prefix_bridge.codebook"] = ("BF16", f32_to_bf16_u16(cb))
        sd["model.selected_prefix_bridge.gate.weight"] = rmat(rank, code)
        sd["model.selected_prefix_bridge.gate.bias"] = rvec(rank, 0.0)
        sd["model.selected_prefix_bridge.predecessor_gate.weight"] = rmat(rank, code)
        sd["model.selected_prefix_bridge.prev.weight"] = rmat(rank, code)
        if n_layer > 1:
            sd["model.selected_prefix_bridge.early_read_weights"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.02, (n_layer - 1, code, n_embd)).astype(np.float32)))
        sd["model.selected_prefix_bridge.read_weight"] = rmat(code, n_embd)
        sd["model.selected_prefix_bridge.feature_write_weights"] = ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.02, (n_layer, n_embd, rank)).astype(np.float32)))
    return sd


def run_self_test() -> int:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="dspine_conv_test_") as td:
        tmp = Path(td)
        # Mock target GGUF with tokenizer + output.weight
        n_embd, vocab = 128, 256
        tgt_path = tmp / "mock_target.gguf"
        tw = GGUFWriter(str(tgt_path), arch="nemochonk")
        tw.add_tokenizer_model("gpt2")
        tw.add_token_list([f"t{i}" for i in range(vocab)])
        tw.add_token_types([1] * vocab)
        tw.add_token_merges(["t0 t1"])
        tw.add_bos_token_id(1)
        tw.add_eos_token_id(2)
        tgt_head = rng.normal(0.0, 0.02, (vocab, n_embd)).astype(np.float16)
        tw.add_tensor("output.weight", tgt_head)
        tw.write_header_to_file()
        tw.write_kv_data_to_file()
        tw.write_tensors_to_file()
        tw.close()

        fr_ids = np.sort(rng.choice(vocab, size=64, replace=False).astype("<i4"))
        fr_path = tmp / "mock_fr64.bin"
        fr_path.write_bytes(fr_ids.tobytes())

        # 1. SpecForge full-vocab + post_wres_read (offset 0)
        sf_dir = tmp / "sf"
        sf_dir.mkdir()
        sf_cfg = {
            "architectures": ["DSpineDraftModel"],
            "model_type": "qwen3",
            "hidden_size": n_embd,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "max_position_embeddings": 4096,
            "is_causal": True,
            "vocab_size": vocab,
            "block_size": 8,
            "dflash_config": {"mask_token_id": 11, "target_layer_ids": [1, 3]},
            "dspine_config": {"transfer_rank": 64, "message_size": 32, "top_k": 8},
        }
        (sf_dir / "config.json").write_text(json.dumps(sf_cfg, indent=2), encoding="utf-8")
        (sf_dir / "pipeline_meta.json").write_text(json.dumps({"tap_point": "post_wres_read"}), encoding="utf-8")
        write_safetensors(sf_dir / "model-000100.safetensors", make_synthetic_weights(rng, sf_cfg, "specforge"))

        r1 = validate_and_convert(sf_dir, "", tmp / "sf_full.gguf", "bf16", target_gguf=tgt_path)
        assert r1["target_layers"] == [1, 3] and r1["target_layers_offset"] == 0

        # 2. SpecForge FR64 spliced
        r2 = validate_and_convert(sf_dir, "", tmp / "sf_fr64.gguf", "bf16", target_gguf=tgt_path, splice_fr65k=fr_path)
        assert r2["spliced"] is not None and r2["spliced"]["n_draft_vocab"] == 64

        # 3. Tencent HF (standard offset +1)
        tc_dir = tmp / "tc"
        tc_dir.mkdir()
        tc_cfg = {
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "hidden_size": n_embd,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000,
            "max_position_embeddings": 4096,
            "is_causal": True,
            "vocab_size": vocab,
            "block_size": 8,
            "dflash_config": {
                "mask_token_id": 11,
                "target_layer_ids": [1, 3],
                "selected_prefix_code_bridge": True,
                "selected_prefix_terminal": False,
                "selected_prefix_terminal_residual_rank": 0,
                "selected_prefix_feature_write_mode": "independent",
                "selected_prefix_feature_writes": True,
                "draft_block_causal": True,
                "selected_prefix_feature_next_token_rows": False,
                "selected_prefix_feature_layers": [1, 2],
                "selected_prefix_last_write_refine": {"kind": "exact_sender", "head_topk": 8},
            },
            "code_bridge_second_pass": {"mode": "serial_table", "first_exact": 1, "head_topk": 8},
        }
        (tc_dir / "config.json").write_text(json.dumps(tc_cfg, indent=2), encoding="utf-8")
        write_safetensors(tc_dir / "model.safetensors", make_synthetic_weights(rng, tc_cfg, "tencent"))
        r3 = validate_and_convert(tc_dir, "", tmp / "tc_full.gguf", "bf16", target_gguf=tgt_path)
        assert r3["target_layers"] == [2, 4] and r3["target_layers_offset"] == 1

        print("convert_dspine_to_gguf --self-test PASSED:")
        print("  SpecForge full :", json.dumps(r1))
        print("  SpecForge fr64 :", json.dumps(r2))
        print("  Tencent full   :", json.dumps(r3))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, help="Directory with config.json and model*.safetensors")
    ap.add_argument("--weights", default="", help="Optional explicit safetensors path or glob")
    ap.add_argument("--outfile", type=Path, help="Output GGUF path")
    ap.add_argument("--outtype", choices=["bf16", "f16", "f32"], default="bf16")
    ap.add_argument("--target-gguf", type=Path, default=None, help="Target GGUF for tokenizer metadata and --splice-fr65k output rows")
    ap.add_argument("--splice-fr65k", type=Path, default=None, help="Binary sorted token-ID list (int32/int64) to splice d2t + output.weight")
    ap.add_argument("--target-layers-offset", choices=["auto", "0", "1"], default="auto")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.ckpt_dir or not args.outfile:
        ap.error("--ckpt-dir and --outfile are required (unless --self-test)")
    res = validate_and_convert(
        ckpt_dir=args.ckpt_dir,
        weights_arg=args.weights,
        outfile=args.outfile,
        outtype=args.outtype,
        target_gguf=args.target_gguf,
        splice_fr65k=args.splice_fr65k,
        target_layers_offset=args.target_layers_offset,
        verify=not args.no_verify,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
