#!/usr/bin/env python3
"""
Standalone offline HF DFlash2 -> GGUF converter (zero PyTorch / safetensors dependency).

Supports standard DFlash2DraftModel / DFlashDraftModel checkpoints (both bare-prefix
`layers.{i}.*` like TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 and `model.layers.{i}.*`).

Features:
  - Pure-Python safetensors reader (BF16, F16, F32, I64, I32).
  - Copies all tokenizer.* metadata verbatim from --target-gguf and sets tokenizer.ggml.mask_token_id.
  - Emits dflash.attention.sliding_window_pattern, dflash.attention.rope_pattern (from no_rope_layers),
    dflash.target_layers ([i + 1 for i in target_layer_ids] by default), conv/selector metadata.
  - Keeps 1D norms and 3D conv base kernels in F32; keeps 2D matrices and selector codebooks in BF16
    (ready for llama-quantize to Q8_0 / Q4_0).
  - Validates output GGUF with gguf.GGUFReader.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402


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
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding_bias) >> 16).astype(np.uint16)


class SafetensorsFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        hdr_len = struct.unpack("<Q", self._fp.read(8))[0]
        self.header = json.loads(self._fp.read(hdr_len).decode("utf-8"))
        self.data_offset = 8 + hdr_len
        self.keys = [k for k in self.header.keys() if k != "__metadata__"]

    def __enter__(self) -> "SafetensorsFile":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._fp.close()

    def get_array(self, key: str) -> tuple[str, np.ndarray]:
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = list(meta["shape"])
        start, end = meta["data_offsets"]
        self._fp.seek(self.data_offset + start)
        data = self._fp.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"Truncated tensor {key!r} in {self.path}")
        if dtype == "BF16":
            return "BF16", np.frombuffer(data, dtype="<u2").copy().reshape(shape)
        np_dt = np.bool_ if dtype == "BOOL" else np.dtype("<" + _ST_DTYPES[dtype][0])
        return dtype, np.frombuffer(data, dtype=np_dt).copy().reshape(shape)


def to_f32(st_dtype: str, arr: np.ndarray) -> np.ndarray:
    if st_dtype == "BF16":
        return bf16_to_f32(arr)
    return arr.astype(np.float32, copy=False)


def convert_tensor_for_gguf(st_dtype: str, arr: np.ndarray, outtype: str, force_f32: bool = False) -> tuple[np.ndarray, GGMLQuantizationType]:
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


_STATIC_MAP: dict[str, tuple[str, bool]] = {
    "fc.weight":                                   ("fc.weight", True),
    "hidden_norm.weight":                          ("enc.output_norm.weight", False),
    "norm.weight":                                 ("output_norm.weight", False),
    "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", True),
    "candidate_selector.predecessor_codebook":     ("selector_predecessor.weight", True),
    "candidate_selector.successor_codebook":       ("selector_successor.weight", True),
    "embed_tokens.weight":                         ("token_embd.weight", True),
    "lm_head.weight":                              ("output.weight", True),
}

_LAYER_MAP: dict[str, tuple[str, bool]] = {
    "input_layernorm.weight":                  ("attn_norm.weight", False),
    "post_attention_layernorm.weight":         ("ffn_norm.weight", False),
    "self_attn.q_proj.weight":                 ("attn_q.weight", True),
    "self_attn.k_proj.weight":                 ("attn_k.weight", True),
    "self_attn.v_proj.weight":                 ("attn_v.weight", True),
    "self_attn.o_proj.weight":                 ("attn_output.weight", True),
    "self_attn.q_norm.weight":                 ("attn_q_norm.weight", False),
    "self_attn.k_norm.weight":                 ("attn_k_norm.weight", False),
    "mlp.gate_proj.weight":                    ("ffn_gate.weight", True),
    "mlp.up_proj.weight":                      ("ffn_up.weight", True),
    "mlp.down_proj.weight":                    ("ffn_down.weight", True),
    "attention_conv.base_kernel":              ("attn_conv_base", False),
    "attention_conv.kernel_projection.weight": ("attn_conv_proj.weight", True),
    "mlp_conv.base_kernel":                    ("ffn_conv_base", False),
    "mlp_conv.kernel_projection.weight":       ("ffn_conv_proj.weight", True),
}

_LAYER_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")


def map_tensor_name(hf_name: str) -> tuple[str, bool]:
    """Return (gguf_name, allow_outtype) — allow_outtype=False keeps F32."""
    bare = hf_name[6:] if hf_name.startswith("model.") else hf_name
    if bare in _STATIC_MAP:
        return _STATIC_MAP[bare]
    m = _LAYER_RE.match(hf_name)
    if m:
        bid = int(m.group(1))
        sub = m.group(2)
        if sub in _LAYER_MAP:
            suffix, allow = _LAYER_MAP[sub]
            return f"blk.{bid}.{suffix}", allow
    raise KeyError(f"Unmapped DFlash2 tensor name: {hf_name!r}")


def convert(checkpoint: Path, target_gguf: Path, outfile: Path, outtype: str, target_layers_offset: int) -> None:
    cfg_path = checkpoint / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dc = cfg.get("dflash_config", {})

    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim") or (n_embd // n_head))
    ctx_len = int(cfg.get("max_position_embeddings", 262144))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_params = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10000.0)))
    mask_token_id = int(dc["mask_token_id"]) if "mask_token_id" in dc else None

    target_layer_ids = [int(x) for x in dc.get("target_layer_ids", cfg.get("target_layer_ids", []))]
    if not target_layer_ids:
        raise ValueError("Missing target_layer_ids in config.json")
    extract_layer_ids = [i + target_layers_offset for i in target_layer_ids]

    block_size = int(dc.get("block_size", cfg.get("block_size", 16)))
    conv_kernel = int(dc.get("conv_kernel_size", 0))
    conv_group = int(dc.get("conv_group_size", 0))
    sel_rank = int(dc.get("selector_rank", 0))
    sel_top_k = int(dc.get("selector_top_k", 0))

    layer_types = cfg.get("layer_types") or []
    sliding_window = int(dc.get("swa_window_size") or cfg.get("sliding_window") or 0)
    use_swa = bool(cfg.get("use_sliding_window", False) or dc.get("use_swa", False))
    no_rope_layers = set(int(x) for x in (cfg.get("no_rope_layers") or []))
    is_causal = cfg.get("is_causal", dc.get("causal", False))

    st_files = sorted(Path(p) for p in glob.glob(str(checkpoint / "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files in {checkpoint}")

    writer = GGUFWriter(path=str(outfile), arch="dflash")
    writer.add_name(checkpoint.name)
    writer.add_type(gguf.GGUFType.MODEL)
    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
    }
    writer.add_file_type(ftype_map[outtype])
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_context_length(ctx_len)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(n_layer)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_rope_freq_base(rope_theta)
    writer.add_rope_dimension_count(head_dim)

    if "hidden_act" in cfg:
        writer.add_hidden_act(str(cfg["hidden_act"]))
    writer.add_block_size(block_size)
    if conv_kernel > 0:
        writer.add_conv_kernel_size(conv_kernel)
        writer.add_conv_group_size(conv_group)
        writer.add_selector_rank(sel_rank)
        writer.add_selector_top_k(sel_top_k)

    writer.add_target_layers(extract_layer_ids)

    if use_swa and sliding_window > 0:
        if layer_types and len(layer_types) == n_layer:
            is_swa = [lt == "sliding_attention" for lt in layer_types]
        else:
            is_swa = [True] * n_layer
        writer.add_sliding_window(sliding_window)
        writer.add_sliding_window_pattern(is_swa)

    if no_rope_layers:
        rope_pattern = [i not in no_rope_layers for i in range(n_layer)]
        writer.add_rope_pattern(rope_pattern)

    if is_causal is not None:
        writer.add_causal_attention(bool(is_causal))

    if (sc := dc.get("final_logit_softcapping", cfg.get("final_logit_softcapping"))) is not None and float(sc) > 0:
        writer.add_final_logit_softcapping(float(sc))
    if (ls := dc.get("output_multiplier", cfg.get("output_multiplier"))) is not None:
        writer.add_logit_scale(float(ls))

    print(f"Copying tokenizer from {target_gguf} (mask_token_id={mask_token_id})...")
    tgt_reader = GGUFReader(str(target_gguf))
    copy_tokenizer_from_gguf(writer, tgt_reader, mask_token_id)

    n_written = 0
    for st_path in st_files:
        with SafetensorsFile(st_path) as sf:
            for hf_name in sorted(sf.keys):
                gguf_name, allow_outtype = map_tensor_name(hf_name)
                st_dtype, arr = sf.get_array(hf_name)
                out_arr, qtype = convert_tensor_for_gguf(st_dtype, arr, outtype, force_f32=not allow_outtype)
                raw_shape = list(arr.shape) if qtype == GGMLQuantizationType.BF16 else None
                writer.add_tensor(gguf_name, out_arr, raw_shape=raw_shape, raw_dtype=qtype)
                n_written += 1

    print(f"Writing {n_written} tensors to {outfile}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    # Validate written GGUF
    vr = GGUFReader(str(outfile))
    print(f"Validated {outfile}: {len(vr.tensors)} tensors, {len(vr.fields)} KV fields")
    for key in [
        "general.architecture",
        "dflash.block_size",
        "dflash.conv_kernel_size",
        "dflash.conv_group_size",
        "dflash.selector_rank",
        "dflash.selector_top_k",
        "dflash.target_layers",
        "dflash.attention.sliding_window",
        "dflash.attention.sliding_window_pattern",
        "dflash.attention.rope_pattern",
        "dflash.attention.causal",
        "tokenizer.ggml.mask_token_id",
    ]:
        if key in vr.fields:
            val, _ = gguf_reader_copy_value(vr.fields[key])
            print(f"  {key} = {val}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert HF DFlash2 checkpoint to Valinor GGUF")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--target-gguf", type=Path, required=True)
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["bf16", "f16", "f32"], default="bf16")
    ap.add_argument("--target-layers-offset", type=int, default=1,
                    help="Offset added to HF target_layer_ids (default +1: post-block i -> extract layer i+1)")
    args = ap.parse_args()
    convert(args.checkpoint, args.target_gguf, args.outfile, args.outtype, args.target_layers_offset)


if __name__ == "__main__":
    main()
