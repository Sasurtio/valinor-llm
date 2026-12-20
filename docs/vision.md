# Vision (`--mmproj`)

All three Avalon-TP model families support image input by pairing the main GGUF with a vision projector (`--mmproj`):

| Model | Vision Projector (`--mmproj`) | Source |
|---|---|---|
| **NemoChonk-Nano-95B-A7B-Preview** | `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (Pixtral) | NemoChonk-Nano GGUF / Pixtral projector |
| **Qwen3.8-Flash-Next / Agnes** | `mmproj-F16.gguf` (~0.9 GB) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| **Qwen4-35B-A3B** | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (~0.6 GB; Unsloth F16 also works) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |

## Usage

Add `--mmproj` to your normal `llama-server` command (see [README.md](../README.md#quick-start)):

```bash
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -md /path/to/draft.gguf \
  --mmproj /path/to/mmproj.gguf \
  --no-mmproj-offload
```

## Notes

- **`--no-mmproj-offload`** keeps the image encoder on the CPU so its VRAM stays available for the MoE expert cache (encoding an image adds a few seconds of CPU time before prefill). On 2-GPU TP setups with spare VRAM, you can omit it to run the encoder on GPU.
- **Qwen-VL grounding:** At load time, `llama-server` may note that Qwen-VL wants `--image-min-tokens 1024` for bounding-box/grounding tasks. It is not required for reading text or describing images.
- **NemoChonk-Nano:** Supports OpenCV-parity bicubic resize, borrowed transient `moe-cache` compute, and mixed token+embedding speculative batches.
- **Client configuration:** Some OpenAI-compatible clients must be told the model accepts images (for example, in `opencode`, set `"modalities": {"input": ["text", "image"], "output": ["text"]}`).
