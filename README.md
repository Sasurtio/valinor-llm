# Avalon-TP

**Avalon-TP** (`chaples55/Avalon-TP`) is a fork of [freriadoc/Avalon](https://github.com/freriadoc/Avalon) and [llama.cpp](https://github.com/ggml-org/llama.cpp) built for fast single-GPU and **2-GPU Tensor Parallel** MoE inference on consumer AMD GPUs (primarily **RX 7900 XT / 7900 XTX**).

It adds native **2-GPU Tensor Parallel (`LLAMA_TP=1`)**, **automatic hardware & model configuration (Autopilot)**, **NemoChonk-Nano-95B** support, **native GPU DFlash2 / DSpine / DSpine2** speculative decoding, **RAM conversation caching**, and **`IQ4_KS`** quantization — while keeping the standard `llama-server` binary and API unchanged.

<p align="center"><img src="media/nemochonk-betterbench-card.png" alt="NemoChonk-Nano-95B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>
<p align="center"><img src="media/flash-next-betterbench-card.png" alt="Qwen3.8-Flash-Next 125B (IQ3_KS &amp; Agnes IQ4_XS) on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>
<p align="center"><img src="media/qwen4-betterbench-card.png" alt="Qwen4-35B-A3B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

*Full BetterBench tables, long-context benchmarks, and 24-task evals live in [docs/AVALON-BENCHMARKS.md](docs/AVALON-BENCHMARKS.md).*

---

## Quick Start

### Linux (ROCm — Primary, Tested)

#### 1. Build `llama-server`

Tested on AMD RDNA3 (`gfx1100`: RX 7900 XT / XTX) with **ROCm 10.2** (recommended) and **ROCm 7.2**. ROCm 10.2 does not require root — just unpack the tarball and build:

```bash
# Unpack ROCm 10.2 (gfx110X = RDNA3; use gfx120X-all for RDNA4 or gfx103X-all for RDNA2)
mkdir -p ~/rocm-10.2
curl -fL https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz \
  | tar -xz -C ~/rocm-10.2
export ROCM_PATH=~/rocm-10.2   # or /opt/rocm if using a system ROCm 7.x install

# Clone and build Avalon-TP
git clone https://github.com/chaples55/Avalon-TP && cd Avalon-TP
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

#### 2. Launch with Auto-Configuration (Autopilot)

On Linux, Avalon-TP automatically detects your AMD GPUs, free VRAM, available system/cgroup RAM, and GGUF model/drafter headers before ROCm starts. In most cases you only need:

```bash
# Start OpenAI-compatible server on http://127.0.0.1:8080 (auto-configures 1 GPU or 2-GPU TP)
./build/bin/llama-server -m /path/to/model.gguf

# Same, with a speculative drafter (DFlash2, DSpine, DSpine2, or MTP — auto-detected)
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf

# Preview what Autopilot will pick for your machine without loading the model (~20 ms)
./build/bin/llama-server --avalon-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]
```

**What Autopilot does for you:**
- **1 GPU vs 2-GPU TP:** Automatically enables **2-GPU Tensor Parallel (`LLAMA_TP=1`)** when two free compatible AMD GPUs are present, and falls back cleanly to single-GPU mode when only one GPU is free (including inside 1-GPU LXC containers).
- **Symmetric & mixed VRAM cards:** Works on 1× or 2× **RX 7900 XT**, **RX 7900 XTX**, or mixed **7900 XT + 7900 XTX** (places the larger-VRAM card on rank 0 and balances the expert cache split automatically).
- **RAM-safe sizing (32 / 64 / 128 GB+):** Scales host expert arena margins and `--cache-ram` automatically so smaller-RAM machines don't starve the expert cache or thrash SSD.
- **Model & drafter detection:** Auto-configures `Qwen3.8-Flash-Next`, `Agnes`, `Qwen4-35B-A3B`, and `NemoChonk-Nano-95B`, detects DFlash2 / DSpine / DSpine2 / MTP drafters, and picks up companion `moe-cache-ranking*.bin` and `nemochonk-en65k.bin` files in the model folder.
- **Easy overrides:** Any explicit CLI flag or environment variable takes precedence over Autopilot (`CLI > env > Autopilot > default`). Pass `--avalon-auto off` (or `AVALON_AUTO=0`) to disable it completely, or `LLAMA_TP=0` / `HIP_VISIBLE_DEVICES=0` to force single-GPU mode.

See [docs/AVALON-AUTOPILOT.md](docs/AVALON-AUTOPILOT.md) for the full GPU/RAM matrix, Linux host tuning tips (`ulimit -l`, `vm.compact_unevictable_allowed=0`), and every override flag.

---

### Windows (Untested on Avalon-TP)

> **Note:** Windows builds are **untested on Avalon-TP**. Windows HIP support is inherited from upstream, and **Avalon-TP Autopilot is Linux-only** (it is a no-op on Windows), so you must pass launch flags manually.

#### 1. Build `llama-server`

From an **x64 Native Tools Command Prompt for Visual Studio** with the **AMD HIP SDK** and **Ninja** installed:

```bat
git clone https://github.com/chaples55/Avalon-TP
cd Avalon-TP
set PATH=%HIP_PATH%\bin;%PATH%
cmake -S . -B build -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 ^
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server
```

#### 2. Launch Manually

Single-GPU example (adjust paths and context/batch sizes for your VRAM and RAM):

```bat
build\bin\llama-server.exe ^
  -m C:\models\model.gguf ^
  -c 131072 -b 16384 -ub 16384 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 ^
  -md C:\models\draft.gguf --spec-type draft-dflash --spec-draft-n-max 6
```

To try 2-GPU Tensor Parallel on Windows, set `LLAMA_TP=1` in the environment and pass `--device ROCm0` (see [docs/AVALON-FEATURES.md](docs/AVALON-FEATURES.md) for full manual recipes). If you test Avalon-TP on Windows, feedback and bug reports are welcome.

---

## Supported Models

Avalon-TP is tuned for three MoE model families (other models still run via standard `llama.cpp`):

| Model | Recommended Quants | Context | Recommended Drafter |
|---|---|---:|---|
| **[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** | `IQ3_XXS` (`36.5 GiB`) / `MXFP4_MOE` (`51.0 GiB`) | 262k | [DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), DSpine, or MTP |
| **Qwen3.8-Flash-Next (125B MoE)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (`101.8 GiB`, rec.) / [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (`89.0 GiB`) / [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (`97.4 GiB`) | 262k | DFlash2 `Q8_0-FR65k` or MTP |
| **Qwen4-35B-A3B** | [Avalon hybrid 5-bit](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF) (`~39 GiB`) or stock GGUFs | 262k | DFlash2 (`en-fr.bin`), DSpine2, or MTP |

---

## What Avalon-TP Adds

- **Full 2-GPU Tensor Parallel (`LLAMA_TP=1`):** Slices attention, GDN/GDP, shared experts, and the LM head across both GPUs from standard GGUF files, with disjoint per-GPU expert caches (~2× cached experts) and zero extra host RAM.
- **Avalon-TP Autopilot:** Zero-config Linux hardware, VRAM, RAM, and GGUF auto-detection for 1× and 2× AMD GPUs.
- **Native RDNA3 GPU DFlash2 / DSpine / DSpine2:** Loads standard DFlash2/DSpine GGUFs directly onto the GPU with Wave32 kernels for 1–2 ms draft steps, alongside stock MTP.
- **Faster sampled generation (`vtopk`):** Exact GPU vocab-split top-k cuts sampler latency by 86% and speeds up OpenAI-API sampled generation (`top_p`, `min_p`, penalties) by +20–30%.
- **RAM conversation caching (`--cache-ram`):** Parks inactive conversations (KV + recurrent + draft state) in bounded host RAM so switching chats does not re-prefill from scratch.
- **NemoChonk-Nano-95B & `IQ4_KS` support:** Ungated `moe-cache`, FP16 WMMA streaming prefill, Pixtral vision (`--mmproj`), unified multi-sequence concurrency, and full CPU/GPU `IQ4_KS` support.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [docs/AVALON-AUTOPILOT.md](docs/AVALON-AUTOPILOT.md) | Auto-configuration hardware/RAM matrix, dry-run usage, Linux host tuning, and all overrides |
| [docs/AVALON-BENCHMARKS.md](docs/AVALON-BENCHMARKS.md) | Full BetterBench `--quick` tables, 1× vs 2× TP long-context numbers, 24-task evals, and `vtopk` results |
| [docs/AVALON-FEATURES.md](docs/AVALON-FEATURES.md) | Architecture details, manual launch recipes, `IQ4_KS` notes, and CUDA build |
| [docs/AVALON-FLAGS-REFERENCE.md](docs/AVALON-FLAGS-REFERENCE.md) | Complete table of Avalon-TP CLI flags & environment variables, C++/Autopilot defaults, and descriptions |
| [docs/AVALON-CHANGES.md](docs/AVALON-CHANGES.md) | Dated changelog of Avalon-TP features, default changes, and bug fixes |
| [docs/vision.md](docs/vision.md) | Vision (`--mmproj`) usage |

---

## Credits

- [freriadoc/Avalon](https://github.com/freriadoc/Avalon) — upstream Avalon engine, dynamic VRAM/RAM expert cache, hosted MoE, and Qwen3.8/Qwen4 work.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & ggml authors — the foundation.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [Strata](https://github.com/Niko1221/Strata), [Carnelian](https://github.com/android-imdad/Carnelian), [Radiance](https://codeberg.org/StillDeadcode/radiance/pulls/1394), and [drluoto / Vitronia](https://github.com/drluoto) — expert caching, quant types, draft vocabularies, and RDNA3 kernel inspiration.
- [Qwen](https://huggingface.co/Qwen), [Mistral AI](https://huggingface.co/mistralai), and [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) — models and drafter checkpoints.

## License

MIT, as `llama.cpp`. Model weights remain subject to their respective licenses (e.g., Qwen Community License, Mistral license).
