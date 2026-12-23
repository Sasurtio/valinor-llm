# Valinor

**Valinor** (`chaples55/valinor-llm`) is a fork of [freriadoc/Avalon](https://github.com/freriadoc/Avalon) and [llama.cpp](https://github.com/ggml-org/llama.cpp) built for fast single-GPU and **2-GPU Tensor Parallel** MoE inference on consumer AMD GPUs (primarily **RX 7900 XT / 7900 XTX**).

It adds native **2-GPU Tensor Parallel (`LLAMA_TP=1`)**, **automatic hardware & model configuration (Autopilot)**, **Nemotron-Labs-Cascade-3-30B-A3B** (Mamba-2 SSD + ReLU² MoE) & **NemoChonk-Nano-95B** support, **native GPU DFlash2 / DSpine / DSpine2** speculative decoding, **RAM conversation caching**, and **`IQ4_KS`** quantization — while keeping the standard `llama-server` binary and API unchanged.

<p align="center"><img src="media/valinor-overview-card.png" alt="Valinor on 7900 XT — BetterBench Weighted Decode, 32k Prefill &amp; Max Concurrent Decode Overview (1× vs 2× GPU TP)" width="100%"></p>

*Per-model category breakdown cards, full BetterBench tables, multi-stream concurrency benchmarks, long-context tables, and 24-task evals live in [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md); cross-rig hardware configurations and results live in [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md).*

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

# Clone and build Valinor
git clone https://github.com/chaples55/valinor-llm && cd valinor-llm
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

#### 2. Launch with Auto-Configuration (Autopilot)

On Linux, Valinor automatically detects your AMD GPUs, free VRAM, available system/cgroup RAM, and GGUF model/drafter headers before ROCm starts. In most cases you only need:

```bash
# Start OpenAI-compatible server on http://127.0.0.1:8080 (auto-configures 1 GPU or 2-GPU TP)
./build/bin/llama-server -m /path/to/model.gguf

# Same, with a speculative drafter (DFlash2, DSpine, DSpine2, or MTP — auto-detected)
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf

# Preview what Autopilot will pick for your machine without loading the model (~20 ms)
./build/bin/llama-server --valinor-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]
```

**What Autopilot does for you:**
- **1 GPU vs 2-GPU TP:** Automatically enables **2-GPU Tensor Parallel (`LLAMA_TP=1`)** when two free compatible AMD GPUs are present, and falls back cleanly to single-GPU mode when only one GPU is free (including inside 1-GPU LXC containers).
- **Symmetric & mixed VRAM cards:** Works on 1× or 2× **RX 7900 XT**, **RX 7900 XTX**, or mixed **7900 XT + 7900 XTX** (places the larger-VRAM card on rank 0 and balances the expert cache split automatically).
- **RAM-safe sizing (16 GB – 256+ GB, including 24 / 48 / 80 / 96 / 192 GB):** Continuously scales host expert arena margins, PLE RAM vs disk residency (`LLAMA_PLE_RAM`), and `--cache-ram` automatically so unusual or smaller RAM capacities never starve the expert cache or thrash SSD.
- **512K–1M Long Context & Dynamic Prefill VRAM Reclamation:** Automatically enables GPU-mapped pinned host sparse KV (`--kv-host-sparse`), live `n_kv` bucket micro-batch sizing (`--ubatch-fit-nkv`), zero-leak native DFlash2/DSpine prefill eviction (`--spec-prefill-evict 16384` + `--spec-skip-prefill-taps`), and RAM-resident lazy-GPU `--mmproj` (`--mmproj-lazy-gpu`) when VRAM benefits and host RAM comfortably fits — reclaiming up to `3.9 GiB` of hot `moe-cache` VRAM on 16–20 GiB GPUs (both Linux and Windows).
- **Model & drafter detection:** Auto-configures `Nemotron-Labs-Cascade-3-30B-A3B` (all Xylolabs & community quants), `Qwen3.8-Flash-Next`, `Agnes`, `Qwen4-35B-A3B`, `NemoChonk-Nano-95B`, and `Muse-Glimmer-1.5-30B` (all quants including `NVFP4`, `UD-Q*`, `UD-IQ*`, `Q8_0`, `BF16`), detects DFlash2 / DSpine / DSpine2 / MTP drafters, and picks up companion `moe-cache-ranking*.bin` and `nemochonk-en65k.bin` files in the model folder.
- **Easy overrides:** Any explicit CLI flag or environment variable takes precedence over Autopilot (`CLI > env > Autopilot > default`). Pass `--valinor-auto off` (or `VALINOR_AUTO=0`) to disable it completely, or `LLAMA_TP=0` / `HIP_VISIBLE_DEVICES=0` to force single-GPU mode.

See [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) for the full GPU/RAM matrix, Linux host tuning tips (`ulimit -l`, `vm.compact_unevictable_allowed=0`), and every override flag.

---

### Windows (ROCm / HIP — RDNA4 Optimized & Verified)

> **Note:** Verified on Windows 11 with **RX 9070 XT (`gfx1201`, 16 GiB)** using ROCm 10.2 (TheRock wheels): full RDNA4 `gfx12` WMMA + Mamba-2 SSD + Native GPU DFlash2 (`545 MiB`) kernels achieve **`181.0 t/s`** BetterBench weighted decode (**`240.3 t/s`** peak JSON, `5,777 t/s` 32k prefill) on `Cascade-3-30B-A3B-Q3_M + DFlash2`, **`148.6 t/s`** on `IQ4_NL_M + DFlash2` (`114.6 t/s` on `Q4_K_M + DFlash2`, or `125.3 t/s` / `6,887 t/s` 16k PP / **`367.0 t/s`** `S=8` conc no-draft; `7,486 t/s` 8k / `7,192 t/s` 32k PP on `Q3_M` no-draft), and **`146.4 t/s`** BetterBench combined decode median (`179.8 t/s` math, `162.0 t/s` JSON, `157.7 t/s` code; up to `4,300 t/s` warm PP8K / `3,293 t/s` end-to-end BetterBench 32K prefill) on `Qwen4-35B-A3B-UD-Q4_K_XL` + DFlash2 with Autopilot ON. **Valinor Autopilot works on Windows** via pre-HIP `DXGI` + `D3DKMT` + `GlobalMemoryStatusEx` probing, and `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` enables single-GPU dual-rank TP validation. Windows uses the OS page cache rather than Linux's `O_DIRECT` expert arena; multi-GPU physical Windows TP remains untested.

#### 1. Build `llama-server`

From an **x64 Native Tools Command Prompt for Visual Studio** with **ROCm / HIP SDK** (or TheRock ROCm Python wheels) and **Ninja** installed:

```bat
git clone https://github.com/chaples55/valinor-llm
cd valinor-llm
set ROCM_PATH=C:\path\to\rocm
set PATH=%ROCM_PATH%\bin;%ROCM_PATH%\lib\llvm\bin;%PATH%
cmake -S . -B build -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 ^
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ^
  -DCMAKE_PREFIX_PATH=%ROCM_PATH% -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server
```

*(Use `-DGPU_TARGETS=gfx1100` for RX 7900 XT/XTX or `gfx1201` for RX 9070 XT / R9700.)*

#### 2. Launch with Autopilot

```bat
build\bin\llama-server.exe --valinor-auto-dry-run -m C:\models\model.gguf
build\bin\llama-server.exe -m C:\models\model.gguf [-md C:\models\draft.gguf]
```

*(Explicit CLI flags or env vars always override Autopilot; pass `--valinor-auto off` to configure manually.)*

---

## Supported Models

Valinor is tuned for five model families (other models still run via standard `llama.cpp`):

| Model | Recommended Quants | Context | Recommended Drafter |
|---|---|---:|---|
| **[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)** (30B Hybrid Mamba-2 + NoPE GQA + ReLU² MoE) | All Xylolabs & community quants: `IQ4_NL_M` (`18.9 GB`, rec.), `Q3_M` (`17.0 GB`), `Q4_K_M` (`22.8 GB`), `Q5_K_M`, `Q6_K`, `Q8_0` (`33.5 GB`), `BF16` | 262k (up to 1M) | [DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) (`Q4_0` auto `545 MiB`, **`284.3 t/s`** 2× TP / **`231.1 t/s`** 1×) or no-draft (`193.1 t/s` 2× TP / `125.3 t/s` 9070 XT) |
| **[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)** (30B Dense + Vision) | All quants: `UD-Q4_K_XL` (`14.6 GB`), [GSQ-RCO `IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (`12.5 GiB`, full 262k on 20 GiB), `NVFP4` (`15.2 GB`), `UD-Q5_K_L`/`XL` (`18.4–20.3 GB`), `Q8_0` (`27.6 GB`), `UD-IQ2_XXS` (`10.0 GB`), `BF16` (`51.9 GB`) | 131k–262k (up to 1M) | [DFlash2](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) (`Q4_K_M`, `NVFP4`, `Q8_0`, `BF16`; 15-node branching tree) + Vision `--mmproj` |
| **[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** | `IQ3_XXS` (`36.5 GiB`) / `MXFP4_MOE` (`51.0 GiB`) | 262k–512k | [DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), DSpine, or MTP + Vision `--mmproj` |
| **Qwen3.8-Flash-Next (125B MoE)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (`101.8 GiB`, rec.) / [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (`89.0 GiB`) / [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (`97.4 GiB`) | 262k–512k | DFlash2 `Q8_0-FR65k` or MTP |
| **Qwen4-35B-A3B** | [Avalon hybrid 5-bit](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF) (`~39 GiB`) or stock GGUFs | 262k–1M | DFlash2 (`en-fr.bin`), DSpine2, or MTP + Vision `--mmproj` |

---

## What Valinor Adds

- **Full 2-GPU Tensor Parallel (`LLAMA_TP=1`):** Slices attention, GDN/GDP, shared experts, and the LM head across both GPUs from standard GGUF files, with disjoint per-GPU expert caches (~2× cached experts) and zero extra host RAM.
- **Valinor Autopilot:** Zero-config Linux & Windows AMD GPU, VRAM, RAM, and GGUF auto-detection for 1× and 2× GPUs.
- **Host-Mapped Sparse KV & Dynamic Prefill VRAM Reclamation:** Keeps sparse-attention K/V in zero-split GPU-mapped host RAM (`--kv-host-sparse`), scales prompt micro-batching by live `n_kv` bucket (`--ubatch-fit-nkv`), and lazily borrows `moe-cache` VRAM for native DFlash2/DSpine (`--spec-prefill-evict`) and vision projectors (`--mmproj-lazy-gpu`) — unlocking 512K–1M contexts on 16–20 GiB GPUs.
- **Multi-Stream Concurrency (`--parallel N`):** Native multi-slot GPU DFlash2/DSpine (up to 32 slots, adaptive draft cap), inline `Q8_0`/`Q4_0` WMMA FlashAttention, multi-sequence `qsa_decode`/`gdn_replay`, preemptive decode-deadline scheduling (`--decode-deadline-ms 200` auto-enabled for `--parallel > 1`), non-destructive prompt cache, and live prefix forking — scaling up to **`682.9 t/s`** (`Cascade-3-30B` `S=8` DFlash2; **`698.1 t/s`** no-draft), **`365.3 t/s`** (`Muse-Glimmer` `S=8`), **`324.8 t/s`** (`Qwen4-35B` `S=4`), **`262.2 t/s`** (`NemoChonk` `S=4`), and **`193.8 t/s`** (`Agnes 125B` `S=4`) with zero single-stream regression.
- **Native RDNA3/RDNA4 Planar FP16 WMMA & Tree15 DFlash2:** Zero-extra-VRAM in-place 32-row planar `Q4_K` (`GGML_CUDA_Q4K_PLANAR=1`) and universal 28-quant FP16 WMMA (`GGML_CUDA_QUANT_WMMA=1`, with 25-quant in-place 64-row Planar64, 625-pair fused SwiGLU, and 25-type heterogeneous multi-mat fusion) plus 15-node branching tree DFlash2 (`LLAMA_DFLASH_TREE=1`) — driving `Muse-Glimmer-1.5-30B` to **`174.8 t/s`** (2× TP) / **`131.2 t/s`** (1×) on `UD-Q4_K_XL` and **`166.3 t/s`** (2× TP) / **`129.5 t/s`** (1×, `262k` ctx) on mixed-quant `GSQ-RCO IQ3_S`.
- **Native RDNA3 GPU DFlash2 / DSpine / DSpine2:** Loads standard DFlash2/DSpine GGUFs directly onto the GPU with Wave32 kernels (including padded-512 support for `N % 128 == 0` models like Cascade-3's `N = 2688`) for 1–2 ms draft steps, alongside stock MTP.
- **Faster sampled generation (`vtopk`):** Exact GPU vocab-split top-k cuts sampler latency by 86% and speeds up OpenAI-API sampled generation (`top_p`, `min_p`, penalties) by +20–30%.
- **RAM conversation caching (`--cache-ram`):** Parks inactive conversations (KV + recurrent + draft state) in bounded host RAM so switching chats does not re-prefill from scratch.
- **Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h_moe`):** Full quant support across all Xylolabs quants, 4-node unclamped ReLU² `moe-cache` + RDNA3/RDNA4 FP16 WMMA `moe-f16` streaming prefill, HIP Mamba-2 SSD chunked prefill with unbounded parallel prefix scan & hybrid `K`-tail speculative rollback, fused Mamba-2 `conv+bias+SiLU` / `dt+SSM_SCAN` / `post-SSM-SwiGLU-grouped-RMSNorm+Q8_1` decode kernels, Native GPU DFlash2 (`545 MiB`, **`284.3 t/s`** `IQ4_NL_M` / **`218.1 t/s`** `Q8_0` `+103%` TP), full 2-GPU Mamba-2 + NoPE GQA + MoE Tensor Parallel, and zero-flag Autopilot.
- **NemoChonk-Nano-95B & `IQ4_KS` support:** Ungated `moe-cache`, FP16 WMMA streaming prefill, Pixtral vision (`--mmproj`), unified multi-sequence concurrency, and full CPU/GPU `IQ4_KS` support.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) | Auto-configuration hardware/RAM matrix, dry-run usage, Linux host tuning, and all overrides |
| [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md) | Full BetterBench `--quick` tables, 1× vs 2× TP long-context numbers, 24-task evals, and `vtopk` results |
| [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) | Cross-hardware performance report tables per model family (GPU, RAM, PCIe Gen, CPU, quants, decode & prefill) |
| [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) | Architecture details, manual launch recipes, `IQ4_KS` notes, and CUDA build |
| [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) | Complete table of Valinor CLI flags & environment variables, C++/Autopilot defaults, and descriptions |
| [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) | Dated changelog of Valinor features, default changes, and bug fixes |
| [docs/vision.md](docs/vision.md) | Vision (`--mmproj`) usage |

---

## Contributors

- [@calebrio02](https://github.com/calebrio02) — NemoChonk `PARTIAL_ARENA` prefill streaming, NVMe/H2D compute overlap, fused `Q8_0` DSA top-k/tile attention, adaptive `ring_ahead`, `LLAMA_MTP_WINDOW` draft KV fixes, multi-shape arena lending, and `qwen4exp` vision + MTP fixes.

## Credits

- [freriadoc/Avalon](https://github.com/freriadoc/Avalon) — upstream Avalon engine, dynamic VRAM/RAM expert cache, hosted MoE, and Qwen3.8/Qwen4 work.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & ggml authors — the foundation.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [Strata](https://github.com/Niko1221/Strata), [Carnelian](https://github.com/android-imdad/Carnelian), [Radiance](https://codeberg.org/StillDeadcode/radiance/pulls/1394), and [drluoto / Vitronia](https://github.com/drluoto) — expert caching, quant types, draft vocabularies, and RDNA3 kernel inspiration.
- [Qwen](https://huggingface.co/Qwen), [Mistral AI](https://huggingface.co/mistralai), [NVIDIA / Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF), [leventct](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2), and [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) — models and drafter checkpoints.

## License

MIT, as `llama.cpp`. Model weights remain subject to their respective licenses (e.g., Qwen Community License, Mistral license).
