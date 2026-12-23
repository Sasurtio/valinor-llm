# Valinor

**Valinor** (`chaples55/valinor-llm`) is a fork of [freriadoc/Avalon](https://github.com/freriadoc/Avalon) and [llama.cpp](https://github.com/ggml-org/llama.cpp) built for fast single-GPU and **2-GPU Tensor Parallel** MoE inference on consumer AMD GPUs (primarily **RX 7900 XT / 7900 XTX**).

It adds native **2-GPU Tensor Parallel (`LLAMA_TP=1`)**, **automatic hardware & model configuration (Autopilot)**, **Nemotron-Labs-Cascade-3-30B-A3B** (Mamba-2 SSD + ReLU² MoE) & **NemoChonk-Nano-95B** support, **native GPU DFlash2 / DSpine / DSpine2** speculative decoding, **RAM conversation caching**, and **`IQ4_KS`** quantization — while keeping the standard `llama-server` binary and API unchanged.

<p align="center"><img src="media/valinor-overview-card.png" alt="Valinor on 7900 XT — BetterBench Weighted Decode, 32k Prefill &amp; Max Concurrent Decode Overview (1× vs 2× GPU TP)" width="100%"></p>

*Per-model category breakdown cards, full BetterBench tables, multi-stream concurrency benchmarks, long-context tables, and 24-task evals live in [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md); cross-rig hardware configurations and results live in [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md).*

---

## Quick Start

The fastest way to run Valinor is to download the pre-built **Valinor Launcher** from [**GitHub Releases**](https://github.com/chaples55/valinor-llm/releases/latest). Every release bundles both the desktop **Valinor Launcher GUI** and `llama-server`, pre-compiled for AMD **RDNA2, RDNA3, and RDNA4** GPUs (`gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`).

### Windows

1. Download **`Valinor-Setup-win-x64.exe`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) (per-user install to `%LOCALAPPDATA%\Valinor\app`, no admin required for updates) — or grab **`valinor-win-x64-hip.zip`** for a portable folder.
2. Launch **Valinor Launcher**, click to install/configure the **AMD ROCm 10.2** runtime if prompted, point it at your GGUF folder, select a model, and hit **Start Server**.

> **Verified on Windows 11 + RX 9070 XT (`gfx1201`, 16 GiB):** Full RDNA4 `gfx12` WMMA + Mamba-2 SSD + Native GPU DFlash2 (`545 MiB`) kernels achieve **`181.0 t/s`** BetterBench weighted decode (**`240.3 t/s`** peak JSON, `5,777 t/s` 32k prefill) on `Cascade-3-30B-A3B-Q3_M + DFlash2`, **`148.6 t/s`** on `IQ4_NL_M + DFlash2`, and **`146.4 t/s`** combined decode median on `Qwen4-35B-A3B-UD-Q4_K_XL + DFlash2` with Autopilot ON.

### Linux

1. Download **`Valinor-Installer-linux-x64.run`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) and run it (no root required):
   ```bash
   chmod +x Valinor-Installer-linux-x64.run
   ./Valinor-Installer-linux-x64.run
   ```
   Or install the rolling `main-latest` build in one line:
   ```bash
   curl -fsSL https://github.com/chaples55/valinor-llm/releases/download/main-latest/install.sh | bash
   ```
   *(Add `--systemd` to `./Valinor-Installer-linux-x64.run --systemd` — or `| bash -s -- --systemd` — to also enable a user systemd service for the headless LAN web UI on port `18479`, or extract **`valinor-linux-x64-hip.tar.gz`** for a portable install.)*
2. Open **Valinor Launcher** from your application menu (or run `valinor-launcher`), let it set up **ROCm 10.2** automatically if needed, pick your model folder, and click **Start Server**.

### What's Included in the Valinor Launcher

- **Zero-config AMD setup & Autopilot:** Built-in one-click **ROCm 10.2** runtime installer + **Valinor Autopilot**, which automatically detects 1× or 2× AMD GPUs (symmetric or mixed VRAM like 7900 XT + XTX, enabling `LLAMA_TP=1` automatically), free VRAM, system RAM (`16–256+ GB`), GGUF models, drafters (`DFlash2` / `DSpine` / `DSpine2` / `MTP`), draft vocabularies, vision projectors (`--mmproj`), and 512K–1M long-context VRAM reclamation (`--kv-host-sparse`, `--ubatch-fit-nkv`, `--spec-prefill-evict`, `--mmproj-lazy-gpu`).
- **Live telemetry & management:** Real-time GPU/VRAM/RAM/Allocated Arena/Disk-wear monitoring, live in-progress & recent request tracking (with Vision badges), sub-second **Hot Reload** (`/dev/reconfigure`), saved config profiles, plain-English tooltips, and live-synced named **API Keys**.
- **Built-in self-updater:** Tracks `stable` or `main-latest` GitHub Releases with SHA-256 verification and one-click rollback.

See [tools/valinor-launcher/README.md](tools/valinor-launcher/README.md) for launcher details and [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) for the full GPU/RAM matrix, Linux host tuning (`ulimit -l`, `vm.compact_unevictable_allowed=0`), and every override flag.

### Running Headless, Without the GUI, or Building From Source

- **No-build headless options:** Every release already includes the standalone `llama-server` CLI binary (`valinor-server -m /path/to/model.gguf` on Linux, `llama-server.exe` on Windows), and `valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479` serves the Launcher UI in any browser on headless Linux servers.
- **Build from source:** Want to compile `llama-server` yourself, run strictly CLI-only without the GUI, target a single GPU architecture, or build with CUDA? Follow [**Build It Yourself (`docs/BUILD-IT-YOURSELF.md`)**](docs/BUILD-IT-YOURSELF.md).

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
| [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) | Building `llama-server` from source (Linux ROCm/CUDA & Windows HIP) and running headless without the GUI |
| [tools/valinor-launcher/README.md](tools/valinor-launcher/README.md) | Valinor Launcher desktop GUI, `--headless` web UI mode, CLI updater, and architecture |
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
