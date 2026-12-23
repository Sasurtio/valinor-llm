# Valinor Agent Guide & Index

Repo: `chaples55/valinor-llm` (fork of `freriadoc/Avalon` / `llama.cpp`).
Primary target: 1x or 2x AMD RDNA3 (`gfx1100`: RX 7900 XT 20 GiB / 7900 XTX 24 GiB) on Linux ROCm 10.2 / 7.2.
Binary: `build/bin/llama-server` (OpenAI-compatible API, default `:8080`).

---

## Documentation Index (Load Only What You Need)

| File | Contents |
|---|---|
| [README.md](README.md) | Overview, BetterBench cards, pre-built GUI Releases Quick Start |
| [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) | Source builds (Linux ROCm/CUDA, Windows HIP) & headless CLI-only setup |
| [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) | GPU/RAM fit matrix, mixed XT+XTX ordering, Linux host tuning, overrides |
| [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) | All Valinor CLI flags & env vars with C++ defaults vs Autopilot defaults |
| [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) | TP, DFlash2/DSpine/DSpine2, NemoChonk, RAM cache, `IQ4_KS`, manual launch recipes, CUDA build |
| [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md) | BetterBench `--quick`, 1x vs 2x TP long-context tables, 24-task evals, `vtopk` |
| [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) | Hardware performance report tables by model family (GPU, RAM, PCIe Gen, CPU, decode & prefill) |
| [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) | Dated fork changelog (append an entry on every feature/default change) |
| [docs/vision.md](docs/vision.md) | Vision projector (`--mmproj`) usage |
| [tools/server/README.md](tools/server/README.md) | Generic upstream `llama-server` HTTP API & flags |

---

## Build (Linux ROCm)

```bash
# ROCm 10.2 tarball (no root; gfx110X=RDNA3, gfx120X-all=RDNA4, gfx103X-all=RDNA2)
export ROCM_PATH=~/rocm-10.2   # or /opt/rocm for ROCm 7.x
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

- `-isystem $ROCM_PATH/include` is required when distro headers exist in `/usr/include/hip` (avoids `__ocml_exp10_f32` errors).
- Windows HIP (ROCm 10.2 TheRock wheels or HIP SDK): builds & runs on `gfx1201` (RX 9070 XT) with Autopilot enabled (pre-HIP `DXGI` + `D3DKMT` + `GlobalMemoryStatusEx`). Uses `WIN_PAGE_CACHE` when experts fit in free RAM and a bounded Direct-I/O host arena (`WIN_ARENA`, `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`) + Windows working-set release for copied dense tensors and disk-backed PLE when streaming from SSD.
- CUDA: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm>` (builds, not primary-tuned).

---

## Configure & Launch (Autopilot First)

Always test resolved config with dry-run (~20 ms, no GPU init) before starting a large model:

```bash
./build/bin/llama-server --valinor-auto-dry-run -m <model.gguf> [-md <draft.gguf>]
./build/bin/llama-server -m <model.gguf> [-md <draft.gguf>]
```

- **Precedence:** `Explicit CLI flag` > `Explicit env var` > `Valinor Autopilot` > `C++ default`.
- **Scope:** Linux and Windows AMD GPUs; activates only for GGUF architectures `qwen4exp`, `nemochonk`, `muse-glimmer`, and `nemotron_h_moe`. No-op on NVIDIA or other architectures.
- **GPU detection:** Pre-HIP Linux KFD + DRM sysfs probe (`/dev/dri/renderD*` access checked, LXC-safe) or Windows `DXGI` + `D3DKMT` local-VRAM probe; supports RDNA2/RDNA3/RDNA3.5 (Strix Halo unified)/RDNA4 across 8–48 GiB tiers, skips small iGPUs and busy GPUs.
  - 2 free compatible GPUs -> auto `LLAMA_TP=1`, auto `GGML_TP_EXPERT_PCT0` (~47-48 symmetric w/ draft; auto-proportioned on mixed VRAM pairs with larger card auto-ordered to rank 0 when `HIP_VISIBLE_DEVICES` is unset).
  - 1 free GPU -> auto single-GPU (or opt-in `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` virtual-rank TP validation mode).
- **Common overrides:**
  - Disable Autopilot: `--valinor-auto off` or `VALINOR_AUTO=0`
  - Force 1 GPU on 2-GPU host: `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0`
  - Force layer split instead of TP=2: `-sm layer`
  - Pin GPU order: `HIP_VISIBLE_DEVICES=0,1`
  - Long-context & dynamic prefill VRAM (all C++ default `off`/`0`, auto-managed by Autopilot on Linux & Windows discrete AMD GPUs): `--kv-host-sparse` / `--no-kv-host-sparse`, `--ubatch-fit-nkv` / `--no-ubatch-fit-nkv`, `--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps`, `--spec-prefill-evict N` (`0` = off), `--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu` (`--mmproj-gpu-ttl SEC`)

---

## Supported Models & Drafters

| Arch | Models | Companion Files (Auto-Discovered) | Drafters (`-md`, Auto-Detected) |
|---|---|---|---|
| `nemotron_h_moe` | Nemotron-Labs-Cascade-3-30B-A3B (all Xylolabs quants `IQ3_XXS`..`Q8_0`/`BF16`, hybrid Mamba-2 + 6-layer NoPE GQA + 128-expert ReLU² MoE) | `moe-cache-ranking*.bin` (optional; 100% VRAM all-resident on 2× 20+ GiB TP) | `draft-dflash` (rec., `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`, auto Q4_0 `545 MiB`, `N=2688` padded-512) or no-draft |
| `muse-glimmer` | Muse-Glimmer-1.5-30B (all quants: `UD-IQ2_XXS`..`BF16` & `NVFP4`, dense + Vision `--mmproj`) | — (no MoE / no draft vocab needed) | `draft-dflash` (rec., `Q4_K_M`/`NVFP4`/`Q8_0`/`BF16`) |
| `nemochonk` | NemoChonk-Nano-95B (`IQ3_XXS` 36.5 GiB, `MXFP4_MOE` 51.0 GiB) | `moe-cache-ranking*.bin`, `nemochonk-en65k.bin` | `draft-dflash` (rec.), DSpine, `draft-mtp` |
| `qwen4exp` | Qwen3.8-Flash-Next 125B (`IQ3_KS` 89 GiB, `FloorFix IQ4_KS` 97.4 GiB, `Agnes IQ4_XS` 101.8 GiB) | `moe-cache-ranking*.bin` | `draft-dflash` (rec.), `draft-mtp` |
| `qwen4exp` | Qwen4-35B-A3B (`IQ4K` ~39 GiB, stock GGUFs) | `moe-cache-ranking*.bin`, `data/draft-vocab/en-fr.bin` | `draft-dflash` (rec.), `draft-dspine2`, `draft-mtp` |

---

## Continuous RAM Sizing & Linux Host Tuning

- **Smooth free-RAM-aware sizing (16 GB – 256+ GB, incl. 24/48/80/96/192 GB):** `margin` scales off **currently free/available RAM** (`avail * 8.5% Linux / 10% Win`, rising to `11% Linux / 15% Win` + active-pressure cushion under `PARTIAL_ARENA` / `WIN_ARENA` SSD streaming, with generalized `-1024 MiB` `PIN_ALL` rescue nudge); `--cache-ram` scales continuously at 45% (Linux) / 40% (Win) of excess headroom above 4 GiB up to `32768 MiB` (`0` whenever `PARTIAL_ARENA` / `WIN_ARENA` or headroom `< 6 GiB`). Auto-enables `--kv-host-sparse`, `--mmproj-lazy-gpu`, and `--spec-prefill-evict 16384` only when host RAM comfortably fits without pushing experts into `PARTIAL_ARENA`/`WIN_ARENA` (kept off on Strix Halo unified APUs and dense `muse-glimmer`).
- **Host sysctl/limits (recommended):**
  - `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd)
  - `sysctl -w vm.compact_unevictable_allowed=0`
  - Multi-GPU: `echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control` (prevents idle PSP resume wedges)

---

## Critical Invariants & Gotchas

- `LLAMA_TP=1` forces `LLAMA_STAGES=0` and `GGML_MOE_CACHE_EXPERT_SPLIT=0` in C++.
- `GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3` is for **Linux Navi 31 (`gfx1100`)** `qwen4exp` only; keep `0` on Windows, RDNA2, RDNA3 Navi 32/33, RDNA3.5 Strix Halo, RDNA4, `nemochonk`, `nemotron_h_moe`, and `LLAMA_TP_SAME_GPU=1`.
- `GGML_TYPE_IQ4_KS` uses GGUF type ID `48` (pre-Dec 7, 2026 type-45 packs read as `IQ4_K`).
- `LLAMA_TP_EXPERT_VRAM` defaults to `0` on `nemochonk` and `nemotron_h_moe` (`moe-cache` host-backed experts with automatic `PRELOAD_ALL` when experts fit in VRAM); set `1` only to opt into direct VRAM upload.
- `GGML_TP_FP16` defaults to `1` (`0` disables FP16 peer exchange).
- Do not commit or push without explicit human approval. Update `docs/VALINOR-CHANGES.md` when changing features or defaults.

---

## Key Source Map

- Auto-config: `common/valinor-autopilot.{h,cpp}`, `tools/server/server.cpp`, `common/arg.cpp`
- Tensor Parallel: `src/llama-tp.cpp`, `src/llama-context.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cuda/tp-add-peer.cu`
- MoE Cache & Arena: `ggml/src/ggml-cuda/moe-cache.{cu,cuh}`, `ggml/src/ggml-cuda/moe-cache-nemochonk.{cu,cuh}`, `ggml/src/ggml-cpu/nemochonk-moe-cpu.h`
- Speculative Decoding: `common/speculative.cpp`, `ggml/src/ggml-cuda/dflash2*.{cu,cuh}`, `ggml/src/ggml-cuda/dspine2*.{cu,cuh}`
- Model Graphs: `src/models/qwen4exp.cpp`, `src/models/nemochonk.cpp`, `src/models/muse-glimmer.cpp`, `src/models/nemotron-h.cpp`, `src/models/mamba-base.cpp`
- RDNA3/RDNA4 Kernels: `ggml/src/ggml-cuda/qwen4-hc.cu`, `ggml/src/ggml-cuda/moe-f16.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/mmq.cu`, `ggml/src/ggml-cuda/ssm-scan.cu`, `ggml/src/ggml-cuda/ssm-conv.cu`, `ggml/src/ggml-cuda/norm.cu`
