# Avalon-TP Agent Guide & Index

Repo: `chaples55/Avalon-TP` (fork of `freriadoc/Avalon` / `llama.cpp`).
Primary target: 1x or 2x AMD RDNA3 (`gfx1100`: RX 7900 XT 20 GiB / 7900 XTX 24 GiB) on Linux ROCm 10.2 / 7.2.
Binary: `build/bin/llama-server` (OpenAI-compatible API, default `:8080`).

---

## Documentation Index (Load Only What You Need)

| File | Contents |
|---|---|
| [README.md](README.md) | Overview, BetterBench cards, Linux & Windows Quick Start |
| [docs/AVALON-AUTOPILOT.md](docs/AVALON-AUTOPILOT.md) | GPU/RAM fit matrix, mixed XT+XTX ordering, Linux host tuning, overrides |
| [docs/AVALON-FLAGS-REFERENCE.md](docs/AVALON-FLAGS-REFERENCE.md) | All Avalon-TP CLI flags & env vars with C++ defaults vs Autopilot defaults |
| [docs/AVALON-FEATURES.md](docs/AVALON-FEATURES.md) | TP, DFlash2/DSpine/DSpine2, NemoChonk, RAM cache, `IQ4_KS`, manual launch recipes, CUDA build |
| [docs/AVALON-BENCHMARKS.md](docs/AVALON-BENCHMARKS.md) | BetterBench `--quick`, 1x vs 2x TP long-context tables, 24-task evals, `vtopk` |
| [docs/AVALON-CHANGES.md](docs/AVALON-CHANGES.md) | Dated fork changelog (append an entry on every feature/default change) |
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
- Windows HIP: untested on Avalon-TP; Autopilot is Linux-only (pass flags manually).
- CUDA: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<sm>` (builds, not primary-tuned).

---

## Configure & Launch (Autopilot First)

Always test resolved config with dry-run (~20 ms, no GPU init) before starting a large model:

```bash
./build/bin/llama-server --avalon-auto-dry-run -m <model.gguf> [-md <draft.gguf>]
./build/bin/llama-server -m <model.gguf> [-md <draft.gguf>]
```

- **Precedence:** `Explicit CLI flag` > `Explicit env var` > `Avalon-TP Autopilot` > `C++ default`.
- **Scope:** Linux AMD GPUs only; activates only for GGUF architectures `qwen4exp` and `nemochonk`. No-op on Windows, NVIDIA, or other architectures.
- **GPU detection:** Pre-HIP KFD + DRM sysfs probe; checks `/dev/dri/renderD*` access (LXC-safe); skips iGPUs (`<8 GiB`) and busy GPUs (`<14 GiB` free).
  - 2 free compatible GPUs -> auto `LLAMA_TP=1`, auto `GGML_TP_EXPERT_PCT0` (~47-48 symmetric w/ draft; ~54 mixed XTX+XT with XTX auto-ordered to rank 0 when `HIP_VISIBLE_DEVICES` is unset).
  - 1 free GPU -> auto single-GPU.
- **Common overrides:**
  - Disable Autopilot: `--avalon-auto off` or `AVALON_AUTO=0`
  - Force 1 GPU on 2-GPU host: `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0`
  - Force layer split instead of TP=2: `-sm layer`
  - Pin GPU order: `HIP_VISIBLE_DEVICES=0,1`

---

## Supported Models & Drafters

| Arch | Models | Companion Files (Auto-Discovered) | Drafters (`-md`, Auto-Detected) |
|---|---|---|---|
| `nemochonk` | NemoChonk-Nano-95B (`IQ3_XXS` 36.5 GiB, `MXFP4_MOE` 51.0 GiB) | `moe-cache-ranking*.bin`, `nemochonk-en65k.bin` | `draft-dflash` (rec.), DSpine, `draft-mtp` |
| `qwen4exp` | Qwen3.8-Flash-Next 125B (`IQ3_KS` 89 GiB, `FloorFix IQ4_KS` 97.4 GiB, `Agnes IQ4_XS` 101.8 GiB) | `moe-cache-ranking*.bin` | `draft-dflash` (rec.), `draft-mtp` |
| `qwen4exp` | Qwen4-35B-A3B (`IQ4K` ~39 GiB, stock GGUFs) | `moe-cache-ranking*.bin`, `data/draft-vocab/en-fr.bin` | `draft-dflash` (rec.), `draft-dspine2`, `draft-mtp` |

---

## RAM Tiers & Linux Host Tuning

- **128 GB:** `PIN_ALL` (all experts locked in RAM), `GGML_CUDA_MOE_ARENA_MARGIN_MB=10240`, `--cache-ram 10240` (Qwen3.8) / `16384` (NemoChonk/Qwen4).
- **64 GB:** `GGML_CUDA_MOE_ARENA_MARGIN_MB=4096`. NemoChonk `IQ3_XXS` & Qwen4 fit `PIN_ALL` (`--cache-ram 4096`); NemoChonk `MXFP4` & Qwen3.8 run `PARTIAL_ARENA` with `--cache-ram 0` (streams cold experts from NVMe via `O_DIRECT`).
- **32 GB:** `GGML_CUDA_MOE_ARENA_MARGIN_MB=2048`, `PARTIAL_ARENA`, `--cache-ram 0`.
- **Host sysctl/limits (recommended):**
  - `ulimit -l unlimited` (or `LimitMEMLOCK=infinity` in systemd)
  - `sysctl -w vm.compact_unevictable_allowed=0`
  - Multi-GPU: `echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control` (prevents idle PSP resume wedges)

---

## Critical Invariants & Gotchas

- `LLAMA_TP=1` forces `LLAMA_STAGES=0` and `GGML_MOE_CACHE_EXPERT_SPLIT=0` in C++.
- `GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3` is for RDNA3 `qwen4exp` only; keep `0` on RDNA2, RDNA4, and `nemochonk`.
- `GGML_TYPE_IQ4_KS` uses GGUF type ID `48` (pre-Dec 7, 2026 type-45 packs read as `IQ4_K`).
- `LLAMA_TP_EXPERT_VRAM` defaults to `0` on NemoChonk (`moe-cache` host-backed experts); set `1` only to opt into direct VRAM upload.
- `GGML_TP_FP16` defaults to `1` (`0` disables FP16 peer exchange).
- Do not commit or push without explicit human approval. Update `docs/AVALON-CHANGES.md` when changing features or defaults.

---

## Key Source Map

- Auto-config: `common/avalon-autopilot.{h,cpp}`, `tools/server/server.cpp`, `common/arg.cpp`
- Tensor Parallel: `src/llama-tp.cpp`, `src/llama-context.cpp`, `src/llama-model.cpp`, `ggml/src/ggml-cuda/tp-add-peer.cu`
- MoE Cache & Arena: `ggml/src/ggml-cuda/moe-cache.{cu,cuh}`, `ggml/src/ggml-cuda/moe-cache-nemochonk.{cu,cuh}`, `ggml/src/ggml-cpu/nemochonk-moe-cpu.h`
- Speculative Decoding: `common/speculative.cpp`, `ggml/src/ggml-cuda/dflash2*.{cu,cuh}`, `ggml/src/ggml-cuda/dspine2*.{cu,cuh}`
- Model Graphs: `src/models/qwen4exp.cpp`, `src/models/nemochonk.cpp`
- RDNA3 Kernels: `ggml/src/ggml-cuda/qwen4-hc.cu`, `ggml/src/ggml-cuda/moe-f16.cu`, `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/mmq.cu`
