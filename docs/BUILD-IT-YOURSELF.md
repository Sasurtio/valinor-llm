# Build It Yourself (Headless & Source Build Guide)

> **Want the quickest setup?** Pre-built **Windows** and **Linux** installers with the **Valinor Launcher GUI**, `llama-server`, one-click ROCm 10.2 setup, and automatic updates (targeting AMD RDNA2 + RDNA3 + RDNA4) are available on [**GitHub Releases**](https://github.com/chaples55/valinor-llm/releases/latest).
>
> Even if you want to run headless on a server, the pre-built release bundles already include the standalone `llama-server` binary (plus a `valinor-server` CLI wrapper on Linux and `valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479` for a remote browser UI).

Use this guide if you prefer to **compile Valinor from source**, run strictly **headless / CLI-only without the GUI**, build for a single GPU architecture, customize CMake options, or build with CUDA.

---

## Linux (ROCm — Primary, Tested)

### 1. Install ROCm

Tested on AMD RDNA3 (`gfx1100`: RX 7900 XT / XTX) with **ROCm 10.2** (recommended) and **ROCm 7.2**. ROCm 10.2 does not require root — just unpack the tarball matching your GPU generation:

```bash
# Unpack ROCm 10.2
#   gfx110X-all = RDNA3 (RX 7900 XT/XTX, 7800 XT, 7700 XT, 7600, PRO W7000)
#   gfx120X-all = RDNA4 (RX 9070 XT / 9070, Radeon AI PRO R9700, RX 9060 XT)
#   gfx103X-all = RDNA2 (RX 6950/6900/6800/6700/6600 XT, PRO W6800)
mkdir -p ~/rocm-10.2
curl -fL https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz \
  | tar -xz -C ~/rocm-10.2
export ROCM_PATH=~/rocm-10.2   # or /opt/rocm if using a system ROCm 7.x install
```

### 2. Build `llama-server` (Headless / CLI-Only)

Clone the repository and build just `llama-server` (no GUI or WebKitGTK required):

```bash
git clone https://github.com/chaples55/valinor-llm && cd valinor-llm

# Set -DAMDGPU_TARGETS to your GPU architecture:
#   gfx1100 = RX 7900 XT/XTX | gfx1201 = RX 9070 XT / R9700 | gfx1030 = RX 6800/6900 XT
#   or multi-arch: "gfx10-3-generic;gfx11-generic;gfx12-generic" (with -DGGML_HIP_OFFLOAD_COMPRESS=ON)
cmake -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$ROCM_PATH \
  -DCMAKE_C_COMPILER=$ROCM_PATH/bin/amdclang \
  -DCMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++ \
  -DCMAKE_HIP_COMPILER=$ROCM_PATH/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_FLAGS="-isystem $ROCM_PATH/include"
cmake --build build -j$(nproc) --target llama-server
```

> **Note:** `-isystem $ROCM_PATH/include` is required when distro HIP headers exist in `/usr/include/hip` (avoids `__ocml_exp10_f32` compile errors).
>
> **Optional targets:** Add `valinor-launcher` (desktop GUI + `--headless` web UI) and/or `valinor-memd` (persistent RAM-backed model holder for rapid dev restarts) to the `--target` list if desired.

### 3. Launch Headless with Autopilot

Valinor automatically detects your AMD GPUs, free VRAM, available system/cgroup RAM, and GGUF model/drafter headers before ROCm starts. In most cases you only need:

```bash
# Preview what Autopilot will pick for your machine without loading the model (~20 ms)
./build/bin/llama-server --valinor-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]

# Start OpenAI-compatible server on http://127.0.0.1:8080 (auto-configures 1 GPU or 2-GPU TP)
./build/bin/llama-server -m /path/to/model.gguf

# Same, with a speculative drafter (DFlash2, DSpine, DSpine2, or MTP — auto-detected)
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf

# Expose on your LAN with live-reloading API key authentication
./build/bin/llama-server -m /path/to/model.gguf --host 0.0.0.0 --port 8080 --api-key-file /path/to/api-keys.txt
```

*(If ROCm 10.2 was unpacked to `~/rocm-10.2`, make sure `$ROCM_PATH/lib` is on `LD_LIBRARY_PATH` when launching if not embedded in RPATH: `LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./build/bin/llama-server ...`.)*

**What Autopilot configures automatically:**
- **1 GPU vs 2-GPU TP:** Automatically enables **2-GPU Tensor Parallel (`LLAMA_TP=1`)** when two free compatible AMD GPUs are present, and falls back cleanly to single-GPU mode when only one GPU is free (including inside 1-GPU LXC containers).
- **Symmetric & mixed VRAM cards:** Works on 1× or 2× **RX 7900 XT**, **RX 7900 XTX**, or mixed **7900 XT + 7900 XTX** (places the larger-VRAM card on rank 0 and balances the expert cache split automatically).
- **RAM-safe sizing (16 GB – 256+ GB, including 24 / 48 / 80 / 96 / 192 GB):** Continuously scales host expert arena margins, PLE RAM vs disk residency (`LLAMA_PLE_RAM`), and `--cache-ram` so unusual or smaller RAM capacities never starve the expert cache or thrash SSD.
- **512K–1M Long Context & Dynamic Prefill VRAM Reclamation:** Automatically enables GPU-mapped pinned host sparse KV (`--kv-host-sparse`), live `n_kv` bucket micro-batch sizing (`--ubatch-fit-nkv`), zero-leak native DFlash2/DSpine prefill eviction (`--spec-prefill-evict 16384` + `--spec-skip-prefill-taps`), and RAM-resident lazy-GPU `--mmproj` (`--mmproj-lazy-gpu`) when VRAM benefits and host RAM comfortably fits — reclaiming up to `3.9 GiB` of hot `moe-cache` VRAM on 16–20 GiB GPUs.
- **Model & drafter detection:** Auto-configures `Nemotron-Labs-Cascade-3-30B-A3B`, `Qwen3.8-Flash-Next`, `Agnes`, `Qwen4-35B-A3B`, `NemoChonk-Nano-95B`, and `Muse-Glimmer-1.5-30B`, detects DFlash2 / DSpine / DSpine2 / MTP drafters, and picks up companion `moe-cache-ranking*.bin` and `nemochonk-en65k.bin` files in the model folder.
- **Easy overrides:** Any explicit CLI flag or environment variable takes precedence (`CLI > env > Autopilot > default`). Pass `--valinor-auto off` (or `VALINOR_AUTO=0`) to disable Autopilot completely, or `LLAMA_TP=0` / `HIP_VISIBLE_DEVICES=0` to force single-GPU mode.

See [VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md) for the full GPU/RAM matrix and override flags, and [VALINOR-FEATURES.md](VALINOR-FEATURES.md) for manual launch recipes without Autopilot.

### 4. Recommended Linux Host Tuning (Headless Servers)

For best stability and zero-stall host expert pinning on dedicated Linux hosts:

```bash
# Allow unlimited locked memory for pinned host MoE arenas (or set LimitMEMLOCK=infinity in systemd)
ulimit -l unlimited

# Prevent kernel memory compaction from stalling pinned expert arenas
sudo sysctl -w vm.compact_unevictable_allowed=0

# Multi-GPU hosts: keep AMD PCIe power state active to prevent idle PSP resume wedges
for f in /sys/bus/pci/drivers/amdgpu/0000:*/power/control; do echo on | sudo tee "$f"; done
```

See [VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md) for persistent `systemd` / `limits.conf` examples.

---

## Windows (ROCm / HIP — RDNA4 Optimized & Verified)

> **Note:** Verified on Windows 11 with **RX 9070 XT (`gfx1201`, 16 GiB)** using ROCm 10.2 (TheRock wheels). **Valinor Autopilot works on Windows** via pre-HIP `DXGI` + `D3DKMT` + `GlobalMemoryStatusEx` probing, and `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` enables single-GPU dual-rank TP validation. Windows uses `WIN_PAGE_CACHE` when experts fit in free RAM or a bounded Direct-I/O host arena (`WIN_ARENA`) when streaming from SSD; multi-GPU physical Windows TP remains untested.

### 1. Build `llama-server.exe`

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

*(Use `-DGPU_TARGETS=gfx1100` for RX 7900 XT/XTX, `gfx1201` for RX 9070 XT / R9700, or `"gfx10-3-generic;gfx11-generic;gfx12-generic"` with `-DGGML_HIP_OFFLOAD_COMPRESS=ON` for a multi-arch build. Add `valinor-launcher valinor-updater` to `--target` if you also want to build the desktop GUI.)*

### 2. Launch Headless with Autopilot

```bat
build\bin\llama-server.exe --valinor-auto-dry-run -m C:\models\model.gguf
build\bin\llama-server.exe -m C:\models\model.gguf [-md C:\models\draft.gguf]
```

*(Explicit CLI flags or env vars always override Autopilot; pass `--valinor-auto off` to configure manually.)*

---

## Linux (CUDA — Secondary)

Valinor is primarily tuned for AMD GPUs (ROCm/HIP), but also builds with CUDA (Autopilot is a no-op on NVIDIA GPUs; pass explicit `llama-server` flags):

```bash
git clone https://github.com/chaples55/valinor-llm && cd valinor-llm
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```

*(Replace `89` with your GPU's compute capability, e.g. `86` for Ampere or `120` for Blackwell.)*

---

## Building Portable / Installer Bundles Locally

If you want to package your own multi-architecture release archive or installer (matching the official GitHub Releases):

- **Linux:** `./scripts/package-linux.sh --rocm ~/rocm-10.2` (produces `dist/valinor-linux-x64-hip.tar.gz`, `dist/Valinor-Installer-linux-x64.run`, and `dist/install.sh`)
- **Windows:** `powershell -ExecutionPolicy Bypass -File scripts\package-win.ps1 -RocmPath C:\path\to\rocm` (produces `dist\valinor-win-x64-hip.zip` and, if Inno Setup 6 is installed, `dist\Valinor-Setup-win-x64.exe`)

---

## Related Documentation

- [README.md](../README.md) — Overview, pre-built GUI releases, and supported models
- [VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md) — Hardware/RAM matrix, dry-run output, Linux host tuning, and overrides
- [VALINOR-FEATURES.md](VALINOR-FEATURES.md) — Architecture details and full manual launch recipes (without Autopilot)
- [VALINOR-FLAGS-REFERENCE.md](VALINOR-FLAGS-REFERENCE.md) — Complete CLI flags & environment variables reference
- [tools/valinor-launcher/README.md](../tools/valinor-launcher/README.md) — Valinor Launcher GUI & `--headless` web UI options
