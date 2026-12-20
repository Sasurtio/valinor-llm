# Valinor Windows Launcher (`valinor-launcher.exe`)

Lightweight (~300 KB), dependency-free native Win32 configurator and launcher for `llama-server.exe` on Windows.

## Features

- **Hardware-Safe Defaults via Valinor Autopilot:** Probes AMD GPU(s) (DXGI + D3DKMT), host RAM, and GGUF model/drafter headers via `valinor_probe_hw()` / `valinor_probe_model()` / `valinor_compute_plan()` to auto-populate safe context, batch/ubatch, prompt cache RAM, KV cache quantization, topology (`Single GPU`, `Dual-GPU TP=2`, `Same-GPU TP=2`), and speculative decoding parameters.
- **File Pickers:** Native Windows file dialogs for Target Model (`-m`), Drafter Model (`-md`), Draft Vocabulary (`--spec-draft-vocab`, auto-discovered when available), and Vision Projector (`--mmproj`).
- **Saved Config Profiles:** Editable **Profile** dropdown with **Save** and **Delete** buttons at the top of the configuration pane. Profiles persist every model/drafter/vocab/vision path and tuning parameter (`n_ctx`, `n_gpu_layers`, `n_batch`, `n_ubatch`, `cache_ram`, KV quant preset, topology, `draft_nmax`, host, port, extra args, and Autopilot toggle) as individual `.ini` files under `%APPDATA%\Valinor\profiles\`. Selecting a profile immediately restores all settings without overwriting custom tuning.
- **Zero-Config ROCm DLL Discovery & ROCm-Not-Found Mode:** Delay-loads `llama-common.dll` and automatically discovers ROCm runtime `bin` directories (`ROCM_PATH`, `HIP_PATH`, Windows Registry env vars, `C:\Program Files\AMD\ROCm\*\bin`, or build-time SDK path) before initializing Autopilot or spawning `llama-server.exe`. If ROCm is not installed on the machine, the GUI still opens in config & hardware-monitor mode with an inline warning banner and startup prompt letting the user either **select an existing ROCm folder manually** (persisted to `launcher.ini` and loaded live without restarting), **open AMD's official ROCm on Windows install guide**, or **Re-check** after installing.
- **Collision-Free Default Port:** Defaults to port **`18480`** (avoiding common local dev/inference ports like `8080`, `8000`, `11434`, `1234`, `3000`).
- **Live Inference Stats & Recent Requests:** Displays live/last decode and prefill throughput (`t/s`), draft acceptance rate, MoE expert cache hit rate, a 12-entry recent-requests history table, and a bounded live server log.
- **1 Hz Hardware Monitors:** Tracks system CPU (`GetSystemTimes`), system RAM (`GlobalMemoryStatusEx`), discrete AMD GPU VRAM (`D3DKMTQueryStatistics` local segment commit), and GPU 3D/Compute utilization (Windows PDH `\GPU Engine(*)\Utilization Percentage`).
- **Clean Process Lifecycle:** Attaches `llama-server.exe` to a Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so closing the launcher never leaves an orphaned server process holding VRAM/RAM. Settings persist to `%APPDATA%\Valinor\launcher.ini`.

## Building

Built automatically alongside `llama-server.exe` on Windows (`WIN32` + `LLAMA_BUILD_SERVER=ON`):

```powershell
cmake --build build-win-hip --target valinor-launcher
```

Output binary: `build-win-hip\bin\valinor-launcher.exe` (must stay in the same folder as `llama-server.exe` and `llama-common.dll`).

## Automated Self-Test

```powershell
.\build-win-hip\bin\valinor-launcher.exe --self-test --model <path\to\model.gguf> --draft <path\to\draft.gguf>
```
