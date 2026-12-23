# Valinor Cross-Platform Desktop Launcher (`valinor-launcher`)

Lightweight, native desktop configurator, live telemetry monitor, and self-updater for **Valinor** (`llama-server`) on **Windows** and **Linux**.

## Architecture

- **Shared C++17 Core** (`launcher-core`, `gguf-scanner`, `http-client`, `log-parser`, `updater`, `hw-monitor`):
  - **Windows:** Native Win32 **WebView2** desktop shell (zero `WebView2Loader.dll` required), DXGI/D3DKMT/PDH 1 Hz telemetry, delay-loaded `llama-common.dll` ROCm discovery, Job Object process lifecycle, and `valinor-updater.exe` atomic swap & rollback helper.
  - **Linux:** Dynamically loaded **WebKitGTK** desktop shell (zero hard compile/runtime GTK dependency) with automatic `--headless` / browser fallback for servers, DRM sysfs + `/proc` telemetry, zero-ROCm-DT_NEEDED boot (so the ROCm auto-downloader works on fresh installs), `fork/exec` + `PR_SET_PDEATHSIG` process lifecycle, and atomic symlink release updates (`~/.local/share/valinor/current`).
- **Shared Embedded Web UI** (`web/`): Built directly into the binary via CMake (zero Node/npm), sharing all **6 Valinor themes** (`classic`, `soft-dark`, `soft-light`, `soft-blue-dark`, `soft-blue-light`, `dark-purple`) and the layout of the original Windows launcher with equal-height main columns and an independent collapsible Server Output Log card.

## Features

- **Local GGUF Auto-Discovery & Built-in Model Defaults:** Scans configured folders (collapsing multi-shard GGUFs automatically) and populates categorized dropdowns for Models, Drafters, Draft Vocabs, and Vision Projectors (`mmproj`). When the selected model includes a supported built-in MTP drafter, built-in vision encoder, or auto-matched draft vocabulary, **★ Model Default** appears automatically in the respective dropdown.
- **Dynamic Thinking & Reasoning Controls:** Inspects GGUF chat templates and model families to show/hide **Thinking Mode**, **Default Reasoning Level**, **Thinking Token Budget**, and **Preserve Thinking** automatically.
- **Advanced Model Configuration Popup:** Dedicated fixed-height tabbed popup modal for Batch (`-b`), UBatch (`-ub`), GPU Layers (`-ngl`), Valinor VRAM/MoE/speculative flags, live kernel toggles, Extra Args, live CLI preview, and **Copy CLI**.
- **Managed Named API Keys:** Open **⚙ Settings → 🔑 API Keys** to manage named API keys. Create cryptographically random (`val_...`) or custom API keys with **friendly names** (e.g. `"Alice (Laptop)"`, `"Home Assistant"`, `"Cursor IDE"`), mask/reveal full keys, copy in one click, inline-rename, temporarily disable/re-enable without deleting, or delete keys. Keys are stored globally across profiles in `<config_dir>/api-keys.json` (mode `0600` on Linux) and exported to `<config_dir>/api-keys.active.txt` for `llama-server --api-key-file` so raw secrets never appear on the CLI or in logs; **⚡ Hot Reload** automatically authenticates `/dev/reconfigure` requests when auth is active, and changing active keys while running highlights **↻ Apply & Restart**.
- **Consistent Settings Modal:** Fixed-height tabbed Settings window (Appearance, Local Folders, Updates, ROCm Runtime, Hot Reload & Dev) so switching tabs never jumps the window size.
- **ELI5 Tooltips Everywhere:** Every setting includes a plain-English hover/focus tooltip explaining what it does and which hardware/use cases benefit from it.
- **Sub-Second Hot Reload (`/dev/reconfigure`):** Tracks launched vs edited config and lights up **⚡ Hot Reload** when only live-reloadable settings changed (thinking, reasoning level/budget, draft `n_max` clamping, decode deadline, and kernel/MoE flags) — no model reboot needed.
- **Independent Collapsible Server Output Log Card:** Standalone collapsible card below the main workspace with live line count and last-line preview.
- **Self-Updater & One-Click ROCm 10.2:** Tracks `main-latest` (or `stable`) GitHub Releases with SHA-256 verification and one-click rollback, plus automatic GPU family detection (`gfx103X`/`gfx110X`/`gfx120X`) for one-click AMD TheRock 10.2 runtime setup.

## CLI Options

```bash
valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479
valinor-launcher --check-update
valinor-launcher --update
valinor-launcher --rollback
valinor-launcher --self-test
```
