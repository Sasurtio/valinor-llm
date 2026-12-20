# Avalon-TP Fork Changes & Default History

Living changelog of features, default changes, and stability fixes added on top of upstream `freriadoc/Avalon` in `chaples55/Avalon-TP`.

> **Maintainer rule:** Every feature merge or default change into `main` appends a dated entry here noting affected hardware/models and any override flags.

---

## 2026-12-20 — Native Avalon Autopilot & C++ Default Cleanup

- **Engine-native auto-configuration (`common/avalon-autopilot.{h,cpp}`, `tools/server/server.cpp`, `common/arg.cpp`):**
  - Pre-HIP Linux KFD + DRM sysfs probe detects AMD RDNA3 (`gfx1100`–`gfx1102`), RDNA2 (`gfx1030`–`gfx1032`), and RDNA4 GPUs, checks `/dev/dri/renderD*` access (safe inside 1-GPU LXC containers), filters out iGPUs and busy cards (`< 14 GiB` free VRAM), and automatically enables **TP=2** when two compatible free discrete GPUs are present.
  - Supports symmetric **2× 7900 XT**, **2× 7900 XTX**, single **7900 XT / 7900 XTX**, and **mixed 7900 XT + 7900 XTX** (auto-reordering the larger-VRAM card to rank 0 when `HIP_VISIBLE_DEVICES` is unset and computing `GGML_TP_EXPERT_PCT0` from each card's free post-overhead VRAM slab).
  - RAM-aware sizing of `GGML_CUDA_MOE_ARENA_MARGIN_MB` (`10240` / `4096` / `2048` MiB) and `--cache-ram` (automatically set to `0` under partial host arenas so prompt cache never competes with expert RAM and triggers SSD thrashing on 32/64 GB machines).
  - Fast `no_alloc` GGUF header peeking auto-configures `qwen4exp` vs `nemochonk`, detects DFlash2 / DSpine / DSpine2 / MTP drafters (`-md`), and discovers validated `moe-cache-ranking*.bin` and `nemochonk-en65k.bin` files in the model directory.
  - Added `--avalon-auto <on|off>` (`AVALON_AUTO=0`), `--no-avalon-auto`, and `--avalon-auto-dry-run`.
  - See [docs/AVALON-AUTOPILOT.md](AVALON-AUTOPILOT.md) for the full hardware/RAM matrix and override table.
- **C++ default cleanups (applies even with `--avalon-auto off`):**
  - `GGML_TP_FP16` now defaults to `1` (`ggml/src/ggml-cuda/tp-add-peer.cu`; set `GGML_TP_FP16=0` to disable).
  - `LLAMA_TP_EXPERT_VRAM` for NemoChonk now defaults to `0` (`src/models/nemochonk.cpp`; lets `moe-cache` host experts safely on 20–24 GB cards; set `LLAMA_TP_EXPERT_VRAM=1` to opt in).
  - `LLAMA_STAGES` and `GGML_MOE_CACHE_EXPERT_SPLIT` are now automatically forced off in C++ whenever `LLAMA_TP != 0` (`src/llama-model.cpp`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/moe-cache.cu`).
  - `moe_cache_arena_seed()` now uses `moe_cache_preload_path()` so both `GGML_CUDA_MOE_CACHE_PRELOAD` and `GGML_CUDA_MOE_CACHE_RANKING_PRELOAD` work consistently.

---

## 2026-12-19 — Stability & Feature Rollup (Commits `196afc9f1`..`fa348c07d`)

- **Fixed 1-GPU NemoChonk 16k prefill crash (`fa348c07d`):** Disabled HIP graph capture on ungated FP16 host prefill blocks.
- **Fixed TP=2 partial host-arena crash on 64 GB RAM hosts (`196afc9f1`):** Shared `arena_readers`, `arena_files`/`arena_fds`, cross-session mutex (`arena_mu`), seed completion barrier, and clean drain teardown across TP ranks (`ggml/src/ggml-cuda/moe-cache.cu`). Resolved deterministic `pthread_mutex_lock(NULL)` warmup segfault whenever experts exceeded auto-arena RAM room (`coverage=partial`).
- **Native RDNA3 DSpine & DSpine2 speculative decoding (`fe136c180`, `db25b6c85`, `bce64882e`):** Merged native GPU DSpine (NemoChonk) and DSpine2 (Qwen4-35B-A3B) engines with Wave32 HIP kernels, vectorized `uint4` BF16 bridge/refine kernels, and dual tap coexistence.
- **MAD-Engine & Carnelian RDNA3 optimizations:** Wave32 DPP reductions, `GGML_CUDA_RDNA_HEAD=1`, Wave32 `uint4` router, fused `gu_down`, hoisted IQ4_XS/IQ3_KS decode, and upstream `freriadoc/Avalon` main rebase.

---

## Earlier Fork Milestones

- **Full 2-GPU Tensor Parallel (`LLAMA_TP=1`) for RDNA3:** In-place post-load slicing + VRAM compaction (`LLAMA_TP_COMPACT_VRAM`), disjoint GPU MoE expert caches with zero host RAM duplication, fused `TP_ADD_PEER + HC` allreduce kernels, lock-free stream-1 shared-expert overlap (`GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3`), and exact vocab-split `vtopk` sampling (`qwen4exp` and `nemochonk`).
- **Native RDNA3 GPU DFlash2 drafter:** Block-diffusion speculative decoding for Qwen3.8-Flash-Next/Agnes and NemoChonk-Nano.
- **NemoChonk-Nano-95B-A7B-Preview support:** Built-in chat template upgrade, DSA top-k sparse attention indexer, multi-step GDN rollback snapshots (`snap_stride`), and ungated MoE cache/prefill fast path.
