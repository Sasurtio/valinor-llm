# Valinor Autopilot: Hardware, RAM, and Default Configuration Guide

Valinor's `llama-server` includes a built-in auto-configuration pass (**Valinor Autopilot**) that inspects your AMD GPUs, free VRAM, available system/cgroup RAM, and target/draft GGUF headers before ROCm initializes, then applies safe, fast defaults automatically.

In most cases you only need:

```bash
./build/bin/llama-server -m /path/to/model.gguf
```

Or with a drafter (DFlash2, DSpine, DSpine2, or MTP — auto-detected from the draft GGUF header):

```bash
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf
```

---

## Preview What Autopilot Will Pick (`--valinor-auto-dry-run`)

Before loading a multi-gigabyte model (or when filing a bug report), run:

```bash
./build/bin/llama-server --valinor-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]
```

This prints your detected GPUs, free VRAM, available RAM, model expert size, and every resolved environment variable and CLI default in ~20 ms, then exits without touching the GPU.

---

## Supported Hardware Matrix

### Primary Targets (First-Class, Verified)

| GPU Configuration | VRAM | Default Mode | Expert Cache Split (`GGML_TP_EXPERT_PCT0`) | Default Context |
|---|---|---|---|---|
| **1× RX 7900 XT** (`gfx1100`) | 20 GiB | Single GPU | N/A | 262,144 |
| **1× RX 7900 XTX** (`gfx1100`) | 24 GiB | Single GPU | N/A | 262,144 |
| **2× RX 7900 XT** (`gfx1100`) | 20 + 20 GiB | **TP=2** | Auto (~47–48% with draft, 50% without) | 262,144 |
| **2× RX 7900 XTX** (`gfx1100`) | 24 + 24 GiB | **TP=2** | Auto (~48% with draft, 50% without) | 262,144 |
| **Mixed 7900 XT + 7900 XTX** (`gfx1100`) | 20 + 24 GiB | **TP=2** | Auto-proportioned by free post-overhead VRAM slab (~54% XTX / 46% XT, or ~42% / 58% if XT is pinned to rank 0) | 262,144 |

- **Mixed VRAM slot ordering:** When `HIP_VISIBLE_DEVICES` is unset, Autopilot automatically assigns the card with more free VRAM (e.g., 7900 XTX 24 GiB over 7900 XT 20 GiB, or PRO W7900 48 GiB over PRO W7800 32 GiB) to rank 0, where the drafter and output head overhead live. If you explicitly set `HIP_VISIBLE_DEVICES`, your card order is preserved and `GGML_TP_EXPERT_PCT0` is computed proportionally for that order.
- **iGPUs & busy GPUs:** Small integrated GPUs (`< 7 GiB` dedicated VRAM or WDDM `HybridIntegrated`, excluding qualifying Strix Halo unified APUs) and GPUs occupied by another workload (`< 14 GiB` free on 20+ GiB cards, `< 11 GiB` free on 16 GiB cards, `< 8 GiB` free on 12 GiB cards, `< 6 GiB` free on 8 GiB cards) are automatically skipped. If only one discrete GPU is free, Autopilot falls back cleanly to single-GPU mode.
- **LXC / containers:** Autopilot checks `/dev/dri/renderD*` permissions in addition to KFD topology, so a 1-GPU container never falsely tries TP=2 on unbound host GPUs.

### Full Supported AMD GPU Matrix (Linux & Windows)

| GPU Family & SKUs | VRAM Class | Safe Defaults & Guards Applied |
|---|---|---|
| **RDNA4 (`gfx1201` / `gfx1200`)** — RX 9070 XT / 9070 / 9070 GRE, Radeon AI PRO R9700 (32G), RX 9060 / XT (8/16G) | 8 / 12 / 16 / 32 GiB | Full `gfx12` WMMA + LDS barrier + NT GDN paths; `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched; `n_ctx` 262k (32G) / 131k (16G ≥14G free) / 65k (16G desktop) / 32k (12G) / 16k (8G); `qwen4exp` `-b/-ub` 32768 (32G) / 8192 (16G 1×, 16384 2×) / 4096 (12G) / 2048 (8G) |
| **RDNA3 Navi 31 (`gfx1100`)** — RX 7900 XTX (24G) / XT (20G) / GRE (16G), PRO W7900 (48G) / W7800 (32G) | 16–48 GiB | Linux KFD: `GGML_CUDA_MOE_SHEXP_STREAM=5`, `GPU_MAX_HW_QUEUES=3` for `qwen4exp`. **Windows WDDM:** `SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched |
| **RDNA3 Navi 32/33 (`gfx1101` / `gfx1102`)** — RX 7800 XT (16G), RX 7700 XT (12G), PRO W7700 (16G), RX 7600 / XT (8/16G), PRO W7600 / W7500 | 8 / 12 / 16 GiB | Conservative `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched; VRAM-tiered `n_ctx` and `n_batch` |
| **RDNA3.5 Strix Halo (`gfx1151`)** — Radeon 8060S / 8050S (unified LPDDR5X) | ≥ 16 GiB UMA | Detected as `unified`; single-GPU only, `reserve=1536`, host `margin ≥ 6144`, `cache_ram ≤ 8192`, `SHEXP_STREAM=0` |
| **RDNA2 (`gfx1030`–`gfx1032`)** — PRO W6800 / V620 (32G), RX 6950/6900/6800 XT (16G), RX 6750/6700 XT (12G), RX 6650/6600 XT / W6600 (8G) | 8 / 12 / 16 / 32 GiB | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched, VRAM-tiered `n_ctx` and `n_batch` |
| **8 GiB Dense-Weight Guard** | 8 GiB | Checks `dense_per_rank + 2.5 GiB ≤ free VRAM` so 5+ GiB dense models (NemoChonk / Qwen3.8 single-GPU) safely decline instead of OOMing, while Qwen4-35B (`~2.5 GiB` dense) runs safely at `ctx=16384, batch=2048` |
| **Same-GPU TP (`LLAMA_TP=1 LLAMA_TP_SAME_GPU=1`)** | Opt-in 1× dGPU | Splits VRAM across 2 virtual ranks, halves VRAM tier (`ctx=16384, batch=2048` on 16 GiB), keeps `SHEXP_STREAM=0` |
| **Windows (AMD HIP)** | Any above | Pre-HIP `GlobalMemoryStatusEx` (physical + commit headroom) + `DXGI` + `D3DKMT` local-VRAM probe; auto-hides iGPUs via `HIP_VISIBLE_DEVICES`; uses `WIN_PAGE_CACHE` when experts fit or bounded Direct-I/O `WIN_ARENA` when streaming from SSD |
| **Non-AMD / CPU-only** | No-op | Autopilot stays inactive; standard `llama-server` behavior |

---

## Continuous RAM Sizing (Any Host RAM: 16 GB – 256+ GB)

Valinor keeps dense weights and the hot MoE expert cache in VRAM, and holds cold MoE experts (+ PLE tables) in host RAM. Rather than brittle 32/64/128 GB step cliffs, Autopilot uses smooth 512-MiB-aligned proportional formulas so non-power-of-two capacities (**24, 48, 80, 96, 192 GB**) are sized accurately without wasting RAM or risking OOM:

- **OS/runtime safety margin (`GGML_CUDA_MOE_ARENA_MARGIN_MB`, Linux & Windows):** Sized from **currently free/available RAM** (`avail_mib`, clamped on Windows by `ullAvailPageFile` commit headroom and on Linux by cgroup v2 limits) rather than total RAM: `clamp(floor_512(avail * 8.5%), min_m, 10240)` on Linux (`10%` on Windows, scaling `min_m` down to `avail / 3` on ultra-low `< 8 GiB` free hosts so the arena is never starved), with a generalized `-1024 MiB` rescue nudge if routed experts barely miss fitting 100% in RAM (`PIN_ALL`). When routed experts spill into SSD streaming (`PARTIAL_ARENA` on Linux / `WIN_ARENA` on Windows), the proportional margin rises to **`11%` Linux / `15%` Windows** (`6144` / `7168 MiB` floor at ≥ 48 GiB available RAM, `+2048 MiB` under dual-GPU TP=2), plus a smooth **active-pressure cushion** (`+floor_512((in_use - total/4) / 16)`, up to `+2048 MiB`, capped at `20%` Linux / `25%` Windows of currently free RAM) whenever `> 25%` of total RAM is already occupied by running apps. Higher values keep **more** system RAM free outside the arena.
- **Bounded Windows SSD Streaming (`WIN_ARENA`):** When experts exceed currently available RAM room on Windows (e.g., 101.8 GiB Agnes on 32–64 GB hosts), Autopilot emits `GGML_CUDA_MOE_ARENA_MB=auto` and `GGML_CUDA_MOE_ARENA_MARGIN_MB=<margin>`, `llama_model_loader` skips `PrefetchVirtualMemory` on `_exps`/`_chexps` tensors and releases copied dense weights from the Windows working set (`VirtualUnlock`), `moe-cache` allocates a strictly bounded `VirtualAlloc` + 8-thread `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct-I/O host arena (respecting live `ullAvailPhys` AND WDDM's upcoming-VRAM commit charge on `ullAvailPageFile`, pinning up to WDDM's safe GART cap and staging any tail), and disk-backed lazy tensors (`per_layer_token_embd`) release faulted pages from the active working set back onto Windows's Standby list after prefill / every 256 decode tokens so `ullAvailPhys` never starves.
- **PLE n-gram table (`per_layer_token_embd`, `~35.8 GiB` on Qwen3.8):** Tracked separately from routed MoE experts (`~48.6 GiB` on `IQ3_KS`, `~62 GiB` on `Agnes IQ4_XS`). Autopilot only keeps PLE in RAM when `experts + ple + 2 × margin ≤ avail` **and** any user-requested `--cache-ram` still fits alongside it; otherwise Autopilot automatically emits `LLAMA_PLE_RAM=0` so PLE stays mmap'd in the OS page cache (and Standby-released on Windows) while routed experts use `PIN_ALL` or the bounded host arena. Override explicitly with `LLAMA_PLE_RAM=1` or `LLAMA_PLE_RAM=0` (or the **PLE in RAM** toggle in `valinor-launcher.exe`).
- **Prompt cache (`--cache-ram`):** `0` whenever `PARTIAL_ARENA` / `WIN_ARENA` is expected or post-resident headroom is `< 6 GiB`; otherwise `clamp(floor_512((headroom - 4096) * 45%), 1024, 32768)` on Linux (`40%` on Windows, capped at `8192` on Strix Halo unified memory). When a large PLE table is mmap'd on disk, auto `--cache-ram` scales more gently (`30%` Linux / `25%` Windows, capped at `12288 MiB`) to keep plenty of OS page cache warm for PLE reads.
- **GPU-mapped pinned host sparse KV (`--kv-host-sparse`):** Automatically enabled on discrete AMD GPUs for sparse-attention architectures (`qwen4exp`, `nemochonk`) when host RAM has comfortable room (`experts + host_kv + margin + 2 GiB ≤ avail`, so it never pushes MoE experts into `PARTIAL_ARENA`/`WIN_ARENA`) **and**:
  1. **High-VRAM dual-GPU TP (`2× 20+ GiB`, `min_free ≥ 18 GiB/card`, i.e., `40+ GiB` combined):** stays **off (`--no-kv-host-sparse`)** by default through `512K` context (and `1M` NemoChonk on `2× 20 GiB` / `1M` Qwen4-35B on `2× 24 GiB`), keeping sparse KV in VRAM for `+15–18%` faster decode and freeing `3.3–4.2 GiB` host RAM; auto-enables only when sparse KV would consume `≥ 3.5 GiB` **and** `≥ 22%` of post-dense VRAM per card (e.g., `1M` Qwen4/Qwen3.8 on `2× 7900 XT` or `1M` Qwen3.8 on `2× 7900 XTX`).
  2. **Single-GPU or `≤ 16 GiB/card` setups:** auto-enables when context exceeds `262,144` (`512K–1M+`) on `< 32 GiB`-free cards, **or** when sparse KV would consume `≥ 1.5 GiB` and `≥ 14%` of post-dense free VRAM per card (e.g., `1× 16 GiB` RX 9070 XT running Qwen4-35B at `262K`).
  Default `262K` on 20–24 GiB GPUs, `131K` on 16 GiB GPUs, Strix Halo unified memory APUs, and dense `muse-glimmer` stay **off** by default. When enabled (auto or user), Autopilot deducts the host sparse KV footprint (including MQA replication across TP=2 ranks) from `avail_ram` before sizing `arena_margin_mib`, `LLAMA_PLE_RAM`, and `--cache-ram`. Override explicitly with `--kv-host-sparse`, `--no-kv-host-sparse`, or `LLAMA_KV_HOST_SPARSE=0|1`.
- **Dynamic Prefill VRAM Reclamation (`--ubatch-fit-nkv`, `--spec-skip-prefill-taps`, `--spec-prefill-evict`, `--mmproj-lazy-gpu`):** Every path defaults to `off`/`0` in C++ and is independently controllable via CLI or env var; Autopilot applies hardware- and RAM-safe defaults on MoE models (`qwen4exp`, `nemochonk`):
  - **`--ubatch-fit-nkv`:** Auto-enabled on MoE models (zero RAM cost, instant no-op when full-ctx `n_ubatch` already fits, up to `3.4×` faster prefill on `512K–1M` contexts by bucketing on live `n_kv` including Qwen4's `480 Ki` `qsa_tiles` cap).
  - **`--mmproj-lazy-gpu`:** Auto-enabled on discrete-GPU MoE models (Linux & Windows) when `--mmproj` is supplied (without `--no-mmproj-offload`) and host RAM comfortably holds `experts + mmproj + margin + 2 GiB`. Keeps projector weights in host RAM (`0 MiB` idle VRAM; `+1.25 GiB` on Qwen4 / up to `+3.9 GiB` combined with `--spec-prefill-evict` on NemoChonk Pixtral 9070 XT and `+2.7–2.8 GiB` rank-0 `moe-cache` on 2× 7900 XT TP=2; `+5.8%–54.5%` decode depending on VRAM pressure) and stages into `moe-cache` on demand in `~18–140 ms`. Deducts `mmproj` from available host RAM before sizing `--kv-host-sparse` and `--cache-ram`.
  - **`--spec-prefill-evict 16384`:** Auto-enabled on single-slot (`--parallel 1`) native GPU DFlash2/DSpine discrete-GPU MoE hosts (Linux & Windows) when free VRAM `< 22 GiB` (8–20 GiB cards) or (`ctx ≥ 512K` and free VRAM `< 32 GiB`), **only** when `!PARTIAL_ARENA` and post-resident headroom `≥ draft_shadow + 2 GiB`. Reclaims `~580–1,123 MiB` of `moe-cache` VRAM during long prefill (`+51%–68%` faster 137K prefill on 16 GiB RX 9070 XT, `+859–1,282 MiB` on 2× 7900 XT Agnes) with `~11–58 ms` restore before decode.
  - **`--spec-skip-prefill-taps`:** Auto-enabled on single-slot native DFlash2/DSpine MoE hosts whenever `--spec-prefill-evict > 0` or `ctx ≥ 65536` (`-49 MiB` fixed compute buffer on non-tail chunks).
  - Strix Halo unified APUs, dense `muse-glimmer`, tight-RAM `PARTIAL_ARENA` hosts (Phases 2B/3), and `--parallel > 1` / `LLAMA_DFLASH_NATIVE=0` (Phases 2A/2B) leave the corresponding features off automatically.

| Host RAM (Typical Avail) | Auto Margin (Linux / Win) | Qwen4-35B (`~31 GiB` host) | NemoChonk IQ3 (`32.9 GiB` exp) | NemoChonk MXFP4 (`45.9 GiB` exp) | Qwen3.8 IQ3 (`48.6 GiB` exp + `35.8 GiB` PLE) |
|---|---|---|---|---|---|
| **24 GB** (~22 GiB) | `2048` / `2048` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **32 GB** (~29 GiB) | `2048` / `3072` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **48 GB** (~44 GiB) | `3584` / `4096` | `PIN_ALL`, `cram=2048` | `PIN_ALL`, `cram=1536` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **64 GB** (~60 GiB) | `5120` / `5632` | `PIN_ALL`, `cram=8704` | `PIN_ALL`, `cram=8192` | `PIN_ALL`/`PARTIAL` (`cram=0`) | `PIN_ALL`, `ple=disk`, `cram=0` |
| **80 GB** (~74 GiB) | `6144` / `7168` | `PIN_ALL`, `cram=14848` | `PIN_ALL`, `cram=13824` | `PIN_ALL`, `cram=8192` | `PIN_ALL`, `ple=disk`, `cram=4608` |
| **96 GB** (~90 GiB) | `7680` / `9216` | `PIN_ALL`, `cram=21504` | `PIN_ALL`, `cram=20480` | `PIN_ALL`, `cram=14848` | `PIN_ALL`, `ple=disk`, `cram=8704` |
| **128 GB** (~120 GiB) | `10240` / `10240` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=26624` | `PIN_ALL`, `ple=RAM`, `cram=9728` |
| **192–256 GB** | `10240` / `10240` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `ple=RAM`, `cram=32768` |

> **64 GB RAM recommendation:** For NemoChonk-Nano on 64 GB DDR5, **IQ3_XXS (`32.9 GiB` experts)** is 100% RAM-resident (`PIN_ALL`) with zero SSD reads after load. **MXFP4 (`45.9 GiB` experts)** runs via the partial host arena (`--cache-ram 0` automatically set to prevent prompt-cache RAM pressure) and streams cold experts from your NVMe during prefill.

---

## Model & Drafter Defaults Applied Automatically

Autopilot activates for Valinor supported architectures (`qwen4exp`, `nemochonk`, `muse-glimmer`, and `nemotron_h_moe`). All other GGUF architectures (`llama`, `qwen2`, `qwen3`, `deepseek2`, etc.) are left completely untouched.

| Setting | `qwen4exp` (Qwen3.8 / Agnes / Qwen4-35B) | `nemochonk` (NemoChonk-Nano) | `nemotron_h_moe` (Cascade-3-30B-A3B) | `muse-glimmer` (Muse-Glimmer-1.5-30B, Dense) |
|---|---|---|---|---|
| Offload & MoE | `-ngl 99` | `-ngl 99 -cmoe`, `LLAMA_TP_EXPERT_VRAM=0` | `-ngl 99 -cmoe`, `LLAMA_TP_EXPERT_VRAM=0` (auto `PRELOAD_ALL` 100% resident on 2× 20+ GiB TP) | `-ngl 99` when weights fit in VRAM (`DENSE_VRAM`, zero-bloat load-time TP=2), or `-ngl` auto partial offload (`DENSE_PARTIAL`) when a large quant (`BF16`/`Q8_0`) exceeds free VRAM; no MoE flags |
| Attention & KV | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` (ultra-compact ~362 MiB KV+SSM at 262k 1× / ~181 MiB/rank TP=2; `--kv-host-sparse` stays off) | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` |
| Default Context (`-c`) | `262144` (20+ GiB) / `131072` (16 GiB) / `65536` (12 GiB) | `262144` (20+ GiB) / `131072` (16 GiB) / `65536` (12 GiB) | `262144` (16+ GiB, ≥13 GiB free) / `131072` (12 GiB) / `65536` (8 GiB) | Dynamically sized from post-weight/draft headroom (`262144`..`16384`) |
| Batch (`-b / -ub`) | `32768` (20+ GiB, ≥48 GB RAM) / `16384` (16 GiB TP=2) / `8192` (16 GiB 1× or partial) / `4096` (12 GiB) / `2048` (8 GiB) | `16384 / 16384` (20+ GiB w/ headroom) / `2048 / 2048` | `8192 / 8192` (≥ 12 GiB free — empirically +14.8% faster 16k prefill than `16384`, avoids L2 spill & halves scratch VRAM) / `4096` (tight 12 GiB) / `2048` (8 GiB / same-GPU TP) | `4096 / 4096` (≥ 3 GiB post-weight/draft/mmproj headroom), scaling smoothly to `2048` / `1024` on tighter single-GPU configs |
| VRAM Reserve | `GGML_CUDA_MOE_CACHE_RESERVE_MB=1024` (`1280` Win ≤12 GiB, `1536` Strix Halo, `768` same-GPU TP) | `GGML_CUDA_MOE_CACHE_RESERVE_MB=1024` (`ub ≥ 16384`) / `768` (`ub ≤ 8192`, `1280` Win ≤12 GiB, `1536` Strix Halo) | `GGML_CUDA_MOE_CACHE_RESERVE_MB=768` (`1024` if user sets `ub ≥ 16384`, `1280` Win ≤12 GiB, `1536` Strix Halo) | Not applicable (dense model; no `moe-cache` env vars emitted) |
| OOM Spare | `GGML_CUDA_OOM_SPARE_MB=512` (≥14 GiB free, 1× & 2× TP) / `256` (<14 GiB free or same-GPU TP) | Same (`512` ≥14 GiB free / `256` <14 GiB free) | Same (`512` ≥14 GiB free / `256` <14 GiB free) | Not applicable (dense model) |
| Tail Skip | `--moe-tail-skip 5` (512-expert Qwen3.8 only) | Default (`7`) | Default | Not applicable |
| RDNA Kernels | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GGML_CUDA_QWEN4_HC_DP4A=1`, `GGML_CUDA_QWEN4_HC_REPACK=3`, `GGML_CUDA_MMQ_J_MAX=64`, `GGML_CUDA_RDNA_HEAD=1` | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GGML_CUDA_RDNA_HEAD=1`, `GGML_CUDA_NEMOCHONK_PREFILL_RING=1`, `GGML_CUDA_MOE_FUSE_MERGE_REDUCE=1` | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GGML_CUDA_RDNA_HEAD=1`, `GGML_CUDA_SSM_SSD=1`, `GGML_CUDA_SSM_CONV_BIAS_FUSE=1`, `GGML_CUDA_SSM_DT_FUSE=1`, `GGML_CUDA_MAMBA2_POST_FUSE=1`, `GGML_CUDA_NEMOCHONK_PREFILL_RING=1`, `GGML_CUDA_MOE_FUSE_MERGE_REDUCE=1` (plus `GGML_TP_DECODE_P2P=1` / `GGML_TP_PREFILL_P2P=1` on Linux 2× TP) | `GGML_CUDA_RDNA_HEAD=1`, `GGML_TP_SDMA_MIN_TOK=64` (2× TP) |
| **DFlash2 / DSpine** (`-md`) | `--spec-type draft-dflash --spec-draft-n-max 7` (causal Qwen4-35B) or `6` (non-causal) `--spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_DFLASH_NT=1` | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0`, `LLAMA_DFLASH_HEAD_Q4=1`, `LLAMA_DFLASH_CONF=0.15`, `LLAMA_DFLASH_FULL_WINDOW=4096` + auto `nemochonk-en65k.bin` | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_DFLASH_NT=1`, `LLAMA_DFLASH_HEAD_Q4=1`, `LLAMA_DFLASH_WEIGHT_Q4=1` (`545 MiB` VRAM, `1.43 ms`/round) + calibrated `LLAMA_DFLASH_G` (`5.2..6.6` 2× TP / `7.0..11.2` 1×) | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_DFLASH_NT=1`, `LLAMA_DFLASH_HEAD_Q4=1`, `LLAMA_DFLASH_WEIGHT_Q4=1` |
| **DSpine2** (`-md`) | `--spec-type draft-dspine2 --spec-draft-n-max 7 --spec-draft-p-min 0.0` | Same | N/A | N/A |
| **MTP** (`-md`) | `--spec-type draft-mtp --spec-draft-n-max 4 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_MTP_WINDOW=4096` | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.0 -ubd 256`, `LLAMA_MTP_WINDOW=4096` + auto `nemochonk-en65k.bin` | N/A | `--spec-type draft-mtp --spec-draft-n-max 7 -ubd 256 -ctkd q8_0 -ctvd q8_0` |
| Companion files | Auto-detects `moe-cache-ranking*.bin` in the model directory (validated against `n_layers` & `n_experts`) | Same + auto-detects `nemochonk-en65k.bin` beside draft/model | Auto-detects `moe-cache-ranking*.bin` if present | Tracks `--mmproj` VRAM footprint automatically |

---

## Override Precedence & Manual Controls

Precedence is strictly:

```
Explicit CLI flag  >  Explicit environment variable  >  Valinor Autopilot  >  C++ built-in default
```

| Goal | How to Override |
|---|---|
| Disable Autopilot completely | `--valinor-auto off` (or `--no-valinor-auto`, or `VALINOR_AUTO=0`) |
| Force single-GPU on a 2-GPU machine | `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0` |
| Force layer split instead of TP=2 | `-sm layer` (automatically blocks auto-TP) |
| Pin exact GPU order (e.g., mixed XT+XTX) | `HIP_VISIBLE_DEVICES=0,1` |
| Override TP expert split ratio | `GGML_TP_EXPERT_PCT0=48` |
| Keep more system RAM free (avoid host RAM OOM on long prompts) | `GGML_CUDA_MOE_ARENA_MARGIN_MB=8192` (higher = more free RAM, smaller arena) |
| Keep more GPU VRAM free (or tighten for bleeding-edge decode cache) | `GGML_CUDA_MOE_CACHE_RESERVE_MB=1280` / `512` (higher = more free VRAM; lower = larger expert cache) |
| Tune reusable OOM spare pool (held back before `moe-cache` sizing) | `GGML_CUDA_OOM_SPARE_MB=1024` / `256` / `0` (additive with reserve; reusable on eager elided rescues) |
| Override context / batch / prompt cache | `-c 131072`, `-b 4096 -ub 4096`, `--cache-ram 0` |
| Disable host expert arena (use OS page cache) | `GGML_CUDA_MOE_ARENA_MB=0` (or `GGML_CUDA_MOE_ARENA_MB=0 GGML_CUDA_MOE_PIN=0`) |
| Control PLE n-gram table RAM residency | `LLAMA_PLE_RAM=0` (keep mmap'd on disk/page cache) or `LLAMA_PLE_RAM=1` (force resident in RAM) |
| Force sparse-attention KV host offload on or off | `--kv-host-sparse` / `--no-kv-host-sparse` (or `LLAMA_KV_HOST_SPARSE=1` / `0`) |
| Control live `n_kv` bucket `ubatch_fit` | `--ubatch-fit-nkv` / `--no-ubatch-fit-nkv` (or `LLAMA_UBATCH_FIT_BY_NKV=1` / `0`) |
| Control non-tail speculative tap skipping | `--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps` (or `LLAMA_DFLASH_SKIP_TAPS=1` / `0`) |
| Control native DFlash2/DSpine prefill VRAM eviction | `--spec-prefill-evict N` (`0` = off; or `LLAMA_DFLASH_PREFILL_EVICT_TOKENS=N`) |
| Control RAM-resident lazy-GPU `--mmproj` | `--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu`, `--mmproj-gpu-ttl SEC` (or `LLAMA_MMPROJ_LAZY_GPU=1` / `0`) |
| Opt back into NemoChonk direct VRAM experts | `LLAMA_TP_EXPERT_VRAM=1` |
| Disable FP16 TP allreduce | `GGML_TP_FP16=0` |

---

## Linux Host Tuning (Recommended for ROCm)

To keep Linux memory compaction from evicting KFD GPU queues during large expert registrations:

1. Allow unlimited memlock (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in systemd).
2. Set `vm.compact_unevictable_allowed = 0` (`sudo sysctl -w vm.compact_unevictable_allowed=0`).
3. On multi-GPU hosts, keep PCIe runtime PM disabled on the GPUs (`echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control`) to avoid amdgpu PSP resume wedges on idle cards.
