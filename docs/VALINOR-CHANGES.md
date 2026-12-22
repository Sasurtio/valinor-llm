# Valinor Fork Changes & Default History

Living changelog of features, default changes, and stability fixes added on top of upstream `freriadoc/Avalon` in `chaples55/valinor-llm`.

> **Maintainer rule:** Every feature merge or default change into `main` appends a dated entry here noting affected hardware/models and any override flags.

---

## 2026-12-21 — GPU-Mapped Pinned Host Sparse KV (`--kv-host-sparse`) + Prefill Staging + Autopilot Auto-Sizing

- **Zero-split GPU-mapped pinned host buffer (`ggml/include/ggml-backend.h`, `ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`):**
  - Added `ROCm<n>_Mapped` / `CUDA<n>_Mapped` (`ggml_backend_dev_mapped_buffer_alloc_t` / `ggml_backend_cuda_mapped_buffer_alloc`), backed by `hipHostMalloc(hipHostMallocMapped | hipHostMallocPortable)` / `cudaHostAlloc(Mapped | Portable)` with strict `dev_ptr == host_ptr` verification so GPU kernels and host checkpointing/serialization share a single address without CPU graph splits (`splits = 1`, single-split HIP graph decode preserved on both Windows WDDM and Linux ROCm KFD).
- **Sparse-layer host KV placement, coalesced writes, & one-copy prefill staging (`include/llama.h`, `src/llama-kv-cache.{h,cpp}`, `src/llama-memory-hybrid*.{h,cpp}`, `src/llama-model.cpp`, `src/models/{qwen4exp,nemochonk}.cpp`, `common/{common,arg,speculative}.*`):**
  - Added `--kv-host-sparse` / `--no-kv-host-sparse` (env `LLAMA_ARG_KV_HOST_SPARSE` / `LLAMA_KV_HOST_SPARSE`): places sparse attention layers' K/V cache in `ROCm<n>_Mapped` / `CUDA<n>_Mapped` while keeping indexer KV, GDN/GDP recurrent state, Hadamard rotation matrices (`rot_k`, `rot_v`), and speculative draft KV in VRAM. Supports `qwen4exp` (QSA), `nemochonk` (MQA), and `glm5-next` (DSA).
  - Writes quantized K/V rows via coalesced `f32`-word `store_rows_kv()` to avoid uncoalesced byte PCIe writes; excludes host-mapped sparse KV layers from `get_lendable_kv()` so `moe-cache` lends only VRAM indexer tail rows.
  - Added `llama_kv_cache::stage_host_kv_to_vram()` (capped by `LLAMA_KV_HOST_STAGE_MAX_MB`, default `600` MiB/tensor) for multi-tile FlashAttention prefill (`n_tokens >= 64`): performs one coalesced `f32` `ggml_dup` per sparse layer into temporary VRAM instead of re-reading host K/V across every Q-tile, recovering up to **2.63×** Qwen4 prefill throughput.
- **Intelligent Valinor Autopilot auto-enable / auto-disable (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Auto-enables `--kv-host-sparse` on discrete AMD GPUs for `qwen4exp` and `nemochonk` when host RAM comfortably fits experts + host sparse KV + OS margin (`+2 GiB` safety buffer, never pushing experts into `PARTIAL_ARENA`/`WIN_PAGING`) AND either context exceeds `262144` on `< 32 GiB`-free GPUs (`512K–1M`) OR sparse KV would consume `≥ 1.5 GiB` and `≥ 14%` of post-dense free VRAM per card (e.g., 16 GiB RX 9070 XT at `262K` Qwen4-35B).
  - Keeps default `262K` on 20–24 GiB GPUs, `131K` on 16 GiB GPUs, Strix Halo unified memory APUs, and dense `muse-glimmer` OFF by default; deducts estimated host sparse KV (including MQA replication under TP=2) from available host RAM before sizing `arena_margin_mib`, `LLAMA_PLE_RAM`, and `--cache-ram`. Explicit `--kv-host-sparse` / `--no-kv-host-sparse` / `LLAMA_KV_HOST_SPARSE` always wins.
- **Verified on RX 9070 XT (16 GiB Windows ROCm 10.2) & CT121 (2× RX 7900 XT TP=2 Linux ROCm 10.2, 120 GiB RAM):**
  - `test-valinor-autopilot`: all checks passed (including 5 new `kv_host_sparse` policy test suites).
  - **RX 9070 XT (`Qwen4-35B-UD-Q4_K_XL` + DFlash2):** Freed `2,080 MiB` (262K), `4,160 MiB` (512K), and **`8,320 MiB`** (1M, lifting dedicated `moe-cache` **8.7×** from `1,077 → 9,397 MiB`); staged prefill reached **`3,598.6 t/s`** at 137K/262K (`+0.8%` vs VRAM OFF), **`2,825.6 t/s`** at 137K/512K (`+DFlash: 85.6 t/s` decode), and **`1,317.3 t/s`** at 137K/1M (`+DFlash: 88.0 t/s` decode). `NemoChonk-Nano-IQ2_XXS` verified 100% greedy parity up to 108K and `248,900`-token 512K needle retrieval (`796.1 t/s` pp, `78.49 t/s` tg).
  - **CT121 2× RX 7900 XT TP=2 (`Qwen4-35B-IQ4K` & `NemoChonk-IQ3_XXS` + DFlash2):** 512K staged prefill within `1.7%–2.8%` of VRAM OFF (`7,003.6` vs `7,202.5 t/s` on Qwen4 118K; `3,102.1` vs `3,157.4 t/s` on NemoChonk 87K); 1M Qwen4 `6,449.4 t/s` pp / `112.72 t/s` tg. Verified **6-turn `569,074`-token (>512K) live conversation** with `--cache-ram 16384`: parked `569,034 tok` (`7,709.4 MiB`, `ckpts 7→2`), branched to 142K, restored `569,034/569,074 tok` in `2.33 s` (`109.04 t/s` decode, all 4 needles recalled in reverse, `100%` hit rate, zero RAM leak).

---

## 2026-12-21 — Autopilot PLE Accounting, Large `--cache-ram` Auto-Eviction, & Launcher PLE Toggle

- **Separate PLE (`per_layer_token_embd`) tracking in Autopilot (`common/valinor-autopilot.{h,cpp}`):**
  - Split `ple_bytes` out from `expert_bytes` during GGUF header probing so routed MoE expert arena sizing (`PIN_ALL` vs `PARTIAL_ARENA`) reflects actual MoE experts (`~48.6–62 GiB` on Qwen3.8-Flash-Next/Agnes) rather than double-counting the `~35.8 GiB` n-gram PLE table.
  - Mirrors `llama-model.cpp`'s PLE RAM residency check (`experts + ple + 2 × margin ≤ avail`) and **automatically emits `LLAMA_PLE_RAM=0`** when an explicit user `--cache-ram` (including `-1` unlimited) would not fit alongside a RAM-resident PLE table (e.g., 128 GB hosts passing `--cache-ram 32768`), while always honoring explicit `LLAMA_PLE_RAM=0/1` overrides.
  - Sizes auto `--cache-ram` cleanly on 80–96 GB hosts with disk-backed PLE (`30%` Linux / `25%` Windows of excess headroom, capped at `12288 MiB` to preserve OS page cache for PLE reads) and marks `params.cache_ram_set = true` so `server-context.cpp` does not zero out Autopilot's prompt cache when total GGUF size exceeds physical RAM.
- **Windows `LLAMA_PLE_RAM` support (`src/llama-mmap.cpp`):**
  - Implemented `llama_mmap::make_resident()` on Windows via chunked `PrefetchVirtualMemory` and `llama_host_room_bytes()` via `GlobalMemoryStatusEx` (`ullAvailPhys`) so `LLAMA_PLE_RAM=0/1` and auto-fit behave consistently on Windows and Linux.
- **UI toggle in `valinor-launcher.exe` (`tools/valinor-launcher/valinor-launcher.cpp`):**
  - Added the **PLE in RAM** toggle (`Auto` / `RAM` / `Disk`) beside the Autopilot checkbox with live plan re-evaluation when `Cache RAM` changes, `LLAMA_PLE_RAM` env emission for Launch & Copy CLI, `PleRam` persistence in `launcher.ini` and saved profiles, and automated `--self-test` verification.

---

## 2026-12-20 — Muse-Glimmer-1.5-30B Full Support (All Quants, Zero-Bloat TP=2, Native GPU DFlash2, Vision & Autopilot)

- **Model graph, NVFP4 scale fix, & `inkling2` tokenizer (`src/models/muse-glimmer.cpp`, `src/llama-vocab.cpp`, `src/llama-graph.{h,cpp}`, `src/models/dflash.cpp`):**
  - Fixed silent NVFP4 corruption in `src/models/muse-glimmer.cpp` by wiring `wqkv_gate_s`, `ffn_up_s`, `ffn_gate_s`, and `ffn_down_s` into `build_lora_mm` / `build_ffn`.
  - Ported early last-layer token cropping (`inp_out_ids`, upstream `#33734`), `rope_pattern = is_swa_impl`, `LLM_FFN_GELU_ERF` (upstream `#34431`), and `llama_tp_wrap` TP allreduce points after `wo` and `build_ffn`.
  - Added `inkling2` pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_GPT4O`, `special_bos_id = LLAMA_TOKEN_NULL`, `ignore_merges = true`) and `<|eot|>` EOT/EOG handling in `src/llama-vocab.cpp`.
- **Zero-bloat load-time 2-GPU Tensor Parallel (`src/llama-tp.{h,cpp}`, `src/llama-model.cpp`, `src/llama-context.cpp`):**
  - Added `ranges_for_muse_glimmer`, `localize_muse_glimmer`, `llama_tp_pre_alloc()`, and `llama_tp_load_sliced_data()`: slices Q/K/V/O, FFN gate/up/down, and `output.weight` (`101,024` rows/rank) **before** VRAM allocation and streams sliced data directly from GGUF in 16 MiB chunks, keeping peak VRAM at 1.0× sliced size (allowing `UD-Q5_K_L/XL`, `UD-Q6_K_XL`, and `Q8_0` to load onto 2× 20 GiB RX 7900 XT without OOMing). Supports exact `vtopk` vocab split and `LLAMA_TP_SAME_GPU=1`.
- **Native GPU DFlash2 (`N=6656` + `NVFP4`) (`ggml/src/ggml-cuda/dflash2*.{cu,cuh}`, `common/speculative.cpp`):**
  - Templated `conv_rms_quant_kernel<K_CONV, MAX_J>` (`MAX_J=3` for `H<=3072`, `MAX_J=8` for `H<=8192`) and lifted the `N <= 3072` guard to `8192`.
  - Added `df2_read_scalar_f32()` and NVFP4 `.scale` folding into weight & target `output.weight` conversion so all 4 DFlash2 quants (`Q4_K_M`, `NVFP4`, `Q8_0`, `BF16`) and NVFP4 targets run natively on GPU.
- **Muse Glimmer 1.5 Vision (`tools/mtmd/clip*.{h,cpp}`, `tools/mtmd/models/muse-glimmer.cpp`, `tools/mtmd/mtmd.cpp`, `gguf-py/gguf/constants.py`, `conversion/muse_glimmer.py`):**
  - Ported `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`"muse-glimmer-1.5"`, upstream `#35153` + `#35195`): BF16 accumulation, row-major `ij` position encoding, and exact `pt=2` split temporal Conv3d (`v.patch_embd.weight` + `v.patch_embd.weight.1`).
- **Valinor Autopilot & Win32 Launcher (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`, `tools/valinor-launcher/valinor-launcher.cpp`):**
  - Added `muse-glimmer` to Autopilot with dense TP VRAM fit checks (`DENSE_VRAM` / `DENSE_PARTIAL`), `--mmproj` VRAM tracking, DFlash2 `n_max=7` + `LLAMA_DFLASH_NT=1` + automatic `HEAD_Q4`/`WEIGHT_Q4` when GPU0 headroom is tight, and automatic `LLAMA_TP_VOCAB_SPLIT=0` when `--parallel > 1` or `LLAMA_DFLASH_NATIVE=0` runs ggml DFlash under TP=2.
  - Prevented Win32 launcher from auto-attaching Qwen4's `en-fr.bin` draft vocab to `muse-glimmer`.
- **Verified on x399 (2× RX 7900 XT `gfx1100`, ROCm 10.2):**
  - `test-valinor-autopilot` passed; `test-llama-archs -a muse-glimmer` 4/4 passed (`NMSE 4.15e-09`); `test-backend-ops` NVFP4 `MUL_MAT` 48/48 passed on `ROCm0`.
  - Live zero-flag Autopilot decode speeds (2× 7900 XT TP=2 + Native GPU DFlash2): `UD-IQ2_XXS` **`107.6–125.9 tok/s`**, `UD-Q4_K_XL` **`99.1–137.2 tok/s`** (**3.33×** vs `29.8 tok/s` stock ggml DFlash; **2.59×** vs `38.3 tok/s` 1× GPU), `NVFP4` + `dflash-NVFP4` **`89.2–112.7 tok/s`** (`100.0%` accept on primes, `82.9%` on code), `UD-Q5_K_L` (`18.41 GiB`) **`83.8–100.6 tok/s`** (`9.89 / 9.92 GiB` pure TP=2). Vision (`mmproj-Q4_K_M`), ATEM tool calls, `reasoning_effort`, `--cache-ram` (`2472/2484` hit), `--parallel 2 --kv-unified`, and `LLAMA_TP_SAME_GPU=1` all verified.

---

## 2026-12-20 — Autopilot Override Visibility & Linux `PARTIAL_ARENA` Margin Polish

- **Reflect explicit user overrides in `[valinor-auto] plan:` and dry-run output (`common/valinor-autopilot.{h,cpp}`):**
  - Explicit `GGML_CUDA_MOE_ARENA_MARGIN_MB`, `GGML_CUDA_MOE_CACHE_RESERVE_MB`, `GGML_TP_EXPERT_PCT0`, `-c`, `-b`/`-ub`, `--cache-ram`, and `--moe-tail-skip` values now feed directly into Autopilot's downstream calculations (`ram_room_mib`, `cache_ram_mib`, `slab0`/`slab1`) and render with `[user]` tags in the startup banner (plus `[user env kept]` lines in `--valinor-auto-dry-run`).
- **Safer Linux `PARTIAL_ARENA` host RAM margin (`common/valinor-autopilot.cpp`):**
  - When experts still spill into Linux `PARTIAL_ARENA` (after the `PIN_ALL` rescue nudge), raise the proportional OS/runtime safety margin from `8.5%` to `11%` (with a `6144 MiB` floor at ≥ 48 GiB available RAM, e.g., `4608 → 6144 MiB` on a 64 GB desktop running Qwen3.8 IQ3_KS) to give Ubuntu + KFD page tables + mmap'd PLE + long-prompt buffers extra headroom. Zero behavior change for `PIN_ALL` or Windows configs.

---

## 2026-12-20 — Rebrand Project to Valinor (`chaples55/valinor-llm`)

- Rebranded the project from **Avalon-TP** to **Valinor** (`chaples55/valinor-llm`), while preserving full attribution to upstream `freriadoc/Avalon` and `ggml-org/llama.cpp` as well as GGUF binary compatibility (`avalon.experts_packed.blk.N` and existing published GGUF pack names).
- Renamed Autopilot module, CLI flags, env var, log tag, and tests: `common/valinor-autopilot.{h,cpp}`, `--valinor-auto` / `--no-valinor-auto` / `--valinor-auto-dry-run`, `VALINOR_AUTO`, `[valinor-auto]`, and `tests/test-valinor-autopilot.cpp`.
- Renamed Prometheus `/metrics` namespace from `avalon:*` to `valinor:*` in `tools/server/server-task.cpp`.
- Renamed Windows GUI launcher to `tools/valinor-launcher/` (`valinor-launcher.exe`, `valinor-launcher.ini`), helper script to `scripts/valinor-server.cmd`, and documentation suite to `docs/VALINOR-*.md`.
- Added saved config profiles to `valinor-launcher.exe`: editable **Profile** dropdown with **Save** / **Delete** controls, full 15-field profile persistence in `%APPDATA%\Valinor\profiles\*.ini`, tuning preservation across restarts, and `--self-test` round-trip verification.

## 2026-12-20 — RDNA4 (`gfx12`) WMMA Ports, Radiance-Inspired Pass 1/2 Optimizations, Same-GPU TP (`LLAMA_TP_SAME_GPU=1`), & Hardened Autopilot

- **Ported Valinor's RDNA3 (`gfx11`) Wave32 WMMA kernels to RDNA4 (`gfx12`, `gfx1200`/`gfx1201`)** using the verified `gfx12` non-mirrored 8-element fragment layout (`A[c][8*hi + 0..7]`, `B[8*hi + 0..7][c]`, `C/D[8*hi + e][c]`):
  - `ggml/src/ggml-cuda/gdn-wmma.cu`: Both 64-token (`gdn_c64_prep`/`gdn_c64_scan`) and 16-token (`gdn_wmma_prep`/`gdn_wmma_scan`) chunked GDN WMMA paths (`GDN_WMMA_GFX12`), eliminating cross-lane `permlanex16` + `v_perm_b32` repacks because `C` and `A/B` share the `8*hi + e` layout.
  - `ggml/src/ggml-cuda/gdn-ab-kernel.cuh`, `ggml/src/ggml-cuda/gdn-ab.cu`: Fused GDN alpha/beta projection (`k_gdn_ab` + `k_gdn_ab_decode`) enabled on RDNA4.
  - `ggml/src/ggml-cuda/moe-f16.cu`: Both gated (`k_exp_f16`) and ungated (`k_exp_f16_up_relu2`) FP16 WMMA MoE expert kernels (`MOE_F16_GFX12`, `s_wait_dscnt 0`), using 8-row gate/up blocking to preserve the SwiGLU epilogue and contiguous down stores.
  - `ggml/src/ggml-cuda/hc-mix.cu`: Both single- and two-stream fused hyper-connection upmix kernels (`k_hc_upmix`, `k_hc_upmix2`, `HC_MIX_GFX12`).
  - `ggml/src/ggml-cuda/dense-f16.cu`: FP16 WMMA dense Q8_0 and BF16 prompt GEMM (`k_dense_f16`, `k_dense_f16_sc`, `DENSE_F16_GFX12`; zero register spills on ROCm 10.2 `gfx1201`).
  - `ggml/src/ggml-cuda/lightning-indexer.cu`: FP16 WMMA Lightning Indexer (`lightning_indexer_kernel_f16`) and fused top-k (`lightning_indexer_topk_f16`, `LIGHTNING_INDEXER_F16_GFX12`).
  - `ggml/src/ggml-cuda/qattn-i8.cu`: FP16 WMMA sparse prompt attention (`k_qattn_f16` + query pairs, `QATTN_F16_GFX12`; 150 VGPRs, 0 spills; `3.47 ms` best on `GGML_CUDA_QATTN_BENCH` vs `5.64 ms` for `k_qattn_i8`, `0.01%` max error vs FP64).
  - `ggml/src/ggml-cuda/dflash2-kernels.cu`: Native GPU DFlash2 drafter FP16 WMMA attention (`attn_part_wmma_gfx11_kernel`, unlocks FP16 KV ring: `575 → 565 MiB` VRAM) and INT8 WMMA GEMM (`gemm_wmma_gfx11_kernel`, `gemm_wmma_gfx11_32r_kernel`).
- **Pass 1 & Pass 2 RDNA4 (`gfx12`) Microarchitecture Optimizations (inspired by Radiance `libr4d`, gated strictly under `defined(RDNA4)`):**
  - `ggml/src/ggml-cuda/common.cuh`: Added `ggml_cuda_lds_barrier()` (local-scoped fence + `s_wait_dscnt 0` + `s_barrier`, eliminating redundant `global_inv` L0 cache invalidations on pure-LDS barriers), `ggml_cuda_pack_f16x2_rtz()` (`__builtin_amdgcn_cvt_pkrtz`), `ggml_cuda_fast_expf()`, and NaN-safe `ggml_cuda_fast_sigmoid_f32()` (`__builtin_amdgcn_exp2f` + `__builtin_amdgcn_rcpf` + Newton FMA).
  - Applied `ggml_cuda_lds_barrier()`, `pkrtz`, `fast_expf`/`fast_sigmoid_f32`, DPP16, `sched_group_barrier` + `readfirstlane`, and `TH_STORE_NT` (`GGML_CUDA_GDN_STORE_SLC=1` in `gdn-body.cuh`) across `dense-f16.cu`, `hc-mix.cu`, `qattn-i8.cu`, `lightning-indexer.cu`, `moe-f16.cu`, `dflash2-kernels.cu`, `mmq.cuh`, `gdn-wmma.cu`, `qsa-decode.cu` (also fixing missing `s_wait_dscnt 0` on `gfx12` in `qsa_a3_barrier()`), `qwen4-hc.cu`, `mmvq.cu`, `norm.cu`, and `moe-cache.cu`.
  - ISA audit (`gfx1201`): eliminated 1,400+ redundant `global_inv` instructions across `mmvq`, `qwen4-hc`, `norm`, `qsa-decode`, and `dflash2-kernels` with 0 new spills.
- **Same-GPU Dual-Rank TP Validation Mode (`LLAMA_TP_SAME_GPU=1`):**
  - `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/tp-add-peer.{cuh,cu}`, `ggml/src/ggml-cuda/tp-vtopk.cu`, `ggml/src/ggml-cuda/moe-cache.cu`:
    - Exposes 2 virtual HIP devices per physical GPU (`ggml_cuda_vtrack_on = true`, split virtual VRAM accounting), pairs virtual siblings by physical PCI bus ID prefix, disables HIP graph capture & GPU-spin exchange, and serializes physical-GPU submission via an exclusive turn lock releasing around peer host waits.
    - Fixed Q8 SDMA prefill `cudaEventSynchronize(g_tp_d2h_ev)` in `tp-add-peer.cu` to call `ggml_cuda_moe_hosted_wait` (prevents hosted-MoE deadlock when `n_tokens > 32` across all TP configs) and upgraded `k_moe_hosted_enter`/`k_moe_hosted_merge` host-flag reads to `__hip_atomic_load(..., __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)` on HIP.
    - Verified 100% token-for-token FP32 parity (`GGML_TP_FP16=0`) between `LLAMA_TP=0` and `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` on a single RX 9070 XT (short decode + 1,855-token prefill).
- **Hardened `valinor-autopilot` across RDNA2 / RDNA3 / RDNA3.5 / RDNA4 (Linux & Windows) and arbitrary host RAM capacities (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Added full AMD PCI ID coverage (`0x73A3` W6800, `0x73A1` V620, `0x73AF` 6900 XT LC, Navi 21–23, Navi 31–33, Strix Halo `0x1586` `gfx1151`, Navi 44/48).
  - Tiered VRAM support across **8 / 12 / 16 / 20 / 24 / 32 / 48 GB** discrete GPUs + **Strix Halo unified LPDDR5X** (`is_unified`), with an 8 GB dense-weight fit guard to prevent guaranteed OOMs and conservative `n_batch`/`n_ubatch` caps by VRAM tier (`8192` single 16 GB, `4096` 12 GB, `2048` 8 GB).
  - Restricted `GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3` strictly to **Linux ROCm KFD Navi 31 (`gfx1100`)**; forces `SHEXP_STREAM=0` on Windows, RDNA4, RDNA3 Navi 32/33, Strix Halo, RDNA2, and same-GPU TP.
  - Replaced rigid 32/64/128 GB RAM step buckets with smooth continuous 512-MiB-aligned formulas handling any RAM size (`16, 24, 32, 48, 64, 80, 96, 128, 192, 256+ GB`) cleanly, and classified `per_layer_token_embd` (PLE) into host footprint rather than GPU dense VRAM.
- **Verified on Windows 11 + AMD Radeon RX 9070 XT (`gfx1201`, 16 GiB, ROCm 10.2) with `Qwen4-35B-A3B-UD-Q4_K_XL` + `dflash-Qwen4-35B-A3B-Q8_0.gguf`:**
  - Warm-GPU prefill progression (unported → Pass 1 → Pass 2):
    - **PP2K (1,985 tok):** `1,380.7 → 1,510.1 →` **`1,542.6 t/s`** (peak **`1,551.3`**, **+11.7%**)
    - **PP8K (7,835 tok):** `3,695.9 → 4,264.3 →` **`4,299.0 t/s`** (peak **`4,300.7`**, **+16.3%**)
    - **PP24K (23,435 tok):** `3,544.0 → 4,130.3 →` **`4,170.6 t/s`** (peak **`4,178.3`**, **+17.7%**)
  - Decode: `101.9 t/s` median (peak `105.3 t/s`) pure target; **`175.9 t/s`** median (peak **`187.1 t/s`**) with DFlash2.
  - **BetterBench v26.12.2.2 (`--quick`, Autopilot ON, cold prefix cache):** **`146.4 t/s`** weighted single-stream decode median (`math 179.8`, `json 162.0`, `code 157.7 t/s`), **`3,293.0 t/s`** end-to-end 32K prefill (`23,567 tok`), 0 errors across all 72 requests.
  - **RDNA3 (`gfx1100`, 2× RX 7900 XT Linux) zero-regression verified:** Clean `gfx1100` build (`amdclang++` / ROCm 10.2), `test-valinor-autopilot` 16/16 passed + live dual-7900-XT dry runs verified, `test-backend-ops` 100% passed (`5093/5093` core + FA ops, `800/800` `MUL_MAT`, `174/174` `MUL_MAT_ID`), and head-to-head `Qwen4-35B-A3B-Avalon-IQ4K` + DFlash2 TP=2 A/B showed zero regression (`2.8K PP: 3,047.3 vs 3,046.8 t/s`, `decode: 129.7 vs 124.2 t/s`, `post-2.8K decode: 145.9 vs 137.3 t/s`). All new `gfx12` paths retain their standard runtime env kill-switches (`GGML_CUDA_GDN_WMMA_MIN=0`, `GGML_CUDA_GDN_AB=0`, `GGML_CUDA_DENSE_F16=0`, `GGML_CUDA_HC_UPMIX=0`, `GGML_CUDA_INDEXER_F16=0`, `GGML_CUDA_INDEXER_TOPK=0`, `GGML_CUDA_QATTN_F16=0`, `GGML_CUDA_MOE_F16=0`, `STRATA_DFLASH_WMMA=0`, `LLAMA_DFLASH_WMMA_GEMM=0`, `GGML_CUDA_GDN_STORE_SLC=0`).

---

## 2026-12-20 — Windows HIP (RDNA4 `gfx1201`) Build & Windows Autopilot Support

- **Windows HIP build portability (`ggml/src/ggml-cuda/tp-add-peer.cu`, `ggml/src/ggml-cuda/moe-f16.cu`, `ggml/src/ggml-hip/CMakeLists.txt`):**
  - Replaced POSIX `clock_gettime(CLOCK_MONOTONIC, ...)` in `tp-add-peer.cu` with `std::chrono::steady_clock`.
  - Guarded RDNA3 `s_waitcnt lgkmcnt(0)` inline asm in `moe-f16.cu` with `defined(MOE_F16_DEVICE)`.
  - Automatically forward `--rocm-path` and `--rocm-device-lib-path` on Windows `ggml-hip` builds when `${ROCM_PATH}/lib/llvm/amdgcn/bitcode` exists (enables TheRock ROCm Python wheel builds with zero extra CMake flags).
  - Verified on Windows 11 + RX 9070 XT (`gfx1201`, ROCm 10.2): `test-backend-ops` (`QSA_DECODE`, `GATED_DELTA_NET`, `DFLASH_CONV`, `TOP_K`) 687/687 passed with HIP graphs enabled, plus live `llama-server.exe` inference.
- **Windows & RDNA4 Autopilot (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Added pre-HIP Windows hardware probing using `GlobalMemoryStatusEx` + dynamic `dxgi.dll` (`CreateDXGIFactory1`) + `gdi32.dll` (`D3DKMTQueryAdapterInfo` / `D3DKMTQueryStatistics`) — zero extra link dependencies and zero HIP initialization before `HIP_VISIBLE_DEVICES` is set.
  - Filters out software adapters, phantom indirect-display LUIDs (`RenderSupported==0 && ComputeOnly==0`), duplicate PCI BDF handles, and integrated GPUs (`HybridIntegrated` / `< 8 GiB` dedicated VRAM), automatically setting `HIP_VISIBLE_DEVICES` to hide iGPUs (e.g., Radeon 610M alongside RX 9070 XT).
  - Added AMD PCI Device ID + description classifier (`valinor_classify_amd_pci_device`) covering RDNA4 (`gfx1200`/`gfx1201`), RDNA3/3.5 (`gfx1100`–`gfx1151`), and RDNA2 (`gfx1030`–`gfx1036`).
  - Enabled RDNA4 (`gfx1200`–`gfx1201`) TP=2 pair matching (with `GGML_CUDA_MOE_SHEXP_STREAM=0`), allowed 16 GiB desktop cards with `>= 12 GiB` free VRAM (`<= 3 GiB` desktop usage, scaling `n_ctx` to `65536` below `14 GiB` free), and labeled Windows host tiers `WIN_PAGE_CACHE` / `WIN_PAGING` (omitting Linux-only `GGML_CUDA_MOE_ARENA_MARGIN_MB`).

---

## 2026-12-20 — Native Valinor Autopilot & C++ Default Cleanup

- **Engine-native auto-configuration (`common/valinor-autopilot.{h,cpp}`, `tools/server/server.cpp`, `common/arg.cpp`):**
  - Pre-HIP Linux KFD + DRM sysfs probe detects AMD RDNA3 (`gfx1100`–`gfx1102`), RDNA2 (`gfx1030`–`gfx1032`), and RDNA4 GPUs, checks `/dev/dri/renderD*` access (safe inside 1-GPU LXC containers), filters out iGPUs and busy cards (`< 14 GiB` free VRAM), and automatically enables **TP=2** when two compatible free discrete GPUs are present.
  - Supports symmetric **2× 7900 XT**, **2× 7900 XTX**, single **7900 XT / 7900 XTX**, and **mixed 7900 XT + 7900 XTX** (auto-reordering the larger-VRAM card to rank 0 when `HIP_VISIBLE_DEVICES` is unset and computing `GGML_TP_EXPERT_PCT0` from each card's free post-overhead VRAM slab).
  - RAM-aware sizing of `GGML_CUDA_MOE_ARENA_MARGIN_MB` (`10240` / `4096` / `2048` MiB) and `--cache-ram` (automatically set to `0` under partial host arenas so prompt cache never competes with expert RAM and triggers SSD thrashing on 32/64 GB machines).
  - Fast `no_alloc` GGUF header peeking auto-configures `qwen4exp` vs `nemochonk`, detects DFlash2 / DSpine / DSpine2 / MTP drafters (`-md`), and discovers validated `moe-cache-ranking*.bin` and `nemochonk-en65k.bin` files in the model directory.
  - Added `--valinor-auto <on|off>` (`VALINOR_AUTO=0`), `--no-valinor-auto`, and `--valinor-auto-dry-run`.
  - See [docs/VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md) for the full hardware/RAM matrix and override table.
- **C++ default cleanups (applies even with `--valinor-auto off`):**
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
