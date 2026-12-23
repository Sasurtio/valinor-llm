# Valinor Features, Architecture & Manual Launch Guide

In most cases on Linux & Windows AMD GPUs, **Valinor Autopilot** configures everything automatically from a single `llama-server -m model.gguf [-md draft.gguf] [-mm mmproj.gguf]` command (see [VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md)).

This document covers the underlying Valinor features, environment variables, and full manual launch recipes when you want to tune settings by hand or run with `--valinor-auto off`.

---

## 1. Full 2-GPU Tensor Parallel (`LLAMA_TP=1`)

Setting `LLAMA_TP=1` runs all model layers in lockstep across both GPUs for both prompt prefill and token generation:

- **Post-load weight slicing & VRAM compaction:** Attention heads (QSA & Q/K/V/O), GDN/GDP heads, shared experts, and the LM head (`output.weight`) are sliced across both cards after loading standard unmodified GGUF files. Weight buffers are compacted (`LLAMA_TP_COMPACT_VRAM=1`, default on), returning ~1.3 GiB/card straight to each GPU's MoE expert cache.
- **Disjoint GPU MoE caches + zero RAM duplication:** Rank 1 shares Rank 0's host-backed routed experts and PLE table in place (`0` extra host RAM or disk I/O), while each GPU caches a disjoint subset of routed experts (balanced by `GGML_TP_EXPERT_PCT0`).
- **Fused cross-GPU exchange & shared-expert overlap:** Custom `TP_ADD_PEER` allreduce kernels fuse directly into DP4A in-place repacked Hyper-Connection kernels (`94/96` exchanges fused). Optional lock-free HIP-event overlap (`GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3`) executes the shared expert concurrently on a second RDNA3 hardware queue alongside the routed MoE fast-path.
- **Exact vocab-split `vtopk` sampling:** Each GPU computes half of `output.weight` and summarizes its top-128 logits + exact log-sum-exp on-device, avoiding full 248k-float D2H copies for greedy, `top_k`, `min_p`, `top_p`, and monotone penalty chains (falling back automatically whenever mathematical sufficiency is not guaranteed).

### Key Tensor-Parallel Options

- `LLAMA_TP=1` + `--device ROCm0` (or `CUDA0`): Enable 2-GPU TP (auto-enabled by Autopilot when 2 free compatible AMD GPUs are detected; set `LLAMA_TP=0` or `-sm layer` to opt out).
- `GGML_TP_FP16=1` *(default `1`)*: Exchange FP16 hidden partials across PCIe and enable fused `TP_ADD_PEER` decode kernels.
- `GGML_CUDA_MOE_SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3`: Lock-free stream-1 shared-expert overlap on RDNA3 Qwen3.8 (auto-enabled on RDNA3; kept at `0` on RDNA2 and NemoChonk).
- `GGML_TP_EXPERT_PCT0`: Percentage of routed experts owned by GPU0 (auto-computed by Autopilot — ~47–48 on symmetric pairs with a drafter, ~54 on mixed 7900 XTX + 7900 XT).
- `--moe-tail-skip R` (`0..9`, default `7`, auto `5` on 512-expert Qwen3.8): CLI flag for `GGML_CUDA_MOE_TAIL_SKIP`.
- `LLAMA_TP_VOCAB_SPLIT=0` / `LLAMA_TP_VOCAB_TOPK=0`: Disable vocab-split LM head or on-device top-k summary.
- `LLAMA_TP_EXPERT_VRAM=1` *(default `0`)*: Opt into NemoChonk direct-VRAM expert upload instead of `moe-cache`.
- `LLAMA_TP_DRAFT=1` *(opt-in, default `0`)*: Also TP-split the MTP draft model across both GPUs.

---

## 2. Native GPU DFlash2, DSpine & DSpine2 Speculative Decoding

Valinor includes a native RDNA3 GPU DFlash2/DSpine drafter (`ggml/src/ggml-cuda/dflash2*.{cu,cuh}`, `dspine2*.{cu,cuh}`) that loads standard DFlash2/DSpine GGUF files directly — no sidecar packing required — while keeping stock `--spec-type draft-mtp` intact:

- **RDNA3 kernel suite:** Wave32 `Q8_0` and `Q4_0` GEMMs (with transparent padded-512 row/col support for `N % 128 == 0` models like Cascade-3's `N = 2688`), FP16 KV ring, dynamic split-K attention, native `Q8_0` selector codebooks, arbitrary draft vocabulary filtering (`--spec-draft-vocab`), in-graph GPU tap gather, and fused head+selector projection.
- **Full TP & RAM cache support:** Reads target LM head rows directly from GGUF shards when vocab split is active, places the drafter on the GPU hosting tap layers, and serializes the active KV ring window for `--cache-ram` park/restore.
- **Low VRAM footprint:** `545 MiB` (`Q4_0` weights + `Q4_0` 131k head on Cascade-3), `565 MiB` (`Q8_0` + `en-fr.bin` on Qwen4), `794 MiB` (`Q4_0_Q8cb` + `Q4_0` 65k head on NemoChonk), or `833 MiB` (`65k Q8_0` on Flash-Next).

### Key Drafter Options

- `--spec-type draft-dflash` / `draft-dspine2` / `draft-mtp`: Select speculative decoder (auto-detected from `-md` by Autopilot).
- `--spec-draft-n-max N`: Adaptive draft-length ceiling (`5` on 100+ GiB Agnes, `7` on Stock `IQ3_KS`, Qwen4, and NemoChonk).
- `--spec-draft-vocab <file>`: Cut the draft LM head to a frequency-ranked vocabulary list (e.g., `data/draft-vocab/en-fr.bin` or `nemochonk-en65k.bin`).
- `LLAMA_DFLASH_NT=1`: Non-temporal loads in RDNA3 `Q8_0` GEMMs.
- `LLAMA_DFLASH_WEIGHT_Q4=1` / `LLAMA_DFLASH_HEAD_Q4=1`: Quantize draft block/head weights to `Q4_0` to save VRAM.
- `LLAMA_DFLASH_CONF=0.20` / `LLAMA_DFLASH_FULL_WINDOW=4096`: NemoChonk DFlash2 confidence threshold and full-attention window.
- `LLAMA_DFLASH_NATIVE=0`: Force the ggml DFlash2 fallback path.

---

## 3. Supported Models & Model-Specific Notes

### Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + NoPE GQA + ReLU² MoE)
- Full 1× and **2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`general.architecture = "nemotron_h_moe"`) across **all quant families** (all 10 Xylolabs quants + stock GGUFs, including mixed expert quants `IQ3_XXS`, `Q2_0`, `Q3_M`, `IQ4_NL_M`, `Q4_K_M`, `Q5_0`/`Q5_1`, `Q6_K`, `Q8_0`, `BF16`).
- **4-node unclamped ReLU² MoE fast path & 128-expert fused router:** Extends Valinor's hosted `moe-cache`, fused `mmv_ungated_up_down` (all 15 same-type quants + 14 mixed Xylolabs pairs), and RDNA3/RDNA4 FP16 WMMA `moe-f16` streaming prefill (`F=1856` tail guard + `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0` decoders) to `nemotron_h_moe`'s 128-expert top-6 unclamped `relu(up)^2 -> down` FFN blocks.
- **RDNA3/RDNA4 Mamba-2 kernel suite (strictly gated, zero cross-family impact):**
  - **HIP Mamba-2 SSD chunked matmul prefill + Hybrid `K`-tail rollback (`GGML_CUDA_SSM_SSD=1`):** Enables chunked SSD matrix-multiply prefill on AMD HIP with an unbounded slab-streaming parallel Wave32/Wave64 prefix scan (`ssm_ssd_prepare_dt_kernel`) supporting 16K–32K+ ubatches, plus a hybrid `n_ssd = n_t - K` SSD prefix + sequential `K`-token rollback tail so long prefills with speculative decoding (`K = 8`) stay on fast SSD matmul.
  - **Fused Mamba-2 decode & prefill kernels:** `GGML_CUDA_SSM_CONV_BIAS_FUSE=1` fuses `ssm_conv1d` bias + SiLU; `GGML_CUDA_SSM_DT_FUSE=1` fuses strided `dt` copy + bias add + `SSM_SCAN` (+ state `CPY`); `GGML_CUDA_MAMBA2_POST_FUSE=1` fuses `mul(x, ssm_d) -> add -> SwiGLU -> grouped RMSNorm * ssm_norm` + direct `Q8_1` quantization — cutting decode to just **9 launch units/Mamba-2 layer** and **11 launch units/MoE layer** (537 total).
- **Native GPU DFlash2 (`N = 2688` padded-512 GEMM):** Supports [leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) natively on GPU (`Q4_0` weights + `Q4_0` 131k head = `545 MiB` VRAM, `1.43 ms`/round, calibrated `LLAMA_DFLASH_G`, multi-slot up to `S=8`) — lifting BetterBench decode to **`231.1 t/s`** (1× 7900 XT) and **`284.3 t/s`** (2× TP `IQ4_NL_M`, `338.4 t/s` peak Math) / **`218.1 t/s`** (2× TP full `Q8_0`, **+103% / 2.03×** vs 1×).
- **Full Mamba-2 + NoPE GQA + MoE Tensor Parallel (`LLAMA_TP=1`):** Slices all 23 Mamba-2 blocks across heads/groups (5-range `ssm_in`, 3-range `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_d`, `ssm_norm`, `ssm_out`), 6 NoPE GQA layers (1 KV head/rank), shared experts (fused with routed MoE into 1 AllReduce per MoE layer — 52 total AllReduces/token), and vocab-split `output.weight` with exact `vtopk` and automatic `PRELOAD_ALL` 100% VRAM residency on 2× 20+ GiB GPUs.
- **Ultra-compact long context & fast concurrency:** Only ~`362 MiB` KV+SSM at `262K` ctx (1×) or ~`181 MiB`/rank (TP=2), scaling cleanly to `S=8` concurrent streams (**`682.9 t/s`** DFlash2 / **`698.1 t/s`** no-draft on 2× 7900 XT TP=2; `367.0 t/s` on 1× RX 9070 XT).

### Muse-Glimmer-1.5-30B (Dense + Vision)
- Full 1× and **zero-bloat load-time 2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) and [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) across **all quant families**: `BF16` (`51.9 GB`), `Q8_0` (`27.6 GB`), `UD-Q6_K_XL` (`24.4 GB`), `UD-Q5_K_XL/L/M` (`17.9–20.3 GB`), **`NVFP4`** (`15.2 GB`, with full `.scale` / `.input_scale` wiring), `UD-Q4_K_XL` (`14.6 GB`), `GSQ-RCO IQ3_S` (`12.5 GiB`, full `262k` ctx on 1× 20 GiB), `UD-IQ4_XS`, `UD-Q3_K_XL`, `UD-IQ3_*`, `UD-Q2_K_XL`, and `UD-IQ2_*` (`10.0 GB`).
- **In-Place Planar `Q4_K` & Universal 28-Quant / 25-Quant Planar64 FP16 WMMA (`GGML_CUDA_Q4K_PLANAR=1`, `GGML_CUDA_QUANT_WMMA=1`):** Zero-extra-VRAM in-place weight repacking + RDNA3/RDNA4 FP16 WMMA decode, fused SwiGLU (all 625 homogeneous & heterogeneous Planar64 pairs), heterogeneous multi-mat Q/K/V/gate fusion, and on-the-fly `BM=128, BN=256` prefill — eliminating `quantize_q8_1` across 25 major GGUF quant types (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q2_K`, `IQ2_*`, `Q8_0`, `Q4_K`..`Q6_K`, `NVFP4`, `MXFP4`, `IQ4_NL`, `Q4_0`..`Q5_1`, `Q2_0`, `IQ1_*`, `IQ4_KS`, `IQ4_K`, `IQ3_KS`) plus Tier-2 unrepacked fallback for `IQ3_K`/`IQ5_K`/`IQ6_K`.
- **Zero-bloat load-time TP=2:** Pre-slices `attn_qkv_gate`, `attn_output`, `ffn_gate`/`ffn_up`/`ffn_down`, and `output.weight` **before** VRAM allocation and streams sliced rows/cols straight from GGUF in 16 MiB chunks, keeping peak VRAM at 1.0× sliced size so >18–28 GB quants (`UD-Q5_K_L/XL`, `UD-Q6_K_XL`, `Q8_0`) load cleanly onto 2× 20 GiB RX 7900 XT without OOMing. Includes exact vocab-split `vtopk` (`101,024` rows/rank) and `LLAMA_TP_SAME_GPU=1`.
- **Native GPU DFlash2 (`N=6656` + 15-Node Tree + `NVFP4`):** Extended native RDNA3/RDNA4 GPU DFlash2 kernels (`conv_rms_quant_kernel<K_CONV, MAX_J>`) to hidden dim `N <= 8192`, added NVFP4 `.scale` folding, and added 15-node branching tree speculation (`LLAMA_DFLASH_TREE=1`) — driving `131.2–174.8 tok/s` on `UD-Q4_K_XL` and `129.5–166.3 tok/s` on `GSQ-RCO IQ3_S` across 1× and 2× RX 7900 XT.
- **Muse Glimmer 1.5 Vision (`--mmproj`):** Supports `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`mmproj-Muse-Glimmer-1.5-30B-{Q4_K_M,Q8_0,BF16}.gguf`) with BF16 accumulation, row-major `ij` position encoding, and exact `pt=2` split temporal Conv3d (`v.patch_embd.weight` + `v.patch_embd.weight.1`).
- **Full Valinor feature parity:** `inkling2` pre-tokenizer + `<|eot|>` EOT/EOG, built-in reasoning effort (`low`/`medium`/`high`/`xhigh`) & ATEM tool-calling chat parser, `--cache-ram` conversation caching, `--parallel N --kv-unified` multi-sequence concurrency, and zero-flag Valinor Autopilot (`--valinor-auto`).

### NemoChonk-Nano-95B-A7B-Preview
- End-to-end 1× and 2× GPU TP support for [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`IQ3_XXS` `36.5 GiB` and `MXFP4_MOE` `51.0 GiB`, 262k context).
- **Ungated `moe-cache` + AVX2 CPU miss executor:** Supports 2-matrix (`up + down`) `relu2_clamped` experts with fused quantization, parallel AVX2 `MXFP4 × Q8_0` CPU miss execution, KV-tail lending, and `GGML_CUDA_MOE_CACHE_PRELOAD`.
- **Fused RDNA3 FP16 WMMA streaming prefill:** Runs VRAM-resident experts in place via FP16 WMMA while double-buffer DMA'ing missed experts (`GGML_CUDA_NEMOCHONK_PREFILL_F16=0` kill switch).
- **Native GPU DFlash2 & DSpine:** Supports [TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (`1.95 ms` avg draft, `794 MiB` VRAM), custom DSpine `b=8`, and stock MTP.
- **Vision & Multi-Sequence Concurrency:** Supports Pixtral `--mmproj` (`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`) and unified multi-sequence concurrency (`--parallel 2 --kv-unified`, 2–8 slots without multi-GiB `kq_mask`).

### Qwen3.8-Flash-Next (125B MoE) & Agnes
- Supports [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (`89.0 GiB`), [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (`97.4 GiB`), and [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (`101.8 GiB`, recommended).
- Works with Native GPU DFlash2 (`Q8_0-FR65k`) and stock MTP.

### Qwen4-35B-A3B
- Supports [freriadoc/Qwen4-35B-A3B-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF) and standard stock GGUFs, with Native GPU DFlash2 (`dflash2-Qwen4-35B-A3B-Q8_0.gguf` + `data/draft-vocab/en-fr.bin`), Native GPU DSpine2, and MTP.

---

## 4. RAM Conversation Caching & Host Expert Arena

### Host Expert Arena
Valinor holds cold MoE experts in a dedicated, GPU-registered host RAM arena rather than relying on the OS page cache:
- When all experts fit in available RAM minus `GGML_CUDA_MOE_ARENA_MARGIN_MB`, they are loaded once with `O_DIRECT` and pinned in place (`PIN_ALL`).
- On smaller-RAM machines (32–64 GB), a partial LRU arena (`PARTIAL_ARENA`) streams cold experts from NVMe via `O_DIRECT` without crashing the GPU driver.
- Override with `GGML_CUDA_MOE_ARENA_MARGIN_MB=N` (free RAM margin), `GGML_CUDA_MOE_ARENA_MB=N` (fixed arena size), or `GGML_CUDA_MOE_ARENA_MB=0` (use OS page cache).

### Strata-Style RAM Conversation Caching
Allows `--parallel 1` servers to switch between long conversations without re-prefilling from scratch:
- `--cache-ram MiB`: Bounded RAM budget for parked KV + recurrent + MTP/DFlash2 draft states (auto-sized by Autopilot, automatically disabled under partial arenas).
- `--cache-ram-park-checkpoints N` *(default `2`)*, `--cache-ram-min-tokens 4096`, `--cache-ram-park-gain 2048`: Controls checkpoint trimming and minimum parking thresholds.
- `--cache-ram-headroom-mib 4096` / `--cache-ram-slots N`: Inspects `/proc/meminfo` and Linux cgroup limits before parking to prevent OOM.
- Exposes `valinor:prompt_cache_*` counters and byte gauges on `/metrics`.

### GPU-Mapped Pinned Host Sparse KV (`--kv-host-sparse`)
Unlocks **512K–1M** contexts on 16–24 GiB GPUs without starving the GPU MoE expert cache (`moe-cache`):
- **Single-split GPU-mapped pinned memory (`ROCm<n>_Mapped` / `CUDA<n>_Mapped`):** Allocates sparse attention layers' K/V cache (QSA on `qwen4exp`, MQA on `nemochonk`, DSA on `glm5-next`) in `hipHostMalloc(Mapped | Portable)` pinned host RAM where `dev_ptr == host_ptr`, while keeping indexer KV, GDN/GDP recurrent state, Hadamard rotation matrices, and draft KV in VRAM. All reads and coalesced `f32`-word writes remain on GPU with `splits = 1` (HIP graphs preserved) and full `--cache-ram` park/restore compatibility (verified past `569K` tokens on 2× RX 7900 XT TP=2).
- **One-copy-per-layer VRAM prefill staging (`LLAMA_KV_HOST_STAGE_MAX_MB`, default `600` MiB/tensor):** During multi-tile FlashAttention prefill (`n_tokens >= 64`), stages the active sparse K/V window once per layer via a coalesced `f32` copy into temporary VRAM so Q-tiles read from VRAM instead of repeating PCIe reads (within `1.7%–2.8%` of full-VRAM prefill at 512K on 2× 7900 XT, and up to `2.63×` faster than unstaged PCIe reads on RX 9070 XT).
- **Automatic control via Autopilot:** Auto-enabled on discrete GPUs when host RAM affords it and context > `262K` (on `< 32 GiB` GPUs) or sparse KV eats `≥ 1.5 GiB` & `≥ 14%` of post-dense VRAM; override anytime with `--kv-host-sparse`, `--no-kv-host-sparse`, or `LLAMA_KV_HOST_SPARSE=0|1`.

### Dynamic Prefill VRAM Reclamation (Phases 1, 2A, 2B & 3)
Complements `--kv-host-sparse` on 16–24 GiB GPUs by reclaiming static compute-buffer, drafter, and vision projector VRAM during long prefill and text-only decode (every path is independently optional in C++ and auto-tuned by Autopilot):
- **Phase 1 — Live `n_kv` bucket `ubatch_fit` (`--ubatch-fit-nkv`):** Computes prompt micro-batch size from the live occupied KV length bucket (`{16K, 32K, 64K, 128K, 256K, 480K, 512K, 1M}`) instead of worst-case `-c`. Including the `480 Ki` (`491,520`) bucket matches Qwen4's compact `qsa_tiles` bitmap cap, keeping full `8,320`-token ubatches up to `491K` on a `1M` server (`2.86×–3.40×` faster prefill) and stepping down smoothly across `491K → 524K → 1M` with zero OOM.
- **Phase 2A — Skip non-tail prompt taps (`--spec-skip-prefill-taps`):** Skips target `layer_inp` tap extraction on single-slot prompt chunks outside the drafter's `2,048`-token tail window, reducing fixed compute scratch by `~49 MiB` (`225 → 176 MiB`).
- **Phase 2B — Zero-leak dynamic native DFlash2/DSpine prefill eviction (`--spec-prefill-evict N`):** Defers native drafter creation until after `moe-cache` reserves VRAM, tiles weights/heads inside transient `moe-cache` borrows, keeps the tiled `[blob | dhead]` shadow (`~546–1,043 MiB`) in pinned host RAM (`0 MiB` static weight VRAM, avoiding WDDM/PAL allocator high-water retention), and borrows the evictable slab (`556–1,123 MiB`) back right before the tail window in `11–58 ms`. Mid-prompt checkpoints serialize an empty ring header without waking VRAM early, reclaiming **`+579–1,123 MiB`** of `moe-cache` capacity (`+51%–68%` faster 137K prefill on 16 GiB RX 9070 XT Qwen4; `+859–1,282 MiB` on 2× 7900 XT Agnes).
- **Phase 3 — RAM-resident lazy-GPU `--mmproj` (`--mmproj-lazy-gpu`, `--mmproj-gpu-ttl SEC`):** Keeps multimodal projector weights in pinned host RAM (`0 MiB` idle VRAM, skipping startup vision warmup), stages weights via bulk H2D copy into a transient `moe-cache` borrow on vision requests (`861 MiB` Qwen4 in `18–21 ms`, `1,742.5 MiB` Pixtral NemoChonk in `139–140 ms`), and releases VRAM immediately afterward (or after `TTL` seconds). Reclaims **`+1.25 GiB`** on Qwen4 (`+2.02 GiB` combined with Phase 2B) and **`+3.89 GiB`** combined on RX 9070 XT NemoChonk (`+2.67–2.80 GiB` rank-0 on 2× 7900 XT TP=2), cutting startup by `25%–44%` and boosting decode by `+5.3%–54.5%`.

---

## 5. `IQ4_KS` Quantization

Valinor includes full `IQ4_KS` support across GGML, CPU (scalar + AVX2), CUDA/HIP (`vec_dot`, `mmvq`, `mmq`, fused hosted-MoE `gu_down` decode, and RDNA3 `moe-f16` prefill), `gguf-py`, and `test-backend-ops`.

> **GGUF type ID note:** `GGML_TYPE_IQ4_KS` uses type ID **`48`** on Valinor (upstream assigned IDs `45`–`47` to `IQ4_K` / `IQ5_K` / `IQ6_K`). Packs written before Dec 7, 2026 with type ID `45` must be requantized or have their `IQ4_KS` tensor type rewritten from `45` to `48`.

---

## 6. Manual Launch Recipes (Without Autopilot)

Use these as reference if running on Windows, disabling Autopilot (`--valinor-auto off`), or tuning every knob explicitly.

### Qwen3.8-Flash-Next / Agnes (2× RX 7900 XT, DFlash2)

```bash
LLAMA_TP=1 GGML_TP_FP16=1 GGML_TP_EXPERT_PCT0=48 \
GGML_CUDA_MOE_SHEXP_STREAM=5 GPU_MAX_HW_QUEUES=3 \
GGML_CUDA_MOE_CACHE_RESERVE_MB=1024 LLAMA_DFLASH_NT=1 \
./build/bin/llama-server \
  -m valinor-agnes-iq4xs-packed.gguf --device ROCm0 \
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md Qwen3.8-Flash-Next-DFlash2-Q8_0-FR65k.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 --spec-draft-p-min 0.0 \
  -ubd 256 -ctkd q8_0 -ctvd q8_0 --moe-tail-skip 5 --cache-ram 10240
```

### Muse-Glimmer-1.5-30B (Dense + Vision)
- Full 1× and **zero-bloat load-time 2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) and [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) across **all quant families**: `BF16` (`51.9 GB`), `Q8_0` (`27.6 GB`), `UD-Q6_K_XL` (`24.4 GB`), `UD-Q5_K_XL/L/M` (`17.9–20.3 GB`), **`NVFP4`** (`15.2 GB`, with full `.scale` / `.input_scale` wiring), `UD-Q4_K_XL` (`14.6 GB`), `GSQ-RCO IQ3_S` (`12.5 GiB`, full `262k` ctx on 1× 20 GiB), `UD-IQ4_XS`, `UD-Q3_K_XL`, `UD-IQ3_*`, `UD-Q2_K_XL`, and `UD-IQ2_*` (`10.0 GB`).
- **In-Place Planar `Q4_K` & Universal 28-Quant / 25-Quant Planar64 FP16 WMMA (`GGML_CUDA_Q4K_PLANAR=1`, `GGML_CUDA_QUANT_WMMA=1`):** Zero-extra-VRAM in-place weight repacking + RDNA3/RDNA4 FP16 WMMA decode, fused SwiGLU (all 625 homogeneous & heterogeneous Planar64 pairs), heterogeneous multi-mat Q/K/V/gate fusion, and on-the-fly `BM=128, BN=256` prefill — eliminating `quantize_q8_1` across 25 major GGUF quant types (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q2_K`, `IQ2_*`, `Q8_0`, `Q4_K`..`Q6_K`, `NVFP4`, `MXFP4`, `IQ4_NL`, `Q4_0`..`Q5_1`, `Q2_0`, `IQ1_*`, `IQ4_KS`, `IQ4_K`, `IQ3_KS`) plus Tier-2 unrepacked fallback for `IQ3_K`/`IQ5_K`/`IQ6_K`.
- **Zero-bloat load-time TP=2:** Pre-slices `attn_qkv_gate`, `attn_output`, `ffn_gate`/`ffn_up`/`ffn_down`, and `output.weight` **before** VRAM allocation and streams sliced rows/cols straight from GGUF in 16 MiB chunks, keeping peak VRAM at 1.0× sliced size so >18–28 GB quants (`UD-Q5_K_L/XL`, `UD-Q6_K_XL`, `Q8_0`) load cleanly onto 2× 20 GiB RX 7900 XT without OOMing. Includes exact vocab-split `vtopk` (`101,024` rows/rank) and `LLAMA_TP_SAME_GPU=1`.
- **Native GPU DFlash2 (`N=6656` + 15-Node Tree + `NVFP4`):** Extended native RDNA3/RDNA4 GPU DFlash2 kernels (`conv_rms_quant_kernel<K_CONV, MAX_J>`) to hidden dim `N <= 8192`, added NVFP4 `.scale` folding, and added 15-node branching tree speculation (`LLAMA_DFLASH_TREE=1`) — driving `131.2–174.8 tok/s` on `UD-Q4_K_XL` and `129.5–166.3 tok/s` on `GSQ-RCO IQ3_S` across 1× and 2× RX 7900 XT.
- **Muse Glimmer 1.5 Vision (`--mmproj`):** Supports `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`mmproj-Muse-Glimmer-1.5-30B-{Q4_K_M,Q8_0,BF16}.gguf`) with BF16 accumulation, row-major `ij` position encoding, and exact `pt=2` split temporal Conv3d (`v.patch_embd.weight` + `v.patch_embd.weight.1`).
- **Full Valinor feature parity:** `inkling2` pre-tokenizer + `<|eot|>` EOT/EOG, built-in reasoning effort (`low`/`medium`/`high`/`xhigh`) & ATEM tool-calling chat parser, `--cache-ram` conversation caching, `--parallel N --kv-unified` multi-sequence concurrency, and zero-flag Valinor Autopilot (`--valinor-auto`).

### NemoChonk-Nano-95B-A7B-Preview (2× RX 7900 XT, DFlash2)

```bash
HIP_VISIBLE_DEVICES=0,1 \
LLAMA_TP=1 \
LLAMA_TP_EXPERT_VRAM=0 \
GGML_TP_FP16=1 \
GGML_TP_EXPERT_PCT0=48 \
GGML_CUDA_RDNA_HEAD=1 \
GGML_CUDA_MOE_GPU_FAST=1 \
GGML_MOE_CACHE_EXPERT_SPLIT=0 \
GGML_CUDA_MOE_ARENA_MARGIN_MB=10240 \
GGML_CUDA_MOE_SHEXP_STREAM=0 \
GGML_CUDA_MOE_CACHE_RESERVE_MB=768 \
GGML_CUDA_MOE_CACHE_PRELOAD=/path/to/moe-cache-ranking.bin \
LLAMA_DFLASH_HEAD_Q4=1 \
LLAMA_DFLASH_CONF=0.20 \
LLAMA_DFLASH_FULL_WINDOW=4096 \
./build/bin/llama-server \
  -m /path/to/NemoChonk-Nano-IQ3_XXS.gguf \
  --device ROCm0 -ngl 99 -cmoe -c 262144 -b 2048 -ub 2048 -fa on \
  -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md /path/to/NemoChonk-Nano-DFlash2-Q4_0_Q8cb.gguf \
  --spec-type draft-dflash \
  --spec-draft-vocab /path/to/nemochonk-en65k.bin \
  --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0 \
  --cache-ram 16384 --ctx-checkpoints 8 --cache-ram-park-checkpoints 2
```

For **1× RX 7900 XT**, omit `LLAMA_TP*` / `GGML_TP*`, set `HIP_VISIBLE_DEVICES=0`, and use `-b 2048 -ub 2048` (or `-b 4096 -ub 4096` for higher prefill). For `MXFP4_MOE` on 2× TP, set `GGML_TP_EXPERT_PCT0=47` and `-b 4096 -ub 4096`.

### Building with CUDA (Linux)

Valinor is primarily tuned for AMD RDNA3 (ROCm), but also builds with CUDA (set `CMAKE_CUDA_ARCHITECTURES` to your GPU):

```bash
git clone https://github.com/chaples55/valinor-llm && cd valinor-llm
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```
