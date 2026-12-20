# Avalon-TP Benchmarks & Evaluation Results

All Avalon-TP measurements below were recorded on the same test host unless noted otherwise:
**1× and 2× AMD Radeon RX 7900 XT (20 GiB, `gfx1100`)**, AMD Ryzen Threadripper 2920X, 128 GiB DDR4-2933, ROCm 10.2.

For the visual summary cards, see the top of the [README](../README.md).

---

## NemoChonk-Nano-95B-A7B-Preview (BetterBench `--quick`)

Measured with BetterBench v26.12.2.2 (`--quick`, corpus v1.0, `T=0.7`, cold prefix cache, `262k` context, `-ctk q8_0 -ctv q4_0`, Native GPU DFlash2 `Q4_0_Q8cb` + `LLAMA_DFLASH_HEAD_Q4=1` + `LLAMA_DFLASH_CONF=0.20` + 65k Tekken draft vocab):

| Config (262k ctx, DFlash2) | Weighted Decode | vs MTP | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× GPU TP · `IQ3_XXS`** (`36.5 GiB`) | **173.1 t/s** | **+7.2%** *(161.4)* | **211.3** | **181.4** | **197.8** | **179.1** | **184.3** | **149.8** | **143.3** | **141.5** | **3,293 / 2,547 / 2,853 / 2,923 t/s** |
| **2× GPU TP · `MXFP4_MOE`** (`51.0 GiB`) | **152.0 t/s** | **+10.4%** *(137.7)* | 156.5 | 159.5 | **167.7** | 166.5 | 163.0 | 141.4 | 125.7 | 129.4 | **2,074 / 2,184 / 2,281 / 2,374 t/s** |
| **1× GPU · `IQ3_XXS`** (`36.5 GiB`) | **132.9 t/s** | **+8.2%** *(122.8)* | **156.2** | 138.3 | 147.5 | 135.8 | 138.6 | 112.1 | 120.8 | 110.7 | **1,385 / 1,586 / 1,719 / 1,710 t/s** |
| **1× GPU · `MXFP4_MOE`** (`51.0 GiB`) | **95.5 t/s** | **+5.5%** *(90.5)* | **111.7** | 103.3 | 109.0 | 88.3 | 109.6 | 84.8 | 91.3 | 82.0 | **829 / 1,172 / 1,336 / 1,327 t/s** |

- **Prefill:** uniform BetterBench end-to-end (`prompt_tokens ÷ TTFT`) across all 4 configs (`-ub 2048` on 2× `IQ3_XXS`, `100.0%` decode cache hit, `141 ms` weighted TTFT; `-ub 4096` on 1× & `MXFP4_MOE`, `99.0% / 94.9% / 86.9%` hit).
- **Stock MTP (`--spec-type draft-mtp`):** fully supported with zero regression (`161.4 / 137.7 / 122.8 / 90.5 t/s`).
- **Custom DSpine `b=8` drafter (`NemoChonk-Nano-DSpine-b8-Q4_0_Q8cb-FR65k.gguf`, `721 MiB` VRAM, `1.83 ms/round`, `0` spills, `100.0%` first-draft parity):** **`153.9 t/s`** weighted (`T=0.7`, `177.5` math, `171.9` JSON, `100.0%` hit) and **`161.5 t/s`** greedy (`n_max=5`, **`149.1` reasoning** vs DFlash2 `146.2`, `17.6 ms` p99 vs `19.0 ms`). DFlash2 `65k` `n_max=7` (`173.1 t/s` `T=0.7`, `173.4 t/s` greedy) remains the overall throughput winner.

---

## Qwen3.8-Flash-Next 125B (BetterBench `--quick` & Head-to-Head TP)

### BetterBench `--quick` (`IQ3_KS` & `Agnes IQ4_XS`, 262k Context, DFlash2 `Q8_0-FR65k`)

Measured with `-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0`, BetterBench v26.12.2.2 `--quick`, `T=0.7`, cold prefix cache (`n_max=7` `IQ3_KS` / `n_max=5` `Agnes IQ4_XS`):

| Config (262k ctx, DFlash2) | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ3_KS`** (`89.0 GiB`) | **165.1 t/s** *(+94% vs 1×)* | 199.9 | 189.1 | 209.0 | 163.5 | **216.6** | 122.6 | 135.7 | 110.3 | 96.3% | **1,311 / 2,588 / 3,320 / 3,721 t/s** |
| **1× GPU · `IQ3_KS`** (`89.0 GiB`) | **85.3 t/s** | 90.3 | 88.8 | **99.0** | 83.3 | 88.2 | 83.7 | 82.5 | 82.0 | 84.4% | **1,293 / 2,504 / 3,092 / 3,334 t/s** |
| **2× TP · `Agnes IQ4_XS`** (`101.8 GiB`) | **142.8 t/s** *(+102% vs 1×)* | 149.7 | 155.5 | 165.6 | 139.0 | **180.0** | 120.9 | 135.0 | 125.3 | 90.4% | **867 / 2,052 / 2,860 / 3,631 t/s** |
| **1× GPU · `Agnes IQ4_XS`** (`101.8 GiB`) | **70.7 t/s** | 69.1 | 69.3 | **79.6** | 73.9 | 64.2 | 71.0 | 70.9 | 69.7 | 77.7% | **1,003 / 2,186 / 2,519 / 3,325 t/s** |

### Head-to-Head 1-GPU vs 2-GPU TP (Long-Context Protocol)

Measured using `-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0`, 65k-vocab draft head, `temp=0`, `top_k=1`, `n_predict=512`, `cache_prompt=false`, 1 warmup + mean of 3 short runs; median of 2 runs at 32k / 131k / 250k (`--moe-tail-skip 5` on 2-GPU rows vs `7` on 1-GPU):

| Configuration | Pack & Drafter | Short Decode | 32k Filled (pp / tg) | 131k Filled (pp / tg) | 250k Filled (pp / tg) | Multi-Turn (mean / med) | RAM Cache Restore |
|---|---|---:|---:|---:|---:|---:|---:|
| **Base Avalon (`88ef84c`, 1 GPU)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (tail-skip 7) | 108.9 t/s | 3,564 / 107.7 t/s | 3,475 / 105.8 t/s | 3,333 / 108.0 t/s | 117.1 / 124.6 t/s | — |
| **Avalon-TP (1 GPU, default)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (tail-skip 7) | **110.6 t/s** *(+1.6%)* | 3,552 / **112.2 t/s** *(+4.2%)* | 3,463 / **107.1 t/s** *(+1.2%)* | 3,320 / 102.6 t/s | 117.1 / 118.1 t/s | — |
| **Avalon-TP — 2-GPU TP (MTP)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (max 4 drafts) | **157.4 t/s** | **4,452 / 157.6 t/s** | **4,291 / 154.4 t/s** | **4,138 / 149.6 t/s** | 177.1 / 189.1 t/s | 164.2 t/s (`81.4%` acc) |
| **Avalon-TP — 2-GPU TP (DFlash2)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), DFlash2 `Q8_0` (max 7 drafts) | 153.4 t/s | 4,395 / 152.8 t/s | 4,274 / 147.3 t/s | 4,136 / **150.7 t/s** | **184.9 / 207.2 t/s** *(+9.6% med)* | **185.2 t/s** *(+12.8%, `89.2%` acc)* |
| **Avalon-TP — 2-GPU TP (Floor-Fix MTP)** | [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (97.4 GiB), MTP (max 4 drafts) | 143.5 t/s | 4,217 / 136.3 t/s | 4,083 / **135.4 t/s** | 3,819 / 136.6 t/s | 169.8 / 182.9 t/s | — |
| **Avalon-TP — 2-GPU TP (Floor-Fix DFlash2)** | [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF), DFlash2 `Q8_0` (max 5 drafts, `NT=1`) | **147.0 t/s** *(+2.4%)* | **4,388 / 141.5 t/s** *(+3.8%)* | **4,245** / 134.4 t/s | **4,077 / 145.0 t/s** *(+6.1%)* | **175.2 / 194.2 t/s** *(+6.2% med)* | **178.6 t/s** (`84.3%` acc) |
| **Avalon-TP — 2-GPU TP (Agnes MTP\*)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (101.8 GiB), adaptive MTP (max 5 drafts) | 142.6 t/s | 4,351 / 132.2 t/s | 4,217 / 132.9 t/s | 4,042 / 125.2 t/s | 156.6 / 151.3 t/s | 130.8 t/s (`71.1%` acc) |
| **Avalon-TP — 2-GPU TP (Agnes DFlash2\*)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF), DFlash2 `Q8_0` (max 5 drafts, `NT=1`) | **143.8 t/s** | 4,317 / **142.7 t/s** *(+7.9%)* | 4,209 / **139.0 t/s** *(+4.6%)* | 3,995 / **135.9 t/s** *(+8.5%)* | **170.3 / 174.4 t/s** *(+15.3% med)* | **176.4 t/s** *(+34.9%, `85.9%` acc)* |

*\*Agnes rows were measured back-to-back with 1 GiB reserved VRAM per GPU (`GGML_CUDA_MOE_CACHE_RESERVE_MB=1024`). Across a long-context workload mix (36% 16–48k, 40% 48–128k, 24% 128k+), Native GPU DFlash2 lifts Agnes from **130.5 → 144.4 t/s (+10.7%)** while cutting drafter time by **56%** (`4.45 → 1.95 ms/step`). Under Agnes's recommended sampling settings (`temperature=1.0, top_p=0.95, top_k=20, repeat_penalty=1.05`), calibrating `LLAMA_DFLASH_CAL_FILE` with `--spec-draft-n-max 6` lifts multi-seed sampled decode to **132.9 t/s** (+4.1% over default DFlash2, +10.2% over MTP).*

### Custom Packs & 24-Task Eval Summary (18 Coding + 6 Math Tasks, Unbounded Reasoning)

| Pack | Size | 24-Task Eval | Total Completion Tokens | Hugging Face |
|---|---:|---:|---:|---|
| **Stock `IQ3_KS`** | 89.0 GiB | 22/24 (91.7%) | 832k (baseline) | [freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) |
| **Floor-Fix `IQ4_KS`** | 97.4 GiB | **23/24 (95.8%)** | 794k *(−4.7% vs IQ3)* | [chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) |
| **Agnes `IQ4_XS` *(Recommended)*** | 101.8 GiB | **23/24 (95.8%)** | **635k *(−23.7% vs IQ3 / −20% vs IQ4)*** | [chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) |

---

## Qwen4-35B-A3B (BetterBench `--quick` & Greedy Curves)

Measured with Native GPU DFlash2 (`dflash2-Qwen4-35B-A3B-Q8_0.gguf` + `--spec-draft-vocab data/draft-vocab/en-fr.bin`, `565 MiB` VRAM, `n_max=7`):

| Config (DFlash2 `en-fr` 65k, `n_max=7`) | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ4K`** (`262k` ctx, `-ub 32768`) | **238.3 t/s** *(+16% vs 1×)* | **300.7** | **252.3** | **330.0** | **264.0** | **223.5** | **161.6** | **210.5** | **160.8** | 99.1% | **4,463 / 5,574 / 6,037 / 6,443 t/s** |
| **1× GPU · `IQ4K`** (`65k` ctx, `-ub 16384`) | **205.9 t/s** | 241.5 | 212.3 | **261.6** | 221.6 | 218.3 | 144.9 | 192.2 | 146.2 | 99.1% | **3,510 / 5,413 / 5,947 / 5,959 t/s** |

- **Greedy `qwen4-curves` (`T=0`):** 2× TP `IQ4K` + DFlash2 (`en-fr.bin`) averages **`297.4 t/s` codegen** (`300.5 / 298.6 / 273.6`) and **`196.7–201.4 t/s` prose** — **+13.3% / +11.1%** over upstream Dec 19 (`262.4 / 177.1 t/s`, 1× HRX).
- **1× RX 7900 XT `en.bin` (`502 MiB`, `1.16 ms` draft):** `180.9 t/s` mean / `189.6 t/s` median multi-turn (`228.6 t/s` code, `204.1 t/s` at 27.6k, `151.5 t/s` at 250k).
- **Native Wave32 HIP DSpine2 (`b=8`):** Fully integrated (`8.09–8.69 ms/step` draft, 0 spills); DFlash2 remains the Qwen4 throughput winner (`~2×` faster draft/decode).

---

## Sampled API Throughput & Correctness

- **Sampled OpenAI API (`top_p=0.95`, `min_p`, penalties):** Exact GPU vocab-split top-k (`vtopk`) eliminates 248k-float D2H logit copies across speculative verification steps, cutting sampler accept time by **86%** (`7.12 → 1.02 ms/step`) and lifting real-world sampled throughput by **+20% to +30%** (`top_p=0.95`: `90.7 → 108.6 t/s`; `top_p` + penalties: `67.4 → 87.3 t/s`, `+29.5%`; `top_k` + penalties: `+28.1%`) with `0` verified mismatches (`LLAMA_TP_VOCAB_TOPK_VERIFY=1`).
- **Correctness:** `31/31 (1.0000)` argmax agreement vs single-GPU base Avalon (`mean_kl = 0.0196`, decode `0.0024`), 250k context verified clean, and both GPUs settle to **0% / 0%** idle utilization.
