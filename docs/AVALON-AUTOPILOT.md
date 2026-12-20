# Avalon-TP Autopilot: Hardware, RAM, and Default Configuration Guide

Avalon-TP's `llama-server` includes a built-in auto-configuration pass (**Avalon-TP Autopilot**) that inspects your AMD GPUs, free VRAM, available system/cgroup RAM, and target/draft GGUF headers before ROCm initializes, then applies safe, fast defaults automatically.

In most cases you only need:

```bash
./build/bin/llama-server -m /path/to/model.gguf
```

Or with a drafter (DFlash2, DSpine, DSpine2, or MTP — auto-detected from the draft GGUF header):

```bash
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf
```

---

## Preview What Autopilot Will Pick (`--avalon-auto-dry-run`)

Before loading a multi-gigabyte model (or when filing a bug report), run:

```bash
./build/bin/llama-server --avalon-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]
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

- **Mixed XT + XTX slot ordering:** When `HIP_VISIBLE_DEVICES` is unset, Autopilot automatically assigns the card with more free VRAM (e.g., the 24 GiB 7900 XTX) to rank 0, where the drafter and output head overhead live. If you explicitly set `HIP_VISIBLE_DEVICES`, your card order is preserved and `GGML_TP_EXPERT_PCT0` is computed proportionally for that order.
- **iGPUs & busy GPUs:** Integrated GPUs (`< 8 GiB` VRAM) and GPUs occupied by another workload (`< 14 GiB` free VRAM) are automatically skipped. If only one discrete GPU is free, Autopilot falls back cleanly to single-GPU mode.
- **LXC / containers:** Autopilot checks `/dev/dri/renderD*` permissions in addition to KFD topology, so a 1-GPU container never falsely tries TP=2 on unbound host GPUs.

### Secondary / Best-Effort Targets

| GPU Family | Detection | Safe Guards Applied |
|---|---|---|
| **Other RDNA3** (`gfx1101` / `gfx1102`, e.g., RX 7800 XT 16 GiB) | Auto (1× or 2× TP=2) | `n_ctx` capped to 131,072 for 14–18 GiB free VRAM |
| **RDNA2** (`gfx1030`–`gfx1032`, e.g., RX 6800 XT / 6900 XT 16 GiB) | Auto (1× or 2× TP=2) | `GGML_CUDA_MOE_SHEXP_STREAM=0` (avoids gfx1030 hardware queue pressure), `GPU_MAX_HW_QUEUES` untouched, `n_ctx` capped to 131,072 |
| **RDNA4** (`gfx1200`–`gfx1201`) | Auto | Conservative `GGML_CUDA_MOE_SHEXP_STREAM=0` until measured |
| **Non-AMD / Windows / CPU-only** | No-op | Autopilot stays inactive; standard `llama-server` behavior |

---

## RAM Tiers & Quant Fit Matrix

Avalon-TP keeps dense weights and the hot MoE expert cache in VRAM, and holds cold MoE experts in host RAM. Whether experts fit 100% in RAM (`PIN_ALL`) or spill into a partial host arena (`PARTIAL_ARENA`, streaming cold experts from SSD via `O_DIRECT`) depends on usable RAM minus `GGML_CUDA_MOE_ARENA_MARGIN_MB`.

| Usable Host RAM | Auto `ARENA_MARGIN_MB` | NemoChonk IQ3_XXS (`32.9 GiB` exp) | NemoChonk MXFP4 (`45.9 GiB` exp) | Qwen3.8 IQ3_KS (`~81 GiB` exp) | Qwen4-35B (`~35 GiB` exp) |
|---|---|---|---|---|---|
| **128 GB** (~120 GiB) | `10240` | `PIN_ALL`, `--cache-ram 16384` | `PIN_ALL`, `--cache-ram 16384` | `PIN_ALL`, `--cache-ram 10240` | `PIN_ALL`, `--cache-ram 16384` |
| **64 GB** (~60 GiB) | `4096` (nudge `3072` if borderline) | `PIN_ALL`, `--cache-ram 4096` | `PARTIAL_ARENA`, `--cache-ram 0` | `PARTIAL_ARENA`, `--cache-ram 0` | `PIN_ALL`, `--cache-ram 4096` |
| **32 GB** (~30 GiB) | `2048` | `PARTIAL_ARENA`, `--cache-ram 0` | `PARTIAL_ARENA`, `--cache-ram 0` | `PARTIAL_ARENA`, `--cache-ram 0` | `PARTIAL_ARENA`, `--cache-ram 0` |

> **64 GB RAM recommendation:** For NemoChonk-Nano on 64 GB DDR5, **IQ3_XXS (`32.9 GiB` experts)** is 100% RAM-resident (`PIN_ALL`) with zero SSD reads after load. **MXFP4 (`45.9 GiB` experts)** runs via the partial host arena (`--cache-ram 0` automatically set to prevent prompt-cache RAM pressure) and streams cold experts from your NVMe during prefill.

---

## Model & Drafter Defaults Applied Automatically

Autopilot only activates for Avalon-TP MoE architectures (`qwen4exp` and `nemochonk`). All other GGUF architectures (`llama`, `qwen2`, `qwen3`, `deepseek2`, etc.) are left completely untouched.

| Setting | `qwen4exp` (Qwen3.8 / Agnes / Qwen4-35B) | `nemochonk` (NemoChonk-Nano) |
|---|---|---|
| Offload & MoE | `-ngl 99` | `-ngl 99 -cmoe`, `LLAMA_TP_EXPERT_VRAM=0` |
| Attention & KV | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` |
| Batch (`-b / -ub`) | `32768 / 32768` (`8192 / 8192` if partial arena) | `2048 / 2048` (`4096 / 4096` on MXFP4 with ≥ 16 GiB RAM headroom) |
| VRAM Reserve | `GGML_CUDA_MOE_CACHE_RESERVE_MB=1024` | `GGML_CUDA_MOE_CACHE_RESERVE_MB=768` |
| Tail Skip | `--moe-tail-skip 5` (512-expert Qwen3.8 only) | Default (`7`) |
| RDNA3 Kernels | `GGML_CUDA_MOE_SHEXP_STREAM=5`, `GPU_MAX_HW_QUEUES=3`, `GGML_CUDA_QWEN4_HC_DP4A=1`, `GGML_CUDA_QWEN4_HC_REPACK=3`, `GGML_CUDA_MMQ_J_MAX=64`, `GGML_CUDA_RDNA_HEAD=1` | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GGML_CUDA_RDNA_HEAD=1` |
| **DFlash2 / DSpine** (`-md`) | `--spec-type draft-dflash --spec-draft-n-max 6 --spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_DFLASH_NT=1` | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0`, `LLAMA_DFLASH_HEAD_Q4=1`, `LLAMA_DFLASH_CONF=0.20`, `LLAMA_DFLASH_FULL_WINDOW=4096` + auto `nemochonk-en65k.bin` |
| **DSpine2** (`-md`) | `--spec-type draft-dspine2 --spec-draft-n-max 7 --spec-draft-p-min 0.0` | Same |
| **MTP** (`-md`) | `--spec-type draft-mtp --spec-draft-n-max 4 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_MTP_WINDOW=4096` | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.0 -ubd 256`, `LLAMA_MTP_WINDOW=4096` + auto `nemochonk-en65k.bin` |
| Companion files | Auto-detects `moe-cache-ranking*.bin` in the model directory (validated against `n_layers` & `n_experts`) | Same + auto-detects `nemochonk-en65k.bin` beside draft/model |

---

## Override Precedence & Manual Controls

Precedence is strictly:

```
Explicit CLI flag  >  Explicit environment variable  >  Avalon-TP Autopilot  >  C++ built-in default
```

| Goal | How to Override |
|---|---|
| Disable Autopilot completely | `--avalon-auto off` (or `--no-avalon-auto`, or `AVALON_AUTO=0`) |
| Force single-GPU on a 2-GPU machine | `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0` |
| Force layer split instead of TP=2 | `-sm layer` (automatically blocks auto-TP) |
| Pin exact GPU order (e.g., mixed XT+XTX) | `HIP_VISIBLE_DEVICES=0,1` |
| Override TP expert split ratio | `GGML_TP_EXPERT_PCT0=48` |
| Override context / batch / prompt cache | `-c 131072`, `-b 4096 -ub 4096`, `--cache-ram 0` |
| Disable host expert arena (use OS page cache) | `GGML_CUDA_MOE_ARENA_MB=0` (or `GGML_CUDA_MOE_ARENA_MB=0 GGML_CUDA_MOE_PIN=0`) |
| Opt back into NemoChonk direct VRAM experts | `LLAMA_TP_EXPERT_VRAM=1` |
| Disable FP16 TP allreduce | `GGML_TP_FP16=0` |

---

## Linux Host Tuning (Recommended for ROCm)

To keep Linux memory compaction from evicting KFD GPU queues during large expert registrations:

1. Allow unlimited memlock (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in systemd).
2. Set `vm.compact_unevictable_allowed = 0` (`sudo sysctl -w vm.compact_unevictable_allowed=0`).
3. On multi-GPU hosts, keep PCIe runtime PM disabled on the GPUs (`echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control`) to avoid amdgpu PSP resume wedges on idle cards.
