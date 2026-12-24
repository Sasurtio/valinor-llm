# Valinor Fork Changes & Default History

Living changelog of features, default changes, and stability fixes added on top of upstream `freriadoc/Avalon` in `chaples55/valinor-llm`.

> **Maintainer rule:** Every feature merge or default change into `main` appends a dated entry here noting affected hardware/models and any override flags.

---

## 2026-12-24 — Direct Non-Graph H2D Fast Path, Run-Batched Private H2D Waits & Pinned-Range Classifier (PR #11, `@Sasurtio`)

- **Pinned Host-to-Device Prefill Optimization (`ggml/src/ggml-cuda/{common.cuh,ggml-cuda.cu,moe-cache.cu,moe-cache.cuh}`):**
  - Replaced per-copy two-event ping-pong waits in `ggml_cuda_h2d_sync_copy` (from `d9fc81b57`) with two complementary paths:
    1. **Direct stream-ordered H2D for non-graph contexts (`!host_sync && !used_for_graph`):** Backends that never capture or launch a CUDA/HIP graph (such as the scheduler's MoE prefetch backend `pf.backend`) issue `cudaMemcpyAsync` directly on their own stream with zero private-stream mutex traffic, zero `order_ev`/`done_ev` cross-stream waits, zero `EV_SLOTS` host waits, and zero `cudaStreamIsCapturing` calls, preserving strict GPU stream ordering behind `pf.free[slot]`.
    2. **Run-batched private-stream waits for graph-capable contexts (`used_for_graph || capturing || host_sync`, from PR #11):** Consecutive copies on a graph-capable stream form a run with one `order_ev` at run start and one `done_ev` closed by `stream()` (and `~ggml_backend_cuda_context()`), with `acquire`/`release` atomics, cleared open-run state after `host_sync` / fallback drains, and no redundant mutex lock when opening a new run.
  - Added a lock-free `thread_local` generation-cached `ggml_cuda_pinned_classify()` (overflow-safe range test) and passed `known_pageable` into `ggml_cuda_host_copy_bounce`, eliminating cross-rank `g_pinned_rng_mu` contention and redundant `hipPointerGetAttributes` calls on hot expert copies (and fixing premature run-closing on `<= 16 KiB` copies).
  - Fixed a pre-existing registration-order bug in `moe_cache_pin_tensor` (`moe-cache.cu`) that recorded ranges in `g_pinned_ranges` before checking `cudaHostRegister` success (polluting the pinned registry when registration failed on Windows read-only mmap).
  - Verified on Windows 11 **RX 9070 XT** (`gfx1201`, ROCm 10.2):
    - `test-backend-ops` (`ROCm0`): `CPY` 251/251, `SET_ROWS` 159/159, `MUL_MAT_ID` 1,026/1,026 passed (`1,436/1,436`).
    - `Qwen4-35B-A3B UD-Q4_K_XL` pinned `WIN_ARENA` (`-ub 8192`, compute-bound): 18.4K prefill **`1,476 → 6,101 t/s`** (`4.1×` over `main`), 73.4K **`6,000 t/s`**, `4/4` planted facts, `0` NaN logprobs.
    - `Qwen4-35B-A3B UD-Q4_K_XL` pinned `WIN_ARENA` (`-ub 2048`, DMA-bound): 19K prefill **`348 → 4,174` (PR #11) → `4,429 t/s`** (`+6.1%` over PR #11, `12.7×` over `main`), 75.8K **`4,282 t/s`**, `4/4` facts, `0` NaN logprobs.
    - `Qwen4-35B-A3B UD-Q4_K_XL` + DFlash2 (`WIN_PAGE_CACHE`, `-c 262144`): 75.8K prefill **`3,213 t/s`**, decode **`114–128 t/s`**, `4/4` facts, `0` NaN logprobs.
    - `NemoChonk-Nano-95B UD-IQ2_XXS` (`d9fc81b57` repro, `-c 131072 -b 4096 -ub 2048`): 31K prefill **`460 → 3,048 t/s`** (`6.6×` over `main`), 123K × 2 **`2,985` / `2,970 t/s`**, `4/4` facts and `0` NaN logprobs across all passes.
  - Verified by PR #11 author on 2× RX 9060 XT (`gfx1200`, 16 GiB, Linux ROCm 10.2, `LLAMA_TP=1`), Qwen4-35B-A3B `Q4_K_XL` + `draft-mtp`, `-c 524288 -ctk q8_0 -ctv q8_0` (on `c23db1f24`, same within 1% on `30156a40f`): 16K prefill **`2,309 → 2,566 t/s`** and 64K **`2,275 → 2,596 t/s`** with `--kv-host-sparse`; **`1,806 → 2,129 t/s`** and **`1,949 → 2,247 t/s`** with K/V in VRAM; `6/6` planted facts found in a 127K prompt.
  - No new flag or default change.

---

## 2026-12-23 — Live `--api-key-file` Reload, Engine RAM / Arena Sparkline, Immediate Stop Feedback & In-Progress Recent Requests

- **In-Progress Requests in Valinor Launcher Recent Requests (`tools/valinor-launcher/{log-parser.{h,cpp},launcher-core.cpp,valinor-launcher.cpp,web/{index.html,style.css,app.js}}`):**
  - Added per-task `active_requests` tracking in `ValinorLogState` (populated immediately on `launch_slot_`, updated on prefill/decode heartbeats, cleared on `release:` with multi-slot phase preservation) and live `/api/snapshot` enrichment while busy so short/mid requests display real-time prompt/decode token counts, tok/s, vision badges, and ticking elapsed seconds without idle polling overhead.
  - Prepended highlighted `Prefill` / `Decode` live rows (paired with pulsing dot + text badge and Forced Colors / reduced-motion support) at the top of **Recent Requests** in the Valinor Launcher (matching the Valinor Web UI).
- **Launcher UX Polish (`tools/valinor-launcher/{webview-host-win.cpp,valinor-launcher.cpp,launcher-core.{h,cpp},web/{index.html,style.css,app.js}}`):**
  - Added a 1 Hz sparkline to the **Allocated Arena / Engine RAM** row, immediate **`■ Stopping…`** / **`▶ Starting…`** feedback on the Start/Stop Server button, and set the default Launcher window width to the 2-column minimum (`1048` CSS px client width, DPI-scaled).
- **Live API Key File Reloading (`common/common.h`, `common/arg.cpp`, `tools/server/server-http.cpp`, `tools/valinor-launcher/{launcher-core.cpp,web/{index.html,app.js}}`):**
  - Tracked CLI `--api-key` values (`api_keys_cli`) separately from `--api-key-file` paths (`api_key_files`) and replaced static middleware key capture with a thread-safe `live_api_key_store` in `server-http.cpp` that checks file metadata stamps (`GetFileAttributesExW` on Windows, `stat()` on POSIX) and atomically reloads keys whenever `--api-key-file` changes on disk — adding, enabling, disabling, deleting keys, or toggling auth on/off takes effect immediately on the next request without restarting `llama-server`.
  - Updated `valinor-launcher` to always pass `--api-key-file <config_dir>/api-keys.active.txt` (writing a comment-only file when auth is disabled), removed `"API Keys"` from restart-required cold diff fields, kept internal `/dev/reconfigure` auth synced live, and updated the Settings → API Keys UI to show `⚡ Live Sync`.
- **Host MoE Arena & Engine RAM Reporting (`tools/valinor-launcher/{log-parser.{h,cpp},launcher-core.{h,cpp},web/{index.html,app.js}}`, `tools/server/server-monitor.cpp`, `tools/ui/valinor/index.html`):**
  - Sampled live `llama-server` process resident RAM (`K32GetProcessMemoryInfo` WorkingSet on Windows, `/proc/<pid>/status` `VmRSS` on Linux) and parsed live `[mem] gpu ... arena <used>/<alloc> MiB` telemetry.
  - When no host arena is allocated (e.g., Qwen4-35B under `WIN_PAGE_CACHE`, `PIN_ALL`, or dense models), both hardware monitors display **`No Arena Cap`** alongside live **Engine RAM** usage (and % of total RAM bar), while active arenas continue showing allocated + used + pinned sizes.

---

## 2026-12-23 — Allocated Arena Size & Disk Read/Write Speed (with High-Write SSD Wear Alerts) in Hardware Monitors

- **Server Monitor & Valinor Web UI (`tools/server/server-monitor.cpp`, `tools/ui/valinor/{index.html,style.css}`):**
  - Exposed non-duplicated host MoE arena totals (`metrics.arena.{allocated_bytes,used_bytes}` and per-device `arena_bytes`/`arena_used_bytes`) from `llama_memory_report` in `/api/snapshot` and `/api/stream`, and added an **Allocated Arena** meter + stat to the Hardware host card.
  - Enabled Windows disk read/write throughput sampling via PDH `\LogicalDisk(*)\Disk {Read,Write} Bytes/sec` (sharing the existing PDH query) and extended both Windows and Linux (`/proc/diskstats`) disk telemetry with `total_read_bps`, `total_write_bps`, `max_write_dev`, and `max_write_bps` so heavy pagefile/swap writes on any drive (e.g., `C:` when models live on `D:`) are caught.
  - Highlighted disk writes in amber at `≥ 20 MB/s` and red with an inline `⚠ High write · SSD wear` alert badge at `≥ 50 MB/s` (accessible icon + text + Forced Colors Mode support).
- **Valinor Launcher (`tools/valinor-launcher/{hw-monitor.{h,cpp},hw-monitor-linux.cpp,log-parser.{h,cpp},launcher-core.{h,cpp},valinor-launcher.cpp}`, `tools/valinor-launcher/web/{index.html,style.css,app.js}`):**
  - Added cross-platform system disk read/write B/s sampling (Windows PDH `LogicalDisk` + Linux `/proc/diskstats`) with sparkline history and `[moe-cache]` arena allocation log parsing (both Windows Direct I/O committed/pinned and Linux registered formats, with self-test coverage in `valinor-launcher --self-test`).
  - Added **Allocated Arena**, **Disk Read**, and **Disk Write** meters to **Live Inference & Hardware Telemetry**, turning the write readout, bar, and sparkline red with a `⚠ High write · Drive wear` badge at `≥ 50 MB/s`.

---

## 2026-12-23 — Vision Request Badges in Valinor Web UI & Launcher

- **Per-Request Vision Detection & Monitor Persistence (`tools/server/server-common.{h,cpp}`, `tools/server/server-context.cpp`, `tools/server/server-monitor.{h,cpp}`):**
  - Added `server_tokens::count_image_chunks()` to count actual `MTMD_INPUT_CHUNK_TYPE_IMAGE` chunks per request (so text-only requests with `--mmproj` loaded are not mislabeled as vision).
  - Propagated `vision_images` through `on_slot_start`, `on_slot_progress`, and `on_slot_finish`, persisted `vision_images` on vision rows in `requests.jsonl` (omitted when `0` for backwards compatibility), and exposed `has_vision` + `vision_images` in `/api/snapshot`, `/api/stream` (`current`, `active_slots`, `last`), and `/api/requests`.
  - Logged `vision_images = N` on `launch_slot_` and `vision images = N` in `print_timings()` only when `N > 0` (text-only log lines remain unchanged).
- **Valinor Monitor Web UI (`tools/ui/valinor/{style.css,common.js,index.html}`):**
  - Added an accessible `Vision` badge (inline SVG image icon + `Vision` / `Vision ×N` label + tooltip, styled with theme tokens across all 6 Valinor themes and Forced Colors Mode) next to Status in the **Recent requests** table (both active and completed rows) and in the **Live** panel header.
- **Valinor Launcher (`tools/valinor-launcher/{log-parser.{h,cpp},launcher-core.cpp,valinor-launcher.cpp}`, `tools/valinor-launcher/web/{index.html,style.css,app.js}`):**
  - Extended `ValinorLogState` and `/api/telemetry` to track per-request `has_vision` / `vision_images` (both live and in `recent_requests`), displaying the matching `Vision` badge next to timestamps in **Recent Requests** and in the **Live Inference & Hardware Telemetry** header during active vision requests, with self-test coverage in `valinor-launcher --self-test`.

---

## 2026-12-23 — Fix TP=2 `s_mine[32]` LDS Overflow & Eager P2P GPU-Spin vs `module_mu` ABBA Deadlock

- **TP=2 Direct P2P Decode & 1-Block Exchange Fixes (`ggml/src/ggml-cuda/tp-add-peer.cu`):**
  - Sized `__shared__ uint32_t s_mine[GGML_CUDA_TP_P2P_DEC_MAX_TOK]` (`64`, up from `32`) in `tp_exchange_spin_1blk_kernel`, `tp_exchange_spin_1blk_p2p_kernel`, and `tp_exchange_spin_1blk_q8_kernel`, preventing out-of-bounds LDS writes into `s_ok` for `33 <= n_tokens <= 53` on narrow-width exchanges (e.g. NemoChonk `n_embd = 768` during `post_spec_warmup` and short prompt chunks).
  - Added `tp_eager_spin_drain()` on all uncaptured (`!is_capturing`) GPU-spin and fused P2P TP exchanges (`ggml_cuda_op_tp_add_peer`, Pass 3C `rms_norm_mul`, Pass 3D `wres_write_read`, Pass 3F `post_add_pre_norm`) and restricted `ggml_cuda_tp_fusable` (K1 fusion) to captured streams. Eliminates the 4-way ABBA deadlock where an eager GPU-spin P2P kernel stayed active on GPU 0 while Rank 0 acquired `ggml_cuda_compute_forward`'s `module_mu` and hit a device-synchronizing `hipblasSetWorkspace` → `hipFree` or `hipModuleLoadData`, blocking Rank 1 on `module_mu` (zero overhead on captured HIP graphs).
  - Extended P2P initial device-ordinal handshake wait from `500 ms` to `min(timeout_ms, 10 s)` with release semantics, and clamped `block_q8_1` `d`/`sum` to `[-65504, 65504]` in Pass 3C/3D/3F fused Q8_1 stores.

---

## 2026-12-23 — Long-Context FlashAttention FP32 `VKQ`, `q8_1` Clamp, Sampler `NaN` Guard, Multimodal Marker Isolation & Jinja Unary Minus (Issues #8, #9)

- **Long-Context FlashAttention `VKQ` FP32 Accumulation & Zero-Denom Guards (`ggml/src/ggml-cuda/{fattn-vec.cuh,fattn-mma-f16.cuh,fattn-tile.cuh,fattn-common.cuh}`, `ggml/src/ggml-cpu/ops.cpp`):**
  - Switched `VKQ` accumulators from `half2` to `float2` / `float` in `fattn-vec.cuh` (all head sizes), `fattn-tile.cuh` (all head sizes, with zero-extra-LDS chunked FP32 combine), `fattn-mma-f16.cuh` on RDNA3/RDNA4 WMMA for `DKQ <= 192` (`DV <= 128`, preserving packed `half2` at `DKQ = 256` to avoid spilling), and CPU `ggml_compute_forward_flash_attn_ext_f16_one_chunk` (`VKQ32` instead of `VKQ16` for `F16` V, matching upstream `#29774`), and kept FP32 `VKQ_C` in FP32 through shared-memory `tile_Q` combine instead of casting unnormalized sums to `half` before dividing by `KQ_rowsum`.
  - Prevents unnormalized `VKQ` sums exceeding `±65,504` on long-context NoPE full-attention layers (e.g., Muse-Glimmer at 55k–512k context) from overflowing to `±Inf` → `NaN`, and guards `/ rowsum` / `/ KQ_sum` / `/ VKQ_denominator` against `0/0 = NaN`.
- **`q8_1` Activation Scale/Sum FP16 Overflow Clamp (`ggml/src/ggml-cuda/{quantize.cu,mmvq.cu}`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-cpu/arch/x86/quants.c`):**
  - Clamped `block_q8_1` `d` and `sum` to `[-65504, 65504]` across `quantize_q8_1`, `quantize_mmq_q8_1` (`DS4`), Valinor's fused SwiGLU / `mul_mat_vec_q` `q8_dst` writers in `mmvq.cu`, and CPU `quantize_row_q8_1` (matching upstream `#21652`), preventing large activations (`|sum| > 65504`) from producing `±Inf` and `0 * Inf = NaN` in `Q4_K`/`Q5_K`/`Q4_1`/`Q5_1` dot products.
- **Sampler `NaN` Defense-in-Depth (`src/llama-sampler.cpp`):**
  - Updated `llama_token_data_array_partial_sort{,_inplace}` to enforce strict weak ordering (`finite/+inf > NaN > -inf`, preventing `std::partial_sort` UB on `NaN` logits and keeping unmasked candidates ahead of `-inf` grammar-masked tokens) and hardened `llama_sampler_dist_apply` to log and recover from non-finite logits without falling back to `cur_p->size - 1` (which previously selected grammar-forbidden token `62` `'R'` under `--top-k 64`, causing stray `'R'` corruption and `Unexpected empty grammar stack after accepting piece: R (62)`).
- **Muse-Glimmer Parser & SWA Live-State Reuse (`common/parsers/muse-glimmer.cpp`, `tools/server/server-context.cpp`):**
  - Added `thinking_start_tag` (`" to=self<|message|>"`) and `thinking_end_tags` (`{"<|eom|>"}`) to `muse-glimmer.cpp` (enabling `--reasoning-budget` and `answer_room`), ported union-typed tool-argument handling (`#35590`), and accepted live SWA states with `pos_min == 0` when prompts are shorter than `n_swa` (`#35292`, preventing redundant image re-encoding on short follow-up turns).
- **Multimodal Media-Marker Collision Fix (`tools/server/{server-common.h,server-common.cpp,server-context.h,server-context.cpp}`):**
  - Bypassed `mtmd` marker scanning on text-only OAI/Anthropic/CLI/count-tokens requests (`allow_text_only = true` → single-part `mtmd_tokenize_from_parts`) so conversations quoting `/props`'s exposed `media_marker` never fail with `number of media markers in text (1) exceeds number of bitmaps (0)`.
  - For OAI chat, Responses, Anthropic Messages, token-count, and multimodal embeddings requests containing actual media, generated a private per-request `<__media_...__>` sentinel guaranteed distinct from `/props`'s `get_media_marker()` and absent from request text, splitting and tokenizing via `mtmd_tokenize_from_parts` while preserving `get_media_marker()` on `/apply-template`, `/completion` (`multimodal_data`), and `/v1/audio/transcriptions`.
- **Jinja Lexer Unary `+`/`-` After Expression Keywords (`common/jinja/lexer.cpp`):**
  - Treated `+`/`-` following expression-introducing keywords (`else`, `if`, `elif`, `and`, `or`, `not`, `in`, `is`, `return`) as unary rather than binary subtraction, fixing `Unexpected token: -` when loading templates such as Unsloth's embedded NemoChonk chat template (`else -1`).

---

## 2026-12-23 — Multi-Shape Partial-Arena Zone Lending & Qwen4Exp Vision+MTP Fixes (PR #7, `@calebrio02`)

- **Per-Shape Prefill Zone Lending (`ggml/src/ggml-cuda/moe-cache.cu`):**
  - Decoupled per-arena `a.lend()` from the per-device `device->arena_zone_lent` flag via `moe_arena_lend_locked()` across all 5 lending sites (`moe_cache_prefill_sources`, `ggml_cuda_moe_ring_block`, and `ggml_cuda_nemochonk_prefill_block`), while keeping the device-level `sh.zone_lenders` refcount balanced for `LLAMA_TP=1`. Fixes a 13–15.7× partial-arena prefill stall on multi-shape models (`Qwen3.8-Flash-Next` + `draft-mtp`) where secondary arena shapes previously never lent a prefill zone and fell back to `mmap`.
- **Qwen4Exp Vision + MTP Embedding Width & Graph Reuse Fix (`src/llama-context.cpp`, `src/llama-graph.{h,cpp}`, `src/models/qwen4exp.cpp`):**
  - Validated pure-embedding (`LLAMA_TOKEN_NULL`) MTP batches against `model.hparams.n_embd_inp()` (`2560`) and `batch_inp.n_embd_state` against `batch_inp.n_embd_inp` (`10240`), separated `n_embd` / `n_embd_h` in `llm_graph_input_embd_h`, wired `inp->embd` in `qwen4exp::graph_mtp`, and set `inp->use_embd = ubatch.token ? 0 : 1` explicitly at graph build time (preventing cross-kind graph reuse between reserved vision and token batches). Fixes HTTP 500 crashes on `Qwen3.8-Flash-Next` / `Qwen4` vision + MTP requests.

---

## 2026-12-23 — NemoChonk `PARTIAL_ARENA` Async NVMe Prefill Overlap (PR #6, `@calebrio02`)

- **Intra-Layer NVMe / H2D / GPU Compute Overlap (`ggml/src/ggml-cuda/{moe-cache-nemochonk.{cuh,cu},moe-cache.cu}`):**
  - Added non-blocking priority submission (`moe_arena_readers::submit_priority`) and async `begin` / `wait_range` / `finish` callbacks on `ggml_cuda_nc_arena_sources` so NemoChonk `PARTIAL_ARENA` prefills on Linux 1× AMD GPU (`GGML_CUDA_NEMOCHONK_PREFILL_ARENA=1`) immediately execute VRAM-resident and RAM-arena experts while cold `O_DIRECT` NVMe reads stream in the background and commit chunk-by-chunk (~13–15% faster TTFT on medium 65–8,191-token batches below the `ring_ahead` threshold).
  - Zero-overhead fast path when `n_pending_nvme == 0` (e.g., `ring_ahead`-covered `>= 8K` prefills), RAII `source_context` cleanup aborting uncommitted transit slots on early exit, and live-reloadable kill switch `GGML_CUDA_NEMOCHONK_PREFILL_NVME_OVERLAP=0` (default `1`). No-op on Windows, TP=2, `PIN_ALL`, or non-MXFP4 ungated models.

---

## 2026-12-23 — Named API Key Management in Cross-Platform Valinor Launcher (`valinor-launcher`)

- **Cross-Platform API Keys Backend (`tools/valinor-launcher/launcher-core.{h,cpp}`, `http-client.{h,cpp}`, `valinor-launcher.cpp`, `CMakeLists.txt`):**
  - Added global named API key storage (`<config_dir>/api-keys.json`, atomic writes + `0600` permissions on Linux) with CSPRNG key generation (`BCryptGenRandom` on Windows, `/dev/urandom` on Linux; `val_` + 36 alphanumeric chars), validation (non-empty friendly name, rejects `#`-prefixed/newline/duplicate keys), and active-key export to `<config_dir>/api-keys.active.txt` (`# <friendly name>` comments + active keys only).
  - Passes `--api-key-file <active_file>` to `llama-server` when authentication is enabled and at least one key is active (never exposing raw keys on the process CLI, Copy CLI preview, or logs). Fails closed if writing the active key file fails on server start.
  - Wired `Authorization: Bearer <key>` into `valinor_local_http_request` / `trigger_hot_reload()` so **⚡ Hot Reload** (`/dev/reconfigure`) continues working seamlessly with API key auth enabled, and added an API key fingerprint check to `compute_diff_locked()` so editing active keys while running lights up **↻ Apply & Restart**.
  - Exposed REST endpoints (`/api/api-keys`, `/api/api-keys/{generate,settings,add,update,delete,copy}`) and added isolated round-trip self-test coverage in `valinor-launcher --self-test`.
- **Embedded Web UI (`tools/valinor-launcher/web/{index.html,style.css,app.js,tooltips.js}`, `tools/valinor-launcher/README.md`):**
  - Added a **🔑 API Keys** tab inside **⚙ Settings** (with active key count badge, plus `API Auth: N key(s)` in the plan summary strip) across all 6 Valinor themes, with friendly-name creation, auto-generated or custom keys, copy-to-clipboard, inline rename, per-key **Active / Disabled** toggle, compact native `<dialog>` delete confirmation, masked/revealed display toggle, master **Require API key authentication on server start** toggle, and ELI5 tooltips.

---

## 2026-12-23 — Respect `GGML_PREC_BF16`/`GGML_PREC_F32` in RDNA3/4 FP16 WMMA Kernels (Pixtral / Muse-Glimmer Vision `NaN` Fix)

- **FP16-Activation WMMA Precision Guard (`ggml/src/ggml-cuda/dense-f16.cu`, `ggml/src/ggml-cuda/q4k-planar.cu`, `ggml/src/ggml-cuda/quant-wmma.cu`):**
  - `ggml_cuda_dense_f16_applies` (default-on `GGML_CUDA_DENSE_F16=1`), `ggml_cuda_dense_f16_image_applies`, `ggml_cuda_router_f16_pair_applies`, `ggml_cuda_q8_planar_{prepare,prefill_applies}`, `ggml_cuda_q4k_planar_{prepare,decode_applies,prefill_applies}`, and `ggml_cuda_quant_wmma_{prepare,decode_applies,prefill_applies}` previously ignored `op_params[0]` (`ggml_prec_set_acc`: `GGML_PREC_BF16` / `GGML_PREC_F32`) and (for `dense_f16*` / `router_f16_pair`) `op_params[3]` (`ggml_prec_set_src`).
  - On RDNA3/4, this caused Pixtral (`tools/mtmd/models/pixtral.cpp`) and Muse-Glimmer (`tools/mtmd/models/muse-glimmer.cpp`) `Q8_0` mmproj linear layers—explicitly marked `GGML_PREC_BF16`—to bypass MMQ (`block_q8_1`, range `±8.32M`) into unclamped FP16-activation WMMA (`±65,504`). High-contrast images whose SwiGLU activations exceeded `65,504` (isolated to `v.blk.29.ffn_down.weight` on `ffn_swiglu-29`, `max = 68,523.6`) overflowed to `±Inf` → `NaN` patch embeddings → `NaN` LLM logits → runaway `<unk>` generation with `0%` speculative draft acceptance until client timeout.
  - All RDNA3/4 FP16-activation WMMA dispatchers and planar repacking passes now require `(acc == GGML_PREC_DEFAULT || acc == GGML_PREC_F16) && (src == GGML_PREC_DEFAULT || src == GGML_PREC_F16)`, keeping `GGML_PREC_BF16`/`GGML_PREC_F32` `Q8_0` vision layers on MMQ (and `BF16` weights on native BF16 hipBLAS) with zero impact on LLM decode/prefill (`GGML_PREC_DEFAULT`).
- **Verified Live on CT121 (`NemoChonk-Nano-95B MXFP4_MOE` + `mmproj Q8_0` + DFlash2, 2× RX 7900 XT TP=2):**
  - Standalone `mmproj` probe on failing 1685×1824 screenshot (`2,859` tokens): `9,216` `NaN`s (3 tokens from `tok=656`) → **`0` `NaN` / `0` `Inf`**, bit-for-bit identical between `GGML_CUDA_DENSE_F16=1` and `=0` (`5.25 s` vs `5.26 s`).
  - Live `llama-server` end-to-end on the exact failing prompt: **595.6 s timeout (`45,087` tok, `0 / 45,071` draft acceptance, `NaN` logprobs)** → **`17.17 s` clean `finish_reason=stop`** (`4.12 s` prefill at `707.9 t/s`, `1,743` tok at `135.4 t/s`, `823 / 1,843` = **`44.7%`** draft acceptance, `0` `NaN` logprobs).

---

## 2026-12-22 — Upstream Sync (`freriadoc/Avalon` through `f5b355f0a` & `ggml-org/llama.cpp` through `cbe12fcef`, synced with `main` `ab8a64d40`)

Selective 3-batch cherry-pick / surgical port of 67 active upstream commits (plus 2 reverted/blocked by `freriadoc/Avalon#192`, 2 verified already-covered, 1 NVIDIA-only deferred) in worktree branch `feat/upstream-audit-2026-12-22` (tracked in `docs/UPSTREAM-AUDIT-STATE.json`), merged cleanly with `main` (`ab8a64d40`):

- **Batch 1 — Crash & Correctness Hotfixes (23 commits):**
  - **Avalon (6):** HIP `GPU_MAX_HW_QUEUES < 3` deadlock guard (`DEBUG_HIP_IGNORE_STREAM_PRIORITY=0`, `#147`); Linux & Windows tied-embedding `mmaps_inplace` protection (prevents Linux SIGSEGV and avoids evicting shared pages from Windows working set); recurrent memory non-consecutive warning silence; `moe_cache_hosts()` unconditional `refused = true` for small draft experts; `graph_optimize` `keep()` cross-split compute-tensor preservation; cleared pinned `id_slot` `0/0` NaN guard.
  - **`llama.cpp` (17):** Qwen4 MTP `nextn.hnorm` full `hc * n_embd` norm (`#33778`); `k_get_rows` `2*` grid stride (`#33140`); `GELU_ERF` `erfcf` cancellation fix (`#35117`); `ON_DEVICE` quantized KV copy sizes & error handling (`#30541`, `#30318`, preserved alongside batched host KV restore); failed decode `slot.prompt_clear()` (`#33777`); HTTP/1.1 keep-alive after SSE (`#30492`); non-lazy grammar with `response_format` + tools (`#31956`) & `qwen3-coder` empty param (`#33772`); `ggml-alloc` zero-size free-list fix (`#34898`), `buft max_size` view-init tail fix (`#25584`), and in-place op backend scheduling (`#33716`); shared SWA cell recycling for unified KV live prefix forking (`#32309`); `t_sampling_all` output marking for `-np 2+` speculative decoding (`40f4f4ac9d`); HIP `CU_CHECK` `err_` shadowing (`#33227`); `argmax` all-`-inf` fix extended to Valinor's split/merge kernels (`#33974`); `topk-moe` post-bias NaN sanitize (`#31005`).
- **Batch 2 — RDNA3 / RDNA4 / HIP Performance & Hosted MoE Graphs (15 active, 2 reverted/blocked, 1 already covered, 1 deferred):**
  - **`llama.cpp` (10 implemented, `#31751` already covered, `#31296` NVIDIA-only deferred):** RDNA3 MMF cutoff `8 → 14` (`#34229`); NVFP4 MMQ `y_scale` OOB fix (`#33136`) & standalone `x_scale` write-back fusion (`#26048`, ordered after `quant-wmma` and guarded against Planar64-repacked NVFP4); fixed rocBLAS workspace on ROCm 7+ honoring `ROCBLAS_DEVICE_MEMORY_SIZE` (`#31838` — preserves Valinor's 64 KiB MoE-cache default and uses 32 MiB when unset/0); RDNA3/4 WMMA FlashAttention ALiBi slope fix + maskless vision FA (`#32930`, keeping `DKQ != 40 && DKQ != 72` guard); FA K/V L2 rotation (`#32407`); `Q2_K`/`Q3_K`/`IQ2_XS`/`IQ2_S` MMQ upcast to `Q8_0` (`#35103`, `#35144`, `#35243`, `#35307`).
  - **Avalon (5 active; 2 reverted/blocked by `freriadoc/Avalon#192`):** `GGML_CUDA_MM_AO` (`hipExtAnyOrderLaunch` overlap for GDN BF16 `alpha`/`beta` behind `mmvq_multi` and Valinor planar multi-mat kernels, default ON under HIP, `#145` — override `GGML_CUDA_MM_AO=0`); hosted MoE graph capture/launch server wakeup (`4875434a0` + HIP `afa316034`, adapted with `server_fast_pending` cleared on stream sync so `gpu_fast` 100%-GPU-hit replays do not spin at 100% CPU); `GGML_CUDA_HEAD_PRUNE` exact bit-planar Q8_0 LM head (default ON under HIP — override `GGML_CUDA_HEAD_PRUNE=0`, check mode `=2`; guarded for `q8-planar`, `q4k-planar`, `quant-wmma`, `f16_image`/scratch, TP=2 `vtopk` via `!llama_tp_vocab_split_on()`, DSpine2 `llama_model_read_output_rows` fallback, and `LLAMA_DFLASH_PACK`). *(Reverted `79655bb89` / `0066bb49f` MOE4 K-quant decode-once + `Q6_K` via `c0d443eef` and `6dbc434b4` / `c47decd9f` `Q4_K` fused `gu_down` via `2190018ce` due to bisected `gfx1100` SQC GPU page-fault regression in `freriadoc/Avalon#192`.)*
- **Batch 3 — Server Security, API Compat, Shutdown, & Windows / Tokenizer / DFlash2 (29 implemented, 1 already covered):**
  - **Security & DoS (11):** DNS rebinding `Host` validation & `--cors-origins` (`#32098`), router child browser block (`#32120`), explicit `--allow-unauthenticated-tools` on non-loopback hosts (`#32113`), SSRF private-IP blocking for `/cors-proxy` & media URLs with `--media-allow-private-urls` opt-in (`#32115`), multi-origin CORS matching (`#33602`), JSON >128-level depth rejection (`#30242`), DRY sequence breaker cap at 64 (`#31035`), recursive depth limits across grammar/Jinja/PEG/JSON-schema (`#31153`), grammar integer overflow (`#32551`), invalid `minItems`/`maxItems` crash (`#29497`), and `llama_detokenize` `int32_t` overflow (`#33802`).
  - **Server API & Shutdown (10 implemented, `#32828` already covered):** Invalid UTF-8 & C0 control-char sanitization in PEG tool args (`#31861`, `#31937`); Anthropic `/v1/messages` `output_config.effort` (`#32321`) & single-text/`cache_control` prompt-cache normalization (`#33948`); `/v1/responses` tool call completion & granular `STOP_TYPE_LIMIT_*` reasons (`#31638`); unified-KV prompt-cache restore retry after clearing idle slots (`#30997`); temp=0 checkpoint replay skip re-verify (`#33373`); `server_response` reader unblock on termination (`#33404`); async-signal-safe POSIX signal waiter (`#33481`); Windows `CTRL_BREAK_EVENT` clean shutdown (`#32080`).
  - **Windows, Core I/O, Tokenizer & DFlash2 (8):** Windows `FILE_FLAG_NO_BUFFERING` unbuffered model load (`#26014`); skip mmap prefetch when non-lazy bytes exceed host RAM (`#34074`); Avalon Windows `nvcc`/MSVC build fixes (`fc185cb25`, `f5b355f0a`, extended with `__atomic_exchange_n` shim for `moe-cache.cu`); Unicode `\p{Lu}`/`\p{Ll}`/`\p{Lt}` case splitting for `GPT4O`/`MINIMAX_M2`/`GRANITE_EMB_MULTI`/`TEKKEN` (`#33403`, `#35163`); DFlash `target_layer_ids`/`n_embd_inp_enc` & Qwen4 `ple_n_heads` sanity checks (`#29286`); Qwen4-35B-A3B DFlash2 `dflash.target_feature_tap` metadata support (`#33695`, tri-state `embeddings_layer_inp_attn_mode` preserving backward compatibility with pre-`#33695` RadixArk/Avalon GGUFs and `LLAMA_DFLASH_TAP`).

---

## 2026-12-22 — Mixed Prefill+Decode Concurrency Fix & Batched Fragmented KV Park/Restore

- **Hosted-MoE Decode-Deadline Scheduler (`src/llama-ext.h`, `src/llama-context.{h,cpp}`, `tools/server/server-context.cpp`):**
  - Added `llama_has_streamed_moe_experts(ctx)` (`moe-cache` pool covers `< 98%` of expert bytes) so the preemptive decode-deadline scheduler detects PCIe-streamed MoE models (`nemochonk`, large `qwen4exp`, etc.) without affecting dense or all-VRAM-resident models.
  - Enforced a MoE-amortizing minimum prefill chunk floor (`LLAMA_DECODE_DEADLINE_MIN_CHUNK`, default **`5120`** tokens on streamed MoE vs `128` otherwise, with `<= 1.25×` tail coalescing) so mixed prefill+decode never collapses into `128`-token PCIe expert-streaming death spirals (`2.2 TiB` DMA / `254–310 t/s` prefill).
  - Replaced the fixed 4-step / `80 ms` decode burst cap with exact wall-clock proportional time-sharing (`LLAMA_DECODE_DEADLINE_SHARE_PCT`, default **`45%`** on streamed MoE vs `30%` otherwise, covering full prefill turn duration including DFlash2 drafting/verify and checkpoints), tightened `is_short` to `<= 64` tokens on streamed MoE (matching `moe_small_pass_max`), and prevented `< 512`-token remainder chunks from poisoning `pp_tok_per_ms_ema`.
  - Fixed `near_prompt_end` under chunk-capped prefill (`prefill_chunk_cap > 0`) to trigger only at actual tail checkpoint boundaries (`<= pos + 4` or `4 + n_ckpt_tail`) instead of `< pos + n_ubatch` (`16384`), eliminating `110 MiB` per-chunk checkpoint-eviction storms (`502 → 0` warnings).
- **Batched Multi-Slice GPU State I/O, Contiguous KV Restore, Targeted KV Reclaim, & CoW Prompt-Cache Checkpoints (`ggml/include/ggml-cuda.h`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `src/llama-cuda-stubs.cpp`, `src/llama-context.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`, `common/common.{h,cpp}`, `tools/server/server-task.{h,cpp}`, `tools/server/server-context.cpp`):**
  - Added `ggml_backend_cuda_batch_{get,set}_tensors` (`GGML_CUDA_BATCH_STATE_IO=0` kill-switch, `GGML_CUDA_BATCH_STATE_IO_VERIFY=1` byte-level verifier): uses per-device double-buffered coherent mapped-pinned staging (`2 × 8 MiB`, `hipHostMallocCoherent`, `0` extra VRAM), hardware SDMA `cudaMemcpyAsync` for large contiguous slices (`>= 64 KiB`, `<= 16` descs/slot), 1-launch grid-stride GPU gather/scatter kernels (`k_ggml_cuda_{d2h_gather,h2d_scatter}_grid`) for fragmented unified KV runs, and multi-GPU worker overlap on `LLAMA_TP=1`. Verified `0` byte mismatches across `1.58 GB` / `19,984` descriptors (including `10,704`-slice checkerboarded unified KV saves).
  - Fixed missing `llama_memory_stage_pair::get_n_kv_used()` override on `LLAMA_TP=1`, added `llama_context::kv_take_rows()` + deferred targeted KV-row reclaim during `state_seq_set_data` (eliminating full `kv_release_all()` teardown on RAM prompt-cache restore), and preferred lowest-index contiguous placement (`from_start=true`) in `llama_kv_cache::state_read_meta()` so restored conversations compact fragmented KV ranges back into contiguous spans.
  - Switched `common_prompt_checkpoint::data_tgt` to copy-on-write `std::shared_ptr<std::vector<uint8_t>>` (O(1) zero-copy checkpoint sharing on `prompt_cache::alloc`/`load`) and added recycled pre-faulted buffer pooling + page-aligned `MADV_HUGEPAGE` + async buffer retirement in `server_prompt_cache`.
- **Verified Live on CT121 (`NemoChonk-Nano-95B MXFP4_MOE` + DFlash2, 2× RX 7900 XT TP=2, `--parallel 2 -c 524288`):**
  - **Mixed 1-prefill + 1-decode (`14.6K` tok prefill + active decoder):** Prefill **`2,235 t/s`** (`7.2×–8.8×` vs `254–310 t/s` before), decode during prefill **`35–48 t/s`** (`2.2×–4.5×` vs `10.3–19.1 t/s`), decoder `p95` inter-token gap **`37–39 ms`** (vs `494 ms`), combined Pareto efficiency **`η = 83.0–83.4%`** (vs `21.8%`), **`0`** checkpoint erase warnings (vs `502`). (`24K` tok: `1,903–2,279 t/s` prefill + `38.6–42.8 t/s` decode, `η = 83%`; `4K` incremental: `2,676 t/s`, `1.52 s` TTFT.)
  - **Fragmented `--kv-unified` park + restore (`19.5K` tok while Slot 1 decodes):** Save copy **`92–125 ms`** (vs `5,400–9,333 ms`, **`45×–80×`** faster), restore **`181–208 ms`** (vs `2,800–5,312 ms`, **`15×–25×`** faster), max decoder pause **`593 ms`** (vs `14,030 ms`, **`23.7×`** lower), `moe-cache` KV-row evictions **`64`** across 3 restores (`96%` drop).
  - **Zero regressions:** Solo decode `155.4 t/s`, dual decode `S=2` `216.0 t/s` overlap (`205.7 t/s` sum, `1.39×` scaling, `GapP50 13.1 ms`, `GapP99 46.6 ms`); `test-valinor-autopilot`, `test-dev-reconfigure`, and `test-pos-seq-concurrency` all PASS.

---

## 2026-12-22 — 15-Node Tree DFlash2, In-Place Planar `Q4_K` WMMA, & Universal 28-Quant / 25-Quant Planar64 FP16 WMMA Engine

- **Pillar 1 — 15-Node Branching Tree Speculation + Indirect Tap Gather (`LLAMA_DFLASH_TREE=1`, `ggml/src/ggml-cuda/{dflash2.cuh,dflash2-kernels.cu,dflash2.cu}`, `common/speculative.cpp`, `tools/server/server-context.cpp`):**
  - Added single-slot 15-node branching tree speculation for native GPU DFlash2 (`LLAMA_DFLASH_TREE=1`, `LLAMA_DFLASH_TREE_ALPHA=0.7`, `LLAMA_DFLASH_TREE_MINP=0.0`): builds a beam-pruned verification tree directly on GPU, runs one `T=16` target verify step with tree causal attention mask, commits the longest accepted branch, and gathers accepted-path hidden taps indirectly (`df2_gather_taps_indirect_kernel`) in-graph.
  - Fixed redundant per-thread `volatile` PCIe reads of host-mapped `m_ptrs[tap]` in `df2_gather_taps_indirect_kernel` and `df2_gather_taps_direct_kernel` by broadcasting once per block via `__shared__`, cutting 1k-prompt tap gather overhead from `33 ms` to `< 0.1 ms`.
- **Pillar 2 — In-Place 32-Row Tiled Planar `Q4_K` RDNA3/RDNA4 FP16 WMMA (`GGML_CUDA_Q4K_PLANAR=1`, `ggml/src/ggml-cuda/{q4k-planar.cuh,q4k-planar.cu,ggml-cuda.cu,quantize.cu}`):**
  - Repacks `Q4_K` weights in-place into 32-row × 256-col 128B-aligned tiles (`0` extra VRAM, `≤ 32 MiB` chunk scratch) with 2-wave Wave32 FP16 WMMA decode (`T = 1..16`, single, fused SwiGLU, and multi-mat), single-launch L2-coherent split-K, and on-the-fly `BM=128, BN=256, BK=64` prefill (`T >= 17`) — eliminating `quantize_q8_1` and sustaining `650+ GB/s`.
- **Pillar 3 — Universal 28-Quant FP16 WMMA Engine & 25-Quant In-Place Planar64 (`GGML_CUDA_QUANT_WMMA=1`, `ggml/src/ggml-cuda/{quant-wmma.cuh,quant-wmma-planar-traits.cuh,quant-wmma.cu,ggml-cuda.cu,quantize.cu}`):**
  - **Tier 1 (25-Quant In-Place 64-Row 128B-Aligned Planar64, zero extra VRAM):** `IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP4`, `NVFP4`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_0`, `IQ1_S`, `IQ1_M`, `IQ4_KS`, `IQ4_K`, `IQ3_KS`. Uses 4 waves/WG (64 rows), 4.6 KiB `sX` LDS only, compact 40 KiB L1 FP16 LUTs, pre-swizzled 2-op full-rate sign-apply (`p64_signs_scale_swiz_h8` + `g_p64_ksigns_swiz`), software-pipelined `k_p64_decode_t` (with `N % 64 == 32` tail band for TP=2 `output.weight` `N=101,024`) and `k_p64_glu_t`, **all 625/625 homogeneous & heterogeneous SwiGLU pairs** (`k_p64_glu_t` + `k_p64_glu_dynamic`), **25-type heterogeneous multi-mat fusion** (`k_p64_multi_hetero`, fusing mixed-quant `attn_q + k + v + gate` into one launch), `n_sb/4` WGP-aware split-K (`GGML_CUDA_QUANT_WMMA_TWG=14`), cached-header `BM=128, BN=256` prefill (`N < 512` routed to fast `k_p64_dequant_f16_t` + rocBLAS), and universal `k_p64_dequant_f16_t` fallback.
  - **Tier 2 (28-Quant Unrepacked Fallback):** Covers `IQ3_K`, `IQ5_K`, `IQ6_K` and non-planar shapes (`GGML_CUDA_QUANT_WMMA_PLANAR=0`).
  - **Accuracy verified on CT121 (`gfx1100`):** 161/161 unit tests PASS (`25/25` Planar64 types × 6 modes = 150/150, plus 8 heterogeneous multi-mat and 3 dynamic GLU tests, `cos > 0.99998`, 0 failures) + end-to-end 30B `IQ3_S` greedy parity verified.
- **Autopilot (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Auto-enables `LLAMA_DFLASH_TREE=1` (`alpha=0.7, minp=0.0`), `GGML_CUDA_Q4K_PLANAR=1` (on `Q4_K`-majority `muse-glimmer`), and `GGML_CUDA_QUANT_WMMA=1` (on RDNA3/4 `muse-glimmer`, skipping tensors already repacked by `q4k-planar`) under `VALINOR_NEXTGEN_PERF=1`; every feature independently overrideable (`=0`). `test-valinor-autopilot` passes all checks.
- **Verified BetterBench `--quick` & Concurrency on CT121 (1× and 2× RX 7900 XT, ROCm 10.2, Pure Autopilot):**
  - **`Muse-Glimmer-1.5-30B UD-Q4_K_XL`:** 1× GPU **`131.2 t/s`** (`+53.2%` vs Dec 21 `85.6 t/s`, `131k` ctx, `5.38 tok/upd`, `1,095–1,154 t/s` prefill); 2× TP **`174.8 t/s`** (`+43.8%` vs Dec 21 `121.6 t/s`, `270.0 t/s` Summary peak, `1,587–1,757 t/s` prefill); `-np 8` `S=8` concurrency **`365.3 t/s`** ovlp (`340.4` span, `GapP99 37.0 ms`, `99.3%` of `367.9 t/s` no-draft).
  - **`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S` (`12.51 GiB`, 13 mixed quant types):** 1× GPU **`129.5 t/s`** (`+65.0%` vs `78.5 t/s` pre-Planar64, **`37.9 ms/step`** vs `39.8 ms` on `UD-Q4_K_XL`, `360 ms` TTFT, full **`262k` ctx** on 20 GiB, `1,115–1,138 t/s` prefill); 2× TP **`166.3 t/s`** (`+36.4%` vs `121.9 t/s`, **`27.9 ms/step`** vs `28.5 ms` on `UD-Q4_K_XL`, `279 ms` TTFT, `1,637–1,730 t/s` prefill).

---

## 2026-12-22 — Bounded-RAM SSD Streaming (`WIN_ARENA`) & Free-RAM-Aware Autopilot Margin

- **Windows Bounded Direct-I/O Host Expert Arena (`ggml/src/ggml-cuda/moe-cache.cu`):**
  - Ported the Linux bounded `moe_expert_arena` to Windows (`GGML_CUDA_MOE_ARENA_MB=auto` default on both Linux and Windows) so RAM-limited hosts streaming 100+ GiB MoE models (e.g., `Agnes-3.0-Qwen` `101.8 GiB` on 32–64 GB RAM) never starve system RAM through unbounded `MapViewOfFile` page faults.
  - Resolves mapped GGUF backing files via `VirtualQuery` + `K32GetMappedFileNameW` (`\\?\GLOBALROOT...`) and reads 4096-aligned expert spans concurrently across 8 reader threads using `CreateFileW(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS)` + per-thread `OVERLAPPED` events — zero Windows page-cache or working-set bloat.
  - Allocates per-shape `VirtualAlloc(MEM_RESERVE)` spans committed in 1 GiB pieces with a live free-RAM & WDDM commit guard (`min(ullAvailPhys, ullAvailPageFile - upcoming_vram_bytes)`), registering pieces with `hipHostRegister` up to a safe WDDM GART ceiling (`48% RAM - 2 GiB`, overrideable via `GGML_CUDA_MOE_ARENA_PIN=0` / `GGML_CUDA_MOE_ARENA_PIN_MAX_MB`) and automatically routing any unregistered arena tail through the pinned staging/bounce buffer.
  - Hardened arena slot allocation on **both Linux and Windows** so `sum(n_of[k] * slot)` is strictly clamped `<= want` even when `want < sum(floor_of[k] * slot)` on very low free-RAM hosts or multi-shape models; fixed Windows `moe_cache_pin_experts` cap to respect `min(0.72 * TotalPhys - 1 GiB, live_avail - margin)`; added optional `GGML_CUDA_MOE_ARENA_SEED=0` opt-out.
- **Windows Working-Set Protection for Dense Weights & Disk-Backed PLE (`src/llama-mmap.{h,cpp}`, `src/llama-model-loader.cpp`, `src/llama-context.{h,cpp}`):**
  - `llama_model_loader::init_mappings` now excludes `_exps` and `_chexps` tensors from Windows `PrefetchVirtualMemory` whenever experts exceed currently free RAM less margin (or an explicit arena is requested), preventing 60+ GiB SSD prefetch storms at model load.
  - Added `llama_release_mapped_working_set()` (inward page-aligned `VirtualUnlock` on Windows) to move faulted `MapViewOfFile` pages out of the active process working set onto Windows's reclaimable Standby list (preserving warm soft-fault reuse without draining `ullAvailPhys`): called on copied GPU-offloaded dense tensors (`~5.0 GiB` on Agnes) after `load_all_data` and on disk-backed lazy tensors (`per_layer_token_embd`, `35.7 GiB` on Agnes) after prefill batches / every 256 decode tokens (`LLAMA_WIN_KEEP_WS=1` diagnostic opt-out).
- **Free-RAM-Aware Autopilot Margin Sizing (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Sized `GGML_CUDA_MOE_ARENA_MARGIN_MB` strictly from **currently free/available RAM** (Linux `MemAvailable`/cgroup v2; Windows `min(ullAvailPhys, ullAvailPageFile)`), now emitted and overrideable on **both Linux and Windows** (replacing `WIN_PAGING` with `WIN_ARENA` + `GGML_CUDA_MOE_ARENA_MB=auto` and printing `RAM avail: X.X/Y.Y GiB`).
  - Under SSD streaming (`PARTIAL_ARENA` / `WIN_ARENA`), raised the proportional free-RAM margin to `11%` Linux / `15%` Windows (`6144` / `7168 MiB` floor at `>= 48 GiB` free, `+2048 MiB` TP=2) and added a smooth active-pressure cushion when `> 25%` of total RAM is already occupied by running apps (capped at `20%` Linux / `25%` Windows of currently free RAM, and scaling `min_m` down to `avail / 3` on `< 8 GiB` free hosts so tight systems stay usable).
- **Verified Live on RX 9070 XT (16 GiB, 64 GB Windows ROCm 10.2) & Unit Tests:**
  - `test-valinor-autopilot`: all checks PASS (including 6 new free-RAM margin & `WIN_ARENA` scenarios).
  - **`avalon-agnes-iq4xs-packed.gguf` (`101.8 GiB`, zero-flag Autopilot, `ctx=131072`):** Previously starved Windows down to `host avail 317 MiB` after 2 short prompts; now loads dense in `3.8 s` (`4,975 MiB` dense WS released), commits & pins a `22.0 GiB` (`8,800`-slot) Direct-I/O host arena (`2.07 GB/s` seed), completes `52,861` Direct-I/O SSD reads (`0` failed, `0` refused, `fill avg 159 us` vs old `582 us`, `69.2 t/s` prefill / `14.6 t/s` decode) while keeping **`18.7 GiB` physical RAM free (`19,152 MiB`)** and **`5.0–6.1 GiB` commit headroom (`5,061–6,207 MiB`)** rock-flat across all prompts (`WS` drift only `78 MiB`).
  - **Tight RAM-limited cap (`GGML_CUDA_MOE_ARENA_MB=12288`):** `12.0 GiB` pinned arena, `60,941` Direct-I/O reads (`0` failed), `28.4 GiB` physical RAM free and flat (`WS` `14,384 → 14,563 MiB`), `59.7 t/s` prefill / `11.7 t/s` decode.
  - **Fits-in-RAM regression (`Cascade-3-30B-A3B-IQ4_NL_M` + `DFlash2`):** `WIN_PAGE_CACHE` preserved cleanly (`12.3 s` load, `2,257 MiB` dense WS released, `78.9 t/s` decode).

---

## 2026-12-22 — Elided-Rescue OOM/Leak Fixes & Safer Autopilot Reserve/Spare Defaults (#5)

- **Fix monotonic VRAM leak in eager elided-node rescues (`ggml/src/ggml-cuda/{common.cuh,ggml-cuda.cu}`):**
  - Previously, every eager (non-captured) graph—including prompt prefills—used `rescue_mem_eager` as a monotonic append-only pool that skipped too-small entries without freeing them and held every entry until context teardown, gradually draining VRAM over hours of long-running serving across varying prompt lengths.
  - Bounded `rescue_mem_eager` to small (`< 8 MiB`, `≤ 16` entries) plain `cudaMalloc` rescues with best-fit reuse so small eager decode/MTP steps retain zero sync overhead; large prompt rescues (`≥ 8 MiB`) and all transient borrows are now released/returned at end-of-graph in `ggml_cuda_elided_release` (after `ggml_cuda_moe_hosted_wait` + compute-stream sync).
- **Transient `moe-cache` borrow fallback & reusable `oom_spare` return (`ggml/src/ggml-cuda/{moe-cache.cuh,moe-cache.cu,ggml-cuda.cu}`):**
  - Added `ggml_cuda_moe_cache_borrow_transient` / `ggml_cuda_moe_cache_give_back_transient`: when an eager `ggml_cuda_elided_rescue` hits `cudaErrorMemoryAllocation`, it drains hosted MoE + syncs the compute stream and transiently borrows `need` bytes from the active `moe-cache` `band_slab` (working under both single-GPU and `LLAMA_TP=1`, unlike `ggml_moe_cache_trim`), returning 100% of the bytes and arming rewarm at end-of-graph instead of `SIGABRT`ing.
  - Added `ggml_cuda_oom_spare_return`: when an eager rescue falls back to `g_oom_spare`, the intact block is returned to `g_oom_spare` on release instead of calling `cudaFree` and permanently exhausting the spare.
  - Added diagnostic `GGML_CUDA_RESCUE_OOM_INJECT=1` and `GGML_CUDA_CONV_FORCE_RESCUE=N` test hooks to exercise the eager elided-rescue OOM fallback paths deterministically.
- **Safer Autopilot VRAM reserve & OOM spare defaults (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`, `docs/VALINOR-{AUTOPILOT,FLAGS-REFERENCE}.md`):**
  - Reordered `valinor_compute_plan` so `n_batch`/`n_ubatch` are resolved before `cache_reserve_mib`, `oom_spare_mib`, and `tp_expert_pct0` (accounting for additive `reserve + spare` in `slab0`/`slab1`).
  - Removed the aggressive `512 MiB` Linux `qwen38` reserve carve-out: Autopilot now defaults `GGML_CUDA_MOE_CACHE_RESERVE_MB` to **`1024 MiB`** for `qwen4exp` and any large-batch (`ub ≥ 16384`) MoE config (`768` for `ub ≤ 8192` NemoChonk/Cascade-3 and same-GPU TP, `1280` Win `<11 GiB`, `1536` Strix Halo) while keeping `-b/-ub 32768` prefill throughput on 20+ GiB cards.
  - Generalized `GGML_CUDA_OOM_SPARE_MB` across all MoE architectures on both 1× GPU and TP=2: **`512 MiB`** on `≥ 14 GiB`-free cards (`256 MiB` on `< 14 GiB` or same-GPU TP), parsed in overrides and surfaced as `spare=<N> MiB` in `[valinor-auto] plan:` / `--valinor-auto-dry-run`. Users pushing for bleeding-edge decode cache can override explicitly via `GGML_CUDA_MOE_CACHE_RESERVE_MB` / `GGML_CUDA_OOM_SPARE_MB`.
- **Fit-probe log severity (`src/llama-context.cpp`):**
  - Downgraded the benign `Gemma4Assistant`/`dflash`/`eagle3` `"requires ctx_other to be set (this warning is normal during memory fitting)"` exception log in `llama_init_from_model` from `LLAMA_LOG_ERROR` (`E`) to `LLAMA_LOG_WARN` (`W`).
- **Verified on RX 9070 XT (16 GiB Windows ROCm 10.2) & Unit Tests:**
  - `test-valinor-autopilot`: all suites PASS (`exit 0`).
  - Autopilot boot (`Cascade-3-30B-A3B-IQ4_NL_M` + `DFlash2`): resolved `reserve=768 MiB, spare=512 MiB`, held `512 MiB` OOM spare, zero `E`-level fit-probe logs, decoded at `90.8 t/s`.
  - Eager rescue leak / OOM recovery (`NemoChonk-Nano-UD-IQ2_XXS`, 100% RAM-resident):
    - **Zero VRAM leak:** 93 large (`>= 8 MiB`) rescues across 3 growing prompts (`23.3 → 46.3 → 92.3 MiB`, `~5.0 GiB` cumulative) kept steady-state free VRAM flat (`988 → 988 → 988 MiB`, 0 MiB leaked) with exact greedy parity.
    - **Transient `moe-cache` borrow:** 93/93 OOM-injected rescues borrowed transiently from `band_slab` (including concurrent `2 × 92 MiB` borrows per sub-graph in `0.03–0.69 ms`) and gave back 93/93 cleanly (`988 MiB` flat, exact greedy parity).
    - **Reusable `g_oom_spare`:** with `GGML_MOE_CACHE_BAND_MB=0`, 116/116 consecutive OOM-injected rescues across 4 prompts reused both the `64 MiB` (`58×`) and sole `384 MiB` (`58×`) spare blocks intact (`returned to the spare, 512 MiB available`), `988 MiB` flat, exact greedy parity.

---

## 2026-12-22 — Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_h_moe`) Full Support, Mamba-2 Kernels, TP=2 & Autopilot

- **Upstream Grouped-RMSNorm `q8_1_out` Corruption Fix (`ggml/src/ggml-cuda/{ggml-cuda.cu,quantize.cu,norm.cu}`):**
  - Fixed a latent bug where fused `RMS_NORM + MUL` marked `q8_1_out.valid = true` on 2D grouped weight tensors (`ssm_norm [512, 8]`), while `ggml_cuda_op_rms_norm_fused` skipped the Q8_1 fused kernel (`mul_nrows > 1`) without invalidating `q8_1_out`, causing downstream `MUL_MAT` (`ssm_out`) to read uninitialized garbage.
  - Also fixed `ggml_cuda_q8_1_produce_out` (`quantize.cu`) to match direct `RESHAPE` outputs (`n->src[1] == out || root(n->src[1]) == out`), unlocking direct `Q8_1` output from `k_mamba2_post_ssm_norm_f32`.
- **Full Quant Support & 4-Node Unclamped ReLU² MoE Fast Path (`ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/{topk-moe.cu,moe-cache.cu,moe-cache-nemochonk.{cuh,cu},mmvq.cu,moe-f16.{cuh,cu},ggml-cuda.cu}`):**
  - Added 128-expert `sigbias` fused router deferral (`topk-moe.cu`, `moe-cache.cu`) and dynamic 3-vs-6 `ungated_skip` matching for 4-node unclamped ReLU² MoE blocks (`up -> relu -> sqr -> down`) in decode, prefill, scratch skip, and graph elision (`ggml-cuda.cu`).
  - Expanded `mmv_ungated_q8` to all 26 GGML quant types and `mmv_ungated_up_down` to all 15 same-type quants + 14 mixed Xylolabs pairs (`IQ3_XXS`/`Q2_0`/`IQ4_NL`/`Q4_K`/`Q5_0`/`Q5_1`/`Q6_K`/`Q8_0`).
  - Added `T_Q4_0`, `T_Q4_1`, `T_Q5_0`, `T_Q5_1`, `T_Q8_0` decoders and `F_TAIL` guard (`E=2688, F=1856`) to RDNA3/RDNA4 FP16 WMMA `moe-f16` streaming prefill (`up to 84%` in-place resident prefill on 16 GiB RX 9070 XT).
- **RDNA3/RDNA4 Mamba-2 Kernel Optimizations (strictly gated with live `/dev/reconfigure` `GGML_DEV_ENV_BOOL` kill switches):**
  - `GGML_CUDA_SSM_SSD` (default `1`): Enabled Mamba-2 SSD chunked matmul prefill on AMD HIP (`ssm-scan.cu`) and replaced the fixed-size serial scan in `ssm_ssd_prepare_dt_kernel` with an unbounded slab-streaming parallel Wave32/Wave64 prefix scan supporting 16K–32K+ ubatches (`test-backend-ops -o SSM_SCAN` 15/15 PASS).
  - `GGML_CUDA_SSM_CONV_BIAS_FUSE` (default `1`): Fused optional per-channel `ssm_conv1d_b` bias + `SiLU` into `ssm_conv_cached_f32` / `ssm_conv_cached_long_f32` (`ssm-conv-body.cuh`, `ssm-conv.cu`, `ggml-cuda.cu`).
  - `GGML_CUDA_SSM_DT_FUSE` (default `1`): Fused strided `dt` `CONT` + `ssm_dt.bias` `ADD` directly into `SSM_SCAN` (+ optional state `CPY`).
  - `GGML_CUDA_MAMBA2_POST_FUSE` (default `1`): Added `k_mamba2_post_ssm_norm_f32` (`norm.{cuh,cu}`, `ggml-cuda.cu`) fusing `mul(x, ssm_d) -> add -> cont(z) -> swiglu_split -> grouped RMSNorm * ssm_norm` + direct `Q8_1` output quantization — reducing decode to 537 total launch units (9/Mamba-2 layer, 11/MoE layer).
- **Full Tensor Parallel (`LLAMA_TP=1`) for `nemotron_h_moe` (`src/llama-tp.cpp`, `src/models/{mamba-base,nemotron-h}.cpp`, `src/llama-model.cpp`, `src/llama-context.cpp`):**
  - Added head/group-partitioned Mamba-2 slicing (5-range `ssm_in`, 3-range `ssm_conv1d` weight/bias, `ssm_dt.bias`, `ssm_a`, `ssm_d`, `ssm_norm`, `ssm_out`), 6-layer NoPE GQA slicing, shared-expert slicing fused with routed MoE into 1 AllReduce per MoE layer (52 total AllReduces/token), and vocab-split `output.weight` with rank-1 `tp_rank1_vsplit` lm_head skip. Verified exact token-for-token parity via `LLAMA_TP=1 LLAMA_TP_SAME_GPU=1` across F32, FP16, SSD prefill, and 4-stream concurrent TP.
- **Native GPU DFlash2 for `N % 128 == 0` & Hybrid Mamba-2 SSD `K`-Tail Rollback (`ggml/src/ggml-cuda/{dflash2-strata.cuh,dflash2-kernels.cu,dflash2.cu,ssm-scan.cu}`, `common/speculative.cpp`):**
  - Relaxed native GPU DFlash2 hidden-dim guard from `N % 512 == 0` to `N % 128 == 0` (`N = 2688` for Cascade-3, keeping `fmask = 0` when `N % 512 != 0`) by zero-padding quantized row/column strides to `cols_pad = (cols + 511) & ~511` (`cudaMemcpy2D` / `hipMemcpy2D`) with zero overhead when `*_pad == N`. Supports [leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) natively on GPU (`545 MiB` VRAM with `Q4_0` weights + `Q4_0` 131k head, `1.43 ms`/round, multi-slot up to `S=8`).
  - Added hybrid Mamba-2 SSD prefix (`n_ssd = n_t - K`) + sequential `K`-token rollback tail in `ssm-scan.cu` so long prefills with speculative decoding (`K = 8`) stay on fast SSD matmul instead of falling back to sequential scan.
- **Valinor Autopilot & Unit Tests (`common/valinor-autopilot.cpp`, `tests/test-valinor-autopilot.cpp`):**
  - Added `nemotron_h_moe` support across Linux & Windows AMD GPUs (`262K` default ctx on 16+ GiB cards thanks to compact `~362 MiB` KV+SSM, `--kv-host-sparse` kept off, `-b/-ub 8192` on `≥ 12 GiB` GPUs — empirically **+14.8% faster 16k prefill** `7,213 → 8,278 t/s` than `16384` while cutting boot by `4.9 s` and halving scratch VRAM — `GGML_TP_DECODE_P2P=1` & `GGML_TP_PREFILL_P2P=1` on Linux 2× TP, auto `--kv-unified` + `--decode-deadline-ms 200` for `--parallel > 1`).
  - Added Cascade-3 + DFlash2 Autopilot defaults: `--spec-draft-n-max 7`, `LLAMA_DFLASH_NT=1`, `LLAMA_DFLASH_HEAD_Q4=1`, `LLAMA_DFLASH_WEIGHT_Q4=1`, calibrated `LLAMA_DFLASH_G` (`5.2..6.6` 2× TP / `7.0..11.2` 1× GPU), plus 6 new Autopilot unit test suites (100% PASS on both Linux ROCm and Windows HIP).
- **Verified on CT121 (1× & 2× RX 7900 XT, 20 / 40 GiB, Linux ROCm 10.2, zero-flag Autopilot, 262K ctx):**
  - **`IQ4_NL_M` (`18.9 GB`) + Native GPU DFlash2 (`545 MiB`):** 1× GPU **`231.1 t/s`** weighted (`3.11 tok/upd`, `265.1` peak File Edit, `77 ms` TTFT, `100.0%` hit, PP `5,214 / 5,334 / 5,447 / 4,995 t/s`; `+10.8%` vs Qwen4-35B 1×); 2× TP **`284.3 t/s`** weighted (`+23%` vs 1×, `3.21 tok/upd`, **`338.4`** peak Math / `327.1` Reasoning, **`67 ms` TTFT**, `100.0%` ALL-RESIDENT, PP `6,247 / 6,529 / 6,839 / 6,377 t/s`).
  - **`Q8_0` (`33.5 GB`, full 8-bit) + Native GPU DFlash2 (`545 MiB`):** 1× GPU **`107.2 t/s`** (`84.7%` hit, `792 ms` TTFT, PP `1,364 / 3,139 / 3,292 / 3,597 t/s`) → 2× TP **`218.1 t/s`** (**`+103% / 2.03×` superlinear TP scaling**, `99.9%` resident / `0` evictions, `262.4` peak Math, `75 ms` TTFT, PP `6,086 / 6,506 / 6,777 / 6,273 t/s`).
  - **`IQ4_NL_M` No-Draft Baselines & Live A-B-A:** 1× **`145.1 t/s`** / 2× TP **`193.1 t/s`** (`+33%`); live `/dev/reconfigure` Mamba-2 opts OFF→ON lifted greedy decode `178.00 → 194.49 t/s` (+9.3%) and 19.8k prefill `5,999.7 → 6,815.3 t/s` (+13.6%) with 100% bit-exact parity.
  - **2× TP Multi-Stream Concurrency (`--parallel 8`, `T=0.7`):** With multi-slot DFlash2 `S=1: 228.8 → S=8:` **`682.9 t/s`** ovlp / **`684.7 t/s`** span (`2.99×`, `20.2 ms` Gap p99, `ctx=0`; `551.7 t/s` ovlp at `ctx=4096`); no-draft `S=1: 190.2 → S=8:` **`698.1 t/s`** span / `696.5 t/s` ovlp (`3.66×`, `21.1 ms` Gap p99, `ctx=0`; `585.0 t/s` ovlp at `ctx=4096`).
- **Verified on RX 9070 XT (16 GiB Windows ROCm 10.2, zero-flag Autopilot, 262K ctx):**
  - **With Native GPU DFlash2 (`545 MiB` Q4_0 weights + head, `11.4–11.8 ms` PCIe 5.0 `--spec-prefill-evict 16384` restore):**
    - `Q3_M` (`17.0 GB`): BetterBench `--quick` **`181.0 t/s`** weighted decode (`+55.8%` vs no-draft, `+23.6%` vs Qwen4-35B on 9070 XT; **`240.3 t/s`** peak JSON, `200.6` Math, `22.0 ms` p99, `96.0%` hit), prefill **`3,274 / 5,045 / 5,695 / 5,777 t/s`** (`2k/8k/16k/32k`).
    - `IQ4_NL_M` (`18.9 GB`): BetterBench `--quick` **`148.6 t/s`** weighted (`176.8` peak Math, `30.3 ms` p99, `93.0%` hit), prefill **`2,823 / 5,249 / 5,447 / 5,688 t/s`**; multi-slot DFlash2 concurrency `S=1→8` **`97.6 → 143.7 → 176.4 → 244.7 t/s`** (`2.49×`).
    - `Q4_K_M` (`22.8 GB`): BetterBench `--quick` **`114.6 t/s`** weighted (`140.3` peak File Edit, `85.1%` hit), prefill **`2,035 / 4,334 / 4,405 / 4,813 t/s`**.
  - **Without drafter:** `IQ4_NL_M` **`125.3 t/s`** weighted (`13.2 ms` p99, `95.4%` hit, PP `4,057 / 6,814 / 6,887 / 6,643 t/s`; concurrency `S=1→8` **`123.6 → 367.0 t/s`**, `2.97×`); `Q3_M` **`116.2 t/s`** weighted (`12.0 ms` p99, `144 ms` TTFT, `97.9%` hit, PP **`5,160 / 7,486 / 7,475 / 7,192 t/s`**); zero regression verified on `Qwen4-35B-A3B-UD-Q4_K_XL` + DFlash2 (`154.42 t/s`, 100% needle recall).

---

## 2026-12-22 — DFlash2 Lossless Speculative Rejection Sampling, `set_state` Reset Fix, & NemoChonk `CONF=0.20`

- **DFlash2 Lossless Speculative Rejection Sampling (`ggml/src/ggml-cuda/{dflash2.cuh,dflash2-strata.cuh,dflash2-kernels.cu,dflash2.cu}`, `common/speculative.cpp`, `common/sampling.cpp`):**
  - Extended DFlash2's selector walk (`select_walk_kernel`, `select_kernel`, `draft_batch_micro`, and `ggml` `draft_ref`) to sample from temperature-scaled top-`K` softmax (`softmax(sc / (temp * LLAMA_DFLASH_TEMP_SCALE))`), condition subsequent block positions on the sampled predecessor token, and export `result_q` (`top_k = 16/32`) so `server-context.cpp` runs `common_sampler_sample_and_accept_n_rejection` instead of greedy exact-match whenever `temp > 0`.
  - HIP-graph-safe with zero extra VRAM: `temp`, `seed`, and `want_q` travel through `d_meta` / `d_batch_meta` and mapped pinned staging (`h_out_q_tok`/`h_out_q_prob`), keeping `T=0` greedy bitwise identical with zero graph invalidation.
  - Deterministic `C3.1` `copy_skip` and 4-gram suffix-lookup chained tokens emit lossless point-mass `{tok, 1.0}` entries in `result_q`; all `n_min` clears and hybrid multi-slot `min_len` truncations resize `result_q` in lockstep. Added EOG early-break guard to `common_sampler_sample_and_accept_n_rejection` matching `common_sampler_sample_and_accept_n`.
  - **Runtime env overrides (live-reloadable via `/dev/reconfigure`):** `LLAMA_DFLASH_REJECT=0` disables rejection sampling (default `1`); `LLAMA_DFLASH_TEMP_SCALE=<float>` scales draft softmax temperature (default `0.7`, compensating for DFlash2's softer selector logits vs 95B target logits while remaining 100% mathematically lossless).
- **Dormant `set_state(seq_id, {})` Reset Fix (`common/speculative.cpp`):**
  - When `set_state(seq_id, data)` receives an empty snapshot (e.g., KV checkpoint restored without companion DFlash2 ring state), bumps the slot's GPU ring epoch (`nat_reset_slot`) and clears `ring_hi`, pending taps, and `ring_stale` so stale K/V entries from an earlier request cannot match in attention.
- **Autopilot (`common/valinor-autopilot.cpp`, `tests/test-valinor-autopilot.cpp`, `docs/VALINOR-{AUTOPILOT,FLAGS-REFERENCE}.md`):**
  - Restored NemoChonk DFlash2/DSpine default `LLAMA_DFLASH_CONF` from `0.15` to `0.20` under `VALINOR_NEXTGEN_PERF=1`. Override anytime via `LLAMA_DFLASH_CONF=<val>`.
  - Changed high-VRAM dual-GPU TP (`2× 20+ GiB`, `min_free ≥ 18 GiB/card`) `--kv-host-sparse` default to **off (VRAM KV)** through `512K` context (and `1M` NemoChonk / `1M` Qwen4-35B on `2× 24 GiB`), auto-enabling only when sparse KV would exceed `≥ 3.5 GiB` AND `≥ 22%` of post-dense VRAM per GPU (e.g. `1M` Qwen4/Qwen3.8 on `2× 7900 XT`). Single-GPU and `≤ 16 GiB/card` setups retain the existing protection threshold. Override anytime via `--kv-host-sparse` / `--no-kv-host-sparse`.
- **Verified live A-B-A on CT 121 (`NemoChonk-Nano-95B MXFP4_MOE` + `DFlash2-Q4_0_Q8cb`, 2× RX 7900 XT TP=2, `--parallel 2`, `T=0.8`):**
  - `LLAMA_DFLASH_CONF` `0.15 → 0.20`: `128.3 → 134.7–134.8 t/s` (`+5.0%`) at `512k` (`kv_host_sparse=on`), `144.0 → 153.3 t/s` (`+6.5%`) at `262k`.
  - Rebuilt frequency-ranked `nemochonk-en65k.bin` (51.2M English/code/on-policy tokens, `22,603` IDs `>111,029`, zero extra VRAM): held-out ASCII OOV **`4.19% → 0.39%` (10.7× drop)**, total OOV **`5.00% → 0.92%`**, `+5.6 to +19 t/s` on technical/systems prompts.
  - Lossless rejection sampling (`LLAMA_DFLASH_REJECT=1, TEMP_SCALE=0.7, CONF=0.20`): **`130.6 → 134.5 t/s`** (`+3.0%`, `acc 45.7% → 47.8%`, `a/st 1.02 → 1.09`) on `512k kv_host_sparse=on` (and `136.4 t/s` at `CONF=0.15, TS=0.6`), `152.7 → 154.4 t/s` (`acc 47.3% → 48.2%`) on `512k --no-kv-host-sparse`, and clean concurrent `s=2` batched execution.
  - Measured `512k --no-kv-host-sparse` (full VRAM KV): **`151.8–154.4 t/s`** (`ms/st 13.38–13.58 ms`, **`+17–18%`** vs `kv_host_sparse=on` at `130.6 t/s`, `ROCm0 kv=2309 MiB`, `4,844` experts / `97.7%` MoE cache hit rate).

---

## 2026-12-22 — Multi-Stream Concurrency Architecture & Dense/MoE Scaling (Phases 0–4)

- **Phase 0 — Graph Cache, `vtopk`, & Batch-Shape Scaling (`src/llama-context.{h,cpp}`, `ggml/src/ggml-cuda/{common.cuh,ggml-cuda.cu,tp-vtopk.cu}`, `common/sampling.cpp`):**
  - Expanded HIP Graph capture & small-graph envelope for multi-stream batches: `LLAMA_GRAPH_SMALL_MAX_TOKENS` `16 → 64`, `GGML_CUDA_GRAPHS_MAX` `64 → 128`, `LLAMA_GRAPH_SMALL_MAX_SHAPES` `64`, `GGML_CUDA_VTOPK_MAX_ROWS` `16 → 64`, and upgraded `seq_id_unq` shape fingerprinting to a 64-bit hash to prevent multi-slot collisions.
  - Enabled single-GPU `vtopk` (eliminating 202k–248k-float D2H logit copies on single-GPU multi-slot sampling), lazy `vtopk.row_map` allocation, and `is_synced` fast-path skip for unchanged `vtopk` buffers.
- **Phase 1 — Multi-Slot Native GPU DFlash2 / DSpine & Adaptive Concurrency Cap (`ggml/src/ggml-cuda/dflash2.{cuh,cu}`, `common/speculative.cpp`, `common/valinor-autopilot.cpp`):**
  - Extended native RDNA3/RDNA4 GPU DFlash2 and DSpine drafters from 1 slot to up to **32 concurrent slots** with per-slot FP16 KV rings, per-slot host-mirror anchor rings (`slot_state_t::ring_stale` lazy resync), and batched multi-slot draft execution — keeping `LLAMA_TP_VOCAB_SPLIT=1` active up to `--parallel 32`.
  - Added adaptive concurrency draft-length curve `LLAMA_SPEC_CONC_NMAX` (default `(3,3,0,0)` on dense `muse-glimmer` across `S=2, 3–4, 5–6, 7+`, auto-bypassing draft cleanly at `S ≥ 5` with zero per-step overhead so `S=8` matches the raw dense ceiling).
- **Phase 2 — Inline `Q8_0`/`Q4_0` Dense FlashAttention, Mask Tile-Skip, Coarse KV Padding, & Dense TP Scaling (`ggml/src/ggml-cuda/{fattn-mma-f16.cuh,fattn.cu,mmvq.cu,tp-add-peer.{cuh,cu}}`, `src/llama-kv-cache.cpp`, `src/models/{muse-glimmer,nemochonk,qwen4exp}.cpp`, `common/valinor-autopilot.cpp`):**
  - Added native inline `Q8_0`/`Q4_0` and `Q8_0`/`Q8_0` KV dequantization directly inside the RDNA3/RDNA4 WMMA FlashAttention kernel (`LLAMA_FA_INLINE_KV`, default `1`), eliminating fallback to slow scalar FA paths on quantized KV (`4059/4059` `FLASH_ATTN_EXT` backend ops verified).
  - Added `-inf` attention mask tile-skip in `fattn-mma-f16.cuh`, coarse `n_kv` padding (`LLAMA_KV_PAD`) for dense `muse-glimmer` to prevent HIP Graph thrashing across concurrent streams, and configurable `GGML_CUDA_MMVQ_MAX_BATCH` (kept default `8` after live RDNA3 A-B-A testing).
  - Raised TP=2 P2P decode ring capacity `32 → 64` tokens (`tp-add-peer.cu`) and set `GGML_TP_SDMA_MIN_TOK=64` in Autopilot for dense `muse-glimmer` (closing the `65..1024`-token host-bounce dead zone).
- **Phase 3 — Hybrid/MoE Multi-Sequence Correctness & Fusion Scaling (`src/llama-memory-hybrid-idx.cpp`, `src/llama-memory-recurrent.{h,cpp}`, `src/llama-graph.{h,cpp}`, `src/models/qwen4exp.cpp`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cuda/{qsa-decode.cu,gdn-body.cuh,gated_delta_net.cu,qwen4-hc.cu,tp-add-peer.cu,mmvq.cuh,moe-cache.cu,ggml-cuda.cu}`, `tests/test-backend-ops.cpp`):**
  - Fixed multi-sequence `kpool_fixed` / `qsa_decode` visibility (`qsa_dec_pool_vis` for `meta[0] == -2`, identity check for `meta[0] == -1`, `ggml_pos_seq_visible` in `qsa_dec_cell_direct`), resolving multi-slot hangs on `qwen4exp` (`Qwen4-35B` and `Agnes 125B`).
  - Extended recurrent Gated Delta Net speculative replay (`gdn_replay`) from single-seq to up to **32 concurrent sequences** with per-slot deferred stash slots (`ctl` expanded to `4 × n_seqs`), passing `test-pos-seq-concurrency` (7/7 architectures) and `test-backend-ops` (`112/112` `GATED_DELTA_NET`, `23/23` `QSA_DECODE`).
  - Raised MoE/HC/TP multi-token fusion caps (`QWEN4EXP_HOST_EMBD_MAX_TOKENS 8→32`, `QWEN4_HC_MAX_TOKENS 8→16` with 32 KiB smem guard, TP Pass 3C/3D `≤ 32`, `MOE_GROUP_MAX_ROWS` & `MOE_GPU_FAST_MAX_ROWS 128→256`, `moe_small_pass_max 16→64`, `MOE_SHEXP_ROWS 32`, proportional `partial_hit_eff`).
- **Phase 4 — Preemptive Decode-Deadline Scheduler, Non-Destructive Prompt Cache, & Live Prefix Forking (`common/{common.h,arg.cpp,valinor-autopilot.{h,cpp}}`, `tools/server/{server-task.cpp,server-context.cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Added `--decode-deadline-ms N` (`LLAMA_ARG_DECODE_DEADLINE_MS` / `LLAMA_DECODE_DEADLINE_MS`, C++ default `0`, Autopilot auto-enables `200` ms ONLY when `--parallel > 1`): interleaves fixed-shape pure decode bursts (`2–4` steps / `~80 ms`) with shortest-remaining-first bounded prefill turns sized dynamically from a live prefill-rate EMA, preventing long prompts from stalling active decoders or short requests while preserving zero-overhead behavior on `--parallel 1`.
  - Made `server_prompt_cache::load()` non-destructive (LRU-promoted shared read instead of pop-on-hit) and added live cross-slot prefix forking (zero-copy `copy_prompt_to` on pure-KV models with cold shared-prefix leader coalescing, unshared state clone from idle siblings on hybrid/recurrent models).
  - Polled `mtmd_gpu_poll_ttl(mctx)` on every `pre_decode()` tick and auto-set `--mmproj-gpu-ttl 10` on multi-slot dense `muse-glimmer` with `--mmproj-lazy-gpu`.
- **Phase 5 — Benchmark Harness & Verified CT121 Results (`scripts/bench-concurrency.py`, 2× RX 7900 XT TP=2, Linux ROCm 10.2, 120 GiB RAM):**
  - **Muse-Glimmer-1.5-30B `UD-Q4_K_XL` (`--parallel 8`, DFlash2):**
    - `ctx=0`: `S=1: 24.8 → 113.5–134.8 t/s`, `S=2: 30.7 → 158.5 t/s` ovlp, `S=4: 34.4 → 195.7 t/s` ovlp (**5.7×**), `S=8: 84.4 → 298.2 t/s` span / **`313.3 t/s`** ovlp (**3.7×**, **100.2%** of no-draft `312.7 t/s`, `GapP99 42.7 ms`).
    - `mixed` (2 decoders + 17.4k prompt + 256-tok short burst): `decoder_gap_p99` **`2,464 → 245 ms` (−90%)**, `short_ttft` **`8,658 → 666 ms` (13.0× faster)**, `decoder_tg_med` **`11.2 → 28.7–41.1 t/s` (2.6–3.7×)**.
    - `shared-prefix` (`S=4`, 6,544-tok system prompt): **1/4 → 4/4 cache hits**, TTFT **`5.6–13.5 s → 0.88–1.07 s` (12–15× faster)**.
  - **Hybrid/MoE multi-slot scaling (`--parallel 4` + DFlash2, `ctx=0` / `ctx=4096`):**
    - `Qwen4-35B IQ4K`: `S=1: 144.3 / 161.0` → **`S=4: 303.4 / 324.8 t/s`** ovlp (`2.10× / 2.02×`, previously hung at `S=2`).
    - `NemoChonk MXFP4_MOE`: `S=1: 86.1 / 99.7` → **`S=4: 262.3 / 184.2 t/s`** ovlp (`3.05× / 1.85×`).
    - `Agnes 125B IQ4_XS`: `S=1: 85.6 / 116.5` → **`S=4: 191.4 / 193.8 t/s`** (`2.22× / 1.66×`, 0 errors).
  - **Zero-regression single-stream BetterBench `--quick` sweep (4/4 model families, zero-flag Autopilot, 2× TP):**
    - `Muse-Glimmer UD-Q4_K_XL`: **`125.0 t/s`** vs `121.6` (**+2.8%**), p99 `45.7 ms`, prefill `1,359 / 1,417 / 1,436 / 1,442 t/s`.
    - `Qwen4-35B IQ4K`: **`286.7 t/s`** vs `282.4–284.5` (**+0.8–1.5%**), p99 `14.5 ms`, `100.0%` hit, prefill `4,965 / 6,024 / 6,628 / 6,933 t/s`.
    - `NemoChonk MXFP4_MOE`: **`185.3 t/s`** vs `183.9–185.3` (**+0.0–0.8%**), p99 `16.5 ms`, prefill `2,644 / 3,574 / 4,311 / 4,461 t/s` (**+9.9%** @ 32k).
    - `Agnes 125B IQ4_XS`: **`153.1 t/s`** vs `147.4–152.1` (**+0.7–3.9%**), p99 `40.8 ms`, `92.1%` hit, prefill `861 / 2,044 / 2,986 / 3,842 t/s`.

---

## 2026-12-22 — Dynamic Prefill VRAM Reclamation (Phases 1, 2A, 2B & 3) + Autopilot Integration

- **Shared transient `moe-cache` VRAM borrower (`ggml/src/ggml-backend-moe-cache.h`, `ggml/src/ggml-cuda/moe-cache.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`):**
  - Added `borrow_transient` / `give_back_transient` and `ggml_backend_cuda_transient_buffer_alloc` so short-lived VRAM borrowers (native DFlash2/DSpine weights during tiling/decode and vision `--mmproj` weights during image encoding) cleanly borrow from the top edge of the `moe-cache` slab without sticky `borrower_want` holdbacks or slab fragmentation.
- **Phase 1 — Live `n_kv` bucket `ubatch_fit` (`--ubatch-fit-nkv` / `--no-ubatch-fit-nkv`, env `LLAMA_ARG_UBATCH_FIT_NKV` / `LLAMA_UBATCH_FIT_BY_NKV`, C++ default `off`):**
  - Added live occupied KV length tracking (`llama_memory_i::n_kv_max_used()`) and per-bucket `ub_lines` caching across `{ 16384, 32768, 65536, 131072, 262144, 491520, 524288, 1048576 }` in `src/llama-context.cpp` (`include/llama.h`, `src/llama-memory*.{h,cpp}`, `src/llama-kv-cache.{h,cpp}`).
  - Explicitly includes the `491,520` (`480 Ki`) bucket matching Qwen4's compact `qsa_tiles` bitmap cap (`src/models/qwen4exp.cpp`), preventing a `1M`-context server from shrinking `n_ubatch` down to `1,792–2,048` on prompts under `491K` tokens while stepping down smoothly across `491K → 524K → 1M` with zero OOM.
- **Phase 2A — Skip target layer-input taps on non-tail prompt chunks (`--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps`, env `LLAMA_ARG_SPEC_SKIP_PREFILL_TAPS` / `LLAMA_DFLASH_SKIP_TAPS`, C++ default `off`):**
  - Skips emitting/extracting target `layer_inp` taps on single-slot prompt chunks outside the drafter's tail window (`2048` tokens), saving `~49 MiB` of fixed compute buffer (`225 → 176 MiB`) and keying `ub_lines` by `(bucket, skip_taps)` (`src/models/{qwen4exp,nemochonk,deepseek4,mimo2,nemotron-h}.cpp`, `src/llama-context.cpp`, `tools/server/server-context.cpp`).
- **Phase 2B — Zero-leak dynamic native DFlash2/DSpine prefill VRAM eviction (`--spec-prefill-evict N`, env `LLAMA_ARG_SPEC_PREFILL_EVICT` / `LLAMA_DFLASH_PREFILL_EVICT_TOKENS=N`, C++ default `0`):**
  - Defers native DFlash2/DSpine creation until after `moe-cache` reserves VRAM, tiles weights/heads inside transient `moe-cache` borrows, shadows `[blob | dhead]` (`545.9 MiB` on Qwen4 DFlash2) in pinned host RAM, and skips static `cudaMalloc` weight/ring allocations — eliminating WDDM/PAL allocator high-water retention and reclaiming **`+770 MiB`** of true `moe-cache` capacity (`ggml/src/ggml-cuda/dflash2.{cuh,cu}`, `common/speculative.{h,cpp}`, `tools/server/server-context.cpp`, `src/llama-ext.h` `llama_release_borrowed_compute`).
  - Serializes empty `Df2RingStateHdr` mid-prompt checkpoints while evicted so checkpoints never wake VRAM prematurely; restores the full `556.0 MiB` slab right before the 2048-token tail window in **`11.2–15.8 ms`**.
- **Phase 3 — RAM-resident lazy-GPU `--mmproj` (`--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu`, `--mmproj-gpu-ttl SEC`, env `LLAMA_ARG_MMPROJ_LAZY_GPU` / `LLAMA_MMPROJ_LAZY_GPU`, `LLAMA_ARG_MMPROJ_GPU_TTL` / `LLAMA_MMPROJ_GPU_TTL`, C++ default `off` / `0`):**
  - Loads multimodal projector weights into pinned host RAM (`0 MiB` idle VRAM, skipping startup vision warmup), stages weights via bulk H2D copy into a transient `moe-cache` borrow on image/audio encoding (`861.0 MiB` in **`18.1–21.4 ms`** on RX 9070 XT), and releases VRAM immediately after encoding (or after `TTL` seconds) (`tools/mtmd/{clip,mtmd}.{h,cpp}`, `tools/server/server-context.cpp`).
- **Valinor Autopilot policy & unit tests (`common/valinor-autopilot.{h,cpp}`, `tests/test-valinor-autopilot.cpp`):**
  - Keeps all C++ defaults `off`/`0` and every feature independently overrideable via CLI flag or env var.
  - Auto-enables `--ubatch-fit-nkv` on MoE models (`qwen4exp`, `nemochonk`); auto-enables `--mmproj-lazy-gpu` on discrete-GPU MoE models when host RAM comfortably fits `experts + mmproj + margin + 2 GiB` (deducting `mmproj` from host RAM before sizing `--kv-host-sparse` / `--cache-ram`); auto-enables `--spec-prefill-evict 16384` on single-slot native DFlash2/DSpine discrete-GPU MoE hosts with `< 22 GiB` free VRAM (or `< 32 GiB` at `≥ 512K` ctx) when `!PARTIAL_ARENA` and `headroom ≥ draft_shadow + 2 GiB`; auto-enables `--spec-skip-prefill-taps` on single-slot native DFlash2/DSpine when eviction is on or `ctx ≥ 65536`. Stays off on Strix Halo unified APUs, dense `muse-glimmer`, tight-RAM `PARTIAL_ARENA` hosts (Phases 2B/3), and `--parallel > 1` (Phases 2A/2B).
- **Verified on RX 9070 XT (16 GiB Windows ROCm 10.2, 64 GB RAM, `Qwen4-35B-UD-Q4_K_XL` + DFlash2 `Q8_0` + `mmproj-BF16`):**
  - `test-valinor-autopilot`: all checks passed (including 5 new dynamic prefill VRAM policy & override test suites) and live `--valinor-auto-dry-run` verified across default/512K/1M/opt-out.
  - **Phase 1 (1M ctx):** 34K prefill **`651.4 → 2,213.3 t/s` (3.40×)** without draft and **`668.2 → 2,135.0 t/s` (3.20×)** with DFlash2; 137K prefill **`1,279.5 → 3,657.7 t/s` (2.86×)** without draft and **`1,102.4 → 3,440.0 t/s` (3.12×)** with DFlash2 (`ubatch 1792 → 8320`).
  - **Phase 2B zero-leak (1M ctx + DFlash2):** Reclaimed **`+770 MiB`** `moe-cache` (`8,568 → 9,338 MiB`, `can lend 7,224 → 7,955 MiB`), pushing 137K prefill to **`5,693.9 t/s` (`24.16 s`, 5.16× vs original `1,102.4 t/s` baseline)**; back-to-back A-B-A confirmed **`3,365.8 → 5,086.9 (+51.1%) → 3,307.9 t/s`** with `11.5–15.8 ms` restore and 100% needle recall.
  - **Phase 3 (512K ctx + DFlash2 + `mmproj-BF16`):** Reclaimed **`+1,252 MiB`** `moe-cache` (`8,663 → 9,915 MiB`; **`+2,023 MiB`** combined with Phase 2B to `10,686 MiB`), cut startup **`10.2 → 7.7 s` (-25%)**, boosted warm text decode **`99.36 → 105.13–106.70 t/s` (+5.8%–7.4%)**, staged `861 MiB` in `18.1–21.4 ms` (`+0.05–0.10 s` per vision request), 100% vision & needle accuracy.
  - **544K full-stack multi-turn stress test (1M ctx + DFlash2 + Vision + all 4 phases on 1× 16 GiB GPU):** Turn 1 (`0→260K`) `2,697.9 t/s`, Turn 2 (`260K→476K`) **`3,066.7 t/s`** (held `ubatch 8320` via `491,520` bucket, `69.23 t/s` decode, `87.5%` draft accept), Turn 3 (`476K→544K`) stepped smoothly `8320 → 5376 → 2048` (`1,406.8 t/s`, **`62.70 t/s` decode at 544K**, 100% needle recall from position 0, 0 OOM).
  - **Verified on RX 9070 XT (`NemoChonk-Nano-IQ3_XXS` + DFlash2 `Q8_0` `953 MiB` + Pixtral `mmproj-Q8_0` `1,742.5 MiB`, zero-flag Autopilot):**
    - Reclaimed **`+3,887 MiB`** of `moe-cache` VRAM (`7,413 → 11,300 MiB` at 262K; `7,502 → 11,389 MiB` at 512K, **`+1,692` more cached experts**, lifting expert hit rate `68.8% → 78.5%` at 262K and `71.8% → 84.2%` at 512K) and cut startup **`25.4 → 14.3 s` (-44%)**.
    - **262K daily-driver stack:** 34K post-vision `1,110.6 pp / 56.84 tg →` **`1,248.4 pp (+12.4%) / 87.81 tg (+54.5%)`**; 68K prompt `964.6 pp / 47.59 tg →` **`1,209.5 pp (+25.4%) / 71.82 tg (+50.9%)`** (`-70 GiB` PCIe DMA); repeat Pixtral vision sped up `2.18 → 1.67 s` (`81.16 t/s` decode, 100% vision accuracy).
    - **512K full stack (all 5 features auto-ON):** 108K prompt `1,056.8 pp / 71.17 tg →` **`1,154.9 pp (+9.3%) / 80.35 tg (+12.9%)`** (`-101 GiB` PCIe DMA, **100% bit-exact greedy parity** across all 96 generated tokens). Verified **212K multi-turn park (`1,041.8 MiB`) → lazy Pixtral `1,742.5 MiB` vision (`139.1 ms` stage, `vision_ok=True`, `83.77 t/s`) → 212K `--cache-ram` restore (`293.5 ms`, `91.04 t/s` decode, dual-needle recall PASS)**; DFlash2 `1,123.1 MiB` slab restored in **`22.9–23.6 ms`**.
  - **Verified on CT121 (2× RX 7900 XT 20+20 GiB TP=2, Linux ROCm 10.2, 120 GiB RAM — zero-flag Autopilot + BetterBench `--quick`):**
    - **`NemoChonk-Nano-MXFP4` + DFlash2 (`Q4_0_Q8cb`) + Pixtral `mmproj-Q8_0` (`1,742.5 MiB`):** Reclaimed **`+2,674 MiB`** rank-0 `moe-cache` at `262K` (`13,717 → 16,391 MiB`) and **`+2,802 MiB`** at `512K` (`16,519 MiB`, `97.3%` hit). `262K`: 34K `4,069.7 pp / 79.23 tg →` **`4,176.6 pp / 89.96 tg (+13.5%)`**, 108K `3,039.6 pp / 100.97 tg →` **`3,066.5 pp / 106.34 tg (+5.3%)`**, Pixtral staged lazily in `139.9 ms` (`128.45 t/s`, `vision_ok=True`), DFlash2 `770.6 MiB` restored in `52.1 ms`. `512K`: `4,178.7 pp` (34K), `3,053.8 pp / 92.38 tg` (108K), parked `108K` (`1,089.5 MiB`) → lazy Pixtral vision (`140.1 ms`) → restored in `335.9 ms` (`82.23 t/s`). **BetterBench `--quick` (`262K`):** **`185.3 t/s`** weighted decode (vs `183.9 t/s` Dec 21, **`+0.8%`**), `17.0 ms` p99, **`99.2%`** hit (vs `99.1%`), prefill `2,635 / 3,539 / 4,175 / 4,061 / 3,712 t/s` (ahead of Dec 21 at 8k/16k/32k).
    - **`Agnes-3.0-IQ4_XS` (125B, `102 GiB`) + DFlash2 (`Q8_0-FR65k`):** Reclaimed **`+859 MiB`** rank-0 `moe-cache` at `262K` (`13,421 → 14,280 MiB`) and **`+1,282 MiB`** at `512K` (`14,703 MiB`, auto `ple=disk` + `--kv-host-sparse`, `75 s` faster load). `262K`: 34K `3,189.3 pp / 87.24 tg →` **`3,492.9 pp (+9.5%) / 91.92 tg (+5.4%)`**, 137K `4,400.4 pp`, DFlash2 `821.8 MiB` restored in `58.0 ms`. `512K`: `2,551.0 pp / 104.48 tg` at 137K, 100% needle pass. **BetterBench `--quick` (`262K`, `n_max=5`):** **`147.4 t/s`** weighted decode (within 5-pass `T=0.7` IQR of `152.1 t/s`; `chat +19.2%`, `file_edit +5.6%`), **`92.2%`** hit (up from `91.5%`), prefill **`855 / 2,071 / 2,978 / 3,824 / 3,860 t/s`** (ahead of Dec 21 at every depth `2k–32k`).
    - **`Qwen4-35B-IQ4K` + DFlash2 (`en-fr`):** `1M` ctx reclaimed **`+579 MiB`** rank-0 `moe-cache` (`13,593 → 14,172 MiB`, matching rank 1), `6,307.8 pp` (34K), `6,110.8 pp / 172.01 tg` (137K), `40.6 ms` DFlash2 restore, 100% needle pass. **BetterBench `--quick` (`262K`, `n_max=7`):** **`282.4 t/s`** weighted decode (vs `284.5 t/s` Dec 21, `-0.7%`; `code 308.8`, `math 401.4`, `prose 197.7`), `15.0 ms` p99, **`100.0%`** hit, prefill `4,883 / 5,907 / 6,570 / 6,988 / 6,973 t/s`.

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
