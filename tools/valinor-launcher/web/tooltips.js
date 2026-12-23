/* Explain-Like-I'm-5 (ELI5) tooltips for every Valinor Launcher setting */
window.VALINOR_TOOLTIPS = {
  profile: {
    title: "Configuration Profile",
    eli5: "A saved bookmark of your model files and tuning knobs so you can jump between setups in one click.",
    good: "Switching quickly between a coding model, a chat model, and a dual-GPU big model without re-entering flags."
  },
  model_path: {
    title: "Target Model (-m)",
    eli5: "The main AI brain (.gguf file) you want to run. Multi-part models automatically show up as a single entry pointing to part 1.",
    good: "Pick any auto-discovered local GGUF from the dropdown, or click Browse to choose one anywhere on disk."
  },
  draft_path: {
    title: "Drafter Model (-md)",
    eli5: "A tiny helper model that guesses the next several words super fast while the big model checks them all at once — same exact output quality, much higher speed.",
    good: "2x–3x faster decode on Qwen4, NemoChonk, or Qwen3.8 when paired with a matching DFlash2, DSpine, or MTP drafter."
  },
  vocab_path: {
    title: "Draft Vocabulary (--spec-draft-vocab)",
    eli5: "A cheat-sheet list of common words that shrinks the drafter's final layer so it runs faster and uses less VRAM.",
    good: "NemoChonk (nemochonk-en65k.bin) and Qwen4 DFlash2 (en-fr.bin). Usually auto-detected for you."
  },
  mmproj_path: {
    title: "Vision / Multimodal Projector (--mmproj)",
    eli5: "The 'eyes' plugin that translates images or audio into tokens the language model can understand.",
    good: "Vision models like Qwen3-VL, Qwen4-VL, Gemma 3/4, or Muse-Glimmer. Leave blank if you only need text."
  },
  autopilot: {
    title: "Valinor Autopilot",
    eli5: "Valinor's automatic co-pilot. It checks your AMD GPUs, free VRAM, RAM, and model header before launch and picks fast, crash-safe settings.",
    good: "Almost everyone! Leave ON unless you are manually benchmarking custom flags."
  },
  ple_ram: {
    title: "PLE Table in RAM (LLAMA_PLE_RAM)",
    eli5: "Some models (like Qwen3.8) carry a huge lookup dictionary of word combos. Keeping it in RAM makes replies faster; leaving it on SSD saves ~36 GiB of RAM.",
    good: "Auto (recommended). Force RAM on 128+ GiB machines; Force Disk on 32–64 GiB RAM boxes."
  },
  n_ctx: {
    title: "Context Window (-c)",
    eli5: "How much conversation, code, or documents the AI can 'remember' at once. Bigger memory uses more VRAM/RAM.",
    good: "65K–131K for 16–20 GiB GPUs; 262K–512K+ for coding agents or dual-GPU / Host Sparse KV setups."
  },
  cache_ram: {
    title: "Prompt Cache RAM (--cache-ram)",
    eli5: "Saves recent conversations in system RAM so when you switch chats and come back, the AI doesn't have to re-read the whole history from scratch.",
    good: "1024–4096 MiB on 32–64 GiB RAM machines; 8192–16384 MiB on 128+ GiB servers. Set 0 to save RAM."
  },
  kv_preset: {
    title: "KV Cache Precision (-ctk / -ctv)",
    eli5: "How tightly the AI compresses its short-term conversation memory. Smaller types fit much longer chats in VRAM with almost zero quality drop.",
    good: "q8_0 / q4_0 is Valinor's sweet spot for long context; q8_0 / q8_0 or f16 / f16 if you have tons of spare VRAM."
  },
  topology: {
    title: "GPU Topology (Single vs Dual-GPU TP=2)",
    eli5: "Decides whether to run on one graphics card or split every layer evenly across two AMD GPUs working together in lockstep.",
    good: "Auto picks 2-GPU Tensor Parallel when two free AMD GPUs are present, or Single GPU on 1-card desktops."
  },
  draft_nmax: {
    title: "Draft Length (n_max)",
    eli5: "How many words the tiny drafter tries to guess ahead on each step. Higher guesses more at once; 0 pauses drafting.",
    good: "Auto (6–7 for DFlash2/DSpine2, 2–4 for MTP). Lowering or setting 0 can be Hot-Reloaded live!",
    hot: true
  },
  host: {
    title: "Server Bind Host (--host)",
    eli5: "Which network address can talk to Valinor. 127.0.0.1 means only apps on this computer; 0.0.0.0 lets other devices on your home Wi-Fi/LAN connect.",
    good: "127.0.0.1 for personal desktop privacy; 0.0.0.0 for a homelab server."
  },
  port: {
    title: "Server Port (--port)",
    eli5: "The 'door number' apps like OpenWebUI, VS Code, or curl use to reach Valinor (default 18480 avoids conflicts with other AI tools).",
    good: "Keep 18480 unless another tool specifically expects 8080 or 11434."
  },
  reasoning: {
    title: "Thinking Mode (--reasoning)",
    eli5: "Lets the model 'think out loud' in a hidden scratchpad before answering. Turning it Off gives instant, shorter replies.",
    good: "On for hard math, coding, and debugging; Off for fast everyday chat. Hot-reloadable without restarting!",
    hot: true
  },
  reasoning_effort: {
    title: "Default Reasoning Level (--reasoning-effort)",
    eli5: "Controls how hard and long the model thinks before answering — like choosing between a quick glance (low) and deep focus (high).",
    good: "Low/Medium for fast interactive coding; High for complex architecture or tricky bugs. Hot-reloadable live!",
    hot: true
  },
  reasoning_budget: {
    title: "Thinking Token Budget (--reasoning-budget)",
    eli5: "Puts a hard cap on how many words the model can spend thinking before it must give its final answer (-1 means no limit).",
    good: "Set 2048–8192 if a model overthinks simple prompts; -1 for unrestricted reasoning. Hot-reloadable live!",
    hot: true
  },
  reasoning_preserve: {
    title: "Preserve Thinking History",
    eli5: "Keeps the model's earlier thought blocks inside multi-turn chats instead of throwing them away after each reply.",
    good: "On for complex multi-step coding agents; Off to save context tokens on long chats. Hot-reloadable live!",
    hot: true
  },
  n_batch: {
    title: "Logical Batch Size (-b)",
    eli5: "Maximum number of prompt tokens handed to the engine in one gulp when reading a long document or codebase.",
    good: "8192 is great on 16–24 GiB GPUs; lower to 2048–4096 on 8–12 GiB GPUs to save scratch VRAM."
  },
  n_ubatch: {
    title: "Physical Micro-Batch (-ub)",
    eli5: "How many prompt tokens the GPU crunches simultaneously in hardware. Bigger is faster for long prefill, smaller uses less peak VRAM.",
    good: "Match Batch (4096–8192) on RDNA3/4; lower to 1024–2048 if you hit out-of-memory during long prompts."
  },
  n_gpu_layers: {
    title: "GPU Layers (-ngl)",
    eli5: "How many layers of the neural network live on your graphics card instead of your CPU. 99 puts every eligible layer on the GPU.",
    good: "Keep 99 on Valinor (MoE expert offloading is handled automatically by Valinor's smart expert cache)."
  },
  extra_args: {
    title: "Extra CLI Arguments",
    eli5: "A power-user escape hatch to pass any extra llama-server flags directly (e.g., --metrics or --slots). For API keys, use the API Keys tab in Settings.",
    good: "Experimental Valinor flags or custom llama-server options not shown as dedicated controls."
  },
  api_keys_require: {
    title: "Require API Key Authentication",
    eli5: "Locks your Valinor API behind Bearer / X-Api-Key authentication so only people or apps with an active key can send requests.",
    good: "Essential whenever you bind to 0.0.0.0 on a LAN or share your server with friends, coding agents, or Home Assistant."
  },
  api_keys_name: {
    title: "Friendly Key Name",
    eli5: "A human-readable label (like 'Alice - Laptop' or 'Cursor IDE') stored alongside the key so you can tell whose key is whose and disable or revoke just one person's access later.",
    good: "Giving each friend, device, or app its own dedicated key instead of sharing one master password."
  },
  flash_attn: {
    title: "Flash Attention (-fa)",
    eli5: "A faster, memory-saving way to compute attention so long conversations stay quick and fit in VRAM.",
    good: "Leave ON — required for compressed KV caches (q8_0/q4_0) and Valinor's fast RDNA3/4 attention kernels."
  },
  parallel: {
    title: "Parallel Slots (-np)",
    eli5: "How many people or agent requests Valinor can answer at the exact same time. More slots split VRAM/KV memory.",
    good: "Auto/1 for single-user max speed; 2–4 for serving multiple coding agents or household users at once."
  },
  threads: {
    title: "CPU Threads (-t)",
    eli5: "How many CPU cores help out when reading model experts from system RAM.",
    good: "0 (Auto) picks physical performance cores automatically. Tune only if you want to leave cores free for gaming."
  },
  kv_host_sparse: {
    title: "Host-Mapped Sparse KV (--kv-host-sparse)",
    eli5: "Parks long-context memory for sparse attention layers in fast pinned system RAM so your GPU keeps more VRAM for hot MoE experts.",
    good: "16–20 GiB GPUs running huge 256K–1M contexts on MoE models (saves 2–8 GiB of VRAM!)."
  },
  ubatch_fit_nkv: {
    title: "Dynamic Prefill UBatch (--ubatch-fit-nkv)",
    eli5: "Sizes GPU scratch buffers based on how long your actual conversation is right now instead of reserving for a full 1M context.",
    good: "Up to 3x faster prompt reading on MoE models configured with large 256K–1M context limits."
  },
  spec_prefill_evict: {
    title: "Drafter Prefill Evict (--spec-prefill-evict)",
    eli5: "Temporarily moves the drafter out of VRAM into RAM while digesting a giant prompt, freeing extra VRAM, then snaps it back in milliseconds.",
    good: "16–20 GiB GPUs with DFlash2/DSpine drafters (Auto sets 16384 tokens when VRAM is tight)."
  },
  spec_skip_taps: {
    title: "Skip Prefill Taps (--spec-skip-prefill-taps)",
    eli5: "Skips recording drafter helper data during the early chunks of a massive prompt where it isn't needed yet.",
    good: "Saves ~50 MiB VRAM and speeds up long-context prefill when using DFlash2/DSpine drafters."
  },
  mmproj_lazy_gpu: {
    title: "Lazy Vision GPU (--mmproj-lazy-gpu)",
    eli5: "Keeps the vision projector parked in system RAM (0 MiB VRAM) until you actually send a picture, then loads it for a fraction of a second.",
    good: "16–24 GiB GPUs using vision MoE models — reclaims 0.8–1.7 GiB of VRAM for faster text generation."
  },
  moe_cache: {
    title: "MoE Expert Cache (--moe-cache)",
    eli5: "Automatically keeps the most frequently used 'expert' slices of a giant MoE model hot inside your GPU's fast VRAM.",
    good: "Auto (recommended) for all MoE models that are larger than your GPU's VRAM."
  },
  moe_tail_skip: {
    title: "MoE Tail Skip (--moe-tail-skip)",
    eli5: "Skips fetching the least-important cold experts from RAM if they barely affect the word being chosen, giving a nice speed boost.",
    good: "Auto (5 on 512-expert Qwen3.8, 0 on Qwen4). Set 0 for strict zero-approximation output."
  },
  cpu_moe: {
    title: "CPU-Backed MoE Experts (-cmoe)",
    eli5: "Stores giant MoE expert tables in system RAM while Valinor dynamically caches hot experts onto your GPU.",
    good: "Auto turns this on automatically for giant MoE models (like NemoChonk-95B) that don't fit purely in VRAM."
  },
  decode_deadline_ms: {
    title: "Decode Deadline ms (--decode-deadline-ms)",
    eli5: "When two people use the server at once, pauses a giant prompt upload every N milliseconds so the person currently streaming doesn't stutter.",
    good: "200 ms for multi-user servers (--parallel > 1); 0 for single-user max throughput. Hot-reloadable live!",
    hot: true
  },
  mlock: {
    title: "Memory Lock (--mlock)",
    eli5: "Tells the operating system 'never swap this model out to the hard drive/pagefile'.",
    good: "Servers with plenty of spare RAM to prevent sudden OS slowdowns. Leave OFF if RAM is tight."
  },
  no_mmap: {
    title: "Disable Memory Mapping (--no-mmap)",
    eli5: "Reads the whole model straight into memory up front instead of letting the OS stream pages lazily from disk.",
    good: "Troubleshooting slow Windows page-cache stalls; slightly slower initial startup."
  },
  env_disable_graphs: {
    title: "HIP Graphs (GGML_CUDA_DISABLE_GRAPHS)",
    eli5: "Records GPU commands once and replays them in a single shot to slash CPU overhead during token generation.",
    good: "Keep Auto/Enabled for top decode speed. Disable (1) only when debugging GPU hangs. Hot-reloadable live!",
    hot: true
  },
  env_disable_fusion: {
    title: "Kernel Fusion (GGML_CUDA_DISABLE_FUSION)",
    eli5: "Combines neighboring math steps into one GPU kernel so data stays in ultra-fast registers instead of round-tripping to VRAM.",
    good: "Keep Auto/Enabled for best speed. Toggle live for A/B debugging via Hot Reload!",
    hot: true
  },
  env_dense_f16: {
    title: "Dense FP16 WMMA (GGML_CUDA_DENSE_F16)",
    eli5: "Uses AMD RDNA3/4 dedicated matrix cores for fast dense prompt processing instead of slower integer paths.",
    good: "Auto/On gives a huge prefill speedup on RX 7000 and RX 9000 cards. Hot-reloadable live!",
    hot: true
  },
  env_wres_fuse: {
    title: "WRES Fusion (GGML_CUDA_WRES_FUSE)",
    eli5: "Fuses residual addition and normalization kernels on the GPU to save memory bandwidth.",
    good: "Keep Auto/On for speed; toggle live with Hot Reload for A/B testing.",
    hot: true
  },
  env_moe_shadow_patch: {
    title: "MoE Shadow Patch (GGML_CUDA_MOE_SHADOW_PATCH)",
    eli5: "Updates cached MoE expert pointers cleanly in-place so HIP graphs don't need full recapture on expert swaps.",
    good: "Auto/On for smooth MoE decode throughput. Hot-reloadable live!",
    hot: true
  },
  samp_temp: {
    title: "Temperature (--temp)",
    eli5: "Controls how creative or predictable the model is. 0 picks the single most likely word every time; higher numbers take more creative risks.",
    good: "0.0–0.3 for coding, math, and strict JSON; 0.6–0.8 for chat and reasoning; 1.0+ for creative writing. Hot-reloadable live!",
    hot: true
  },
  samp_top_p: {
    title: "Top-P / Nucleus Sampling (--top-p)",
    eli5: "Only picks from the smallest bucket of top words whose combined odds add up to P (e.g. 0.95 ignores the weirdest 5% tail).",
    good: "0.90–0.95 for balanced replies; 1.0 to disable when relying mainly on Min-P. Hot-reloadable live!",
    hot: true
  },
  samp_top_k: {
    title: "Top-K (--top-k)",
    eli5: "Limits every choice to only the K most likely next words (e.g. 40). Set 0 to disable.",
    good: "20–40 to prevent stray nonsensical tokens; 0 when using Min-P alone. Hot-reloadable live!",
    hot: true
  },
  samp_min_p: {
    title: "Min-P (--min-p)",
    eli5: "Drops any candidate word whose probability is less than P times the top choice — smartly narrows choices when the model is confident and widens them when brainstorming.",
    good: "0.02–0.10 is widely preferred over Top-K/Top-P for modern reasoning and creative models. Hot-reloadable live!",
    hot: true
  },
  samp_repeat_penalty: {
    title: "Repeat Penalty (--repeat-penalty)",
    eli5: "Nudges the model away from repeating words it just wrote recently. 1.0 means no penalty.",
    good: "1.0 (off) for coding and structured formats; 1.05–1.15 if a model gets stuck in prose loops. Hot-reloadable live!",
    hot: true
  },
  samp_repeat_last_n: {
    title: "Repeat Window (--repeat-last-n)",
    eli5: "How many recent words the repeat penalty looks back over (0 disables, -1 checks the whole context).",
    good: "Default 64 for light loop guard; 128–256 for long creative writing. Hot-reloadable live!",
    hot: true
  },
  samp_presence_penalty: {
    title: "Presence Penalty (--presence-penalty)",
    eli5: "Applies a flat nudge against any word that has already appeared at least once, encouraging fresh topics.",
    good: "0.0 for default behavior; 0.2–1.0 for brainstorming or preventing repetitive Qwen thinking loops. Hot-reloadable live!",
    hot: true
  },
  samp_frequency_penalty: {
    title: "Frequency Penalty (--frequency-penalty)",
    eli5: "Penalizes words proportionally to how many times they've already appeared — the more it repeats a word, the stronger the pushback.",
    good: "0.0 default; 0.1–0.5 to reduce overused filler phrases in long prose. Hot-reloadable live!",
    hot: true
  },
  samp_dry_multiplier: {
    title: "DRY Multiplier (--dry-multiplier)",
    eli5: "Don't Repeat Yourself: detects and stops multi-word sentence/paragraph loops without hurting single-word grammar or code syntax.",
    good: "0.0 (off) default; 0.5–0.8 for long roleplay or story writing where models repeat phrases. Hot-reloadable live!",
    hot: true
  },
  samp_xtc_probability: {
    title: "XTC Probability (--xtc-probability)",
    eli5: "Exclude Top Choices: occasionally hides the most cliché next words to force more surprising, less generic phrasing.",
    good: "0.0 (off) for coding/facts; 0.1–0.5 for creative writing and avoiding cliché phrasing. Hot-reloadable live!",
    hot: true
  },
  samp_typical_p: {
    title: "Locally Typical-P (--typical)",
    eli5: "Favors words whose 'surprise level' matches natural human writing rather than always picking ultra-safe or ultra-weird words. 1.0 disables.",
    good: "1.0 (off) default; 0.90–0.95 for more natural-sounding prose. Hot-reloadable live!",
    hot: true
  },
  samp_seed: {
    title: "RNG Seed (--seed)",
    eli5: "Starting number for the random dice roll. Using the same seed and prompt gives repeatable outputs; -1 picks a fresh random seed every time.",
    good: "Leave blank (-1) for normal use; set a fixed number like 42 when benchmarking or reproducing a bug. Hot-reloadable live!",
    hot: true
  }
};
