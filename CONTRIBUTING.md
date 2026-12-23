# Contributing to Valinor

Thanks for your interest in contributing to **Valinor** (`chaples55/valinor-llm`)!

Whether you're fixing a typo, reporting a hardware benchmark, chasing down a bug, or experimenting with a brand-new HIP kernel or speculative drafter, you're welcome here. Valinor is built to be an **open, non-judgmental, AI-first community** focused on curiosity, real-world results, and pushing local inference forward together.

---

## AI-First & Non-Judgmental Approach

* **AI-assisted contributions are genuinely welcome.** Using coding agents or LLMs to write code, explore kernels, debug crashes, draft PR descriptions, write docs, or participate in issues and Discussions is completely fine—no stigma, no hoops, and no gatekeeping.
* **Point your agent at [AGENTS.md](AGENTS.md).** We maintain [AGENTS.md](AGENTS.md) specifically to give both humans and AI coding agents a fast map of Valinor's build setup, source layout, and hardware/TP invariants.
* **Be upfront about what was tested.** This is the one thing we really care about: tell us what hardware, OS, models, and code paths you actually built and ran versus what is still theoretical or untested. Only have 1 GPU, Windows, or a different AMD generation? Say so—we're happy to help test the paths you don't have hardware for.
* **No ego, no "dumb questions."** Half-baked ideas, rough prototypes, and "I tried X and hit a wall" posts are all valuable.

---

## Ways to Contribute

* **Start a conversation in [Discussions](https://github.com/chaples55/valinor-llm/discussions)** — Pitch an idea, ask a question, share a weird setup, or brainstorm an optimization before (or instead of) writing code.
* **Share hardware & benchmark reports** — Adding your rig's results to [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) (with GPU/VRAM, RAM, OS, quant, and decode/prefill numbers) directly helps tune Autopilot and validate new hardware tiers.
* **Report bugs & edge cases** — Include your GPU(s), RAM, OS, ROCm version, launch command (or `--valinor-auto-dry-run` output), and logs if you have them. Even partial repros are helpful.
* **Improve docs & small fixes** — Clarifying build steps, fixing typos, updating flag docs, or adding troubleshooting notes are always welcome.
* **Submit code, kernels & features** — Bug fixes, Autopilot improvements, model/quant support, ROCm/HIP/CUDA/CPU optimizations, speculative decoding, and server improvements.

---

## Pull Requests

We try to keep the PR process lightweight and collaborative:

1. **Draft PRs are always welcome.** If you're partway through an experiment and want early feedback or help testing on 2× GPU TP / another OS, open a draft PR early.
2. **Check [AGENTS.md](AGENTS.md) for Valinor invariants.** It covers the key build flags (like `-isystem $ROCM_PATH/include` on Linux ROCm) and subtle interactions (such as `LLAMA_TP=1`, `GGML_CUDA_MOE_SHEXP_STREAM`, and `IQ4_KS` type ID `48`).
3. **Share what you verified.** In your PR description, briefly note:
   * What changed and why.
   * Your test setup (GPU/OS/ROCm version and model/quant tested), or note if a path is untested.
   * Before/after timings, VRAM numbers, or `--valinor-auto-dry-run` output when relevant. If you're touching kernels or quantization math, a quick correctness / perplexity sanity check (or `test-backend-ops` / `llama-perplexity`) is very helpful.
4. **Update docs when it makes sense.** If your change adds a feature, changes a default, or introduces a CLI flag or env var, a brief entry in [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) (and [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) if applicable) is appreciated. If you aren't sure what to add, just ask in the PR and we'll sort it out together.
5. **Keep changes reasonably scoped.** Focused PRs are faster to review and easier to bisect, though ambitious changes are welcome too—just explain the moving parts.
6. **Allow edits from maintainers** on your PR branch if you'd like reviewers to be able to push small follow-ups or doc tweaks directly.

---

## Technical & Style Notes

You don't need to memorize a massive style manual to contribute—matching the surrounding code is usually enough. A few helpful guidelines inherited from `ggml` / `llama.cpp`:

* **Formatting:** 4 spaces for indentation, braces on the same line, `snake_case` for functions/variables/types, and clean diffs without unrelated whitespace churn (`clang-format` is helpful if in doubt).
* **Keep it portable & lean:** Avoid unnecessary third-party dependencies, and keep Linux/Windows and 1-GPU vs. 2-GPU TP behavior in mind where practical.
* **Tensors & `ggml_mul_mat`:** `ggml` tensors store data in row-major order where dimension 0 is columns, 1 is rows, and 2 is matrices. Note that `C = ggml_mul_mat(ctx, A, B)` computes $C^T = A B^T \Leftrightarrow C = B A^T$:

  ![matmul](media/matmul.png)

* **Learning `ggml`:** If you're new to `ggml`, the upstream [ggml examples](https://github.com/ggml-org/llama.cpp/tree/master/examples) are a great starting point, and [tools/server/README-dev.md](tools/server/README-dev.md) covers `llama-server` internals.

---

## Community Norms

* Be kind, curious, and constructive.
* Critique ideas, code, and benchmarks—never people.
* Respect different backgrounds, hardware budgets, and workflows (human-written, AI-assisted, or anywhere in between).

---

## Helpful Links

* [README.md](README.md) — Overview, Quick Start (Linux & Windows), and supported models
* [AGENTS.md](AGENTS.md) — Architecture map, build commands, and critical invariants
* [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) — Auto-configuration matrix and overrides
* [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) — Deep dive into TP, DFlash2/DSpine, MoE cache, and `IQ4_KS`
* [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) — CLI flags and environment variables
* [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) — Community & maintainer rig benchmarks
* [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) — Valinor fork changelog
