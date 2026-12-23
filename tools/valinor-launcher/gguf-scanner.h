#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ValinorModelCaps {
    bool                     probed                      = false;
    std::string              arch;                        // e.g. "qwen4exp", "nemochonk", "qwen3moe", "dflash", "clip"
    std::string              model_name;                  // general.name
    std::string              family_label;                // Friendly label, e.g. "Qwen4 MoE", "NemoChonk", "DFlash2"
    std::string              kind;                        // "model", "drafter", "mmproj", "vocab"
    uint32_t                 block_count                 = 0;
    uint32_t                 nextn_predict_layers        = 0;
    uint32_t                 embedding_length            = 0;
    uint32_t                 expert_count                = 0;
    uint32_t                 context_length              = 0;
    uint32_t                 vocab_size                  = 0;
    uint32_t                 eos_token_id                = 0;
    bool                     has_eos_token_id            = false;
    std::string              tokenizer_model;
    std::string              tokenizer_pre;
    uint32_t                 vision_proj_dim             = 0;
    std::string              projector_type;
    std::vector<uint32_t>    target_layers;
    uint32_t                 vocab_entry_count           = 0;
    uint32_t                 vocab_max_token_id          = 0;
    uint32_t                 split_no                    = 0;
    uint32_t                 split_count                 = 1;
    bool                     dflash_causal               = false;
    bool                     has_ple_hint                = false;

    // Built-in model capabilities (drives "Model Default" dropdown options)
    bool                     has_builtin_drafter         = false;
    std::string              builtin_drafter_label;       // e.g. "Built-in MTP"
    bool                     has_builtin_vision          = false;
    std::string              builtin_vision_label;        // e.g. "Built-in Vision"

    // Thinking & reasoning capability detection (drives show/hide in UI)
    bool                     supports_thinking           = false;
    bool                     supports_reasoning_effort   = false;
    bool                     supports_reasoning_preserve = false;
    std::vector<std::string> reasoning_effort_levels;     // e.g. ["low", "medium", "high"] or ["minimal","low","medium","high"]
};

struct ValinorLocalFileEntry {
    std::string      path;           // Full path to file (shard 1 for split GGUFs)
    std::string      display_name;   // Friendly filename without shard suffix
    std::string      folder;         // Parent directory name
    std::string      kind;           // "model", "drafter", "mmproj", "vocab"
    uint64_t         total_bytes     = 0;
    int              shard_count     = 1;
    ValinorModelCaps caps;
};

// Pure C++ GGUF v2/v3 metadata header reader (does NOT require ROCm or llama-common.dll!)
ValinorModelCaps valinor_inspect_gguf_file(const std::string & path);

// Default local directories to scan for GGUFs on this OS
std::vector<std::string> valinor_default_scan_dirs();

// Scan directories (depth <= 4) for .gguf models/drafters/mmprojs and draft-vocab .bin files.
// Multi-shard GGUFs are collapsed into a single entry pointing to shard 1 with combined total_bytes.
std::vector<ValinorLocalFileEntry> valinor_scan_local_models(
    const std::vector<std::string> & scan_dirs,
    const std::string & exe_dir = "");

// Compatibility checks against the currently selected main model
bool valinor_is_drafter_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & drafter,
    const std::string & drafter_path);

bool valinor_is_mmproj_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & mmproj,
    const std::string & mmproj_path);

bool valinor_is_vocab_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & vocab,
    const std::string & vocab_path);
