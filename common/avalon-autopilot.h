#pragma once

#include "common.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Avalon Auto-Configuration ("Autopilot"):
// Detects AMD RDNA4 / RDNA3 / RDNA3.5 / RDNA2 GPUs before HIP/ROCm initializes (Linux KFD + DRM sysfs;
// Windows DXGI + D3DKMT WDDM local segment stats), reads usable host/cgroup RAM, and peeks
// target + draft GGUF headers (no_alloc) to select safe, fast defaults for single GPU,
// dual GPU TP=2 (including heterogeneous VRAM pairs), same-GPU TP diagnostic mode, and
// arbitrary host RAM capacities (16 GB through 256+ GB, including non-power-of-two sizes like 24/48/80/96/192 GB).
//
// Precedence: explicit CLI arg > explicit env var > avalon-auto > C++ built-in default.
// Escape hatches: --avalon-auto=off (or AVALON_AUTO=0), --avalon-auto-dry-run.

enum avalon_gpu_arch {
    AVALON_GPU_OTHER = 0,
    AVALON_GPU_RDNA2,   // gfx1030 - gfx1039
    AVALON_GPU_RDNA3,   // gfx1100 - gfx1109 (primary: RX 7900 XT / XTX)
    AVALON_GPU_RDNA4,   // gfx1200 - gfx1209
};

enum avalon_draft_kind {
    AVALON_DRAFT_NONE = 0,
    AVALON_DRAFT_DFLASH2,   // general.architecture == "dflash", causal == false
    AVALON_DRAFT_DSPINE,    // general.architecture == "dflash", causal == true (NemoChonk native DSpine)
    AVALON_DRAFT_DSPINE2,   // general.architecture == "dspine2" (Qwen4-35B native DSpine2)
    AVALON_DRAFT_MTP,       // <arch>.nextn_predict_layers > 0
    AVALON_DRAFT_OTHER,
};

struct avalon_gpu_info {
    int             kfd_index          = -1; // 0-based accessible AMD KFD GPU index (matches HIP_VISIBLE_DEVICES)
    int             rocm_ordinal       = -1; // 0-based visible ROCm ordinal (ROCm<rocm_ordinal>)
    int             drm_render_minor   = -1; // e.g. 128 -> /dev/dri/renderD128
    uint32_t        gfx_target_version = 0;  // e.g. 110000 -> gfx1100
    avalon_gpu_arch arch               = AVALON_GPU_OTHER;
    uint64_t        vram_total_mib     = 0;
    uint64_t        vram_used_mib      = 0;
    uint64_t        vram_free_mib      = 0;
    bool            render_accessible  = false;
    bool            is_discrete        = false;
    bool            is_unified         = false; // e.g. RDNA3.5 Strix Halo unified LPDDR5X APU
    bool            is_free            = false;
};

struct avalon_hw_snapshot {
    bool                         probed               = false;
    bool                         is_windows           = false;
    std::vector<avalon_gpu_info> gpus;
    uint64_t                     ram_total_mib        = 0;
    uint64_t                     ram_avail_mib        = 0;
    bool                         hip_visible_explicit = false;
};

struct avalon_model_snapshot {
    bool              probed       = false;
    std::string       path;
    std::string       arch;        // general.architecture ("qwen4exp", "nemochonk", ...)
    uint32_t          block_count  = 0;
    uint32_t          expert_count = 0;
    uint32_t          split_count  = 1;
    uint64_t          total_bytes  = 0;
    uint64_t          expert_bytes = 0;
    uint64_t          dense_bytes  = 0;

    std::string       draft_path;
    avalon_draft_kind draft_kind   = AVALON_DRAFT_NONE;
    uint64_t          draft_bytes  = 0;

    std::string       discovered_ranking_path;
    std::string       discovered_draft_vocab_path;
};

struct avalon_user_overrides {
    bool        auto_disabled           = false;
    bool        dry_run                 = false;
    bool        skip_for_meta_cmd       = false; // --help, --version, --list-devices

    std::string model_path;
    std::string draft_path;

    bool        tp_explicit             = false;
    bool        tp_value                = false;
    bool        tp_same_gpu_explicit    = false;
    bool        device_explicit         = false;
    bool        split_mode_explicit     = false;
    bool        main_gpu_explicit       = false;
    bool        ngl_explicit            = false;
    bool        cmoe_explicit           = false;
    bool        ctx_explicit            = false;
    int32_t     ctx_value               = 0;
    bool        batch_explicit          = false;
    bool        ubatch_explicit         = false;
    bool        fa_explicit             = false;
    bool        ctk_explicit            = false;
    bool        ctv_explicit            = false;
    bool        parallel_explicit       = false;
    bool        jinja_explicit          = false;
    bool        cache_ram_explicit      = false;
    bool        ctx_checkpoints_explicit  = false;
    bool        park_checkpoints_explicit = false;
    bool        moe_tail_skip_explicit  = false;

    bool        spec_type_explicit      = false;
    bool        spec_n_max_explicit     = false;
    bool        spec_n_min_explicit     = false;
    bool        spec_p_min_explicit     = false;
    bool        spec_vocab_explicit     = false;
    bool        spec_ubatch_explicit    = false;
    bool        spec_ctk_explicit       = false;
    bool        spec_ctv_explicit       = false;

    bool        preload_env_explicit    = false;
    bool        pct0_env_explicit       = false;
    bool        margin_env_explicit     = false;
    bool        reserve_env_explicit    = false;
    bool        shexp_stream_env_explicit = false;
    bool        hw_queues_env_explicit  = false;
    bool        dflash_env_explicit     = false;
};

struct avalon_plan {
    bool        active                  = false;
    std::string skip_reason;

    bool        use_tp                  = false;
    bool        same_gpu_tp             = false;
    int         tp_expert_pct0          = 50;
    std::string device_name;            // e.g. "ROCm0" when TP=2 or single discrete GPU selected
    std::vector<int> selected_kfd_indices;
    bool        set_hip_visible         = false;
    std::string hip_visible_value;

    bool        partial_arena_expected  = false;
    std::string host_tier_desc;         // "PIN_ALL" or "PARTIAL_ARENA"
    int64_t     arena_margin_mib        = 4096;
    int32_t     cache_reserve_mib       = 1024;
    int32_t     cache_ram_mib           = 0;
    int32_t     ctx_checkpoints         = 8;
    int32_t     park_checkpoints        = 2;

    int32_t     n_ctx                   = 0;
    int32_t     n_batch                 = 0;
    int32_t     n_ubatch                = 0;
    int32_t     n_gpu_layers            = -1;
    bool        add_cpu_moe             = false;
    bool        set_flash_attn          = false;
    bool        set_kv_q8_q4            = false;
    bool        set_jinja               = false;
    bool        set_parallel_1          = false;
    int32_t     moe_tail_skip           = -1;

    bool                    set_spec_type = false;
    common_speculative_type spec_type     = COMMON_SPECULATIVE_TYPE_NONE;
    int32_t                 spec_n_max    = -1;
    int32_t                 spec_n_min    = -1;
    float                   spec_p_min    = -1.0f;
    int32_t                 spec_ubatch   = -1;
    bool                    spec_kv_q8    = false;
    std::string             spec_vocab_path;

    std::vector<std::pair<std::string, std::string>> env_vars;
    std::vector<std::string>                         warnings;

    avalon_hw_snapshot    hw;
    avalon_model_snapshot model;
};

// Pure helpers (unit-testable without GPU / Linux sysfs)
const char * avalon_gpu_arch_name(avalon_gpu_arch arch);
const char * avalon_draft_kind_name(avalon_draft_kind kind);
avalon_gpu_arch avalon_classify_gfx_version(uint32_t gfx_target_version);
uint32_t avalon_classify_amd_pci_device(uint32_t pci_device_id, const std::string & description);
bool avalon_gpu_is_free_for_plan(const avalon_gpu_info & g);

// Runtime probes
avalon_hw_snapshot    avalon_probe_hw();
avalon_model_snapshot avalon_probe_model(const std::string & model_path, const std::string & draft_path);
avalon_user_overrides avalon_parse_overrides(int argc, char ** argv);

// Pure policy computation
avalon_plan avalon_compute_plan(
        const avalon_hw_snapshot    & hw,
        const avalon_model_snapshot & model,
        const avalon_user_overrides & ov);

// Formatting
std::string avalon_format_plan_summary(const avalon_plan & plan, bool verbose = false);

// Two-phase server integration hooks:
// Phase A: call BEFORE common_params_parse() & llama_backend_init() so GPU_MAX_HW_QUEUES /
//          HIP_VISIBLE_DEVICES / LLAMA_TP / GGML_* env vars are set prior to ROCm/HIP init.
avalon_plan avalon_autopilot_pre_init(
        int                     argc,
        char                 ** argv,
        avalon_user_overrides * out_overrides    = nullptr,
        bool                  * should_exit_zero = nullptr);

// Phase B: call AFTER llama_backend_init() to apply unset CLI common_params fields and log summary.
void avalon_autopilot_apply_params(
        const avalon_plan           & plan,
        common_params               & params,
        const avalon_user_overrides & ov);
