#pragma once

#include "common.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Valinor Auto-Configuration ("Autopilot"):
// Detects AMD RDNA4 / RDNA3 / RDNA3.5 / RDNA2 GPUs before HIP/ROCm initializes (Linux KFD + DRM sysfs;
// Windows DXGI + D3DKMT WDDM local segment stats), reads usable host/cgroup RAM, and peeks
// target + draft GGUF headers (no_alloc) to select safe, fast defaults for single GPU,
// dual GPU TP=2 (including heterogeneous VRAM pairs), same-GPU TP diagnostic mode, and
// arbitrary host RAM capacities (16 GB through 256+ GB, including non-power-of-two sizes like 24/48/80/96/192 GB).
//
// Precedence: explicit CLI arg > explicit env var > valinor-auto > C++ built-in default.
// Escape hatches: --valinor-auto=off (or VALINOR_AUTO=0), --valinor-auto-dry-run.

enum valinor_gpu_arch {
    VALINOR_GPU_OTHER = 0,
    VALINOR_GPU_RDNA2,   // gfx1030 - gfx1039
    VALINOR_GPU_RDNA3,   // gfx1100 - gfx1109 (primary: RX 7900 XT / XTX)
    VALINOR_GPU_RDNA4,   // gfx1200 - gfx1209
};

enum valinor_draft_kind {
    VALINOR_DRAFT_NONE = 0,
    VALINOR_DRAFT_DFLASH2,   // general.architecture == "dflash", causal == false
    VALINOR_DRAFT_DSPINE,    // general.architecture == "dflash", causal == true (NemoChonk native DSpine)
    VALINOR_DRAFT_DSPINE2,   // general.architecture == "dspine2" (Qwen4-35B native DSpine2)
    VALINOR_DRAFT_MTP,       // <arch>.nextn_predict_layers > 0
    VALINOR_DRAFT_OTHER,
};

struct valinor_gpu_info {
    int             kfd_index          = -1; // 0-based accessible AMD KFD GPU index (matches HIP_VISIBLE_DEVICES)
    int             rocm_ordinal       = -1; // 0-based visible ROCm ordinal (ROCm<rocm_ordinal>)
    int             drm_render_minor   = -1; // e.g. 128 -> /dev/dri/renderD128
    uint32_t        gfx_target_version = 0;  // e.g. 110000 -> gfx1100
    valinor_gpu_arch arch               = VALINOR_GPU_OTHER;
    uint64_t        vram_total_mib     = 0;
    uint64_t        vram_used_mib      = 0;
    uint64_t        vram_free_mib      = 0;
    bool            render_accessible  = false;
    bool            is_discrete        = false;
    bool            is_unified         = false; // e.g. RDNA3.5 Strix Halo unified LPDDR5X APU
    bool            is_free            = false;
};

struct valinor_hw_snapshot {
    bool                         probed               = false;
    bool                         is_windows           = false;
    std::vector<valinor_gpu_info> gpus;
    uint64_t                     ram_total_mib        = 0;
    uint64_t                     ram_avail_mib        = 0;
    bool                         hip_visible_explicit = false;
};

struct valinor_model_snapshot {
    bool              probed       = false;
    std::string       path;
    std::string       arch;        // general.architecture ("qwen4exp", "nemochonk", ...)
    uint32_t          block_count  = 0;
    uint32_t          expert_count = 0;
    uint32_t          split_count  = 1;
    uint64_t          total_bytes  = 0;
    uint64_t          expert_bytes = 0;
    uint64_t          ple_bytes    = 0; // per_layer_token_embd (n-gram hash table, e.g. ~35.8 GiB on Qwen3.8)
    uint64_t          dense_bytes  = 0;
    uint64_t          q4k_dense_bytes = 0;
    uint64_t          qwmma_dense_bytes = 0;

    std::string       draft_path;
    valinor_draft_kind draft_kind   = VALINOR_DRAFT_NONE;
    uint64_t          draft_bytes  = 0;

    std::string       mmproj_path;
    uint64_t          mmproj_bytes = 0;

    std::string       discovered_ranking_path;
    std::string       discovered_draft_vocab_path;
};

struct valinor_user_overrides {
    bool        auto_disabled           = false;
    bool        dry_run                 = false;
    bool        skip_for_meta_cmd       = false; // --help, --version, --list-devices

    std::string model_path;
    std::string draft_path;
    std::string mmproj_path;
    bool        mmproj_no_offload       = false;
    bool        mmproj_lazy_gpu_explicit = false;
    bool        mmproj_lazy_gpu_value    = false;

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
    int32_t     batch_value             = 0;
    bool        ubatch_explicit         = false;
    int32_t     ubatch_value            = 0;
    bool        fa_explicit             = false;
    bool        ctk_explicit            = false;
    bool        ctv_explicit            = false;
    bool        parallel_explicit       = false;
    int32_t     parallel_value          = 1;
    bool        kv_unified_explicit     = false;
    bool        kv_unified_value        = false;
    bool        jinja_explicit          = false;
    bool        cache_ram_explicit      = false;
    int32_t     cache_ram_value         = 0;
    bool        ctx_checkpoints_explicit  = false;
    int32_t     ctx_checkpoints_value     = -1;
    bool        park_checkpoints_explicit = false;
    bool        moe_tail_skip_explicit  = false;
    int32_t     moe_tail_skip_value     = -1;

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
    int         pct0_env_value          = 50;
    bool        margin_env_explicit     = false;
    int64_t     margin_env_value        = 0;
    bool        arena_mb_env_explicit   = false;
    bool        ple_ram_env_explicit    = false;
    bool        ple_ram_env_value       = false;
    bool        reserve_env_explicit    = false;
    int32_t     reserve_env_value       = 0;
    bool        oom_spare_env_explicit  = false;
    int32_t     oom_spare_env_value     = 0;
    bool        shexp_stream_env_explicit = false;
    bool        hw_queues_env_explicit  = false;
    bool        dflash_env_explicit     = false;
    bool        dflash_native_off       = false;
    bool        dflash_tree_off         = false;
    bool        q4k_planar_off          = false;
    bool        quant_wmma_off          = false;
    bool        tp_vocab_split_env_explicit = false;
    bool        kv_host_sparse_explicit = false;
    bool        kv_host_sparse_value    = false;
    bool        ubatch_fit_nkv_explicit = false;
    bool        ubatch_fit_nkv_value    = false;
    bool        spec_skip_prefill_taps_explicit = false;
    bool        spec_skip_prefill_taps_value    = false;
    bool        spec_prefill_evict_explicit     = false;
    int32_t     spec_prefill_evict_value        = 0;
    bool        decode_deadline_ms_explicit     = false;
    int32_t     decode_deadline_ms_value        = 0;
    bool        mmproj_gpu_ttl_explicit         = false;
    int32_t     mmproj_gpu_ttl_value            = 0;

    // WP 7.1: Valinor nextgen perf profile (promoted default ON after X399 hardware sign-off; VALINOR_NEXTGEN_PERF=0 to opt out).
    bool        nextgen_perf_enabled    = true;
};

struct valinor_plan {
    bool        active                  = false;
    std::string skip_reason;

    bool        use_tp                  = false;
    bool        same_gpu_tp             = false;
    int         tp_expert_pct0          = 50;
    bool        pct0_from_user          = false;
    std::string device_name;            // e.g. "ROCm0" when TP=2 or single discrete GPU selected
    std::vector<int> selected_kfd_indices;
    bool        set_hip_visible         = false;
    std::string hip_visible_value;

    bool        partial_arena_expected  = false;
    std::string host_tier_desc;         // "PIN_ALL" or "PARTIAL_ARENA"
    int64_t     arena_margin_mib        = 4096;
    bool        margin_from_user        = false;
    bool        has_ple                 = false;
    bool        ple_in_ram              = false;
    bool        ple_ram_from_user       = false;
    bool        emit_ple_ram_env        = false; // emit LLAMA_PLE_RAM=0 when Autopilot keeps PLE on disk
    int32_t     cache_reserve_mib       = 1024;
    bool        reserve_from_user       = false;
    int32_t     oom_spare_mib           = 0;
    bool        oom_spare_from_user     = false;
    int32_t     cache_ram_mib           = 0;
    bool        cache_ram_from_user     = false;
    int32_t     ctx_checkpoints         = 8;
    bool        ctx_checkpoints_from_user = false;
    int32_t     park_checkpoints        = 2;

    int32_t     n_ctx                   = 0;
    bool        ctx_from_user           = false;
    int32_t     n_batch                 = 0;
    int32_t     n_ubatch                = 0;
    bool        batch_from_user         = false;
    int32_t     n_gpu_layers            = -1;
    bool        add_cpu_moe             = false;
    bool        set_flash_attn          = false;
    bool        set_kv_q8_q4            = false;
    bool        set_jinja               = false;
    bool        set_parallel_1          = false;
    bool        set_kv_unified          = false;
    bool        kv_unified_from_user    = false;
    bool        kv_host_sparse          = false;
    bool        kv_host_sparse_from_user = false;
    int64_t     kv_host_sparse_mib      = 0;
    bool        mmproj_lazy_gpu         = false;
    bool        mmproj_lazy_gpu_from_user = false;
    bool        ubatch_fit_nkv          = false;
    bool        ubatch_fit_nkv_from_user = false;
    bool        spec_skip_prefill_taps  = false;
    bool        spec_skip_prefill_taps_from_user = false;
    int32_t     spec_prefill_evict_tokens = 0;
    bool        spec_prefill_evict_from_user = false;
    int32_t     decode_deadline_ms      = 0;
    bool        decode_deadline_from_user = false;
    int32_t     mmproj_gpu_ttl_sec      = 0;
    bool        mmproj_gpu_ttl_from_user = false;
    int32_t     moe_tail_skip           = -1;
    bool        tail_skip_from_user     = false;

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

    valinor_hw_snapshot    hw;
    valinor_model_snapshot model;
};

// Pure helpers (unit-testable without GPU / Linux sysfs)
const char * valinor_gpu_arch_name(valinor_gpu_arch arch);
const char * valinor_draft_kind_name(valinor_draft_kind kind);
valinor_gpu_arch valinor_classify_gfx_version(uint32_t gfx_target_version);
uint32_t valinor_classify_amd_pci_device(uint32_t pci_device_id, const std::string & description);
bool valinor_gpu_is_free_for_plan(const valinor_gpu_info & g);

// Runtime probes
valinor_hw_snapshot    valinor_probe_hw();
valinor_model_snapshot valinor_probe_model(const std::string & model_path, const std::string & draft_path);
valinor_user_overrides valinor_parse_overrides(int argc, char ** argv);

// Pure policy computation
valinor_plan valinor_compute_plan(
        const valinor_hw_snapshot    & hw,
        const valinor_model_snapshot & model,
        const valinor_user_overrides & ov);

// Formatting
std::string valinor_format_plan_summary(const valinor_plan & plan, bool verbose = false);

// Two-phase server integration hooks:
// Phase A: call BEFORE common_params_parse() & llama_backend_init() so GPU_MAX_HW_QUEUES /
//          HIP_VISIBLE_DEVICES / LLAMA_TP / GGML_* env vars are set prior to ROCm/HIP init.
valinor_plan valinor_autopilot_pre_init(
        int                     argc,
        char                 ** argv,
        valinor_user_overrides * out_overrides    = nullptr,
        bool                  * should_exit_zero = nullptr);

// Phase B: call AFTER llama_backend_init() to apply unset CLI common_params fields and log summary.
void valinor_autopilot_apply_params(
        const valinor_plan           & plan,
        common_params               & params,
        const valinor_user_overrides & ov);
