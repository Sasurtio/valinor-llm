#pragma once

#include "gguf-scanner.h"
#include "hw-monitor.h"
#include "log-parser.h"
#include "updater.h"
#include "valinor-autopilot.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

struct LauncherConfig {
    // Files
    std::string model_path;
    std::string draft_path;
    std::string vocab_path;
    std::string mmproj_path;

    // Core settings (main panel)
    bool        autopilot   = true;
    int         ple_ram     = 0;             // 0=Auto, 1=Force RAM, 2=Force Disk
    int         n_ctx       = 65536;
    int         cache_ram   = 1024;
    std::string kv_preset   = "q8_0 / q4_0"; // "q8_0 / q4_0", "q8_0 / q8_0", "f16 / f16"
    int         topology    = 0;             // 0=Auto, 1=Single GPU, 2=Dual-GPU TP=2, 3=Same-GPU TP=2
    std::string draft_nmax  = "Auto";        // "Auto", "7", "5", "4", "0" (hot-reloadable when <= boot n_max)
    std::string host        = "127.0.0.1";
    int         port        = 18480;

    // Thinking & Reasoning (shown/hidden based on model family capabilities — hot-reloadable!)
    std::string reasoning          = "auto";    // "auto", "on", "off"
    std::string reasoning_effort   = "default"; // "default", "none", "minimal", "low", "medium", "high", "xhigh"
    int         reasoning_budget   = -1;        // -1=unrestricted, 0=immediate end, >0 token budget
    std::string reasoning_preserve = "auto";    // "auto", "on", "off"

    // Advanced Model Configuration submenu
    int         n_batch              = 8192;
    int         n_ubatch             = 8192;
    int         n_gpu_layers         = 99;
    std::string extra_args;

    // High-value Valinor advanced flags ("auto" / "on" / "off", or -1 = Auto)
    std::string flash_attn           = "on";   // "auto", "on", "off"
    int         parallel             = 0;      // 0=Auto, 1..16
    int         threads              = 0;      // 0=Auto, >0 explicit
    std::string kv_host_sparse       = "auto"; // "auto", "on", "off"
    std::string ubatch_fit_nkv       = "auto"; // "auto", "on", "off"
    int         spec_prefill_evict   = -1;     // -1=Auto, 0=Off, >0 token threshold
    std::string spec_skip_taps       = "auto"; // "auto", "on", "off"
    std::string mmproj_lazy_gpu      = "auto"; // "auto", "on", "off"
    std::string moe_cache            = "auto"; // "auto", "on", "off"
    int         moe_tail_skip        = -1;     // -1=Auto, 0=Off, 1..16
    std::string cpu_moe              = "auto"; // "auto", "on", "off"
    int         decode_deadline_ms   = -1;     // -1=Auto, 0=Off, >0 ms (hot-reloadable!)
    bool        mlock                = false;
    bool        no_mmap              = false;

    // Sampling defaults (empty string = Auto / Engine Default — all hot-reloadable!)
    std::string samp_temp;              // --temp (default 0.80)
    std::string samp_top_p;             // --top-p (default 0.95)
    std::string samp_top_k;             // --top-k (default 40)
    std::string samp_min_p;             // --min-p (default 0.05)
    std::string samp_repeat_penalty;    // --repeat-penalty (default 1.00)
    std::string samp_repeat_last_n;     // --repeat-last-n (default 64)
    std::string samp_presence_penalty;  // --presence-penalty (default 0.00)
    std::string samp_frequency_penalty; // --frequency-penalty (default 0.00)
    std::string samp_dry_multiplier;    // --dry-multiplier (default 0.00)
    std::string samp_xtc_probability;   // --xtc-probability (default 0.00)
    std::string samp_typical_p;         // --typical (default 1.00)
    std::string samp_seed;              // --seed (default -1 / random)

    // Live Kernel / Rapid-Dev Toggles (hot-reloadable via POST /dev/reconfigure!)
    std::string env_disable_graphs   = "auto"; // GGML_CUDA_DISABLE_GRAPHS ("auto", "0", "1")
    std::string env_disable_fusion   = "auto"; // GGML_CUDA_DISABLE_FUSION
    std::string env_dense_f16        = "auto"; // GGML_CUDA_DENSE_F16
    std::string env_wres_fuse        = "auto"; // GGML_CUDA_WRES_FUSE
    std::string env_moe_shadow_patch = "auto"; // GGML_CUDA_MOE_SHADOW_PATCH
};

struct LauncherAppSettings {
    std::string              theme                  = "classic";
    std::string              rocm_dir;
    std::vector<std::string> scan_dirs;
    std::string              update_repo            = "chaples55/valinor-llm";
    std::string              update_channel         = "main"; // "main" or "stable"
    bool                     auto_check_updates     = true;
    bool                     enable_hot_reload      = true;
    bool                     log_collapsed          = false;
    std::string              memd_socket;           // Linux optional valinor-memd socket path
    bool                     use_memd               = false;
};

struct ApiKeyEntry {
    std::string id;
    std::string name;
    std::string key;
    bool        enabled = true;
    std::string created_at;
};

struct LaunchSpec {
    std::string server_exe;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

struct ConfigDiffSummary {
    bool                     has_changes         = false;
    bool                     can_hot_reload      = false;
    bool                     requires_restart    = false;
    std::vector<std::string> hot_fields;
    std::vector<std::string> cold_fields;
};

class ValinorLauncherCore {
public:
    ValinorLauncherCore();
    ~ValinorLauncherCore();

    // Initialize ROCm discovery, load settings/profiles, probe hardware, scan models
    void init(bool simulate_no_rocm = false);
    void shutdown();

    // State snapshots (thread-safe JSON for HTTP API)
    nlohmann::json get_full_state_json();
    nlohmann::json get_telemetry_json();
    nlohmann::json get_logs_json(uint64_t since_seq);
    nlohmann::json get_models_json();
    nlohmann::json get_profiles_json();
    nlohmann::json get_settings_json();
    nlohmann::json get_update_json();
    nlohmann::json get_cli_preview_json();

    // Config updates & Autopilot
    nlohmann::json update_config(const nlohmann::json & patch, bool recompute_plan = true, bool overwrite_safe = false);
    nlohmann::json reset_safe_defaults();
    nlohmann::json update_settings(const nlohmann::json & patch);

    // Profiles
    nlohmann::json save_profile(const std::string & name);
    nlohmann::json load_profile(const std::string & name);
    nlohmann::json delete_profile(const std::string & name);

    // Managed Named API Keys
    nlohmann::json get_api_keys_json();
    nlohmann::json generate_api_key_json();
    nlohmann::json set_api_keys_require_auth(bool require_auth);
    nlohmann::json add_api_key(const std::string & name, const std::string & key);
    nlohmann::json update_api_key(const std::string & id, const nlohmann::json & patch);
    nlohmann::json delete_api_key(const std::string & id);
    nlohmann::json get_api_key_secret(const std::string & id);

    // Self-test helper (runs isolated in a temp directory without touching user config)
    static bool run_api_keys_self_test(std::string & report_out);

    // Local GGUF auto-discovery
    nlohmann::json rescan_local_models();

    // ROCm management
    nlohmann::json set_rocm_dir(const std::string & dir);
    nlohmann::json recheck_rocm();
    nlohmann::json start_therock_download(const std::string & gpu_family);

    // Server lifecycle & Hot Reload
    nlohmann::json start_server();
    nlohmann::json stop_server();
    nlohmann::json restart_server();
    nlohmann::json trigger_hot_reload(bool clear_kv = false, bool clear_prompt_cache = false);
    void           clear_logs();

    // Updates & Rollback
    nlohmann::json check_for_updates_now();
    nlohmann::json start_apply_update();
    nlohmann::json trigger_rollback();

    // Detected primary AMD GPU family ("gfx103X", "gfx110X", "gfx120X", or "")
    std::string detected_rocm_family() const;

    // Exit signaling (e.g. when self-updater takes over)
    bool should_exit() const { return should_exit_.load(); }
    void request_exit() { should_exit_.store(true); }

private:
    mutable std::mutex mu_;

    // ROCm & hardware state
    bool                rocm_available_   = false;
    bool                simulate_no_rocm_ = false;
    std::string         rocm_error_;
    std::string         rocm_detected_dir_;
    valinor_hw_snapshot hw_snap_;
    valinor_plan        current_plan_;
    ValinorModelCaps    current_model_caps_;

    // Config, settings, profiles
    LauncherConfig             cfg_;
    LauncherConfig             launched_cfg_;
    bool                       has_launched_cfg_ = false;
    int                        launched_boot_draft_nmax_ = -1;
    LauncherAppSettings        settings_;
    std::string                active_profile_;
    std::vector<std::string>   profile_names_;

    // Managed API keys (global across profiles; persisted in api-keys.json, exported to api-keys.active.txt)
    bool                       api_keys_require_auth_ = false;
    std::vector<ApiKeyEntry>   api_keys_;
    std::string                launched_api_keys_fingerprint_;
    std::string                launched_internal_api_key_;

    // Local GGUFs
    std::vector<ValinorLocalFileEntry> local_files_;
    uint64_t                           models_revision_ = 0;
    bool                               models_scanning_ = false;

    // Live hardware monitor & telemetry history
    ValinorHwMonitor            hw_mon_;
    ValinorHwTelemetry          hw_telem_;
    uint64_t                    engine_ram_mib_ = 0;
    std::deque<double>          hist_cpu_;
    std::deque<double>          hist_ram_;
    std::deque<double>          hist_arena_;
    std::deque<double>          hist_vram_;
    std::deque<double>          hist_gpu_;
    std::deque<double>          hist_disk_r_;
    std::deque<double>          hist_disk_w_;
    std::thread                 telem_thread_;
    std::atomic<bool>           stop_bg_{ false };

    // Server process state
    std::atomic<bool>           server_running_{ false };
    ValinorLogState             log_state_;
    struct LogLine {
        uint64_t    seq = 0;
        std::string text;
    };
    std::deque<LogLine>         log_lines_;
    uint64_t                    next_log_seq_ = 1;
    std::thread                 proc_reader_thread_;
#if defined(_WIN32)
    void *                      h_job_  = nullptr;
    void *                      h_proc_ = nullptr;
    void *                      h_pipe_ = nullptr;
#else
    int                         child_pid_ = -1;
    int                         pipe_fd_   = -1;
#endif

    // Updater & TheRock download state
    ValinorUpdateInfo           update_info_;
    ValinorUpdateState          update_state_;
    ValinorUpdateState          rocm_dl_state_;
    std::atomic<bool>           update_busy_{ false };
    std::atomic<bool>           rocm_dl_busy_{ false };
    std::atomic<bool>           cancel_dl_{ false };
    std::atomic<bool>           should_exit_{ false };
    std::thread                 update_thread_;
    std::thread                 rocm_dl_thread_;

    // Helpers
    void load_persisted_state();
    void save_persisted_state();
    void load_api_keys_locked();
    bool save_api_keys_locked() const;
    bool sync_active_api_key_file_locked() const;
    size_t count_active_api_keys_locked() const;
    bool is_api_auth_active_locked() const;
    std::string api_keys_fingerprint_locked() const;
    nlohmann::json get_api_keys_json_unlocked() const;
    void maybe_import_legacy_win_ini();
    void refresh_profile_list_locked();
    bool probe_rocm_locked(const std::string & manual_dir = "");
    void recompute_plan_locked(bool overwrite_fields);
    LaunchSpec build_launch_spec_locked(const LauncherConfig & c) const;
    ConfigDiffSummary compute_diff_locked() const;
    std::string format_plan_summary_locked() const;
    std::string format_hw_banner_locked() const;
    nlohmann::json get_full_state_json_unlocked() const;
    nlohmann::json get_models_json_unlocked() const;
    void append_log_locked(const std::string & line);
    void stop_server_internal();
    void telemetry_loop();
};

// JSON helpers for LauncherConfig
nlohmann::json launcher_config_to_json(const LauncherConfig & c);
void           launcher_config_apply_patch(LauncherConfig & c, const nlohmann::json & j);
