#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>

struct ValinorUpdateInfo {
    bool        checked          = false;
    bool        update_available = false;
    std::string channel          = "main"; // "main" (rolling main-latest) or "stable"
    std::string repo             = "chaples55/valinor-llm";
    std::string current_commit;
    std::string current_date;
    std::string remote_tag;
    std::string remote_commit;
    std::string remote_short_commit;
    std::string remote_built_at;
    std::string notes;
    std::string asset_filename;
    std::string asset_url;
    std::string asset_sha256;
    uint64_t    asset_size       = 0;
    bool        can_rollback     = false;
    std::string error;
};

struct ValinorUpdateState {
    std::string phase = "idle"; // "idle", "checking", "downloading", "verifying", "applying", "restarting", "done", "error"
    std::string message;
    uint64_t    downloaded_bytes = 0;
    uint64_t    total_bytes      = 0;
    double      speed_bps        = 0.0;
};

// Build metadata stamped at CMake configure time
std::string valinor_build_git_sha();
std::string valinor_build_git_short_sha();
std::string valinor_build_date();
std::string valinor_platform_asset_key(); // "win-x64-hip" or "linux-x64-hip"

// App install directories & rollback detection
std::string valinor_get_exe_path();
std::string valinor_get_exe_dir();
std::string valinor_get_data_dir();    // %LOCALAPPDATA%\Valinor or ~/.local/share/valinor
std::string valinor_get_config_dir();  // %APPDATA%\Valinor or ~/.config/valinor
bool        valinor_can_rollback();

// Fetch manifest.json from GitHub Releases and compare against VALINOR_GIT_SHA
ValinorUpdateInfo valinor_check_for_update(const std::string & repo, const std::string & channel);

// Download archive, verify SHA-256, and stage + execute atomic swap & relaunch.
// On success: caller should stop any running llama-server and exit its event loop (or on Linux execv happens inside).
// Sets should_exit_out = true when the launcher process must exit to let the updater finalize the swap.
bool valinor_download_and_apply_update(
    const ValinorUpdateInfo & info,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out);

// Roll back to previous installed version (app.prev on Windows, previous symlink on Linux)
bool valinor_trigger_rollback(
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out);

// One-click AMD TheRock 10.2 official tarball download & extract for a detected GPU family ("gfx103X", "gfx110X", "gfx120X")
std::string valinor_therock_tarball_url(const std::string & gpu_family);
bool valinor_download_and_extract_therock(
    const std::string & gpu_family,
    const std::string & target_dir,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::string & installed_rocm_dir_out,
    std::string & err_out);

nlohmann::json valinor_update_info_to_json(const ValinorUpdateInfo & info);
nlohmann::json valinor_update_state_to_json(const ValinorUpdateState & st);
