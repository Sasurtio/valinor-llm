#include "updater.h"
#include "http-client.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#else
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

#ifndef VALINOR_GIT_SHA
#define VALINOR_GIT_SHA "unknown"
#endif
#ifndef VALINOR_BUILD_DATE
#define VALINOR_BUILD_DATE "unknown"
#endif

namespace {

static std::string to_lower_hex(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

#if defined(_WIN32)
static std::wstring to_wide(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}

static std::string to_utf8(const std::wstring & w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "";
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

static int run_hidden_command_win(const std::wstring & cmdline) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::wstring mutable_cmd = cmdline;
    if (!CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) code;
}
#else
static std::string sh_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}
#endif

} // namespace

std::string valinor_build_git_sha() {
    return VALINOR_GIT_SHA;
}

std::string valinor_build_git_short_sha() {
    std::string s = VALINOR_GIT_SHA;
    return s.size() > 9 ? s.substr(0, 9) : s;
}

std::string valinor_build_date() {
    return VALINOR_BUILD_DATE;
}

std::string valinor_platform_asset_key() {
#if defined(_WIN32)
    return "win-x64-hip";
#else
    return "linux-x64-hip";
#endif
}

std::string valinor_get_exe_path() {
#if defined(_WIN32)
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    if (n > 0) return to_utf8(std::wstring(buf, n));
    return "valinor-launcher.exe";
#else
    char buf[4096] = {};
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) return std::string(buf, (size_t) n);
    return "valinor-launcher";
#endif
}

std::string valinor_get_exe_dir() {
    return fs::u8path(valinor_get_exe_path()).parent_path().u8string();
}

std::string valinor_get_data_dir() {
    std::error_code ec;
#if defined(_WIN32)
    wchar_t buf[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_LOCAL_APPDATA, nullptr, 0, buf))) {
        fs::path d = fs::path(buf) / L"Valinor";
        fs::create_directories(d, ec);
        return to_utf8(d.wstring());
    }
    return valinor_get_exe_dir();
#else
    if (const char * xdg = std::getenv("XDG_DATA_HOME"); xdg && xdg[0]) {
        fs::path d = fs::path(xdg) / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        fs::path d = fs::path(home) / ".local" / "share" / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    return valinor_get_exe_dir();
#endif
}

std::string valinor_get_config_dir() {
    std::error_code ec;
#if defined(_WIN32)
    wchar_t buf[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, 0, buf))) {
        fs::path d = fs::path(buf) / L"Valinor";
        fs::create_directories(d, ec);
        return to_utf8(d.wstring());
    }
    return valinor_get_exe_dir();
#else
    if (const char * xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) {
        fs::path d = fs::path(xdg) / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        fs::path d = fs::path(home) / ".config" / "valinor";
        fs::create_directories(d, ec);
        return d.string();
    }
    return valinor_get_exe_dir();
#endif
}

bool valinor_can_rollback() {
    std::error_code ec;
#if defined(_WIN32)
    fs::path app_dir = fs::u8path(valinor_get_exe_dir());
    fs::path prev_dir = app_dir;
    prev_dir += L".prev";
    return fs::is_directory(prev_dir, ec) && fs::is_regular_file(prev_dir / L"valinor-launcher.exe", ec);
#else
    fs::path data = fs::path(valinor_get_data_dir());
    fs::path prev = data / "previous";
    return fs::exists(prev, ec) && fs::is_regular_file(prev / "valinor-launcher", ec);
#endif
}

ValinorUpdateInfo valinor_check_for_update(const std::string & repo, const std::string & channel) {
    ValinorUpdateInfo info;
    info.checked        = true;
    info.repo           = repo.empty() ? "chaples55/valinor-llm" : repo;
    info.channel        = (channel == "stable") ? "stable" : "main";
    info.current_commit = valinor_build_git_sha();
    info.current_date   = valinor_build_date();
    info.can_rollback   = valinor_can_rollback();

    std::string manifest_url;
    if (info.channel == "main") {
        manifest_url = "https://github.com/" + info.repo + "/releases/download/main-latest/manifest.json";
    } else {
        // Resolve latest non-prerelease tag via GitHub Releases API
        std::string api_url = "https://api.github.com/repos/" + info.repo + "/releases/latest";
        auto api_res = valinor_http_get(api_url, { { "Accept", "application/vnd.github+json" } }, 20);
        if (!api_res.ok) {
            info.error = "No stable release found (" + api_res.error + ")";
            return info;
        }
        try {
            json rel = json::parse(api_res.body);
            std::string tag = rel.value("tag_name", "");
            if (tag.empty()) {
                info.error = "Stable release response missing tag_name";
                return info;
            }
            manifest_url = "https://github.com/" + info.repo + "/releases/download/" + tag + "/manifest.json";
        } catch (const std::exception & e) {
            info.error = std::string("Failed to parse GitHub release metadata: ") + e.what();
            return info;
        }
    }

    auto res = valinor_http_get(manifest_url, { { "Accept", "application/json" } }, 20);
    if (!res.ok) {
        if (res.status_code == 404) {
            info.error = "No published " + info.channel + " release manifest found yet at " + info.repo;
        } else {
            info.error = "Update check failed: " + res.error;
        }
        return info;
    }

    try {
        json m = json::parse(res.body);
        info.remote_tag          = m.value("tag", info.channel == "main" ? "main-latest" : "");
        info.remote_commit       = m.value("commit", "");
        info.remote_short_commit = m.value("short_commit", info.remote_commit.size() > 9 ? info.remote_commit.substr(0, 9) : info.remote_commit);
        info.remote_built_at     = m.value("built_at", "");
        info.notes               = m.value("notes", "");

        const std::string key = valinor_platform_asset_key();
        if (m.contains("assets") && m["assets"].is_object() && m["assets"].contains(key)) {
            const auto & a = m["assets"][key];
            info.asset_filename = a.value("filename", "");
            info.asset_url      = a.value("url", "");
            info.asset_sha256   = to_lower_hex(a.value("sha256", ""));
            info.asset_size     = a.value("size", (uint64_t) 0);
        } else {
            info.error = "Release manifest does not contain an asset for " + key;
            return info;
        }

        const std::string cur = to_lower_hex(info.current_commit);
        const std::string rem = to_lower_hex(info.remote_commit);
        if (!rem.empty() && !info.asset_url.empty()) {
            const bool same = (!cur.empty() && cur != "unknown" &&
                               (cur == rem || rem.rfind(cur, 0) == 0 || cur.rfind(rem, 0) == 0));
            info.update_available = !same;
        }
    } catch (const std::exception & e) {
        info.error = std::string("Invalid manifest.json: ") + e.what();
    }
    return info;
}

bool valinor_download_and_apply_update(
    const ValinorUpdateInfo & info,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out) {

    should_exit_out = false;
    auto emit = [&](const std::string & phase, const std::string & msg, uint64_t dl = 0, uint64_t tot = 0, double spd = 0.0) {
        if (on_state) {
            on_state({ phase, msg, dl, tot, spd });
        }
    };

    if (info.asset_url.empty()) {
        err_out = "No update asset URL in manifest";
        emit("error", err_out);
        return false;
    }

    std::error_code ec;
    fs::path updates_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(updates_dir, ec);

    std::string fname = info.asset_filename.empty()
        ? (valinor_platform_asset_key() + "-" + info.remote_short_commit + ".archive")
        : info.asset_filename;
    fs::path archive_path = updates_dir / fs::u8path(fname);

    emit("downloading", "Downloading " + fname + "...", 0, info.asset_size, 0.0);
    bool dl_ok = valinor_http_download(
        info.asset_url,
        archive_path.u8string(),
        {},
        [&](const ValinorDownloadProgress & p) {
            emit("downloading", "Downloading " + fname + "...", p.downloaded_bytes,
                 p.total_bytes > 0 ? p.total_bytes : info.asset_size, p.speed_bps);
        },
        cancel_flag,
        err_out);
    if (!dl_ok) {
        emit("error", err_out);
        return false;
    }

    // Verify SHA-256 checksum
    emit("verifying", "Verifying SHA-256 checksum...");
    if (!info.asset_sha256.empty()) {
        std::string sha_err;
        std::string actual = valinor_sha256_file(archive_path.u8string(), sha_err);
        if (actual.empty()) {
            err_out = sha_err;
            emit("error", err_out);
            return false;
        }
        if (to_lower_hex(actual) != to_lower_hex(info.asset_sha256)) {
            fs::remove(archive_path, ec);
            err_out = "SHA-256 mismatch! Expected " + info.asset_sha256.substr(0, 12) + "..., got " + actual.substr(0, 12) + "...";
            emit("error", err_out);
            return false;
        }
    }

    emit("applying", "Stopping running server & applying update...");
    if (stop_server_fn) {
        stop_server_fn();
    }

#if defined(_WIN32)
    fs::path app_dir = fs::u8path(valinor_get_exe_dir());
    fs::path updater_src = app_dir / L"valinor-updater.exe";
    if (!fs::is_regular_file(updater_src, ec)) {
        err_out = "Missing valinor-updater.exe next to valinor-launcher.exe";
        emit("error", err_out);
        return false;
    }
    // Copy updater outside app_dir so app_dir can be cleanly renamed/swapped!
    fs::path updater_run = updates_dir / L"valinor-updater-run.exe";
    fs::copy_file(updater_src, updater_run, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        err_out = "Failed to stage valinor-updater.exe: " + ec.message();
        emit("error", err_out);
        return false;
    }

    DWORD pid = GetCurrentProcessId();
    std::wstring cmd = L"\"" + updater_run.wstring() + L"\" --apply"
        + L" --wait-pid " + std::to_wstring(pid)
        + L" --app-dir \"" + app_dir.wstring() + L"\""
        + L" --archive \"" + archive_path.wstring() + L"\""
        + L" --relaunch \"" + (app_dir / L"valinor-launcher.exe").wstring() + L"\"";

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, updates_dir.wstring().c_str(), &si, &pi)) {
        err_out = "Failed to launch valinor-updater helper (" + std::to_string(GetLastError()) + ")";
        emit("error", err_out);
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    emit("restarting", "Restarting Valinor Launcher with updated binaries...");
    should_exit_out = true;
    return true;
#else
    // Linux atomic versioned-directory + symlink swap under ~/.local/share/valinor/
    fs::path data_dir     = fs::path(valinor_get_data_dir());
    fs::path releases_dir = data_dir / "releases";
    std::string ver_id    = info.remote_short_commit.empty() ? "latest" : info.remote_short_commit;
    fs::path new_rel_dir  = releases_dir / ver_id;
    fs::path stage_dir    = releases_dir / (ver_id + ".staging");

    fs::remove_all(stage_dir, ec);
    fs::create_directories(stage_dir, ec);

    std::string tar_cmd = "tar -xzf " + sh_quote(archive_path.string()) + " -C " + sh_quote(stage_dir.string());
    if (std::system(tar_cmd.c_str()) != 0) {
        fs::remove_all(stage_dir, ec);
        err_out = "Failed to extract Linux release tarball";
        emit("error", err_out);
        return false;
    }

    // Handle archives with a single top-level directory or flat bin layout
    fs::path payload_root = stage_dir;
    if (!fs::is_regular_file(payload_root / "valinor-launcher", ec)) {
        for (const auto & e : fs::directory_iterator(stage_dir, ec)) {
            if (e.is_directory(ec) && fs::is_regular_file(e.path() / "valinor-launcher", ec)) {
                payload_root = e.path();
                break;
            }
        }
    }
    if (!fs::is_regular_file(payload_root / "valinor-launcher", ec)) {
        fs::remove_all(stage_dir, ec);
        err_out = "Extracted update archive is missing valinor-launcher";
        emit("error", err_out);
        return false;
    }

    fs::remove_all(new_rel_dir, ec);
    if (payload_root != stage_dir) {
        fs::rename(payload_root, new_rel_dir, ec);
        fs::remove_all(stage_dir, ec);
    } else {
        fs::rename(stage_dir, new_rel_dir, ec);
    }
    if (ec) {
        err_out = "Failed to move release directory into place: " + ec.message();
        emit("error", err_out);
        return false;
    }

    // Ensure executable permissions
    chmod((new_rel_dir / "valinor-launcher").c_str(), 0755);
    if (fs::exists(new_rel_dir / "llama-server", ec)) {
        chmod((new_rel_dir / "llama-server").c_str(), 0755);
    }
    if (fs::exists(new_rel_dir / "valinor-memd", ec)) {
        chmod((new_rel_dir / "valinor-memd").c_str(), 0755);
    }

    // Record current -> previous before atomically flipping current
    fs::path cur_link  = data_dir / "current";
    fs::path prev_link = data_dir / "previous";
    if (fs::is_symlink(cur_link, ec)) {
        fs::path old_target = fs::read_symlink(cur_link, ec);
        if (!old_target.empty() && old_target != new_rel_dir) {
            fs::path prev_tmp = data_dir / ".previous.tmp";
            fs::remove(prev_tmp, ec);
            fs::create_directory_symlink(old_target, prev_tmp, ec);
            fs::rename(prev_tmp, prev_link, ec);
        }
    } else {
        // Running from a non-symlinked dir; record our current exe dir as previous
        fs::path prev_tmp = data_dir / ".previous.tmp";
        fs::remove(prev_tmp, ec);
        fs::create_directory_symlink(fs::path(valinor_get_exe_dir()), prev_tmp, ec);
        fs::rename(prev_tmp, prev_link, ec);
    }

    fs::path cur_tmp = data_dir / ".current.tmp";
    fs::remove(cur_tmp, ec);
    fs::create_directory_symlink(new_rel_dir, cur_tmp, ec);
    fs::rename(cur_tmp, cur_link, ec);
    if (ec) {
        err_out = "Failed to atomically swap current symlink: " + ec.message();
        emit("error", err_out);
        return false;
    }

    fs::remove(archive_path, ec);
    emit("restarting", "Updated to " + ver_id + ". Relaunching...");

    // Spawn new launcher detached and exit cleanly
    std::string new_exe = (cur_link / "valinor-launcher").string();
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        usleep(350000);
        execl(new_exe.c_str(), new_exe.c_str(), (char *) nullptr);
        _exit(127);
    }
    should_exit_out = true;
    return true;
#endif
}

bool valinor_trigger_rollback(
    std::function<void()> stop_server_fn,
    bool & should_exit_out,
    std::string & err_out) {

    should_exit_out = false;
    if (!valinor_can_rollback()) {
        err_out = "No previous Valinor version available to roll back to.";
        return false;
    }
    if (stop_server_fn) {
        stop_server_fn();
    }

    std::error_code ec;
#if defined(_WIN32)
    fs::path app_dir     = fs::u8path(valinor_get_exe_dir());
    fs::path updates_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(updates_dir, ec);
    fs::path updater_src = app_dir / L"valinor-updater.exe";
    fs::path updater_run = updates_dir / L"valinor-updater-run.exe";
    fs::copy_file(updater_src, updater_run, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        err_out = "Failed to stage valinor-updater.exe for rollback: " + ec.message();
        return false;
    }
    DWORD pid = GetCurrentProcessId();
    std::wstring cmd = L"\"" + updater_run.wstring() + L"\" --rollback"
        + L" --wait-pid " + std::to_wstring(pid)
        + L" --app-dir \"" + app_dir.wstring() + L"\""
        + L" --relaunch \"" + (app_dir / L"valinor-launcher.exe").wstring() + L"\"";

    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP, nullptr, updates_dir.wstring().c_str(), &si, &pi)) {
        err_out = "Failed to launch rollback helper";
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    should_exit_out = true;
    return true;
#else
    fs::path data_dir  = fs::path(valinor_get_data_dir());
    fs::path cur_link  = data_dir / "current";
    fs::path prev_link = data_dir / "previous";
    fs::path prev_tgt  = fs::read_symlink(prev_link, ec);
    if (prev_tgt.empty() || !fs::is_regular_file(prev_tgt / "valinor-launcher", ec)) {
        err_out = "Previous release target is invalid";
        return false;
    }
    fs::path old_cur = fs::is_symlink(cur_link, ec) ? fs::read_symlink(cur_link, ec) : fs::path{};

    fs::path cur_tmp = data_dir / ".current.tmp";
    fs::remove(cur_tmp, ec);
    fs::create_directory_symlink(prev_tgt, cur_tmp, ec);
    fs::rename(cur_tmp, cur_link, ec);

    if (!old_cur.empty() && old_cur != prev_tgt) {
        fs::path prev_tmp = data_dir / ".previous.tmp";
        fs::remove(prev_tmp, ec);
        fs::create_directory_symlink(old_cur, prev_tmp, ec);
        fs::rename(prev_tmp, prev_link, ec);
    }

    std::string exe = (cur_link / "valinor-launcher").string();
    pid_t pid = fork();
    if (pid == 0) {
        setsid();
        usleep(350000);
        execl(exe.c_str(), exe.c_str(), (char *) nullptr);
        _exit(127);
    }
    should_exit_out = true;
    return true;
#endif
}

std::string valinor_therock_tarball_url(const std::string & gpu_family) {
    std::string fam = gpu_family;
    if (fam != "gfx103X" && fam != "gfx110X" && fam != "gfx120X") {
        fam = "gfx110X";
    }
#if defined(_WIN32)
    return "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-" + fam + "-all-10.2.0.tar.gz";
#else
    return "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-" + fam + "-all-10.2.0.tar.gz";
#endif
}

bool valinor_download_and_extract_therock(
    const std::string & gpu_family,
    const std::string & target_dir,
    std::function<void(const ValinorUpdateState &)> on_state,
    std::atomic<bool> * cancel_flag,
    std::string & installed_rocm_dir_out,
    std::string & err_out) {

    auto emit = [&](const std::string & phase, const std::string & msg, uint64_t dl = 0, uint64_t tot = 0, double spd = 0.0) {
        if (on_state) on_state({ phase, msg, dl, tot, spd });
    };

    const std::string url = valinor_therock_tarball_url(gpu_family);
    std::error_code ec;
    fs::path dst_root = target_dir.empty()
        ? (fs::u8path(valinor_get_data_dir()) / "rocm-10.2")
        : fs::u8path(target_dir);
    fs::path dl_dir = fs::u8path(valinor_get_data_dir()) / "updates";
    fs::create_directories(dl_dir, ec);
    fs::create_directories(dst_root, ec);

    fs::path tarball = dl_dir / ("therock-" + gpu_family + "-10.2.0.tar.gz");
    emit("downloading", "Downloading AMD ROCm 10.2 (" + gpu_family + ")...");
    bool ok = valinor_http_download(
        url,
        tarball.u8string(),
        {},
        [&](const ValinorDownloadProgress & p) {
            emit("downloading", "Downloading AMD ROCm 10.2 (" + gpu_family + ")...", p.downloaded_bytes, p.total_bytes, p.speed_bps);
        },
        cancel_flag,
        err_out);
    if (!ok) {
        emit("error", err_out);
        return false;
    }

    emit("applying", "Extracting AMD ROCm 10.2 runtime (this may take 1-2 minutes)...");
#if defined(_WIN32)
    // Windows 10/11 includes bsdtar (tar.exe) natively
    std::wstring cmd = L"tar.exe -xzf \"" + tarball.wstring() + L"\" -C \"" + dst_root.wstring() + L"\"";
    int rc = run_hidden_command_win(cmd);
    if (rc != 0) {
        err_out = "tar.exe extraction failed (exit code " + std::to_string(rc) + ")";
        emit("error", err_out);
        return false;
    }
#else
    std::string cmd = "tar -xzf " + sh_quote(tarball.string()) + " -C " + sh_quote(dst_root.string());
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        err_out = "tar extraction failed (exit code " + std::to_string(rc) + ")";
        emit("error", err_out);
        return false;
    }
#endif

    fs::remove(tarball, ec);
    installed_rocm_dir_out = dst_root.u8string();
    emit("done", "AMD ROCm 10.2 installed to " + installed_rocm_dir_out);
    return true;
}

json valinor_update_info_to_json(const ValinorUpdateInfo & info) {
    return json {
        { "checked",             info.checked },
        { "update_available",    info.update_available },
        { "channel",             info.channel },
        { "repo",                info.repo },
        { "current_commit",      info.current_commit },
        { "current_short_commit", info.current_commit.size() > 9 ? info.current_commit.substr(0, 9) : info.current_commit },
        { "current_date",        info.current_date },
        { "remote_tag",          info.remote_tag },
        { "remote_commit",       info.remote_commit },
        { "remote_short_commit", info.remote_short_commit },
        { "remote_built_at",     info.remote_built_at },
        { "notes",               info.notes },
        { "asset_filename",      info.asset_filename },
        { "asset_url",           info.asset_url },
        { "asset_sha256",        info.asset_sha256 },
        { "asset_size",          info.asset_size },
        { "can_rollback",        info.can_rollback },
        { "error",               info.error },
    };
}

json valinor_update_state_to_json(const ValinorUpdateState & st) {
    return json {
        { "phase",            st.phase },
        { "message",          st.message },
        { "downloaded_bytes", st.downloaded_bytes },
        { "total_bytes",      st.total_bytes },
        { "speed_bps",        st.speed_bps },
    };
}
