// Valinor Windows Self-Update & Rollback Helper (valinor-updater.exe)
// Tiny zero-DLL Win32 helper launched detached by valinor-launcher.exe:
//   1. Waits for the launcher PID to exit (releasing file locks on .exe/.dll)
//   2. Extracts the verified release archive into <app-dir>.new (via built-in tar.exe)
//   3. Moves <app-dir> -> <app-dir>.prev (preserved for rollback) and <app-dir>.new -> <app-dir>
//   4. Restores <app-dir>.prev automatically if anything fails
//   5. Relaunches valinor-launcher.exe

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <shellapi.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

static void log_line(const fs::path & log_file, const std::string & msg) {
    std::ofstream ofs(log_file, std::ios::app);
    if (ofs.is_open()) {
        ofs << msg << "\n";
    }
}

static bool wait_for_pid_exit(DWORD pid, int timeout_ms) {
    if (pid == 0) return true;
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, pid);
    if (!h) return true; // already exited
    DWORD wr = WaitForSingleObject(h, (DWORD) timeout_ms);
    CloseHandle(h);
    return wr == WAIT_OBJECT_0;
}

static bool retry_rename(const fs::path & from, const fs::path & to, int retries = 25) {
    std::error_code ec;
    for (int i = 0; i < retries; ++i) {
        ec.clear();
        fs::rename(from, to, ec);
        if (!ec) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
}

static int run_hidden(const std::wstring & cmdline) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = cmdline;
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) code;
}

static void launch_detached(const fs::path & exe_path) {
    STARTUPINFOW si = {};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::wstring cmd = L"\"" + exe_path.wstring() + L"\"";
    if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE,
            DETACHED_PROCESS, nullptr, exe_path.parent_path().wstring().c_str(), &si, &pi)) {
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR * argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) return 1;

    bool do_apply    = false;
    bool do_rollback = false;
    DWORD wait_pid   = 0;
    fs::path app_dir;
    fs::path archive_path;
    fs::path relaunch_path;

    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--apply") {
            do_apply = true;
        } else if (a == L"--rollback") {
            do_rollback = true;
        } else if (a == L"--wait-pid" && i + 1 < argc) {
            wait_pid = (DWORD) std::wcstoul(argv[++i], nullptr, 10);
        } else if (a == L"--app-dir" && i + 1 < argc) {
            app_dir = fs::path(argv[++i]);
        } else if (a == L"--archive" && i + 1 < argc) {
            archive_path = fs::path(argv[++i]);
        } else if (a == L"--relaunch" && i + 1 < argc) {
            relaunch_path = fs::path(argv[++i]);
        }
    }
    LocalFree(argv);

    if (app_dir.empty()) {
        return 2;
    }

    fs::path log_file = app_dir.parent_path() / L"updates" / L"updater.log";
    std::error_code ec;
    fs::create_directories(log_file.parent_path(), ec);

    log_line(log_file, "=== Valinor Updater starting ===");
    wait_for_pid_exit(wait_pid, 15000);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    fs::path prev_dir = app_dir;
    prev_dir += L".prev";
    fs::path new_dir = app_dir;
    new_dir += L".new";

    if (do_rollback) {
        log_line(log_file, "Performing rollback...");
        if (!fs::is_directory(prev_dir, ec)) {
            log_line(log_file, "ERROR: prev_dir does not exist");
            return 3;
        }
        fs::path tmp_dir = app_dir;
        tmp_dir += L".rollback_tmp";
        fs::remove_all(tmp_dir, ec);
        if (!retry_rename(app_dir, tmp_dir)) {
            log_line(log_file, "ERROR: could not move current app_dir aside");
            return 4;
        }
        if (!retry_rename(prev_dir, app_dir)) {
            retry_rename(tmp_dir, app_dir);
            log_line(log_file, "ERROR: could not restore prev_dir");
            return 5;
        }
        retry_rename(tmp_dir, prev_dir);
        log_line(log_file, "Rollback succeeded; relaunching...");
        if (!relaunch_path.empty()) {
            launch_detached(relaunch_path);
        }
        return 0;
    }

    if (do_apply) {
        if (archive_path.empty() || !fs::is_regular_file(archive_path, ec)) {
            log_line(log_file, "ERROR: archive not found");
            return 6;
        }

        fs::remove_all(new_dir, ec);
        fs::create_directories(new_dir, ec);

        // Windows 10/11 built-in tar.exe extracts both .zip and .tar.gz natively
        std::wstring cmd = L"tar.exe -xf \"" + archive_path.wstring() + L"\" -C \"" + new_dir.wstring() + L"\"";
        int rc = run_hidden(cmd);
        if (rc != 0) {
            // Fallback to PowerShell Expand-Archive
            std::wstring ps = L"powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"Expand-Archive -Force -Path '"
                + archive_path.wstring() + L"' -DestinationPath '" + new_dir.wstring() + L"'\"";
            rc = run_hidden(ps);
        }
        if (rc != 0) {
            log_line(log_file, "ERROR: archive extraction failed");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path);
            return 7;
        }

        // Unwrap single top-level folder inside archive if present
        fs::path payload_dir = new_dir;
        if (!fs::is_regular_file(payload_dir / L"valinor-launcher.exe", ec)) {
            for (const auto & e : fs::directory_iterator(new_dir, ec)) {
                if (e.is_directory(ec) && fs::is_regular_file(e.path() / L"valinor-launcher.exe", ec)) {
                    payload_dir = e.path();
                    break;
                }
            }
        }
        if (!fs::is_regular_file(payload_dir / L"valinor-launcher.exe", ec)) {
            log_line(log_file, "ERROR: extracted archive missing valinor-launcher.exe");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path);
            return 8;
        }

        // Swap: delete old .prev -> move app_dir to .prev -> move payload_dir to app_dir
        fs::remove_all(prev_dir, ec);
        if (!retry_rename(app_dir, prev_dir)) {
            log_line(log_file, "ERROR: failed to move app_dir to .prev (file locked?)");
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path);
            return 9;
        }

        if (!retry_rename(payload_dir, app_dir)) {
            log_line(log_file, "ERROR: failed to move new payload to app_dir; restoring .prev");
            retry_rename(prev_dir, app_dir);
            fs::remove_all(new_dir, ec);
            if (!relaunch_path.empty()) launch_detached(relaunch_path);
            return 10;
        }

        if (payload_dir != new_dir) {
            fs::remove_all(new_dir, ec);
        }
        fs::remove(archive_path, ec);

        log_line(log_file, "Update applied cleanly! Relaunching...");
        if (!relaunch_path.empty()) {
            launch_detached(relaunch_path);
        }
        return 0;
    }

    return 0;
}

#else
int main() { return 0; }
#endif
