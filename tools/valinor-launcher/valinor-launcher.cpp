#include "valinor-autopilot.h"
#include "hw-monitor.h"
#include "log-parser.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <uxtheme.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Control IDs & Messages
// ============================================================================
enum ControlId : int {
    IDC_BTN_START_STOP   = 1001,
    IDC_BTN_OPEN_WEBUI   = 1002,
    IDC_BTN_COPY_CLI     = 1003,
    IDC_BTN_RESET_SAFE   = 1004,

    IDC_CMB_PROFILE      = 1051,
    IDC_BTN_PROF_SAVE    = 1052,
    IDC_BTN_PROF_DELETE  = 1053,

    IDC_EDIT_MODEL       = 1101,
    IDC_BTN_BROWSE_MODEL = 1102,
    IDC_BTN_CLEAR_MODEL  = 1103,

    IDC_EDIT_DRAFT       = 1111,
    IDC_BTN_BROWSE_DRAFT = 1112,
    IDC_BTN_CLEAR_DRAFT  = 1113,

    IDC_EDIT_VOCAB       = 1121,
    IDC_BTN_BROWSE_VOCAB = 1122,
    IDC_BTN_CLEAR_VOCAB  = 1123,

    IDC_EDIT_MMPROJ      = 1131,
    IDC_BTN_BROWSE_MMPRJ = 1132,
    IDC_BTN_CLEAR_MMPRJ  = 1133,

    IDC_CHK_AUTOPILOT    = 1201,
    IDC_CMB_CTX          = 1202,
    IDC_EDIT_NGL         = 1203,
    IDC_CMB_BATCH        = 1204,
    IDC_CMB_UBATCH       = 1205,
    IDC_CMB_CACHE_RAM    = 1206,
    IDC_CMB_KV_QUANT     = 1207,
    IDC_CMB_TOPOLOGY     = 1208,
    IDC_CMB_DRAFT_NMAX   = 1209,
    IDC_EDIT_HOST        = 1210,
    IDC_EDIT_PORT        = 1211,
    IDC_EDIT_EXTRA_ARGS  = 1212,
    IDC_LBL_PLAN_SUMMARY = 1213,
    IDC_CHK_PLE_RAM      = 1214,

    IDC_LIST_REQUESTS    = 1301,
    IDC_EDIT_LOG         = 1302,
    IDC_TELEMETRY_CANVAS = 1303,

    IDC_BTN_ROCM_BROWSE  = 1401,
    IDC_BTN_ROCM_INSTALL = 1402,
    IDC_BTN_ROCM_RECHECK = 1403,
};

constexpr UINT_PTR TIMER_TELEMETRY_ID  = 1;
constexpr UINT_PTR TIMER_UI_FLUSH_ID   = 2;
constexpr UINT     WM_APP_PROC_EXITED  = WM_APP + 10;
constexpr UINT     WM_APP_ROCM_PROMPT  = WM_APP + 11;

constexpr int         DEFAULT_SERVER_PORT = 18480;
constexpr const wchar_t * ROCM_WIN_INSTALL_URL = L"https://rocm.docs.amd.com/projects/install-on-windows/en/latest/";

// ============================================================================
// UTF-8 / UTF-16 & Path Helpers
// ============================================================================
static std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) {
        return L"";
    }
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return L"";
    }
    std::wstring out((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), out.data(), n);
    return out;
}

static std::string wide_to_utf8(const std::wstring & ws) {
    if (ws.empty()) {
        return "";
    }
    int n = WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int) ws.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) {
        return "";
    }
    std::string out((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws.c_str(), (int) ws.size(), out.data(), n, nullptr, nullptr);
    return out;
}

static std::wstring get_exe_dir_w() {
    wchar_t buf[MAX_PATH * 2] = {};
    DWORD len = GetModuleFileNameW(nullptr, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
    if (len == 0) {
        return L".";
    }
    return fs::path(buf).parent_path().wstring();
}

static fs::path get_config_dir_p() {
    wchar_t appdata[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, 0, appdata))) {
        fs::path dir = fs::path(appdata) / L"Valinor";
        std::error_code ec;
        fs::create_directories(dir, ec);
        return dir;
    }
    return fs::path(get_exe_dir_w());
}

static std::wstring get_ini_path_w() {
    wchar_t appdata[MAX_PATH] = {};
    if (SUCCEEDED(SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, 0, appdata))) {
        fs::path dir = fs::path(appdata) / L"Valinor";
        std::error_code ec;
        fs::create_directories(dir, ec);
        return (dir / L"launcher.ini").wstring();
    }
    return (fs::path(get_exe_dir_w()) / L"valinor-launcher.ini").wstring();
}

static fs::path get_profiles_dir_p() {
    fs::path dir = get_config_dir_p() / L"profiles";
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

static std::string current_hhmmss() {
    SYSTEMTIME st = {};
    GetLocalTime(&st);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02u:%02u:%02u", st.wHour, st.wMinute, st.wSecond);
    return buf;
}

static std::string quote_cli_arg(const std::string & arg) {
    if (arg.empty()) {
        return "\"\"";
    }
    if (arg.find_first_of(" \t\"") == std::string::npos) {
        return arg;
    }
    std::string out = "\"";
    for (char c : arg) {
        if (c == '"') {
            out += "\\\"";
        } else {
            out += c;
        }
    }
    out += "\"";
    return out;
}

static std::string trim_copy(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

// ============================================================================
// ROCm DLL Path Auto-Discovery (Runs BEFORE Delay-Loading llama-common.dll!)
// ============================================================================
static std::wstring read_reg_env_str(HKEY root, const wchar_t * subkey, const wchar_t * name) {
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD sz = sizeof(buf);
    DWORD type = 0;
    if (RegGetValueW(root, subkey, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ, &type, buf, &sz) == ERROR_SUCCESS && buf[0]) {
        return buf;
    }
    return L"";
}

static std::vector<std::wstring> setup_rocm_dll_paths(const std::wstring & manual_dir = L"", bool include_auto_discovery = true) {
    std::vector<std::wstring> candidates;
    std::error_code ec;

    auto add_rocm_root = [&](const fs::path & root) {
        if (root.empty()) {
            return;
        }
        candidates.push_back((root / L"bin").wstring());
        candidates.push_back(root.wstring());
        const fs::path parent = root.parent_path();
        if (!parent.empty()) {
            candidates.push_back((parent / L"_rocm_sdk_core" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_devel" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_libraries" / L"bin").wstring());
            // Also handle user picking "...\ROCm\6.2\bin" directly
            if (_wcsicmp(root.filename().c_str(), L"bin") == 0) {
                const fs::path grand = parent.parent_path();
                if (!grand.empty()) {
                    candidates.push_back((grand / L"_rocm_sdk_core" / L"bin").wstring());
                    candidates.push_back((grand / L"_rocm_sdk_devel" / L"bin").wstring());
                    candidates.push_back((grand / L"_rocm_sdk_libraries" / L"bin").wstring());
                }
            }
        }
    };

    if (!manual_dir.empty()) {
        add_rocm_root(fs::path(manual_dir));
    }

    const fs::path exe_dir = fs::path(get_exe_dir_w());
    candidates.push_back(exe_dir.wstring());

    if (include_auto_discovery) {
        // 1. Optional custom ROCm dir saved in launcher.ini
        {
            wchar_t buf[MAX_PATH * 2] = {};
            GetPrivateProfileStringW(L"Paths", L"RocmDir", L"", buf, (DWORD) (sizeof(buf) / sizeof(buf[0])), get_ini_path_w().c_str());
            if (buf[0]) {
                add_rocm_root(fs::path(buf));
            }
        }

        // 2. Process & fresh Windows Registry environment variables (ROCM_PATH / HIP_PATH)
        //    Reading registry too lets "Re-check" detect a brand-new ROCm install without restarting.
        for (const wchar_t * env_name : { L"ROCM_PATH", L"HIP_PATH" }) {
            wchar_t buf[MAX_PATH * 2] = {};
            DWORD n = GetEnvironmentVariableW(env_name, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
            if (n > 0 && n < MAX_PATH * 2) {
                add_rocm_root(fs::path(buf));
            }
            const std::wstring sys_val = read_reg_env_str(
                HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", env_name);
            if (!sys_val.empty()) {
                add_rocm_root(fs::path(sys_val));
            }
            const std::wstring usr_val = read_reg_env_str(HKEY_CURRENT_USER, L"Environment", env_name);
            if (!usr_val.empty()) {
                add_rocm_root(fs::path(usr_val));
            }
        }

        // 3. Standard AMD ROCm Windows install directory
        {
            fs::path amd_rocm(L"C:\\Program Files\\AMD\\ROCm");
            if (fs::is_directory(amd_rocm, ec)) {
                std::vector<fs::path> versions;
                for (const auto & entry : fs::directory_iterator(amd_rocm, ec)) {
                    if (entry.is_directory(ec)) {
                        versions.push_back(entry.path());
                    }
                }
                std::sort(versions.rbegin(), versions.rend());
                for (const auto & v : versions) {
                    add_rocm_root(v);
                }
            }
        }

        // 4. Build-time ROCm hint root (e.g. TheRock Python wheel SDK on dev machines)
#ifdef VALINOR_ROCM_HINT_ROOT
        {
            const std::wstring hint = utf8_to_wide(VALINOR_ROCM_HINT_ROOT);
            if (!hint.empty()) {
                add_rocm_root(fs::path(hint));
            }
        }
#endif
    }

    // Deduplicate existing directories and prepend to PATH
    std::vector<std::wstring> added;
    for (const auto & c : candidates) {
        if (c.empty() || !fs::is_directory(c, ec)) {
            continue;
        }
        std::wstring norm = fs::weakly_canonical(c, ec).wstring();
        if (norm.empty()) {
            norm = c;
        }
        bool dup = false;
        for (const auto & a : added) {
            if (_wcsicmp(a.c_str(), norm.c_str()) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            added.push_back(norm);
        }
    }

    if (!added.empty()) {
        std::wstring prefix;
        for (const auto & d : added) {
            prefix += d;
            prefix += L";";
        }
        DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        std::wstring cur_path;
        if (need > 0) {
            cur_path.resize(need);
            DWORD got = GetEnvironmentVariableW(L"PATH", cur_path.data(), need);
            cur_path.resize(got);
        }
        std::wstring next_path = prefix + cur_path;
        SetEnvironmentVariableW(L"PATH", next_path.c_str());
    }
    return added;
}

static bool ensure_llama_common_available(std::string & err_out) {
    HMODULE hm = LoadLibraryW(L"llama-common.dll");
    if (!hm) {
        DWORD e = GetLastError();
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "Could not load ROCm / llama-common.dll (Win32 error %lu). "
            "Select your ROCm folder (containing bin\\amdhip64*.dll) or install AMD ROCm for Windows.",
            (unsigned long) e);
        err_out = buf;
        return false;
    }
    // Keep loaded for the process lifetime so delay-loaded calls succeed cleanly.
    return true;
}

static bool browse_folder(HWND owner, const wchar_t * title, std::wstring & out_dir) {
    // Prefer modern Vista+ IFileOpenDialog with FOS_PICKFOLDERS
    IFileOpenDialog * dlg = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_IFileOpenDialog, (void **) &dlg);
    if (SUCCEEDED(hr) && dlg) {
        DWORD opts = 0;
        if (SUCCEEDED(dlg->GetOptions(&opts))) {
            dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM);
        }
        dlg->SetTitle(title);
        if (SUCCEEDED(dlg->Show(owner))) {
            IShellItem * item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item)) && item) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                    out_dir = path;
                    CoTaskMemFree(path);
                    item->Release();
                    dlg->Release();
                    return true;
                }
                item->Release();
            }
        }
        dlg->Release();
        return false;
    }

    // Fallback to SHBrowseForFolderW if COM dialog is unavailable
    BROWSEINFOW bi = {};
    bi.hwndOwner = owner;
    bi.lpszTitle = title;
    bi.ulFlags   = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
    PIDLIST_ABSOLUTE pidl = SHBrowseForFolderW(&bi);
    if (pidl) {
        wchar_t path[MAX_PATH * 2] = {};
        bool ok = SHGetPathFromIDListW(pidl, path) != FALSE;
        CoTaskMemFree(pidl);
        if (ok && path[0]) {
            out_dir = path;
            return true;
        }
    }
    return false;
}

// Try to locate a matching draft-vocab .bin file (e.g. data/draft-vocab/en-fr.bin for Qwen4 DFlash2)
static std::string discover_default_draft_vocab(
        const valinor_plan & plan,
        const std::string & model_path,
        const std::string & draft_path) {
    if (!plan.spec_vocab_path.empty()) {
        return plan.spec_vocab_path;
    }
    if (draft_path.empty()) {
        return "";
    }
    const bool is_dflash = (plan.model.draft_kind == VALINOR_DRAFT_DFLASH2 ||
                            plan.model.draft_kind == VALINOR_DRAFT_DSPINE);
    if (!is_dflash) {
        return "";
    }
    std::error_code ec;
    const char * fname = nullptr;
    if (plan.model.arch == "nemochonk") {
        fname = "nemochonk-en65k.bin";
    } else if (plan.model.arch == "qwen4exp") {
        fname = "en-fr.bin";
    } else {
        return "";
    }

    std::vector<fs::path> search_dirs;
    search_dirs.push_back(fs::path(draft_path).parent_path());
    if (!model_path.empty()) {
        search_dirs.push_back(fs::path(model_path).parent_path());
    }
    fs::path p = fs::path(get_exe_dir_w());
    for (int depth = 0; depth < 4 && !p.empty(); ++depth) {
        search_dirs.push_back(p / "data" / "draft-vocab");
        search_dirs.push_back(p / "draft-vocab");
        p = p.parent_path();
    }
    for (const auto & dir : search_dirs) {
        fs::path cand = dir / fname;
        if (fs::is_regular_file(cand, ec)) {
            return cand.string();
        }
    }
    return "";
}

// ============================================================================
// Launcher Configuration & Application State
// ============================================================================
struct LauncherConfig {
    std::string model_path;
    std::string draft_path;
    std::string vocab_path;
    std::string mmproj_path;

    bool        autopilot   = true;
    int         ple_ram     = 0;             // 0=Auto (Autopilot), 1=Force RAM (LLAMA_PLE_RAM=1), 2=Force Disk (LLAMA_PLE_RAM=0)
    int         n_ctx       = 65536;
    int         n_batch     = 8192;
    int         n_ubatch    = 8192;
    int         cache_ram   = 1024;
    int         n_gpu_layers = 99;
    std::string kv_preset   = "q8_0 / q4_0"; // "q8_0 / q4_0", "q8_0 / q8_0", "f16 / f16"
    int         topology    = 0;             // 0=Auto, 1=Single GPU, 2=Dual-GPU TP=2, 3=Same-GPU TP=2
    std::string draft_nmax  = "Auto";        // "Auto", "7", "5", "4", "0"
    std::string host        = "127.0.0.1";
    int         port        = DEFAULT_SERVER_PORT;
    std::string extra_args;
};

struct SavedProfileEntry {
    std::string  name;
    std::wstring file_path;
};

struct LauncherApp {
    HWND hwnd = nullptr;
    HINSTANCE hinst = nullptr;

    // ROCm availability state
    bool        rocm_available   = false;
    bool        simulate_no_rocm = false;
    bool        suppress_prompt  = false;
    std::string rocm_error;

    // Fonts & Brushes
    HFONT font_ui       = nullptr;
    HFONT font_ui_bold  = nullptr;
    HFONT font_title    = nullptr;
    HFONT font_kpi      = nullptr;
    HFONT font_mono     = nullptr;
    HFONT font_small    = nullptr;
    HBRUSH brush_bg     = nullptr;
    HBRUSH brush_card   = nullptr;

    // Controls
    HWND btn_start_stop   = nullptr;
    HWND btn_open_webui   = nullptr;
    HWND btn_copy_cli     = nullptr;
    HWND btn_reset_safe   = nullptr;

    // ROCm-not-found alert banner buttons (shown only when !rocm_available)
    HWND btn_rocm_browse  = nullptr;
    HWND btn_rocm_install = nullptr;
    HWND btn_rocm_recheck = nullptr;

    // Config Profiles bar
    HWND lbl_profile     = nullptr;
    HWND cmb_profile     = nullptr;
    HWND btn_prof_save   = nullptr;
    HWND btn_prof_del    = nullptr;

    HWND grp_files       = nullptr;
    HWND lbl_model       = nullptr, edit_model = nullptr, btn_browse_model = nullptr, btn_clear_model = nullptr;
    HWND lbl_draft       = nullptr, edit_draft = nullptr, btn_browse_draft = nullptr, btn_clear_draft = nullptr;
    HWND lbl_vocab       = nullptr, edit_vocab = nullptr, btn_browse_vocab = nullptr, btn_clear_vocab = nullptr;
    HWND lbl_mmproj      = nullptr, edit_mmproj = nullptr, btn_browse_mmproj = nullptr, btn_clear_mmproj = nullptr;

    HWND grp_cfg         = nullptr;
    HWND chk_autopilot   = nullptr;
    HWND chk_ple_ram     = nullptr;
    HWND lbl_ctx         = nullptr, cmb_ctx       = nullptr;
    HWND lbl_ngl         = nullptr, edit_ngl      = nullptr;
    HWND lbl_batch       = nullptr, cmb_batch     = nullptr;
    HWND lbl_ubatch      = nullptr, cmb_ubatch    = nullptr;
    HWND lbl_cache_ram   = nullptr, cmb_cache_ram = nullptr;
    HWND lbl_kv          = nullptr, cmb_kv        = nullptr;
    HWND lbl_topo        = nullptr, cmb_topo      = nullptr;
    HWND lbl_nmax        = nullptr, cmb_nmax      = nullptr;
    HWND lbl_host        = nullptr, edit_host     = nullptr;
    HWND lbl_port        = nullptr, edit_port     = nullptr;
    HWND lbl_extra       = nullptr, edit_extra    = nullptr;
    HWND lbl_plan        = nullptr;

    HWND canvas_telem    = nullptr;
    HWND lbl_recent      = nullptr;
    HWND list_requests   = nullptr;
    HWND lbl_log         = nullptr;
    HWND edit_log        = nullptr;

    // State
    int dpi = 96;
    bool updating_ui = false;

    valinor_hw_snapshot hw_snap;
    valinor_plan        current_plan;
    LauncherConfig      cfg;
    std::string         active_profile;
    std::vector<SavedProfileEntry> profiles;

    ValinorHwMonitor   hw_mon;
    ValinorHwTelemetry hw_telem;

    // Child process & pipe reader
    HANDLE             h_job       = nullptr;
    HANDLE             h_proc      = nullptr;
    HANDLE             h_pipe_read = nullptr;
    std::thread        reader_thread;
    std::atomic<bool>  server_running{ false };

    // Shared log & telemetry state (guarded by mu)
    std::mutex               mu;
    ValinorLogState           log_state;
    std::deque<std::string>  pending_log_lines;
    bool                     telemetry_dirty = true;
    bool                     requests_dirty  = true;

    int s(int px) const {
        return MulDiv(px, dpi, 96);
    }
};

static LauncherApp * g_app = nullptr;

// ============================================================================
// UI Helpers
// ============================================================================
static std::string get_ctrl_text(HWND h) {
    if (!h) {
        return "";
    }
    int len = GetWindowTextLengthW(h);
    if (len <= 0) {
        return "";
    }
    std::wstring buf((size_t) len + 1, L'\0');
    GetWindowTextW(h, buf.data(), len + 1);
    buf.resize((size_t) len);
    return wide_to_utf8(buf);
}

static void set_ctrl_text(HWND h, const std::string & s) {
    if (!h) {
        return;
    }
    std::wstring ws = utf8_to_wide(s);
    SetWindowTextW(h, ws.c_str());
}

static void set_combo_text_or_select(HWND cmb, const std::string & val) {
    if (!cmb) {
        return;
    }
    std::wstring wval = utf8_to_wide(val);
    LRESULT idx = SendMessageW(cmb, CB_FINDSTRINGEXACT, (WPARAM) -1, (LPARAM) wval.c_str());
    if (idx != CB_ERR) {
        SendMessageW(cmb, CB_SETCURSEL, (WPARAM) idx, 0);
    } else {
        SetWindowTextW(cmb, wval.c_str());
    }
    // Clear blue edit-box selection highlight on CBS_DROPDOWN controls
    SendMessageW(cmb, CB_SETEDITSEL, 0, MAKELPARAM(-1, 0));
}

static bool browse_file(HWND owner, const wchar_t * title, const wchar_t * filter, std::string & inout_path) {
    wchar_t file_buf[MAX_PATH * 4] = {};
    if (!inout_path.empty()) {
        std::wstring cur = utf8_to_wide(inout_path);
        wcsncpy_s(file_buf, cur.c_str(), _TRUNCATE);
    }

    std::wstring init_dir;
    if (!inout_path.empty()) {
        std::error_code ec;
        fs::path p(utf8_to_wide(inout_path));
        if (fs::is_directory(p.parent_path(), ec)) {
            init_dir = p.parent_path().wstring();
        }
    }

    OPENFILENAMEW ofn = {};
    ofn.lStructSize     = sizeof(ofn);
    ofn.hwndOwner       = owner;
    ofn.lpstrFilter     = filter;
    ofn.lpstrFile       = file_buf;
    ofn.nMaxFile        = (DWORD) (sizeof(file_buf) / sizeof(file_buf[0]));
    ofn.lpstrTitle      = title;
    ofn.lpstrInitialDir = init_dir.empty() ? nullptr : init_dir.c_str();
    ofn.Flags           = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&ofn)) {
        inout_path = wide_to_utf8(file_buf);
        return true;
    }
    return false;
}

// ============================================================================
// Safe Hardware Defaults Computation (Backed by valinor-autopilot!)
// ============================================================================
static std::string describe_hardware_banner(const LauncherApp & app) {
    const auto & hw    = app.hw_snap;
    const auto & telem = app.hw_telem;
    std::ostringstream oss;
    if (telem.has_gpu) {
        oss << telem.primary_gpu.name;
    } else {
        oss << "AMD GPU";
    }
    if (app.rocm_available && hw.probed) {
        int free_dgpus = 0;
        for (const auto & g : hw.gpus) {
            if (g.is_discrete || g.is_unified) {
                if (free_dgpus == 0) {
                    char archbuf[64];
                    const uint32_t major = g.gfx_target_version / 10000;
                    const uint32_t minor = (g.gfx_target_version / 100) % 100;
                    const uint32_t step  = g.gfx_target_version % 100;
                    std::snprintf(archbuf, sizeof(archbuf), " (%s gfx%u%u%x, %.1f GiB)",
                        valinor_gpu_arch_name(g.arch), major, minor, step,
                        (double) g.vram_total_mib / 1024.0);
                    oss << archbuf;
                }
                ++free_dgpus;
            }
        }
        if (free_dgpus > 1) {
            oss << " [+" << (free_dgpus - 1) << " GPU]";
        }
        char rambuf[64];
        std::snprintf(rambuf, sizeof(rambuf), "  |  %.1f GiB RAM  |  Windows",
                      (double) hw.ram_total_mib / 1024.0);
        oss << rambuf;
    } else {
        if (telem.has_gpu && telem.primary_gpu.vram_total_mib > 0) {
            char vbuf[48];
            std::snprintf(vbuf, sizeof(vbuf), " (%.1f GiB)", (double) telem.primary_gpu.vram_total_mib / 1024.0);
            oss << vbuf;
        }
        char rambuf[96];
        std::snprintf(rambuf, sizeof(rambuf), "  |  %.1f GiB RAM  |  ROCm runtime not detected",
                      (double) telem.ram_total_mib / 1024.0);
        oss << rambuf;
    }
    return oss.str();
}

static void apply_vram_ram_baseline_defaults(LauncherConfig & cfg, uint64_t vram_tot_mib, uint64_t vram_free_mib, uint64_t ram_avail_mib) {
    if (vram_tot_mib >= 20000 && vram_free_mib >= 14336) {
        cfg.n_ctx    = 262144;
        cfg.n_batch  = 16384;
        cfg.n_ubatch = 16384;
    } else if (vram_tot_mib >= 15000 && vram_free_mib >= 11264) {
        cfg.n_ctx    = (vram_free_mib >= 14336) ? 131072 : 65536;
        cfg.n_batch  = 8192;
        cfg.n_ubatch = 8192;
    } else if (vram_tot_mib >= 10000) {
        cfg.n_ctx    = 32768;
        cfg.n_batch  = 4096;
        cfg.n_ubatch = 4096;
    } else {
        cfg.n_ctx    = 16384;
        cfg.n_batch  = 2048;
        cfg.n_ubatch = 2048;
    }
    cfg.cache_ram    = (ram_avail_mib >= 48000) ? 4096
                     : (ram_avail_mib >= 24000) ? 1024 : 0;
    cfg.n_gpu_layers = 99;
    cfg.kv_preset    = "q8_0 / q4_0";
    cfg.draft_nmax   = "Auto";
}

static void compute_safe_defaults_from_hw(LauncherApp & app, bool overwrite_fields) {
    if (!app.rocm_available) {
        // ROCm / llama-common.dll unavailable: never trigger delay-load; compute safe baselines from WDDM telemetry!
        app.hw_snap      = valinor_hw_snapshot{};
        app.current_plan = valinor_plan{};
        if (overwrite_fields) {
            const uint64_t vtot  = app.hw_telem.has_gpu ? app.hw_telem.primary_gpu.vram_total_mib : 0;
            const uint64_t vused = app.hw_telem.has_gpu ? app.hw_telem.primary_gpu.vram_used_mib  : 0;
            const uint64_t vfree = (vtot > vused) ? (vtot - vused) : 0;
            apply_vram_ram_baseline_defaults(app.cfg, vtot, vfree, app.hw_telem.ram_avail_mib);
        }
        return;
    }

    app.hw_snap = valinor_probe_hw();

    valinor_model_snapshot msnap;
    if (!app.cfg.model_path.empty()) {
        msnap = valinor_probe_model(app.cfg.model_path, app.cfg.draft_path);
        if (!app.cfg.mmproj_path.empty()) {
            msnap.mmproj_path = app.cfg.mmproj_path;
            std::error_code ec;
            if (fs::is_regular_file(app.cfg.mmproj_path, ec)) {
                msnap.mmproj_bytes = (uint64_t) fs::file_size(app.cfg.mmproj_path, ec);
            }
        }
    }

    valinor_user_overrides ov;
    ov.model_path  = app.cfg.model_path;
    ov.draft_path  = app.cfg.draft_path;
    ov.mmproj_path = app.cfg.mmproj_path;
    if (!overwrite_fields && app.cfg.n_ctx > 0) {
        ov.ctx_explicit = true;
        ov.ctx_value    = app.cfg.n_ctx;
    }
    if (!overwrite_fields && app.cfg.cache_ram >= 0) {
        ov.cache_ram_explicit = true;
        ov.cache_ram_value    = app.cfg.cache_ram;
    }
    if (app.cfg.ple_ram == 1) {
        ov.ple_ram_env_explicit = true;
        ov.ple_ram_env_value    = true;
    } else if (app.cfg.ple_ram == 2) {
        ov.ple_ram_env_explicit = true;
        ov.ple_ram_env_value    = false;
    }
    if (app.cfg.topology == 1) {
        ov.tp_explicit = true;
        ov.tp_value    = false;
    } else if (app.cfg.topology == 2) {
        ov.tp_explicit = true;
        ov.tp_value    = true;
    } else if (app.cfg.topology == 3) {
        ov.tp_explicit          = true;
        ov.tp_value             = true;
        ov.tp_same_gpu_explicit = true;
    }

    app.current_plan = valinor_compute_plan(app.hw_snap, msnap, ov);

    if (overwrite_fields) {
        if (app.current_plan.active) {
            app.cfg.n_ctx       = app.current_plan.n_ctx > 0 ? app.current_plan.n_ctx : 65536;
            app.cfg.n_batch     = app.current_plan.n_batch > 0 ? app.current_plan.n_batch : 8192;
            app.cfg.n_ubatch    = app.current_plan.n_ubatch > 0 ? app.current_plan.n_ubatch : app.cfg.n_batch;
            app.cfg.cache_ram   = app.current_plan.cache_ram_mib;
            app.cfg.n_gpu_layers = app.current_plan.n_gpu_layers >= 0 ? app.current_plan.n_gpu_layers : 99;
            app.cfg.kv_preset   = "q8_0 / q4_0";
            if (app.current_plan.spec_n_max > 0) {
                app.cfg.draft_nmax = std::to_string(app.current_plan.spec_n_max);
            } else {
                app.cfg.draft_nmax = "Auto";
            }
            if (app.cfg.vocab_path.empty() && !app.cfg.draft_path.empty()) {
                app.cfg.vocab_path = discover_default_draft_vocab(app.current_plan, app.cfg.model_path, app.cfg.draft_path);
            }
        } else {
            uint64_t best_vram_free = 0;
            uint64_t best_vram_tot  = 0;
            for (const auto & g : app.hw_snap.gpus) {
                if ((g.is_discrete || g.is_unified) && g.vram_free_mib > best_vram_free) {
                    best_vram_free = g.vram_free_mib;
                    best_vram_tot  = g.vram_total_mib;
                }
            }
            apply_vram_ram_baseline_defaults(app.cfg, best_vram_tot, best_vram_free, app.hw_snap.ram_avail_mib);
        }
    }
}

static std::string format_plan_strip(const LauncherApp & app) {
    if (!app.rocm_available) {
        return "ROCm runtime not detected - select a ROCm folder or install AMD ROCm to enable Autopilot & launch.";
    }
    const auto & p = app.current_plan;
    if (p.active) {
        std::ostringstream oss;
        if (p.same_gpu_tp) {
            oss << "Safe Plan: Same-GPU TP=2 (diag)";
        } else if (p.use_tp) {
            oss << "Safe Plan: Dual-GPU TP=2 (" << p.tp_expert_pct0 << "/" << (100 - p.tp_expert_pct0) << ")";
        } else {
            oss << "Safe Plan: Single-GPU";
            if (p.set_hip_visible) {
                oss << " (HIP=" << p.hip_visible_value << ")";
            }
        }
        oss << "  |  " << p.model.arch
            << " (exp " << (int) ((double) p.model.expert_bytes / (1024.0 * 1024.0 * 1024.0) + 0.5) << "G";
        if (p.model.ple_bytes > 0) {
            oss << ", ple " << (int) ((double) p.model.ple_bytes / (1024.0 * 1024.0 * 1024.0) + 0.5) << "G";
        }
        oss << ", dense " << (int) ((double) p.model.dense_bytes / (1024.0 * 1024.0 * 1024.0) + 0.5) << "G)";
        oss << "  |  " << p.host_tier_desc;
        if (p.has_ple) {
            oss << "  |  PLE=" << (p.ple_in_ram ? "RAM" : "disk");
        }
        if (p.model.draft_kind != VALINOR_DRAFT_NONE) {
            oss << "  |  draft=" << valinor_draft_kind_name(p.model.draft_kind);
        }
        if (p.kv_host_sparse) {
            oss << "  |  kv-host";
        }
        if (p.spec_prefill_evict_tokens > 0) {
            oss << "  |  spec-evict";
        }
        if (p.mmproj_lazy_gpu) {
            oss << "  |  mmproj=lazy";
        }
        if (!p.warnings.empty()) {
            oss << "  |  WARN: " << p.warnings[0];
        }
        return oss.str();
    }
    if (app.cfg.model_path.empty()) {
        return "Select a GGUF model to auto-compute hardware-safe defaults (Autopilot ready).";
    }
    return "Generic / Fallback Plan: " + p.skip_reason;
}

// ============================================================================
// CLI & Environment Builder
// ============================================================================
struct LaunchSpec {
    std::string server_exe;
    std::vector<std::string> args;
    std::vector<std::pair<std::string, std::string>> env_overrides;
};

static void split_extra_args(const std::string & raw, std::vector<std::string> & out) {
    std::string cur;
    bool in_quote = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (c == '"') {
            in_quote = !in_quote;
        } else if (!in_quote && (c == ' ' || c == '\t')) {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) {
        out.push_back(cur);
    }
}

static LaunchSpec build_launch_spec(const LauncherApp & app) {
    LaunchSpec spec;
    spec.server_exe = (fs::path(get_exe_dir_w()) / "llama-server.exe").string();

    const auto & c = app.cfg;
    spec.args.push_back("-m");
    spec.args.push_back(c.model_path);

    if (!c.draft_path.empty()) {
        spec.args.push_back("-md");
        spec.args.push_back(c.draft_path);
        if (!c.vocab_path.empty()) {
            spec.args.push_back("--spec-draft-vocab");
            spec.args.push_back(c.vocab_path);
        }
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            spec.args.push_back("--spec-draft-n-max");
            spec.args.push_back(c.draft_nmax);
        }
    }

    if (!c.mmproj_path.empty()) {
        spec.args.push_back("--mmproj");
        spec.args.push_back(c.mmproj_path);
    }

    if (!c.autopilot) {
        spec.args.push_back("--valinor-auto");
        spec.args.push_back("off");
    }

    if (c.n_ctx > 0) {
        spec.args.push_back("-c");
        spec.args.push_back(std::to_string(c.n_ctx));
    }
    if (c.n_batch > 0) {
        spec.args.push_back("-b");
        spec.args.push_back(std::to_string(c.n_batch));
    }
    if (c.n_ubatch > 0) {
        spec.args.push_back("-ub");
        spec.args.push_back(std::to_string(c.n_ubatch));
    }
    if (c.cache_ram >= 0) {
        spec.args.push_back("--cache-ram");
        spec.args.push_back(std::to_string(c.cache_ram));
    }
    if (c.n_gpu_layers >= 0) {
        spec.args.push_back("-ngl");
        spec.args.push_back(std::to_string(c.n_gpu_layers));
    }

    // KV Cache quant preset
    std::string ctk = "q8_0", ctv = "q4_0";
    if (c.kv_preset == "q8_0 / q8_0") {
        ctk = "q8_0"; ctv = "q8_0";
    } else if (c.kv_preset == "f16 / f16") {
        ctk = "f16"; ctv = "f16";
    }
    spec.args.push_back("-fa");
    spec.args.push_back("on");
    spec.args.push_back("-ctk");
    spec.args.push_back(ctk);
    spec.args.push_back("-ctv");
    spec.args.push_back(ctv);

    spec.args.push_back("--host");
    spec.args.push_back(c.host.empty() ? "127.0.0.1" : c.host);
    spec.args.push_back("--port");
    spec.args.push_back(std::to_string(c.port > 0 ? c.port : DEFAULT_SERVER_PORT));

    if (!c.extra_args.empty()) {
        split_extra_args(c.extra_args, spec.args);
    }

    // PLE table placement env override (Auto leaves unset for Autopilot / llama-model.cpp; omit for non-PLE models)
    if (!app.current_plan.active || app.current_plan.has_ple) {
        if (c.ple_ram == 1) {
            spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "1" });
        } else if (c.ple_ram == 2) {
            spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "0" });
        }
    }

    // Topology env overrides
    if (c.topology == 1) {
        spec.env_overrides.push_back({ "LLAMA_TP", "0" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "0" });
    } else if (c.topology == 2) {
        spec.env_overrides.push_back({ "LLAMA_TP", "1" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "0" });
    } else if (c.topology == 3) {
        spec.env_overrides.push_back({ "LLAMA_TP", "1" });
        spec.env_overrides.push_back({ "LLAMA_TP_SAME_GPU", "1" });
    }

    return spec;
}

static std::string format_launch_command_preview(const LaunchSpec & spec) {
    std::ostringstream oss;
    for (const auto & kv : spec.env_overrides) {
        oss << "$env:" << kv.first << "=\"" << kv.second << "\"; ";
    }
    oss << "& " << quote_cli_arg(spec.server_exe);
    for (const auto & a : spec.args) {
        oss << " " << quote_cli_arg(a);
    }
    return oss.str();
}

// ============================================================================
// Persistence (launcher.ini & profiles\*.ini in %APPDATA%\Valinor)
// ============================================================================
static bool equals_ci(const std::string & a, const std::string & b) {
    return _wcsicmp(utf8_to_wide(a).c_str(), utf8_to_wide(b).c_str()) == 0;
}

static bool read_config_from_ini(const std::wstring & ini_path, LauncherConfig & cfg) {
    auto read_str = [&](const wchar_t * key, const std::string & dflt) -> std::string {
        wchar_t buf[MAX_PATH * 4] = {};
        std::wstring wd = utf8_to_wide(dflt);
        GetPrivateProfileStringW(L"Config", key, wd.c_str(), buf, (DWORD) (sizeof(buf) / sizeof(buf[0])), ini_path.c_str());
        return wide_to_utf8(buf);
    };

    cfg.model_path  = read_str(L"ModelPath", "");
    cfg.draft_path  = read_str(L"DraftPath", "");
    cfg.vocab_path  = read_str(L"VocabPath", "");
    cfg.mmproj_path = read_str(L"MmprojPath", "");
    cfg.host        = read_str(L"Host", "127.0.0.1");
    if (cfg.host.empty()) {
        cfg.host = "127.0.0.1";
    }
    cfg.port = (int) GetPrivateProfileIntW(L"Config", L"Port", DEFAULT_SERVER_PORT, ini_path.c_str());
    if (cfg.port <= 0 || cfg.port > 65535) {
        cfg.port = DEFAULT_SERVER_PORT;
    }
    cfg.extra_args = read_str(L"ExtraArgs", "");
    cfg.autopilot  = GetPrivateProfileIntW(L"Config", L"Autopilot", 1, ini_path.c_str()) != 0;

    const bool has_tuning = GetPrivateProfileIntW(L"Config", L"HasTuning", 0, ini_path.c_str()) != 0;
    if (has_tuning) {
        cfg.n_ctx        = (int) GetPrivateProfileIntW(L"Config", L"Context",   cfg.n_ctx,        ini_path.c_str());
        cfg.n_gpu_layers = (int) GetPrivateProfileIntW(L"Config", L"GpuLayers", cfg.n_gpu_layers, ini_path.c_str());
        cfg.n_batch      = (int) GetPrivateProfileIntW(L"Config", L"Batch",     cfg.n_batch,      ini_path.c_str());
        cfg.n_ubatch     = (int) GetPrivateProfileIntW(L"Config", L"UBatch",    cfg.n_ubatch,     ini_path.c_str());
        cfg.cache_ram    = (int) GetPrivateProfileIntW(L"Config", L"CacheRam",  cfg.cache_ram,    ini_path.c_str());
        cfg.kv_preset    = read_str(L"KvPreset", cfg.kv_preset);
        if (cfg.kv_preset != "q8_0 / q4_0" && cfg.kv_preset != "q8_0 / q8_0" && cfg.kv_preset != "f16 / f16") {
            cfg.kv_preset = "q8_0 / q4_0";
        }
        int topo = (int) GetPrivateProfileIntW(L"Config", L"Topology", cfg.topology, ini_path.c_str());
        cfg.topology   = (topo >= 0 && topo <= 3) ? topo : 0;
        int ple = (int) GetPrivateProfileIntW(L"Config", L"PleRam", cfg.ple_ram, ini_path.c_str());
        cfg.ple_ram    = (ple >= 0 && ple <= 2) ? ple : 0;
        cfg.draft_nmax = read_str(L"DraftNMax", cfg.draft_nmax);
        if (cfg.draft_nmax.empty()) {
            cfg.draft_nmax = "Auto";
        }
    }
    return has_tuning;
}

static bool write_config_to_ini(const std::wstring & ini_path, const LauncherConfig & cfg) {
    bool ok = true;
    auto write_str = [&](const wchar_t * key, const std::string & val) {
        if (!WritePrivateProfileStringW(L"Config", key, utf8_to_wide(val).c_str(), ini_path.c_str())) {
            ok = false;
        }
    };
    write_str(L"ModelPath",  cfg.model_path);
    write_str(L"DraftPath",  cfg.draft_path);
    write_str(L"VocabPath",  cfg.vocab_path);
    write_str(L"MmprojPath", cfg.mmproj_path);
    write_str(L"Host",       cfg.host);
    write_str(L"Port",       std::to_string(cfg.port));
    write_str(L"ExtraArgs",  cfg.extra_args);
    write_str(L"Autopilot",  cfg.autopilot ? "1" : "0");
    write_str(L"HasTuning",  "1");
    write_str(L"Context",    std::to_string(cfg.n_ctx));
    write_str(L"GpuLayers",  std::to_string(cfg.n_gpu_layers));
    write_str(L"Batch",      std::to_string(cfg.n_batch));
    write_str(L"UBatch",     std::to_string(cfg.n_ubatch));
    write_str(L"CacheRam",   std::to_string(cfg.cache_ram));
    write_str(L"KvPreset",   cfg.kv_preset);
    write_str(L"Topology",   std::to_string(cfg.topology));
    write_str(L"PleRam",     std::to_string(cfg.ple_ram));
    write_str(L"DraftNMax",  cfg.draft_nmax);
    return ok;
}

static std::wstring sanitize_profile_filename(const std::string & name) {
    std::wstring w = utf8_to_wide(trim_copy(name));
    std::wstring out;
    out.reserve(w.size());
    for (wchar_t ch : w) {
        if (ch < 32 || ch == L'<' || ch == L'>' || ch == L':' || ch == L'"' ||
            ch == L'/' || ch == L'\\' || ch == L'|' || ch == L'?' || ch == L'*') {
            out.push_back(L'_');
        } else {
            out.push_back(ch);
        }
    }
    while (!out.empty() && (out.back() == L' ' || out.back() == L'.')) {
        out.pop_back();
    }
    if (out.empty()) {
        out = L"profile";
    }
    return out;
}

static std::vector<SavedProfileEntry> list_profiles_in_dir(const fs::path & profiles_dir) {
    std::vector<SavedProfileEntry> out;
    std::error_code ec;
    if (!fs::is_directory(profiles_dir, ec)) {
        return out;
    }
    for (const auto & entry : fs::directory_iterator(profiles_dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const fs::path & p = entry.path();
        if (_wcsicmp(p.extension().c_str(), L".ini") != 0) {
            continue;
        }
        wchar_t buf[512] = {};
        GetPrivateProfileStringW(L"Profile", L"Name", L"", buf, (DWORD) (sizeof(buf) / sizeof(buf[0])), p.c_str());
        std::string name = trim_copy(wide_to_utf8(buf));
        if (name.empty()) {
            name = wide_to_utf8(p.stem().wstring());
        }
        if (!name.empty()) {
            out.push_back({ name, p.wstring() });
        }
    }
    std::sort(out.begin(), out.end(), [](const SavedProfileEntry & a, const SavedProfileEntry & b) {
        return _wcsicmp(utf8_to_wide(a.name).c_str(), utf8_to_wide(b.name).c_str()) < 0;
    });
    return out;
}

static bool save_profile_to_dir(const fs::path & profiles_dir, const std::string & raw_name, const LauncherConfig & cfg) {
    const std::string name = trim_copy(raw_name);
    if (name.empty()) {
        return false;
    }
    std::error_code ec;
    fs::create_directories(profiles_dir, ec);

    // Reuse existing file if a profile with this name (case-insensitive) already exists
    std::wstring target_path;
    const auto existing = list_profiles_in_dir(profiles_dir);
    for (const auto & e : existing) {
        if (equals_ci(e.name, name)) {
            target_path = e.file_path;
            break;
        }
    }
    if (target_path.empty()) {
        const std::wstring base = sanitize_profile_filename(name);
        fs::path cand = profiles_dir / (base + L".ini");
        int suffix = 2;
        while (fs::exists(cand, ec)) {
            cand = profiles_dir / (base + L"_" + std::to_wstring(suffix++) + L".ini");
        }
        target_path = cand.wstring();
    }

    if (!WritePrivateProfileStringW(L"Profile", L"Name", utf8_to_wide(name).c_str(), target_path.c_str())) {
        return false;
    }
    return write_config_to_ini(target_path, cfg);
}

static bool load_profile_from_file(const std::wstring & file_path, LauncherConfig & cfg) {
    std::error_code ec;
    if (!fs::is_regular_file(file_path, ec)) {
        return false;
    }
    LauncherConfig next;
    read_config_from_ini(file_path, next);
    cfg = std::move(next);
    return true;
}

static bool delete_profile_from_dir(const fs::path & profiles_dir, const std::string & raw_name) {
    const std::string name = trim_copy(raw_name);
    if (name.empty()) {
        return false;
    }
    const auto existing = list_profiles_in_dir(profiles_dir);
    for (const auto & e : existing) {
        if (equals_ci(e.name, name)) {
            std::error_code ec;
            return fs::remove(e.file_path, ec);
        }
    }
    return false;
}

static std::string suggest_profile_name(const LauncherConfig & cfg) {
    if (cfg.model_path.empty()) {
        return "";
    }
    std::string stem = wide_to_utf8(fs::path(utf8_to_wide(cfg.model_path)).stem().wstring());
    // Strip common GGUF shard suffix "-00001-of-000NN"
    const size_t pos = stem.rfind("-00001-of-");
    if (pos != std::string::npos && pos > 0) {
        stem = stem.substr(0, pos);
    }
    if (!cfg.draft_path.empty()) {
        stem += " + Draft";
    }
    return stem;
}

static bool load_settings(LauncherApp & app) {
    const std::wstring ini = get_ini_path_w();
    const bool has_tuning = read_config_from_ini(ini, app.cfg);
    wchar_t buf[512] = {};
    GetPrivateProfileStringW(L"Config", L"ActiveProfile", L"", buf, (DWORD) (sizeof(buf) / sizeof(buf[0])), ini.c_str());
    app.active_profile = trim_copy(wide_to_utf8(buf));
    return has_tuning;
}

static void save_settings(const LauncherApp & app) {
    const std::wstring ini = get_ini_path_w();
    write_config_to_ini(ini, app.cfg);
    WritePrivateProfileStringW(L"Config", L"ActiveProfile", utf8_to_wide(app.active_profile).c_str(), ini.c_str());
}

static void update_profile_delete_button(LauncherApp & app) {
    if (!app.btn_prof_del || !app.cmb_profile) {
        return;
    }
    const std::string cur = trim_copy(get_ctrl_text(app.cmb_profile));
    bool found = false;
    for (const auto & p : app.profiles) {
        if (equals_ci(p.name, cur)) {
            found = true;
            break;
        }
    }
    EnableWindow(app.btn_prof_del, found ? TRUE : FALSE);
}

static void refresh_profile_combo(LauncherApp & app) {
    app.profiles = list_profiles_in_dir(get_profiles_dir_p());
    if (!app.cmb_profile) {
        return;
    }
    const bool prev_updating = app.updating_ui;
    app.updating_ui = true;
    SendMessageW(app.cmb_profile, CB_RESETCONTENT, 0, 0);
    int active_idx = -1;
    for (size_t i = 0; i < app.profiles.size(); ++i) {
        std::wstring wn = utf8_to_wide(app.profiles[i].name);
        SendMessageW(app.cmb_profile, CB_ADDSTRING, 0, (LPARAM) wn.c_str());
        if (!app.active_profile.empty() && equals_ci(app.profiles[i].name, app.active_profile)) {
            active_idx = (int) i;
        }
    }
    if (active_idx >= 0) {
        SendMessageW(app.cmb_profile, CB_SETCURSEL, (WPARAM) active_idx, 0);
    } else {
        app.active_profile.clear();
        SetWindowTextW(app.cmb_profile, L"");
    }
    SendMessageW(app.cmb_profile, CB_SETEDITSEL, 0, MAKELPARAM(-1, 0));
    app.updating_ui = prev_updating;
    update_profile_delete_button(app);
}

// ============================================================================
// Sync UI <-> Config
// ============================================================================
static void push_config_to_ui(LauncherApp & app) {
    app.updating_ui = true;
    set_ctrl_text(app.edit_model,  app.cfg.model_path);
    set_ctrl_text(app.edit_draft,  app.cfg.draft_path);
    set_ctrl_text(app.edit_vocab,  app.cfg.vocab_path);
    set_ctrl_text(app.edit_mmproj, app.cfg.mmproj_path);

    SendMessageW(app.chk_autopilot, BM_SETCHECK, app.cfg.autopilot ? BST_CHECKED : BST_UNCHECKED, 0);
    if (app.chk_ple_ram) {
        const bool non_ple_model = (app.current_plan.active && !app.current_plan.has_ple);
        const bool ple_checked   = !non_ple_model &&
                                   (app.cfg.ple_ram == 1 ||
                                    (app.cfg.ple_ram == 0 && app.current_plan.active && app.current_plan.ple_in_ram));
        SendMessageW(app.chk_ple_ram, BM_SETCHECK, ple_checked ? BST_CHECKED : BST_UNCHECKED, 0);
        if (non_ple_model) {
            SetWindowTextW(app.chk_ple_ram, L"PLE in RAM (N/A)");
            EnableWindow(app.chk_ple_ram, FALSE);
        } else {
            SetWindowTextW(app.chk_ple_ram, app.cfg.ple_ram == 0 ? L"PLE in RAM (Auto)" : L"PLE in RAM");
            EnableWindow(app.chk_ple_ram, TRUE);
        }
    }
    set_combo_text_or_select(app.cmb_ctx,       std::to_string(app.cfg.n_ctx));
    set_ctrl_text(app.edit_ngl,                 std::to_string(app.cfg.n_gpu_layers));
    set_combo_text_or_select(app.cmb_batch,     std::to_string(app.cfg.n_batch));
    set_combo_text_or_select(app.cmb_ubatch,    std::to_string(app.cfg.n_ubatch));
    set_combo_text_or_select(app.cmb_cache_ram, std::to_string(app.cfg.cache_ram));
    set_combo_text_or_select(app.cmb_kv,        app.cfg.kv_preset);
    SendMessageW(app.cmb_topo, CB_SETCURSEL, (WPARAM) app.cfg.topology, 0);
    set_combo_text_or_select(app.cmb_nmax,      app.cfg.draft_nmax);
    set_ctrl_text(app.edit_host,                app.cfg.host);
    set_ctrl_text(app.edit_port,                std::to_string(app.cfg.port));
    set_ctrl_text(app.edit_extra,               app.cfg.extra_args);
    set_ctrl_text(app.lbl_plan,                 format_plan_strip(app));
    app.updating_ui = false;
}

static void pull_ui_to_config(LauncherApp & app) {
    app.cfg.model_path  = trim_copy(get_ctrl_text(app.edit_model));
    app.cfg.draft_path  = trim_copy(get_ctrl_text(app.edit_draft));
    app.cfg.vocab_path  = trim_copy(get_ctrl_text(app.edit_vocab));
    app.cfg.mmproj_path = trim_copy(get_ctrl_text(app.edit_mmproj));
    app.cfg.autopilot   = (SendMessageW(app.chk_autopilot, BM_GETCHECK, 0, 0) == BST_CHECKED);

    auto parse_int = [](const std::string & s, int dflt) {
        if (s.empty()) return dflt;
        char * end = nullptr;
        long v = std::strtol(s.c_str(), &end, 10);
        return (end != s.c_str()) ? (int) v : dflt;
    };
    app.cfg.n_ctx        = parse_int(get_ctrl_text(app.cmb_ctx),       app.cfg.n_ctx);
    app.cfg.n_gpu_layers = parse_int(get_ctrl_text(app.edit_ngl),      99);
    app.cfg.n_batch      = parse_int(get_ctrl_text(app.cmb_batch),     app.cfg.n_batch);
    app.cfg.n_ubatch     = parse_int(get_ctrl_text(app.cmb_ubatch),    app.cfg.n_ubatch);
    app.cfg.cache_ram    = parse_int(get_ctrl_text(app.cmb_cache_ram), app.cfg.cache_ram);
    app.cfg.kv_preset    = get_ctrl_text(app.cmb_kv);
    LRESULT topo_sel     = SendMessageW(app.cmb_topo, CB_GETCURSEL, 0, 0);
    app.cfg.topology     = (topo_sel >= 0 && topo_sel <= 3) ? (int) topo_sel : 0;
    app.cfg.draft_nmax   = get_ctrl_text(app.cmb_nmax);
    app.cfg.host         = trim_copy(get_ctrl_text(app.edit_host));
    if (app.cfg.host.empty()) app.cfg.host = "127.0.0.1";
    app.cfg.port         = parse_int(get_ctrl_text(app.edit_port), DEFAULT_SERVER_PORT);
    if (app.cfg.port <= 0 || app.cfg.port > 65535) app.cfg.port = DEFAULT_SERVER_PORT;
    app.cfg.extra_args   = trim_copy(get_ctrl_text(app.edit_extra));
}

static void refresh_buttons_for_running_state(LauncherApp & app) {
    const bool running = app.server_running.load();
    SetWindowTextW(app.btn_start_stop, running ? L"Stop Server" : L"Start Server");
    EnableWindow(app.btn_open_webui, running ? TRUE : FALSE);

    const int show_rocm = app.rocm_available ? SW_HIDE : SW_SHOW;
    if (app.btn_rocm_browse)  ShowWindow(app.btn_rocm_browse,  show_rocm);
    if (app.btn_rocm_install) ShowWindow(app.btn_rocm_install, show_rocm);
    if (app.btn_rocm_recheck) ShowWindow(app.btn_rocm_recheck, show_rocm);
}

// ============================================================================
// Server Child Process Lifecycle (Job Object + Pipe Reader)
// ============================================================================
static std::vector<wchar_t> build_child_env_block(const std::vector<std::pair<std::string, std::string>> & overrides) {
    // Capture current process environment (already includes our discovered ROCm PATH)
    std::vector<std::pair<std::wstring, std::wstring>> vars;
    LPWCH raw = GetEnvironmentStringsW();
    if (raw) {
        const wchar_t * p = raw;
        while (*p) {
            std::wstring entry(p);
            p += entry.size() + 1;
            const size_t eq = entry.find(L'=', 1); // skip leading '=' drive vars
            if (eq != std::wstring::npos) {
                vars.push_back({ entry.substr(0, eq), entry.substr(eq + 1) });
            }
        }
        FreeEnvironmentStringsW(raw);
    }

    auto set_var = [&](const std::wstring & k, const std::wstring & v) {
        for (auto & kv : vars) {
            if (_wcsicmp(kv.first.c_str(), k.c_str()) == 0) {
                kv.second = v;
                return;
            }
        }
        vars.push_back({ k, v });
    };

    for (const auto & kv : overrides) {
        set_var(utf8_to_wide(kv.first), utf8_to_wide(kv.second));
    }

    std::sort(vars.begin(), vars.end(), [](const auto & a, const auto & b) {
        return _wcsicmp(a.first.c_str(), b.first.c_str()) < 0;
    });

    std::vector<wchar_t> block;
    for (const auto & kv : vars) {
        block.insert(block.end(), kv.first.begin(), kv.first.end());
        block.push_back(L'=');
        block.insert(block.end(), kv.second.begin(), kv.second.end());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

static void stop_server_process(LauncherApp & app) {
    if (app.h_proc) {
        TerminateProcess(app.h_proc, 0);
        WaitForSingleObject(app.h_proc, 4000);
        CloseHandle(app.h_proc);
        app.h_proc = nullptr;
    }
    if (app.h_pipe_read) {
        CloseHandle(app.h_pipe_read);
        app.h_pipe_read = nullptr;
    }
    if (app.reader_thread.joinable()) {
        app.reader_thread.join();
    }
    app.server_running.store(false);
    {
        std::lock_guard<std::mutex> lk(app.mu);
        app.log_state.mark_stopped();
        app.telemetry_dirty = true;
        app.requests_dirty  = true;
    }
    refresh_buttons_for_running_state(app);
    if (app.canvas_telem) {
        InvalidateRect(app.canvas_telem, nullptr, FALSE);
    }
}

static bool start_server_process(LauncherApp & app) {
    if (app.server_running.load()) {
        return false;
    }
    pull_ui_to_config(app);
    if (app.cfg.model_path.empty()) {
        MessageBoxW(app.hwnd, L"Please select a Target Model (.gguf) file first.", L"Valinor Launcher", MB_ICONWARNING | MB_OK);
        return false;
    }
    std::error_code ec;
    if (!fs::is_regular_file(utf8_to_wide(app.cfg.model_path), ec)) {
        MessageBoxW(app.hwnd, L"The selected Target Model file does not exist.", L"Valinor Launcher", MB_ICONERROR | MB_OK);
        return false;
    }

    LaunchSpec spec = build_launch_spec(app);
    if (!fs::is_regular_file(utf8_to_wide(spec.server_exe), ec)) {
        std::wstring msg = L"Could not find llama-server.exe at:\n" + utf8_to_wide(spec.server_exe);
        MessageBoxW(app.hwnd, msg.c_str(), L"Valinor Launcher", MB_ICONERROR | MB_OK);
        return false;
    }
    save_settings(app);

    // Ensure Job Object with KILL_ON_JOB_CLOSE so closing launcher never leaks llama-server.exe
    if (!app.h_job) {
        app.h_job = CreateJobObjectW(nullptr, nullptr);
        if (app.h_job) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli = {};
            jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            SetInformationJobObject(app.h_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
        }
    }

    SECURITY_ATTRIBUTES sa = {};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        MessageBoxW(app.hwnd, L"Failed to create stdout pipe.", L"Valinor Launcher", MB_ICONERROR | MB_OK);
        return false;
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    std::string cmdline = quote_cli_arg(spec.server_exe);
    for (const auto & a : spec.args) {
        cmdline += " ";
        cmdline += quote_cli_arg(a);
    }
    std::wstring wcmd = utf8_to_wide(cmdline);
    std::vector<wchar_t> wcmd_buf(wcmd.begin(), wcmd.end());
    wcmd_buf.push_back(L'\0');

    std::vector<wchar_t> env_block = build_child_env_block(spec.env_overrides);

    STARTUPINFOW si = {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);

    PROCESS_INFORMATION pi = {};
    const std::wstring work_dir = get_exe_dir_w();
    BOOL ok = CreateProcessW(
        nullptr,
        wcmd_buf.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT,
        env_block.data(),
        work_dir.c_str(),
        &si,
        &pi);

    CloseHandle(h_write); // parent doesn't write to pipe

    if (!ok) {
        DWORD err = GetLastError();
        CloseHandle(h_read);
        wchar_t msg[256];
        std::swprintf(msg, 256, L"Failed to start llama-server.exe (Win32 error %lu).", (unsigned long) err);
        MessageBoxW(app.hwnd, msg, L"Valinor Launcher", MB_ICONERROR | MB_OK);
        return false;
    }

    if (app.h_job) {
        AssignProcessToJobObject(app.h_job, pi.hProcess);
    }
    CloseHandle(pi.hThread);

    app.h_proc      = pi.hProcess;
    app.h_pipe_read = h_read;
    app.server_running.store(true);

    {
        std::lock_guard<std::mutex> lk(app.mu);
        app.log_state.reset_for_start();
        app.pending_log_lines.push_back("[launcher] Starting: " + cmdline);
        app.telemetry_dirty = true;
        app.requests_dirty  = true;
    }
    SetWindowTextW(app.edit_log, L"");
    refresh_buttons_for_running_state(app);

    if (app.reader_thread.joinable()) {
        app.reader_thread.join();
    }
    HWND notify_hwnd = app.hwnd;
    app.reader_thread = std::thread([&app, h_read, notify_hwnd]() {
        char buf[4096];
        std::string carry;
        DWORD nread = 0;
        while (ReadFile(h_read, buf, sizeof(buf) - 1, &nread, nullptr) && nread > 0) {
            buf[nread] = '\0';
            carry.append(buf, nread);

            size_t pos = 0;
            while (true) {
                size_t nl = carry.find('\n', pos);
                if (nl == std::string::npos) {
                    break;
                }
                std::string line = carry.substr(pos, nl - pos);
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                pos = nl + 1;

                const std::string ts = current_hhmmss();
                std::lock_guard<std::mutex> lk(app.mu);
                const size_t prev_req_cnt = app.log_state.recent_requests.size();
                if (app.log_state.feed_line(line, ts)) {
                    app.telemetry_dirty = true;
                }
                if (app.log_state.recent_requests.size() != prev_req_cnt) {
                    app.requests_dirty = true;
                }
                app.pending_log_lines.push_back(std::move(line));
                while (app.pending_log_lines.size() > 500) {
                    app.pending_log_lines.pop_front();
                }
            }
            if (pos > 0) {
                carry.erase(0, pos);
            }
        }
        if (!carry.empty()) {
            const std::string ts = current_hhmmss();
            std::lock_guard<std::mutex> lk(app.mu);
            app.log_state.feed_line(carry, ts);
            app.pending_log_lines.push_back(std::move(carry));
            app.telemetry_dirty = true;
            app.requests_dirty  = true;
        }
        if (notify_hwnd && IsWindow(notify_hwnd)) {
            PostMessageW(notify_hwnd, WM_APP_PROC_EXITED, 0, 0);
        }
    });

    return true;
}

// ============================================================================
// Recent Requests ListView & Log Flush
// ============================================================================
static void update_requests_listview(LauncherApp & app, const std::deque<ValinorRequestRecord> & reqs) {
    if (!app.list_requests) {
        return;
    }
    SendMessageW(app.list_requests, WM_SETREDRAW, FALSE, 0);
    ListView_DeleteAllItems(app.list_requests);

    int row = 0;
    for (const auto & r : reqs) {
        LVITEMW item = {};
        item.mask  = LVIF_TEXT;
        item.iItem = row;
        std::wstring wts = utf8_to_wide(r.timestamp);
        item.pszText = wts.data();
        ListView_InsertItem(app.list_requests, &item);

        auto set_col = [&](int col, const std::string & text) {
            std::wstring wt = utf8_to_wide(text);
            ListView_SetItemText(app.list_requests, row, col, wt.data());
        };

        char buf[64];
        std::snprintf(buf, sizeof(buf), "%d", r.prompt_tokens);
        set_col(1, buf);

        if (r.pp_tps > 0.0) {
            std::snprintf(buf, sizeof(buf), "%.1f", r.pp_tps);
            set_col(2, buf);
        } else {
            set_col(2, "-");
        }

        std::snprintf(buf, sizeof(buf), "%d", r.gen_tokens);
        set_col(3, buf);

        if (r.tg_tps > 0.0) {
            std::snprintf(buf, sizeof(buf), "%.1f", r.tg_tps);
            set_col(4, buf);
        } else {
            set_col(4, "-");
        }

        if (r.has_draft) {
            std::snprintf(buf, sizeof(buf), "%.0f%% (%.2f)", r.draft_acc_pct, r.draft_mean_len);
            set_col(5, buf);
        } else {
            set_col(5, "-");
        }

        if (r.total_ms >= 1000.0) {
            std::snprintf(buf, sizeof(buf), "%.2f s", r.total_ms / 1000.0);
        } else {
            std::snprintf(buf, sizeof(buf), "%.0f ms", r.total_ms);
        }
        set_col(6, buf);
        ++row;
    }

    SendMessageW(app.list_requests, WM_SETREDRAW, TRUE, 0);
    InvalidateRect(app.list_requests, nullptr, FALSE);
}

static void flush_pending_ui_updates(LauncherApp & app) {
    std::vector<std::string> lines;
    bool need_telem = false;
    bool need_reqs  = false;
    std::deque<ValinorRequestRecord> reqs_copy;

    {
        std::lock_guard<std::mutex> lk(app.mu);
        while (!app.pending_log_lines.empty()) {
            lines.push_back(std::move(app.pending_log_lines.front()));
            app.pending_log_lines.pop_front();
        }
        if (app.telemetry_dirty) {
            need_telem          = true;
            app.telemetry_dirty = false;
        }
        if (app.requests_dirty) {
            need_reqs          = true;
            app.requests_dirty = false;
            reqs_copy          = app.log_state.recent_requests;
        }
    }

    if (!lines.empty() && app.edit_log) {
        std::string chunk;
        for (const auto & l : lines) {
            chunk += l;
            chunk += "\r\n";
        }
        const std::wstring wchunk = utf8_to_wide(chunk);

        // Trim edit control if it exceeds ~48k chars to keep it ultra-lightweight
        int cur_len = GetWindowTextLengthW(app.edit_log);
        if (cur_len > 48000) {
            SendMessageW(app.edit_log, EM_SETSEL, 0, cur_len - 24000);
            SendMessageW(app.edit_log, EM_REPLACESEL, FALSE, (LPARAM) L"");
            cur_len = GetWindowTextLengthW(app.edit_log);
        }
        SendMessageW(app.edit_log, EM_SETSEL, cur_len, cur_len);
        SendMessageW(app.edit_log, EM_REPLACESEL, FALSE, (LPARAM) wchunk.c_str());
        SendMessageW(app.edit_log, EM_SCROLLCARET, 0, 0);
    }

    if (need_reqs) {
        update_requests_listview(app, reqs_copy);
    }
    if (need_telem && app.canvas_telem) {
        InvalidateRect(app.canvas_telem, nullptr, FALSE);
    }
}

// ============================================================================
// Double-Buffered Telemetry Canvas (Decode/Prefill KPI Cards + HW Monitors)
// ============================================================================
static COLORREF meter_color_for_pct(double pct, COLORREF normal_col) {
    if (pct >= 92.0) return RGB(220, 68, 55);   // coral red
    if (pct >= 78.0) return RGB(217, 138, 22);  // amber
    return normal_col;
}

static void fill_round_rect(HDC hdc, const RECT & r, int radius, COLORREF fill, COLORREF border) {
    HBRUSH br  = CreateSolidBrush(fill);
    HPEN   pen = CreatePen(PS_SOLID, 1, border);
    HGDIOBJ old_br  = SelectObject(hdc, br);
    HGDIOBJ old_pen = SelectObject(hdc, pen);
    RoundRect(hdc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(hdc, old_br);
    SelectObject(hdc, old_pen);
    DeleteObject(br);
    DeleteObject(pen);
}

static void draw_meter_row(
        HDC hdc,
        const LauncherApp & app,
        int x, int y, int w, int row_h,
        const wchar_t * label,
        const wchar_t * detail,
        double pct,
        COLORREF accent) {
    pct = std::min(100.0, std::max(0.0, pct));

    SetBkMode(hdc, TRANSPARENT);
    SelectObject(hdc, app.font_ui_bold);
    SetTextColor(hdc, RGB(35, 45, 63));
    RECT r_lbl = { x, y, x + app.s(62), y + app.s(18) };
    DrawTextW(hdc, label, -1, &r_lbl, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    SelectObject(hdc, app.font_small);
    SetTextColor(hdc, RGB(88, 102, 122));
    RECT r_det = { x + app.s(64), y, x + w, y + app.s(18) };
    DrawTextW(hdc, detail, -1, &r_det, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);

    const int bar_y = y + app.s(20);
    const int bar_h = std::max(app.s(10), row_h - app.s(24));
    RECT r_track = { x, bar_y, x + w, bar_y + bar_h };
    fill_round_rect(hdc, r_track, app.s(6), RGB(230, 235, 242), RGB(215, 222, 232));

    const int fill_w = (int) ((double) (w - 2) * (pct / 100.0));
    if (fill_w > 2) {
        RECT r_fill = { x + 1, bar_y + 1, x + 1 + fill_w, bar_y + bar_h - 1 };
        const COLORREF col = meter_color_for_pct(pct, accent);
        fill_round_rect(hdc, r_fill, app.s(5), col, col);
    }
}

static LRESULT CALLBACK telemetry_canvas_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_ERASEBKGND) {
        return 1; // double-buffered paint
    }
    if (msg == WM_PAINT && g_app) {
        LauncherApp & app = *g_app;
        PAINTSTRUCT ps;
        HDC hdc_win = BeginPaint(hwnd, &ps);

        RECT rc = {};
        GetClientRect(hwnd, &rc);
        const int W = rc.right - rc.left;
        const int H = rc.bottom - rc.top;

        HDC mem_dc = CreateCompatibleDC(hdc_win);
        HBITMAP bmp = CreateCompatibleBitmap(hdc_win, W, H);
        HGDIOBJ old_bmp = SelectObject(mem_dc, bmp);

        // Background
        HBRUSH bg = CreateSolidBrush(RGB(244, 246, 250));
        FillRect(mem_dc, &rc, bg);
        DeleteObject(bg);

        // Snapshot telemetry state safely
        ValinorLogState ls_snap;
        {
            std::lock_guard<std::mutex> lk(app.mu);
            ls_snap = app.log_state;
        }
        const ValinorHwTelemetry & ht = app.hw_telem;

        const int gap = app.s(10);
        const int kpi_h = app.s(92);
        const int half_w = (W - gap) / 2;

        // --- Card 1: Decode Speed ---
        RECT r_dec = { 0, 0, half_w, kpi_h };
        fill_round_rect(mem_dc, r_dec, app.s(10), RGB(255, 255, 255), RGB(218, 224, 234));

        SetBkMode(mem_dc, TRANSPARENT);
        SelectObject(mem_dc, app.font_small);
        SetTextColor(mem_dc, ls_snap.is_live_tg ? RGB(108, 60, 220) : RGB(100, 114, 136));
        RECT r_dec_t = { r_dec.left + app.s(12), r_dec.top + app.s(8), r_dec.right - app.s(12), r_dec.top + app.s(24) };
        DrawTextW(mem_dc, ls_snap.is_live_tg ? L"DECODE SPEED  ● LIVE" : L"DECODE SPEED (LAST)", -1, &r_dec_t, DT_LEFT | DT_SINGLELINE);

        wchar_t kpi_buf[128];
        if (ls_snap.current_tg_tps > 0.0) {
            std::swprintf(kpi_buf, 128, L"%.1f t/s", ls_snap.current_tg_tps);
        } else {
            std::swprintf(kpi_buf, 128, L"-- t/s");
        }
        SelectObject(mem_dc, app.font_kpi);
        SetTextColor(mem_dc, RGB(24, 34, 52));
        RECT r_dec_v = { r_dec.left + app.s(12), r_dec.top + app.s(26), r_dec.right - app.s(12), r_dec.top + app.s(64) };
        DrawTextW(mem_dc, kpi_buf, -1, &r_dec_v, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        SelectObject(mem_dc, app.font_small);
        SetTextColor(mem_dc, RGB(96, 110, 130));
        wchar_t sub_dec[128];
        if (ls_snap.is_live_tg && ls_snap.live_gen_tokens > 0) {
            std::swprintf(sub_dec, 128, L"Generating... %d tokens", ls_snap.live_gen_tokens);
        } else if (ls_snap.has_draft_stats) {
            std::swprintf(sub_dec, 128, L"Draft acc: %.1f%% (mean %.2f tok)",
                          ls_snap.last_draft_acc_pct, ls_snap.last_draft_mean_len);
        } else {
            std::swprintf(sub_dec, 128, L"Status: %hs", valinor_phase_label(ls_snap.phase));
        }
        RECT r_dec_s = { r_dec.left + app.s(12), r_dec.top + app.s(66), r_dec.right - app.s(12), r_dec.bottom - app.s(6) };
        DrawTextW(mem_dc, sub_dec, -1, &r_dec_s, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

        // --- Card 2: Prefill Speed ---
        RECT r_pp = { half_w + gap, 0, W, kpi_h };
        fill_round_rect(mem_dc, r_pp, app.s(10), RGB(255, 255, 255), RGB(218, 224, 234));

        SelectObject(mem_dc, app.font_small);
        SetTextColor(mem_dc, ls_snap.is_live_pp ? RGB(14, 124, 206) : RGB(100, 114, 136));
        RECT r_pp_t = { r_pp.left + app.s(12), r_pp.top + app.s(8), r_pp.right - app.s(12), r_pp.top + app.s(24) };
        DrawTextW(mem_dc, ls_snap.is_live_pp ? L"PREFILL SPEED  ● LIVE" : L"PREFILL SPEED (LAST)", -1, &r_pp_t, DT_LEFT | DT_SINGLELINE);

        if (ls_snap.current_pp_tps > 0.0) {
            std::swprintf(kpi_buf, 128, L"%.1f t/s", ls_snap.current_pp_tps);
        } else {
            std::swprintf(kpi_buf, 128, L"-- t/s");
        }
        SelectObject(mem_dc, app.font_kpi);
        SetTextColor(mem_dc, RGB(24, 34, 52));
        RECT r_pp_v = { r_pp.left + app.s(12), r_pp.top + app.s(26), r_pp.right - app.s(12), r_pp.top + app.s(64) };
        DrawTextW(mem_dc, kpi_buf, -1, &r_pp_v, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

        SelectObject(mem_dc, app.font_small);
        SetTextColor(mem_dc, RGB(96, 110, 130));
        wchar_t sub_pp[128];
        if (ls_snap.is_live_pp && ls_snap.live_prompt_tokens > 0) {
            std::swprintf(sub_pp, 128, L"Prefilling %d tok (%.0f%%)",
                          ls_snap.live_prompt_tokens, ls_snap.live_prompt_progress * 100.0);
        } else if (ls_snap.has_moe_stats) {
            std::swprintf(sub_pp, 128, L"MoE Cache: %.1f%% hit (%d/%d)",
                          ls_snap.moe_hit_pct, ls_snap.moe_pool_used, ls_snap.moe_pool_cap);
        } else if (!ls_snap.listening_url.empty()) {
            std::swprintf(sub_pp, 128, L"Listening: %hs", ls_snap.listening_url.c_str());
        } else {
            std::swprintf(sub_pp, 128, L"Ready to launch");
        }
        RECT r_pp_s = { r_pp.left + app.s(12), r_pp.top + app.s(66), r_pp.right - app.s(12), r_pp.bottom - app.s(6) };
        DrawTextW(mem_dc, sub_pp, -1, &r_pp_s, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

        // --- Card 3: Hardware Monitors (CPU, RAM, VRAM, GPU) ---
        RECT r_hw = { 0, kpi_h + gap, W, H };
        fill_round_rect(mem_dc, r_hw, app.s(10), RGB(255, 255, 255), RGB(218, 224, 234));

        const int pad = app.s(12);
        SelectObject(mem_dc, app.font_small);
        SetTextColor(mem_dc, RGB(100, 114, 136));
        RECT r_hw_hdr = { r_hw.left + pad, r_hw.top + app.s(8), r_hw.right - pad, r_hw.top + app.s(24) };
        std::wstring hw_hdr = L"HARDWARE MONITORS (1 Hz)";
        if (ht.has_gpu) {
            hw_hdr += L"  —  " + utf8_to_wide(ht.primary_gpu.name);
        }
        DrawTextW(mem_dc, hw_hdr.c_str(), -1, &r_hw_hdr, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

        const int bars_top = (int) r_hw.top + app.s(28);
        const int bars_h   = std::max<int>(app.s(120), ((int) r_hw.bottom - app.s(8)) - bars_top);
        const int row_h    = bars_h / 4;
        const int bar_w    = (r_hw.right - pad) - (r_hw.left + pad);

        wchar_t d_cpu[96], d_ram[96], d_vram[96], d_gpu[96];
        std::swprintf(d_cpu, 96, L"%.1f%%", ht.cpu_pct);
        std::swprintf(d_ram, 96, L"%.1f / %.1f GiB (%.0f%%)",
                      (double) ht.ram_used_mib / 1024.0,
                      (double) ht.ram_total_mib / 1024.0,
                      ht.ram_pct);
        if (ht.has_gpu) {
            std::swprintf(d_vram, 96, L"%.2f / %.2f GiB (%.0f%%)",
                          (double) ht.primary_gpu.vram_used_mib / 1024.0,
                          (double) ht.primary_gpu.vram_total_mib / 1024.0,
                          ht.primary_gpu.vram_pct);
            std::swprintf(d_gpu, 96, L"%.1f%%  (3D / Compute)", ht.primary_gpu.gpu_util_pct);
        } else {
            std::swprintf(d_vram, 96, L"N/A");
            std::swprintf(d_gpu, 96, L"N/A");
        }

        draw_meter_row(mem_dc, app, r_hw.left + pad, bars_top + row_h * 0, bar_w, row_h,
                       L"CPU", d_cpu, ht.cpu_pct, RGB(37, 130, 224));
        draw_meter_row(mem_dc, app, r_hw.left + pad, bars_top + row_h * 1, bar_w, row_h,
                       L"RAM", d_ram, ht.ram_pct, RGB(24, 158, 122));
        draw_meter_row(mem_dc, app, r_hw.left + pad, bars_top + row_h * 2, bar_w, row_h,
                       L"VRAM", d_vram, ht.has_gpu ? ht.primary_gpu.vram_pct : 0.0, RGB(126, 82, 224));
        draw_meter_row(mem_dc, app, r_hw.left + pad, bars_top + row_h * 3, bar_w, row_h,
                       L"GPU", d_gpu, ht.has_gpu ? ht.primary_gpu.gpu_util_pct : 0.0, RGB(224, 86, 62));

        BitBlt(hdc_win, 0, 0, W, H, mem_dc, 0, 0, SRCCOPY);
        SelectObject(mem_dc, old_bmp);
        DeleteObject(bmp);
        DeleteDC(mem_dc);
        EndPaint(hwnd, &ps);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ============================================================================
// Main Window Layout & Creation
// ============================================================================
static void create_fonts(LauncherApp & app) {
    auto del = [](HFONT & f) { if (f) { DeleteObject(f); f = nullptr; } };
    del(app.font_ui);
    del(app.font_ui_bold);
    del(app.font_title);
    del(app.font_kpi);
    del(app.font_mono);
    del(app.font_small);

    app.font_ui      = CreateFontW(-app.s(13), 0, 0, 0, FW_NORMAL,   FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    app.font_ui_bold = CreateFontW(-app.s(13), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    app.font_title   = CreateFontW(-app.s(18), 0, 0, 0, FW_BOLD,     FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    app.font_kpi     = CreateFontW(-app.s(26), 0, 0, 0, FW_BOLD,     FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    app.font_small   = CreateFontW(-app.s(11), 0, 0, 0, FW_NORMAL,   FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
    app.font_mono    = CreateFontW(-app.s(12), 0, 0, 0, FW_NORMAL,   FALSE, FALSE, FALSE, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, FIXED_PITCH, L"Consolas");
}

static HWND make_ctrl(
        HWND parent, HINSTANCE hi, const wchar_t * cls, const wchar_t * text,
        DWORD style, DWORD ex_style, int id, HFONT font) {
    HWND h = CreateWindowExW(ex_style, cls, text, style | WS_CHILD | WS_VISIBLE,
                             0, 0, 10, 10, parent, (HMENU) (intptr_t) id, hi, nullptr);
    if (h && font) {
        SendMessageW(h, WM_SETFONT, (WPARAM) font, FALSE);
    }
    return h;
}

static void add_combo_items(HWND cmb, const std::vector<const wchar_t *> & items) {
    for (const wchar_t * it : items) {
        SendMessageW(cmb, CB_ADDSTRING, 0, (LPARAM) it);
    }
}

static void layout_window(LauncherApp & app, int W, int H) {
    const int margin   = app.s(12);
    const int header_h = app.s(54);
    const int rocm_bar_h = app.rocm_available ? 0 : app.s(42);
    const int log_h    = std::max(app.s(105), std::min(app.s(165), H / 5));
    const int body_y   = header_h + (rocm_bar_h > 0 ? rocm_bar_h + app.s(8) : margin);
    const int body_h   = std::max(app.s(360), H - body_y - log_h - app.s(34));

    const int col_gap = app.s(12);
    const int left_w  = std::max(app.s(430), (W - margin * 2 - col_gap) * 49 / 100);
    const int right_x = margin + left_w + col_gap;
    const int right_w = std::max(app.s(400), W - right_x - margin);

    // Header action buttons (right-aligned in header bar)
    const int btn_h = app.s(30);
    const int btn_y = (header_h - btn_h) / 2;
    int rx = W - margin;
    auto place_hdr_btn = [&](HWND b, int w) {
        rx -= w;
        MoveWindow(b, rx, btn_y, w, btn_h, TRUE);
        rx -= app.s(8);
    };
    place_hdr_btn(app.btn_reset_safe, app.s(110));
    place_hdr_btn(app.btn_copy_cli,   app.s(92));
    place_hdr_btn(app.btn_open_webui, app.s(96));
    place_hdr_btn(app.btn_start_stop, app.s(108));

    // Optional ROCm-not-found alert bar buttons (right-aligned inside amber strip)
    if (!app.rocm_available && rocm_bar_h > 0) {
        const int rbtn_h = app.s(26);
        const int rbtn_y = header_h + (rocm_bar_h - rbtn_h) / 2;
        int rrx = W - margin - app.s(8);
        auto place_rocm_btn = [&](HWND b, int w) {
            rrx -= w;
            MoveWindow(b, rrx, rbtn_y, w, rbtn_h, TRUE);
            rrx -= app.s(6);
        };
        place_rocm_btn(app.btn_rocm_recheck, app.s(76));
        place_rocm_btn(app.btn_rocm_install, app.s(110));
        place_rocm_btn(app.btn_rocm_browse,  app.s(122));
    }

    // ---- LEFT COLUMN: Profile Bar + Model Pickers + Config ----
    const int prof_row_h = app.s(26);
    {
        const int plw = app.s(54);
        const int sbw = app.s(58);
        const int dbw = app.s(58);
        const int pcw = std::max(app.s(120), left_w - plw - sbw - dbw - app.s(16));
        MoveWindow(app.lbl_profile,   margin, body_y + app.s(3), plw, app.s(20), TRUE);
        MoveWindow(app.cmb_profile,   margin + plw + app.s(4), body_y, pcw, app.s(220), TRUE);
        MoveWindow(app.btn_prof_save, margin + plw + app.s(10) + pcw, body_y, sbw, prof_row_h, TRUE);
        MoveWindow(app.btn_prof_del,  margin + plw + app.s(16) + pcw + sbw, body_y, dbw, prof_row_h, TRUE);
    }

    const int files_y = body_y + prof_row_h + app.s(8);
    const int files_h = app.s(154);
    MoveWindow(app.grp_files, margin, files_y, left_w, files_h, TRUE);

    auto place_file_row = [&](int row_idx, HWND lbl, HWND edit, HWND browse, HWND clr) {
        const int y = files_y + app.s(22) + row_idx * app.s(31);
        const int ix = margin + app.s(10);
        const int iw = left_w - app.s(20);
        const int lw = app.s(106);
        const int bw = app.s(72);
        const int cw = app.s(26);
        const int ew = std::max(app.s(80), iw - lw - bw - cw - app.s(12));
        MoveWindow(lbl,    ix, y + app.s(2), lw, app.s(20), TRUE);
        MoveWindow(edit,   ix + lw + app.s(4), y, ew, app.s(24), TRUE);
        MoveWindow(browse, ix + lw + app.s(8) + ew, y, bw, app.s(24), TRUE);
        MoveWindow(clr,    ix + lw + app.s(12) + ew + bw, y, cw, app.s(24), TRUE);
    };
    place_file_row(0, app.lbl_model,  app.edit_model,  app.btn_browse_model,  app.btn_clear_model);
    place_file_row(1, app.lbl_draft,  app.edit_draft,  app.btn_browse_draft,  app.btn_clear_draft);
    place_file_row(2, app.lbl_vocab,  app.edit_vocab,  app.btn_browse_vocab,  app.btn_clear_vocab);
    place_file_row(3, app.lbl_mmproj, app.edit_mmproj, app.btn_browse_mmproj, app.btn_clear_mmproj);

    // Config group box
    const int cfg_y = files_y + files_h + app.s(10);
    const int cfg_h = std::max(app.s(255), (body_y + body_h) - cfg_y);
    MoveWindow(app.grp_cfg, margin, cfg_y, left_w, cfg_h, TRUE);

    const int cx = margin + app.s(12);
    const int cw = left_w - app.s(24);
    const int half = (cw - app.s(12)) / 2;
    const int c2x = cx + half + app.s(12);
    const int lw2 = app.s(86);
    const int fw2 = std::max(app.s(60), half - lw2 - app.s(4));

    int cy = cfg_y + app.s(22);
    const int ple_w = app.s(138);
    const int ap_w  = std::max(app.s(140), cw - ple_w - app.s(8));
    MoveWindow(app.chk_autopilot, cx, cy, ap_w, app.s(22), TRUE);
    MoveWindow(app.chk_ple_ram,   cx + cw - ple_w, cy, ple_w, app.s(22), TRUE);
    cy += app.s(26);

    auto place_pair = [&](HWND l1, HWND c1, HWND l2, HWND c2, int drop_h1, int drop_h2) {
        MoveWindow(l1, cx, cy + app.s(3), lw2, app.s(20), TRUE);
        MoveWindow(c1, cx + lw2 + app.s(4), cy, fw2, drop_h1, TRUE);
        MoveWindow(l2, c2x, cy + app.s(3), lw2, app.s(20), TRUE);
        MoveWindow(c2, c2x + lw2 + app.s(4), cy, fw2, drop_h2, TRUE);
        cy += app.s(28);
    };

    place_pair(app.lbl_ctx,       app.cmb_ctx,       app.lbl_ngl,    app.edit_ngl,      app.s(160), app.s(24));
    place_pair(app.lbl_batch,     app.cmb_batch,     app.lbl_ubatch, app.cmb_ubatch,    app.s(160), app.s(160));
    place_pair(app.lbl_cache_ram, app.cmb_cache_ram, app.lbl_kv,     app.cmb_kv,        app.s(160), app.s(120));
    place_pair(app.lbl_topo,      app.cmb_topo,      app.lbl_nmax,   app.cmb_nmax,      app.s(140), app.s(140));
    place_pair(app.lbl_host,      app.edit_host,     app.lbl_port,   app.edit_port,     app.s(24),  app.s(24));

    MoveWindow(app.lbl_extra,  cx, cy + app.s(3), lw2, app.s(20), TRUE);
    MoveWindow(app.edit_extra, cx + lw2 + app.s(4), cy, cw - lw2 - app.s(4), app.s(24), TRUE);
    cy += app.s(28);

    const int plan_h = std::max(app.s(32), (cfg_y + cfg_h - app.s(6)) - cy);
    MoveWindow(app.lbl_plan, cx, cy, cw, plan_h, TRUE);

    // ---- RIGHT COLUMN: Telemetry Canvas + Recent Requests ListView ----
    const int telem_h = app.s(272);
    MoveWindow(app.canvas_telem, right_x, body_y, right_w, telem_h, TRUE);

    const int req_lbl_y = body_y + telem_h + app.s(10);
    MoveWindow(app.lbl_recent, right_x, req_lbl_y, right_w, app.s(20), TRUE);

    const int req_y = req_lbl_y + app.s(22);
    const int req_h = std::max(app.s(110), body_y + body_h - req_y);
    MoveWindow(app.list_requests, right_x, req_y, right_w, req_h, TRUE);

    // Resize ListView columns proportionally
    const int col_w[] = {
        right_w * 14 / 100, // Time
        right_w * 13 / 100, // Prompt
        right_w * 14 / 100, // PP t/s
        right_w * 11 / 100, // Gen
        right_w * 16 / 100, // Decode t/s
        right_w * 18 / 100, // Draft
        right_w * 13 / 100, // Total
    };
    for (int i = 0; i < 7; ++i) {
        ListView_SetColumnWidth(app.list_requests, i, std::max(app.s(48), col_w[i]));
    }

    // ---- BOTTOM FULL-WIDTH LIVE LOG ----
    const int log_lbl_y = body_y + body_h + app.s(8);
    MoveWindow(app.lbl_log,  margin, log_lbl_y, W - margin * 2, app.s(18), TRUE);
    MoveWindow(app.edit_log, margin, log_lbl_y + app.s(20), W - margin * 2, log_h, TRUE);

    // Windows COMBOBOX re-selects its edit text on resize; clear highlight cleanly.
    for (HWND cmb : { app.cmb_profile, app.cmb_ctx, app.cmb_batch, app.cmb_ubatch, app.cmb_cache_ram, app.cmb_nmax }) {
        if (cmb) {
            PostMessageW(cmb, CB_SETEDITSEL, 0, MAKELPARAM(-1, 0));
        }
    }
}

static void create_controls(LauncherApp & app, HWND hwnd) {
    HINSTANCE hi = app.hinst;
    create_fonts(app);

    // Header buttons
    app.btn_start_stop = make_ctrl(hwnd, hi, L"BUTTON", L"Start Server",     BS_PUSHBUTTON, 0, IDC_BTN_START_STOP, app.font_ui_bold);
    app.btn_open_webui = make_ctrl(hwnd, hi, L"BUTTON", L"Open WebUI",       BS_PUSHBUTTON, 0, IDC_BTN_OPEN_WEBUI, app.font_ui);
    app.btn_copy_cli   = make_ctrl(hwnd, hi, L"BUTTON", L"Copy CLI",         BS_PUSHBUTTON, 0, IDC_BTN_COPY_CLI,   app.font_ui);
    app.btn_reset_safe = make_ctrl(hwnd, hi, L"BUTTON", L"Reset Defaults",   BS_PUSHBUTTON, 0, IDC_BTN_RESET_SAFE, app.font_ui);
    EnableWindow(app.btn_open_webui, FALSE);

    // ROCm-not-found action buttons (visibility managed by refresh_buttons_for_running_state)
    app.btn_rocm_browse  = make_ctrl(hwnd, hi, L"BUTTON", L"Select ROCm...", BS_PUSHBUTTON, 0, IDC_BTN_ROCM_BROWSE,  app.font_ui_bold);
    app.btn_rocm_install = make_ctrl(hwnd, hi, L"BUTTON", L"Install ROCm...", BS_PUSHBUTTON, 0, IDC_BTN_ROCM_INSTALL, app.font_ui);
    app.btn_rocm_recheck = make_ctrl(hwnd, hi, L"BUTTON", L"Re-check",       BS_PUSHBUTTON, 0, IDC_BTN_ROCM_RECHECK, app.font_ui);

    // Config Profiles bar
    app.lbl_profile   = make_ctrl(hwnd, hi, L"STATIC",   L"Profile:", SS_LEFT | SS_CENTERIMAGE, 0, 0, app.font_ui_bold);
    app.cmb_profile   = make_ctrl(hwnd, hi, L"COMBOBOX", L"",         CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_PROFILE, app.font_ui);
    SendMessageW(app.cmb_profile, CB_SETCUEBANNER, 0, (LPARAM) L"Select or type profile name...");
    app.btn_prof_save = make_ctrl(hwnd, hi, L"BUTTON",   L"Save",     BS_PUSHBUTTON | WS_TABSTOP, 0, IDC_BTN_PROF_SAVE, app.font_ui);
    app.btn_prof_del  = make_ctrl(hwnd, hi, L"BUTTON",   L"Delete",   BS_PUSHBUTTON | WS_TABSTOP, 0, IDC_BTN_PROF_DELETE, app.font_ui);
    EnableWindow(app.btn_prof_del, FALSE);

    // Files group (escape && for Win32 mnemonic parsing)
    app.grp_files = make_ctrl(hwnd, hi, L"BUTTON", L"Model, Drafter && Vision Files", BS_GROUPBOX, 0, 0, app.font_ui_bold);

    auto make_file_row = [&](const wchar_t * label, int id_e, int id_b, int id_c,
                             HWND & lbl, HWND & edit, HWND & btn, HWND & clr) {
        lbl  = make_ctrl(hwnd, hi, L"STATIC", label, SS_LEFT | SS_CENTERIMAGE, 0, 0, app.font_ui);
        edit = make_ctrl(hwnd, hi, L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, id_e, app.font_ui);
        btn  = make_ctrl(hwnd, hi, L"BUTTON", L"Browse...", BS_PUSHBUTTON | WS_TABSTOP, 0, id_b, app.font_ui);
        clr  = make_ctrl(hwnd, hi, L"BUTTON", L"X", BS_PUSHBUTTON, 0, id_c, app.font_small);
    };
    make_file_row(L"Model (-m):",      IDC_EDIT_MODEL,  IDC_BTN_BROWSE_MODEL, IDC_BTN_CLEAR_MODEL, app.lbl_model,  app.edit_model,  app.btn_browse_model,  app.btn_clear_model);
    make_file_row(L"Drafter (-md):",   IDC_EDIT_DRAFT,  IDC_BTN_BROWSE_DRAFT, IDC_BTN_CLEAR_DRAFT, app.lbl_draft,  app.edit_draft,  app.btn_browse_draft,  app.btn_clear_draft);
    make_file_row(L"Draft Vocab:",     IDC_EDIT_VOCAB,  IDC_BTN_BROWSE_VOCAB, IDC_BTN_CLEAR_VOCAB, app.lbl_vocab,  app.edit_vocab,  app.btn_browse_vocab,  app.btn_clear_vocab);
    make_file_row(L"Vision (mmproj):", IDC_EDIT_MMPROJ, IDC_BTN_BROWSE_MMPRJ, IDC_BTN_CLEAR_MMPRJ, app.lbl_mmproj, app.edit_mmproj, app.btn_browse_mmproj, app.btn_clear_mmproj);

    // Config group
    app.grp_cfg       = make_ctrl(hwnd, hi, L"BUTTON", L"Configuration (Hardware-Safe Defaults)", BS_GROUPBOX, 0, 0, app.font_ui_bold);
    app.chk_autopilot = make_ctrl(hwnd, hi, L"BUTTON", L"Valinor Autopilot (auto kernels && defaults)", BS_AUTOCHECKBOX | WS_TABSTOP, 0, IDC_CHK_AUTOPILOT, app.font_ui);
    app.chk_ple_ram   = make_ctrl(hwnd, hi, L"BUTTON", L"PLE in RAM (Auto)", BS_AUTOCHECKBOX | WS_TABSTOP, 0, IDC_CHK_PLE_RAM, app.font_ui);

    app.lbl_ctx       = make_ctrl(hwnd, hi, L"STATIC", L"Context (-c):", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_ctx       = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_CTX, app.font_ui);
    add_combo_items(app.cmb_ctx, { L"16384", L"32768", L"65536", L"131072", L"262144", L"524288", L"1048576" });

    app.lbl_ngl       = make_ctrl(hwnd, hi, L"STATIC", L"GPU Layers:", SS_LEFT, 0, 0, app.font_ui);
    app.edit_ngl      = make_ctrl(hwnd, hi, L"EDIT", L"99", ES_NUMBER | ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, IDC_EDIT_NGL, app.font_ui);

    app.lbl_batch     = make_ctrl(hwnd, hi, L"STATIC", L"Batch (-b):", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_batch     = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_BATCH, app.font_ui);
    add_combo_items(app.cmb_batch, { L"2048", L"4096", L"8192", L"16384", L"32768" });

    app.lbl_ubatch    = make_ctrl(hwnd, hi, L"STATIC", L"UBatch (-ub):", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_ubatch    = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_UBATCH, app.font_ui);
    add_combo_items(app.cmb_ubatch, { L"2048", L"4096", L"8192", L"16384", L"32768" });

    app.lbl_cache_ram = make_ctrl(hwnd, hi, L"STATIC", L"Cache RAM:", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_cache_ram = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, 0, IDC_CMB_CACHE_RAM, app.font_ui);
    add_combo_items(app.cmb_cache_ram, { L"0", L"1024", L"2048", L"4096", L"8192", L"16384", L"32768" });

    app.lbl_kv        = make_ctrl(hwnd, hi, L"STATIC", L"KV Cache:", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_kv        = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 0, IDC_CMB_KV_QUANT, app.font_ui);
    add_combo_items(app.cmb_kv, { L"q8_0 / q4_0", L"q8_0 / q8_0", L"f16 / f16" });

    app.lbl_topo      = make_ctrl(hwnd, hi, L"STATIC", L"Topology:", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_topo      = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 0, IDC_CMB_TOPOLOGY, app.font_ui);
    add_combo_items(app.cmb_topo, { L"Auto (Autopilot)", L"Single GPU", L"Dual-GPU TP=2", L"Same-GPU TP=2 (Diag)" });

    app.lbl_nmax      = make_ctrl(hwnd, hi, L"STATIC", L"Draft n_max:", SS_LEFT, 0, 0, app.font_ui);
    app.cmb_nmax      = make_ctrl(hwnd, hi, L"COMBOBOX", L"", CBS_DROPDOWN | WS_TABSTOP, 0, IDC_CMB_DRAFT_NMAX, app.font_ui);
    add_combo_items(app.cmb_nmax, { L"Auto", L"7", L"5", L"4", L"0" });

    app.lbl_host      = make_ctrl(hwnd, hi, L"STATIC", L"Host:", SS_LEFT, 0, 0, app.font_ui);
    app.edit_host     = make_ctrl(hwnd, hi, L"EDIT", L"127.0.0.1", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, IDC_EDIT_HOST, app.font_ui);

    app.lbl_port      = make_ctrl(hwnd, hi, L"STATIC", L"Port:", SS_LEFT, 0, 0, app.font_ui);
    app.edit_port     = make_ctrl(hwnd, hi, L"EDIT", utf8_to_wide(std::to_string(DEFAULT_SERVER_PORT)).c_str(), ES_NUMBER | ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, IDC_EDIT_PORT, app.font_ui);

    app.lbl_extra     = make_ctrl(hwnd, hi, L"STATIC", L"Extra Args:", SS_LEFT, 0, 0, app.font_ui);
    app.edit_extra    = make_ctrl(hwnd, hi, L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, WS_EX_CLIENTEDGE, IDC_EDIT_EXTRA_ARGS, app.font_ui);

    app.lbl_plan      = make_ctrl(hwnd, hi, L"STATIC", L"", SS_LEFT | SS_NOPREFIX, 0, IDC_LBL_PLAN_SUMMARY, app.font_small);

    // Right side: custom-painted telemetry canvas
    WNDCLASSW wc_t = {};
    wc_t.lpfnWndProc   = telemetry_canvas_proc;
    wc_t.hInstance     = hi;
    wc_t.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
    wc_t.lpszClassName = L"ValinorTelemetryCanvas";
    RegisterClassW(&wc_t);

    app.canvas_telem = CreateWindowExW(0, L"ValinorTelemetryCanvas", L"",
        WS_CHILD | WS_VISIBLE, 0, 0, 10, 10, hwnd, (HMENU) (intptr_t) IDC_TELEMETRY_CANVAS, hi, nullptr);

    // Recent Requests ListView
    app.lbl_recent = make_ctrl(hwnd, hi, L"STATIC", L"Recent Requests (newest first)", SS_LEFT, 0, 0, app.font_ui_bold);
    app.list_requests = CreateWindowExW(
        WS_EX_CLIENTEDGE, WC_LISTVIEWW, L"",
        WS_CHILD | WS_VISIBLE | LVS_REPORT | LVS_SINGLESEL | LVS_NOSORTHEADER,
        0, 0, 10, 10, hwnd, (HMENU) (intptr_t) IDC_LIST_REQUESTS, hi, nullptr);
    SendMessageW(app.list_requests, WM_SETFONT, (WPARAM) app.font_ui, FALSE);
    ListView_SetExtendedListViewStyle(app.list_requests, LVS_EX_FULLROWSELECT | LVS_EX_GRIDLINES | LVS_EX_DOUBLEBUFFER);

    const wchar_t * cols[] = { L"Time", L"Prompt", L"PP t/s", L"Gen", L"Decode t/s", L"Draft", L"Total" };
    for (int i = 0; i < 7; ++i) {
        LVCOLUMNW lvc = {};
        lvc.mask    = LVCF_TEXT | LVCF_WIDTH | LVCF_FMT;
        lvc.fmt     = (i == 0) ? LVCFMT_LEFT : LVCFMT_RIGHT;
        lvc.cx      = 70;
        lvc.pszText = const_cast<wchar_t *>(cols[i]);
        ListView_InsertColumn(app.list_requests, i, &lvc);
    }

    // Bottom Server Log
    app.lbl_log = make_ctrl(hwnd, hi, L"STATIC", L"Server Output Log", SS_LEFT, 0, 0, app.font_ui_bold);
    app.edit_log = make_ctrl(hwnd, hi, L"EDIT", L"",
        ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL,
        WS_EX_CLIENTEDGE, IDC_EDIT_LOG, app.font_mono);
}

static void paint_header_banner(LauncherApp & app, HDC hdc, const RECT & client) {
    const int header_h = app.s(54);
    RECT r_hdr = { 0, 0, client.right, header_h };
    HBRUSH hdr_br = CreateSolidBrush(RGB(23, 33, 49));
    FillRect(hdc, &r_hdr, hdr_br);
    DeleteObject(hdr_br);

    SetBkMode(hdc, TRANSPARENT);
    SelectObject(hdc, app.font_title);
    SetTextColor(hdc, RGB(248, 250, 252));
    RECT r_title = { app.s(14), app.s(6), app.s(180), app.s(30) };
    DrawTextW(hdc, L"Valinor", -1, &r_title, DT_LEFT | DT_SINGLELINE);

    // Status pill right next to title
    ValinorServerPhase phase = ValinorServerPhase::STOPPED;
    {
        std::lock_guard<std::mutex> lk(app.mu);
        phase = app.log_state.phase;
    }
    COLORREF pill_bg = RGB(71, 85, 105);
    std::wstring wphase;
    if (!app.rocm_available) {
        pill_bg = RGB(196, 82, 24);
        wphase  = L"ROCm Missing";
    } else {
        switch (phase) {
            case ValinorServerPhase::STOPPED:     pill_bg = RGB(71, 85, 105);  break;
            case ValinorServerPhase::LOADING:     pill_bg = RGB(194, 120, 12); break;
            case ValinorServerPhase::READY:       pill_bg = RGB(22, 148, 92);  break;
            case ValinorServerPhase::PREFILLING:  pill_bg = RGB(14, 124, 206); break;
            case ValinorServerPhase::DECODING:    pill_bg = RGB(114, 62, 224); break;
            case ValinorServerPhase::ERROR_STATE: pill_bg = RGB(208, 52, 44);  break;
        }
        wphase = utf8_to_wide(valinor_phase_label(phase));
    }
    RECT r_pill = { app.s(122), app.s(8), app.s(242), app.s(28) };
    fill_round_rect(hdc, r_pill, app.s(10), pill_bg, pill_bg);
    SelectObject(hdc, app.font_small);
    SetTextColor(hdc, RGB(255, 255, 255));
    DrawTextW(hdc, wphase.c_str(), -1, &r_pill, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    // Hardware summary subtitle
    SelectObject(hdc, app.font_small);
    SetTextColor(hdc, RGB(176, 192, 214));
    std::wstring hw_sub = utf8_to_wide(describe_hardware_banner(app));
    RECT r_sub = { app.s(14), app.s(32), client.right - app.s(455), header_h - app.s(4) };
    DrawTextW(hdc, hw_sub.c_str(), -1, &r_sub, DT_LEFT | DT_SINGLELINE | DT_END_ELLIPSIS);

    // Amber ROCm-not-found alert bar directly under header
    if (!app.rocm_available) {
        const int rocm_bar_h = app.s(42);
        RECT r_bar = { 0, header_h, client.right, header_h + rocm_bar_h };
        HBRUSH bar_br = CreateSolidBrush(RGB(255, 244, 214));
        FillRect(hdc, &r_bar, bar_br);
        DeleteObject(bar_br);

        HPEN sep_pen = CreatePen(PS_SOLID, 1, RGB(224, 168, 46));
        HGDIOBJ old_pen = SelectObject(hdc, sep_pen);
        MoveToEx(hdc, 0, header_h + rocm_bar_h - 1, nullptr);
        LineTo(hdc, client.right, header_h + rocm_bar_h - 1);
        SelectObject(hdc, old_pen);
        DeleteObject(sep_pen);

        SelectObject(hdc, app.font_ui_bold);
        SetTextColor(hdc, RGB(138, 72, 8));
        RECT r_msg = { app.s(14), header_h + app.s(4), client.right - app.s(348), header_h + rocm_bar_h - app.s(4) };
        DrawTextW(hdc,
            L"ROCm runtime not detected. Select an existing ROCm folder or install AMD ROCm for Windows to launch.",
            -1, &r_msg, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
    }
}

static void append_launcher_log(LauncherApp & app, const std::string & msg) {
    std::lock_guard<std::mutex> lk(app.mu);
    app.pending_log_lines.push_back(msg);
    app.telemetry_dirty = true;
}

static void on_rocm_became_available(LauncherApp & app, const std::string & source_desc) {
    app.rocm_available   = true;
    app.simulate_no_rocm = false;
    app.rocm_error.clear();

    refresh_buttons_for_running_state(app);
    pull_ui_to_config(app);
    compute_safe_defaults_from_hw(app, true);
    push_config_to_ui(app);

    RECT rc = {};
    GetClientRect(app.hwnd, &rc);
    layout_window(app, rc.right - rc.left, rc.bottom - rc.top);
    InvalidateRect(app.hwnd, nullptr, TRUE);

    append_launcher_log(app, "[launcher] ROCm runtime ready (" + source_desc + "). Autopilot enabled.");
}

static bool handle_select_rocm_folder(LauncherApp & app) {
    std::wstring picked;
    if (!browse_folder(app.hwnd, L"Select ROCm / HIP SDK Folder (root or bin directory containing amdhip64*.dll)", picked)) {
        return false;
    }
    setup_rocm_dll_paths(picked, false);
    std::string err;
    if (ensure_llama_common_available(err)) {
        WritePrivateProfileStringW(L"Paths", L"RocmDir", picked.c_str(), get_ini_path_w().c_str());
        on_rocm_became_available(app, wide_to_utf8(picked));
        return true;
    }

    std::wstring msg =
        L"ROCm runtime DLLs could not be loaded from:\n" + picked +
        L"\n\nPlease select the ROCm installation folder or its 'bin' subdirectory containing amdhip64*.dll "
        L"(e.g. C:\\Program Files\\AMD\\ROCm\\6.2\\bin or _rocm_sdk_devel\\bin).\n\n" +
        utf8_to_wide(err);
    MessageBoxW(app.hwnd, msg.c_str(), L"ROCm Not Found in Selected Folder", MB_ICONWARNING | MB_OK);
    return false;
}

static void handle_install_rocm(LauncherApp & app) {
    ShellExecuteW(app.hwnd, L"open", ROCM_WIN_INSTALL_URL, nullptr, nullptr, SW_SHOWNORMAL);
    append_launcher_log(app,
        "[launcher] Opened AMD ROCm for Windows install guide. After installation finishes, click 'Re-check' or 'Select ROCm...'.");
}

static bool handle_recheck_rocm(LauncherApp & app) {
    setup_rocm_dll_paths(L"", true);
    std::string err;
    if (ensure_llama_common_available(err)) {
        on_rocm_became_available(app, "auto-detected");
        return true;
    }
    app.rocm_error = err;
    append_launcher_log(app, "[launcher] Re-check: ROCm runtime still not found.");
    MessageBoxW(app.hwnd,
        L"ROCm runtime was still not detected.\n\n"
        L"If you just installed AMD ROCm / HIP SDK, you can select its folder manually with 'Select ROCm...' "
        L"(usually under C:\\Program Files\\AMD\\ROCm\\<version>\\bin).",
        L"Valinor Launcher", MB_ICONINFORMATION | MB_OK);
    return false;
}

static void show_rocm_missing_dialog(LauncherApp & app) {
    constexpr int BTN_SELECT_DIR = 2001;
    constexpr int BTN_INSTALL    = 2002;
    constexpr int BTN_CONTINUE   = 2003;

    const TASKDIALOG_BUTTON buttons[] = {
        { BTN_SELECT_DIR, L"Select ROCm folder manually...\nBrowse to an existing ROCm / HIP SDK directory on this PC (containing amdhip64*.dll)." },
        { BTN_INSTALL,    L"Install AMD ROCm for Windows\nOpen AMD's official ROCm HIP SDK installation guide in your browser." },
        { BTN_CONTINUE,   L"Continue in config && monitor mode\nYou can select a ROCm folder or re-check anytime from the top banner." },
    };

    TASKDIALOGCONFIG tdc = {};
    tdc.cbSize              = sizeof(tdc);
    tdc.hwndParent          = app.hwnd;
    tdc.dwFlags             = TDF_USE_COMMAND_LINKS | TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW;
    tdc.pszWindowTitle      = L"Valinor Launcher - ROCm Runtime Required";
    tdc.pszMainIcon         = TD_WARNING_ICON;
    tdc.pszMainInstruction  = L"AMD ROCm runtime was not found on this PC";
    tdc.pszContent          = L"Valinor needs the AMD ROCm (HIP SDK) runtime DLLs to run GPU inference and Autopilot. "
                              L"Choose how you would like to proceed:";
    tdc.cButtons            = (UINT) (sizeof(buttons) / sizeof(buttons[0]));
    tdc.pButtons            = buttons;
    tdc.nDefaultButton      = BTN_SELECT_DIR;

    int chosen = BTN_CONTINUE;
    if (SUCCEEDED(TaskDialogIndirect(&tdc, &chosen, nullptr, nullptr))) {
        if (chosen == BTN_SELECT_DIR) {
            handle_select_rocm_folder(app);
        } else if (chosen == BTN_INSTALL) {
            handle_install_rocm(app);
        }
    }
}

static void copy_text_to_clipboard(HWND hwnd, const std::string & text) {
    std::wstring w = utf8_to_wide(text);
    if (!OpenClipboard(hwnd)) {
        return;
    }
    EmptyClipboard();
    HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, (w.size() + 1) * sizeof(wchar_t));
    if (hg) {
        void * p = GlobalLock(hg);
        if (p) {
            std::memcpy(p, w.c_str(), (w.size() + 1) * sizeof(wchar_t));
            GlobalUnlock(hg);
            SetClipboardData(CF_UNICODETEXT, hg);
        }
    }
    CloseClipboard();
}

static LRESULT CALLBACK main_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (!g_app) {
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    LauncherApp & app = *g_app;

    switch (msg) {
        case WM_CREATE: {
            app.hwnd = hwnd;
            app.dpi  = (int) GetDpiForWindow(hwnd);
            if (app.dpi <= 0) app.dpi = 96;
            app.brush_bg   = CreateSolidBrush(RGB(244, 246, 250));
            app.brush_card = CreateSolidBrush(RGB(255, 255, 255));

            create_controls(app, hwnd);

            app.hw_mon.init();
            app.hw_telem = app.hw_mon.sample();
            const bool has_saved_tuning = load_settings(app);
            compute_safe_defaults_from_hw(app, !has_saved_tuning);
            refresh_profile_combo(app);
            push_config_to_ui(app);
            refresh_buttons_for_running_state(app);

            RECT rc = {};
            GetClientRect(hwnd, &rc);
            layout_window(app, rc.right - rc.left, rc.bottom - rc.top);

            if (!app.rocm_available) {
                append_launcher_log(app, "[launcher] ROCm runtime not detected. Select a ROCm folder or install AMD ROCm for Windows.");
                if (!app.suppress_prompt) {
                    PostMessageW(hwnd, WM_APP_ROCM_PROMPT, 0, 0);
                }
            }

            SetTimer(hwnd, TIMER_TELEMETRY_ID, 1000, nullptr);
            SetTimer(hwnd, TIMER_UI_FLUSH_ID,   150, nullptr);
            return 0;
        }

        case WM_APP_ROCM_PROMPT: {
            if (!app.rocm_available) {
                show_rocm_missing_dialog(app);
            }
            return 0;
        }

        case WM_SIZE: {
            const int W = LOWORD(lp);
            const int H = HIWORD(lp);
            if (W > 0 && H > 0) {
                layout_window(app, W, H);
                InvalidateRect(hwnd, nullptr, TRUE);
            }
            return 0;
        }

        case WM_DPICHANGED: {
            app.dpi = HIWORD(wp);
            if (app.dpi <= 0) app.dpi = 96;
            create_fonts(app);
            auto set_f = [](HWND h, HFONT f) { if (h && f) SendMessageW(h, WM_SETFONT, (WPARAM) f, FALSE); };
            set_f(app.btn_start_stop,   app.font_ui_bold);
            set_f(app.btn_open_webui,   app.font_ui);
            set_f(app.btn_copy_cli,     app.font_ui);
            set_f(app.btn_reset_safe,   app.font_ui);
            set_f(app.btn_rocm_browse,  app.font_ui_bold);
            set_f(app.btn_rocm_install, app.font_ui);
            set_f(app.btn_rocm_recheck, app.font_ui);
            set_f(app.lbl_profile,      app.font_ui_bold);
            set_f(app.cmb_profile,      app.font_ui);
            set_f(app.btn_prof_save,    app.font_ui);
            set_f(app.btn_prof_del,     app.font_ui);
            set_f(app.grp_files,      app.font_ui_bold);
            set_f(app.grp_cfg,        app.font_ui_bold);
            set_f(app.lbl_recent,     app.font_ui_bold);
            set_f(app.lbl_log,        app.font_ui_bold);
            set_f(app.edit_log,       app.font_mono);
            set_f(app.lbl_plan,       app.font_small);
            for (HWND h : { app.lbl_model, app.edit_model, app.btn_browse_model,
                            app.lbl_draft, app.edit_draft, app.btn_browse_draft,
                            app.lbl_vocab, app.edit_vocab, app.btn_browse_vocab,
                            app.lbl_mmproj, app.edit_mmproj, app.btn_browse_mmproj,
                            app.chk_autopilot, app.chk_ple_ram, app.lbl_ctx, app.cmb_ctx, app.lbl_ngl, app.edit_ngl,
                            app.lbl_batch, app.cmb_batch, app.lbl_ubatch, app.cmb_ubatch,
                            app.lbl_cache_ram, app.cmb_cache_ram, app.lbl_kv, app.cmb_kv,
                            app.lbl_topo, app.cmb_topo, app.lbl_nmax, app.cmb_nmax,
                            app.lbl_host, app.edit_host, app.lbl_port, app.edit_port,
                            app.lbl_extra, app.edit_extra, app.list_requests }) {
                set_f(h, app.font_ui);
            }
            for (HWND h : { app.btn_clear_model, app.btn_clear_draft, app.btn_clear_vocab, app.btn_clear_mmproj }) {
                set_f(h, app.font_small);
            }
            const RECT * prc = (const RECT *) lp;
            if (prc) {
                SetWindowPos(hwnd, nullptr, prc->left, prc->top,
                             prc->right - prc->left, prc->bottom - prc->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
            }
            return 0;
        }

        case WM_GETMINMAXINFO: {
            auto * mmi = (MINMAXINFO *) lp;
            mmi->ptMinTrackSize.x = app.s(920);
            mmi->ptMinTrackSize.y = app.s(680);
            return 0;
        }

        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdc = BeginPaint(hwnd, &ps);
            RECT rc = {};
            GetClientRect(hwnd, &rc);
            FillRect(hdc, &rc, app.brush_bg);
            paint_header_banner(app, hdc, rc);
            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_CTLCOLORSTATIC: {
            HDC hdc = (HDC) wp;
            HWND ctrl = (HWND) lp;
            SetBkMode(hdc, TRANSPARENT);
            if (ctrl == app.lbl_plan) {
                SetTextColor(hdc, RGB(46, 84, 138));
            } else {
                SetTextColor(hdc, RGB(35, 45, 63));
            }
            return (LRESULT) app.brush_bg;
        }

        case WM_TIMER: {
            if (wp == TIMER_TELEMETRY_ID) {
                app.hw_telem = app.hw_mon.sample();
                if (app.canvas_telem) {
                    InvalidateRect(app.canvas_telem, nullptr, FALSE);
                }
                // Repaint header banner for status pill changes
                RECT rc = {};
                GetClientRect(hwnd, &rc);
                rc.bottom = app.s(54);
                InvalidateRect(hwnd, &rc, FALSE);
            } else if (wp == TIMER_UI_FLUSH_ID) {
                flush_pending_ui_updates(app);
            }
            return 0;
        }

        case WM_APP_PROC_EXITED: {
            flush_pending_ui_updates(app);
            stop_server_process(app);
            RECT rc = {};
            GetClientRect(hwnd, &rc);
            rc.bottom = app.s(54);
            InvalidateRect(hwnd, &rc, FALSE);
            return 0;
        }

        case WM_COMMAND: {
            const int id   = LOWORD(wp);
            const int code = HIWORD(wp);

            if (id == IDC_BTN_START_STOP && code == BN_CLICKED) {
                if (app.server_running.load()) {
                    stop_server_process(app);
                } else if (!app.rocm_available) {
                    show_rocm_missing_dialog(app);
                } else {
                    start_server_process(app);
                }
                RECT rc = {};
                GetClientRect(hwnd, &rc);
                rc.bottom = app.s(54);
                InvalidateRect(hwnd, &rc, FALSE);
                return 0;
            }

            if (id == IDC_BTN_ROCM_BROWSE && code == BN_CLICKED) {
                handle_select_rocm_folder(app);
                return 0;
            }
            if (id == IDC_BTN_ROCM_INSTALL && code == BN_CLICKED) {
                handle_install_rocm(app);
                return 0;
            }
            if (id == IDC_BTN_ROCM_RECHECK && code == BN_CLICKED) {
                handle_recheck_rocm(app);
                return 0;
            }

            if (id == IDC_BTN_OPEN_WEBUI && code == BN_CLICKED) {
                pull_ui_to_config(app);
                std::string url;
                {
                    std::lock_guard<std::mutex> lk(app.mu);
                    url = app.log_state.listening_url;
                }
                if (url.empty()) {
                    std::string host = (app.cfg.host == "0.0.0.0") ? "127.0.0.1" : app.cfg.host;
                    url = "http://" + host + ":" + std::to_string(app.cfg.port);
                }
                ShellExecuteW(hwnd, L"open", utf8_to_wide(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                return 0;
            }

            if (id == IDC_BTN_COPY_CLI && code == BN_CLICKED) {
                pull_ui_to_config(app);
                LaunchSpec spec = build_launch_spec(app);
                std::string preview = format_launch_command_preview(spec);
                copy_text_to_clipboard(hwnd, preview);
                set_ctrl_text(app.lbl_plan, "Copied launch command to clipboard.");
                return 0;
            }

            if (id == IDC_BTN_RESET_SAFE && code == BN_CLICKED) {
                pull_ui_to_config(app);
                app.cfg.autopilot = true;
                app.cfg.ple_ram   = 0;
                app.cfg.topology  = 0;
                compute_safe_defaults_from_hw(app, true);
                push_config_to_ui(app);
                return 0;
            }

            if (id == IDC_CHK_PLE_RAM && code == BN_CLICKED && !app.updating_ui) {
                pull_ui_to_config(app);
                const bool want_ram = (SendMessageW(app.chk_ple_ram, BM_GETCHECK, 0, 0) == BST_CHECKED);
                app.cfg.ple_ram = want_ram ? 1 : 2;
                compute_safe_defaults_from_hw(app, false);
                push_config_to_ui(app);
                save_settings(app);
                return 0;
            }

            if (id == IDC_CMB_CTX && (code == CBN_SELCHANGE || code == CBN_KILLFOCUS) && !app.updating_ui) {
                pull_ui_to_config(app);
                if (code == CBN_SELCHANGE) {
                    const LRESULT sel = SendMessageW(app.cmb_ctx, CB_GETCURSEL, 0, 0);
                    if (sel != CB_ERR) {
                        wchar_t wbuf[64] = {};
                        if (SendMessageW(app.cmb_ctx, CB_GETLBTEXT, (WPARAM) sel, (LPARAM) wbuf) != CB_ERR) {
                            const int v = (int) std::wcstol(wbuf, nullptr, 10);
                            if (v > 0) {
                                app.cfg.n_ctx = v;
                            }
                        }
                    }
                }
                compute_safe_defaults_from_hw(app, false);
                push_config_to_ui(app);
                return 0;
            }

            if (id == IDC_CMB_CACHE_RAM && (code == CBN_SELCHANGE || code == CBN_KILLFOCUS) && !app.updating_ui) {
                pull_ui_to_config(app);
                if (code == CBN_SELCHANGE) {
                    const LRESULT sel = SendMessageW(app.cmb_cache_ram, CB_GETCURSEL, 0, 0);
                    if (sel != CB_ERR) {
                        wchar_t wbuf[64] = {};
                        if (SendMessageW(app.cmb_cache_ram, CB_GETLBTEXT, (WPARAM) sel, (LPARAM) wbuf) != CB_ERR) {
                            app.cfg.cache_ram = (int) std::wcstol(wbuf, nullptr, 10);
                        }
                    }
                }
                compute_safe_defaults_from_hw(app, false);
                push_config_to_ui(app);
                return 0;
            }

            // Config Profiles: Select / Save / Delete
            if (id == IDC_CMB_PROFILE && code == CBN_SELCHANGE && !app.updating_ui) {
                const LRESULT sel = SendMessageW(app.cmb_profile, CB_GETCURSEL, 0, 0);
                if (sel >= 0 && (size_t) sel < app.profiles.size()) {
                    const SavedProfileEntry chosen = app.profiles[(size_t) sel];
                    if (load_profile_from_file(chosen.file_path, app.cfg)) {
                        app.active_profile = chosen.name;
                        compute_safe_defaults_from_hw(app, false);
                        push_config_to_ui(app);
                        save_settings(app);
                        update_profile_delete_button(app);
                        const std::string suffix = app.server_running.load() ? " (restart server to apply)" : "";
                        set_ctrl_text(app.lbl_plan, "Loaded profile '" + chosen.name + "'" + suffix + ".  " + format_plan_strip(app));
                        append_launcher_log(app, "[launcher] Loaded profile '" + chosen.name + "'" + suffix + ".");
                    } else {
                        MessageBoxW(hwnd, L"Failed to read the selected profile file.", L"Valinor Launcher", MB_ICONERROR | MB_OK);
                    }
                }
                return 0;
            }
            if (id == IDC_CMB_PROFILE && code == CBN_EDITCHANGE && !app.updating_ui) {
                update_profile_delete_button(app);
                return 0;
            }
            if (id == IDC_BTN_PROF_SAVE && code == BN_CLICKED) {
                pull_ui_to_config(app);
                std::string prof_name = trim_copy(get_ctrl_text(app.cmb_profile));
                if (prof_name.empty()) {
                    prof_name = suggest_profile_name(app.cfg);
                }
                if (prof_name.empty()) {
                    MessageBoxW(hwnd,
                        L"Enter a profile name in the Profile box (or select a model first) to save a profile.",
                        L"Save Config Profile", MB_ICONINFORMATION | MB_OK);
                    SetFocus(app.cmb_profile);
                    return 0;
                }
                if (save_profile_to_dir(get_profiles_dir_p(), prof_name, app.cfg)) {
                    app.active_profile = prof_name;
                    refresh_profile_combo(app);
                    save_settings(app);
                    set_ctrl_text(app.lbl_plan, "Saved profile '" + prof_name + "'.");
                    append_launcher_log(app, "[launcher] Saved profile '" + prof_name + "'.");
                } else {
                    MessageBoxW(hwnd, L"Failed to save profile file.", L"Valinor Launcher", MB_ICONERROR | MB_OK);
                }
                return 0;
            }
            if (id == IDC_BTN_PROF_DELETE && code == BN_CLICKED) {
                const std::string prof_name = trim_copy(get_ctrl_text(app.cmb_profile));
                if (prof_name.empty()) {
                    return 0;
                }
                std::wstring prompt = L"Delete saved profile \"" + utf8_to_wide(prof_name) + L"\"?";
                if (MessageBoxW(hwnd, prompt.c_str(), L"Delete Config Profile", MB_ICONQUESTION | MB_YESNO | MB_DEFBUTTON2) == IDYES) {
                    if (delete_profile_from_dir(get_profiles_dir_p(), prof_name)) {
                        if (equals_ci(app.active_profile, prof_name)) {
                            app.active_profile.clear();
                        }
                        refresh_profile_combo(app);
                        save_settings(app);
                        set_ctrl_text(app.lbl_plan, "Deleted profile '" + prof_name + "'.");
                        append_launcher_log(app, "[launcher] Deleted profile '" + prof_name + "'.");
                    }
                }
                return 0;
            }

            // File Pickers & Clear buttons
            const wchar_t * GGUF_FILTER = L"GGUF Models (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0";
            const wchar_t * BIN_FILTER  = L"Draft Vocab (*.bin)\0*.bin\0All Files (*.*)\0*.*\0";

            if (id == IDC_BTN_BROWSE_MODEL && code == BN_CLICKED) {
                pull_ui_to_config(app);
                if (browse_file(hwnd, L"Select Target GGUF Model", GGUF_FILTER, app.cfg.model_path)) {
                    compute_safe_defaults_from_hw(app, true);
                    push_config_to_ui(app);
                    save_settings(app);
                }
                return 0;
            }
            if (id == IDC_BTN_CLEAR_MODEL && code == BN_CLICKED) {
                pull_ui_to_config(app);
                app.cfg.model_path.clear();
                compute_safe_defaults_from_hw(app, true);
                push_config_to_ui(app);
                return 0;
            }

            if (id == IDC_BTN_BROWSE_DRAFT && code == BN_CLICKED) {
                pull_ui_to_config(app);
                if (browse_file(hwnd, L"Select Drafter GGUF Model (-md)", GGUF_FILTER, app.cfg.draft_path)) {
                    compute_safe_defaults_from_hw(app, true);
                    push_config_to_ui(app);
                    save_settings(app);
                }
                return 0;
            }
            if (id == IDC_BTN_CLEAR_DRAFT && code == BN_CLICKED) {
                pull_ui_to_config(app);
                app.cfg.draft_path.clear();
                app.cfg.vocab_path.clear();
                compute_safe_defaults_from_hw(app, true);
                push_config_to_ui(app);
                return 0;
            }

            if (id == IDC_BTN_BROWSE_VOCAB && code == BN_CLICKED) {
                pull_ui_to_config(app);
                if (browse_file(hwnd, L"Select Draft Vocabulary (.bin)", BIN_FILTER, app.cfg.vocab_path)) {
                    push_config_to_ui(app);
                    save_settings(app);
                }
                return 0;
            }
            if (id == IDC_BTN_CLEAR_VOCAB && code == BN_CLICKED) {
                pull_ui_to_config(app);
                app.cfg.vocab_path.clear();
                push_config_to_ui(app);
                return 0;
            }

            if (id == IDC_BTN_BROWSE_MMPRJ && code == BN_CLICKED) {
                pull_ui_to_config(app);
                if (browse_file(hwnd, L"Select Vision Projector GGUF (--mmproj)", GGUF_FILTER, app.cfg.mmproj_path)) {
                    compute_safe_defaults_from_hw(app, false);
                    push_config_to_ui(app);
                    save_settings(app);
                }
                return 0;
            }
            if (id == IDC_BTN_CLEAR_MMPRJ && code == BN_CLICKED) {
                pull_ui_to_config(app);
                app.cfg.mmproj_path.clear();
                compute_safe_defaults_from_hw(app, false);
                push_config_to_ui(app);
                return 0;
            }

            // Recompute safe plan summary when topology changes
            if (id == IDC_CMB_TOPOLOGY && code == CBN_SELCHANGE && !app.updating_ui) {
                pull_ui_to_config(app);
                compute_safe_defaults_from_hw(app, true);
                push_config_to_ui(app);
                return 0;
            }
            break;
        }

        case WM_CLOSE: {
            pull_ui_to_config(app);
            save_settings(app);
            stop_server_process(app);
            DestroyWindow(hwnd);
            return 0;
        }

        case WM_DESTROY: {
            KillTimer(hwnd, TIMER_TELEMETRY_ID);
            KillTimer(hwnd, TIMER_UI_FLUSH_ID);
            if (app.h_job) {
                CloseHandle(app.h_job);
                app.h_job = nullptr;
            }
            if (app.brush_bg)   DeleteObject(app.brush_bg);
            if (app.brush_card) DeleteObject(app.brush_card);
            PostQuitMessage(0);
            return 0;
        }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ============================================================================
// Automated --self-test (Non-Interactive Subsystem Verification)
// ============================================================================
static int run_self_test(bool rocm_ok, const std::string & model_path, const std::string & draft_path, const std::string & out_file) {
    std::ostringstream oss;
    bool all_ok = true;

    oss << "=== valinor-launcher --self-test ===\n";
    oss << "DefaultPort=" << DEFAULT_SERVER_PORT << " | ROCmAvailable=" << (rocm_ok ? 1 : 0) << "\n";

    // 1. Hardware monitor (2 samples separated by 350ms for live CPU & GPU PDH deltas)
    ValinorHwMonitor mon;
    mon.init();
    Sleep(350);
    ValinorHwTelemetry t = mon.sample();
    oss << "HW Monitor: CPU=" << t.cpu_pct << "% | RAM=" << t.ram_used_mib << "/" << t.ram_total_mib
        << " MiB (" << t.ram_pct << "%) | GPU=" << (t.has_gpu ? t.primary_gpu.name : "NONE");
    if (t.has_gpu) {
        oss << " VRAM=" << t.primary_gpu.vram_used_mib << "/" << t.primary_gpu.vram_total_mib
            << " MiB (" << t.primary_gpu.vram_pct << "%) Util=" << t.primary_gpu.gpu_util_pct << "%";
    }
    oss << "\n";
    if (t.ram_total_mib == 0) {
        oss << "FAIL: RAM total was 0\n";
        all_ok = false;
    }

    // 2. Autopilot probe + plan (only when ROCm / llama-common.dll is available)
    if (rocm_ok) {
        valinor_hw_snapshot hw = valinor_probe_hw();
        oss << "Autopilot HW: probed=" << hw.probed << " gpus=" << hw.gpus.size()
            << " ram_avail=" << hw.ram_avail_mib << " MiB\n";
        if (!hw.probed || hw.gpus.empty()) {
            oss << "FAIL: valinor_probe_hw found no GPUs\n";
            all_ok = false;
        }

        if (!model_path.empty()) {
            valinor_model_snapshot m = valinor_probe_model(model_path, draft_path);
            valinor_user_overrides ov;
            ov.model_path = model_path;
            ov.draft_path = draft_path;
            valinor_plan plan = valinor_compute_plan(hw, m, ov);
            oss << valinor_format_plan_summary(plan, false) << "\n";
            if (!plan.active) {
                oss << "FAIL: plan inactive for test model: " << plan.skip_reason << "\n";
                all_ok = false;
            }
        }
    } else {
        LauncherConfig fallback_cfg;
        const uint64_t vtot  = t.has_gpu ? t.primary_gpu.vram_total_mib : 0;
        const uint64_t vused = t.has_gpu ? t.primary_gpu.vram_used_mib  : 0;
        const uint64_t vfree = (vtot > vused) ? (vtot - vused) : 0;
        apply_vram_ram_baseline_defaults(fallback_cfg, vtot, vfree, t.ram_avail_mib);
        oss << "ROCm-not-found fallback defaults: ctx=" << fallback_cfg.n_ctx
            << " batch=" << fallback_cfg.n_batch << " cache_ram=" << fallback_cfg.cache_ram
            << " port=" << fallback_cfg.port << "\n";
    }

    // 3. Log parser test on realistic llama-server timing lines
    ValinorLogState ls;
    ls.reset_for_start();
    ls.feed_line("0.04.828.062 I srv  llama_server: listening on http://127.0.0.1:18480", "12:00:00");
    if (ls.phase != ValinorServerPhase::READY || ls.listening_url != "http://127.0.0.1:18480") {
        oss << "FAIL: listening_url parse\n";
        all_ok = false;
    }
    ls.feed_line("0.15.289.626 I slot launch_slot_: id  0 | task 351 | processing task, is_child = 0", "12:00:01");
    ls.feed_line("0.18.525.670 I slot print_timing: id  0 | task 351 | n_gen =    365, tg = 120.75 t/s, tg_3s = 145.76 t/s", "12:00:04");
    if (ls.phase != ValinorServerPhase::DECODING || ls.current_tg_tps < 145.0) {
        oss << "FAIL: live tg_3s parse\n";
        all_ok = false;
    }
    ls.feed_line("0.18.747.885 I slot print_timing: id  0 | task 351 | prompt eval time =     221.59 ms /   110 tokens (    2.01 ms per token,   496.42 tokens per second)", "12:00:05");
    ls.feed_line("0.18.747.890 I slot print_timing: id  0 | task 351 |        eval time =    3236.63 ms /   400 tokens (    8.11 ms per token,   123.28 tokens per second)", "12:00:05");
    ls.feed_line("0.18.747.890 I slot print_timing: id  0 | task 351 |       total time =    3458.22 ms /   510 tokens", "12:00:05");
    ls.feed_line("0.18.747.898 I slot print_timing: id  0 | task 351 | draft acceptance = 0.76341 (  242 accepted /   317 generated), mean len =  2.54", "12:00:05");
    ls.feed_line("0.18.748.184 I [mem] gpu ROCm0: free 1767 MiB, kv 786 MiB, pool 5497/5497 experts (10952 MiB), arena 0/0 MiB, hit 85.4% of 565272 probes", "12:00:05");
    ls.feed_line("0.18.748.187 I slot      release: id  0 | task 351 | stop processing: n_tokens = 509, truncated = 0", "12:00:05");

    if (ls.recent_requests.size() != 1 ||
        ls.recent_requests[0].prompt_tokens != 110 ||
        ls.recent_requests[0].gen_tokens != 400 ||
        !ls.recent_requests[0].has_draft ||
        ls.recent_requests[0].draft_acc_pct < 76.0 ||
        !ls.has_moe_stats || ls.moe_hit_pct < 85.0) {
        oss << "FAIL: completed request / MoE parse\n";
        all_ok = false;
    }

    // 4. Verify llama-server.exe co-located
    std::error_code ec;
    fs::path srv = fs::path(get_exe_dir_w()) / "llama-server.exe";
    oss << "Co-located llama-server.exe: " << srv.string()
        << " (exists=" << fs::is_regular_file(srv, ec) << ")\n";
    if (!fs::is_regular_file(srv, ec)) {
        oss << "FAIL: llama-server.exe not found next to valinor-launcher.exe\n";
        all_ok = false;
    }

    // 5. Config Profiles save/list/load/overwrite/delete round-trip test
    {
        fs::path tmp_prof_dir = fs::temp_directory_path(ec) / L"valinor-launcher-profile-selftest";
        fs::remove_all(tmp_prof_dir, ec);

        LauncherConfig p1;
        p1.model_path   = "C:\\Models\\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
        p1.draft_path   = "C:\\Models\\dflash-Qwen4-35B-A3B-Q8_0.gguf";
        p1.vocab_path   = "C:\\Models\\en-fr.bin";
        p1.mmproj_path  = "C:\\Models\\mmproj.gguf";
        p1.autopilot    = false;
        p1.n_ctx        = 131072;
        p1.n_batch      = 16384;
        p1.n_ubatch     = 4096;
        p1.cache_ram    = 8192;
        p1.n_gpu_layers = 48;
        p1.kv_preset    = "q8_0 / q8_0";
        p1.topology     = 2;
        p1.ple_ram      = 2;
        p1.draft_nmax   = "5";
        p1.host         = "0.0.0.0";
        p1.port         = 19001;
        p1.extra_args   = "--parallel 2 --metrics";

        LauncherConfig p2;
        p2.model_path = "C:\\Models\\NemoChonk-Nano-IQ3_XXS.gguf";
        p2.port       = 18480;

        bool prof_ok = save_profile_to_dir(tmp_prof_dir, "Qwen4 / Fast:Test", p1)
                    && save_profile_to_dir(tmp_prof_dir, "Alpha NemoChonk", p2);
        auto listed = list_profiles_in_dir(tmp_prof_dir);
        prof_ok = prof_ok && listed.size() == 2
               && listed[0].name == "Alpha NemoChonk"
               && listed[1].name == "Qwen4 / Fast:Test";

        LauncherConfig loaded;
        if (prof_ok) {
            prof_ok = load_profile_from_file(listed[1].file_path, loaded)
                   && loaded.model_path   == p1.model_path
                   && loaded.draft_path   == p1.draft_path
                   && loaded.vocab_path   == p1.vocab_path
                   && loaded.mmproj_path  == p1.mmproj_path
                   && loaded.autopilot    == p1.autopilot
                   && loaded.n_ctx        == p1.n_ctx
                   && loaded.n_batch      == p1.n_batch
                   && loaded.n_ubatch     == p1.n_ubatch
                   && loaded.cache_ram    == p1.cache_ram
                   && loaded.n_gpu_layers == p1.n_gpu_layers
                   && loaded.kv_preset    == p1.kv_preset
                   && loaded.topology     == p1.topology
                   && loaded.ple_ram      == p1.ple_ram
                   && loaded.draft_nmax   == p1.draft_nmax
                   && loaded.host         == p1.host
                   && loaded.port         == p1.port
                   && loaded.extra_args   == p1.extra_args;
        }

        // Overwrite case-insensitively without creating a duplicate file
        p1.port = 19002;
        prof_ok = prof_ok && save_profile_to_dir(tmp_prof_dir, "qwen4 / fast:test", p1);
        auto listed2 = list_profiles_in_dir(tmp_prof_dir);
        LauncherConfig reloaded;
        prof_ok = prof_ok && listed2.size() == 2
               && load_profile_from_file(listed2[1].file_path, reloaded)
               && reloaded.port == 19002;

        // Delete one profile
        prof_ok = prof_ok && delete_profile_from_dir(tmp_prof_dir, "Alpha NemoChonk");
        auto listed3 = list_profiles_in_dir(tmp_prof_dir);
        prof_ok = prof_ok && listed3.size() == 1;

        fs::remove_all(tmp_prof_dir, ec);

        // Verify PLE env emission in build_launch_spec (0=Auto omitted, 1=RAM -> 1, 2=Disk -> 0)
        LauncherApp spec_app;
        spec_app.cfg.model_path = p1.model_path;
        auto find_override = [](const LaunchSpec & sp, const char * k) -> std::string {
            for (const auto & kv : sp.env_overrides) {
                if (kv.first == k) return kv.second;
            }
            return "";
        };
        spec_app.cfg.ple_ram = 0;
        prof_ok = prof_ok && find_override(build_launch_spec(spec_app), "LLAMA_PLE_RAM").empty();
        spec_app.cfg.ple_ram = 1;
        prof_ok = prof_ok && find_override(build_launch_spec(spec_app), "LLAMA_PLE_RAM") == "1";
        spec_app.cfg.ple_ram = 2;
        prof_ok = prof_ok && find_override(build_launch_spec(spec_app), "LLAMA_PLE_RAM") == "0";

        oss << "Config Profiles round-trip: " << (prof_ok ? "PASS" : "FAIL") << "\n";
        if (!prof_ok) {
            all_ok = false;
        }
    }

    oss << (all_ok ? "SELF_TEST: PASS\n" : "SELF_TEST: FAIL\n");

    const std::string report = oss.str();
    if (!out_file.empty()) {
        std::ofstream f(utf8_to_wide(out_file));
        f << report;
    }
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE * fp = nullptr;
        freopen_s(&fp, "CONOUT$", "w", stdout);
        std::fwrite(report.data(), 1, report.size(), stdout);
        std::fflush(stdout);
    }
    return all_ok ? 0 : 1;
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR, int nCmdShow) {
    HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    // Parse optional CLI args (--self-test, --simulate-no-rocm, --no-prompt, --model, --draft, --out)
    int argc = 0;
    LPWSTR * argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    bool self_test        = false;
    bool simulate_no_rocm = false;
    bool no_prompt        = false;
    std::string test_model, test_draft, test_out;
    if (argv) {
        for (int i = 1; i < argc; ++i) {
            std::string a = wide_to_utf8(argv[i]);
            if (a == "--self-test") {
                self_test = true;
            } else if (a == "--simulate-no-rocm") {
                simulate_no_rocm = true;
            } else if (a == "--no-prompt") {
                no_prompt = true;
            } else if (a == "--model" && i + 1 < argc) {
                test_model = wide_to_utf8(argv[++i]);
            } else if (a == "--draft" && i + 1 < argc) {
                test_draft = wide_to_utf8(argv[++i]);
            } else if (a == "--out" && i + 1 < argc) {
                test_out = wide_to_utf8(argv[++i]);
            }
        }
        LocalFree(argv);
    }

    // 1. Discover ROCm DLL paths BEFORE any delay-loaded llama-common.dll call!
    std::string load_err;
    bool rocm_ok = false;
    if (simulate_no_rocm) {
        load_err = "Simulated ROCm-not-found mode (--simulate-no-rocm).";
    } else {
        setup_rocm_dll_paths(L"", true);
        rocm_ok = ensure_llama_common_available(load_err);
    }

    if (self_test) {
        int rc = run_self_test(rocm_ok, test_model, test_draft, test_out);
        if (SUCCEEDED(co_hr)) CoUninitialize();
        return rc;
    }

    // Enable Per-Monitor V2 DPI awareness explicitly before creating windows
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    INITCOMMONCONTROLSEX icc = {};
    icc.dwSize = sizeof(icc);
    icc.dwICC  = ICC_WIN95_CLASSES | ICC_LISTVIEW_CLASSES | ICC_STANDARD_CLASSES;
    InitCommonControlsEx(&icc);

    LauncherApp app;
    app.hinst            = hInstance;
    app.rocm_available   = rocm_ok;
    app.simulate_no_rocm = simulate_no_rocm;
    app.suppress_prompt  = no_prompt;
    app.rocm_error       = load_err;
    g_app = &app;

    WNDCLASSEXW wc = {};
    wc.cbSize        = sizeof(wc);
    wc.style         = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc   = main_wnd_proc;
    wc.hInstance     = hInstance;
    wc.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = (HBRUSH) (COLOR_WINDOW + 1);
    wc.lpszClassName = L"ValinorTPLauncherWnd";
    RegisterClassExW(&wc);

    // Create window, then size accurately for its actual monitor DPI (clamped to work area)
    HWND hwnd = CreateWindowExW(
        0,
        L"ValinorTPLauncherWnd",
        L"Valinor Configurator & Launcher",
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, 1120, 815,
        nullptr, nullptr, hInstance, nullptr);
    if (!hwnd) {
        return 1;
    }

    const int win_dpi = (int) GetDpiForWindow(hwnd);
    int target_w = MulDiv(1120, win_dpi > 0 ? win_dpi : 96, 96);
    int target_h = MulDiv(815,  win_dpi > 0 ? win_dpi : 96, 96);
    HMONITOR hmon = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    MONITORINFO mi = {};
    mi.cbSize = sizeof(mi);
    if (hmon && GetMonitorInfoW(hmon, &mi)) {
        const int max_w = (int) (mi.rcWork.right - mi.rcWork.left) - 40;
        const int max_h = (int) (mi.rcWork.bottom - mi.rcWork.top) - 40;
        target_w = std::min(target_w, max_w);
        target_h = std::min(target_h, max_h);
    }
    SetWindowPos(hwnd, nullptr, 0, 0, target_w, target_h, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    MSG msg = {};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (!IsDialogMessageW(hwnd, &msg)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    g_app = nullptr;
    if (SUCCEEDED(co_hr)) {
        CoUninitialize();
    }
    return (int) msg.wParam;
}
