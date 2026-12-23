#include "platform-dialogs.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <shlobj.h>
#include <shobjidl.h>

namespace {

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

struct ComInitGuard {
    bool ok = false;
    ComInitGuard() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        ok = SUCCEEDED(hr);
    }
    ~ComInitGuard() {
        if (ok) CoUninitialize();
    }
};

} // namespace

bool valinor_has_gui_display() {
    return true;
}

std::string valinor_dialog_open_file(const std::string & title, const std::string & filter_kind, const std::string & initial_dir) {
    ComInitGuard com;
    wchar_t file_buf[MAX_PATH * 4] = {};
    OPENFILENAMEW ofn = {};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFile   = file_buf;
    ofn.nMaxFile    = (DWORD) (sizeof(file_buf) / sizeof(file_buf[0]));
    std::wstring wtitle = to_wide(title);
    ofn.lpstrTitle  = wtitle.c_str();
    std::wstring wdir = to_wide(initial_dir);
    if (!wdir.empty()) {
        ofn.lpstrInitialDir = wdir.c_str();
    }
    if (filter_kind == "bin") {
        ofn.lpstrFilter = L"Vocab / Binary Files (*.bin)\0*.bin\0All Files (*.*)\0*.*\0";
    } else if (filter_kind == "gguf") {
        ofn.lpstrFilter = L"GGUF Models (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0";
    } else {
        ofn.lpstrFilter = L"All Files (*.*)\0*.*\0";
    }
    ofn.nFilterIndex = 1;
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        return to_utf8(file_buf);
    }
    return "";
}

std::string valinor_dialog_open_folder(const std::string & title, const std::string & initial_dir) {
    ComInitGuard com;
    IFileOpenDialog * dlg = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_IFileOpenDialog, (void **) &dlg);
    if (SUCCEEDED(hr) && dlg) {
        DWORD opts = 0;
        if (SUCCEEDED(dlg->GetOptions(&opts))) {
            dlg->SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM);
        }
        std::wstring wtitle = to_wide(title);
        dlg->SetTitle(wtitle.c_str());
        if (!initial_dir.empty()) {
            IShellItem * folder = nullptr;
            if (SUCCEEDED(SHCreateItemFromParsingName(to_wide(initial_dir).c_str(), nullptr, IID_PPV_ARGS(&folder))) && folder) {
                dlg->SetFolder(folder);
                folder->Release();
            }
        }
        std::string result;
        if (SUCCEEDED(dlg->Show(nullptr))) {
            IShellItem * item = nullptr;
            if (SUCCEEDED(dlg->GetResult(&item)) && item) {
                PWSTR path = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path) {
                    result = to_utf8(path);
                    CoTaskMemFree(path);
                }
                item->Release();
            }
        }
        dlg->Release();
        return result;
    }
    return "";
}

bool valinor_open_url(const std::string & url) {
    std::wstring w = to_wide(url);
    return (INT_PTR) ShellExecuteW(nullptr, L"open", w.c_str(), nullptr, nullptr, SW_SHOWNORMAL) > 32;
}

bool valinor_copy_to_clipboard(const std::string & text) {
    std::wstring w = to_wide(text);
    if (!OpenClipboard(nullptr)) {
        return false;
    }
    EmptyClipboard();
    size_t bytes = (w.size() + 1) * sizeof(wchar_t);
    HGLOBAL hg = GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (!hg) {
        CloseClipboard();
        return false;
    }
    void * dst = GlobalLock(hg);
    if (dst) {
        std::memcpy(dst, w.c_str(), bytes);
        GlobalUnlock(hg);
    }
    SetClipboardData(CF_UNICODETEXT, hg);
    CloseClipboard();
    return true;
}

#else // Linux / POSIX

#include <sys/wait.h>
#include <unistd.h>

namespace {

static std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static bool has_cmd(const char * name) {
    std::string cmd = std::string("command -v ") + name + " >/dev/null 2>&1";
    return std::system(cmd.c_str()) == 0;
}

static std::string run_capture_first_line(const std::string & cmd) {
    FILE * fp = popen(cmd.c_str(), "r");
    if (!fp) return "";
    char buf[4096] = {};
    std::string out;
    if (fgets(buf, sizeof(buf), fp)) {
        out = buf;
    }
    int status = pclose(fp);
    if (status != 0) return "";
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return out;
}

} // namespace

bool valinor_has_gui_display() {
    const char * d = std::getenv("DISPLAY");
    const char * w = std::getenv("WAYLAND_DISPLAY");
    return (d && d[0]) || (w && w[0]);
}

std::string valinor_dialog_open_file(const std::string & title, const std::string & filter_kind, const std::string & initial_dir) {
    if (!valinor_has_gui_display()) {
        return "";
    }
    if (has_cmd("zenity")) {
        std::string cmd = "zenity --file-selection --title=" + shell_quote(title);
        if (filter_kind == "gguf") {
            cmd += " --file-filter='GGUF Models | *.gguf' --file-filter='All files | *'";
        } else if (filter_kind == "bin") {
            cmd += " --file-filter='Vocab Files | *.bin' --file-filter='All files | *'";
        }
        if (!initial_dir.empty()) {
            std::string dir = initial_dir;
            if (dir.back() != '/') dir += '/';
            cmd += " --filename=" + shell_quote(dir);
        }
        cmd += " 2>/dev/null";
        return run_capture_first_line(cmd);
    }
    if (has_cmd("kdialog")) {
        std::string start = initial_dir.empty() ? "." : initial_dir;
        std::string filt = (filter_kind == "gguf") ? "*.gguf|GGUF Models"
                         : (filter_kind == "bin")  ? "*.bin|Vocab Files"
                                                   : "*|All Files";
        std::string cmd = "kdialog --getopenfilename " + shell_quote(start) + " " + shell_quote(filt)
            + " --title " + shell_quote(title) + " 2>/dev/null";
        return run_capture_first_line(cmd);
    }
    return "";
}

std::string valinor_dialog_open_folder(const std::string & title, const std::string & initial_dir) {
    if (!valinor_has_gui_display()) {
        return "";
    }
    if (has_cmd("zenity")) {
        std::string cmd = "zenity --file-selection --directory --title=" + shell_quote(title);
        if (!initial_dir.empty()) {
            std::string dir = initial_dir;
            if (dir.back() != '/') dir += '/';
            cmd += " --filename=" + shell_quote(dir);
        }
        cmd += " 2>/dev/null";
        return run_capture_first_line(cmd);
    }
    if (has_cmd("kdialog")) {
        std::string start = initial_dir.empty() ? "." : initial_dir;
        std::string cmd = "kdialog --getexistingdirectory " + shell_quote(start)
            + " --title " + shell_quote(title) + " 2>/dev/null";
        return run_capture_first_line(cmd);
    }
    return "";
}

bool valinor_open_url(const std::string & url) {
    if (!valinor_has_gui_display()) return false;
    std::string cmd = "xdg-open " + shell_quote(url) + " >/dev/null 2>&1 &";
    return std::system(cmd.c_str()) == 0;
}

bool valinor_copy_to_clipboard(const std::string & text) {
    const char * tool = nullptr;
    if (has_cmd("wl-copy")) tool = "wl-copy";
    else if (has_cmd("xclip")) tool = "xclip -selection clipboard";
    else if (has_cmd("xsel")) tool = "xsel --clipboard --input";
    if (!tool) return false;
    FILE * fp = popen(tool, "w");
    if (!fp) return false;
    fwrite(text.data(), 1, text.size(), fp);
    return pclose(fp) == 0;
}

#endif
