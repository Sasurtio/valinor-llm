#if defined(_WIN32)

#include "webview-host.h"
#include "updater.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <unknwn.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ============================================================================
// Minimal Official Microsoft WebView2 COM ABI Declarations
// (Zero NuGet / zero WebView2Loader.dll required — loads EdgeWebView directly)
// ============================================================================
struct EventRegistrationToken {
    int64_t value;
};

enum COREWEBVIEW2_MOVE_FOCUS_REASON {
    COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC = 0,
    COREWEBVIEW2_MOVE_FOCUS_REASON_NEXT         = 1,
    COREWEBVIEW2_MOVE_FOCUS_REASON_PREVIOUS     = 2,
};

struct ICoreWebView2Settings;
struct ICoreWebView2;
struct ICoreWebView2Controller;
struct ICoreWebView2Environment;
struct ICoreWebView2CreateCoreWebView2ControllerCompletedHandler;
struct ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler;

// IID: e562e4f0-d7fa-43ac-8d71-c05150499f00
struct ICoreWebView2Settings : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_IsScriptEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsScriptEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsWebMessageEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsWebMessageEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AreDefaultScriptDialogsEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_AreDefaultScriptDialogsEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsStatusBarEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsStatusBarEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AreDevToolsEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_AreDevToolsEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AreDefaultContextMenusEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_AreDefaultContextMenusEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_AreHostObjectsAllowed(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_AreHostObjectsAllowed(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsZoomControlEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsZoomControlEnabled(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_IsBuiltInErrorPageEnabled(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsBuiltInErrorPageEnabled(BOOL) = 0;
};

// IID: 76eceacb-0462-4d94-ac83-423a6793775e
struct ICoreWebView2 : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_Settings(ICoreWebView2Settings **) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Source(LPWSTR *) = 0;
    virtual HRESULT STDMETHODCALLTYPE Navigate(LPCWSTR uri) = 0;
    virtual HRESULT STDMETHODCALLTYPE NavigateToString(LPCWSTR htmlContent) = 0;
};

// IID: 4d00c0d1-9434-4eb6-8078-8697a560334f
struct ICoreWebView2Controller : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE get_IsVisible(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_IsVisible(BOOL) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_Bounds(RECT *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_Bounds(RECT) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ZoomFactor(double *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_ZoomFactor(double) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_ZoomFactorChanged(IUnknown *, EventRegistrationToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_ZoomFactorChanged(EventRegistrationToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE SetBoundsAndZoomFactor(RECT, double) = 0;
    virtual HRESULT STDMETHODCALLTYPE MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_MoveFocusRequested(IUnknown *, EventRegistrationToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_MoveFocusRequested(EventRegistrationToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_GotFocus(IUnknown *, EventRegistrationToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_GotFocus(EventRegistrationToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_LostFocus(IUnknown *, EventRegistrationToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_LostFocus(EventRegistrationToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE add_AcceleratorKeyPressed(IUnknown *, EventRegistrationToken *) = 0;
    virtual HRESULT STDMETHODCALLTYPE remove_AcceleratorKeyPressed(EventRegistrationToken) = 0;
    virtual HRESULT STDMETHODCALLTYPE get_ParentWindow(HWND *) = 0;
    virtual HRESULT STDMETHODCALLTYPE put_ParentWindow(HWND) = 0;
    virtual HRESULT STDMETHODCALLTYPE NotifyParentWindowPositionChanged() = 0;
    virtual HRESULT STDMETHODCALLTYPE Close() = 0;
    virtual HRESULT STDMETHODCALLTYPE get_CoreWebView2(ICoreWebView2 **) = 0;
};

// IID: b96d755e-0319-4e92-a296-23436f46a1fc
struct ICoreWebView2Environment : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateCoreWebView2Controller(
        HWND parentWindow,
        ICoreWebView2CreateCoreWebView2ControllerCompletedHandler * handler) = 0;
};

// IID: 4e8a3389-c9d8-4bd2-b6b5-124fee6cc14d
struct ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(HRESULT errorCode, ICoreWebView2Environment * result) = 0;
};

// IID: 6c4819f3-c9b7-4260-8127-c9f5bde7f68c
struct ICoreWebView2CreateCoreWebView2ControllerCompletedHandler : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Invoke(HRESULT errorCode, ICoreWebView2Controller * result) = 0;
};

enum class WebView2RuntimeType : int { installed = 0, embedded = 1 };

using CreateWebViewEnvInternal_t = HRESULT(STDMETHODCALLTYPE *)(
    bool, WebView2RuntimeType, PCWSTR, IUnknown *,
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *);

using CreateCoreWebView2EnvWithOptions_t = HRESULT(STDMETHODCALLTYPE *)(
    PCWSTR, PCWSTR, IUnknown *,
    ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *);

static std::wstring utf8_to_w(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), w.data(), n);
    return w;
}

static std::wstring read_reg_str(HKEY root, const wchar_t * subkey, const wchar_t * val_name) {
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD sz = sizeof(buf);
    if (RegGetValueW(root, subkey, val_name, RRF_RT_REG_SZ, nullptr, buf, &sz) == ERROR_SUCCESS && buf[0]) {
        return buf;
    }
    return L"";
}

static std::wstring find_embedded_webview_dll() {
    std::error_code ec;
    // Official Edge WebView2 Runtime Evergreen Client GUID
    const wchar_t * keys[] = {
        L"SOFTWARE\\WOW6432Node\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
        L"SOFTWARE\\Microsoft\\EdgeUpdate\\Clients\\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",
    };
    const HKEY roots[] = { HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER };
    const wchar_t * base_dirs[] = {
        L"C:\\Program Files (x86)\\Microsoft\\EdgeWebView\\Application",
        L"C:\\Program Files\\Microsoft\\EdgeWebView\\Application",
    };

    for (HKEY r : roots) {
        for (const wchar_t * k : keys) {
            std::wstring ver = read_reg_str(r, k, L"pv");
            if (!ver.empty()) {
                for (const wchar_t * bd : base_dirs) {
                    fs::path dll = fs::path(bd) / ver / L"EBWebView" / L"x64" / L"EmbeddedBrowserWebView.dll";
                    if (fs::is_regular_file(dll, ec)) return dll.wstring();
                }
                wchar_t lad[MAX_PATH] = {};
                if (GetEnvironmentVariableW(L"LOCALAPPDATA", lad, MAX_PATH) > 0) {
                    fs::path dll = fs::path(lad) / L"Microsoft" / L"EdgeWebView" / L"Application" / ver / L"EBWebView" / L"x64" / L"EmbeddedBrowserWebView.dll";
                    if (fs::is_regular_file(dll, ec)) return dll.wstring();
                }
            }
        }
    }

    // Fallback: scan EdgeWebView\Application directly for newest version directory
    for (const wchar_t * bd : base_dirs) {
        fs::path root(bd);
        if (!fs::is_directory(root, ec)) continue;
        std::vector<fs::path> vers;
        for (const auto & e : fs::directory_iterator(root, ec)) {
            if (e.is_directory(ec)) {
                fs::path dll = e.path() / L"EBWebView" / L"x64" / L"EmbeddedBrowserWebView.dll";
                if (fs::is_regular_file(dll, ec)) vers.push_back(dll);
            }
        }
        if (!vers.empty()) {
            std::sort(vers.rbegin(), vers.rend());
            return vers.front().wstring();
        }
    }
    return L"";
}

struct WebViewHostState {
    HWND                    hwnd       = nullptr;
    ICoreWebView2Controller * controller = nullptr;
    ICoreWebView2           * webview    = nullptr;
    std::wstring            url;
    int                     min_w      = 960;
    int                     min_h      = 640;
    std::atomic<bool>     * should_exit = nullptr;
    bool                    init_failed = false;

    void resize_webview() {
        if (!controller || !hwnd) return;
        RECT rc = {};
        GetClientRect(hwnd, &rc);
        controller->put_Bounds(rc);
    }
};

class ControllerCompletedHandler final : public ICoreWebView2CreateCoreWebView2ControllerCompletedHandler {
public:
    explicit ControllerCompletedHandler(WebViewHostState * st) : st_(st) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void ** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = static_cast<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler *>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++ref_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Controller * ctrl) override {
        if (FAILED(hr) || !ctrl) {
            st_->init_failed = true;
            return S_OK;
        }
        st_->controller = ctrl;
        ctrl->AddRef();
        ctrl->get_CoreWebView2(&st_->webview);
        if (st_->webview) {
            ICoreWebView2Settings * settings = nullptr;
            if (SUCCEEDED(st_->webview->get_Settings(&settings)) && settings) {
                settings->put_IsScriptEnabled(TRUE);
                settings->put_AreDefaultScriptDialogsEnabled(TRUE);
                settings->put_IsStatusBarEnabled(FALSE);
                settings->put_AreDevToolsEnabled(TRUE);
                settings->Release();
            }
            st_->resize_webview();
            ctrl->put_IsVisible(TRUE);
            st_->webview->Navigate(st_->url.c_str());
        }
        return S_OK;
    }
private:
    std::atomic<ULONG> ref_{ 1 };
    WebViewHostState * st_;
};

class EnvCompletedHandler final : public ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler {
public:
    explicit EnvCompletedHandler(WebViewHostState * st) : st_(st) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void ** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = static_cast<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler *>(this);
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++ref_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --ref_;
        if (r == 0) delete this;
        return r;
    }
    HRESULT STDMETHODCALLTYPE Invoke(HRESULT hr, ICoreWebView2Environment * env) override {
        if (FAILED(hr) || !env) {
            st_->init_failed = true;
            return S_OK;
        }
        auto * handler = new ControllerCompletedHandler(st_);
        env->CreateCoreWebView2Controller(st_->hwnd, handler);
        handler->Release();
        return S_OK;
    }
private:
    std::atomic<ULONG> ref_{ 1 };
    WebViewHostState * st_;
};

static LRESULT CALLBACK host_wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    auto * st = reinterpret_cast<WebViewHostState *>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_SIZE:
            if (st) st->resize_webview();
            return 0;
        case WM_MOVE:
        case WM_MOVING:
            if (st && st->controller) st->controller->NotifyParentWindowPositionChanged();
            break;
        case WM_GETMINMAXINFO:
            if (st) {
                auto * mmi = reinterpret_cast<MINMAXINFO *>(lp);
                UINT dpi = GetDpiForWindow(hwnd);
                if (dpi == 0) dpi = 96;
                RECT rc = { 0, 0, MulDiv(st->min_w, (int) dpi, 96), MulDiv(st->min_h, (int) dpi, 96) };
                AdjustWindowRectExForDpi(&rc, WS_OVERLAPPEDWINDOW, FALSE, 0, dpi);
                mmi->ptMinTrackSize.x = rc.right - rc.left;
                mmi->ptMinTrackSize.y = rc.bottom - rc.top;
                return 0;
            }
            break;
        case WM_TIMER:
            if (wp == 1 && st) {
                if (st->should_exit && st->should_exit->load()) {
                    DestroyWindow(hwnd);
                } else if (st->init_failed) {
                    // Fallback: open in default browser and close broken host window
                    ShellExecuteW(nullptr, L"open", st->url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
                    DestroyWindow(hwnd);
                }
            }
            return 0;
        case WM_DESTROY:
            if (st) {
                if (st->webview)    { st->webview->Release(); st->webview = nullptr; }
                if (st->controller) { st->controller->Close(); st->controller->Release(); st->controller = nullptr; }
            }
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

} // namespace

int valinor_run_webview_window(const ValinorWindowOptions & opts, std::atomic<bool> & should_exit) {
    if (opts.headless) {
        if (opts.open_browser_if_headless) {
            std::wstring wurl = utf8_to_w(opts.url);
            ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        while (!should_exit.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        return 0;
    }

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    HRESULT com_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);

    WebViewHostState st;
    st.url         = utf8_to_w(opts.url);
    st.min_w       = opts.min_width;
    st.min_h       = opts.min_height;
    st.should_exit = &should_exit;

    HINSTANCE hinst = GetModuleHandleW(nullptr);
    HICON h_icon_big = static_cast<HICON>(LoadImageW(
        hinst, MAKEINTRESOURCEW(101), IMAGE_ICON,
        GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
    HICON h_icon_sm = static_cast<HICON>(LoadImageW(
        hinst, MAKEINTRESOURCEW(101), IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));

    WNDCLASSEXW wc = {};
    wc.cbSize        = sizeof(wc);
    wc.lpfnWndProc   = host_wnd_proc;
    wc.hInstance     = hinst;
    wc.hIcon         = h_icon_big;
    wc.hIconSm       = h_icon_sm;
    wc.hCursor       = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(RGB(6, 13, 9));
    wc.lpszClassName = L"ValinorWebViewHost";
    RegisterClassExW(&wc);

    // Convert requested logical CSS client dimensions (DIPs) to DPI-scaled outer window pixels
    // so the WebView2 viewport opens cleanly at the exact 2-column width on 100%..200% Windows scaling.
    UINT dpi = GetDpiForSystem();
    if (dpi == 0) dpi = 96;
    RECT wa = { 0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN) };
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    const int wa_w = std::max(640, (int) (wa.right - wa.left));
    const int wa_h = std::max(480, (int) (wa.bottom - wa.top));

    RECT rc = { 0, 0, MulDiv(opts.width, (int) dpi, 96), MulDiv(opts.height, (int) dpi, 96) };
    AdjustWindowRectExForDpi(&rc, WS_OVERLAPPEDWINDOW, FALSE, 0, dpi);
    int w = std::min((int) (rc.right - rc.left), std::max(640, wa_w - 24));
    int h = std::min((int) (rc.bottom - rc.top), std::max(480, wa_h - 24));
    int x = wa.left + std::max(0, (wa_w - w) / 2);
    int y = wa.top  + std::max(0, (wa_h - h) / 2);

    std::wstring wtitle = utf8_to_w(opts.title);
    HWND hwnd = CreateWindowExW(
        0, wc.lpszClassName, wtitle.c_str(),
        WS_OVERLAPPEDWINDOW | WS_VISIBLE,
        x, y, w, h, nullptr, nullptr, hinst, nullptr);
    if (!hwnd) {
        if (SUCCEEDED(com_hr)) CoUninitialize();
        return 1;
    }
    st.hwnd = hwnd;
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&st));
    if (h_icon_big) SendMessageW(hwnd, WM_SETICON, ICON_BIG,   reinterpret_cast<LPARAM>(h_icon_big));
    if (h_icon_sm)  SendMessageW(hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(h_icon_sm));

    // Enable Windows 10/11 dark title bar (DWMWA_USE_IMMERSIVE_DARK_MODE = 20)
    BOOL dark = TRUE;
    DwmSetWindowAttribute(hwnd, 20, &dark, sizeof(dark));

    std::wstring udf = (fs::u8path(valinor_get_data_dir()) / L"webview2").wstring();
    auto * env_handler = new EnvCompletedHandler(&st);
    HRESULT hr = E_FAIL;

    // 1. Prefer WebView2Loader.dll if bundled beside the exe
    HMODULE h_loader = LoadLibraryW(L"WebView2Loader.dll");
    if (h_loader) {
        auto fn = reinterpret_cast<CreateCoreWebView2EnvWithOptions_t>(
            GetProcAddress(h_loader, "CreateCoreWebView2EnvironmentWithOptions"));
        if (fn) {
            hr = fn(nullptr, udf.c_str(), nullptr, env_handler);
        }
    }

    // 2. Otherwise invoke Edge WebView2 Runtime directly (zero loader DLL required!)
    if (FAILED(hr)) {
        std::wstring emb_dll = find_embedded_webview_dll();
        if (!emb_dll.empty()) {
            HMODULE h_emb = LoadLibraryW(emb_dll.c_str());
            if (h_emb) {
                auto fn = reinterpret_cast<CreateWebViewEnvInternal_t>(
                    GetProcAddress(h_emb, "CreateWebViewEnvironmentWithOptionsInternal"));
                if (fn) {
                    hr = fn(true, WebView2RuntimeType::installed, udf.c_str(), nullptr, env_handler);
                }
            }
        }
    }
    env_handler->Release();

    if (FAILED(hr)) {
        // Graceful fallback: open in default browser and keep local HTTP server alive until exit
        DestroyWindow(hwnd);
        ShellExecuteW(nullptr, L"open", st.url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        while (!should_exit.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        if (SUCCEEDED(com_hr)) CoUninitialize();
        return 0;
    }

    SetTimer(hwnd, 1, 200, nullptr);
    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    KillTimer(hwnd, 1);

    if (wc.hbrBackground) DeleteObject(wc.hbrBackground);
    if (h_icon_big) DestroyIcon(h_icon_big);
    if (h_icon_sm)  DestroyIcon(h_icon_sm);
    if (SUCCEEDED(com_hr)) CoUninitialize();
    return 0;
}

#endif // defined(_WIN32)
