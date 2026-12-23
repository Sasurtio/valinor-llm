#pragma once

#include <atomic>
#include <functional>
#include <string>

struct ValinorWindowOptions {
    std::string title     = "Valinor Launcher";
    std::string url;
    int         width     = 1048; // minimum logical CSS viewport width for the 2-column layout (> 1040px)
    int         height    = 880;
    int         min_width = 960;
    int         min_height= 640;
    bool        headless  = false;
    bool        open_browser_if_headless = false;
};

// Runs the native desktop window loop (WebView2 on Windows, WebKitGTK via dlopen on Linux).
// Automatically falls back to headless / default-browser mode when requested or when native WebView is unavailable.
// Blocks until the user closes the window or `should_exit` becomes true.
int valinor_run_webview_window(const ValinorWindowOptions & opts, std::atomic<bool> & should_exit);
