#if !defined(_WIN32)

#include "webview-host.h"
#include "platform-dialogs.h"
#include "updater.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <string>
#include <thread>

namespace {

// Minimal dlopen C ABI bindings for GTK3 + WebKitGTK 4.1 / 4.0
// Zero compile-time or runtime hard dependency on GTK or WebKitGTK!
struct GtkWebKitApi {
    void * h_gtk = nullptr;
    void * h_wk  = nullptr;

    int    (*gtk_init_check)(int *, char ***) = nullptr;
    void * (*gtk_window_new)(int) = nullptr;
    void   (*gtk_window_set_title)(void *, const char *) = nullptr;
    void   (*gtk_window_set_icon_name)(void *, const char *) = nullptr;
    int    (*gtk_window_set_icon_from_file)(void *, const char *, void **) = nullptr;
    void   (*gtk_window_set_default_size)(void *, int, int) = nullptr;
    void   (*gtk_widget_set_size_request)(void *, int, int) = nullptr;
    void   (*gtk_container_add)(void *, void *) = nullptr;
    void   (*gtk_widget_show_all)(void *) = nullptr;
    void   (*gtk_main)() = nullptr;
    void   (*gtk_main_quit)() = nullptr;
    unsigned long (*g_signal_connect_data)(void *, const char *, void *, void *, void *, int) = nullptr;
    unsigned int  (*g_timeout_add)(unsigned int, int (*)(void *), void *) = nullptr;

    void * (*webkit_web_view_new)() = nullptr;
    void   (*webkit_web_view_load_uri)(void *, const char *) = nullptr;
    void * (*webkit_web_view_get_settings)(void *) = nullptr;
    void   (*webkit_settings_set_enable_developer_extras)(void *, int) = nullptr;

    bool load() {
        h_gtk = dlopen("libgtk-3.so.0", RTLD_LAZY);
        if (!h_gtk) return false;
        h_wk = dlopen("libwebkit2gtk-4.1.so.0", RTLD_LAZY);
        if (!h_wk) h_wk = dlopen("libwebkit2gtk-4.0.so.37", RTLD_LAZY);
        if (!h_wk) return false;

        gtk_init_check               = (decltype(gtk_init_check))               dlsym(h_gtk, "gtk_init_check");
        gtk_window_new               = (decltype(gtk_window_new))               dlsym(h_gtk, "gtk_window_new");
        gtk_window_set_title         = (decltype(gtk_window_set_title))         dlsym(h_gtk, "gtk_window_set_title");
        gtk_window_set_icon_name     = (decltype(gtk_window_set_icon_name))     dlsym(h_gtk, "gtk_window_set_icon_name");
        gtk_window_set_icon_from_file= (decltype(gtk_window_set_icon_from_file))dlsym(h_gtk, "gtk_window_set_icon_from_file");
        gtk_window_set_default_size  = (decltype(gtk_window_set_default_size))  dlsym(h_gtk, "gtk_window_set_default_size");
        gtk_widget_set_size_request  = (decltype(gtk_widget_set_size_request))  dlsym(h_gtk, "gtk_widget_set_size_request");
        gtk_container_add            = (decltype(gtk_container_add))            dlsym(h_gtk, "gtk_container_add");
        gtk_widget_show_all          = (decltype(gtk_widget_show_all))          dlsym(h_gtk, "gtk_widget_show_all");
        gtk_main                     = (decltype(gtk_main))                     dlsym(h_gtk, "gtk_main");
        gtk_main_quit                = (decltype(gtk_main_quit))                dlsym(h_gtk, "gtk_main_quit");
        g_signal_connect_data        = (decltype(g_signal_connect_data))        dlsym(h_gtk, "g_signal_connect_data");
        g_timeout_add                = (decltype(g_timeout_add))                dlsym(h_gtk, "g_timeout_add");

        webkit_web_view_new          = (decltype(webkit_web_view_new))          dlsym(h_wk, "webkit_web_view_new");
        webkit_web_view_load_uri     = (decltype(webkit_web_view_load_uri))     dlsym(h_wk, "webkit_web_view_load_uri");
        webkit_web_view_get_settings = (decltype(webkit_web_view_get_settings)) dlsym(h_wk, "webkit_web_view_get_settings");
        webkit_settings_set_enable_developer_extras =
            (decltype(webkit_settings_set_enable_developer_extras)) dlsym(h_wk, "webkit_settings_set_enable_developer_extras");

        return gtk_init_check && gtk_window_new && gtk_window_set_title && gtk_window_set_default_size &&
               gtk_container_add && gtk_widget_show_all && gtk_main && gtk_main_quit &&
               g_signal_connect_data && webkit_web_view_new && webkit_web_view_load_uri;
    }
};

struct ExitPollCtx {
    GtkWebKitApi      * api         = nullptr;
    std::atomic<bool> * should_exit = nullptr;
};

static int on_exit_poll(void * data) {
    auto * ctx = static_cast<ExitPollCtx *>(data);
    if (ctx->should_exit && ctx->should_exit->load()) {
        ctx->api->gtk_main_quit();
        return 0;
    }
    return 1;
}

static void on_destroy_cb(void *, void * data) {
    auto * api = static_cast<GtkWebKitApi *>(data);
    api->gtk_main_quit();
}

} // namespace

int valinor_run_webview_window(const ValinorWindowOptions & opts, std::atomic<bool> & should_exit) {
    const bool can_gui = !opts.headless && valinor_has_gui_display();

    if (can_gui) {
        GtkWebKitApi api;
        int argc = 0;
        char ** argv = nullptr;
        if (api.load() && api.gtk_init_check(&argc, &argv)) {
            void * win = api.gtk_window_new(0); // GTK_WINDOW_TOPLEVEL
            api.gtk_window_set_title(win, opts.title.c_str());
            if (api.gtk_window_set_icon_name) {
                api.gtk_window_set_icon_name(win, "valinor");
            }
            if (api.gtk_window_set_icon_from_file) {
                std::error_code ec;
                std::filesystem::path svg = std::filesystem::path(valinor_get_exe_dir()) / "valinor.svg";
                if (std::filesystem::is_regular_file(svg, ec)) {
                    api.gtk_window_set_icon_from_file(win, svg.c_str(), nullptr);
                }
            }
            api.gtk_window_set_default_size(win, opts.width, opts.height);
            if (api.gtk_widget_set_size_request) {
                api.gtk_widget_set_size_request(win, opts.min_width, opts.min_height);
            }

            void * wv = api.webkit_web_view_new();
            if (api.webkit_web_view_get_settings && api.webkit_settings_set_enable_developer_extras) {
                void * s = api.webkit_web_view_get_settings(wv);
                if (s) api.webkit_settings_set_enable_developer_extras(s, 1);
            }
            api.gtk_container_add(win, wv);
            api.g_signal_connect_data(win, "destroy", (void *) on_destroy_cb, &api, nullptr, 0);

            ExitPollCtx poll_ctx { &api, &should_exit };
            if (api.g_timeout_add) {
                api.g_timeout_add(200, on_exit_poll, &poll_ctx);
            }

            api.webkit_web_view_load_uri(wv, opts.url.c_str());
            api.gtk_widget_show_all(win);
            api.gtk_main();
            return 0;
        }
        // Desktop display exists, but WebKitGTK isn't installed: open default browser cleanly!
        std::fprintf(stderr, "[valinor-launcher] WebKitGTK not installed; opening UI in default browser: %s\n", opts.url.c_str());
        valinor_open_url(opts.url);
    } else {
        std::fprintf(stderr, "[valinor-launcher] Headless mode active — open in browser: %s\n", opts.url.c_str());
        if (opts.open_browser_if_headless && valinor_has_gui_display()) {
            valinor_open_url(opts.url);
        }
    }

    while (!should_exit.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    return 0;
}

#endif // !defined(_WIN32)
