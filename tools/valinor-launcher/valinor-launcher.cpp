#include "launcher-assets.h"
#include "launcher-core.h"
#include "platform-dialogs.h"
#include "updater.h"
#include "webview-host.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

using json = nlohmann::json;

namespace {

static std::atomic<bool> g_sig_exit{ false };

static void handle_signal(int) {
    g_sig_exit.store(true);
}

static void send_json(httplib::Response & res, const json & j, int status = 200) {
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(j.dump(), "application/json; charset=utf-8");
}

static json parse_body_or_empty(const httplib::Request & req) {
    if (req.body.empty()) return json::object();
    try {
        json j = json::parse(req.body);
        return j.is_object() ? j : json::object();
    } catch (...) {
        return json::object();
    }
}

static void register_routes(httplib::Server & svr, ValinorLauncherCore & core) {
    // Embedded static web UI assets
    svr.Get(R"(^/(|index\.html|style\.css|app\.js|tooltips\.js|favicon\.svg)$)",
        [](const httplib::Request & req, httplib::Response & res) {
            const auto * a = valinor_launcher_find_asset(req.path.c_str());
            if (!a) {
                res.status = 404;
                res.set_content("Not found", "text/plain");
                return;
            }
            res.set_header("Cache-Control", "no-store");
            res.set_content(reinterpret_cast<const char *>(a->data), a->size, a->content_type);
        });

    // Core State & Telemetry
    svr.Get("/api/state",     [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_full_state_json()); });
    svr.Get("/api/telemetry", [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_telemetry_json()); });
    svr.Get("/api/cli",       [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_cli_preview_json()); });
    svr.Get("/api/models",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_models_json()); });
    svr.Get("/api/profiles",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_profiles_json()); });
    svr.Get("/api/api-keys",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_api_keys_json()); });
    svr.Get("/api/settings",  [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_settings_json()); });
    svr.Get("/api/update",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.get_update_json()); });

    svr.Get("/api/logs", [&](const httplib::Request & req, httplib::Response & res) {
        uint64_t since = 0;
        if (req.has_param("since")) {
            since = std::strtoull(req.get_param_value("since").c_str(), nullptr, 10);
        }
        send_json(res, core.get_logs_json(since));
    });

    svr.Post("/api/logs/clear", [&](const httplib::Request &, httplib::Response & res) {
        core.clear_logs();
        send_json(res, { { "ok", true } });
    });

    // Config & Profiles
    svr.Post("/api/config", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json patch = b.contains("patch") && b["patch"].is_object() ? b["patch"] : b;
        bool recompute = b.value("recompute", true);
        bool overwrite = b.value("overwrite_safe", false);
        json st = core.update_config(patch, recompute, overwrite);
        send_json(res, { { "ok", true }, { "state", st }, { "models", core.get_models_json() } });
    });

    svr.Post("/api/reset-defaults", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "state", core.reset_safe_defaults() } });
    });

    svr.Post("/api/copy-cli", [&](const httplib::Request &, httplib::Response & res) {
        json cli = core.get_cli_preview_json();
        bool ok = valinor_copy_to_clipboard(cli.value("cli", ""));
        send_json(res, { { "ok", ok }, { "cli", cli.value("cli", "") } });
    });

    svr.Post("/api/models/rescan", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, { { "ok", true }, { "models", core.rescan_local_models() } });
    });

    svr.Post("/api/profiles/save", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.save_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/load", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.load_profile(b.value("name", "")));
    });
    svr.Post("/api/profiles/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_profile(b.value("name", "")));
    });

    // Managed Named API Keys
    svr.Post("/api/api-keys/generate", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.generate_api_key_json());
    });
    svr.Post("/api/api-keys/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_api_keys_require_auth(b.value("require_auth", false)));
    });
    svr.Post("/api/api-keys/add", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.add_api_key(b.value("name", ""), b.value("key", "")));
    });
    svr.Post("/api/api-keys/update", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.update_api_key(b.value("id", ""), b));
    });
    svr.Post("/api/api-keys/delete", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.delete_api_key(b.value("id", "")));
    });
    svr.Post("/api/api-keys/copy", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        json sec = core.get_api_key_secret(b.value("id", ""));
        if (!sec.value("ok", false)) {
            send_json(res, sec);
            return;
        }
        bool copied = valinor_copy_to_clipboard(sec.value("key", ""));
        send_json(res, {
            { "ok", true },
            { "copied_native", copied },
            { "name", sec.value("name", "") },
            { "key", sec.value("key", "") },
        });
    });

    svr.Post("/api/settings", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, { { "ok", true }, { "settings", core.update_settings(b) }, { "state", core.get_full_state_json() } });
    });

    // Native OS Dialogs & URL launcher
    svr.Post("/api/dialog/file", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_file(b.value("title", "Select File"), b.value("filter", "gguf"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/dialog/folder", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string p = valinor_dialog_open_folder(b.value("title", "Select Folder"), b.value("initial_dir", ""));
        send_json(res, { { "ok", !p.empty() }, { "path", p }, { "has_gui", valinor_has_gui_display() } });
    });

    svr.Post("/api/open-url", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        std::string url = b.value("url", "");
        bool ok = (!url.empty() && (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0))
            ? valinor_open_url(url) : false;
        send_json(res, { { "ok", ok } });
    });

    // Server Control & Hot Reload
    svr.Post("/api/server/start",      [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_server()); });
    svr.Post("/api/server/stop",       [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.stop_server()); });
    svr.Post("/api/server/restart",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.restart_server()); });
    svr.Post("/api/server/hot-reload", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.trigger_hot_reload(b.value("clear_kv", false), b.value("clear_prompt_cache", false)));
    });

    // ROCm Management
    svr.Post("/api/rocm/set", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.set_rocm_dir(b.value("dir", "")));
    });
    svr.Post("/api/rocm/recheck", [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, core.recheck_rocm());
    });
    svr.Post("/api/rocm/download", [&](const httplib::Request & req, httplib::Response & res) {
        json b = parse_body_or_empty(req);
        send_json(res, core.start_therock_download(b.value("gpu_family", "")));
    });

    // Self-Updater & Rollback
    svr.Post("/api/update/check",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.check_for_updates_now()); });
    svr.Post("/api/update/apply",    [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.start_apply_update()); });
    svr.Post("/api/update/rollback", [&](const httplib::Request &, httplib::Response & res) { send_json(res, core.trigger_rollback()); });
}

static int run_launcher_main(const std::vector<std::string> & args) {
    bool headless         = false;
    bool open_browser     = false;
    bool simulate_no_rocm = false;
    bool self_test        = false;
    bool cli_version      = false;
    bool cli_check_update = false;
    bool cli_update       = false;
    bool cli_rollback     = false;
    std::string ui_host   = "127.0.0.1";
    int         ui_port   = 0; // 0 = ephemeral guaranteed-free port
    std::string test_model;

    for (size_t i = 1; i < args.size(); ++i) {
        const std::string & a = args[i];
        if (a == "--headless" || a == "--web")              headless = true;
        else if (a == "--open-browser")                     open_browser = true;
        else if (a == "--simulate-no-rocm")                 simulate_no_rocm = true;
        else if (a == "--self-test")                        self_test = true;
        else if (a == "--version" || a == "-v")             cli_version = true;
        else if (a == "--check-update")                     cli_check_update = true;
        else if (a == "--update")                           cli_update = true;
        else if (a == "--rollback")                         cli_rollback = true;
        else if ((a == "--ui-host" || a == "--bind") && i + 1 < args.size()) ui_host = args[++i];
        else if (a == "--ui-port" && i + 1 < args.size())   ui_port = std::atoi(args[++i].c_str());
        else if (a == "--model" && i + 1 < args.size())     test_model = args[++i];
        else if (a == "--help" || a == "-h") {
            std::printf(
                "Valinor Launcher (%s, built %s)\n"
                "Usage: valinor-launcher [options]\n"
                "  --headless              Run web UI server without native desktop window\n"
                "  --ui-host <ip>          Bind UI server address (default: 127.0.0.1)\n"
                "  --ui-port <port>        Bind UI server port (default: auto/ephemeral)\n"
                "  --open-browser          Open default browser in headless mode\n"
                "  --version               Print build version and commit SHA\n"
                "  --check-update          Check GitHub Releases for newer main build\n"
                "  --update                Download, verify SHA-256, and apply update\n"
                "  --rollback              Roll back to previous installed version\n"
                "  --simulate-no-rocm      Test ROCm-not-found UI banner & downloader\n"
                "  --self-test             Run non-interactive API & probe verification\n",
                valinor_build_git_short_sha().c_str(), valinor_build_date().c_str());
            return 0;
        }
    }

    if (cli_version) {
        std::printf("valinor-launcher commit=%s built=%s platform=%s\n",
            valinor_build_git_sha().c_str(),
            valinor_build_date().c_str(),
            valinor_platform_asset_key().c_str());
        return 0;
    }

    if (cli_check_update || cli_update || cli_rollback) {
        ValinorLauncherCore core;
        core.init(simulate_no_rocm);
        if (cli_rollback) {
            auto r = core.trigger_rollback();
            std::printf("%s\n", r.dump(2).c_str());
            return r.value("ok", false) ? 0 : 1;
        }
        auto chk = core.check_for_updates_now();
        if (cli_check_update) {
            std::printf("%s\n", chk.dump(2).c_str());
            return 0;
        }
        if (!chk["info"].value("update_available", false)) {
            std::printf("Already up to date (%s).\n", valinor_build_git_short_sha().c_str());
            return 0;
        }
        bool should_exit = false;
        std::string err;
        ValinorUpdateInfo uinfo = valinor_check_for_update(
            chk["info"].value("repo", "chaples55/valinor-llm"),
            chk["info"].value("channel", "main"));
        bool ok = valinor_download_and_apply_update(
            uinfo,
            [](const ValinorUpdateState & st) {
                std::fprintf(stderr, "[update] %s: %s\n", st.phase.c_str(), st.message.c_str());
            },
            nullptr,
            nullptr,
            should_exit,
            err);
        if (!ok) {
            std::fprintf(stderr, "[update] FAILED: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    ValinorLauncherCore core;
    core.init(simulate_no_rocm);

    httplib::Server svr;
    register_routes(svr, core);

    int bound_port = ui_port;
    if (bound_port == 0) {
        bound_port = svr.bind_to_any_port(ui_host);
    } else {
        if (!svr.bind_to_port(ui_host, bound_port)) {
            bound_port = svr.bind_to_any_port(ui_host);
        }
    }
    if (bound_port <= 0) {
        std::fprintf(stderr, "[valinor-launcher] Failed to bind local UI HTTP server on %s\n", ui_host.c_str());
        return 1;
    }

    std::thread http_thread([&svr]() {
        svr.listen_after_bind();
    });

    std::string url_host = (ui_host == "0.0.0.0" || ui_host == "::") ? "127.0.0.1" : ui_host;
    std::string ui_url = "http://" + url_host + ":" + std::to_string(bound_port) + "/";

    if (self_test) {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (!test_model.empty()) {
            core.update_config({ { "model_path", test_model } }, true, true);
        }
        httplib::Client cli(url_host, bound_port);
        auto r_html  = cli.Get("/");
        auto r_state = cli.Get("/api/state");
        auto r_telem = cli.Get("/api/telemetry");
        auto r_cli   = cli.Get("/api/cli");
        auto r_keys  = cli.Get("/api/api-keys");
        std::string ak_report;
        bool ak_pass = ValinorLauncherCore::run_api_keys_self_test(ak_report);
        bool pass = r_html && r_html->status == 200 &&
                    r_state && r_state->status == 200 &&
                    r_telem && r_telem->status == 200 &&
                    r_cli && r_cli->status == 200 &&
                    r_keys && r_keys->status == 200 &&
                    ak_pass;
        std::printf("SELF-TEST %s | url=%s | html=%d bytes | api_keys=%s | state=%s\n",
            pass ? "PASS" : "FAIL",
            ui_url.c_str(),
            r_html ? (int) r_html->body.size() : -1,
            ak_report.c_str(),
            r_state ? r_state->body.substr(0, 320).c_str() : "ERR");
        svr.stop();
        if (http_thread.joinable()) http_thread.join();
        core.shutdown();
        return pass ? 0 : 1;
    }

    std::atomic<bool> combined_exit{ false };
    std::thread watch_exit([&]() {
        while (!combined_exit.load()) {
            if (g_sig_exit.load() || core.should_exit()) {
                combined_exit.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ValinorWindowOptions wopts;
    wopts.title                    = "Valinor Launcher";
    wopts.url                      = ui_url;
    wopts.width                    = 1360;
    wopts.height                   = 880;
    wopts.min_width                = 980;
    wopts.min_height               = 640;
    wopts.headless                 = headless;
    wopts.open_browser_if_headless = open_browser;

    int rc = valinor_run_webview_window(wopts, combined_exit);
    combined_exit.store(true);
    if (watch_exit.joinable()) watch_exit.join();

    svr.stop();
    if (http_thread.joinable()) http_thread.join();
    core.shutdown();
    return rc;
}

} // namespace

#if defined(_WIN32)
int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    int argc = 0;
    LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &argc);
    std::vector<std::string> args;
    if (wargv) {
        for (int i = 0; i < argc; ++i) {
            int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string s(n > 1 ? (size_t) (n - 1) : 0, '\0');
            if (n > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), n, nullptr, nullptr);
            args.push_back(std::move(s));
        }
        LocalFree(wargv);
    }
    // Attach parent console when invoked with CLI flags (e.g. --self-test, --version, --check-update)
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--self-test" || args[i] == "--version" || args[i] == "-v" ||
            args[i] == "--check-update" || args[i] == "--update" || args[i] == "--rollback" ||
            args[i] == "--headless" || args[i] == "--help" || args[i] == "-h") {
            if (AttachConsole(ATTACH_PARENT_PROCESS)) {
                FILE * fp = nullptr;
                freopen_s(&fp, "CONOUT$", "w", stdout);
                freopen_s(&fp, "CONOUT$", "w", stderr);
            }
            break;
        }
    }
    return run_launcher_main(args);
}
#else
int main(int argc, char ** argv) {
    std::vector<std::string> args;
    args.reserve((size_t) argc);
    for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    return run_launcher_main(args);
}
#endif
