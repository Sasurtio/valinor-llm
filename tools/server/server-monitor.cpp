#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#ifdef small
#undef small
#endif
#else
#include <arpa/inet.h>
#include <dirent.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

#include "server-monitor.h"
#include "server-common.h"

#include "common.h"
#include "ggml-backend.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace fs = std::filesystem;

namespace {

constexpr int64_t BIG_PROMPT_TOKENS = 4096;
constexpr double  DECODE_WINDOW_S   = 3.0;
constexpr double  STATS_CACHE_TTL_S = 15.0;
constexpr int     MAX_REQUEST_ROWS  = 200000;

static double now_unix_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

static int64_t current_pid() {
#if defined(_WIN32)
    return (int64_t) GetCurrentProcessId();
#else
    return (int64_t) getpid();
#endif
}

static double round_nd(double v, int nd) {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    double p = std::pow(10.0, nd);
    return std::round(v * p) / p;
}

static std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static std::string trim_str(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) {
        a++;
    }
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) {
        b--;
    }
    return s.substr(a, b - a);
}

static std::string header_ci(const std::map<std::string, std::string> & headers, const std::string & key_low) {
    for (const auto & kv : headers) {
        if (to_lower_ascii(kv.first) == key_low) {
            return trim_str(kv.second);
        }
    }
    return "";
}

static bool is_valid_ip(const std::string & ip) {
    if (ip.empty() || ip.size() > 64) {
        return false;
    }
    struct in_addr  v4{};
    struct in6_addr v6{};
    if (inet_pton(AF_INET, ip.c_str(), &v4) == 1) {
        return true;
    }
    if (inet_pton(AF_INET6, ip.c_str(), &v6) == 1) {
        return true;
    }
    return false;
}

static std::string normalize_ip(std::string ip) {
    ip = trim_str(ip);
    // strip IPv6 brackets if present
    if (ip.size() >= 2 && ip.front() == '[' && ip.back() == ']') {
        ip = ip.substr(1, ip.size() - 2);
    }
    // strip IPv4-mapped IPv6 prefix ::ffff:
    const std::string low = to_lower_ascii(ip);
    if (low.rfind("::ffff:", 0) == 0) {
        std::string v4 = ip.substr(7);
        if (is_valid_ip(v4)) {
            return v4;
        }
    }
    return ip;
}

static std::string local_day_str(double unix_s) {
    std::time_t tt = (std::time_t) unix_s;
    std::tm lt{};
#if defined(_WIN32)
    localtime_s(&lt, &tt);
#else
    localtime_r(&tt, &lt);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday);
    return buf;
}

static double local_midnight(double unix_s) {
    std::time_t tt = (std::time_t) unix_s;
    std::tm lt{};
#if defined(_WIN32)
    localtime_s(&lt, &tt);
#else
    localtime_r(&tt, &lt);
#endif
    lt.tm_hour = 0;
    lt.tm_min  = 0;
    lt.tm_sec  = 0;
    lt.tm_isdst = -1;
    return (double) std::mktime(&lt);
}

static double next_local_day(double midnight_s) {
    return local_midnight(midnight_s + 36.0 * 3600.0);
}

static double day_str_to_midnight(const std::string & day) {
    int y = 0, m = 0, d = 0;
    if (std::sscanf(day.c_str(), "%d-%d-%d", &y, &m, &d) != 3) {
        return 0.0;
    }
    std::tm lt{};
    lt.tm_year = y - 1900;
    lt.tm_mon  = m - 1;
    lt.tm_mday = d;
    lt.tm_isdst = -1;
    return (double) std::mktime(&lt);
}

static int local_hour(double unix_s) {
    std::time_t tt = (std::time_t) unix_s;
    std::tm lt{};
#if defined(_WIN32)
    localtime_s(&lt, &tt);
#else
    localtime_r(&tt, &lt);
#endif
    return std::clamp(lt.tm_hour, 0, 23);
}

static std::string clean_model_display_name(std::string s) {
    // Strip any directory prefix (/ or \)
    size_t sep = s.find_last_of("/\\");
    if (sep != std::string::npos) {
        s = s.substr(sep + 1);
    }
    // Strip .gguf extension (case-insensitive)
    if (s.size() > 5) {
        std::string tail = to_lower_ascii(s.substr(s.size() - 5));
        if (tail == ".gguf") {
            s.resize(s.size() - 5);
        }
    }
    // Strip split-shard suffix like -00001-of-00003 or _00001-of-00002
    size_t of_pos = s.rfind("-of-");
    if (of_pos != std::string::npos && of_pos >= 5 && of_pos + 8 <= s.size()) {
        std::string right = s.substr(of_pos + 4);
        bool right_digits = (right.size() == 4 || right.size() == 5) &&
                            std::all_of(right.begin(), right.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
        if (right_digits) {
            size_t d_start = of_pos;
            while (d_start > 0 && std::isdigit((unsigned char) s[d_start - 1])) {
                d_start--;
            }
            size_t left_len = of_pos - d_start;
            if ((left_len == 4 || left_len == 5) && d_start > 0 &&
                (s[d_start - 1] == '-' || s[d_start - 1] == '_' || s[d_start - 1] == '.')) {
                s.resize(d_start - 1);
            }
        }
    }
    return s;
}

static std::string default_data_dir() {
#if defined(_WIN32)
    const char * local = std::getenv("LOCALAPPDATA");
    if (local && local[0]) {
        return (fs::path(local) / "Valinor" / "monitor").string();
    }
    const char * appdata = std::getenv("APPDATA");
    if (appdata && appdata[0]) {
        return (fs::path(appdata) / "Valinor" / "monitor").string();
    }
    return ".valinor-monitor";
#else
    const char * xdg = std::getenv("XDG_STATE_HOME");
    if (xdg && xdg[0]) {
        return (fs::path(xdg) / "valinor").string();
    }
    const char * home = std::getenv("HOME");
    if (home && home[0]) {
        return (fs::path(home) / ".local" / "state" / "valinor").string();
    }
    return ".valinor-monitor";
#endif
}

static bool atomic_write_text(const fs::path & dst, const std::string & content) {
    try {
        if (dst.has_parent_path()) {
            fs::create_directories(dst.parent_path());
        }
        fs::path tmp = dst;
        tmp += ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) {
                return false;
            }
            f.write(content.data(), (std::streamsize) content.size());
            f.flush();
            if (!f.good()) {
                return false;
            }
        }
#if defined(_WIN32)
        if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(),
                         MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::error_code ec;
            fs::remove(dst, ec);
            fs::rename(tmp, dst, ec);
            return !ec;
        }
        return true;
#else
        std::error_code ec;
        fs::rename(tmp, dst, ec);
        return !ec;
#endif
    } catch (...) {
        return false;
    }
}

static std::string monitor_device_name(int logical) {
    int n = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        if (n++ == logical) {
            return ggml_backend_dev_name(dev);
        }
    }
    return "gpu" + std::to_string(logical);
}

static const char * monitor_device_tier(const char * name) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    return dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ? "host" : "gpu";
}

// ---- Persisted record types ----------------------------------------------------------------

struct RequestRow {
    int64_t     pid               = 0;
    int64_t     task              = 0;
    double      t_start           = 0.0;
    double      t_end             = 0.0;
    int64_t     prompt_total      = 0;
    int64_t     reused            = 0;
    int64_t     prompt_n          = 0;
    double      prompt_ms         = 0.0;
    bool        has_prompt_timing = false;
    int64_t     gen_n             = 0;
    double      gen_ms            = 0.0;
    bool        has_gen_timing    = false;
    int64_t     draft_generated   = 0;
    int64_t     draft_accepted    = 0;
    int64_t     expert_hits       = 0;
    int64_t     expert_probes     = 0;
    int64_t     n_tokens          = 0;
    int32_t     vision_images     = 0;
    bool        truncated         = false;
    bool        cancelled         = false;
    std::string client;
    std::string via;
    std::string site;
    std::string country;
    std::string model;

    json to_storage_json() const {
        json j = {
            {"pid", pid},
            {"task", task},
            {"t_start", round_nd(t_start, 3)},
            {"t_end", round_nd(t_end, 3)},
            {"prompt_total", prompt_total},
            {"reused", reused},
            {"prompt_n", has_prompt_timing ? json(prompt_n) : json(nullptr)},
            {"prompt_ms", has_prompt_timing ? json(round_nd(prompt_ms, 2)) : json(nullptr)},
            {"gen_n", has_gen_timing ? json(gen_n) : json(nullptr)},
            {"gen_ms", has_gen_timing ? json(round_nd(gen_ms, 2)) : json(nullptr)},
            {"draft_generated", draft_generated},
            {"draft_accepted", draft_accepted},
            {"expert_hits", expert_hits},
            {"expert_probes", expert_probes},
            {"n_tokens", n_tokens},
            {"truncated", truncated ? 1 : 0},
            {"cancelled", cancelled ? 1 : 0},
        };
        if (vision_images > 0) j["vision_images"] = vision_images;
        if (!client.empty())  j["client"]  = client;
        if (!via.empty())     j["via"]     = via;
        if (!site.empty())    j["site"]    = site;
        if (!country.empty()) j["country"] = country;
        if (!model.empty())   j["model"]   = model;
        return j;
    }

    static bool from_storage_json(const json & j, RequestRow & r) {
        if (!j.is_object()) {
            return false;
        }
        r = RequestRow{};
        r.pid          = j.value("pid", (int64_t) 0);
        r.task         = j.value("task", (int64_t) 0);
        r.t_start      = j.value("t_start", 0.0);
        r.t_end        = j.value("t_end", r.t_start);
        r.prompt_total = j.value("prompt_total", (int64_t) 0);
        r.reused       = j.value("reused", (int64_t) 0);
        if (j.contains("prompt_n") && !j["prompt_n"].is_null()) {
            r.has_prompt_timing = true;
            r.prompt_n          = j["prompt_n"].get<int64_t>();
            r.prompt_ms         = j.contains("prompt_ms") && !j["prompt_ms"].is_null() ? j["prompt_ms"].get<double>() : 0.0;
        }
        if (j.contains("gen_n") && !j["gen_n"].is_null()) {
            r.has_gen_timing = true;
            r.gen_n          = j["gen_n"].get<int64_t>();
            r.gen_ms         = j.contains("gen_ms") && !j["gen_ms"].is_null() ? j["gen_ms"].get<double>() : 0.0;
        }
        r.draft_generated = j.value("draft_generated", (int64_t) 0);
        r.draft_accepted  = j.value("draft_accepted", (int64_t) 0);
        r.expert_hits     = j.value("expert_hits", (int64_t) 0);
        r.expert_probes   = j.value("expert_probes", (int64_t) 0);
        r.n_tokens        = j.value("n_tokens", (int64_t) 0);
        r.vision_images   = j.value("vision_images", (int32_t) 0);
        r.truncated       = j.value("truncated", 0) != 0;
        r.cancelled       = j.value("cancelled", 0) != 0 || (!r.has_prompt_timing && !r.has_gen_timing);
        if (j.contains("client") && j["client"].is_string())   r.client  = j["client"].get<std::string>();
        if (j.contains("via") && j["via"].is_string())         r.via     = j["via"].get<std::string>();
        if (j.contains("site") && j["site"].is_string())       r.site    = j["site"].get<std::string>();
        if (j.contains("country") && j["country"].is_string()) r.country = j["country"].get<std::string>();
        if (j.contains("model") && j["model"].is_string())     r.model   = j["model"].get<std::string>();
        return r.t_start > 0.0;
    }

    json to_api_json(const std::string & client_name) const {
        json j = {
            {"pid", pid},
            {"task", task},
            {"t_start", round_nd(t_start, 3)},
            {"t_end", round_nd(t_end, 3)},
            {"prompt_total", prompt_total},
            {"reused", reused},
            {"prompt_n", has_prompt_timing ? json(prompt_n) : json(nullptr)},
            {"prompt_ms", has_prompt_timing ? json(round_nd(prompt_ms, 2)) : json(nullptr)},
            {"gen_n", has_gen_timing ? json(gen_n) : json(nullptr)},
            {"gen_ms", has_gen_timing ? json(round_nd(gen_ms, 2)) : json(nullptr)},
            {"draft_generated", draft_generated},
            {"draft_accepted", draft_accepted},
            {"expert_hits", expert_hits},
            {"expert_probes", expert_probes},
            {"n_tokens", n_tokens},
            {"has_vision", vision_images > 0},
            {"vision_images", vision_images},
            {"truncated", truncated ? 1 : 0},
            {"client", client.empty() ? json(nullptr) : json(client)},
            {"client_name", client_name.empty() ? json(nullptr) : json(client_name)},
            {"via", via.empty() ? json(nullptr) : json(via)},
            {"site", site.empty() ? json(nullptr) : json(site)},
            {"country", country.empty() ? json(nullptr) : json(country)},
            {"prefill_tps", (has_prompt_timing && prompt_n > 0 && prompt_ms > 0.0)
                                ? json(round_nd((double) prompt_n / prompt_ms * 1000.0, 1))
                                : json(nullptr)},
            {"decode_tps", (has_gen_timing && gen_n > 0 && gen_ms > 0.0)
                               ? json(round_nd((double) gen_n / gen_ms * 1000.0, 2))
                               : json(nullptr)},
            {"draft_acceptance", draft_generated > 0
                                     ? json(round_nd((double) draft_accepted / (double) draft_generated, 4))
                                     : json(nullptr)},
            {"expert_hit_ratio", expert_probes > 0
                                     ? json(round_nd((double) expert_hits / (double) expert_probes, 4))
                                     : json(nullptr)},
        };
        return j;
    }
};

struct RollupRow {
    std::string day;
    std::string client;
    int64_t requests        = 0;
    int64_t cancelled       = 0;
    int64_t truncated       = 0;
    int64_t prompt_total    = 0;
    int64_t reused          = 0;
    int64_t prompt_n        = 0;
    double  prompt_ms       = 0.0;
    int64_t gen_n           = 0;
    double  gen_ms          = 0.0;
    int64_t draft_generated = 0;
    int64_t draft_accepted  = 0;
    int64_t expert_hits     = 0;
    int64_t expert_probes   = 0;
    double  busy_s          = 0.0;
    int64_t big_n           = 0;
    double  big_ms          = 0.0;
    double  t_first         = 0.0;
    double  t_last          = 0.0;

    void add_request(const RequestRow & r) {
        requests++;
        if (r.cancelled) cancelled++;
        if (r.truncated) truncated++;
        prompt_total    += r.prompt_total;
        reused          += r.reused;
        if (r.has_prompt_timing) {
            prompt_n  += r.prompt_n;
            prompt_ms += r.prompt_ms;
            if (r.prompt_n >= BIG_PROMPT_TOKENS && r.prompt_ms > 0.0) {
                big_n  += r.prompt_n;
                big_ms += r.prompt_ms;
            }
        }
        if (r.has_gen_timing) {
            gen_n  += r.gen_n;
            gen_ms += r.gen_ms;
        }
        draft_generated += r.draft_generated;
        draft_accepted  += r.draft_accepted;
        expert_hits     += r.expert_hits;
        expert_probes   += r.expert_probes;
        if (r.t_end >= r.t_start) {
            busy_s += (r.t_end - r.t_start);
        }
        if (t_first == 0.0 || r.t_start < t_first) t_first = r.t_start;
        if (r.t_end > t_last) t_last = r.t_end;
    }

    void add_rollup(const RollupRow & o) {
        requests        += o.requests;
        cancelled       += o.cancelled;
        truncated       += o.truncated;
        prompt_total    += o.prompt_total;
        reused          += o.reused;
        prompt_n        += o.prompt_n;
        prompt_ms       += o.prompt_ms;
        gen_n           += o.gen_n;
        gen_ms          += o.gen_ms;
        draft_generated += o.draft_generated;
        draft_accepted  += o.draft_accepted;
        expert_hits     += o.expert_hits;
        expert_probes   += o.expert_probes;
        busy_s          += o.busy_s;
        big_n           += o.big_n;
        big_ms          += o.big_ms;
        if (o.t_first > 0.0 && (t_first == 0.0 || o.t_first < t_first)) t_first = o.t_first;
        if (o.t_last > t_last) t_last = o.t_last;
    }

    json to_json() const {
        return {
            {"day", day}, {"client", client},
            {"requests", requests}, {"cancelled", cancelled}, {"truncated", truncated},
            {"prompt_total", prompt_total}, {"reused", reused},
            {"prompt_n", prompt_n}, {"prompt_ms", round_nd(prompt_ms, 2)},
            {"gen_n", gen_n}, {"gen_ms", round_nd(gen_ms, 2)},
            {"draft_generated", draft_generated}, {"draft_accepted", draft_accepted},
            {"expert_hits", expert_hits}, {"expert_probes", expert_probes},
            {"busy_s", round_nd(busy_s, 2)}, {"big_n", big_n}, {"big_ms", round_nd(big_ms, 2)},
            {"t_first", round_nd(t_first, 3)}, {"t_last", round_nd(t_last, 3)},
        };
    }

    static bool from_json(const json & j, RollupRow & r) {
        if (!j.is_object() || !j.contains("day")) return false;
        r = RollupRow{};
        r.day             = j.value("day", "");
        r.client          = j.value("client", "");
        r.requests        = j.value("requests", (int64_t) 0);
        r.cancelled       = j.value("cancelled", (int64_t) 0);
        r.truncated       = j.value("truncated", (int64_t) 0);
        r.prompt_total    = j.value("prompt_total", (int64_t) 0);
        r.reused          = j.value("reused", (int64_t) 0);
        r.prompt_n        = j.value("prompt_n", (int64_t) 0);
        r.prompt_ms       = j.value("prompt_ms", 0.0);
        r.gen_n           = j.value("gen_n", (int64_t) 0);
        r.gen_ms          = j.value("gen_ms", 0.0);
        r.draft_generated = j.value("draft_generated", (int64_t) 0);
        r.draft_accepted  = j.value("draft_accepted", (int64_t) 0);
        r.expert_hits     = j.value("expert_hits", (int64_t) 0);
        r.expert_probes   = j.value("expert_probes", (int64_t) 0);
        r.busy_s          = j.value("busy_s", 0.0);
        r.big_n           = j.value("big_n", (int64_t) 0);
        r.big_ms          = j.value("big_ms", 0.0);
        r.t_first         = j.value("t_first", 0.0);
        r.t_last          = j.value("t_last", 0.0);
        return !r.day.empty();
    }

    json to_stats_out() const {
        auto div_or_null = [](double a, double b, double k, int nd) -> json {
            if (a > 0.0 && b > 0.0) {
                return round_nd(a / b * k, nd);
            }
            return nullptr;
        };
        const int64_t done = std::max<int64_t>(0, requests - cancelled);
        json prefill_tps = big_n > 0 && big_ms > 0.0
            ? json(round_nd((double) big_n / big_ms * 1000.0, 1))
            : div_or_null((double) prompt_n, prompt_ms, 1000.0, 1);
        return {
            {"requests", requests},
            {"done", done},
            {"cancelled", cancelled},
            {"truncated", truncated},
            {"tokens", {
                {"prompt", prompt_total},
                {"reused", reused},
                {"prefilled", prompt_n},
                {"generated", gen_n},
                {"drafted", draft_generated},
                {"draft_accepted", draft_accepted},
            }},
            {"decode_tps", div_or_null((double) gen_n, gen_ms, 1000.0, 2)},
            {"prefill_tps", prefill_tps},
            {"prefill_tps_big", big_n > 0},
            {"reuse_ratio", div_or_null((double) reused, (double) prompt_total, 1.0, 4)},
            {"draft_acceptance", div_or_null((double) draft_accepted, (double) draft_generated, 1.0, 4)},
            {"expert_hit_ratio", div_or_null((double) expert_hits, (double) expert_probes, 1.0, 4)},
            {"busy_s", round_nd(busy_s, 1)},
            {"avg_prompt", div_or_null((double) prompt_total, (double) done, 1.0, 1)},
            {"avg_prefilled", div_or_null((double) prompt_n, (double) done, 1.0, 1)},
            {"avg_output", div_or_null((double) gen_n, (double) done, 1.0, 1)},
            {"first", t_first > 0.0 ? json(round_nd(t_first, 3)) : json(nullptr)},
            {"last", t_last > 0.0 ? json(round_nd(t_last, 3)) : json(nullptr)},
        };
    }
};

static double calc_percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    double pos = (double) (vals.size() - 1) * q;
    size_t lo = (size_t) pos;
    size_t hi = std::min(lo + 1, vals.size() - 1);
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - (double) lo);
}

static json calc_dist(std::vector<double> vals, int nd) {
    if (vals.empty()) return nullptr;
    std::sort(vals.begin(), vals.end());
    double sum = 0.0;
    for (double v : vals) sum += v;
    auto at_q = [&](double q) {
        double pos = (double) (vals.size() - 1) * q;
        size_t lo = (size_t) pos;
        size_t hi = std::min(lo + 1, vals.size() - 1);
        return round_nd(vals[lo] + (vals[hi] - vals[lo]) * (pos - (double) lo), nd);
    };
    return {
        {"n", (int64_t) vals.size()},
        {"mean", round_nd(sum / (double) vals.size(), nd)},
        {"p10", at_q(0.1)},
        {"p50", at_q(0.5)},
        {"p90", at_q(0.9)},
    };
}

// ---- Settings ------------------------------------------------------------------------------

struct MonitorSettings {
    double stream_busy_s   = 0.25;
    double stream_idle_s   = 1.0;
    double hardware_s      = 1.0;
    int    live_window_min = 10;
    int    log_rows        = 12;
    int    retention_days  = 90;
    bool   hardware        = true;
    std::string disk_path; // empty = auto-detect from loaded model path
    bool   resolve_dns     = true;
    std::map<std::string, std::string> client_names;
    std::vector<std::string> proxies;

    // CLI-locked keys
    std::set<std::string> locked;

    json to_file_json() const {
        return {
            {"stream_busy_s", stream_busy_s},
            {"stream_idle_s", stream_idle_s},
            {"hardware_s", hardware_s},
            {"live_window_min", live_window_min},
            {"log_rows", log_rows},
            {"retention_days", retention_days},
            {"hardware", hardware},
            {"disk_path", disk_path},
            {"resolve_dns", resolve_dns},
            {"client_names", client_names},
            {"proxies", proxies},
        };
    }

    void load_from_json(const json & j) {
        if (!j.is_object()) return;
        auto clamp_f = [&](const char * k, double & dst, double lo, double hi) {
            if (j.contains(k) && j[k].is_number()) {
                double v = j[k].get<double>();
                if (std::isfinite(v) && v >= lo && v <= hi) dst = v;
            }
        };
        auto clamp_i = [&](const char * k, int & dst, int lo, int hi) {
            if (j.contains(k) && j[k].is_number_integer()) {
                int v = j[k].get<int>();
                if (v >= lo && v <= hi) dst = v;
            }
        };
        clamp_f("stream_busy_s", stream_busy_s, 0.1, 5.0);
        clamp_f("stream_idle_s", stream_idle_s, 0.25, 10.0);
        clamp_f("hardware_s", hardware_s, 0.5, 60.0);
        clamp_i("live_window_min", live_window_min, 1, 60);
        clamp_i("log_rows", log_rows, 5, 25);
        clamp_i("retention_days", retention_days, 0, 3650);
        if (j.contains("hardware") && j["hardware"].is_boolean() && !locked.count("hardware")) {
            hardware = j["hardware"].get<bool>();
        }
        if (j.contains("disk_path") && j["disk_path"].is_string()) {
            std::string p = trim_str(j["disk_path"].get<std::string>());
            if (p.size() <= 255) disk_path = p;
        }
        if (j.contains("resolve_dns") && j["resolve_dns"].is_boolean()) {
            resolve_dns = j["resolve_dns"].get<bool>();
        }
        if (j.contains("client_names") && j["client_names"].is_object()) {
            client_names.clear();
            for (auto it = j["client_names"].begin(); it != j["client_names"].end() && client_names.size() < 200; ++it) {
                if (!it.value().is_string()) continue;
                std::string ip = normalize_ip(it.key());
                std::string nm = trim_str(it.value().get<std::string>());
                if (is_valid_ip(ip) && !nm.empty() && nm.size() <= 40) {
                    client_names[ip] = nm;
                }
            }
        }
        if (j.contains("proxies") && j["proxies"].is_array()) {
            std::set<std::string> ps;
            for (const auto & item : j["proxies"]) {
                if (item.is_string()) {
                    std::string ip = normalize_ip(item.get<std::string>());
                    if (is_valid_ip(ip) && ps.size() < 20) ps.insert(ip);
                }
            }
            proxies.assign(ps.begin(), ps.end());
        }
    }

    json describe_fields() const {
        auto mk = [&](const char * key, const char * type, json def, json lo, json hi,
                      const char * group, const char * label, const char * help, json val) -> json {
            return {
                {"key", key}, {"type", type}, {"default", def}, {"min", lo}, {"max", hi},
                {"restart", false}, {"group", group}, {"label", label}, {"help", help},
                {"value", val}, {"locked", locked.count(key) > 0},
            };
        };
        return json::array({
            mk("stream_busy_s", "float", 0.25, 0.1, 5.0, "polling", "Live update while busy (s)",
               "How often the live page refreshes during prefill and decode.", stream_busy_s),
            mk("stream_idle_s", "float", 1.0, 0.25, 10.0, "polling", "Live update while idle (s)",
               "Heartbeat rate when no requests are active.", stream_idle_s),
            mk("hardware_s", "float", 1.0, 0.5, 60.0, "polling", "Hardware sample (s)",
               "GPU, CPU, RAM and disk sampling interval.", hardware_s),
            mk("live_window_min", "int", 10, 1, 60, "view", "Live chart window (minutes)",
               "Length of the prefill and decode rate strips.", live_window_min),
            mk("log_rows", "int", 12, 5, 25, "view", "Request log rows per page",
               "Five pages are shown.", log_rows),
            mk("retention_days", "int", 90, 0, 3650, "history", "Keep request rows (days)",
               "Older rows are folded into daily totals so long-term counts and averages survive; percentiles and per-hour charts cover kept rows only. 0 keeps every row.",
               retention_days),
            mk("hardware", "bool", true, nullptr, nullptr, "hardware", "Hardware panel",
               "Show GPU, CPU, RAM and model disk telemetry.", hardware),
            mk("disk_path", "path", "", nullptr, nullptr, "hardware", "Disk path override",
               "Leave blank to auto-detect the volume hosting the loaded model.", disk_path),
            mk("resolve_dns", "bool", true, nullptr, nullptr, "clients", "Look up client names in DNS",
               "Reverse DNS for client addresses that have no custom name below.", resolve_dns),
            mk("client_names", "names", json::object(), nullptr, nullptr, "clients", "Client names",
               "Address to friendly name.", client_names),
            mk("proxies", "ips", json::array(), nullptr, nullptr, "clients", "Trusted proxies",
               "Addresses of reverse proxies (e.g. cloudflared, nginx, Caddy). Requests from these IPs are attributed to CF-Connecting-IP or X-Forwarded-For instead of the proxy. Only list proxies you control.",
               proxies),
        });
    }

    static json describe_groups() {
        return json::array({
            {{"key", "polling"}, {"label", "Live telemetry"}},
            {{"key", "view"}, {"label", "Live view"}},
            {{"key", "history"}, {"label", "Long-term history"}},
            {{"key", "hardware"}, {"label", "Hardware"}},
            {{"key", "clients"}, {"label", "Clients"}},
        });
    }
};

// ---- Cross-platform Hardware Sampler -------------------------------------------------------

class HardwareSampler {
public:
    HardwareSampler() = default;
    ~HardwareSampler() {
#if defined(_WIN32)
        if (pdh_query && fn_pdh_close) {
            fn_pdh_close(pdh_query);
            pdh_query = nullptr;
        }
        if (h_pdh)   FreeLibrary(h_pdh);
        if (h_dxgi)  FreeLibrary(h_dxgi);
        if (h_gdi32) FreeLibrary(h_gdi32);
#endif
    }

    void init(const std::string & model_path, const std::string & disk_override,
              const std::vector<std::string> & ggml_gpu_names) {
        model_path_     = model_path;
        disk_override_  = disk_override;
        ggml_gpu_names_ = ggml_gpu_names;
        discover();
    }

    void update_disk_target(const std::string & model_path, const std::string & disk_override) {
        if (model_path != model_path_ || disk_override != disk_override_) {
            model_path_    = model_path;
            disk_override_ = disk_override;
            discover_disk();
        }
    }

    void update_gpu_names(const std::vector<std::string> & names) {
        if (!names.empty()) {
            ggml_gpu_names_ = names;
#if defined(__linux__)
            for (size_t i = 0; i < linux_cards_.size() && i < names.size(); ++i) {
                if (!names[i].empty()) {
                    linux_cards_[i].name = names[i];
                }
            }
#endif
        }
    }

    json sample(double now, double max_gap_s, double & delta_energy_j) {
        delta_energy_j = 0.0;
        double dt = 0.0;
        if (prev_t_ > 0.0) {
            double d = now - prev_t_;
            if (d > 0.0 && d <= max_gap_s) {
                dt = d;
            }
        }
        prev_t_ = now;
        if (energy_since_ == 0.0) {
            energy_since_ = now;
        }

        collect_pdh();
        json gpus = sample_gpus(dt, delta_energy_j);
        json cpu  = sample_cpu();
        json mem  = sample_mem();
        json disk = sample_disk(now);

        energy_j_ += delta_energy_j;

        json energy = {
            {"gpu_kwh", energy_j_ > 0.0 ? json(round_nd(energy_j_ / 3.6e6, 6)) : json(nullptr)},
            {"since", energy_since_},
        };

        return {
            {"t", round_nd(now, 3)},
            {"gpus", gpus},
            {"cpu", cpu},
            {"mem", mem},
            {"disk", disk},
            {"energy", energy},
        };
    }

private:
    std::string model_path_;
    std::string disk_override_;
    std::vector<std::string> ggml_gpu_names_;
    double prev_t_       = 0.0;
    double energy_j_     = 0.0;
    double energy_since_ = 0.0;
    std::string cpu_model_;
    int cpu_threads_     = 0;

#if defined(__linux__)
    struct LinuxCard {
        std::string id;
        std::string dev;
        std::string hwmon;
        std::string pci;
        std::string name;
        std::string label;
    };
    std::vector<LinuxCard> linux_cards_;
    bool     has_prev_cpu_  = false;
    uint64_t prev_cpu_idle_ = 0;
    uint64_t prev_cpu_tot_  = 0;
    bool     is_container_  = false;

    std::string disk_mount_;
    std::string disk_dev_;
    bool     has_prev_disk_ = false;
    double   prev_disk_t_   = 0.0;
    std::map<std::string, std::pair<uint64_t, uint64_t>> prev_disk_secs_;

    void collect_pdh() {}

    static bool read_str_file(const std::string & path, std::string & out) {
        std::ifstream f(path);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        out = trim_str(ss.str());
        return !out.empty();
    }

    static bool read_i64_file(const std::string & path, int64_t & out) {
        std::string s;
        if (!read_str_file(path, s)) return false;
        char * end = nullptr;
        long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str()) return false;
        out = (int64_t) v;
        return true;
    }

    static std::string amd_pci_fallback_name(const std::string & did, const std::string & rev) {
        // Common discrete RDNA2/RDNA3/RDNA4 device IDs as fallback when ggml description isn't ready yet
        if (did == "0x744c") {
            if (rev == "0xc8") return "AMD Radeon RX 7900 XTX";
            if (rev == "0xcc") return "AMD Radeon RX 7900 XT";
            if (rev == "0xce") return "AMD Radeon RX 7900 GRE";
            if (rev == "0xc0") return "AMD Radeon PRO W7900";
            return "AMD Radeon RX 7900 Series";
        }
        if (did == "0x7448") return "AMD Radeon PRO W7900";
        if (did == "0x7550") return "AMD Radeon RX 9070 Series";
        if (did == "0x747e") return "AMD Radeon RX 7800 XT";
        if (did == "0x73bf") return "AMD Radeon RX 6800/6900 Series";
        return "AMD GPU " + did;
    }

    void discover() {
        linux_cards_.clear();
        // Detect if running inside a container (for optional informational subtitle)
        is_container_ = fs::exists("/.dockerenv") || fs::exists("/run/.containerenv");
        if (!is_container_) {
            std::string cg;
            if (read_str_file("/proc/1/cgroup", cg) &&
                (cg.find("lxc") != std::string::npos || cg.find("docker") != std::string::npos || cg.find("kubepods") != std::string::npos)) {
                is_container_ = true;
            }
        }

        // Discover AMD GPUs in /sys/class/drm
        const fs::path drm("/sys/class/drm");
        if (fs::is_directory(drm)) {
            std::vector<std::string> names;
            std::error_code ec;
            for (const auto & ent : fs::directory_iterator(drm, ec)) {
                std::string n = ent.path().filename().string();
                if (n.rfind("card", 0) == 0 && n.size() > 4 &&
                    std::all_of(n.begin() + 4, n.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                    names.push_back(n);
                }
            }
            std::sort(names.begin(), names.end());
            for (const auto & cname : names) {
                fs::path dev = drm / cname / "device";
                std::string vendor;
                int64_t vram_tot = 0;
                if (!read_str_file((dev / "vendor").string(), vendor) || vendor != "0x1002") {
                    continue;
                }
                if (!read_i64_file((dev / "mem_info_vram_total").string(), vram_tot) || vram_tot <= 0) {
                    continue;
                }
                std::string hwmon_dir;
                fs::path hw = dev / "hwmon";
                if (fs::is_directory(hw, ec)) {
                    std::vector<std::string> hs;
                    for (const auto & he : fs::directory_iterator(hw, ec)) {
                        hs.push_back(he.path().filename().string());
                    }
                    std::sort(hs.begin(), hs.end());
                    if (!hs.empty()) {
                        hwmon_dir = (hw / hs[0]).string();
                    }
                }
                std::string did, rev;
                read_str_file((dev / "device").string(), did);
                read_str_file((dev / "revision").string(), rev);
                std::string pci;
                fs::path rp = fs::weakly_canonical(dev, ec);
                pci = rp.filename().string();
                size_t c1 = pci.find(':');
                size_t c2 = c1 != std::string::npos ? pci.find(':', c1 + 1) : std::string::npos;
                if (c2 != std::string::npos && c1 == 4) {
                    pci = pci.substr(5);
                }
                LinuxCard card;
                card.id    = cname;
                card.dev   = dev.string();
                card.hwmon = hwmon_dir;
                card.pci   = pci;
                card.name  = amd_pci_fallback_name(did, rev);
                linux_cards_.push_back(std::move(card));
            }
            std::sort(linux_cards_.begin(), linux_cards_.end(), [](const LinuxCard & a, const LinuxCard & b) {
                return a.pci < b.pci;
            });
            for (size_t i = 0; i < linux_cards_.size(); ++i) {
                linux_cards_[i].label = "GPU" + std::to_string(i);
                if (i < ggml_gpu_names_.size() && !ggml_gpu_names_[i].empty()) {
                    linux_cards_[i].name = ggml_gpu_names_[i];
                }
            }
        }

        // CPU info
        cpu_model_.clear();
        cpu_threads_ = 0;
        {
            std::ifstream f("/proc/cpuinfo");
            std::string line;
            while (std::getline(f, line)) {
                if (cpu_model_.empty() && line.rfind("model name", 0) == 0) {
                    auto p = line.find(':');
                    if (p != std::string::npos) {
                        cpu_model_ = trim_str(line.substr(p + 1));
                    }
                } else if (line.rfind("processor", 0) == 0) {
                    cpu_threads_++;
                }
            }
        }
        if (cpu_threads_ == 0) {
            cpu_threads_ = (int) std::thread::hardware_concurrency();
        }
        discover_disk();
    }

    void discover_disk() {
        disk_mount_.clear();
        disk_dev_.clear();
        has_prev_disk_ = false;
        prev_disk_secs_.clear();

        std::string target = !disk_override_.empty() ? disk_override_ : model_path_;
        if (target.empty()) {
            target = "/";
        }
        std::error_code ec;
        fs::path tp = fs::weakly_canonical(fs::path(target), ec);
        if (ec) tp = fs::path(target);
        std::string target_abs = tp.string();

        // Find longest matching mountpoint in /proc/self/mounts
        std::string best_mnt, best_src;
        std::ifstream f("/proc/self/mounts");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream iss(line);
            std::string src, mnt;
            if (!(iss >> src >> mnt)) continue;
            if (src.rfind("/dev/", 0) != 0) continue;
            bool match = (mnt == "/") ||
                         (target_abs == mnt) ||
                         (target_abs.size() > mnt.size() && target_abs.rfind(mnt, 0) == 0 && target_abs[mnt.size()] == '/');
            if (match && mnt.size() >= best_mnt.size()) {
                best_mnt = mnt;
                best_src = src;
            }
        }
        if (best_mnt.empty() || best_src.empty()) {
            return;
        }
        disk_mount_ = best_mnt;
        // Resolve symlinks (e.g. /dev/mapper/... or /dev/disk/by-uuid/...) to block device name
        fs::path real_dev = fs::weakly_canonical(fs::path(best_src), ec);
        std::string part = (ec ? fs::path(best_src) : real_dev).filename().string();
        // Strip partition suffix (nvme0n1p1 -> nvme0n1, mmcblk0p1 -> mmcblk0, sda1 -> sda)
        if ((part.rfind("nvme", 0) == 0 || part.rfind("mmcblk", 0) == 0)) {
            auto ppos = part.rfind('p');
            if (ppos != std::string::npos && ppos + 1 < part.size() &&
                std::all_of(part.begin() + ppos + 1, part.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                disk_dev_ = part.substr(0, ppos);
            } else {
                disk_dev_ = part;
            }
        } else {
            size_t end = part.size();
            while (end > 0 && std::isdigit((unsigned char) part[end - 1])) end--;
            disk_dev_ = (end > 0 && end < part.size() && part.rfind("dm-", 0) != 0) ? part.substr(0, end) : part;
        }
    }

    json sample_gpus(double dt, double & delta_energy_j) {
        json arr = json::array();
        for (const auto & c : linux_cards_) {
            auto rd_i = [&](const std::string & f) -> json {
                int64_t v = 0;
                return read_i64_file(c.dev + "/" + f, v) ? json(v) : json(nullptr);
            };
            auto hm_i = [&](const std::string & f, int64_t & out) -> bool {
                return !c.hwmon.empty() && read_i64_file(c.hwmon + "/" + f, out);
            };

            std::map<std::string, double> temps;
            if (!c.hwmon.empty()) {
                for (int i = 1; i <= 4; ++i) {
                    std::string lab;
                    int64_t val = 0;
                    if (read_str_file(c.hwmon + "/temp" + std::to_string(i) + "_label", lab) &&
                        read_i64_file(c.hwmon + "/temp" + std::to_string(i) + "_input", val)) {
                        temps[lab] = round_nd((double) val / 1000.0, 1);
                    }
                }
            }

            int64_t pwr_u = 0, cap_u = 0, sclk_hz = 0, mclk_hz = 0, fan_rpm = 0, fan_max = 0;
            bool has_pwr  = hm_i("power1_average", pwr_u) || hm_i("power1_input", pwr_u);
            bool has_cap  = hm_i("power1_cap", cap_u) && cap_u > 0;
            bool has_sclk = hm_i("freq1_input", sclk_hz);
            bool has_mclk = hm_i("freq2_input", mclk_hz);
            bool has_fan  = hm_i("fan1_input", fan_rpm);
            bool has_fmax = hm_i("fan1_max", fan_max);

            std::string spd, wid;
            read_str_file(c.dev + "/current_link_speed", spd);
            read_str_file(c.dev + "/current_link_width", wid);
            std::string link;
            if (!spd.empty() && !wid.empty()) {
                auto sp = spd.find(' ');
                std::string gts = sp != std::string::npos ? spd.substr(0, sp) : spd;
                link = gts + " GT/s x" + wid;
            }

            double power_w = has_pwr ? round_nd((double) pwr_u / 1e6, 1) : 0.0;
            if (has_pwr && dt > 0.0) {
                delta_energy_j += power_w * dt;
            }

            arr.push_back({
                {"id", c.id},
                {"label", c.label},
                {"name", c.name},
                {"pci", c.pci},
                {"busy_pct", rd_i("gpu_busy_percent")},
                {"vram_used", rd_i("mem_info_vram_used")},
                {"vram_total", rd_i("mem_info_vram_total")},
                {"temp_edge", temps.count("edge") ? json(temps["edge"]) : json(nullptr)},
                {"temp_junction", temps.count("junction") ? json(temps["junction"]) : json(nullptr)},
                {"temp_mem", temps.count("mem") ? json(temps["mem"]) : json(nullptr)},
                {"power_w", has_pwr ? json(power_w) : json(nullptr)},
                {"power_cap_w", has_cap ? json((int64_t) std::llround((double) cap_u / 1e6)) : json(nullptr)},
                {"sclk_mhz", has_sclk ? json((int64_t) std::llround((double) sclk_hz / 1e6)) : json(nullptr)},
                {"mclk_mhz", has_mclk ? json((int64_t) std::llround((double) mclk_hz / 1e6)) : json(nullptr)},
                {"fan_rpm", has_fan ? json(fan_rpm) : json(nullptr)},
                {"fan_max", has_fmax ? json(fan_max) : json(nullptr)},
                {"link", link.empty() ? json(nullptr) : json(link)},
            });
        }
        return arr;
    }

    json sample_cpu() {
        json util = nullptr;
        {
            std::ifstream f("/proc/stat");
            std::string line;
            if (std::getline(f, line) && line.rfind("cpu ", 0) == 0) {
                std::istringstream iss(line);
                std::string tag;
                iss >> tag;
                uint64_t v[8] = {};
                int cnt = 0;
                while (cnt < 8 && (iss >> v[cnt])) cnt++;
                if (cnt >= 4) {
                    uint64_t idle = v[3] + (cnt > 4 ? v[4] : 0);
                    uint64_t tot  = 0;
                    for (int i = 0; i < cnt; ++i) tot += v[i];
                    if (has_prev_cpu_ && tot > prev_cpu_tot_) {
                        double u = 100.0 * (1.0 - (double) (idle - prev_cpu_idle_) / (double) (tot - prev_cpu_tot_));
                        util = round_nd(std::clamp(u, 0.0, 100.0), 1);
                    }
                    prev_cpu_idle_ = idle;
                    prev_cpu_tot_  = tot;
                    has_prev_cpu_  = true;
                }
            }
        }

        // Generalized CPU temperature discovery (AMD k10temp/zenpower, Intel coretemp)
        double best_tdie = -1e9, best_tctl = -1e9, best_pkg = -1e9;
        const fs::path hw("/sys/class/hwmon");
        std::error_code ec;
        if (fs::is_directory(hw, ec)) {
            for (const auto & ent : fs::directory_iterator(hw, ec)) {
                std::string name;
                if (!read_str_file((ent.path() / "name").string(), name)) continue;
                if (name == "k10temp" || name == "zenpower") {
                    for (int i = 1; i <= 12; ++i) {
                        std::string lab;
                        int64_t val = 0;
                        if (read_str_file((ent.path() / ("temp" + std::to_string(i) + "_label")).string(), lab) &&
                            read_i64_file((ent.path() / ("temp" + std::to_string(i) + "_input")).string(), val)) {
                            double c = (double) val / 1000.0;
                            if (lab == "Tdie") best_tdie = std::max(best_tdie, c);
                            else if (lab == "Tctl") best_tctl = std::max(best_tctl, c);
                        }
                    }
                } else if (name == "coretemp") {
                    for (int i = 1; i <= 12; ++i) {
                        std::string lab;
                        int64_t val = 0;
                        if (read_str_file((ent.path() / ("temp" + std::to_string(i) + "_label")).string(), lab) &&
                            read_i64_file((ent.path() / ("temp" + std::to_string(i) + "_input")).string(), val)) {
                            if (lab.rfind("Package", 0) == 0) {
                                best_pkg = std::max(best_pkg, (double) val / 1000.0);
                            }
                        }
                    }
                }
            }
        }
        json temp_c = nullptr;
        json temp_label = nullptr;
        if (best_tdie > -1e8) {
            temp_c = round_nd(best_tdie, 1);
            temp_label = "Tdie";
        } else if (best_pkg > -1e8) {
            temp_c = round_nd(best_pkg, 1);
            temp_label = "Package";
        } else if (best_tctl > -1e8) {
            temp_c = round_nd(best_tctl, 1);
            temp_label = "Tctl";
        }

        return {
            {"model", cpu_model_.empty() ? json("CPU") : json(cpu_model_)},
            {"threads", cpu_threads_ > 0 ? json(cpu_threads_) : json(nullptr)},
            {"util_pct", util},
            {"temp_c", temp_c},
            {"temp_label", temp_label},
            {"container", is_container_},
        };
    }

    json sample_mem() {
        uint64_t total = 0, avail = 0;
        std::ifstream f("/proc/meminfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                uint64_t kb = 0;
                if (iss >> kb) total = kb * 1024ull;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                uint64_t kb = 0;
                if (iss >> kb) avail = kb * 1024ull;
            }
        }
        if (total == 0) return json::object();
        uint64_t engine_rss = 0;
        {
            std::ifstream sf("/proc/self/status");
            std::string sl;
            while (std::getline(sf, sl)) {
                if (sl.rfind("VmRSS:", 0) == 0) {
                    std::istringstream iss(sl.substr(6));
                    uint64_t kb = 0;
                    if (iss >> kb) engine_rss = kb * 1024ull;
                    break;
                }
            }
        }
        return {
            {"total", total},
            {"available", avail},
            {"engine_ram_bytes", engine_rss > 0 ? json(engine_rss) : json(nullptr)},
        };
    }

    json sample_disk(double now) {
        if (disk_mount_.empty()) return nullptr;
        json rd_bps = nullptr, wr_bps = nullptr;
        json tot_rd_bps = nullptr, tot_wr_bps = nullptr;
        json max_wr_dev = nullptr, max_wr_bps = nullptr;
        {
            std::ifstream f("/proc/diskstats");
            std::string line;
            const double dt = (has_prev_disk_ && now > prev_disk_t_) ? (now - prev_disk_t_) : 0.0;
            std::map<std::string, std::pair<uint64_t, uint64_t>> cur_secs;
            double sum_r = 0.0, sum_w = 0.0;
            bool any_tot = false;
            std::string best_w_dev;
            double best_w = -1.0;

            while (std::getline(f, line)) {
                std::istringstream iss(line);
                uint64_t maj = 0, min = 0;
                std::string name;
                if (!(iss >> maj >> min >> name)) continue;
                uint64_t f3 = 0, f4 = 0, sec_r = 0, f6 = 0, f7 = 0, f8 = 0, sec_w = 0;
                if (!(iss >> f3 >> f4 >> sec_r >> f6 >> f7 >> f8 >> sec_w)) continue;

                const bool is_target = (!disk_dev_.empty() && name == disk_dev_);
                const bool skip_virt =
                    name.rfind("loop", 0) == 0 || name.rfind("ram", 0) == 0 ||
                    name.rfind("zram", 0) == 0 || name.rfind("dm-", 0) == 0 ||
                    name.rfind("sr", 0) == 0   || name.rfind("fd", 0) == 0;
                std::error_code ec;
                const bool is_whole_disk = !skip_virt && fs::exists(fs::path("/sys/block") / name, ec);

                if (!is_target && !is_whole_disk) continue;
                cur_secs[name] = { sec_r, sec_w };

                if (dt > 0.0) {
                    auto pit = prev_disk_secs_.find(name);
                    if (pit != prev_disk_secs_.end()) {
                        const double r = (sec_r >= pit->second.first)
                            ? (double) (sec_r - pit->second.first) * 512.0 / dt : 0.0;
                        const double w = (sec_w >= pit->second.second)
                            ? (double) (sec_w - pit->second.second) * 512.0 / dt : 0.0;
                        if (is_target) {
                            rd_bps = (int64_t) std::llround(r);
                            wr_bps = (int64_t) std::llround(w);
                        }
                        if (is_whole_disk) {
                            sum_r += r;
                            sum_w += w;
                            any_tot = true;
                            if (w > best_w) {
                                best_w = w;
                                best_w_dev = name;
                            }
                        }
                    }
                }
            }
            if (!cur_secs.empty()) {
                prev_disk_secs_.swap(cur_secs);
                prev_disk_t_   = now;
                has_prev_disk_ = true;
            }
            if (any_tot) {
                tot_rd_bps = (int64_t) std::llround(sum_r);
                tot_wr_bps = (int64_t) std::llround(sum_w);
                if (!best_w_dev.empty()) {
                    max_wr_dev = best_w_dev;
                    max_wr_bps = (int64_t) std::llround(best_w);
                }
                if (rd_bps.is_null()) rd_bps = tot_rd_bps;
                if (wr_bps.is_null()) wr_bps = tot_wr_bps;
            }
        }
        json size_b = nullptr, used_b = nullptr;
        struct statvfs st{};
        if (statvfs(disk_mount_.c_str(), &st) == 0) {
            uint64_t tot = (uint64_t) st.f_blocks * (uint64_t) st.f_frsize;
            uint64_t use = (uint64_t) (st.f_blocks - st.f_bfree) * (uint64_t) st.f_frsize;
            size_b = tot;
            used_b = use;
        }
        return {
            {"device", disk_dev_.empty() ? json(nullptr) : json(disk_dev_)},
            {"mount", disk_mount_},
            {"read_bps", rd_bps},
            {"write_bps", wr_bps},
            {"total_read_bps", tot_rd_bps},
            {"total_write_bps", tot_wr_bps},
            {"max_write_dev", max_wr_dev},
            {"max_write_bps", max_wr_bps},
            {"size", size_b},
            {"used", used_b},
        };
    }

#elif defined(_WIN32)
    struct WinAdapter {
        std::string  name;
        uint32_t     vendor_id = 0;
        LUID         luid      = { 0, 0 };
        std::wstring luid_tag_low;
        uint64_t     ded_vram_bytes = 0;
        bool         is_discrete    = false;
    };

    HMODULE h_gdi32 = nullptr;
    HMODULE h_dxgi  = nullptr;
    HMODULE h_pdh   = nullptr;
    PFND3DKMT_OPENADAPTERFROMLUID fn_open_luid  = nullptr;
    PFND3DKMT_CLOSEADAPTER        fn_close_adp  = nullptr;
    PFND3DKMT_QUERYSTATISTICS     fn_query_stat = nullptr;

    using PFN_PdhOpenQueryW               = PDH_STATUS(WINAPI *)(LPCWSTR, DWORD_PTR, PDH_HQUERY *);
    using PFN_PdhAddEnglishCounterW       = PDH_STATUS(WINAPI *)(PDH_HQUERY, LPCWSTR, DWORD_PTR, PDH_HCOUNTER *);
    using PFN_PdhCollectQueryData         = PDH_STATUS(WINAPI *)(PDH_HQUERY);
    using PFN_PdhGetFormattedCounterArrayW = PDH_STATUS(WINAPI *)(PDH_HCOUNTER, DWORD, LPDWORD, LPDWORD, PPDH_FMT_COUNTERVALUE_ITEM_W);
    using PFN_PdhCloseQuery               = PDH_STATUS(WINAPI *)(PDH_HQUERY);

    PFN_PdhOpenQueryW                fn_pdh_open    = nullptr;
    PFN_PdhAddEnglishCounterW        fn_pdh_add     = nullptr;
    PFN_PdhCollectQueryData          fn_pdh_collect = nullptr;
    PFN_PdhGetFormattedCounterArrayW fn_pdh_array   = nullptr;
    PFN_PdhCloseQuery                fn_pdh_close   = nullptr;

    PDH_HQUERY   pdh_query       = nullptr;
    PDH_HCOUNTER pdh_gpu_cnt     = nullptr;
    PDH_HCOUNTER pdh_disk_rd_cnt = nullptr;
    PDH_HCOUNTER pdh_disk_wr_cnt = nullptr;
    bool         pdh_primed      = false;
    bool         pdh_collected   = false;

    std::vector<WinAdapter> adapters_;
    bool     has_prev_cpu_ = false;
    uint64_t prev_idle_    = 0;
    uint64_t prev_kernel_  = 0;
    uint64_t prev_user_    = 0;
    std::string disk_root_;

    static uint64_t ft_to_u64(const FILETIME & ft) {
        return ((uint64_t) ft.dwHighDateTime << 32) | (uint64_t) ft.dwLowDateTime;
    }

    static std::string wide_to_utf8(const wchar_t * ws) {
        if (!ws || !ws[0]) return "";
        int n = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
        if (n <= 1) return "";
        std::string out((size_t) n - 1, '\0');
        WideCharToMultiByte(CP_UTF8, 0, ws, -1, out.data(), n, nullptr, nullptr);
        return out;
    }

    static std::wstring make_luid_tag_low(const LUID & luid) {
        wchar_t buf[64];
        std::swprintf(buf, 64, L"luid_0x%08x_0x%08x",
                      (unsigned int) luid.HighPart, (unsigned int) luid.LowPart);
        return buf;
    }

    void discover() {
        adapters_.clear();
        cpu_threads_ = (int) GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        // CPU name from registry
        HKEY hkey = nullptr;
        if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_READ, &hkey) == ERROR_SUCCESS) {
            char buf[256] = {};
            DWORD sz = sizeof(buf) - 1;
            if (RegQueryValueExA(hkey, "ProcessorNameString", nullptr, nullptr, (LPBYTE) buf, &sz) == ERROR_SUCCESS) {
                cpu_model_ = trim_str(buf);
            }
            RegCloseKey(hkey);
        }

        // Load D3DKMT
        if (!h_gdi32) {
            h_gdi32 = LoadLibraryW(L"gdi32.dll");
            if (h_gdi32) {
                fn_open_luid  = (PFND3DKMT_OPENADAPTERFROMLUID) GetProcAddress(h_gdi32, "D3DKMTOpenAdapterFromLuid");
                fn_close_adp  = (PFND3DKMT_CLOSEADAPTER)        GetProcAddress(h_gdi32, "D3DKMTCloseAdapter");
                fn_query_stat = (PFND3DKMT_QUERYSTATISTICS)     GetProcAddress(h_gdi32, "D3DKMTQueryStatistics");
            }
        }
        // Enumerate DXGI adapters
        if (!h_dxgi) {
            h_dxgi = LoadLibraryW(L"dxgi.dll");
        }
        if (h_dxgi) {
            using PFN_CreateDXGIFactory1 = HRESULT(WINAPI *)(REFIID, void **);
            auto fn_create = (PFN_CreateDXGIFactory1) GetProcAddress(h_dxgi, "CreateDXGIFactory1");
            if (fn_create) {
                static const GUID kIID_IDXGIFactory1 = {
                    0x770aae78, 0xf26f, 0x4dba, { 0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87 }
                };
                IDXGIFactory1 * fac = nullptr;
                if (SUCCEEDED(fn_create(kIID_IDXGIFactory1, (void **) &fac)) && fac) {
                    std::set<std::pair<LONG, DWORD>> seen;
                    for (UINT idx = 0; ; ++idx) {
                        IDXGIAdapter1 * adp = nullptr;
                        if (fac->EnumAdapters1(idx, &adp) == DXGI_ERROR_NOT_FOUND) break;
                        if (!adp) continue;
                        DXGI_ADAPTER_DESC1 desc{};
                        if (SUCCEEDED(adp->GetDesc1(&desc))) {
                            bool is_sw = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
                            auto key = std::make_pair(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
                            if (!is_sw && seen.insert(key).second && desc.DedicatedVideoMemory >= 512ull * 1024ull * 1024ull) {
                                WinAdapter wa;
                                wa.name           = wide_to_utf8(desc.Description);
                                wa.vendor_id      = desc.VendorId;
                                wa.luid           = desc.AdapterLuid;
                                wa.luid_tag_low   = make_luid_tag_low(desc.AdapterLuid);
                                wa.ded_vram_bytes = (uint64_t) desc.DedicatedVideoMemory;
                                wa.is_discrete    = wa.ded_vram_bytes >= 3ull * 1024ull * 1024ull * 1024ull;
                                adapters_.push_back(std::move(wa));
                            }
                        }
                        adp->Release();
                    }
                    fac->Release();
                }
            }
        }

        // Dynamically load PDH for GPU engine utilization
        if (!h_pdh) {
            h_pdh = LoadLibraryW(L"pdh.dll");
            if (h_pdh) {
                fn_pdh_open    = (PFN_PdhOpenQueryW)                GetProcAddress(h_pdh, "PdhOpenQueryW");
                fn_pdh_add     = (PFN_PdhAddEnglishCounterW)        GetProcAddress(h_pdh, "PdhAddEnglishCounterW");
                fn_pdh_collect = (PFN_PdhCollectQueryData)          GetProcAddress(h_pdh, "PdhCollectQueryData");
                fn_pdh_array   = (PFN_PdhGetFormattedCounterArrayW) GetProcAddress(h_pdh, "PdhGetFormattedCounterArrayW");
                fn_pdh_close   = (PFN_PdhCloseQuery)                GetProcAddress(h_pdh, "PdhCloseQuery");
                if (fn_pdh_open && fn_pdh_add && fn_pdh_collect && fn_pdh_array && fn_pdh_close) {
                    if (fn_pdh_open(nullptr, 0, &pdh_query) == ERROR_SUCCESS) {
                        bool any_cnt = false;
                        if (fn_pdh_add(pdh_query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &pdh_gpu_cnt) == ERROR_SUCCESS) {
                            any_cnt = true;
                        }
                        if (fn_pdh_add(pdh_query, L"\\LogicalDisk(*)\\Disk Read Bytes/sec", 0, &pdh_disk_rd_cnt) == ERROR_SUCCESS) {
                            any_cnt = true;
                        }
                        if (fn_pdh_add(pdh_query, L"\\LogicalDisk(*)\\Disk Write Bytes/sec", 0, &pdh_disk_wr_cnt) == ERROR_SUCCESS) {
                            any_cnt = true;
                        }
                        if (any_cnt) {
                            fn_pdh_collect(pdh_query);
                            pdh_primed = true;
                        }
                    }
                }
            }
        }

        discover_disk();
    }

    void discover_disk() {
        disk_root_.clear();
        std::string target = !disk_override_.empty() ? disk_override_ : model_path_;
        if (target.empty()) {
            char cwd[MAX_PATH] = {};
            if (GetCurrentDirectoryA(MAX_PATH, cwd) > 0) target = cwd;
        }
        if (target.size() >= 2 && target[1] == ':') {
            disk_root_ = target.substr(0, 2) + "\\";
        }
    }

    uint64_t query_vram_used(const WinAdapter & wa) {
        if (!fn_open_luid || !fn_close_adp || !fn_query_stat) return 0;
        D3DKMT_OPENADAPTERFROMLUID open_arg{};
        open_arg.AdapterLuid = wa.luid;
        if (fn_open_luid(&open_arg) != 0) return 0;
        uint64_t used = 0;
        D3DKMT_QUERYSTATISTICS q{};
        q.Type        = D3DKMT_QUERYSTATISTICS_ADAPTER;
        q.AdapterLuid = wa.luid;
        if (fn_query_stat(&q) == 0) {
            UINT n_seg = q.QueryResult.AdapterInformation.NbSegments;
            for (UINT s = 0; s < n_seg && s < 64; ++s) {
                D3DKMT_QUERYSTATISTICS sq{};
                sq.Type                  = D3DKMT_QUERYSTATISTICS_SEGMENT;
                sq.AdapterLuid           = wa.luid;
                sq.QuerySegment.SegmentId = s;
                if (fn_query_stat(&sq) == 0 && !sq.QueryResult.SegmentInformation.Aperture) {
                    used += (uint64_t) sq.QueryResult.SegmentInformation.BytesResident;
                }
            }
        }
        D3DKMT_CLOSEADAPTER close_arg{};
        close_arg.hAdapter = open_arg.hAdapter;
        fn_close_adp(&close_arg);
        return used;
    }

    void collect_pdh() {
        pdh_collected = false;
        if (pdh_primed && pdh_query && fn_pdh_collect) {
            pdh_collected = (fn_pdh_collect(pdh_query) == ERROR_SUCCESS);
        }
    }

    std::map<std::string, double> read_pdh_disk_map(PDH_HCOUNTER cnt) const {
        std::map<std::string, double> out;
        if (!pdh_collected || !cnt || !fn_pdh_array) return out;
        DWORD buf_sz = 0, item_cnt = 0;
        if (fn_pdh_array(cnt, PDH_FMT_DOUBLE, &buf_sz, &item_cnt, nullptr) != (PDH_STATUS) PDH_MORE_DATA || buf_sz == 0) {
            return out;
        }
        std::vector<uint8_t> buf(buf_sz);
        auto * items = reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(buf.data());
        if (fn_pdh_array(cnt, PDH_FMT_DOUBLE, &buf_sz, &item_cnt, items) != ERROR_SUCCESS) {
            return out;
        }
        for (DWORD i = 0; i < item_cnt; ++i) {
            if ((items[i].FmtValue.CStatus != ERROR_SUCCESS &&
                 items[i].FmtValue.CStatus != PDH_CSTATUS_NEW_DATA) || !items[i].szName) {
                continue;
            }
            std::string nm = wide_to_utf8(items[i].szName);
            for (char & ch : nm) ch = (char) std::toupper((unsigned char) ch);
            double v = items[i].FmtValue.doubleValue;
            if (std::isfinite(v) && v >= 0.0) {
                out[nm] = v;
            }
        }
        return out;
    }

    json sample_gpus(double /*dt*/, double & /*delta_energy_j*/) {
        // Collect PDH GPU utilization by LUID
        std::map<std::wstring, double> util_by_luid;
        if (pdh_collected && pdh_gpu_cnt && fn_pdh_array) {
            {
                DWORD buf_sz = 0, item_cnt = 0;
                if (fn_pdh_array(pdh_gpu_cnt, PDH_FMT_DOUBLE, &buf_sz, &item_cnt, nullptr) == (PDH_STATUS) PDH_MORE_DATA && buf_sz > 0) {
                    std::vector<uint8_t> buf(buf_sz);
                    auto * items = reinterpret_cast<PPDH_FMT_COUNTERVALUE_ITEM_W>(buf.data());
                    if (fn_pdh_array(pdh_gpu_cnt, PDH_FMT_DOUBLE, &buf_sz, &item_cnt, items) == ERROR_SUCCESS) {
                        std::map<std::pair<std::wstring, std::wstring>, double> per_eng;
                        for (DWORD i = 0; i < item_cnt; ++i) {
                            if (items[i].FmtValue.CStatus != ERROR_SUCCESS || !items[i].szName) continue;
                            std::wstring nm(items[i].szName);
                            for (auto & ch : nm) ch = (wchar_t) std::towlower(ch);
                            auto pos = nm.find(L"luid_");
                            if (pos == std::wstring::npos) continue;
                            std::wstring tag = nm.substr(pos, 26); // luid_0x00000000_0x00000000
                            auto epos = nm.find(L"engtype_");
                            std::wstring eng = epos != std::wstring::npos ? nm.substr(epos) : L"all";
                            per_eng[{tag, eng}] += items[i].FmtValue.doubleValue;
                        }
                        for (const auto & kv : per_eng) {
                            auto & cur = util_by_luid[kv.first.first];
                            cur = std::max(cur, std::min(100.0, kv.second));
                        }
                    }
                }
            }
        }

        json arr = json::array();
        int idx = 0;
        for (const auto & wa : adapters_) {
            if (!wa.is_discrete && adapters_.size() > 1) continue;
            uint64_t used = query_vram_used(wa);
            auto it = util_by_luid.find(wa.luid_tag_low);
            json busy = (it != util_by_luid.end()) ? json((int) std::lround(it->second)) : json(nullptr);
            arr.push_back({
                {"id", "gpu" + std::to_string(idx)},
                {"label", "GPU" + std::to_string(idx)},
                {"name", wa.name},
                {"pci", nullptr},
                {"busy_pct", busy},
                {"vram_used", used > 0 ? json(used) : json(nullptr)},
                {"vram_total", wa.ded_vram_bytes},
                {"temp_edge", nullptr},
                {"temp_junction", nullptr},
                {"temp_mem", nullptr},
                {"power_w", nullptr},
                {"power_cap_w", nullptr},
                {"sclk_mhz", nullptr},
                {"mclk_mhz", nullptr},
                {"fan_rpm", nullptr},
                {"fan_max", nullptr},
                {"link", nullptr},
            });
            idx++;
        }
        return arr;
    }

    json sample_cpu() {
        json util = nullptr;
        FILETIME idle_ft{}, kern_ft{}, user_ft{};
        if (GetSystemTimes(&idle_ft, &kern_ft, &user_ft)) {
            uint64_t idle = ft_to_u64(idle_ft);
            uint64_t kern = ft_to_u64(kern_ft);
            uint64_t user = ft_to_u64(user_ft);
            if (has_prev_cpu_) {
                uint64_t di = idle - prev_idle_;
                uint64_t dk = kern - prev_kernel_;
                uint64_t du = user - prev_user_;
                uint64_t dt = dk + du;
                if (dt > 0) {
                    double u = 100.0 * (1.0 - (double) di / (double) dt);
                    util = round_nd(std::clamp(u, 0.0, 100.0), 1);
                }
            }
            prev_idle_    = idle;
            prev_kernel_  = kern;
            prev_user_    = user;
            has_prev_cpu_ = true;
        }
        return {
            {"model", cpu_model_.empty() ? json("CPU") : json(cpu_model_)},
            {"threads", cpu_threads_ > 0 ? json(cpu_threads_) : json(nullptr)},
            {"util_pct", util},
            {"temp_c", nullptr},
            {"temp_label", nullptr},
            {"container", false},
        };
    }

    json sample_mem() {
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return json::object();
        uint64_t engine_rss = 0;
        PROCESS_MEMORY_COUNTERS_EX pmc{};
        pmc.cb = sizeof(pmc);
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
            engine_rss = pmc.WorkingSetSize > 0 ? (uint64_t) pmc.WorkingSetSize : (uint64_t) pmc.PrivateUsage;
        }
        return {
            {"total", (uint64_t) ms.ullTotalPhys},
            {"available", (uint64_t) ms.ullAvailPhys},
            {"engine_ram_bytes", engine_rss > 0 ? json(engine_rss) : json(nullptr)},
        };
    }

    json sample_disk(double /*now*/) {
        if (disk_root_.empty()) return nullptr;
        ULARGE_INTEGER avail{}, total{}, free_b{};
        if (!GetDiskFreeSpaceExA(disk_root_.c_str(), &avail, &total, &free_b)) {
            return nullptr;
        }
        std::string dev = disk_root_.substr(0, 2);
        std::string dev_up = dev;
        for (char & ch : dev_up) ch = (char) std::toupper((unsigned char) ch);

        json rd_bps = nullptr, wr_bps = nullptr;
        json tot_rd_bps = nullptr, tot_wr_bps = nullptr;
        json max_wr_dev = nullptr, max_wr_bps = nullptr;

        const auto rd_map = read_pdh_disk_map(pdh_disk_rd_cnt);
        const auto wr_map = read_pdh_disk_map(pdh_disk_wr_cnt);

        if (auto it = rd_map.find("_TOTAL"); it != rd_map.end()) {
            tot_rd_bps = (int64_t) std::llround(it->second);
        }
        if (auto it = wr_map.find("_TOTAL"); it != wr_map.end()) {
            tot_wr_bps = (int64_t) std::llround(it->second);
        }
        if (auto it = rd_map.find(dev_up); it != rd_map.end()) {
            rd_bps = (int64_t) std::llround(it->second);
        } else if (!tot_rd_bps.is_null()) {
            rd_bps = tot_rd_bps;
        }
        if (auto it = wr_map.find(dev_up); it != wr_map.end()) {
            wr_bps = (int64_t) std::llround(it->second);
        } else if (!tot_wr_bps.is_null()) {
            wr_bps = tot_wr_bps;
        }

        double best_w = -1.0;
        std::string best_dev;
        for (const auto & kv : wr_map) {
            if (kv.first == "_TOTAL") continue;
            if (kv.first.size() == 2 && kv.first[1] == ':' && kv.second > best_w) {
                best_w   = kv.second;
                best_dev = kv.first;
            }
        }
        if (!best_dev.empty()) {
            max_wr_dev = best_dev;
            max_wr_bps = (int64_t) std::llround(best_w);
        }

        return {
            {"device", dev},
            {"mount", disk_root_},
            {"read_bps", rd_bps},
            {"write_bps", wr_bps},
            {"total_read_bps", tot_rd_bps},
            {"total_write_bps", tot_wr_bps},
            {"max_write_dev", max_wr_dev},
            {"max_write_bps", max_wr_bps},
            {"size", (uint64_t) total.QuadPart},
            {"used", (uint64_t) (total.QuadPart - free_b.QuadPart)},
        };
    }
#else
    void collect_pdh() {}
    void discover() {
        cpu_threads_ = (int) std::thread::hardware_concurrency();
    }
    void discover_disk() {}
    json sample_gpus(double, double &) { return json::array(); }
    json sample_cpu() {
        return {
            {"model", "CPU"}, {"threads", cpu_threads_ > 0 ? json(cpu_threads_) : json(nullptr)},
            {"util_pct", nullptr}, {"temp_c", nullptr}, {"temp_label", nullptr}, {"container", false},
        };
    }
    json sample_mem() { return json::object(); }
    json sample_disk(double) { return nullptr; }
#endif
};

// ---- Active slot live state ----------------------------------------------------------------

struct ActiveSlotState {
    int         slot_id         = 0;
    int         task_id         = 0;
    double      t_start         = 0.0;
    double      t_boundary      = 0.0;
    double      ttft_s          = -1.0;
    int32_t     prompt_total    = 0;
    int32_t     cached          = 0;
    int32_t     new_total       = 0;
    int32_t     new_done        = 0;
    int32_t     chunk_end       = 0;
    int32_t     chunk_size      = 0;
    int32_t     chunks_done     = 0;
    int32_t     chunks_total    = 0;
    double      chunk_rate      = 0.0;
    int32_t     decoded         = 0;
    int32_t     vision_images   = 0;
    bool        is_decode       = false;
    uint64_t    moe_hits_start  = 0;
    uint64_t    moe_probes_start = 0;
    server_monitor_client_info client;
    std::deque<std::pair<double, int32_t>> decode_win;
};

} // namespace

// ---- valinor_monitor::Impl -----------------------------------------------------------------

struct valinor_monitor::Impl {
    mutable std::mutex mtx;
    std::condition_variable cv_stop;
    std::atomic<bool> stopping{false};
    std::atomic<int>  sse_clients{0};
    std::atomic<int64_t> last_watch_ms{0};

    // Paths
    bool     disk_enabled = true;
    fs::path data_dir;
    fs::path requests_file;
    fs::path rollups_file;
    fs::path energy_file;
    fs::path settings_file;

    // Settings
    MonitorSettings cfg;

    // Server & runtime info
    int64_t     pid          = current_pid();
    std::string server_status = "loading"; // "loading", "up", "router"
    double      server_since = now_unix_s();
    server_monitor_runtime_info runtime;

    // Live state
    std::map<int, ActiveSlotState> active_slots;
    bool       has_last_row     = false;
    RequestRow last_row;
    int32_t    kv_used          = 0;
    double     last_prefill_tps = 0.0;

    // 1-second strip history
    int                window_s = 600;
    std::deque<double> hist_p;
    std::deque<double> hist_d;
    int64_t            hist_seq = 0;
    int64_t            hist_t   = 0;

    // Latest metrics & hardware
    json metrics_json  = json::object();
    json hardware_json = nullptr;
    HardwareSampler hw;

    // Persistent request log, rollups, energy
    std::vector<RequestRow> requests; // chronological (oldest first)
    std::map<std::pair<std::string, std::string>, RollupRow> rollups; // (day, client)
    std::map<int64_t, double> energy_wh; // hour_epoch -> wh

    // Stats cache
    mutable std::mutex stats_mtx;
    mutable std::map<std::string, std::pair<double, json>> stats_cache;

    // Reverse DNS cache
    mutable std::mutex dns_mtx;
    std::condition_variable dns_cv;
    std::unordered_map<std::string, std::string> dns_cache; // ip -> hostname ("" if lookup failed)
    std::deque<std::string> dns_queue;
    std::unordered_set<std::string> dns_queued;

    // Background threads
    std::thread th_tick;
    std::thread th_hw;
    std::thread th_dns;

    // ---- Helper methods --------------------------------------------------------------------

    void mark_watched() {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        last_watch_ms.store(ms, std::memory_order_relaxed);
    }

    void invalidate_stats_cache() {
        std::lock_guard<std::mutex> lk(stats_mtx);
        stats_cache.clear();
    }

    std::string lookup_client_name_locked(const std::string & ip) const {
        if (ip.empty()) return "";
        auto it = cfg.client_names.find(ip);
        if (it != cfg.client_names.end()) {
            return it->second;
        }
        if (!cfg.resolve_dns) {
            return "";
        }
        std::lock_guard<std::mutex> dlk(dns_mtx);
        auto dit = dns_cache.find(ip);
        if (dit != dns_cache.end()) {
            return dit->second;
        }
        return "";
    }

    void enqueue_dns(const std::string & ip) {
        if (ip.empty() || !is_valid_ip(ip)) return;
        std::lock_guard<std::mutex> dlk(dns_mtx);
        if (dns_cache.count(ip) || dns_queued.count(ip)) return;
        if (dns_queue.size() < 256) {
            dns_queue.push_back(ip);
            dns_queued.insert(ip);
            dns_cv.notify_one();
        }
    }

    // ---- Disk persistence ------------------------------------------------------------------

    void load_persisted() {
        if (!disk_enabled) return;

        // 1. Settings
        {
            std::ifstream f(settings_file, std::ios::binary);
            if (f) {
                try {
                    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    json j = json::parse(buf);
                    cfg.load_from_json(j);
                } catch (...) {}
            }
        }
        // Apply window from loaded settings
        window_s = cfg.live_window_min * 60;
        hist_p.assign((size_t) window_s, 0.0);
        hist_d.assign((size_t) window_s, 0.0);

        // 2. Rollups
        {
            std::ifstream f(rollups_file, std::ios::binary);
            if (f) {
                try {
                    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    json j = json::parse(buf);
                    if (j.is_array()) {
                        for (const auto & item : j) {
                            RollupRow rr;
                            if (RollupRow::from_json(item, rr)) {
                                rollups[{rr.day, rr.client}] = rr;
                            }
                        }
                    }
                } catch (...) {}
            }
        }

        // 3. Energy
        {
            std::ifstream f(energy_file, std::ios::binary);
            if (f) {
                try {
                    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                    json j = json::parse(buf);
                    if (j.is_object()) {
                        for (auto it = j.begin(); it != j.end(); ++it) {
                            if (it.value().is_number()) {
                                int64_t hr = std::strtoll(it.key().c_str(), nullptr, 10);
                                double wh  = it.value().get<double>();
                                if (hr > 0 && wh > 0.0) {
                                    energy_wh[hr] = wh;
                                }
                            }
                        }
                    }
                } catch (...) {}
            }
        }

        // 4. Requests JSONL
        {
            std::ifstream f(requests_file);
            std::string line;
            while (std::getline(f, line)) {
                if (line.empty()) continue;
                try {
                    RequestRow r;
                    if (RequestRow::from_storage_json(json::parse(line), r)) {
                        requests.push_back(std::move(r));
                    }
                } catch (...) {}
            }
        }
        if (!requests.empty()) {
            std::sort(requests.begin(), requests.end(), [](const RequestRow & a, const RequestRow & b) {
                return a.t_end < b.t_end;
            });
            last_row = requests.back();
            has_last_row = true;
            for (auto it = requests.rbegin(); it != requests.rend(); ++it) {
                if (it->has_prompt_timing && it->prompt_n >= BIG_PROMPT_TOKENS && it->prompt_ms > 0.0) {
                    last_prefill_tps = (double) it->prompt_n / it->prompt_ms * 1000.0;
                    break;
                }
            }
            seed_history_locked(now_unix_s());
        }

        prune_locked(now_unix_s());
    }

    void append_request_disk(const RequestRow & r) {
        if (!disk_enabled) return;
        try {
            if (requests_file.has_parent_path()) {
                fs::create_directories(requests_file.parent_path());
            }
            std::ofstream f(requests_file, std::ios::app | std::ios::binary);
            if (f) {
                f << r.to_storage_json().dump() << "\n";
                f.flush();
            }
        } catch (...) {}
    }

    void save_rollups_disk_locked() {
        if (!disk_enabled) return;
        json arr = json::array();
        for (const auto & kv : rollups) {
            arr.push_back(kv.second.to_json());
        }
        atomic_write_text(rollups_file, arr.dump());
    }

    void save_requests_disk_locked() {
        if (!disk_enabled) return;
        std::ostringstream ss;
        for (const auto & r : requests) {
            ss << r.to_storage_json().dump() << "\n";
        }
        atomic_write_text(requests_file, ss.str());
    }

    void save_energy_disk_locked() {
        if (!disk_enabled) return;
        json obj = json::object();
        for (const auto & kv : energy_wh) {
            obj[std::to_string(kv.first)] = round_nd(kv.second, 4);
        }
        atomic_write_text(energy_file, obj.dump());
    }

    void save_settings_disk_locked() {
        if (!disk_enabled) return;
        atomic_write_text(settings_file, cfg.to_file_json().dump(2) + "\n");
    }

    int prune_locked(double now) {
        if (cfg.retention_days <= 0) return 0;
        const double cutoff = now - (double) cfg.retention_days * 86400.0;
        std::vector<RequestRow> kept;
        kept.reserve(requests.size());
        int pruned = 0;
        for (const auto & r : requests) {
            if (r.t_end < cutoff) {
                std::string day = local_day_str(r.t_start);
                auto & rr = rollups[{day, r.client}];
                rr.day    = day;
                rr.client = r.client;
                rr.add_request(r);
                pruned++;
            } else {
                kept.push_back(r);
            }
        }
        if (pruned > 0) {
            requests.swap(kept);
            save_rollups_disk_locked();
            save_requests_disk_locked();
            invalidate_stats_cache();
        }
        return pruned;
    }

    // ---- Live strip history ----------------------------------------------------------------

    void seed_history_locked(double now) {
        int64_t end   = (int64_t) now;
        int64_t start = end - window_s + 1;
        std::vector<double> p((size_t) window_s, 0.0);
        std::vector<double> d((size_t) window_s, 0.0);
        auto paint = [&](std::vector<double> & arr, double t0, double t1, double v) {
            int64_t a = std::max<int64_t>((int64_t) t0, start);
            int64_t b = std::min<int64_t>((int64_t) t1, end);
            for (int64_t s = a; s <= b; ++s) {
                size_t idx = (size_t) (s - start);
                if (idx < arr.size()) arr[idx] = std::max(arr[idx], v);
            }
        };
        for (const auto & r : requests) {
            if (r.t_end < (double) start || !r.has_prompt_timing) continue;
            double t_dec = r.t_start + r.prompt_ms / 1000.0;
            if (r.prompt_n > 0 && r.prompt_ms > 0.0) {
                paint(p, r.t_start, t_dec, (double) r.prompt_n / r.prompt_ms * 1000.0);
            }
            if (r.has_gen_timing && r.gen_n > 0 && r.gen_ms > 0.0) {
                paint(d, t_dec, r.t_end, (double) r.gen_n / r.gen_ms * 1000.0);
            }
        }
        hist_p.assign(p.begin(), p.end());
        hist_d.assign(d.begin(), d.end());
        hist_t = end;
        hist_seq += window_s;
    }

    void resize_window_locked(int new_window_s) {
        if (new_window_s == window_s) return;
        std::deque<double> np((size_t) new_window_s, 0.0);
        std::deque<double> nd((size_t) new_window_s, 0.0);
        size_t copy_n = std::min<size_t>((size_t) new_window_s, hist_p.size());
        for (size_t i = 0; i < copy_n; ++i) {
            np[(size_t) new_window_s - copy_n + i] = hist_p[hist_p.size() - copy_n + i];
            nd[(size_t) new_window_s - copy_n + i] = hist_d[hist_d.size() - copy_n + i];
        }
        hist_p.swap(np);
        hist_d.swap(nd);
        window_s = new_window_s;
    }

    json build_slot_current_locked(const ActiveSlotState & s, double now, double & out_pre_rate, double & out_dec_rate) const {
        double rate = s.chunk_rate > 0.0 ? s.chunk_rate : last_prefill_tps;
        double est  = (double) s.new_done;
        int32_t new_end = s.chunk_end > 0 ? s.chunk_end : s.new_total;
        if (!s.is_decode && rate > 0.0 && now > s.t_boundary) {
            est = std::min((double) new_end, (double) s.new_done + rate * (now - s.t_boundary));
        }
        int32_t new_total = s.new_total;
        if (new_total > 0 && new_total < new_end) {
            new_total = new_end;
        }
        double dec_rate = 0.0;
        bool has_dec_rate = false;
        if (s.decode_win.size() >= 2 && s.decode_win.back().first > s.decode_win.front().first) {
            double dt = s.decode_win.back().first - s.decode_win.front().first;
            int32_t dn = s.decode_win.back().second - s.decode_win.front().second;
            if (dt > 0.0 && dn >= 0) {
                dec_rate = round_nd((double) dn / dt, 2);
                has_dec_rate = true;
            }
        }
        if (!s.is_decode && rate > 0.0) out_pre_rate = rate;
        if (s.is_decode && has_dec_rate) out_dec_rate = dec_rate;

        std::string cname = lookup_client_name_locked(s.client.client);
        return {
            {"slot", s.slot_id},
            {"task", s.task_id},
            {"phase", s.is_decode ? "decode" : "prefill"},
            {"t_start", round_nd(s.t_start, 3)},
            {"elapsed_s", round_nd(std::max(0.0, now - s.t_start), 2)},
            {"cached", s.cached},
            {"new_done", s.new_done},
            {"new_done_est", (int64_t) std::llround(est)},
            {"chunk_end", !s.is_decode ? json(new_end) : json(nullptr)},
            {"new_total", !s.is_decode ? (new_total > 0 ? json(new_total) : json(nullptr)) : json(s.new_done)},
            {"chunks_done", s.chunks_done},
            {"chunks_total", s.chunks_total > 0 ? json(s.chunks_total) : json(nullptr)},
            {"prefill_rate", rate > 0.0 ? json(round_nd(rate, 1)) : json(nullptr)},
            {"prefill_rate_measured", s.chunk_rate > 0.0},
            {"decoded", s.decoded},
            {"decode_rate", (s.is_decode && has_dec_rate) ? json(dec_rate) : json(nullptr)},
            {"ttft_s", s.ttft_s >= 0.0 ? json(round_nd(s.ttft_s, 3)) : json(nullptr)},
            {"has_vision", s.vision_images > 0},
            {"vision_images", s.vision_images},
            {"client", s.client.client.empty() ? json(nullptr) : json(s.client.client)},
            {"client_name", cname.empty() ? json(nullptr) : json(cname)},
            {"via", s.client.via.empty() ? json(nullptr) : json(s.client.via)},
            {"site", s.client.site.empty() ? json(nullptr) : json(s.client.site)},
            {"country", s.client.country.empty() ? json(nullptr) : json(s.client.country)},
        };
    }

    void tick_history_locked(double now) {
        double sum_p = 0.0, sum_d = 0.0;
        for (const auto & kv : active_slots) {
            double p = 0.0, d = 0.0;
            build_slot_current_locked(kv.second, now, p, d);
            sum_p += p;
            sum_d += d;
        }
        int64_t sec = (int64_t) now;
        if (hist_t == 0) {
            hist_t = sec - 1;
        }
        int64_t n = std::min<int64_t>(sec - hist_t, window_s);
        for (int64_t i = 0; i < n; ++i) {
            if (!hist_p.empty()) hist_p.pop_front();
            if (!hist_d.empty()) hist_d.pop_front();
            hist_p.push_back(round_nd(sum_p, 1));
            hist_d.push_back(round_nd(sum_d, 2));
            hist_seq++;
        }
        hist_t = sec;
    }

    json build_snapshot_locked(double now, bool include_history) const {
        std::string phase = "idle";
        json current = nullptr;
        json active_arr = json::array();
        double agg_pre = 0.0, agg_dec = 0.0;

        if (server_status == "loading") {
            phase = "loading";
        } else if (!active_slots.empty()) {
            bool any_decode = false;
            for (const auto & kv : active_slots) {
                double p = 0.0, d = 0.0;
                json slot_j = build_slot_current_locked(kv.second, now, p, d);
                agg_pre += p;
                agg_dec += d;
                if (kv.second.is_decode) any_decode = true;
                active_arr.push_back(slot_j);
                if (current.is_null()) {
                    current = slot_j;
                }
            }
            phase = any_decode ? "decode" : "prefill";
            // When multiple slots are active, expose aggregate throughput on current while preserving per-slot details
            if (active_slots.size() > 1) {
                if (any_decode && agg_dec > 0.0) {
                    current["decode_rate"] = round_nd(agg_dec, 2);
                } else if (!any_decode && agg_pre > 0.0) {
                    current["prefill_rate"] = round_nd(agg_pre, 1);
                }
            }
        }

        json last_j = nullptr;
        if (has_last_row) {
            last_j = last_row.to_api_json(lookup_client_name_locked(last_row.client));
        }

        json sv = {
            {"status", server_status},
            {"pid", pid},
            {"model", runtime.model_name.empty() ? json(nullptr) : json(clean_model_display_name(runtime.model_name))},
            {"model_id", runtime.model_name.empty() ? json(nullptr) : json(runtime.model_name)},
            {"n_ctx", runtime.n_ctx > 0 ? json(runtime.n_ctx) : json(nullptr)},
            {"n_parallel", runtime.n_parallel},
            {"drafter", runtime.drafter.empty() ? json(nullptr) : json(runtime.drafter)},
            {"topology", runtime.topology.empty() ? json(nullptr) : json(runtime.topology)},
            {"has_vision", runtime.has_vision},
            {"since", round_nd(server_since, 3)},
            {"uptime_s", (int64_t) std::max(0.0, std::floor(now - server_since))},
        };

        json out = {
            {"t", round_nd(now, 3)},
            {"server", sv},
            {"phase", phase},
            {"current", current},
            {"active_slots", active_arr},
            {"last", last_j},
            {"context", {
                {"n_ctx", runtime.n_ctx > 0 ? json(runtime.n_ctx) : json(nullptr)},
                {"used", kv_used > 0 ? json(kv_used) : json(nullptr)},
            }},
            {"metrics", metrics_json},
            {"hardware", cfg.hardware ? hardware_json : json(nullptr)},
            {"hist_seq", hist_seq},
            {"window", window_s},
            {"sample", {
                {"prefill", hist_p.empty() ? 0.0 : hist_p.back()},
                {"decode", hist_d.empty() ? 0.0 : hist_d.back()},
            }},
            {"ui", {
                {"log_rows", cfg.log_rows},
            }},
        };

        if (include_history) {
            out["history"] = {
                {"prefill", std::vector<double>(hist_p.begin(), hist_p.end())},
                {"decode", std::vector<double>(hist_d.begin(), hist_d.end())},
                {"step_s", 1},
            };
        }
        return out;
    }

    // ---- Background loops ------------------------------------------------------------------

    void run_ticker() {
        double last_prune = now_unix_s();
        while (!stopping.load()) {
            double now = now_unix_s();
            {
                std::lock_guard<std::mutex> lk(mtx);
                tick_history_locked(now);
                if (now - last_prune >= 3600.0) {
                    prune_locked(now);
                    last_prune = now;
                }
            }
            std::unique_lock<std::mutex> lk(mtx);
            cv_stop.wait_for(lk, std::chrono::milliseconds(1000), [this] { return stopping.load(); });
        }
    }

    void run_hardware() {
        double flushed_t = now_unix_s();
        double pending_j = 0.0;
        while (!stopping.load()) {
            bool enabled = true;
            double step  = 1.0;
            std::string mpath, dover;
            {
                std::lock_guard<std::mutex> lk(mtx);
                enabled = cfg.hardware;
                step    = cfg.hardware_s;
                mpath   = runtime.model_path;
                dover   = cfg.disk_path;
            }
            if (enabled) {
                double now = now_unix_s();
                double dj  = 0.0;
                hw.update_disk_target(mpath, dover);
                json sample = hw.sample(now, std::max(10.0, 3.0 * step), dj);
                pending_j += dj;
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    hardware_json = std::move(sample);
                    if (now - flushed_t >= 60.0) {
                        if (pending_j > 0.0) {
                            int64_t hr = ((int64_t) now / 3600) * 3600;
                            energy_wh[hr] += pending_j / 3600.0;
                            save_energy_disk_locked();
                            invalidate_stats_cache();
                            pending_j = 0.0;
                        }
                        flushed_t = now;
                    }
                }
            } else {
                std::lock_guard<std::mutex> lk(mtx);
                hardware_json = nullptr;
            }
            std::unique_lock<std::mutex> lk(mtx);
            cv_stop.wait_for(lk, std::chrono::milliseconds((int) std::max(250.0, step * 1000.0)),
                             [this] { return stopping.load(); });
        }
        // Final energy flush
        if (pending_j > 0.0) {
            std::lock_guard<std::mutex> lk(mtx);
            int64_t hr = ((int64_t) now_unix_s() / 3600) * 3600;
            energy_wh[hr] += pending_j / 3600.0;
            save_energy_disk_locked();
        }
    }

    void run_dns() {
        while (!stopping.load()) {
            std::string ip;
            {
                std::unique_lock<std::mutex> lk(dns_mtx);
                dns_cv.wait(lk, [this] { return stopping.load() || !dns_queue.empty(); });
                if (stopping.load()) break;
                ip = dns_queue.front();
                dns_queue.pop_front();
            }
            std::string host;
            struct sockaddr_storage ss{};
            socklen_t slen = 0;
            struct sockaddr_in * sin4 = reinterpret_cast<struct sockaddr_in *>(&ss);
            struct sockaddr_in6 * sin6 = reinterpret_cast<struct sockaddr_in6 *>(&ss);
            if (inet_pton(AF_INET, ip.c_str(), &sin4->sin_addr) == 1) {
                sin4->sin_family = AF_INET;
                slen = sizeof(struct sockaddr_in);
            } else if (inet_pton(AF_INET6, ip.c_str(), &sin6->sin6_addr) == 1) {
                sin6->sin6_family = AF_INET6;
                slen = sizeof(struct sockaddr_in6);
            }
            if (slen > 0) {
                char hbuf[NI_MAXHOST] = {};
                if (getnameinfo(reinterpret_cast<struct sockaddr *>(&ss), slen, hbuf, sizeof(hbuf), nullptr, 0, NI_NAMEREQD) == 0) {
                    host = hbuf;
                    auto dot = host.find('.');
                    if (dot != std::string::npos && dot > 0) {
                        host = host.substr(0, dot);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(dns_mtx);
                dns_cache[ip] = host;
                dns_queued.erase(ip);
            }
        }
    }

    json compute_summary_locked(int64_t filter_pid) const {
        int64_t n = 0, gen_n = 0, prompt_n = 0, reused = 0, da = 0, dg = 0, eh = 0, ep = 0;
        double gen_ms = 0.0, prompt_ms = 0.0;
        for (const auto & r : requests) {
            if (filter_pid >= 0 && r.pid != filter_pid) continue;
            n++;
            if (r.has_gen_timing) { gen_n += r.gen_n; gen_ms += r.gen_ms; }
            if (r.has_prompt_timing) { prompt_n += r.prompt_n; prompt_ms += r.prompt_ms; }
            reused += r.reused;
            da     += r.draft_accepted;
            dg     += r.draft_generated;
            eh     += r.expert_hits;
            ep     += r.expert_probes;
        }
        auto div = [](double a, double b, double k) -> json {
            return (a > 0.0 && b > 0.0) ? json(round_nd(a / b * k, 3)) : json(nullptr);
        };
        return {
            {"requests", n},
            {"decode_tps", div((double) gen_n, gen_ms, 1000.0)},
            {"prefill_tps", div((double) prompt_n, prompt_ms, 1000.0)},
            {"reused_tokens", reused},
            {"draft_acceptance", div((double) da, (double) dg, 1.0)},
            {"expert_hit_ratio", div((double) eh, (double) ep, 1.0)},
        };
    }

    json compute_stats_locked(const std::string & rng_in, double now) const {
        static const std::map<std::string, double> kRanges = {
            {"24h", 86400.0}, {"7d", 7.0 * 86400.0}, {"30d", 30.0 * 86400.0},
            {"90d", 90.0 * 86400.0}, {"1y", 365.0 * 86400.0}, {"all", 0.0},
        };
        std::string rng = kRanges.count(rng_in) ? rng_in : "7d";
        double span  = kRanges.at(rng);
        double since = span > 0.0 ? (now - span) : 0.0;
        std::string since_day = since > 0.0 ? local_day_str(since) : "";

        // Filter raw rows and rollups
        std::vector<const RequestRow *> raw;
        for (const auto & r : requests) {
            if (since == 0.0 || r.t_start >= since) {
                raw.push_back(&r);
            }
        }
        std::vector<const RollupRow *> rolls;
        std::set<std::string> roll_days;
        for (const auto & kv : rollups) {
            if (since == 0.0 || kv.second.day >= since_day) {
                rolls.push_back(&kv.second);
                roll_days.insert(kv.second.day);
            }
        }

        double first = 0.0;
        if (!raw.empty()) first = raw.front()->t_start;
        for (const auto * rr : rolls) {
            if (rr->t_first > 0.0 && (first == 0.0 || rr->t_first < first)) {
                first = rr->t_first;
            }
        }
        double start = (since > 0.0 && first > 0.0) ? std::max(since, first)
                     : (since > 0.0 ? since : (first > 0.0 ? first : now));
        bool hourly = (now - start) <= 2.0 * 86400.0;
        auto bucket_fn = [&](double t) -> double {
            return hourly ? (double) (((int64_t) t / 3600) * 3600) : local_midnight(t);
        };

        RollupRow total;
        std::map<int64_t, RollupRow> series;
        std::map<std::string, RollupRow> clients;
        struct HourBucket { int hour = 0; int64_t requests = 0; int64_t generated = 0; double busy_s = 0.0; };
        HourBucket hours[24];
        for (int h = 0; h < 24; ++h) hours[h].hour = h;

        std::vector<double> decode_v, prefill_v, ttft_v, ptot_v, pnew_v, out_v;
        std::map<std::string, std::vector<double>> ttft_by_client;
        struct ProxyMeta { std::string via, site, country; };
        std::map<std::string, ProxyMeta> proxied;

        for (const auto * rp : raw) {
            const auto & r = *rp;
            total.add_request(r);
            series[(int64_t) bucket_fn(r.t_start)].add_request(r);
            clients[r.client].add_request(r);
            if (!r.via.empty()) {
                proxied[r.client] = {r.via, r.site, r.country};
            }
            int h = local_hour(r.t_start);
            hours[h].requests++;
            if (r.has_gen_timing) hours[h].generated += r.gen_n;
            if (r.t_end >= r.t_start) hours[h].busy_s += (r.t_end - r.t_start);

            if (r.cancelled) continue;
            if (r.has_gen_timing && r.gen_n >= 32 && r.gen_ms > 0.0) {
                decode_v.push_back((double) r.gen_n / r.gen_ms * 1000.0);
            }
            if (r.has_prompt_timing && r.prompt_n >= BIG_PROMPT_TOKENS && r.prompt_ms > 0.0) {
                prefill_v.push_back((double) r.prompt_n / r.prompt_ms * 1000.0);
            }
            if (r.has_prompt_timing) {
                double ts = r.prompt_ms / 1000.0;
                ttft_v.push_back(ts);
                ttft_by_client[r.client].push_back(ts);
            }
            ptot_v.push_back((double) r.prompt_total);
            if (r.has_prompt_timing) pnew_v.push_back((double) r.prompt_n);
            if (r.has_gen_timing)    out_v.push_back((double) r.gen_n);
        }
        for (const auto * rr : rolls) {
            total.add_rollup(*rr);
            double dm = day_str_to_midnight(rr->day);
            if (dm > 0.0) series[(int64_t) bucket_fn(dm)].add_rollup(*rr);
            clients[rr->client].add_rollup(*rr);
        }

        // Energy per bucket
        std::map<int64_t, double> ebucket;
        double energy_sum = 0.0;
        int64_t e_since = 0;
        int64_t since_hr = since > 0.0 ? (((int64_t) since / 3600) * 3600) : 0;
        for (const auto & kv : energy_wh) {
            if (since_hr > 0 && kv.first < since_hr) continue;
            int64_t b = (int64_t) bucket_fn((double) kv.first);
            ebucket[b] += kv.second;
            energy_sum += kv.second;
            if (e_since == 0 || kv.first < e_since) e_since = kv.first;
        }

        // Continuous series buckets
        json pts = json::array();
        double b = bucket_fn(start);
        int64_t computed_for_wh = 0;
        int64_t e_since_bucket = e_since > 0 ? (int64_t) bucket_fn((double) e_since) : 0;
        while (b <= now && pts.size() < 2000) {
            int64_t bi = (int64_t) b;
            auto it = series.find(bi);
            json o = it != series.end() ? it->second.to_stats_out() : json(nullptr);
            int64_t pre_t = o.is_object() ? o["tokens"]["prefilled"].get<int64_t>() : 0;
            int64_t gen_t = o.is_object() ? o["tokens"]["generated"].get<int64_t>() : 0;
            if (e_since > 0 && bi >= e_since_bucket) {
                computed_for_wh += pre_t + gen_t;
            }
            pts.push_back({
                {"t", bi},
                {"requests", o.is_object() ? o["requests"] : json(0)},
                {"reused", o.is_object() ? o["tokens"]["reused"] : json(0)},
                {"prefilled", pre_t},
                {"generated", gen_t},
                {"decode_tps", o.is_object() ? o["decode_tps"] : json(nullptr)},
                {"prefill_tps", o.is_object() ? o["prefill_tps"] : json(nullptr)},
                {"busy_s", o.is_object() ? o["busy_s"] : json(0)},
                {"wh", round_nd(ebucket.count(bi) ? ebucket[bi] : 0.0, 2)},
            });
            b = hourly ? (b + 3600.0) : next_local_day(b);
        }

        json tot = total.to_stats_out();
        int64_t work = tot["tokens"]["prompt"].get<int64_t>() + tot["tokens"]["generated"].get<int64_t>();

        // Client rows sorted by total tokens descending
        std::vector<std::pair<int64_t, json>> cl_sorted;
        for (const auto & kv : clients) {
            json o = kv.second.to_stats_out();
            int64_t cwork = o["tokens"]["prompt"].get<int64_t>() + o["tokens"]["generated"].get<int64_t>();
            o["client"] = kv.first.empty() ? json(nullptr) : json(kv.first);
            std::string nm = lookup_client_name_locked(kv.first);
            o["name"]  = nm.empty() ? json(nullptr) : json(nm);
            o["share"] = work > 0 ? json(round_nd((double) cwork / (double) work, 4)) : json(nullptr);
            auto pit = proxied.find(kv.first);
            if (pit != proxied.end()) {
                o["via"]     = pit->second.via;
                o["site"]    = pit->second.site.empty() ? json(nullptr) : json(pit->second.site);
                o["country"] = pit->second.country.empty() ? json(nullptr) : json(pit->second.country);
            } else {
                o["via"] = nullptr; o["site"] = nullptr; o["country"] = nullptr;
            }
            auto tit = ttft_by_client.find(kv.first);
            if (tit != ttft_by_client.end() && !tit->second.empty()) {
                o["ttft_p50"] = round_nd(calc_percentile(tit->second, 0.5), 2);
            } else {
                o["ttft_p50"] = nullptr;
            }
            cl_sorted.push_back({cwork, std::move(o)});
        }
        std::sort(cl_sorted.begin(), cl_sorted.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });
        json cl_arr = json::array();
        for (auto & p : cl_sorted) cl_arr.push_back(std::move(p.second));

        json hours_arr = json::array();
        for (int h = 0; h < 24; ++h) {
            hours_arr.push_back({
                {"hour", hours[h].hour},
                {"requests", hours[h].requests},
                {"generated", hours[h].generated},
                {"busy_s", round_nd(hours[h].busy_s, 1)},
            });
        }

        double tracked_since = 0.0;
        for (const auto & r : requests) {
            if (!r.client.empty()) {
                tracked_since = r.t_start;
                break;
            }
        }
        double period = std::max(0.0, now - start);

        return {
            {"range", rng},
            {"since", round_nd(start, 3)},
            {"now", round_nd(now, 3)},
            {"bucket", hourly ? "hour" : "day"},
            {"totals", tot},
            {"utilisation", period > 0.0 ? json(round_nd(tot["busy_s"].get<double>() / period, 4)) : json(nullptr)},
            {"perf", {
                {"decode_tps", calc_dist(decode_v, 1)},
                {"prefill_tps", calc_dist(prefill_v, 0)},
                {"ttft_s", calc_dist(ttft_v, 2)},
                {"prompt", calc_dist(ptot_v, 0)},
                {"prefilled", calc_dist(pnew_v, 0)},
                {"output", calc_dist(out_v, 0)},
            }},
            {"series", pts},
            {"clients", cl_arr},
            {"hours", hours_arr},
            {"energy", {
                {"wh", round_nd(energy_sum, 1)},
                {"since", e_since > 0 ? json(e_since) : json(nullptr)},
                {"tokens_per_wh", energy_sum > 1.0 ? json(round_nd((double) computed_for_wh / energy_sum, 1)) : json(nullptr)},
            }},
            {"kept", {
                {"raw_requests", (int64_t) raw.size()},
                {"rollup_days", (int64_t) roll_days.size()},
                {"retention_days", cfg.retention_days},
                {"big_prompt", BIG_PROMPT_TOKENS},
            }},
            {"clients_since", tracked_since > 0.0 ? json(round_nd(tracked_since, 3)) : json(nullptr)},
        };
    }

    json build_settings_payload_locked() const {
        std::map<std::string, std::tuple<int64_t, double, std::string>> seen;
        for (const auto & r : requests) {
            if (r.client.empty()) continue;
            auto & e = seen[r.client];
            std::get<0>(e)++;
            if (r.t_end > std::get<1>(e)) std::get<1>(e) = r.t_end;
            if (!r.via.empty()) std::get<2>(e) = r.via;
        }
        std::vector<std::tuple<int64_t, std::string, double, std::string>> sorted_seen;
        for (const auto & kv : seen) {
            sorted_seen.push_back({std::get<0>(kv.second), kv.first, std::get<1>(kv.second), std::get<2>(kv.second)});
        }
        std::sort(sorted_seen.begin(), sorted_seen.end(), [](const auto & a, const auto & b) {
            return std::get<0>(a) > std::get<0>(b);
        });
        json seen_arr = json::array();
        for (size_t i = 0; i < sorted_seen.size() && i < 100; ++i) {
            const std::string & ip = std::get<1>(sorted_seen[i]);
            std::string nm = lookup_client_name_locked(ip);
            seen_arr.push_back({
                {"ip", ip},
                {"requests", std::get<0>(sorted_seen[i])},
                {"last", round_nd(std::get<2>(sorted_seen[i]), 3)},
                {"via", std::get<3>(sorted_seen[i]).empty() ? json(nullptr) : json(std::get<3>(sorted_seen[i]))},
                {"name", nm.empty() ? json(nullptr) : json(nm)},
            });
        }

        uint64_t disk_bytes = 0;
        if (disk_enabled) {
            std::error_code ec;
            for (const auto & p : {requests_file, rollups_file, energy_file, settings_file}) {
                if (fs::exists(p, ec)) disk_bytes += fs::file_size(p, ec);
            }
        }
        std::set<std::string> rdays;
        double rfirst = 0.0;
        for (const auto & kv : rollups) {
            rdays.insert(kv.second.day);
            if (kv.second.t_first > 0.0 && (rfirst == 0.0 || kv.second.t_first < rfirst)) {
                rfirst = kv.second.t_first;
            }
        }
        json store_info = {
            {"rows", (int64_t) requests.size()},
            {"first", requests.empty() ? json(nullptr) : json(round_nd(requests.front().t_start, 3))},
            {"rollup_days", (int64_t) rdays.size()},
            {"rollup_first", rfirst > 0.0 ? json(round_nd(rfirst, 3)) : json(nullptr)},
            {"bytes", disk_enabled ? json(disk_bytes) : json(nullptr)},
            {"mode", disk_enabled ? "disk" : "memory"},
        };

        json runtime_info = {
            {"model", runtime.model_name.empty() ? json(nullptr) : json(clean_model_display_name(runtime.model_name))},
            {"n_ctx", runtime.n_ctx > 0 ? json(runtime.n_ctx) : json(nullptr)},
            {"n_parallel", runtime.n_parallel},
            {"drafter", runtime.drafter.empty() ? json("None") : json(runtime.drafter)},
            {"topology", runtime.topology.empty() ? json("Standard") : json(runtime.topology)},
            {"vision", runtime.has_vision ? "Enabled" : "Disabled"},
            {"cache_ram_mib", runtime.cache_ram_mib},
            {"data_dir", disk_enabled ? json(data_dir.string()) : json("In-memory only")},
            {"settings_file", disk_enabled ? json(settings_file.string()) : json("In-memory only")},
            {"pid", pid},
            {"build", runtime.build_info.empty() ? json(nullptr) : json(runtime.build_info)},
        };

        return {
            {"groups", MonitorSettings::describe_groups()},
            {"fields", cfg.describe_fields()},
            {"pending_restart", json::array()},
            {"info", runtime_info},
            {"file", disk_enabled ? json(settings_file.string()) : json(nullptr)},
            {"store", store_info},
            {"seen_clients", seen_arr},
        };
    }
};

// ---- Public API ----------------------------------------------------------------------------

valinor_monitor::valinor_monitor() : impl(std::make_unique<Impl>()) {}

valinor_monitor::~valinor_monitor() {
    stop();
}

void valinor_monitor::init(const common_params & params) {
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        impl->hist_p.assign((size_t) impl->window_s, 0.0);
        impl->hist_d.assign((size_t) impl->window_s, 0.0);

        // Configure data directory
        std::string dir = params.monitor_data_dir;
        if (dir.empty()) {
            const char * env_dir = std::getenv("VALINOR_MONITOR_DATA_DIR");
            if (env_dir && env_dir[0]) dir = env_dir;
        }
        std::string low_dir = to_lower_ascii(trim_str(dir));
        if (low_dir == "none" || low_dir == "off" || low_dir == "memory") {
            impl->disk_enabled = false;
        } else {
            impl->data_dir = dir.empty() ? fs::path(default_data_dir()) : fs::path(dir);
            impl->requests_file = impl->data_dir / "requests.jsonl";
            impl->rollups_file  = impl->data_dir / "rollups.json";
            impl->energy_file   = impl->data_dir / "energy.json";
            impl->settings_file = impl->data_dir / "settings.json";
            impl->disk_enabled  = true;
        }

        if (params.monitor_hw_set) {
            impl->cfg.hardware = params.monitor_hw;
            impl->cfg.locked.insert("hardware");
        }

        impl->runtime.model_path = params.model.path;
        if (!params.model.path.empty()) {
            impl->runtime.model_name = fs::path(params.model.path).filename().string();
        }
        impl->load_persisted();
        impl->hw.init(impl->runtime.model_path, impl->cfg.disk_path, {});
    }

    impl->stopping.store(false);
    impl->th_tick = std::thread([this] { impl->run_ticker(); });
    impl->th_hw   = std::thread([this] { impl->run_hardware(); });
    impl->th_dns  = std::thread([this] { impl->run_dns(); });
}

void valinor_monitor::stop() {
    if (!impl) return;
    bool expected = false;
    if (!impl->stopping.compare_exchange_strong(expected, true)) {
        return;
    }
    impl->cv_stop.notify_all();
    impl->dns_cv.notify_all();
    if (impl->th_tick.joinable()) impl->th_tick.join();
    if (impl->th_hw.joinable())   impl->th_hw.join();
    if (impl->th_dns.joinable())  impl->th_dns.join();
}

void valinor_monitor::set_loading(const std::string & model_name, const std::string & model_path) {
    std::lock_guard<std::mutex> lk(impl->mtx);
    impl->server_status      = "loading";
    impl->server_since       = now_unix_s();
    impl->runtime.model_name = model_name;
    impl->runtime.model_path = model_path;
}

void valinor_monitor::set_ready(const server_monitor_runtime_info & info) {
    std::lock_guard<std::mutex> lk(impl->mtx);
    impl->server_status = "up";
    impl->server_since  = now_unix_s();
    impl->runtime       = info;
    impl->hw.update_disk_target(info.model_path, impl->cfg.disk_path);
    impl->hw.update_gpu_names(info.gpu_names);
}

void valinor_monitor::set_router_mode(const std::string & build_info) {
    std::lock_guard<std::mutex> lk(impl->mtx);
    impl->server_status      = "up";
    impl->server_since       = now_unix_s();
    impl->runtime.model_name = "Router mode";
    impl->runtime.topology   = "Multi-model router";
    impl->runtime.build_info = build_info;
}

server_monitor_client_info valinor_monitor::resolve_client(const server_http_req & req) const {
    server_monitor_client_info out;
    std::string peer = normalize_ip(req.remote_addr);
    out.client = peer;

    bool is_proxy = false;
    bool resolve_dns = false;
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        resolve_dns = impl->cfg.resolve_dns;
        for (const auto & p : impl->cfg.proxies) {
            if (p == peer) {
                is_proxy = true;
                break;
            }
        }
    }

    if (is_proxy) {
        std::string fwd = header_ci(req.headers, "cf-connecting-ip");
        if (fwd.empty()) {
            std::string xff = header_ci(req.headers, "x-forwarded-for");
            if (!xff.empty()) {
                auto comma = xff.find(',');
                fwd = trim_str(comma != std::string::npos ? xff.substr(0, comma) : xff);
            }
        }
        if (fwd.empty()) {
            fwd = header_ci(req.headers, "x-real-ip");
        }
        fwd = normalize_ip(fwd);
        if (is_valid_ip(fwd)) {
            out.client  = fwd;
            out.via     = peer;
            out.site    = header_ci(req.headers, "x-forwarded-host");
            if (out.site.empty()) out.site = header_ci(req.headers, "host");
            out.country = header_ci(req.headers, "cf-ipcountry");
        }
    }

    if (resolve_dns && !out.client.empty()) {
        impl->enqueue_dns(out.client);
    }
    return out;
}

void valinor_monitor::on_slot_start(const server_monitor_slot_start & ev) {
    double now = now_unix_s();
    std::lock_guard<std::mutex> lk(impl->mtx);
    ActiveSlotState s;
    s.slot_id          = ev.slot_id;
    s.task_id          = ev.task_id;
    s.t_start          = now;
    s.t_boundary       = now;
    s.prompt_total     = ev.prompt_total;
    s.cached           = ev.cached_tokens;
    s.new_total        = std::max<int32_t>(0, ev.prompt_total - ev.cached_tokens);
    s.vision_images    = ev.vision_images;
    s.moe_hits_start   = ev.moe_hits;
    s.moe_probes_start = ev.moe_probes;
    s.client           = ev.client;
    impl->active_slots[ev.slot_id] = std::move(s);
}

void valinor_monitor::on_slot_progress(const server_monitor_slot_progress & ev) {
    double now = now_unix_s();
    std::lock_guard<std::mutex> lk(impl->mtx);
    auto it = impl->active_slots.find(ev.slot_id);
    if (it == impl->active_slots.end() || it->second.task_id != ev.task_id) {
        ActiveSlotState s;
        s.slot_id      = ev.slot_id;
        s.task_id      = ev.task_id;
        s.t_start      = now;
        s.t_boundary   = now;
        s.prompt_total = ev.prompt_total;
        s.cached       = ev.cached_tokens;
        s.new_total    = std::max<int32_t>(0, ev.prompt_total - ev.cached_tokens);
        s.vision_images = ev.vision_images;
        it = impl->active_slots.emplace(ev.slot_id, std::move(s)).first;
    }
    auto & s = it->second;
    if (ev.vision_images > 0) s.vision_images = ev.vision_images;
    if (ev.prompt_total > 0) s.prompt_total = ev.prompt_total;
    s.cached = ev.cached_tokens;
    if (s.prompt_total > 0) {
        s.new_total = std::max<int32_t>(0, s.prompt_total - s.cached);
    }
    if (ev.prompt_processed != s.new_done) {
        s.new_done   = ev.prompt_processed;
        s.t_boundary = now;
    }
    if (ev.chunk_end > 0) {
        s.chunk_end = ev.chunk_end;
        int32_t inflight = ev.chunk_end - s.new_done;
        if (!ev.is_decode && inflight > 0) {
            s.chunk_size = std::max(s.chunk_size, inflight);
            if (s.new_total > 0 && s.chunk_size > 0) {
                s.chunks_total = (s.new_total + s.chunk_size - 1) / s.chunk_size;
            }
        }
    }
    if (ev.chunk_completed && ev.chunk_rate_tps > 0.0) {
        s.chunks_done++;
        s.chunk_rate = ev.chunk_rate_tps;
        if (s.chunks_total < s.chunks_done) s.chunks_total = s.chunks_done;
    }
    if (ev.is_decode && ev.n_decoded > 0) {
        if (!s.is_decode && s.ttft_s < 0.0) {
            s.ttft_s = now - s.t_start;
        }
        s.is_decode = true;
        s.decoded   = ev.n_decoded;
        s.decode_win.emplace_back(now, ev.n_decoded);
        while (!s.decode_win.empty() && now - s.decode_win.front().first > DECODE_WINDOW_S) {
            s.decode_win.pop_front();
        }
    } else {
        s.is_decode = false;
    }
    if (ev.kv_used > 0) {
        impl->kv_used = ev.kv_used;
    }
}

void valinor_monitor::on_slot_finish(const server_monitor_slot_finish & ev) {
    double now = now_unix_s();
    RequestRow r;
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        r.pid  = impl->pid;
        r.task = ev.task_id;
        r.t_end = now;
        r.model = impl->runtime.model_name;

        auto it = impl->active_slots.find(ev.slot_id);
        if (it != impl->active_slots.end() && it->second.task_id == ev.task_id) {
            const auto & s = it->second;
            r.t_start = s.t_start;
            r.client  = s.client.client;
            r.via     = s.client.via;
            r.site    = s.client.site;
            r.country = s.client.country;
            r.vision_images = ev.vision_images > 0 ? ev.vision_images : s.vision_images;
            if (ev.moe_probes_now >= s.moe_probes_start && ev.moe_hits_now >= s.moe_hits_start) {
                r.expert_hits   = (int64_t) (ev.moe_hits_now - s.moe_hits_start);
                r.expert_probes = (int64_t) (ev.moe_probes_now - s.moe_probes_start);
            }
            impl->active_slots.erase(it);
        } else {
            r.t_start = now - (ev.prompt_ms + ev.gen_ms) / 1000.0;
            r.vision_images = ev.vision_images;
            if (it != impl->active_slots.end()) {
                impl->active_slots.erase(it);
            }
        }

        r.prompt_total      = ev.prompt_total > 0 ? ev.prompt_total : (ev.reused + ev.prompt_n);
        r.reused            = ev.reused;
        r.prompt_n          = ev.prompt_n;
        r.prompt_ms         = ev.prompt_ms;
        r.has_prompt_timing = ev.has_prompt_timing;
        r.gen_n             = ev.gen_n;
        r.gen_ms            = ev.gen_ms;
        r.has_gen_timing    = ev.has_gen_timing;
        r.draft_generated   = ev.draft_generated;
        r.draft_accepted    = ev.draft_accepted;
        r.n_tokens          = ev.n_tokens;
        r.truncated         = ev.truncated;
        r.cancelled         = ev.cancelled || (!ev.has_prompt_timing && !ev.has_gen_timing);

        if (r.has_prompt_timing && r.prompt_n >= BIG_PROMPT_TOKENS && r.prompt_ms > 0.0) {
            impl->last_prefill_tps = (double) r.prompt_n / r.prompt_ms * 1000.0;
        }
        if (r.n_tokens > 0) {
            impl->kv_used = (int32_t) r.n_tokens;
        }

        impl->last_row     = r;
        impl->has_last_row = true;
        impl->requests.push_back(r);
        if ((int) impl->requests.size() > MAX_REQUEST_ROWS) {
            impl->requests.erase(impl->requests.begin(), impl->requests.begin() + 1000);
        }
        impl->append_request_disk(r);
    }
    impl->invalidate_stats_cache();
}

void valinor_monitor::update_metrics(
        const server_metrics & metrics,
        const llama_memory_report & report,
        const server_prompt_cache_stats & pcache_stats) {
    json devices = json::object();
    for (const auto & row : report.rows) {
        if (std::strcmp(row.tier, "gpu") == 0) {
            devices[row.device][row.kind] = row.bytes;
        }
    }
    for (const auto & cap : report.capacity) {
        if (std::strcmp(monitor_device_tier(cap.device), "host") == 0) {
            continue;
        }
        devices[cap.device]["device_total"] = cap.total;
        devices[cap.device]["device_free"]  = cap.free;
    }

    json moe = json::object();
    uint64_t arena_alloc_bytes = 0;
    uint64_t arena_used_bytes  = 0;
    for (int i = 0; i < report.moe.n_devices; ++i) {
        const auto & ds = report.moe.devices[i];
        std::string dev = monitor_device_name(ds.logical);
        double hit_ratio = (ds.hits + ds.misses) > 0
            ? (double) ds.hits / (double) (ds.hits + ds.misses)
            : 0.0;
        json wait_ms = ds.wait.n > 0
            ? json(round_nd(((double) ds.wait.sum_us / (double) ds.wait.n) / 1000.0, 2))
            : json(nullptr);
        if (!ds.host_shared) {
            arena_alloc_bytes += ds.arena_bytes;
            arena_used_bytes  += ds.arena_used_bytes;
        }
        moe[dev] = {
            {"hit_ratio", hit_ratio},
            {"pool_used", ds.pool_used_slots},
            {"pool_total", ds.pool_slots},
            {"fills", ds.fills},
            {"evictions", ds.evictions},
            {"miss_wait_avg_ms", wait_ms},
            {"arena_bytes", ds.arena_bytes},
            {"arena_used_bytes", ds.arena_used_bytes},
        };
    }

    const double n_prompt_all = (double) metrics.n_prompt_cached + (double) metrics.prompt.count;
    json pcache = {
        {"parked", pcache_stats.enabled ? json(pcache_stats.parked) : json(nullptr)},
        {"tokens", pcache_stats.enabled ? json(pcache_stats.tokens) : json(nullptr)},
        {"bytes", pcache_stats.enabled ? json(pcache_stats.bytes) : json(nullptr)},
        {"hit_ratio", n_prompt_all > 0.0 ? json((double) metrics.n_prompt_cached / n_prompt_all) : json(nullptr)},
        {"evictions", pcache_stats.enabled ? json(pcache_stats.evictions) : json(nullptr)},
    };

    const uint64_t drafted  = metrics.n_draft_tokens;
    const uint64_t accepted = metrics.n_draft_accepted;
    json spec = {
        {"drafted", drafted},
        {"accepted", accepted},
        {"acceptance", drafted > 0 ? json(round_nd((double) accepted / (double) drafted, 4)) : json(nullptr)},
    };

    json out = {
        {"moe", moe},
        {"arena", {
            {"allocated_bytes", arena_alloc_bytes},
            {"used_bytes", arena_used_bytes},
            {"has_moe", report.has_moe},
        }},
        {"memory", devices},
        {"host_available_bytes", report.host_available > 0 ? json(report.host_available) : json(nullptr)},
        {"prompt_cache", pcache},
        {"spec", spec},
        {"totals", {
            {"prompt_tokens", metrics.prompt.count},
            {"cached_tokens", metrics.n_prompt_cached},
            {"generated_tokens", metrics.predict.count},
        }},
    };

    std::lock_guard<std::mutex> lk(impl->mtx);
    impl->metrics_json = std::move(out);
}

bool valinor_monitor::has_active_watchers() const {
    if (impl->sse_clients.load(std::memory_order_relaxed) > 0) {
        return true;
    }
    auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    return (now_ms - impl->last_watch_ms.load(std::memory_order_relaxed)) < 15000;
}

json valinor_monitor::get_snapshot(bool include_history) const {
    impl->mark_watched();
    std::lock_guard<std::mutex> lk(impl->mtx);
    return impl->build_snapshot_locked(now_unix_s(), include_history);
}

json valinor_monitor::get_requests(int limit, double before) const {
    impl->mark_watched();
    limit = std::clamp(limit, 1, 5000);
    std::lock_guard<std::mutex> lk(impl->mtx);
    json out = json::array();
    for (auto it = impl->requests.rbegin(); it != impl->requests.rend() && (int) out.size() < limit; ++it) {
        if (before > 0.0 && it->t_end >= before) continue;
        out.push_back(it->to_api_json(impl->lookup_client_name_locked(it->client)));
    }
    return out;
}

json valinor_monitor::get_summary() const {
    impl->mark_watched();
    std::lock_guard<std::mutex> lk(impl->mtx);
    return {
        {"since_restart", impl->compute_summary_locked(impl->pid)},
        {"all", impl->compute_summary_locked(-1)},
    };
}

json valinor_monitor::get_stats(const std::string & range) const {
    impl->mark_watched();
    double now = now_unix_s();
    {
        std::lock_guard<std::mutex> clk(impl->stats_mtx);
        auto it = impl->stats_cache.find(range);
        if (it != impl->stats_cache.end() && (now - it->second.first) < STATS_CACHE_TTL_S) {
            return it->second.second;
        }
    }
    json computed;
    {
        std::lock_guard<std::mutex> lk(impl->mtx);
        computed = impl->compute_stats_locked(range, now);
    }
    {
        std::lock_guard<std::mutex> clk(impl->stats_mtx);
        impl->stats_cache[range] = {now, computed};
    }
    return computed;
}

json valinor_monitor::get_settings() const {
    impl->mark_watched();
    std::lock_guard<std::mutex> lk(impl->mtx);
    return impl->build_settings_payload_locked();
}

json valinor_monitor::update_settings(const json & changes, std::string & err_out) {
    if (!changes.is_object()) {
        err_out = "expected a JSON object";
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(impl->mtx);
    MonitorSettings next = impl->cfg;
    json changed = json::array();

    static const std::set<std::string> valid_keys = {
        "stream_busy_s", "stream_idle_s", "hardware_s", "live_window_min",
        "log_rows", "retention_days", "hardware", "disk_path",
        "resolve_dns", "client_names", "proxies"
    };

    for (auto it = changes.begin(); it != changes.end(); ++it) {
        const std::string & k = it.key();
        const json & v = it.value();
        if (!valid_keys.count(k)) {
            err_out = "unknown setting: " + k;
            return nullptr;
        }
        if (next.locked.count(k)) {
            err_out = k + " is set on the command line";
            return nullptr;
        }

        if (k == "stream_busy_s" || k == "stream_idle_s" || k == "hardware_s") {
            double def = k == "stream_busy_s" ? 0.25 : 1.0;
            double lo  = k == "stream_busy_s" ? 0.1  : (k == "stream_idle_s" ? 0.25 : 0.5);
            double hi  = k == "stream_busy_s" ? 5.0  : (k == "stream_idle_s" ? 10.0 : 60.0);
            double x   = def;
            if (!v.is_null()) {
                if (!v.is_number() || v.is_boolean()) { err_out = k + ": invalid number"; return nullptr; }
                x = v.get<double>();
                if (!std::isfinite(x) || x < lo || x > hi) { err_out = k + ": out of range"; return nullptr; }
            }
            double & ref = (k == "stream_busy_s") ? next.stream_busy_s
                         : (k == "stream_idle_s") ? next.stream_idle_s : next.hardware_s;
            if (ref != x) { ref = x; changed.push_back(k); }
        } else if (k == "live_window_min" || k == "log_rows" || k == "retention_days") {
            int def = k == "live_window_min" ? 10 : (k == "log_rows" ? 12 : 90);
            int lo  = k == "live_window_min" ? 1  : (k == "log_rows" ? 5  : 0);
            int hi  = k == "live_window_min" ? 60 : (k == "log_rows" ? 25 : 3650);
            int x   = def;
            if (!v.is_null()) {
                if (!v.is_number_integer() || v.is_boolean()) { err_out = k + ": invalid integer"; return nullptr; }
                x = v.get<int>();
                if (x < lo || x > hi) { err_out = k + ": out of range"; return nullptr; }
            }
            int & ref = (k == "live_window_min") ? next.live_window_min
                      : (k == "log_rows") ? next.log_rows : next.retention_days;
            if (ref != x) { ref = x; changed.push_back(k); }
        } else if (k == "hardware" || k == "resolve_dns") {
            bool x = true;
            if (!v.is_null()) {
                if (!v.is_boolean()) { err_out = k + ": invalid boolean"; return nullptr; }
                x = v.get<bool>();
            }
            bool & ref = (k == "hardware") ? next.hardware : next.resolve_dns;
            if (ref != x) { ref = x; changed.push_back(k); }
        } else if (k == "disk_path") {
            std::string x;
            if (!v.is_null()) {
                if (!v.is_string()) { err_out = "disk_path: invalid string"; return nullptr; }
                x = trim_str(v.get<std::string>());
                if (x.size() > 255) { err_out = "disk_path: too long"; return nullptr; }
            }
            if (next.disk_path != x) { next.disk_path = x; changed.push_back(k); }
        } else if (k == "client_names") {
            std::map<std::string, std::string> nm;
            if (!v.is_null()) {
                if (!v.is_object() || v.size() > 200) { err_out = "client_names: invalid map"; return nullptr; }
                for (auto cit = v.begin(); cit != v.end(); ++cit) {
                    if (!cit.value().is_string()) { err_out = "client_names: name must be string"; return nullptr; }
                    std::string ip = normalize_ip(cit.key());
                    std::string name = trim_str(cit.value().get<std::string>());
                    if (!is_valid_ip(ip) || name.empty() || name.size() > 40) {
                        err_out = "client_names: invalid entry for " + cit.key();
                        return nullptr;
                    }
                    nm[ip] = name;
                }
            }
            if (next.client_names != nm) { next.client_names = std::move(nm); changed.push_back(k); }
        } else if (k == "proxies") {
            std::set<std::string> ps;
            if (!v.is_null()) {
                if (!v.is_array() || v.size() > 20) { err_out = "proxies: expected array of up to 20 IPs"; return nullptr; }
                for (const auto & item : v) {
                    if (!item.is_string()) { err_out = "proxies: expected string IP"; return nullptr; }
                    std::string ip = normalize_ip(item.get<std::string>());
                    if (!is_valid_ip(ip)) { err_out = "proxies: invalid IP address " + item.get<std::string>(); return nullptr; }
                    ps.insert(ip);
                }
            }
            std::vector<std::string> vec(ps.begin(), ps.end());
            if (next.proxies != vec) { next.proxies = std::move(vec); changed.push_back(k); }
        }
    }

    bool window_changed    = next.live_window_min != impl->cfg.live_window_min;
    bool retention_changed = next.retention_days != impl->cfg.retention_days;
    impl->cfg = std::move(next);
    impl->save_settings_disk_locked();

    if (window_changed) {
        impl->resize_window_locked(impl->cfg.live_window_min * 60);
    }
    if (retention_changed) {
        impl->prune_locked(now_unix_s());
    }
    impl->invalidate_stats_cache();

    json payload = impl->build_settings_payload_locked();
    payload["changed"] = changed;
    return payload;
}

void valinor_monitor::register_routes(server_http_context & ctx_http) {
    auto json_res = [](int status, const json & body) {
        auto res = std::make_unique<server_http_res>();
        res->status = status;
        res->content_type = "application/json; charset=utf-8";
        res->headers["Cache-Control"] = "no-store";
        res->data = safe_json_to_str(body);
        return res;
    };

    ctx_http.get("/api/snapshot", [this, json_res](const server_http_req & req) {
        bool hist = req.params.count("history") > 0;
        return json_res(200, get_snapshot(hist));
    });

    ctx_http.get("/api/requests", [this, json_res](const server_http_req & req) {
        int limit = 50;
        double before = -1.0;
        if (req.params.count("limit")) {
            try { limit = std::stoi(req.get_param("limit")); } catch (...) {}
        }
        if (req.params.count("before")) {
            try { before = std::stod(req.get_param("before")); } catch (...) {}
        }
        return json_res(200, get_requests(limit, before));
    });

    ctx_http.get("/api/summary", [this, json_res](const server_http_req &) {
        return json_res(200, get_summary());
    });

    ctx_http.get("/api/stats", [this, json_res](const server_http_req & req) {
        std::string rng = req.get_param("range", "7d");
        return json_res(200, get_stats(rng));
    });

    ctx_http.get("/api/settings", [this, json_res](const server_http_req &) {
        return json_res(200, get_settings());
    });

    ctx_http.post("/api/settings", [this, json_res](const server_http_req & req) {
        // Basic same-origin check when Origin header is present
        std::string origin = header_ci(req.headers, "origin");
        std::string host   = header_ci(req.headers, "host");
        if (!origin.empty() && !host.empty()) {
            auto scheme_end = origin.find("://");
            std::string orig_host = scheme_end != std::string::npos ? origin.substr(scheme_end + 3) : origin;
            auto slash = orig_host.find('/');
            if (slash != std::string::npos) orig_host = orig_host.substr(0, slash);
            if (orig_host != host) {
                return json_res(403, {{"error", "cross-origin request refused"}});
            }
        }
        if (req.body.size() > 65536) {
            return json_res(413, {{"error", "payload too large"}});
        }
        json body;
        try {
            body = json::parse(req.body.empty() ? "{}" : req.body);
        } catch (const std::exception & e) {
            return json_res(400, {{"error", std::string("invalid JSON: ") + e.what()}});
        }
        std::string err;
        json out = update_settings(body, err);
        if (!err.empty()) {
            return json_res(400, {{"error", err}});
        }
        return json_res(200, out);
    });

    ctx_http.get("/api/health", [this, json_res](const server_http_req &) {
        std::lock_guard<std::mutex> lk(impl->mtx);
        return json_res(200, {
            {"status", "ok"},
            {"server", impl->server_status},
            {"disk_persistence", impl->disk_enabled},
        });
    });

    // SSE stream: sends initial snapshot with history, then periodic snapshots
    ctx_http.get("/api/stream", [this](const server_http_req & req) -> server_http_res_ptr {
        struct sse_res : server_http_res {
            valinor_monitor::Impl * m = nullptr;
            bool   sent_init   = false;
            int    last_window = 0;

            void on_complete() override {
                if (m) {
                    m->sse_clients.fetch_sub(1, std::memory_order_relaxed);
                    m = nullptr;
                }
            }
            ~sse_res() override {
                on_complete();
            }
        };

        auto res = std::make_unique<sse_res>();
        res->m = impl.get();
        impl->sse_clients.fetch_add(1, std::memory_order_relaxed);
        res->status = 200;
        res->content_type = "text/event-stream; charset=utf-8";
        res->headers["Cache-Control"] = "no-store";
        res->headers["Connection"]    = "keep-alive";

        sse_res * raw = res.get();
        res->next = [this, raw, should_stop = req.should_stop](std::string & out) -> bool {
            if (impl->stopping.load() || should_stop()) {
                return false;
            }
            impl->mark_watched();
            if (!raw->sent_init) {
                raw->sent_init = true;
                json snap;
                {
                    std::lock_guard<std::mutex> lk(impl->mtx);
                    raw->last_window = impl->window_s;
                    snap = impl->build_snapshot_locked(now_unix_s(), true);
                }
                out = "event: init\ndata: " + safe_json_to_str(snap) + "\n\n";
                return true;
            }

            double wait_s = 1.0;
            {
                std::lock_guard<std::mutex> lk(impl->mtx);
                bool busy = !impl->active_slots.empty();
                wait_s = busy ? impl->cfg.stream_busy_s : impl->cfg.stream_idle_s;
            }
            const int total_ms = std::max(100, (int) (wait_s * 1000.0));
            for (int slept = 0; slept < total_ms; slept += 50) {
                if (impl->stopping.load() || should_stop()) {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(std::min(50, total_ms - slept)));
            }
            if (impl->stopping.load() || should_stop()) {
                return false;
            }

            json snap;
            bool need_hist = false;
            {
                std::lock_guard<std::mutex> lk(impl->mtx);
                need_hist = (impl->window_s != raw->last_window);
                raw->last_window = impl->window_s;
                snap = impl->build_snapshot_locked(now_unix_s(), need_hist);
            }
            out = std::string("event: ") + (need_hist ? "init" : "snapshot") +
                  "\ndata: " + safe_json_to_str(snap) + "\n\n";
            return true;
        };
        return res;
    });
}
