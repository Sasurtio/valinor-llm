#include "launcher-core.h"
#include "http-client.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#include <shlobj.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

static constexpr size_t MAX_LOG_LINES    = 2000;
static constexpr size_t MAX_HIST_SAMPLES = 90;

static std::string to_lower_copy(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static std::string trim_copy(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

static std::string current_hhmmss() {
    std::time_t now = std::time(nullptr);
    std::tm tm_val = {};
#if defined(_WIN32)
    localtime_s(&tm_val, &now);
#else
    localtime_r(&now, &tm_val);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_val.tm_hour, tm_val.tm_min, tm_val.tm_sec);
    return buf;
}

static std::string current_datetime_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm_val = {};
#if defined(_WIN32)
    localtime_s(&tm_val, &now);
#else
    localtime_r(&now, &tm_val);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d",
        tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday, tm_val.tm_hour, tm_val.tm_min);
    return buf;
}

static void fill_secure_random(unsigned char * buf, size_t len) {
    bool ok = false;
#if defined(_WIN32)
    ok = (BCryptGenRandom(nullptr, buf, (ULONG) len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0);
#else
    std::ifstream urand("/dev/urandom", std::ios::binary);
    if (urand) {
        urand.read(reinterpret_cast<char *>(buf), (std::streamsize) len);
        ok = (urand.gcount() == (std::streamsize) len);
    }
#endif
    if (!ok) {
        std::random_device rd;
        for (size_t i = 0; i < len; ++i) {
            buf[i] = (unsigned char) (rd() & 0xFF);
        }
    }
}

static std::string generate_random_api_key() {
    static constexpr char kAlpha[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    static constexpr size_t kAlphaLen = sizeof(kAlpha) - 1; // 62
    static constexpr size_t kKeyChars = 36;

    std::string out = "val_";
    out.reserve(4 + kKeyChars);
    unsigned char buf[64];
    while (out.size() < 4 + kKeyChars) {
        fill_secure_random(buf, sizeof(buf));
        for (size_t i = 0; i < sizeof(buf) && out.size() < 4 + kKeyChars; ++i) {
            if (buf[i] < 248) { // 62 * 4 = 248 (unbiased)
                out.push_back(kAlpha[buf[i] % kAlphaLen]);
            }
        }
    }
    return out;
}

static std::string generate_api_key_id() {
    static constexpr char kHex[] = "0123456789abcdef";
    unsigned char raw[8];
    fill_secure_random(raw, sizeof(raw));
    std::string out = "k_";
    out.reserve(18);
    for (unsigned char b : raw) {
        out.push_back(kHex[(b >> 4) & 0xF]);
        out.push_back(kHex[b & 0xF]);
    }
    return out;
}

static std::string mask_api_key(const std::string & key) {
    if (key.size() >= 12) {
        return key.substr(0, 4) + "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2" + key.substr(key.size() - 4);
    }
    if (key.size() >= 6) {
        return "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2" + key.substr(key.size() - 2);
    }
    return "\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2";
}

static bool write_file_atomic_private(const fs::path & dst, const std::string & content) {
    std::error_code ec;
    if (!dst.parent_path().empty()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    fs::path tmp = dst;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs.write(content.data(), (std::streamsize) content.size());
        ofs.flush();
        if (!ofs.good()) return false;
    }
#if defined(_WIN32)
    if (!MoveFileExW(tmp.wstring().c_str(), dst.wstring().c_str(), MOVEFILE_REPLACE_EXISTING)) {
        fs::remove(tmp, ec);
        return false;
    }
#else
    ::chmod(tmp.c_str(), 0600);
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    ::chmod(dst.c_str(), 0600);
#endif
    return true;
}

static bool validate_api_key_fields(
    const std::string & raw_name,
    const std::string & raw_key,
    const std::vector<ApiKeyEntry> & existing,
    const std::string & ignore_id,
    std::string & err_out) {
    const std::string name = trim_copy(raw_name);
    const std::string key  = trim_copy(raw_key);
    if (name.empty()) {
        err_out = "Please enter a friendly name (e.g., \"Alice - Laptop\" or \"Home Assistant\").";
        return false;
    }
    if (name.size() > 120) {
        err_out = "Friendly name must be 120 characters or fewer.";
        return false;
    }
    if (name.find('\r') != std::string::npos || name.find('\n') != std::string::npos) {
        err_out = "Friendly name cannot contain line breaks.";
        return false;
    }
    if (key.empty()) {
        err_out = "API key cannot be empty.";
        return false;
    }
    if (key.find('\r') != std::string::npos || key.find('\n') != std::string::npos) {
        err_out = "API key cannot contain line breaks.";
        return false;
    }
    if (key[0] == '#') {
        err_out = "API key cannot start with '#' (reserved for comments in --api-key-file).";
        return false;
    }
    for (const auto & e : existing) {
        if (!ignore_id.empty() && e.id == ignore_id) continue;
        if (e.key == key) {
            err_out = "That API key already exists (assigned to \"" + e.name + "\").";
            return false;
        }
    }
    return true;
}

static void load_api_keys_from_file(const fs::path & json_path, bool & require_auth, std::vector<ApiKeyEntry> & keys) {
    require_auth = false;
    keys.clear();
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) return;
    try {
        json root = json::parse(ifs);
        if (!root.is_object()) return;
        require_auth = root.value("require_auth", false);
        if (root.contains("keys") && root["keys"].is_array()) {
            for (const auto & item : root["keys"]) {
                if (!item.is_object()) continue;
                ApiKeyEntry e;
                e.id         = trim_copy(item.value("id", ""));
                e.name       = trim_copy(item.value("name", ""));
                e.key        = trim_copy(item.value("key", ""));
                e.enabled    = item.value("enabled", true);
                e.created_at = trim_copy(item.value("created_at", ""));
                if (e.key.empty() || e.key[0] == '#') continue;
                if (e.id.empty()) e.id = generate_api_key_id();
                if (e.name.empty()) e.name = "Key " + std::to_string(keys.size() + 1);
                keys.push_back(std::move(e));
            }
        }
    } catch (...) {
    }
}

static bool save_api_keys_to_file(const fs::path & json_path, bool require_auth, const std::vector<ApiKeyEntry> & keys) {
    json arr = json::array();
    for (const auto & e : keys) {
        arr.push_back({
            { "id",         e.id },
            { "name",       e.name },
            { "key",        e.key },
            { "enabled",    e.enabled },
            { "created_at", e.created_at },
        });
    }
    json root = {
        { "schema",       1 },
        { "require_auth", require_auth },
        { "keys",         arr },
    };
    return write_file_atomic_private(json_path, root.dump(2) + "\n");
}

static bool sync_active_api_key_file_to_path(const fs::path & active_path, bool require_auth, const std::vector<ApiKeyEntry> & keys) {
    size_t active_cnt = 0;
    for (const auto & e : keys) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++active_cnt;
    }
    std::ostringstream oss;
    if (!require_auth || active_cnt == 0) {
        oss << "# Valinor Managed API Keys (open access - authentication disabled)\n";
        return write_file_atomic_private(active_path, oss.str());
    }
    oss << "# Valinor Managed API Keys (auto-generated by valinor-launcher)\n";
    for (const auto & e : keys) {
        if (!e.enabled || e.key.empty() || e.key[0] == '#') continue;
        std::string safe_name = e.name;
        for (char & ch : safe_name) {
            if (ch == '\r' || ch == '\n') ch = ' ';
        }
        oss << "# " << safe_name << "\n";
        oss << e.key << "\n";
    }
    return write_file_atomic_private(active_path, oss.str());
}

static fs::path get_api_keys_json_path() {
    return fs::u8path(valinor_get_config_dir()) / "api-keys.json";
}

static fs::path get_active_api_key_file_path() {
    return fs::u8path(valinor_get_config_dir()) / "api-keys.active.txt";
}

static std::string quote_cli_arg(const std::string & arg) {
    if (arg.empty()) return "\"\"";
    if (arg.find_first_of(" \t\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (char c : arg) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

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
    if (!cur.empty()) out.push_back(cur);
}

static std::string sanitize_profile_filename(const std::string & name) {
    std::string t = trim_copy(name);
    std::string out;
    out.reserve(t.size());
    for (unsigned char ch : t) {
        if (ch < 32 || ch == '<' || ch == '>' || ch == ':' || ch == '"' ||
            ch == '/' || ch == '\\' || ch == '|' || ch == '?' || ch == '*') {
            out.push_back('_');
        } else {
            out.push_back((char) ch);
        }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
    return out.empty() ? "profile" : out;
}

static void apply_vram_ram_baseline_defaults(LauncherConfig & cfg, uint64_t vram_total_mib, uint64_t vram_free_mib, uint64_t ram_avail_mib) {
    cfg.n_gpu_layers = 99;
    cfg.kv_preset    = "q8_0 / q4_0";
    if (vram_total_mib >= 22000 && vram_free_mib >= 16000) {
        cfg.n_ctx = 131072; cfg.n_batch = 8192; cfg.n_ubatch = 8192;
    } else if (vram_total_mib >= 15000 && vram_free_mib >= 10000) {
        cfg.n_ctx = 65536; cfg.n_batch = 8192; cfg.n_ubatch = 8192;
    } else if (vram_total_mib >= 10000 && vram_free_mib >= 7000) {
        cfg.n_ctx = 32768; cfg.n_batch = 4096; cfg.n_ubatch = 4096;
    } else {
        cfg.n_ctx = 16384; cfg.n_batch = 2048; cfg.n_ubatch = 2048;
    }

    if (ram_avail_mib >= 80000)      cfg.cache_ram = 16384;
    else if (ram_avail_mib >= 48000) cfg.cache_ram = 8192;
    else if (ram_avail_mib >= 24000) cfg.cache_ram = 4096;
    else if (ram_avail_mib >= 12000) cfg.cache_ram = 1024;
    else                             cfg.cache_ram = 0;
}

static std::string discover_default_draft_vocab(
    const valinor_plan & plan,
    const std::string & model_path,
    const std::string & draft_path) {
    if (!plan.spec_vocab_path.empty()) return plan.spec_vocab_path;
    if (draft_path.empty()) return "";
    const bool is_dflash = (plan.model.draft_kind == VALINOR_DRAFT_DFLASH2 ||
                            plan.model.draft_kind == VALINOR_DRAFT_DSPINE);
    if (!is_dflash) return "";

    const char * fname = nullptr;
    if (plan.model.arch == "nemochonk")     fname = "nemochonk-en65k.bin";
    else if (plan.model.arch == "qwen4exp") fname = "en-fr.bin";
    else return "";

    std::error_code ec;
    std::vector<fs::path> search_dirs;
    search_dirs.push_back(fs::u8path(draft_path).parent_path());
    if (!model_path.empty()) search_dirs.push_back(fs::u8path(model_path).parent_path());
    fs::path p = fs::u8path(valinor_get_exe_dir());
    for (int depth = 0; depth < 4 && !p.empty(); ++depth) {
        search_dirs.push_back(p / "data" / "draft-vocab");
        search_dirs.push_back(p / "draft-vocab");
        p = p.parent_path();
    }
    for (const auto & dir : search_dirs) {
        fs::path cand = dir / fname;
        if (fs::is_regular_file(cand, ec)) return cand.u8string();
    }
    return "";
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

static std::wstring read_reg_env_str(HKEY root, const wchar_t * subkey, const wchar_t * name) {
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD sz = sizeof(buf);
    DWORD type = 0;
    if (RegGetValueW(root, subkey, name, RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ, &type, buf, &sz) == ERROR_SUCCESS && buf[0]) {
        return buf;
    }
    return L"";
}

static std::vector<std::wstring> setup_win_rocm_paths(const std::string & custom_rocm_dir, bool include_auto) {
    std::vector<std::wstring> candidates;
    std::error_code ec;

    auto add_rocm_root = [&](const fs::path & root) {
        if (root.empty()) return;
        candidates.push_back((root / L"bin").wstring());
        candidates.push_back(root.wstring());
        const fs::path parent = root.parent_path();
        if (!parent.empty()) {
            candidates.push_back((parent / L"_rocm_sdk_core" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_devel" / L"bin").wstring());
            candidates.push_back((parent / L"_rocm_sdk_libraries" / L"bin").wstring());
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

    if (!custom_rocm_dir.empty()) {
        add_rocm_root(fs::u8path(custom_rocm_dir));
    }

    candidates.push_back(fs::u8path(valinor_get_exe_dir()).wstring());

    if (include_auto) {
        // Managed TheRock 10.2 auto-install location
        add_rocm_root(fs::u8path(valinor_get_data_dir()) / L"rocm-10.2");
        add_rocm_root(fs::u8path(valinor_get_data_dir()) / L"rocm");

        for (const wchar_t * env_name : { L"ROCM_PATH", L"HIP_PATH" }) {
            wchar_t buf[MAX_PATH * 2] = {};
            DWORD n = GetEnvironmentVariableW(env_name, buf, (DWORD) (sizeof(buf) / sizeof(buf[0])));
            if (n > 0 && n < MAX_PATH * 2) add_rocm_root(fs::path(buf));
            auto sys_v = read_reg_env_str(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", env_name);
            if (!sys_v.empty()) add_rocm_root(fs::path(sys_v));
            auto usr_v = read_reg_env_str(HKEY_CURRENT_USER, L"Environment", env_name);
            if (!usr_v.empty()) add_rocm_root(fs::path(usr_v));
        }

        fs::path amd_rocm(L"C:\\Program Files\\AMD\\ROCm");
        if (fs::is_directory(amd_rocm, ec)) {
            std::vector<fs::path> versions;
            for (const auto & e : fs::directory_iterator(amd_rocm, ec)) {
                if (e.is_directory(ec)) versions.push_back(e.path());
            }
            std::sort(versions.rbegin(), versions.rend());
            for (const auto & v : versions) add_rocm_root(v);
        }

#ifdef VALINOR_ROCM_HINT_ROOT
        if (VALINOR_ROCM_HINT_ROOT[0] != '\0') {
            add_rocm_root(fs::u8path(VALINOR_ROCM_HINT_ROOT));
        }
#endif
    }

    std::vector<std::wstring> added;
    for (const auto & c : candidates) {
        if (c.empty() || !fs::is_directory(c, ec)) continue;
        std::wstring norm = fs::weakly_canonical(c, ec).wstring();
        if (norm.empty()) norm = c;
        bool dup = false;
        for (const auto & a : added) {
            if (_wcsicmp(a.c_str(), norm.c_str()) == 0) { dup = true; break; }
        }
        if (!dup) added.push_back(norm);
    }

    if (!added.empty()) {
        std::wstring prefix;
        for (const auto & d : added) { prefix += d; prefix += L";"; }
        DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        std::wstring cur;
        if (need > 0) {
            cur.resize(need);
            DWORD got = GetEnvironmentVariableW(L"PATH", cur.data(), need);
            cur.resize(got);
        }
        std::wstring next = prefix + cur;
        SetEnvironmentVariableW(L"PATH", next.c_str());
    }
    return added;
}
#endif

} // namespace

// ============================================================================
// JSON Serialization for LauncherConfig
// ============================================================================
json launcher_config_to_json(const LauncherConfig & c) {
    return json {
        { "model_path",           c.model_path },
        { "draft_path",           c.draft_path },
        { "vocab_path",           c.vocab_path },
        { "mmproj_path",          c.mmproj_path },
        { "autopilot",            c.autopilot },
        { "ple_ram",              c.ple_ram },
        { "n_ctx",                c.n_ctx },
        { "cache_ram",            c.cache_ram },
        { "kv_preset",            c.kv_preset },
        { "topology",             c.topology },
        { "draft_nmax",           c.draft_nmax },
        { "host",                 c.host },
        { "port",                 c.port },
        { "reasoning",            c.reasoning },
        { "reasoning_effort",     c.reasoning_effort },
        { "reasoning_budget",     c.reasoning_budget },
        { "reasoning_preserve",   c.reasoning_preserve },
        { "n_batch",              c.n_batch },
        { "n_ubatch",             c.n_ubatch },
        { "n_gpu_layers",         c.n_gpu_layers },
        { "extra_args",           c.extra_args },
        { "flash_attn",           c.flash_attn },
        { "parallel",             c.parallel },
        { "threads",              c.threads },
        { "kv_host_sparse",       c.kv_host_sparse },
        { "ubatch_fit_nkv",       c.ubatch_fit_nkv },
        { "spec_prefill_evict",   c.spec_prefill_evict },
        { "spec_skip_taps",       c.spec_skip_taps },
        { "mmproj_lazy_gpu",      c.mmproj_lazy_gpu },
        { "moe_cache",            c.moe_cache },
        { "moe_tail_skip",        c.moe_tail_skip },
        { "cpu_moe",              c.cpu_moe },
        { "decode_deadline_ms",   c.decode_deadline_ms },
        { "mlock",                  c.mlock },
        { "no_mmap",                c.no_mmap },
        { "samp_temp",              c.samp_temp },
        { "samp_top_p",             c.samp_top_p },
        { "samp_top_k",             c.samp_top_k },
        { "samp_min_p",             c.samp_min_p },
        { "samp_repeat_penalty",    c.samp_repeat_penalty },
        { "samp_repeat_last_n",     c.samp_repeat_last_n },
        { "samp_presence_penalty",  c.samp_presence_penalty },
        { "samp_frequency_penalty", c.samp_frequency_penalty },
        { "samp_dry_multiplier",    c.samp_dry_multiplier },
        { "samp_xtc_probability",   c.samp_xtc_probability },
        { "samp_typical_p",         c.samp_typical_p },
        { "samp_seed",              c.samp_seed },
        { "env_disable_graphs",     c.env_disable_graphs },
        { "env_disable_fusion",   c.env_disable_fusion },
        { "env_dense_f16",        c.env_dense_f16 },
        { "env_wres_fuse",        c.env_wres_fuse },
        { "env_moe_shadow_patch", c.env_moe_shadow_patch },
    };
}

void launcher_config_apply_patch(LauncherConfig & c, const json & j) {
    if (!j.is_object()) return;
    auto gs = [&](const char * k, std::string & dst) { if (j.contains(k) && j[k].is_string()) dst = j[k].get<std::string>(); };
    auto gi = [&](const char * k, int & dst)         { if (j.contains(k) && j[k].is_number_integer()) dst = j[k].get<int>(); };
    auto gb = [&](const char * k, bool & dst)        { if (j.contains(k) && j[k].is_boolean()) dst = j[k].get<bool>(); };

    gs("model_path", c.model_path);
    gs("draft_path", c.draft_path);
    gs("vocab_path", c.vocab_path);
    gs("mmproj_path", c.mmproj_path);
    gb("autopilot", c.autopilot);
    gi("ple_ram", c.ple_ram);
    gi("n_ctx", c.n_ctx);
    gi("cache_ram", c.cache_ram);
    gs("kv_preset", c.kv_preset);
    gi("topology", c.topology);
    gs("draft_nmax", c.draft_nmax);
    gs("host", c.host);
    gi("port", c.port);
    gs("reasoning", c.reasoning);
    gs("reasoning_effort", c.reasoning_effort);
    gi("reasoning_budget", c.reasoning_budget);
    gs("reasoning_preserve", c.reasoning_preserve);
    gi("n_batch", c.n_batch);
    gi("n_ubatch", c.n_ubatch);
    gi("n_gpu_layers", c.n_gpu_layers);
    gs("extra_args", c.extra_args);
    gs("flash_attn", c.flash_attn);
    gi("parallel", c.parallel);
    gi("threads", c.threads);
    gs("kv_host_sparse", c.kv_host_sparse);
    gs("ubatch_fit_nkv", c.ubatch_fit_nkv);
    gi("spec_prefill_evict", c.spec_prefill_evict);
    gs("spec_skip_taps", c.spec_skip_taps);
    gs("mmproj_lazy_gpu", c.mmproj_lazy_gpu);
    gs("moe_cache", c.moe_cache);
    gi("moe_tail_skip", c.moe_tail_skip);
    gs("cpu_moe", c.cpu_moe);
    gi("decode_deadline_ms", c.decode_deadline_ms);
    gb("mlock", c.mlock);
    gb("no_mmap", c.no_mmap);
    gs("samp_temp", c.samp_temp);
    gs("samp_top_p", c.samp_top_p);
    gs("samp_top_k", c.samp_top_k);
    gs("samp_min_p", c.samp_min_p);
    gs("samp_repeat_penalty", c.samp_repeat_penalty);
    gs("samp_repeat_last_n", c.samp_repeat_last_n);
    gs("samp_presence_penalty", c.samp_presence_penalty);
    gs("samp_frequency_penalty", c.samp_frequency_penalty);
    gs("samp_dry_multiplier", c.samp_dry_multiplier);
    gs("samp_xtc_probability", c.samp_xtc_probability);
    gs("samp_typical_p", c.samp_typical_p);
    gs("samp_seed", c.samp_seed);
    gs("env_disable_graphs", c.env_disable_graphs);
    gs("env_disable_fusion", c.env_disable_fusion);
    gs("env_dense_f16", c.env_dense_f16);
    gs("env_wres_fuse", c.env_wres_fuse);
    gs("env_moe_shadow_patch", c.env_moe_shadow_patch);

    if (c.host.empty()) c.host = "127.0.0.1";
    if (c.port <= 0 || c.port > 65535) c.port = 18480;
    c.ple_ram  = std::clamp(c.ple_ram, 0, 2);
    c.topology = std::clamp(c.topology, 0, 3);
}

// ============================================================================
// ValinorLauncherCore Lifecycle
// ============================================================================
ValinorLauncherCore::ValinorLauncherCore() {
    settings_.scan_dirs = valinor_default_scan_dirs();
}

ValinorLauncherCore::~ValinorLauncherCore() {
    shutdown();
}

void ValinorLauncherCore::init(bool simulate_no_rocm) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        simulate_no_rocm_ = simulate_no_rocm;
        load_persisted_state();
        refresh_profile_list_locked();

        hw_mon_.init();
        hw_telem_ = hw_mon_.sample();

        probe_rocm_locked(settings_.rocm_dir);

        if (!cfg_.model_path.empty()) {
            current_model_caps_ = valinor_inspect_gguf_file(cfg_.model_path);
        }
        recompute_plan_locked(/*overwrite_fields=*/false);
    }

    // Scan local GGUFs asynchronously so startup is instant
    std::thread([this]() {
        rescan_local_models();
    }).detach();

    // Optional startup update check (non-blocking)
    bool auto_chk = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto_chk = settings_.auto_check_updates;
    }
    if (auto_chk) {
        std::thread([this]() {
            check_for_updates_now();
        }).detach();
    }

    // 1 Hz hardware monitor background loop
    stop_bg_.store(false);
    telem_thread_ = std::thread([this]() { telemetry_loop(); });
}

void ValinorLauncherCore::shutdown() {
    stop_bg_.store(true);
    cancel_dl_.store(true);
    stop_server_internal();
    if (telem_thread_.joinable()) telem_thread_.join();
    if (update_thread_.joinable()) update_thread_.join();
    if (rocm_dl_thread_.joinable()) rocm_dl_thread_.join();
}

void ValinorLauncherCore::telemetry_loop() {
    while (!stop_bg_.load()) {
        ValinorHwTelemetry sample = hw_mon_.sample();
        {
            std::lock_guard<std::mutex> lk(mu_);
            hw_telem_ = sample;
            engine_ram_mib_ = 0;
            if (server_running_.load()) {
#if defined(_WIN32)
                if (h_proc_) {
                    PROCESS_MEMORY_COUNTERS_EX pmc{};
                    pmc.cb = sizeof(pmc);
                    if (K32GetProcessMemoryInfo((HANDLE) h_proc_, reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
                        const uint64_t bytes = pmc.WorkingSetSize > 0 ? (uint64_t) pmc.WorkingSetSize : (uint64_t) pmc.PrivateUsage;
                        engine_ram_mib_ = bytes / (1024ULL * 1024ULL);
                    }
                }
#else
                if (child_pid_ > 0) {
                    std::ifstream sf("/proc/" + std::to_string(child_pid_) + "/status");
                    std::string sl;
                    while (std::getline(sf, sl)) {
                        if (sl.rfind("VmRSS:", 0) == 0) {
                            std::istringstream iss(sl.substr(6));
                            uint64_t kb = 0;
                            if (iss >> kb) engine_ram_mib_ = kb / 1024ULL;
                            break;
                        }
                    }
                }
#endif
            }
            auto push_hist = [](std::deque<double> & dq, double v) {
                dq.push_back(v);
                while (dq.size() > MAX_HIST_SAMPLES) dq.pop_front();
            };
            push_hist(hist_cpu_, sample.cpu_pct);
            push_hist(hist_ram_, sample.ram_pct);
            double arena_pct = 0.0;
            if (server_running_.load() && sample.ram_total_mib > 0) {
                const uint64_t shown_mib = log_state_.arena_alloc_mib > 0
                    ? log_state_.arena_alloc_mib
                    : engine_ram_mib_;
                arena_pct = std::min(100.0, 100.0 * (double) shown_mib / (double) sample.ram_total_mib);
            }
            push_hist(hist_arena_, arena_pct);
            push_hist(hist_vram_, sample.has_gpu ? sample.primary_gpu.vram_pct : 0.0);
            push_hist(hist_gpu_,  sample.has_gpu ? sample.primary_gpu.gpu_util_pct : 0.0);
            push_hist(hist_disk_r_, sample.has_disk ? sample.disk_read_bps / 1e6 : 0.0);
            push_hist(hist_disk_w_, sample.has_disk ? sample.disk_write_bps / 1e6 : 0.0);
        }

        // Enrich active in-progress requests from llama-server's /api/snapshot when busy
        // (gives immediate prompt/decode token counts & tok/s before 3s/100-tok log heartbeats).
        std::string snap_host;
        int         snap_port = 0;
        std::string snap_key;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (server_running_.load() && has_launched_cfg_ &&
                !log_state_.listening_url.empty() && !log_state_.active_requests.empty()) {
                snap_host = launched_cfg_.host;
                snap_port = launched_cfg_.port;
                snap_key  = launched_internal_api_key_;
            }
        }
        if (snap_port > 0 && !stop_bg_.load()) {
            std::map<std::string, std::string> hdrs;
            if (!snap_key.empty()) {
                hdrs["Authorization"] = "Bearer " + snap_key;
            }
            auto res = valinor_local_http_request("GET", snap_host, snap_port, "/api/snapshot", "", 1, hdrs);
            if (res.ok && !res.body.empty()) {
                try {
                    json snap = json::parse(res.body);
                    if (snap.contains("active_slots") && snap["active_slots"].is_array()) {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (!log_state_.active_requests.empty()) {
                            bool any_dec = false;
                            double best_pp = 0.0, best_tg = 0.0;
                            int best_gen = 0, best_ptok = 0;
                            double best_prog = 0.0;
                            for (const auto & slot_j : snap["active_slots"]) {
                                if (!slot_j.is_object()) continue;
                                const int tid = slot_j.value("task", -1);
                                const int sid = slot_j.value("slot", -1);
                                ValinorActiveRequest * target = nullptr;
                                for (auto & ar : log_state_.active_requests) {
                                    if (tid >= 0 && ar.task_id == tid) { target = &ar; break; }
                                }
                                if (!target && sid >= 0) {
                                    for (auto & ar : log_state_.active_requests) {
                                        if (ar.slot_id == sid) { target = &ar; break; }
                                    }
                                }
                                if (!target && log_state_.active_requests.size() == 1) {
                                    target = &log_state_.active_requests.front();
                                }
                                if (!target) continue; // never resurrect a request already released in logs

                                const std::string ph = slot_j.value("phase", "");
                                if (ph == "prefill" || ph == "decode") {
                                    target->phase = ph;
                                }
                                const bool is_pre = (target->phase == "prefill");
                                const int new_total = (slot_j.contains("new_total") && slot_j["new_total"].is_number_integer())
                                    ? slot_j["new_total"].get<int>() : 0;
                                const int new_done_est = (slot_j.contains("new_done_est") && slot_j["new_done_est"].is_number_integer())
                                    ? slot_j["new_done_est"].get<int>() : 0;
                                const int new_done = (slot_j.contains("new_done") && slot_j["new_done"].is_number_integer())
                                    ? slot_j["new_done"].get<int>() : 0;
                                const int chunk_end = (slot_j.contains("chunk_end") && slot_j["chunk_end"].is_number_integer())
                                    ? slot_j["chunk_end"].get<int>() : 0;
                                if (new_total > 0) {
                                    target->prompt_total = new_total;
                                } else if (chunk_end > target->prompt_total) {
                                    target->prompt_total = chunk_end;
                                }
                                if (is_pre) {
                                    const int done = new_done_est > 0 ? new_done_est : new_done;
                                    if (done > 0) target->prompt_tokens = done;
                                    if (target->prompt_total > 0) {
                                        target->prompt_progress = std::min(1.0, (double) target->prompt_tokens / (double) target->prompt_total);
                                    }
                                } else {
                                    const int ptok = new_total > 0 ? new_total : (new_done > 0 ? new_done : target->prompt_tokens);
                                    if (ptok > 0) target->prompt_tokens = ptok;
                                    target->prompt_progress = 1.0;
                                }
                                if (slot_j.contains("prefill_rate") && slot_j["prefill_rate"].is_number()) {
                                    const double pr = slot_j["prefill_rate"].get<double>();
                                    if (pr > 0.0) {
                                        target->pp_tps     = pr;
                                        target->pp_tps_est = !slot_j.value("prefill_rate_measured", false);
                                    }
                                }
                                if (slot_j.contains("decoded") && slot_j["decoded"].is_number_integer()) {
                                    target->gen_tokens = std::max(0, slot_j["decoded"].get<int>());
                                }
                                if (slot_j.contains("decode_rate") && slot_j["decode_rate"].is_number()) {
                                    const double dr = slot_j["decode_rate"].get<double>();
                                    if (dr > 0.0) target->tg_tps = dr;
                                }
                                if (slot_j.contains("elapsed_s") && slot_j["elapsed_s"].is_number()) {
                                    const double el = slot_j["elapsed_s"].get<double>();
                                    if (el > 0.0) target->elapsed_ms = el * 1000.0;
                                }
                                const int vis_n = slot_j.value("vision_images", 0);
                                if (vis_n > 0) {
                                    target->has_vision    = true;
                                    target->vision_images = vis_n;
                                }
                                if (!is_pre) {
                                    any_dec = true;
                                    if (target->tg_tps > best_tg) best_tg = target->tg_tps;
                                    if (target->gen_tokens > best_gen) best_gen = target->gen_tokens;
                                } else {
                                    if (target->pp_tps > best_pp) best_pp = target->pp_tps;
                                    if (target->prompt_tokens > best_ptok) best_ptok = target->prompt_tokens;
                                    if (target->prompt_progress > best_prog) best_prog = target->prompt_progress;
                                }
                            }
                            log_state_.phase      = any_dec ? ValinorServerPhase::DECODING : ValinorServerPhase::PREFILLING;
                            log_state_.is_live_tg = any_dec;
                            log_state_.is_live_pp = !any_dec;
                            if (any_dec) {
                                if (best_tg > 0.0) log_state_.current_tg_tps = best_tg;
                                if (best_gen > 0)  log_state_.live_gen_tokens = best_gen;
                            } else {
                                if (best_pp > 0.0)  log_state_.current_pp_tps = best_pp;
                                if (best_ptok > 0)  log_state_.live_prompt_tokens = best_ptok;
                                if (best_prog > 0.0) log_state_.live_prompt_progress = best_prog;
                            }
                        }
                    }
                } catch (...) {}
            }
        }

        for (int i = 0; i < 10 && !stop_bg_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

// ============================================================================
// ROCm Discovery (Windows delay-load & Linux dlopen)
// ============================================================================
bool ValinorLauncherCore::probe_rocm_locked(const std::string & manual_dir) {
    if (simulate_no_rocm_) {
        rocm_available_ = false;
        rocm_detected_dir_.clear();
        rocm_error_ = "Simulated ROCm-not-found mode (--simulate-no-rocm).";
        return false;
    }

#if defined(_WIN32)
    auto paths = setup_win_rocm_paths(manual_dir.empty() ? settings_.rocm_dir : manual_dir, true);
    HMODULE hm = LoadLibraryW(L"llama-common.dll");
    if (!hm) {
        DWORD e = GetLastError();
        char buf[320];
        std::snprintf(buf, sizeof(buf),
            "Could not load ROCm / llama-common.dll (Win32 error %lu). "
            "Auto-download AMD ROCm 10.2 (TheRock) or select your existing ROCm folder.",
            (unsigned long) e);
        rocm_available_ = false;
        rocm_error_     = buf;
        rocm_detected_dir_.clear();
        return false;
    }
    rocm_available_ = true;
    rocm_error_.clear();
    // Locate which directory actually holds amdhip64*.dll
    rocm_detected_dir_.clear();
    std::error_code ec;
    for (const auto & p : paths) {
        fs::path dp(p);
        for (const wchar_t * dll : { L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll" }) {
            if (fs::is_regular_file(dp / dll, ec)) {
                rocm_detected_dir_ = to_utf8(dp.wstring());
                break;
            }
        }
        if (!rocm_detected_dir_.empty()) break;
    }
    if (rocm_detected_dir_.empty() && !paths.empty()) {
        rocm_detected_dir_ = to_utf8(paths.front());
    }
    return true;
#else
    std::vector<fs::path> candidates;
    std::error_code ec;
    auto add_root = [&](const fs::path & r) {
        if (r.empty()) return;
        candidates.push_back(r / "lib");
        candidates.push_back(r / "lib64");
        candidates.push_back(r);
    };
    if (!manual_dir.empty()) add_root(fs::path(manual_dir));
    if (!settings_.rocm_dir.empty()) add_root(fs::path(settings_.rocm_dir));
    add_root(fs::path(valinor_get_data_dir()) / "rocm-10.2");
    add_root(fs::path(valinor_get_data_dir()) / "rocm");
    if (const char * ev = std::getenv("ROCM_PATH"); ev && ev[0]) add_root(fs::path(ev));
    if (const char * home = std::getenv("HOME"); home && home[0]) {
        add_root(fs::path(home) / "rocm-10.2");
        add_root(fs::path(home) / "rocm");
    }
    add_root("/opt/rocm-10.2");
    add_root("/opt/rocm");
    add_root("/usr/lib/x86_64-linux-gnu");
#ifdef VALINOR_ROCM_HINT_ROOT
    if (VALINOR_ROCM_HINT_ROOT[0] != '\0') add_root(fs::path(VALINOR_ROCM_HINT_ROOT));
#endif

    for (const auto & dir : candidates) {
        if (!fs::is_directory(dir, ec)) continue;
        for (const char * so : { "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" }) {
            fs::path cand = dir / so;
            if (fs::exists(cand, ec)) {
                void * h = dlopen(cand.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (h) {
                    dlclose(h);
                    rocm_available_    = true;
                    rocm_error_.clear();
                    rocm_detected_dir_ = fs::weakly_canonical(dir, ec).string();
                    if (rocm_detected_dir_.empty()) rocm_detected_dir_ = dir.string();
                    return true;
                }
            }
        }
    }

    // Fallback: try system default dynamic linker path
    for (const char * so : { "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" }) {
        void * h = dlopen(so, RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            dlclose(h);
            rocm_available_    = true;
            rocm_error_.clear();
            rocm_detected_dir_ = "(system library path)";
            return true;
        }
    }

    rocm_available_ = false;
    rocm_detected_dir_.clear();
    rocm_error_ = "AMD ROCm runtime (libamdhip64.so.7) not found. Auto-download AMD ROCm 10.2 (TheRock) or select your ROCm folder.";
    return false;
#endif
}

std::string ValinorLauncherCore::detected_rocm_family() const {
    std::lock_guard<std::mutex> lk(mu_);
    // Prefer discrete AMD GPU (largest VRAM) over integrated iGPU (e.g. Ryzen 610M RDNA2 alongside RX 9070 XT RDNA4)
    const valinor_gpu_info * best = nullptr;
    for (const auto & g : hw_snap_.gpus) {
        if (g.arch == VALINOR_GPU_OTHER) continue;
        if (!best ||
            (g.is_discrete && !best->is_discrete) ||
            (g.is_discrete == best->is_discrete && g.vram_total_mib > best->vram_total_mib)) {
            best = &g;
        }
    }
    if (best) {
        if (best->arch == VALINOR_GPU_RDNA4) return "gfx120X";
        if (best->arch == VALINOR_GPU_RDNA3) return "gfx110X";
        if (best->arch == VALINOR_GPU_RDNA2) return "gfx103X";
    }
    // Fallback from telemetry device_id even if ROCm isn't loaded yet
    const ValinorGpuTelemetry * best_t = nullptr;
    for (const auto & g : hw_telem_.all_gpus) {
        if (!g.is_amd) continue;
        if (!best_t ||
            (g.is_discrete && !best_t->is_discrete) ||
            (g.is_discrete == best_t->is_discrete && g.vram_total_mib > best_t->vram_total_mib)) {
            best_t = &g;
        }
    }
    if (best_t) {
        uint32_t d = best_t->device_id;
        if (d == 0x7550 || d == 0x7590 || (d >= 0x7550 && d <= 0x75FF)) return "gfx120X";
        if (d == 0x744C || d == 0x7448 || d == 0x747E || d == 0x7480 || (d >= 0x7440 && d <= 0x74FF)) return "gfx110X";
        if (d == 0x73AF || d == 0x73BF || d == 0x73DF || d == 0x73EF || d == 0x73FF) return "gfx103X";
    }
    return "gfx110X";
}

// ============================================================================
// Persistence (JSON in config dir + legacy Windows .ini auto-migration)
// ============================================================================
void ValinorLauncherCore::maybe_import_legacy_win_ini() {
#if defined(_WIN32)
    std::error_code ec;
    fs::path cfg_dir  = fs::u8path(valinor_get_config_dir());
    fs::path json_p   = cfg_dir / L"launcher.json";
    fs::path ini_p    = cfg_dir / L"launcher.ini";
    if (fs::is_regular_file(json_p, ec) || !fs::is_regular_file(ini_p, ec)) {
        return;
    }

    auto read_ini_cfg = [](const std::wstring & path, LauncherConfig & out) {
        auto rs = [&](const wchar_t * k, const std::string & d) {
            wchar_t buf[MAX_PATH * 4] = {};
            GetPrivateProfileStringW(L"Config", k, to_wide(d).c_str(), buf, (DWORD) (sizeof(buf)/sizeof(buf[0])), path.c_str());
            return to_utf8(buf);
        };
        out.model_path   = rs(L"ModelPath", "");
        out.draft_path   = rs(L"DraftPath", "");
        out.vocab_path   = rs(L"VocabPath", "");
        out.mmproj_path  = rs(L"MmprojPath", "");
        out.host         = rs(L"Host", "127.0.0.1");
        out.port         = (int) GetPrivateProfileIntW(L"Config", L"Port", 18480, path.c_str());
        out.extra_args   = rs(L"ExtraArgs", "");
        out.autopilot    = GetPrivateProfileIntW(L"Config", L"Autopilot", 1, path.c_str()) != 0;
        if (GetPrivateProfileIntW(L"Config", L"HasTuning", 0, path.c_str()) != 0) {
            out.n_ctx        = (int) GetPrivateProfileIntW(L"Config", L"Context", out.n_ctx, path.c_str());
            out.n_gpu_layers = (int) GetPrivateProfileIntW(L"Config", L"GpuLayers", out.n_gpu_layers, path.c_str());
            out.n_batch      = (int) GetPrivateProfileIntW(L"Config", L"Batch", out.n_batch, path.c_str());
            out.n_ubatch     = (int) GetPrivateProfileIntW(L"Config", L"UBatch", out.n_ubatch, path.c_str());
            out.cache_ram    = (int) GetPrivateProfileIntW(L"Config", L"CacheRam", out.cache_ram, path.c_str());
            out.kv_preset    = rs(L"KvPreset", out.kv_preset);
            out.topology     = (int) GetPrivateProfileIntW(L"Config", L"Topology", out.topology, path.c_str());
            out.ple_ram      = (int) GetPrivateProfileIntW(L"Config", L"PleRam", out.ple_ram, path.c_str());
            out.draft_nmax   = rs(L"DraftNMax", out.draft_nmax);
        }
    };

    read_ini_cfg(ini_p.wstring(), cfg_);
    wchar_t rbuf[MAX_PATH * 2] = {};
    GetPrivateProfileStringW(L"Paths", L"RocmDir", L"", rbuf, (DWORD) (sizeof(rbuf)/sizeof(rbuf[0])), ini_p.wstring().c_str());
    if (rbuf[0]) settings_.rocm_dir = to_utf8(rbuf);

    // Migrate legacy profiles\*.ini -> profiles\*.json
    fs::path pdir = cfg_dir / L"profiles";
    if (fs::is_directory(pdir, ec)) {
        for (const auto & e : fs::directory_iterator(pdir, ec)) {
            if (!e.is_regular_file(ec)) continue;
            if (_wcsicmp(e.path().extension().c_str(), L".ini") != 0) continue;
            wchar_t nbuf[512] = {};
            GetPrivateProfileStringW(L"Profile", L"Name", L"", nbuf, 512, e.path().c_str());
            std::string pname = trim_copy(to_utf8(nbuf));
            if (pname.empty()) pname = to_utf8(e.path().stem().wstring());
            LauncherConfig pcfg;
            read_ini_cfg(e.path().wstring(), pcfg);
            fs::path out_p = pdir / (to_wide(sanitize_profile_filename(pname)) + L".json");
            if (!fs::exists(out_p, ec)) {
                std::ofstream ofs(out_p);
                if (ofs.is_open()) {
                    json pj = { { "name", pname }, { "config", launcher_config_to_json(pcfg) } };
                    ofs << pj.dump(2);
                }
            }
        }
    }
    save_persisted_state();
#endif
}

void ValinorLauncherCore::load_persisted_state() {
    maybe_import_legacy_win_ini();
    load_api_keys_locked();
    sync_active_api_key_file_locked();
    fs::path p = fs::u8path(valinor_get_config_dir()) / "launcher.json";
    std::ifstream ifs(p);
    if (!ifs.is_open()) return;
    try {
        json root = json::parse(ifs);
        if (root.contains("config")) {
            launcher_config_apply_patch(cfg_, root["config"]);
        }
        if (root.contains("active_profile") && root["active_profile"].is_string()) {
            active_profile_ = root["active_profile"].get<std::string>();
        }
        if (root.contains("settings") && root["settings"].is_object()) {
            const auto & s = root["settings"];
            if (s.contains("theme") && s["theme"].is_string()) settings_.theme = s["theme"].get<std::string>();
            if (s.contains("rocm_dir") && s["rocm_dir"].is_string()) settings_.rocm_dir = s["rocm_dir"].get<std::string>();
            if (s.contains("update_repo") && s["update_repo"].is_string() && !s["update_repo"].get<std::string>().empty()) {
                settings_.update_repo = s["update_repo"].get<std::string>();
            }
            if (s.contains("update_channel") && s["update_channel"].is_string()) {
                settings_.update_channel = s["update_channel"].get<std::string>();
            }
            if (s.contains("auto_check_updates") && s["auto_check_updates"].is_boolean()) {
                settings_.auto_check_updates = s["auto_check_updates"].get<bool>();
            }
            if (s.contains("enable_hot_reload") && s["enable_hot_reload"].is_boolean()) {
                settings_.enable_hot_reload = s["enable_hot_reload"].get<bool>();
            }
            if (s.contains("log_collapsed") && s["log_collapsed"].is_boolean()) {
                settings_.log_collapsed = s["log_collapsed"].get<bool>();
            }
            if (s.contains("memd_socket") && s["memd_socket"].is_string()) {
                settings_.memd_socket = s["memd_socket"].get<std::string>();
            }
            if (s.contains("use_memd") && s["use_memd"].is_boolean()) {
                settings_.use_memd = s["use_memd"].get<bool>();
            }
            if (s.contains("scan_dirs") && s["scan_dirs"].is_array()) {
                settings_.scan_dirs.clear();
                for (const auto & item : s["scan_dirs"]) {
                    if (item.is_string() && !item.get<std::string>().empty()) {
                        settings_.scan_dirs.push_back(item.get<std::string>());
                    }
                }
            }
        }
    } catch (...) {
    }
}

void ValinorLauncherCore::save_persisted_state() {
    std::error_code ec;
    fs::path dir = fs::u8path(valinor_get_config_dir());
    fs::create_directories(dir, ec);
    fs::path p = dir / "launcher.json";

    json root = {
        { "schema", 1 },
        { "active_profile", active_profile_ },
        { "config", launcher_config_to_json(cfg_) },
        { "settings", {
            { "theme",              settings_.theme },
            { "rocm_dir",           settings_.rocm_dir },
            { "scan_dirs",          settings_.scan_dirs },
            { "update_repo",        settings_.update_repo },
            { "update_channel",     settings_.update_channel },
            { "auto_check_updates", settings_.auto_check_updates },
            { "enable_hot_reload",  settings_.enable_hot_reload },
            { "log_collapsed",      settings_.log_collapsed },
            { "memd_socket",        settings_.memd_socket },
            { "use_memd",           settings_.use_memd },
        } },
    };
    std::ofstream ofs(p);
    if (ofs.is_open()) {
        ofs << root.dump(2);
    }
}

void ValinorLauncherCore::load_api_keys_locked() {
    load_api_keys_from_file(get_api_keys_json_path(), api_keys_require_auth_, api_keys_);
}

bool ValinorLauncherCore::save_api_keys_locked() const {
    return save_api_keys_to_file(get_api_keys_json_path(), api_keys_require_auth_, api_keys_);
}

bool ValinorLauncherCore::sync_active_api_key_file_locked() const {
    return sync_active_api_key_file_to_path(get_active_api_key_file_path(), api_keys_require_auth_, api_keys_);
}

size_t ValinorLauncherCore::count_active_api_keys_locked() const {
    size_t n = 0;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++n;
    }
    return n;
}

bool ValinorLauncherCore::is_api_auth_active_locked() const {
    return api_keys_require_auth_ && count_active_api_keys_locked() > 0;
}

std::string ValinorLauncherCore::api_keys_fingerprint_locked() const {
    if (!is_api_auth_active_locked()) {
        return "off";
    }
    std::vector<std::string> active;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') {
            active.push_back(e.key);
        }
    }
    std::sort(active.begin(), active.end());
    std::string joined = "on:";
    for (const auto & k : active) {
        joined += k;
        joined.push_back('\n');
    }
    return valinor_sha256_bytes(reinterpret_cast<const uint8_t *>(joined.data()), joined.size());
}

json ValinorLauncherCore::get_api_keys_json_unlocked() const {
    json arr = json::array();
    size_t active_cnt = 0;
    for (const auto & e : api_keys_) {
        if (e.enabled && !e.key.empty() && e.key[0] != '#') ++active_cnt;
        arr.push_back({
            { "id",         e.id },
            { "name",       e.name },
            { "key",        e.key },
            { "masked_key", mask_api_key(e.key) },
            { "enabled",    e.enabled },
            { "created_at", e.created_at },
        });
    }
    const bool auth_active = api_keys_require_auth_ && active_cnt > 0;
    return json {
        { "require_auth",     api_keys_require_auth_ },
        { "auth_active",      auth_active },
        { "active_count",     active_cnt },
        { "total_count",      api_keys_.size() },
        { "active_file_path", get_active_api_key_file_path().u8string() },
        { "keys",             arr },
    };
}

void ValinorLauncherCore::refresh_profile_list_locked() {
    profile_names_.clear();
    std::error_code ec;
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    if (!fs::is_directory(pdir, ec)) return;
    for (const auto & e : fs::directory_iterator(pdir, ec)) {
        if (!e.is_regular_file(ec)) continue;
        if (to_lower_copy(e.path().extension().u8string()) != ".json") continue;
        std::ifstream ifs(e.path());
        if (!ifs.is_open()) continue;
        try {
            json pj = json::parse(ifs);
            std::string name = pj.value("name", e.path().stem().u8string());
            if (!name.empty()) profile_names_.push_back(name);
        } catch (...) {
        }
    }
    std::sort(profile_names_.begin(), profile_names_.end(), [](const std::string & a, const std::string & b) {
        return to_lower_copy(a) < to_lower_copy(b);
    });
}

// ============================================================================
// Autopilot Plan Calculation
// ============================================================================
void ValinorLauncherCore::recompute_plan_locked(bool overwrite_fields) {
    // On Windows, valinor_probe_hw/model/compute_plan live in delay-loaded llama-common.dll.
    // On Linux, valinor-autopilot.cpp is compiled directly into valinor-launcher (no ROCm needed!).
#if defined(_WIN32)
    if (!rocm_available_) {
        current_plan_ = valinor_plan{};
        current_plan_.active = false;
        current_plan_.skip_reason = "ROCm runtime not detected";
        return;
    }
#endif

    hw_snap_ = valinor_probe_hw();

    valinor_model_snapshot msnap;
    const std::string eff_draft_path  = (cfg_.draft_path  == "__model_default__") ? "" : cfg_.draft_path;
    const std::string eff_mmproj_path = (cfg_.mmproj_path == "__model_default__") ? "" : cfg_.mmproj_path;
    if (!cfg_.model_path.empty()) {
        msnap = valinor_probe_model(cfg_.model_path, eff_draft_path);
        if (!eff_mmproj_path.empty()) {
            msnap.mmproj_path = eff_mmproj_path;
            std::error_code ec;
            if (fs::is_regular_file(fs::u8path(eff_mmproj_path), ec)) {
                msnap.mmproj_bytes = (uint64_t) fs::file_size(fs::u8path(eff_mmproj_path), ec);
            }
        }
    }

    valinor_user_overrides ov;
    ov.model_path  = cfg_.model_path;
    ov.draft_path  = eff_draft_path;
    ov.mmproj_path = eff_mmproj_path;
    if (!overwrite_fields && cfg_.n_ctx > 0) {
        ov.ctx_explicit = true;
        ov.ctx_value    = cfg_.n_ctx;
    }
    if (!overwrite_fields && cfg_.cache_ram >= 0) {
        ov.cache_ram_explicit = true;
        ov.cache_ram_value    = cfg_.cache_ram;
    }
    if (cfg_.ple_ram == 1) { ov.ple_ram_env_explicit = true; ov.ple_ram_env_value = true; }
    else if (cfg_.ple_ram == 2) { ov.ple_ram_env_explicit = true; ov.ple_ram_env_value = false; }

    if (cfg_.topology == 1) { ov.tp_explicit = true; ov.tp_value = false; }
    else if (cfg_.topology == 2) { ov.tp_explicit = true; ov.tp_value = true; }
    else if (cfg_.topology == 3) { ov.tp_explicit = true; ov.tp_value = true; ov.tp_same_gpu_explicit = true; }

    if (cfg_.parallel > 0) { ov.parallel_explicit = true; ov.parallel_value = cfg_.parallel; }

    current_plan_ = valinor_compute_plan(hw_snap_, msnap, ov);

    if (overwrite_fields) {
        if (current_plan_.active) {
            cfg_.n_ctx        = current_plan_.n_ctx > 0 ? current_plan_.n_ctx : 65536;
            cfg_.n_batch      = current_plan_.n_batch > 0 ? current_plan_.n_batch : 8192;
            cfg_.n_ubatch     = current_plan_.n_ubatch > 0 ? current_plan_.n_ubatch : cfg_.n_batch;
            cfg_.cache_ram    = current_plan_.cache_ram_mib;
            cfg_.n_gpu_layers = current_plan_.n_gpu_layers >= 0 ? current_plan_.n_gpu_layers : 99;
            cfg_.kv_preset    = "q8_0 / q4_0";
            cfg_.draft_nmax   = current_plan_.spec_n_max > 0 ? std::to_string(current_plan_.spec_n_max) : "Auto";
            if (cfg_.vocab_path.empty() && !eff_draft_path.empty()) {
                std::string dv = discover_default_draft_vocab(current_plan_, cfg_.model_path, eff_draft_path);
                if (!dv.empty()) cfg_.vocab_path = "__model_default__";
            }
        } else {
            uint64_t best_free = 0, best_tot = 0;
            for (const auto & g : hw_snap_.gpus) {
                if ((g.is_discrete || g.is_unified) && g.vram_free_mib > best_free) {
                    best_free = g.vram_free_mib;
                    best_tot  = g.vram_total_mib;
                }
            }
            apply_vram_ram_baseline_defaults(cfg_, best_tot, best_free, hw_snap_.ram_avail_mib);
        }
    }
}

std::string ValinorLauncherCore::format_plan_summary_locked() const {
    if (!rocm_available_) {
        return "ROCm runtime not detected — auto-download AMD ROCm 10.2 or select a ROCm folder to enable launch.";
    }
    const auto & p = current_plan_;
    if (p.active) {
        std::ostringstream oss;
        if (p.same_gpu_tp)   oss << "Safe Plan: Same-GPU TP=2 (diag)";
        else if (p.use_tp)   oss << "Safe Plan: Dual-GPU TP=2 (" << p.tp_expert_pct0 << "/" << (100 - p.tp_expert_pct0) << ")";
        else {
            oss << "Safe Plan: Single-GPU";
            if (p.set_hip_visible) oss << " (HIP=" << p.hip_visible_value << ")";
        }
        oss << " | " << p.model.arch
            << " (exp " << (int) ((double) p.model.expert_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G";
        if (p.model.ple_bytes > 0) oss << ", ple " << (int) ((double) p.model.ple_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G";
        oss << ", dense " << (int) ((double) p.model.dense_bytes / (1024.0*1024.0*1024.0) + 0.5) << "G)";
        oss << " | " << p.host_tier_desc;
        if (p.has_ple) oss << " | PLE=" << (p.ple_in_ram ? "RAM" : "disk");
        if (p.model.draft_kind != VALINOR_DRAFT_NONE) oss << " | draft=" << valinor_draft_kind_name(p.model.draft_kind);
        if (p.kv_host_sparse) oss << " | kv-host";
        if (p.spec_prefill_evict_tokens > 0) oss << " | spec-evict";
        if (p.mmproj_lazy_gpu) oss << " | mmproj=lazy";
        if (!p.warnings.empty()) oss << " | WARN: " << p.warnings[0];
        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            oss << " | API Auth: " << n << (n == 1 ? " key" : " keys");
        }
        return oss.str();
    }
    if (cfg_.model_path.empty()) {
        std::string msg = "Select a local GGUF model (from dropdown or Browse) to compute hardware-safe defaults.";
        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            msg += " | API Auth: " + std::to_string(n) + (n == 1 ? " key" : " keys");
        }
        return msg;
    }
    std::string gp = "Generic Plan: " + p.skip_reason;
    if (is_api_auth_active_locked()) {
        const size_t n = count_active_api_keys_locked();
        gp += " | API Auth: " + std::to_string(n) + (n == 1 ? " key" : " keys");
    }
    return gp;
}

std::string ValinorLauncherCore::format_hw_banner_locked() const {
    std::ostringstream oss;
    int amd_cnt = 0;
    for (const auto & g : hw_telem_.all_gpus) {
        if (g.is_amd && g.is_discrete) {
            if (amd_cnt > 0) oss << " + ";
            oss << g.name << " (" << (int) ((double) g.vram_total_mib / 1024.0 + 0.5) << " GiB)";
            ++amd_cnt;
        }
    }
    if (amd_cnt == 0 && hw_telem_.has_gpu) {
        oss << hw_telem_.primary_gpu.name << " (" << (int) ((double) hw_telem_.primary_gpu.vram_total_mib / 1024.0 + 0.5) << " GiB)";
    } else if (amd_cnt == 0) {
        oss << "No discrete AMD GPU detected";
    }
    if (hw_telem_.ram_total_mib > 0) {
        oss << " · " << (int) ((double) hw_telem_.ram_total_mib / 1024.0 + 0.5) << " GiB RAM";
    }
    return oss.str();
}

// ============================================================================
// Launch Spec & Hot-Reload Diff Engine
// ============================================================================
LaunchSpec ValinorLauncherCore::build_launch_spec_locked(const LauncherConfig & c) const {
    LaunchSpec spec;
#if defined(_WIN32)
    spec.server_exe = (fs::u8path(valinor_get_exe_dir()) / "llama-server.exe").u8string();
#else
    spec.server_exe = (fs::path(valinor_get_exe_dir()) / "llama-server").string();
#endif

    if (!c.model_path.empty()) {
        spec.args.push_back("-m");
        spec.args.push_back(c.model_path);
    }

    const bool use_builtin_draft = (c.draft_path == "__model_default__" && current_model_caps_.has_builtin_drafter);
    const bool use_external_draft = (!c.draft_path.empty() && c.draft_path != "__model_default__");
    const std::string resolved_default_vocab = use_external_draft
        ? discover_default_draft_vocab(current_plan_, c.model_path, c.draft_path) : "";

    if (use_builtin_draft) {
        spec.args.push_back("--spec-type");
        spec.args.push_back("draft-mtp");
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            spec.args.push_back("--spec-draft-n-max");
            spec.args.push_back(c.draft_nmax);
        }
    } else if (use_external_draft) {
        spec.args.push_back("-md");
        spec.args.push_back(c.draft_path);
        const std::string eff_vocab = (c.vocab_path == "__model_default__") ? resolved_default_vocab : c.vocab_path;
        if (!eff_vocab.empty()) {
            spec.args.push_back("--spec-draft-vocab");
            spec.args.push_back(eff_vocab);
        }
        if (c.draft_nmax != "Auto" && !c.draft_nmax.empty()) {
            spec.args.push_back("--spec-draft-n-max");
            spec.args.push_back(c.draft_nmax);
        }
    }

    if (c.mmproj_path == "__model_default__" && current_model_caps_.has_builtin_vision && !c.model_path.empty()) {
        spec.args.push_back("--mmproj");
        spec.args.push_back(c.model_path);
    } else if (!c.mmproj_path.empty() && c.mmproj_path != "__model_default__") {
        spec.args.push_back("--mmproj");
        spec.args.push_back(c.mmproj_path);
    }

    if (!c.autopilot) {
        spec.args.push_back("--valinor-auto");
        spec.args.push_back("off");
    }

    if (c.n_ctx > 0)    { spec.args.push_back("-c");  spec.args.push_back(std::to_string(c.n_ctx)); }
    if (c.n_batch > 0)  { spec.args.push_back("-b");  spec.args.push_back(std::to_string(c.n_batch)); }
    if (c.n_ubatch > 0) { spec.args.push_back("-ub"); spec.args.push_back(std::to_string(c.n_ubatch)); }
    if (c.cache_ram >= 0) { spec.args.push_back("--cache-ram"); spec.args.push_back(std::to_string(c.cache_ram)); }
    if (c.n_gpu_layers >= 0) { spec.args.push_back("-ngl"); spec.args.push_back(std::to_string(c.n_gpu_layers)); }

    // KV Cache quant & Flash Attention
    if (c.flash_attn == "on" || c.flash_attn == "off") {
        spec.args.push_back("-fa");
        spec.args.push_back(c.flash_attn);
    }
    std::string ctk = "q8_0", ctv = "q4_0";
    if (c.kv_preset == "q8_0 / q8_0") { ctk = "q8_0"; ctv = "q8_0"; }
    else if (c.kv_preset == "f16 / f16") { ctk = "f16"; ctv = "f16"; }
    spec.args.push_back("-ctk"); spec.args.push_back(ctk);
    spec.args.push_back("-ctv"); spec.args.push_back(ctv);

    // Thinking & Reasoning flags
    if (c.reasoning == "on" || c.reasoning == "off") {
        spec.args.push_back("--reasoning");
        spec.args.push_back(c.reasoning);
    }
    if (!c.reasoning_effort.empty() && c.reasoning_effort != "default") {
        spec.args.push_back("--reasoning-effort");
        spec.args.push_back(c.reasoning_effort);
    }
    if (c.reasoning_budget >= 0) {
        spec.args.push_back("--reasoning-budget");
        spec.args.push_back(std::to_string(c.reasoning_budget));
    }
    if (c.reasoning_preserve == "on")  spec.args.push_back("--reasoning-preserve");
    else if (c.reasoning_preserve == "off") spec.args.push_back("--no-reasoning-preserve");

    // Advanced Valinor flags
    if (c.parallel > 0) { spec.args.push_back("-np"); spec.args.push_back(std::to_string(c.parallel)); }
    if (c.threads > 0)  { spec.args.push_back("-t");  spec.args.push_back(std::to_string(c.threads)); }
    if (c.kv_host_sparse == "on")       spec.args.push_back("--kv-host-sparse");
    else if (c.kv_host_sparse == "off") spec.args.push_back("--no-kv-host-sparse");
    if (c.ubatch_fit_nkv == "on")       spec.args.push_back("--ubatch-fit-nkv");
    else if (c.ubatch_fit_nkv == "off") spec.args.push_back("--no-ubatch-fit-nkv");
    if (c.spec_prefill_evict >= 0) {
        spec.args.push_back("--spec-prefill-evict");
        spec.args.push_back(std::to_string(c.spec_prefill_evict));
    }
    if (c.spec_skip_taps == "on")       spec.args.push_back("--spec-skip-prefill-taps");
    else if (c.spec_skip_taps == "off") spec.args.push_back("--no-spec-skip-prefill-taps");
    if (c.mmproj_lazy_gpu == "on")      spec.args.push_back("--mmproj-lazy-gpu");
    else if (c.mmproj_lazy_gpu == "off")spec.args.push_back("--no-mmproj-lazy-gpu");
    if (c.moe_cache == "on" || c.moe_cache == "off") {
        spec.args.push_back("--moe-cache");
        spec.args.push_back(c.moe_cache);
    }
    if (c.moe_tail_skip >= 0) {
        spec.args.push_back("--moe-tail-skip");
        spec.args.push_back(std::to_string(c.moe_tail_skip));
    }
    if (c.cpu_moe == "on") spec.args.push_back("-cmoe");
    if (c.decode_deadline_ms >= 0) {
        spec.args.push_back("--decode-deadline-ms");
        spec.args.push_back(std::to_string(c.decode_deadline_ms));
    }
    if (c.mlock)   spec.args.push_back("--mlock");
    if (c.no_mmap) spec.args.push_back("--no-mmap");

    // Sampling defaults (only emitted when user explicitly overrides from engine default)
    auto maybe_opt = [&](const char * flag, const std::string & v) {
        std::string t = trim_copy(v);
        if (!t.empty()) { spec.args.push_back(flag); spec.args.push_back(t); }
    };
    maybe_opt("--temp",              c.samp_temp);
    maybe_opt("--top-p",             c.samp_top_p);
    maybe_opt("--top-k",             c.samp_top_k);
    maybe_opt("--min-p",             c.samp_min_p);
    maybe_opt("--repeat-penalty",    c.samp_repeat_penalty);
    maybe_opt("--repeat-last-n",     c.samp_repeat_last_n);
    maybe_opt("--presence-penalty",  c.samp_presence_penalty);
    maybe_opt("--frequency-penalty", c.samp_frequency_penalty);
    maybe_opt("--dry-multiplier",    c.samp_dry_multiplier);
    maybe_opt("--xtc-probability",   c.samp_xtc_probability);
    maybe_opt("--typical",           c.samp_typical_p);
    maybe_opt("--seed",              c.samp_seed);

    spec.args.push_back("--host");
    spec.args.push_back(c.host.empty() ? "127.0.0.1" : c.host);
    spec.args.push_back("--port");
    spec.args.push_back(std::to_string(c.port > 0 ? c.port : 18480));

    // Always pass --api-key-file so llama-server watches it and applies API key changes live without restart
    spec.args.push_back("--api-key-file");
    spec.args.push_back(get_active_api_key_file_path().u8string());

    if (!c.extra_args.empty()) {
        split_extra_args(c.extra_args, spec.args);
    }

    // Env overrides
    if (!current_plan_.active || current_plan_.has_ple || current_model_caps_.has_ple_hint) {
        if (c.ple_ram == 1)      spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "1" });
        else if (c.ple_ram == 2) spec.env_overrides.push_back({ "LLAMA_PLE_RAM", "0" });
    }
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

    auto maybe_env = [&](const char * k, const std::string & v) {
        if (v == "0" || v == "1") spec.env_overrides.push_back({ k, v });
    };
    maybe_env("GGML_CUDA_DISABLE_GRAPHS",   c.env_disable_graphs);
    maybe_env("GGML_CUDA_DISABLE_FUSION",   c.env_disable_fusion);
    maybe_env("GGML_CUDA_DENSE_F16",        c.env_dense_f16);
    maybe_env("GGML_CUDA_WRES_FUSE",        c.env_wres_fuse);
    maybe_env("GGML_CUDA_MOE_SHADOW_PATCH", c.env_moe_shadow_patch);

    // Enable /dev/reconfigure when hot reload is enabled in settings
    if (settings_.enable_hot_reload) {
        spec.env_overrides.push_back({ "VALINOR_DEV_RECONFIGURE", "1" });
    }
#if !defined(_WIN32)
    if (settings_.use_memd && !settings_.memd_socket.empty()) {
        spec.env_overrides.push_back({ "VALINOR_MEMD_SOCK", settings_.memd_socket });
    }
#endif

    return spec;
}

ConfigDiffSummary ValinorLauncherCore::compute_diff_locked() const {
    ConfigDiffSummary diff;
    if (!server_running_.load() || !has_launched_cfg_) {
        return diff;
    }
    const auto & a = launched_cfg_;
    const auto & b = cfg_;

    auto chk_cold = [&](const char * name, bool changed) {
        if (changed) diff.cold_fields.push_back(name);
    };
    auto chk_hot = [&](const char * name, bool changed) {
        if (changed) diff.hot_fields.push_back(name);
    };

    // Cold-load fields (require server restart)
    chk_cold("Model",             a.model_path != b.model_path);
    chk_cold("Drafter",           a.draft_path != b.draft_path);
    chk_cold("Draft Vocab",       a.vocab_path != b.vocab_path);
    chk_cold("Vision (mmproj)",   a.mmproj_path != b.mmproj_path);
    chk_cold("Autopilot",         a.autopilot != b.autopilot);
    chk_cold("PLE in RAM",        a.ple_ram != b.ple_ram);
    chk_cold("Context (-c)",      a.n_ctx != b.n_ctx);
    chk_cold("Cache RAM",         a.cache_ram != b.cache_ram);
    chk_cold("KV Cache",          a.kv_preset != b.kv_preset);
    chk_cold("Topology",          a.topology != b.topology);
    chk_cold("Host",              a.host != b.host);
    chk_cold("Port",              a.port != b.port);
    chk_cold("Batch (-b)",        a.n_batch != b.n_batch);
    chk_cold("UBatch (-ub)",      a.n_ubatch != b.n_ubatch);
    chk_cold("GPU Layers",        a.n_gpu_layers != b.n_gpu_layers);
    chk_cold("Extra Args",        a.extra_args != b.extra_args);
    chk_cold("Flash Attention",   a.flash_attn != b.flash_attn);
    chk_cold("Parallel Slots",    a.parallel != b.parallel);
    chk_cold("CPU Threads",       a.threads != b.threads);
    chk_cold("Host Sparse KV",    a.kv_host_sparse != b.kv_host_sparse);
    chk_cold("Dynamic UBatch",    a.ubatch_fit_nkv != b.ubatch_fit_nkv);
    chk_cold("Spec Prefill Evict",a.spec_prefill_evict != b.spec_prefill_evict);
    chk_cold("Skip Prefill Taps", a.spec_skip_taps != b.spec_skip_taps);
    chk_cold("Lazy Vision GPU",   a.mmproj_lazy_gpu != b.mmproj_lazy_gpu);
    chk_cold("MoE Cache Mode",    a.moe_cache != b.moe_cache);
    chk_cold("MoE Tail Skip",     a.moe_tail_skip != b.moe_tail_skip);
    chk_cold("CPU MoE",           a.cpu_moe != b.cpu_moe);
    chk_cold("mlock",             a.mlock != b.mlock);
    chk_cold("no-mmap",           a.no_mmap != b.no_mmap);
    // API keys reload live from --api-key-file on every request; no server restart needed.

    // Draft n_max: hot-reloadable when lowering/clamping <= boot n_max (or restoring Auto), cold if raised above boot n_max
    if (a.draft_nmax != b.draft_nmax) {
        bool ok_hot = false;
        if (!a.draft_path.empty()) {
            if (b.draft_nmax == "Auto") {
                ok_hot = true;
            } else {
                int want = std::atoi(b.draft_nmax.c_str());
                if (launched_boot_draft_nmax_ > 0 && want >= 0 && want <= launched_boot_draft_nmax_) {
                    ok_hot = true;
                }
            }
        }
        if (ok_hot) diff.hot_fields.push_back("Draft n_max");
        else        diff.cold_fields.push_back("Draft n_max");
    }

    // Hot-reloadable fields (via POST /dev/reconfigure in ~10-40 ms!)
    chk_hot("Thinking",          a.reasoning != b.reasoning);
    chk_hot("Reasoning Level",   a.reasoning_effort != b.reasoning_effort);
    chk_hot("Thinking Budget",   a.reasoning_budget != b.reasoning_budget);
    chk_hot("Preserve Thinking", a.reasoning_preserve != b.reasoning_preserve);
    chk_hot("Decode Deadline",   a.decode_deadline_ms != b.decode_deadline_ms);
    chk_hot("Temperature",       trim_copy(a.samp_temp) != trim_copy(b.samp_temp));
    chk_hot("Top-P",             trim_copy(a.samp_top_p) != trim_copy(b.samp_top_p));
    chk_hot("Top-K",             trim_copy(a.samp_top_k) != trim_copy(b.samp_top_k));
    chk_hot("Min-P",             trim_copy(a.samp_min_p) != trim_copy(b.samp_min_p));
    chk_hot("Repeat Penalty",    trim_copy(a.samp_repeat_penalty) != trim_copy(b.samp_repeat_penalty));
    chk_hot("Repeat Last N",     trim_copy(a.samp_repeat_last_n) != trim_copy(b.samp_repeat_last_n));
    chk_hot("Presence Penalty",  trim_copy(a.samp_presence_penalty) != trim_copy(b.samp_presence_penalty));
    chk_hot("Frequency Penalty", trim_copy(a.samp_frequency_penalty) != trim_copy(b.samp_frequency_penalty));
    chk_hot("DRY Multiplier",    trim_copy(a.samp_dry_multiplier) != trim_copy(b.samp_dry_multiplier));
    chk_hot("XTC Probability",   trim_copy(a.samp_xtc_probability) != trim_copy(b.samp_xtc_probability));
    chk_hot("Typical-P",         trim_copy(a.samp_typical_p) != trim_copy(b.samp_typical_p));
    chk_hot("Seed",              trim_copy(a.samp_seed) != trim_copy(b.samp_seed));
    chk_hot("HIP Graphs",        a.env_disable_graphs != b.env_disable_graphs);
    chk_hot("Kernel Fusion",     a.env_disable_fusion != b.env_disable_fusion);
    chk_hot("Dense FP16 WMMA",   a.env_dense_f16 != b.env_dense_f16);
    chk_hot("WRES Fusion",       a.env_wres_fuse != b.env_wres_fuse);
    chk_hot("MoE Shadow Patch",  a.env_moe_shadow_patch != b.env_moe_shadow_patch);

    diff.has_changes      = !diff.hot_fields.empty() || !diff.cold_fields.empty();
    diff.requires_restart = !diff.cold_fields.empty();
    diff.can_hot_reload   = settings_.enable_hot_reload && !diff.hot_fields.empty() && diff.cold_fields.empty();
    return diff;
}

// ============================================================================
// Server Process Lifecycle (Windows Job Object / Linux fork+exec+PDEATHSIG)
// ============================================================================
void ValinorLauncherCore::append_log_locked(const std::string & line) {
    log_lines_.push_back({ next_log_seq_++, line });
    while (log_lines_.size() > MAX_LOG_LINES) {
        log_lines_.pop_front();
    }
    log_state_.feed_line(line, current_hhmmss());
}

json ValinorLauncherCore::start_server() {
    LaunchSpec spec;
    std::string rocm_dir_copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (server_running_.load()) {
            return json { { "ok", false }, { "error", "Server is already running." } };
        }
        if (!rocm_available_) {
            return json { { "ok", false }, { "error", "ROCm runtime is not configured." } };
        }
        if (cfg_.model_path.empty()) {
            return json { { "ok", false }, { "error", "Select a GGUF model before starting the server." } };
        }
        std::error_code ec;
        if (!fs::is_regular_file(fs::u8path(cfg_.model_path), ec)) {
            return json { { "ok", false }, { "error", "Model file does not exist: " + cfg_.model_path } };
        }

        if (!sync_active_api_key_file_locked()) {
            return json { { "ok", false }, { "error", "Failed to write active API key file. Server start aborted to avoid running unauthenticated." } };
        }

        spec = build_launch_spec_locked(cfg_);
        if (!fs::is_regular_file(fs::u8path(spec.server_exe), ec)) {
            return json { { "ok", false }, { "error", "llama-server binary not found at: " + spec.server_exe } };
        }
        rocm_dir_copy = rocm_detected_dir_;

        log_state_.reset_for_start();
        launched_cfg_ = cfg_;
        has_launched_cfg_ = true;
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
        if (cfg_.draft_path.empty()) {
            launched_boot_draft_nmax_ = 0;
        } else if (cfg_.draft_nmax != "Auto" && !cfg_.draft_nmax.empty()) {
            launched_boot_draft_nmax_ = std::atoi(cfg_.draft_nmax.c_str());
        } else {
            launched_boot_draft_nmax_ = current_plan_.spec_n_max > 0 ? current_plan_.spec_n_max : 7;
        }

        if (is_api_auth_active_locked()) {
            const size_t n = count_active_api_keys_locked();
            append_log_locked("[launcher] API key authentication enabled (" + std::to_string(n) + (n == 1 ? " active key)." : " active keys)."));
        }
        append_log_locked("[launcher] Starting " + spec.server_exe);
        save_persisted_state();
    }

    // Join any previous reader thread before launching a new one
    if (proc_reader_thread_.joinable()) {
        proc_reader_thread_.join();
    }

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa = {};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE h_read = nullptr, h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        return json { { "ok", false }, { "error", "CreatePipe failed" } };
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    // Build command line
    std::ostringstream cmd_oss;
    cmd_oss << quote_cli_arg(spec.server_exe);
    for (const auto & a : spec.args) cmd_oss << " " << quote_cli_arg(a);
    std::wstring wcmd = to_wide(cmd_oss.str());

    // Build environment block inheriting parent env + overrides
    std::map<std::wstring, std::wstring> env_map;
    if (LPWCH env_block = GetEnvironmentStringsW()) {
        const wchar_t * p = env_block;
        while (*p) {
            std::wstring entry(p);
            size_t eq = entry.find(L'=', 1);
            if (eq != std::wstring::npos) {
                env_map[entry.substr(0, eq)] = entry.substr(eq + 1);
            }
            p += entry.size() + 1;
        }
        FreeEnvironmentStringsW(env_block);
    }
    for (const auto & kv : spec.env_overrides) {
        env_map[to_wide(kv.first)] = to_wide(kv.second);
    }
    std::vector<wchar_t> env_buf;
    for (const auto & kv : env_map) {
        std::wstring line = kv.first + L"=" + kv.second;
        env_buf.insert(env_buf.end(), line.begin(), line.end());
        env_buf.push_back(L'\0');
    }
    env_buf.push_back(L'\0');

    STARTUPINFOW si = {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput = h_write;
    si.hStdError  = h_write;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi = {};
    HANDLE h_job = CreateJobObjectW(nullptr, nullptr);
    if (h_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli = {};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(h_job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }

    BOOL ok = CreateProcessW(
        nullptr, wcmd.data(), nullptr, nullptr, TRUE,
        CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | CREATE_SUSPENDED,
        env_buf.data(), to_wide(valinor_get_exe_dir()).c_str(), &si, &pi);
    CloseHandle(h_write);

    if (!ok) {
        DWORD err = GetLastError();
        CloseHandle(h_read);
        if (h_job) CloseHandle(h_job);
        std::lock_guard<std::mutex> lk(mu_);
        log_state_.mark_stopped();
        return json { { "ok", false }, { "error", "CreateProcess failed (Win32 error " + std::to_string(err) + ")" } };
    }

    if (h_job) AssignProcessToJobObject(h_job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);

    {
        std::lock_guard<std::mutex> lk(mu_);
        h_job_  = h_job;
        h_proc_ = pi.hProcess;
        h_pipe_ = h_read;
        server_running_.store(true);
    }

    proc_reader_thread_ = std::thread([this, h_read, h_proc = pi.hProcess]() {
        char buf[4096];
        std::string partial;
        DWORD nread = 0;
        while (ReadFile(h_read, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
            partial.append(buf, nread);
            size_t pos;
            while ((pos = partial.find('\n')) != std::string::npos) {
                std::string line = partial.substr(0, pos);
                partial.erase(0, pos + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::lock_guard<std::mutex> lk(mu_);
                append_log_locked(line);
            }
        }
        if (!partial.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            append_log_locked(partial);
        }
        WaitForSingleObject(h_proc, 5000);
        DWORD exit_code = 0;
        GetExitCodeProcess(h_proc, &exit_code);
        std::lock_guard<std::mutex> lk(mu_);
        append_log_locked("[launcher] llama-server exited (code " + std::to_string(exit_code) + ")");
        log_state_.mark_stopped();
        server_running_.store(false);
        has_launched_cfg_ = false;
        if (h_pipe_) { CloseHandle((HANDLE) h_pipe_); h_pipe_ = nullptr; }
        if (h_proc_) { CloseHandle((HANDLE) h_proc_); h_proc_ = nullptr; }
        if (h_job_)  { CloseHandle((HANDLE) h_job_);  h_job_  = nullptr; }
    });
#else
    int pipefd[2] = { -1, -1 };
    if (pipe(pipefd) != 0) {
        return json { { "ok", false }, { "error", "pipe() failed" } };
    }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return json { { "ok", false }, { "error", "fork() failed" } };
    }

    if (pid == 0) {
        // Child process: tie lifetime to parent, redirect stdout/stderr to pipe
        setpgid(0, 0);
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[0]);
        close(pipefd[1]);

        // Prepend ROCm & exe dir to LD_LIBRARY_PATH
        std::string ld_add = valinor_get_exe_dir();
        if (!rocm_dir_copy.empty() && rocm_dir_copy[0] == '/') {
            ld_add = rocm_dir_copy + ":" + ld_add;
        }
        if (const char * cur_ld = std::getenv("LD_LIBRARY_PATH"); cur_ld && cur_ld[0]) {
            ld_add += ":";
            ld_add += cur_ld;
        }
        setenv("LD_LIBRARY_PATH", ld_add.c_str(), 1);

        for (const auto & kv : spec.env_overrides) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }

        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(spec.server_exe.c_str()));
        for (const auto & a : spec.args) argv.push_back(const_cast<char *>(a.c_str()));
        argv.push_back(nullptr);

        execv(spec.server_exe.c_str(), argv.data());
        _exit(127);
    }

    close(pipefd[1]);
    {
        std::lock_guard<std::mutex> lk(mu_);
        child_pid_ = (int) pid;
        pipe_fd_   = pipefd[0];
        server_running_.store(true);
    }

    proc_reader_thread_ = std::thread([this, fd = pipefd[0], pid]() {
        char buf[4096];
        std::string partial;
        for (;;) {
            ssize_t n = read(fd, buf, sizeof(buf));
            if (n <= 0) break;
            partial.append(buf, (size_t) n);
            size_t pos;
            while ((pos = partial.find('\n')) != std::string::npos) {
                std::string line = partial.substr(0, pos);
                partial.erase(0, pos + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::lock_guard<std::mutex> lk(mu_);
                append_log_locked(line);
            }
        }
        if (!partial.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            append_log_locked(partial);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : (WIFSIGNALED(status) ? (128 + WTERMSIG(status)) : -1);
        std::lock_guard<std::mutex> lk(mu_);
        append_log_locked("[launcher] llama-server exited (code " + std::to_string(code) + ")");
        log_state_.mark_stopped();
        server_running_.store(false);
        has_launched_cfg_ = false;
        if (pipe_fd_ >= 0) { close(pipe_fd_); pipe_fd_ = -1; }
        child_pid_ = -1;
    });
#endif

    return json { { "ok", true } };
}

void ValinorLauncherCore::stop_server_internal() {
#if defined(_WIN32)
    HANDLE job_to_kill = nullptr;
    HANDLE proc_to_kill = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        job_to_kill  = (HANDLE) h_job_;
        proc_to_kill = (HANDLE) h_proc_;
    }
    if (job_to_kill) {
        TerminateJobObject(job_to_kill, 0);
    } else if (proc_to_kill) {
        TerminateProcess(proc_to_kill, 0);
    }
#else
    int pid = -1;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pid = child_pid_;
    }
    if (pid > 0) {
        kill(-pid, SIGTERM);
        for (int i = 0; i < 30 && server_running_.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (server_running_.load()) {
            kill(-pid, SIGKILL);
        }
    }
#endif
    if (proc_reader_thread_.joinable()) {
        proc_reader_thread_.join();
    }
}

json ValinorLauncherCore::stop_server() {
    stop_server_internal();
    return json { { "ok", true } };
}

json ValinorLauncherCore::restart_server() {
    stop_server_internal();
    return start_server();
}

json ValinorLauncherCore::trigger_hot_reload(bool clear_kv, bool clear_prompt_cache) {
    std::string host;
    int port = 18480;
    std::string auth_key;
    json payload = json::object();
    LauncherConfig new_cfg;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!server_running_.load() || !has_launched_cfg_) {
            return json { { "ok", false }, { "error", "Server is not running." } };
        }
        auto diff = compute_diff_locked();
        if (diff.requires_restart) {
            return json { { "ok", false }, { "error", "Some modified settings require a full server restart." }, { "cold_fields", diff.cold_fields } };
        }
        host = launched_cfg_.host;
        port = launched_cfg_.port;
        auth_key = launched_internal_api_key_;
        new_cfg = cfg_;

        payload["wait"]               = true;
        payload["clear_kv"]           = clear_kv;
        payload["clear_prompt_cache"] = clear_prompt_cache;
        payload["reset_metrics"]      = false;

        json env_obj = json::object();
        bool need_graph_reset = false;
        auto add_env_diff = [&](const char * k, const std::string & old_v, const std::string & new_v) {
            if (old_v != new_v) {
                need_graph_reset = true;
                if (new_v == "0" || new_v == "1") env_obj[k] = new_v;
                else env_obj[k] = nullptr;
            }
        };
        add_env_diff("GGML_CUDA_DISABLE_GRAPHS",   launched_cfg_.env_disable_graphs,   cfg_.env_disable_graphs);
        add_env_diff("GGML_CUDA_DISABLE_FUSION",   launched_cfg_.env_disable_fusion,   cfg_.env_disable_fusion);
        add_env_diff("GGML_CUDA_DENSE_F16",        launched_cfg_.env_dense_f16,        cfg_.env_dense_f16);
        add_env_diff("GGML_CUDA_WRES_FUSE",        launched_cfg_.env_wres_fuse,        cfg_.env_wres_fuse);
        add_env_diff("GGML_CUDA_MOE_SHADOW_PATCH", launched_cfg_.env_moe_shadow_patch, cfg_.env_moe_shadow_patch);

        if (!env_obj.empty()) {
            payload["env"] = env_obj;
        }
        payload["reset_graphs"] = need_graph_reset;

        if (launched_cfg_.reasoning != cfg_.reasoning) payload["reasoning"] = cfg_.reasoning;
        if (launched_cfg_.reasoning_effort != cfg_.reasoning_effort) payload["reasoning_effort"] = cfg_.reasoning_effort;
        if (launched_cfg_.reasoning_budget != cfg_.reasoning_budget) payload["reasoning_budget"] = cfg_.reasoning_budget;
        if (launched_cfg_.reasoning_preserve != cfg_.reasoning_preserve) payload["reasoning_preserve"] = cfg_.reasoning_preserve;
        if (launched_cfg_.decode_deadline_ms != cfg_.decode_deadline_ms) {
            payload["decode_deadline_ms"] = std::max(0, cfg_.decode_deadline_ms);
        }
        if (launched_cfg_.draft_nmax != cfg_.draft_nmax) {
            if (cfg_.draft_nmax == "Auto") payload["draft_n_max"] = -1;
            else payload["draft_n_max"] = std::max(0, std::atoi(cfg_.draft_nmax.c_str()));
        }

        json samp_obj = json::object();
        auto add_samp_diff = [&](const char * k, const std::string & old_v, const std::string & new_v) {
            std::string o = trim_copy(old_v), n = trim_copy(new_v);
            if (o != n) {
                if (n.empty()) samp_obj[k] = nullptr;
                else {
                    char * endp = nullptr;
                    double dv = std::strtod(n.c_str(), &endp);
                    if (endp != n.c_str()) samp_obj[k] = dv;
                }
            }
        };
        add_samp_diff("temp",              launched_cfg_.samp_temp,              cfg_.samp_temp);
        add_samp_diff("top_p",             launched_cfg_.samp_top_p,             cfg_.samp_top_p);
        add_samp_diff("top_k",             launched_cfg_.samp_top_k,             cfg_.samp_top_k);
        add_samp_diff("min_p",             launched_cfg_.samp_min_p,             cfg_.samp_min_p);
        add_samp_diff("repeat_penalty",    launched_cfg_.samp_repeat_penalty,    cfg_.samp_repeat_penalty);
        add_samp_diff("repeat_last_n",     launched_cfg_.samp_repeat_last_n,     cfg_.samp_repeat_last_n);
        add_samp_diff("presence_penalty",  launched_cfg_.samp_presence_penalty,  cfg_.samp_presence_penalty);
        add_samp_diff("frequency_penalty", launched_cfg_.samp_frequency_penalty, cfg_.samp_frequency_penalty);
        add_samp_diff("dry_multiplier",    launched_cfg_.samp_dry_multiplier,    cfg_.samp_dry_multiplier);
        add_samp_diff("xtc_probability",   launched_cfg_.samp_xtc_probability,   cfg_.samp_xtc_probability);
        add_samp_diff("typical_p",         launched_cfg_.samp_typical_p,         cfg_.samp_typical_p);
        add_samp_diff("seed",              launched_cfg_.samp_seed,              cfg_.samp_seed);
        if (!samp_obj.empty()) {
            payload["sampling"] = samp_obj;
        }
    }

    std::map<std::string, std::string> req_headers;
    if (!auth_key.empty()) {
        req_headers["Authorization"] = "Bearer " + auth_key;
    }
    auto res = valinor_local_http_request("POST", host, port, "/dev/reconfigure", payload.dump(), 15, req_headers);
    if (!res.ok) {
        return json { { "ok", false }, { "error", res.error } };
    }
    try {
        json resp = json::parse(res.body);
        {
            std::lock_guard<std::mutex> lk(mu_);
            launched_cfg_ = new_cfg;
            save_persisted_state();
            double ms = resp.value("elapsed_ms", 0.0);
            char buf[160];
            std::snprintf(buf, sizeof(buf), "[launcher] Hot-reloaded live settings via /dev/reconfigure in %.1f ms (epoch %llu)",
                ms, (unsigned long long) resp.value("epoch", (uint64_t) 0));
            append_log_locked(buf);
        }
        return resp;
    } catch (const std::exception & e) {
        return json { { "ok", false }, { "error", std::string("Invalid /dev/reconfigure response: ") + e.what() } };
    }
}

void ValinorLauncherCore::clear_logs() {
    std::lock_guard<std::mutex> lk(mu_);
    log_lines_.clear();
}

// ============================================================================
// Public Config, Profile, Model Scan, ROCm & Update Actions
// ============================================================================
json ValinorLauncherCore::update_config(const json & patch, bool recompute_plan, bool overwrite_safe) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string prev_model = cfg_.model_path;
    std::string prev_draft = cfg_.draft_path;
    launcher_config_apply_patch(cfg_, patch);

    if (cfg_.model_path != prev_model) {
        current_model_caps_ = cfg_.model_path.empty() ? ValinorModelCaps{} : valinor_inspect_gguf_file(cfg_.model_path);
        // Reset thinking/effort cleanly to auto/default when switching models
        cfg_.reasoning        = "auto";
        cfg_.reasoning_effort = "default";
        cfg_.reasoning_budget = -1;

        if (cfg_.model_path.empty()) {
            // No model selected -> clear dependent drafter, vocab, and vision selections
            cfg_.draft_path.clear();
            cfg_.vocab_path.clear();
            cfg_.mmproj_path.clear();
        } else {
            // Drop previously selected external drafter/vocab/mmproj if incompatible with the newly selected model
            if (!cfg_.draft_path.empty() && cfg_.draft_path != "__model_default__") {
                ValinorModelCaps dc = valinor_inspect_gguf_file(cfg_.draft_path);
                if (!valinor_is_drafter_compatible(current_model_caps_, cfg_.model_path, dc, cfg_.draft_path)) {
                    cfg_.draft_path.clear();
                }
            }
            if (!cfg_.vocab_path.empty() && cfg_.vocab_path != "__model_default__") {
                ValinorModelCaps vc = valinor_inspect_gguf_file(cfg_.vocab_path);
                if (!valinor_is_vocab_compatible(current_model_caps_, cfg_.model_path, vc, cfg_.vocab_path)) {
                    cfg_.vocab_path.clear();
                }
            }
            if (!cfg_.mmproj_path.empty() && cfg_.mmproj_path != "__model_default__") {
                ValinorModelCaps mc = valinor_inspect_gguf_file(cfg_.mmproj_path);
                if (!valinor_is_mmproj_compatible(current_model_caps_, cfg_.model_path, mc, cfg_.mmproj_path)) {
                    cfg_.mmproj_path.clear();
                }
            }

            // Auto-select "Model Default" when the newly selected model has built-in drafter or vision
            if (current_model_caps_.has_builtin_drafter && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
                cfg_.draft_path = "__model_default__";
            } else if (!current_model_caps_.has_builtin_drafter && cfg_.draft_path == "__model_default__") {
                cfg_.draft_path.clear();
            }
            if (current_model_caps_.has_builtin_vision && (cfg_.mmproj_path.empty() || cfg_.mmproj_path == "__model_default__")) {
                cfg_.mmproj_path = "__model_default__";
            } else if (!current_model_caps_.has_builtin_vision && cfg_.mmproj_path == "__model_default__") {
                cfg_.mmproj_path.clear();
            }
            if (cfg_.vocab_path == "__model_default__" && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
                cfg_.vocab_path.clear();
            }
        }
    } else if (cfg_.draft_path != prev_draft) {
        if (cfg_.vocab_path == "__model_default__" && (cfg_.draft_path.empty() || cfg_.draft_path == "__model_default__")) {
            cfg_.vocab_path.clear();
        }
    }
    bool auto_overwrite = overwrite_safe || (cfg_.autopilot && (cfg_.model_path != prev_model || cfg_.draft_path != prev_draft));
    if (recompute_plan) {
        recompute_plan_locked(auto_overwrite);
    }
    save_persisted_state();
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::reset_safe_defaults() {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.autopilot            = true;
    cfg_.ple_ram              = 0;
    cfg_.topology             = 0;
    cfg_.kv_preset            = "q8_0 / q4_0";
    cfg_.draft_nmax           = "Auto";
    cfg_.reasoning            = "auto";
    cfg_.reasoning_effort     = "default";
    cfg_.reasoning_budget     = -1;
    cfg_.reasoning_preserve   = "auto";
    cfg_.flash_attn           = "on";
    cfg_.parallel             = 0;
    cfg_.threads              = 0;
    cfg_.kv_host_sparse       = "auto";
    cfg_.ubatch_fit_nkv       = "auto";
    cfg_.spec_prefill_evict   = -1;
    cfg_.spec_skip_taps       = "auto";
    cfg_.mmproj_lazy_gpu      = "auto";
    cfg_.moe_cache            = "auto";
    cfg_.moe_tail_skip        = -1;
    cfg_.cpu_moe              = "auto";
    cfg_.decode_deadline_ms   = -1;
    cfg_.mlock                = false;
    cfg_.no_mmap              = false;
    cfg_.samp_temp.clear();
    cfg_.samp_top_p.clear();
    cfg_.samp_top_k.clear();
    cfg_.samp_min_p.clear();
    cfg_.samp_repeat_penalty.clear();
    cfg_.samp_repeat_last_n.clear();
    cfg_.samp_presence_penalty.clear();
    cfg_.samp_frequency_penalty.clear();
    cfg_.samp_dry_multiplier.clear();
    cfg_.samp_xtc_probability.clear();
    cfg_.samp_typical_p.clear();
    cfg_.samp_seed.clear();
    cfg_.env_disable_graphs   = "auto";
    cfg_.env_disable_fusion   = "auto";
    cfg_.env_dense_f16        = "auto";
    cfg_.env_wres_fuse        = "auto";
    cfg_.env_moe_shadow_patch = "auto";
    recompute_plan_locked(true);
    save_persisted_state();
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::update_settings(const json & patch) {
    bool need_rescan = false;
    bool need_rocm   = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (patch.contains("theme") && patch["theme"].is_string()) settings_.theme = patch["theme"].get<std::string>();
        if (patch.contains("rocm_dir") && patch["rocm_dir"].is_string()) {
            settings_.rocm_dir = patch["rocm_dir"].get<std::string>();
            need_rocm = true;
        }
        if (patch.contains("update_repo") && patch["update_repo"].is_string()) settings_.update_repo = patch["update_repo"].get<std::string>();
        if (patch.contains("update_channel") && patch["update_channel"].is_string()) settings_.update_channel = patch["update_channel"].get<std::string>();
        if (patch.contains("auto_check_updates") && patch["auto_check_updates"].is_boolean()) settings_.auto_check_updates = patch["auto_check_updates"].get<bool>();
        if (patch.contains("enable_hot_reload") && patch["enable_hot_reload"].is_boolean()) settings_.enable_hot_reload = patch["enable_hot_reload"].get<bool>();
        if (patch.contains("log_collapsed") && patch["log_collapsed"].is_boolean()) settings_.log_collapsed = patch["log_collapsed"].get<bool>();
        if (patch.contains("memd_socket") && patch["memd_socket"].is_string()) settings_.memd_socket = patch["memd_socket"].get<std::string>();
        if (patch.contains("use_memd") && patch["use_memd"].is_boolean()) settings_.use_memd = patch["use_memd"].get<bool>();
        if (patch.contains("scan_dirs") && patch["scan_dirs"].is_array()) {
            settings_.scan_dirs.clear();
            for (const auto & item : patch["scan_dirs"]) {
                if (item.is_string() && !trim_copy(item.get<std::string>()).empty()) {
                    settings_.scan_dirs.push_back(trim_copy(item.get<std::string>()));
                }
            }
            need_rescan = true;
        }
        if (need_rocm) {
            probe_rocm_locked(settings_.rocm_dir);
            recompute_plan_locked(false);
        }
        save_persisted_state();
    }
    if (need_rescan) {
        rescan_local_models();
    }
    return get_settings_json();
}

json ValinorLauncherCore::save_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    if (name.empty()) return json { { "ok", false }, { "error", "Profile name is required" } };
    std::error_code ec;
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    fs::create_directories(pdir, ec);
    fs::path dst = pdir / (sanitize_profile_filename(name) + ".json");
    std::ofstream ofs(dst);
    if (!ofs.is_open()) return json { { "ok", false }, { "error", "Could not save profile file" } };
    json pj = { { "name", name }, { "config", launcher_config_to_json(cfg_) } };
    ofs << pj.dump(2);
    ofs.close();
    active_profile_ = name;
    refresh_profile_list_locked();
    save_persisted_state();
    return json { { "ok", true }, { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::load_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    std::error_code ec;
    if (!fs::is_directory(pdir, ec)) return json { { "ok", false }, { "error", "Profile not found" } };

    for (const auto & e : fs::directory_iterator(pdir, ec)) {
        if (!e.is_regular_file(ec) || to_lower_copy(e.path().extension().u8string()) != ".json") continue;
        std::ifstream ifs(e.path());
        if (!ifs.is_open()) continue;
        try {
            json pj = json::parse(ifs);
            std::string pn = pj.value("name", e.path().stem().u8string());
            if (to_lower_copy(pn) == to_lower_copy(name)) {
                LauncherConfig next;
                if (pj.contains("config")) launcher_config_apply_patch(next, pj["config"]);
                cfg_ = std::move(next);
                active_profile_ = pn;
                current_model_caps_ = cfg_.model_path.empty() ? ValinorModelCaps{} : valinor_inspect_gguf_file(cfg_.model_path);
                recompute_plan_locked(false);
                save_persisted_state();
                return json { { "ok", true }, { "state", get_full_state_json_unlocked() }, { "models", get_models_json_unlocked() } };
            }
        } catch (...) {
        }
    }
    return json { { "ok", false }, { "error", "Profile not found: " + name } };
}

json ValinorLauncherCore::delete_profile(const std::string & raw_name) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string name = trim_copy(raw_name);
    fs::path pdir = fs::u8path(valinor_get_config_dir()) / "profiles";
    std::error_code ec;
    bool deleted = false;
    if (fs::is_directory(pdir, ec)) {
        for (const auto & e : fs::directory_iterator(pdir, ec)) {
            if (!e.is_regular_file(ec) || to_lower_copy(e.path().extension().u8string()) != ".json") continue;
            std::ifstream ifs(e.path());
            if (!ifs.is_open()) continue;
            try {
                json pj = json::parse(ifs);
                ifs.close();
                std::string pn = pj.value("name", e.path().stem().u8string());
                if (to_lower_copy(pn) == to_lower_copy(name)) {
                    fs::remove(e.path(), ec);
                    deleted = true;
                    break;
                }
            } catch (...) {
            }
        }
    }
    if (to_lower_copy(active_profile_) == to_lower_copy(name)) active_profile_.clear();
    refresh_profile_list_locked();
    save_persisted_state();
    return json { { "ok", deleted }, { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::get_api_keys_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_api_keys_json_unlocked();
}

json ValinorLauncherCore::generate_api_key_json() {
    return json { { "ok", true }, { "key", generate_random_api_key() } };
}

json ValinorLauncherCore::set_api_keys_require_auth(bool require_auth) {
    std::lock_guard<std::mutex> lk(mu_);
    api_keys_require_auth_ = require_auth;
    const bool saved  = save_api_keys_locked();
    const bool synced = sync_active_api_key_file_locked();
    if (server_running_.load()) {
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
    }
    const std::string suffix = server_running_.load() ? " (applied live)" : "";
    append_log_locked(std::string("[launcher] API key authentication ") + (require_auth ? "enabled" : "disabled") + suffix + ".");
    return json {
        { "ok",       saved && synced },
        { "error",    (saved && synced) ? "" : "Failed to save API key settings" },
        { "api_keys", get_api_keys_json_unlocked() },
        { "state",    get_full_state_json_unlocked() },
    };
}

json ValinorLauncherCore::add_api_key(const std::string & raw_name, const std::string & raw_key) {
    std::lock_guard<std::mutex> lk(mu_);
    const std::string name = trim_copy(raw_name);
    std::string key = trim_copy(raw_key);
    if (key.empty()) {
        key = generate_random_api_key();
    }
    std::string err;
    if (!validate_api_key_fields(name, key, api_keys_, "", err)) {
        return json { { "ok", false }, { "error", err } };
    }

    const bool was_empty = api_keys_.empty();
    ApiKeyEntry entry;
    entry.id         = generate_api_key_id();
    entry.name       = name;
    entry.key        = key;
    entry.enabled    = true;
    entry.created_at = current_datetime_str();
    api_keys_.push_back(entry);
    if (was_empty) {
        api_keys_require_auth_ = true;
    }

    const bool saved  = save_api_keys_locked();
    const bool synced = sync_active_api_key_file_locked();
    if (server_running_.load()) {
        launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
        launched_internal_api_key_.clear();
        if (is_api_auth_active_locked()) {
            for (const auto & e : api_keys_) {
                if (e.enabled && !e.key.empty() && e.key[0] != '#') {
                    launched_internal_api_key_ = e.key;
                    break;
                }
            }
        }
    }
    const std::string suffix = server_running_.load() ? " (applied live)" : "";
    append_log_locked("[launcher] Added API key \"" + entry.name + "\"" + suffix + ".");
    return json {
        { "ok", saved && synced },
        { "error", (saved && synced) ? "" : "Failed to persist API key file" },
        { "entry", {
            { "id",         entry.id },
            { "name",       entry.name },
            { "key",        entry.key },
            { "masked_key", mask_api_key(entry.key) },
            { "enabled",    entry.enabled },
            { "created_at", entry.created_at },
        } },
        { "api_keys", get_api_keys_json_unlocked() },
        { "state",    get_full_state_json_unlocked() },
    };
}

json ValinorLauncherCore::update_api_key(const std::string & id, const json & patch) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & e : api_keys_) {
        if (e.id != id) continue;
        std::string next_name = e.name;
        bool next_enabled     = e.enabled;
        if (patch.contains("name") && patch["name"].is_string()) {
            next_name = trim_copy(patch["name"].get<std::string>());
        }
        if (patch.contains("enabled") && patch["enabled"].is_boolean()) {
            next_enabled = patch["enabled"].get<bool>();
        }
        std::string err;
        if (!validate_api_key_fields(next_name, e.key, api_keys_, e.id, err)) {
            return json { { "ok", false }, { "error", err } };
        }
        const std::string old_name = e.name;
        const bool old_enabled     = e.enabled;
        e.name    = next_name;
        e.enabled = next_enabled;

        const bool saved  = save_api_keys_locked();
        const bool synced = sync_active_api_key_file_locked();
        if (server_running_.load()) {
            launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
            launched_internal_api_key_.clear();
            if (is_api_auth_active_locked()) {
                for (const auto & k : api_keys_) {
                    if (k.enabled && !k.key.empty() && k.key[0] != '#') {
                        launched_internal_api_key_ = k.key;
                        break;
                    }
                }
            }
        }
        const std::string suffix = server_running_.load() ? " (applied live)" : "";
        if (old_name != e.name) {
            append_log_locked("[launcher] Renamed API key \"" + old_name + "\" -> \"" + e.name + "\".");
        }
        if (old_enabled != e.enabled) {
            append_log_locked(std::string("[launcher] ") + (e.enabled ? "Enabled" : "Disabled") + " API key \"" + e.name + "\"" + suffix + ".");
        }
        return json {
            { "ok",       saved && synced },
            { "error",    (saved && synced) ? "" : "Failed to save API keys" },
            { "api_keys", get_api_keys_json_unlocked() },
            { "state",    get_full_state_json_unlocked() },
        };
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

json ValinorLauncherCore::delete_api_key(const std::string & id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = api_keys_.begin(); it != api_keys_.end(); ++it) {
        if (it->id != id) continue;
        const std::string del_name = it->name;
        api_keys_.erase(it);
        const bool saved  = save_api_keys_locked();
        const bool synced = sync_active_api_key_file_locked();
        if (server_running_.load()) {
            launched_api_keys_fingerprint_ = api_keys_fingerprint_locked();
            launched_internal_api_key_.clear();
            if (is_api_auth_active_locked()) {
                for (const auto & k : api_keys_) {
                    if (k.enabled && !k.key.empty() && k.key[0] != '#') {
                        launched_internal_api_key_ = k.key;
                        break;
                    }
                }
            }
        }
        const std::string suffix = server_running_.load() ? " (applied live)" : "";
        append_log_locked("[launcher] Deleted API key \"" + del_name + "\"" + suffix + ".");
        return json {
            { "ok",       saved && synced },
            { "error",    (saved && synced) ? "" : "Failed to save API keys" },
            { "api_keys", get_api_keys_json_unlocked() },
            { "state",    get_full_state_json_unlocked() },
        };
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

json ValinorLauncherCore::get_api_key_secret(const std::string & id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & e : api_keys_) {
        if (e.id == id) {
            return json { { "ok", true }, { "id", e.id }, { "name", e.name }, { "key", e.key } };
        }
    }
    return json { { "ok", false }, { "error", "API key not found" } };
}

bool ValinorLauncherCore::run_api_keys_self_test(std::string & report_out) {
    std::error_code ec;
    fs::path tmp_dir = fs::temp_directory_path(ec) / "valinor-launcher-apikeys-selftest";
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const fs::path json_p   = tmp_dir / "api-keys.json";
    const fs::path active_p = tmp_dir / "api-keys.active.txt";

    const std::string k1 = generate_random_api_key();
    const std::string k2 = generate_random_api_key();
    bool ok = (k1.size() == 40 && k1.rfind("val_", 0) == 0)
           && (k2.size() == 40 && k2.rfind("val_", 0) == 0)
           && (k1 != k2);

    const std::string m1 = mask_api_key(k1);
    ok = ok && m1.rfind("val_", 0) == 0 && m1.size() < k1.size()
      && m1.find(k1.substr(k1.size() - 4)) != std::string::npos;

    std::vector<ApiKeyEntry> keys = {
        { generate_api_key_id(), "Alice (Laptop)", k1, true,  "2026-12-23 01:50" },
        { generate_api_key_id(), "Bob (Paused)",   k2, false, "2026-12-23 01:51" },
        { generate_api_key_id(), "Home Assistant", "custom_ha_secret_42", true, "2026-12-23 01:52" },
    };

    std::string verr;
    ok = ok && !validate_api_key_fields("", "valid_k", keys, "", verr);
    ok = ok && !validate_api_key_fields("Dup", k1, keys, "", verr);
    ok = ok && !validate_api_key_fields("Hash", "#bad_key", keys, "", verr);
    ok = ok &&  validate_api_key_fields("Alice Renamed", k1, keys, keys[0].id, verr);

    ok = ok && save_api_keys_to_file(json_p, true, keys);
    bool loaded_req = false;
    std::vector<ApiKeyEntry> loaded_keys;
    load_api_keys_from_file(json_p, loaded_req, loaded_keys);
    ok = ok && loaded_req && loaded_keys.size() == 3
      && loaded_keys[0].name == "Alice (Laptop)" && loaded_keys[0].key == k1 && loaded_keys[0].enabled
      && loaded_keys[1].name == "Bob (Paused)"   && loaded_keys[1].key == k2 && !loaded_keys[1].enabled
      && loaded_keys[2].name == "Home Assistant" && loaded_keys[2].key == "custom_ha_secret_42" && loaded_keys[2].enabled;

    ok = ok && sync_active_api_key_file_to_path(active_p, loaded_req, loaded_keys)
      && fs::is_regular_file(active_p, ec);
    if (ok) {
        std::ifstream ifs(active_p);
        std::vector<std::string> parsed;
        std::string line;
        bool saw_alice_comment = false;
        while (std::getline(ifs, line)) {
            if (line.find("Alice (Laptop)") != std::string::npos) saw_alice_comment = true;
            if (!line.empty() && line[0] != '#') parsed.push_back(line);
        }
        ok = saw_alice_comment && parsed.size() == 2 && parsed[0] == k1 && parsed[1] == "custom_ha_secret_42";
    }

    // Disabling writes an empty (comment-only) active file so llama-server reloads to open access live
    ok = ok && sync_active_api_key_file_to_path(active_p, false, loaded_keys) && fs::is_regular_file(active_p, ec);
    if (ok) {
        std::ifstream ifs(active_p);
        std::string line;
        size_t active_lines = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!line.empty() && line[0] != '#') ++active_lines;
        }
        ok = (active_lines == 0);
    }

    fs::remove_all(tmp_dir, ec);
    report_out = ok ? "PASS" : "FAIL";
    return ok;
}

json ValinorLauncherCore::rescan_local_models() {
    std::vector<std::string> dirs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        models_scanning_ = true;
        dirs = settings_.scan_dirs;
        if (!cfg_.model_path.empty()) dirs.push_back(fs::u8path(cfg_.model_path).parent_path().u8string());
    }
    auto scanned = valinor_scan_local_models(dirs, valinor_get_exe_dir());
    {
        std::lock_guard<std::mutex> lk(mu_);
        local_files_ = std::move(scanned);
        models_scanning_ = false;
        models_revision_++;
    }
    return get_models_json();
}

json ValinorLauncherCore::set_rocm_dir(const std::string & dir) {
    std::lock_guard<std::mutex> lk(mu_);
    settings_.rocm_dir = dir;
    bool ok = probe_rocm_locked(dir);
    recompute_plan_locked(false);
    save_persisted_state();
    return json {
        { "ok", ok },
        { "rocm_available", rocm_available_ },
        { "rocm_dir", rocm_detected_dir_ },
        { "rocm_error", rocm_error_ },
    };
}

json ValinorLauncherCore::recheck_rocm() {
    std::lock_guard<std::mutex> lk(mu_);
    bool ok = probe_rocm_locked(settings_.rocm_dir);
    recompute_plan_locked(false);
    return json {
        { "ok", ok },
        { "rocm_available", rocm_available_ },
        { "rocm_dir", rocm_detected_dir_ },
        { "rocm_error", rocm_error_ },
    };
}

json ValinorLauncherCore::start_therock_download(const std::string & gpu_family) {
    if (rocm_dl_busy_.exchange(true)) {
        return json { { "ok", false }, { "error", "ROCm download is already in progress." } };
    }
    if (rocm_dl_thread_.joinable()) rocm_dl_thread_.join();
    std::string fam = gpu_family.empty() ? detected_rocm_family() : gpu_family;
    cancel_dl_.store(false);
    rocm_dl_thread_ = std::thread([this, fam]() {
        std::string installed_dir, err;
        bool ok = valinor_download_and_extract_therock(
            fam, "",
            [this](const ValinorUpdateState & st) {
                std::lock_guard<std::mutex> lk(mu_);
                rocm_dl_state_ = st;
            },
            &cancel_dl_, installed_dir, err);
        if (ok && !installed_dir.empty()) {
            set_rocm_dir(installed_dir);
        }
        rocm_dl_busy_.store(false);
    });
    return json { { "ok", true }, { "gpu_family", fam }, { "url", valinor_therock_tarball_url(fam) } };
}

json ValinorLauncherCore::check_for_updates_now() {
    std::string repo, chan;
    {
        std::lock_guard<std::mutex> lk(mu_);
        repo = settings_.update_repo;
        chan = settings_.update_channel;
        update_state_ = { "checking", "Checking GitHub Releases...", 0, 0, 0.0 };
    }
    ValinorUpdateInfo info = valinor_check_for_update(repo, chan);
    {
        std::lock_guard<std::mutex> lk(mu_);
        update_info_ = info;
        update_state_ = { "idle", info.error.empty() ? (info.update_available ? "Update available" : "Up to date") : info.error, 0, 0, 0.0 };
    }
    return get_update_json();
}

json ValinorLauncherCore::start_apply_update() {
    if (update_busy_.exchange(true)) {
        return json { { "ok", false }, { "error", "Update is already running." } };
    }
    ValinorUpdateInfo info_copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        info_copy = update_info_;
    }
    if (!info_copy.checked || info_copy.asset_url.empty()) {
        update_busy_.store(false);
        return json { { "ok", false }, { "error", "Check for updates first." } };
    }
    if (update_thread_.joinable()) update_thread_.join();
    cancel_dl_.store(false);
    update_thread_ = std::thread([this, info_copy]() {
        bool exit_now = false;
        std::string err;
        bool ok = valinor_download_and_apply_update(
            info_copy,
            [this](const ValinorUpdateState & st) {
                std::lock_guard<std::mutex> lk(mu_);
                update_state_ = st;
            },
            &cancel_dl_,
            [this]() { stop_server_internal(); },
            exit_now, err);
        update_busy_.store(false);
        if (ok && exit_now) {
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
            should_exit_.store(true);
        }
    });
    return json { { "ok", true } };
}

json ValinorLauncherCore::trigger_rollback() {
    bool exit_now = false;
    std::string err;
    bool ok = valinor_trigger_rollback([this]() { stop_server_internal(); }, exit_now, err);
    if (ok && exit_now) {
        std::thread([this]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            should_exit_.store(true);
        }).detach();
    }
    return json { { "ok", ok }, { "error", err } };
}

// ============================================================================
// JSON Snapshots for UI
// ============================================================================
namespace {

static json model_caps_to_json(const ValinorModelCaps & c) {
    return json {
        { "probed",                      c.probed },
        { "arch",                        c.arch },
        { "model_name",                  c.model_name },
        { "family_label",                c.family_label },
        { "kind",                        c.kind },
        { "block_count",                 c.block_count },
        { "embedding_length",            c.embedding_length },
        { "expert_count",                c.expert_count },
        { "context_length",              c.context_length },
        { "vocab_size",                  c.vocab_size },
        { "vision_proj_dim",             c.vision_proj_dim },
        { "projector_type",              c.projector_type },
        { "has_ple_hint",                c.has_ple_hint },
        { "has_builtin_drafter",         c.has_builtin_drafter },
        { "builtin_drafter_label",       c.builtin_drafter_label },
        { "has_builtin_vision",          c.has_builtin_vision },
        { "builtin_vision_label",        c.builtin_vision_label },
        { "supports_thinking",           c.supports_thinking },
        { "supports_reasoning_effort",   c.supports_reasoning_effort },
        { "supports_reasoning_preserve", c.supports_reasoning_preserve },
        { "reasoning_effort_levels",     c.reasoning_effort_levels },
    };
}

} // namespace

json ValinorLauncherCore::get_full_state_json_unlocked() const {
    auto diff = compute_diff_locked();
    std::string gpu_fam = "gfx110X";
    const valinor_gpu_info * best = nullptr;
    for (const auto & g : hw_snap_.gpus) {
        if (g.arch == VALINOR_GPU_OTHER) continue;
        if (!best ||
            (g.is_discrete && !best->is_discrete) ||
            (g.is_discrete == best->is_discrete && g.vram_total_mib > best->vram_total_mib)) {
            best = &g;
        }
    }
    if (best) {
        if (best->arch == VALINOR_GPU_RDNA4) gpu_fam = "gfx120X";
        else if (best->arch == VALINOR_GPU_RDNA3) gpu_fam = "gfx110X";
        else if (best->arch == VALINOR_GPU_RDNA2) gpu_fam = "gfx103X";
    } else {
        const ValinorGpuTelemetry * best_t = nullptr;
        for (const auto & g : hw_telem_.all_gpus) {
            if (!g.is_amd) continue;
            if (!best_t ||
                (g.is_discrete && !best_t->is_discrete) ||
                (g.is_discrete == best_t->is_discrete && g.vram_total_mib > best_t->vram_total_mib)) {
                best_t = &g;
            }
        }
        if (best_t) {
            uint32_t d = best_t->device_id;
            if (d == 0x7550 || d == 0x7590 || (d >= 0x7550 && d <= 0x75FF)) gpu_fam = "gfx120X";
            else if (d == 0x744C || d == 0x7448 || d == 0x747E || d == 0x7480 || (d >= 0x7440 && d <= 0x74FF)) gpu_fam = "gfx110X";
            else if (d == 0x73AF || d == 0x73BF || d == 0x73DF || d == 0x73EF || d == 0x73FF) gpu_fam = "gfx103X";
        }
    }
    return json {
        { "platform",
#if defined(_WIN32)
            "windows"
#else
            "linux"
#endif
        },
        { "build", {
            { "commit",       valinor_build_git_sha() },
            { "short_commit", valinor_build_git_short_sha() },
            { "date",         valinor_build_date() },
            { "asset_key",    valinor_platform_asset_key() },
        } },
        { "rocm", {
            { "available",        rocm_available_ },
            { "detected_dir",     rocm_detected_dir_ },
            { "error",            rocm_error_ },
            { "gpu_family",       gpu_fam },
            { "download_state",   valinor_update_state_to_json(rocm_dl_state_) },
        } },
        { "hw_banner",      format_hw_banner_locked() },
        { "plan_summary",   format_plan_summary_locked() },
        { "plan_has_ple",   current_plan_.has_ple || current_model_caps_.has_ple_hint },
        { "server_running", server_running_.load() },
        { "phase",          valinor_phase_label(log_state_.phase) },
        { "listening_url",  log_state_.listening_url },
        { "config",         launcher_config_to_json(cfg_) },
        { "model_caps",     model_caps_to_json(current_model_caps_) },
        { "default_vocab_path", (!cfg_.draft_path.empty() && cfg_.draft_path != "__model_default__")
                                ? discover_default_draft_vocab(current_plan_, cfg_.model_path, cfg_.draft_path) : "" },
        { "active_profile", active_profile_ },
        { "profiles",       profile_names_ },
        { "api_keys", {
            { "require_auth",     api_keys_require_auth_ },
            { "auth_active",      is_api_auth_active_locked() },
            { "active_count",     count_active_api_keys_locked() },
            { "total_count",      api_keys_.size() },
            { "active_file_path", get_active_api_key_file_path().u8string() },
        } },
        { "diff", {
            { "has_changes",      diff.has_changes },
            { "can_hot_reload",   diff.can_hot_reload },
            { "requires_restart", diff.requires_restart },
            { "hot_fields",       diff.hot_fields },
            { "cold_fields",      diff.cold_fields },
        } },
    };
}

json ValinorLauncherCore::get_full_state_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_full_state_json_unlocked();
}

json ValinorLauncherCore::get_telemetry_json() {
    std::lock_guard<std::mutex> lk(mu_);
    json gpus = json::array();
    for (const auto & g : hw_telem_.all_gpus) {
        gpus.push_back({
            { "name",           g.name },
            { "vram_used_mib",  g.vram_used_mib },
            { "vram_total_mib", g.vram_total_mib },
            { "vram_pct",       g.vram_pct },
            { "gpu_util_pct",   g.gpu_util_pct },
            { "is_discrete",    g.is_discrete },
            { "is_amd",         g.is_amd },
        });
    }

    const auto now_steady = std::chrono::steady_clock::now();
    json active_reqs = json::array();
    for (const auto & ar : log_state_.active_requests) {
        const double steady_ms = std::chrono::duration<double, std::milli>(now_steady - ar.started_at).count();
        const double elapsed_ms = std::max(ar.elapsed_ms, std::max(0.0, steady_ms));
        active_reqs.push_back({
            { "timestamp",       ar.timestamp },
            { "task_id",         ar.task_id },
            { "slot_id",         ar.slot_id },
            { "phase",           ar.phase },
            { "prompt_tokens",   ar.prompt_tokens },
            { "prompt_total",    ar.prompt_total },
            { "prompt_progress", ar.prompt_progress },
            { "pp_tps",          ar.pp_tps },
            { "pp_tps_est",      ar.pp_tps_est },
            { "gen_tokens",      ar.gen_tokens },
            { "tg_tps",          ar.tg_tps },
            { "elapsed_ms",      elapsed_ms },
            { "has_vision",      ar.has_vision },
            { "vision_images",   ar.vision_images },
        });
    }

    json reqs = json::array();
    for (const auto & r : log_state_.recent_requests) {
        reqs.push_back({
            { "timestamp",      r.timestamp },
            { "prompt_tokens",  r.prompt_tokens },
            { "pp_tps",         r.pp_tps },
            { "gen_tokens",     r.gen_tokens },
            { "tg_tps",         r.tg_tps },
            { "total_ms",       r.total_ms },
            { "has_draft",      r.has_draft },
            { "draft_acc_pct",  r.draft_acc_pct },
            { "draft_mean_len", r.draft_mean_len },
            { "has_vision",     r.has_vision },
            { "vision_images",  r.vision_images },
        });
    }

    auto dq_to_json = [](const std::deque<double> & dq) {
        json a = json::array();
        for (double v : dq) a.push_back(v);
        return a;
    };

    return json {
        { "server_running",  server_running_.load() },
        { "phase",           valinor_phase_label(log_state_.phase) },
        { "listening_url",   log_state_.listening_url },
        { "last_error",      log_state_.last_error },
        { "models_revision", models_revision_ },
        { "models_scanning", models_scanning_ },
        { "inference", {
            { "current_pp_tps",      log_state_.current_pp_tps },
            { "current_tg_tps",      log_state_.current_tg_tps },
            { "is_live_pp",          log_state_.is_live_pp },
            { "is_live_tg",          log_state_.is_live_tg },
            { "live_gen_tokens",     log_state_.live_gen_tokens },
            { "live_prompt_tokens",  log_state_.live_prompt_tokens },
            { "live_prompt_progress",log_state_.live_prompt_progress },
            { "is_live_vision",      log_state_.is_live_vision },
            { "live_vision_images",  log_state_.live_vision_images },
            { "has_draft_stats",     log_state_.has_draft_stats },
            { "last_draft_acc_pct",  log_state_.last_draft_acc_pct },
            { "last_draft_mean_len", log_state_.last_draft_mean_len },
            { "has_moe_stats",       log_state_.has_moe_stats },
            { "moe_hit_pct",         log_state_.moe_hit_pct },
            { "moe_pool_used",       log_state_.moe_pool_used },
            { "moe_pool_cap",        log_state_.moe_pool_cap },
            { "has_arena_info",      log_state_.has_arena_info },
            { "arena_alloc_mib",     log_state_.arena_alloc_mib },
            { "arena_used_mib",      log_state_.arena_used_mib },
            { "arena_pinned_mib",    log_state_.arena_pinned_mib },
            { "pinned_experts_mib",  log_state_.pinned_experts_mib },
            { "arena_slots",         log_state_.arena_slots },
            { "host_moe_mode",       log_state_.host_moe_mode },
        } },
        { "hw", {
            { "cpu_pct",            hw_telem_.cpu_pct },
            { "ram_used_mib",       hw_telem_.ram_used_mib },
            { "ram_total_mib",      hw_telem_.ram_total_mib },
            { "ram_avail_mib",      hw_telem_.ram_avail_mib },
            { "ram_pct",            hw_telem_.ram_pct },
            { "engine_ram_mib",     engine_ram_mib_ },
            { "has_disk",           hw_telem_.has_disk },
            { "disk_read_bps",      hw_telem_.disk_read_bps },
            { "disk_write_bps",     hw_telem_.disk_write_bps },
            { "disk_hot_write_dev", hw_telem_.disk_hot_write_dev },
            { "disk_hot_write_bps", hw_telem_.disk_hot_write_bps },
            { "has_gpu",            hw_telem_.has_gpu },
            { "gpus",               gpus },
            { "history", {
                { "cpu",    dq_to_json(hist_cpu_) },
                { "ram",    dq_to_json(hist_ram_) },
                { "arena",  dq_to_json(hist_arena_) },
                { "vram",   dq_to_json(hist_vram_) },
                { "gpu",    dq_to_json(hist_gpu_) },
                { "disk_r", dq_to_json(hist_disk_r_) },
                { "disk_w", dq_to_json(hist_disk_w_) },
            } },
        } },
        { "active_requests", active_reqs },
        { "recent_requests", reqs },
    };
}

json ValinorLauncherCore::get_logs_json(uint64_t since_seq) {
    std::lock_guard<std::mutex> lk(mu_);
    json arr = json::array();
    uint64_t last_seq = since_seq;
    for (const auto & l : log_lines_) {
        if (l.seq > since_seq) {
            arr.push_back({ { "seq", l.seq }, { "text", l.text } });
            last_seq = l.seq;
        }
    }
    return json {
        { "lines",      arr },
        { "last_seq",   last_seq },
        { "total_kept", log_lines_.size() },
    };
}

json ValinorLauncherCore::get_models_json_unlocked() const {
    json models   = json::array();
    json drafters = json::array();
    json mmprojs  = json::array();
    json vocabs   = json::array();

    const bool has_model = !cfg_.model_path.empty() && current_model_caps_.probed;

    for (const auto & f : local_files_) {
        bool compat = true;
        if (f.kind == "drafter") {
            compat = has_model && valinor_is_drafter_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        } else if (f.kind == "mmproj") {
            compat = has_model && valinor_is_mmproj_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        } else if (f.kind == "vocab") {
            compat = has_model && valinor_is_vocab_compatible(current_model_caps_, cfg_.model_path, f.caps, f.path);
        }
        json item = {
            { "path",         f.path },
            { "display_name", f.display_name },
            { "folder",       f.folder },
            { "kind",         f.kind },
            { "total_bytes",  f.total_bytes },
            { "shard_count",  f.shard_count },
            { "compatible",   compat },
            { "caps",         model_caps_to_json(f.caps) },
        };
        if (f.kind == "drafter")     drafters.push_back(std::move(item));
        else if (f.kind == "mmproj") mmprojs.push_back(std::move(item));
        else if (f.kind == "vocab")  vocabs.push_back(std::move(item));
        else                         models.push_back(std::move(item));
    }
    return json {
        { "models",   models },
        { "drafters", drafters },
        { "mmprojs",  mmprojs },
        { "vocabs",   vocabs },
    };
}

json ValinorLauncherCore::get_models_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return get_models_json_unlocked();
}

json ValinorLauncherCore::get_profiles_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return json { { "active_profile", active_profile_ }, { "profiles", profile_names_ } };
}

json ValinorLauncherCore::get_settings_json() {
    std::lock_guard<std::mutex> lk(mu_);
    return json {
        { "theme",              settings_.theme },
        { "rocm_dir",           settings_.rocm_dir },
        { "rocm_detected_dir",  rocm_detected_dir_ },
        { "rocm_available",     rocm_available_ },
        { "scan_dirs",          settings_.scan_dirs },
        { "update_repo",        settings_.update_repo },
        { "update_channel",     settings_.update_channel },
        { "auto_check_updates", settings_.auto_check_updates },
        { "enable_hot_reload",  settings_.enable_hot_reload },
        { "log_collapsed",      settings_.log_collapsed },
        { "memd_socket",        settings_.memd_socket },
        { "use_memd",           settings_.use_memd },
        { "config_dir",         valinor_get_config_dir() },
        { "data_dir",           valinor_get_data_dir() },
        { "exe_dir",            valinor_get_exe_dir() },
    };
}

json ValinorLauncherCore::get_update_json() {
    std::lock_guard<std::mutex> lk(mu_);
    auto info_copy = update_info_;
    info_copy.can_rollback = valinor_can_rollback();
    if (info_copy.current_commit.empty()) {
        info_copy.current_commit = valinor_build_git_sha();
        info_copy.current_date   = valinor_build_date();
    }
    return json {
        { "info",       valinor_update_info_to_json(info_copy) },
        { "state",      valinor_update_state_to_json(update_state_) },
        { "rocm_state", valinor_update_state_to_json(rocm_dl_state_) },
    };
}

json ValinorLauncherCore::get_cli_preview_json() {
    std::lock_guard<std::mutex> lk(mu_);
    LaunchSpec spec = build_launch_spec_locked(cfg_);
    std::ostringstream oss;
#if defined(_WIN32)
    for (const auto & kv : spec.env_overrides) {
        oss << "$env:" << kv.first << "=\"" << kv.second << "\"; ";
    }
    oss << "& " << quote_cli_arg(spec.server_exe);
#else
    for (const auto & kv : spec.env_overrides) {
        oss << kv.first << "=" << quote_cli_arg(kv.second) << " ";
    }
    oss << quote_cli_arg(spec.server_exe);
#endif
    for (const auto & a : spec.args) {
        oss << " " << quote_cli_arg(a);
    }
    return json { { "cli", oss.str() }, { "server_exe", spec.server_exe }, { "args", spec.args } };
}
