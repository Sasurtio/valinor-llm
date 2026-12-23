#include "http-client.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#else
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

// ============================================================================
// Pure C++ SHA-256 Implementation (FIPS 180-4)
// ============================================================================
namespace {

struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  data[64];
    size_t   datalen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    Sha256Ctx() {
        state[0] = 0x6a09e667; state[1] = 0xbb67ae85; state[2] = 0x3c6ef372; state[3] = 0xa54ff53a;
        state[4] = 0x510e527f; state[5] = 0x9b05688c; state[6] = 0x1f83d9ab; state[7] = 0x5be0cd19;
    }

    void transform() {
        uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = ((uint32_t) data[i * 4] << 24) | ((uint32_t) data[i * 4 + 1] << 16) |
                   ((uint32_t) data[i * 4 + 2] << 8) | ((uint32_t) data[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * buf, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            data[datalen++] = buf[i];
            if (datalen == 64) {
                transform();
                bitlen += 512;
                datalen = 0;
            }
        }
    }

    std::string final_hex() {
        size_t i = datalen;
        if (datalen < 56) {
            data[i++] = 0x80;
            while (i < 56) data[i++] = 0x00;
        } else {
            data[i++] = 0x80;
            while (i < 64) data[i++] = 0x00;
            transform();
            std::memset(data, 0, 56);
        }
        bitlen += datalen * 8ULL;
        for (int j = 0; j < 8; ++j) {
            data[63 - j] = (uint8_t) ((bitlen >> (j * 8)) & 0xFF);
        }
        transform();

        static const char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int j = 0; j < 8; ++j) {
            for (int b = 0; b < 4; ++b) {
                uint8_t byte = (uint8_t) ((state[j] >> (24 - b * 8)) & 0xFF);
                out[(j * 4 + b) * 2]     = hex[byte >> 4];
                out[(j * 4 + b) * 2 + 1] = hex[byte & 0xF];
            }
        }
        return out;
    }
};

constexpr uint32_t Sha256Ctx::K[64];

} // namespace

std::string valinor_sha256_bytes(const uint8_t * data, size_t len) {
    Sha256Ctx ctx;
    if (data && len > 0) {
        ctx.update(data, len);
    }
    return ctx.final_hex();
}

std::string valinor_sha256_file(const std::string & path, std::string & err_out) {
    std::ifstream ifs(fs::u8path(path), std::ios::binary);
    if (!ifs.is_open()) {
        err_out = "Could not open file for SHA-256: " + path;
        return "";
    }
    Sha256Ctx ctx;
    std::vector<uint8_t> buf(256 * 1024);
    while (ifs) {
        ifs.read((char *) buf.data(), (std::streamsize) buf.size());
        std::streamsize got = ifs.gcount();
        if (got > 0) {
            ctx.update(buf.data(), (size_t) got);
        }
    }
    return ctx.final_hex();
}

// ============================================================================
// Local HTTP Client (via vendored cpp-httplib)
// ============================================================================
ValinorHttpResult valinor_local_http_request(
    const std::string & method,
    const std::string & host,
    int port,
    const std::string & path,
    const std::string & json_body,
    int timeout_sec,
    const std::map<std::string, std::string> & headers) {
    ValinorHttpResult res;
    std::string target_host = host.empty() || host == "0.0.0.0" || host == "::" ? "127.0.0.1" : host;
    httplib::Client cli(target_host, port);
    cli.set_connection_timeout(timeout_sec, 0);
    cli.set_read_timeout(timeout_sec, 0);
    cli.set_write_timeout(timeout_sec, 0);

    httplib::Headers hdrs;
    for (const auto & kv : headers) {
        hdrs.emplace(kv.first, kv.second);
    }

    httplib::Result r = (method == "POST")
        ? cli.Post(path, hdrs, json_body, "application/json")
        : cli.Get(path, hdrs);
    if (!r) {
        res.ok    = false;
        res.error = "Connection failed to " + target_host + ":" + std::to_string(port) + path;
        return res;
    }
    res.status_code = r->status;
    res.body        = r->body;
    res.ok          = (r->status >= 200 && r->status < 300);
    if (!res.ok) {
        res.error = "HTTP " + std::to_string(r->status) + ": " + r->body.substr(0, 240);
    }
    return res;
}

// ============================================================================
// Platform HTTPS Client (WinHTTP on Windows, dlopen libcurl on Linux)
// ============================================================================
#if defined(_WIN32)

namespace {

static std::wstring utf8_to_w(const std::string & s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), nullptr, 0);
    if (n <= 0) return L"";
    std::wstring out((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int) s.size(), out.data(), n);
    return out;
}

struct WinHttpHandle {
    HINTERNET h = nullptr;
    ~WinHttpHandle() { if (h) WinHttpCloseHandle(h); }
    operator HINTERNET() const { return h; }
};

static bool winhttp_open_request(
    const std::string & url,
    const std::map<std::string, std::string> & headers,
    int timeout_sec,
    WinHttpHandle & hSession,
    WinHttpHandle & hConnect,
    WinHttpHandle & hRequest,
    int & status_out,
    uint64_t & content_len_out,
    std::string & err_out) {
    std::wstring wurl = utf8_to_w(url);
    URL_COMPONENTS uc = {};
    uc.dwStructSize = sizeof(uc);
    wchar_t host_buf[512] = {};
    wchar_t path_buf[4096] = {};
    uc.lpszHostName     = host_buf;
    uc.dwHostNameLength = 512;
    uc.lpszUrlPath      = path_buf;
    uc.dwUrlPathLength  = 4096;
    if (!WinHttpCrackUrl(wurl.c_str(), (DWORD) wurl.size(), 0, &uc)) {
        err_out = "Invalid URL: " + url;
        return false;
    }

    hSession.h = WinHttpOpen(L"Valinor-Launcher/1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession.h) {
        err_out = "WinHttpOpen failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    int ms = std::max(5, timeout_sec) * 1000;
    WinHttpSetTimeouts(hSession.h, ms, ms, ms, ms);

    DWORD redir = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession.h, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));

    hConnect.h = WinHttpConnect(hSession.h, host_buf, uc.nPort, 0);
    if (!hConnect.h) {
        err_out = "WinHttpConnect failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    std::wstring path_and_query = path_buf;
    if (uc.lpszExtraInfo && uc.dwExtraInfoLength > 0) {
        path_and_query += std::wstring(uc.lpszExtraInfo, uc.dwExtraInfoLength);
    }
    hRequest.h = WinHttpOpenRequest(hConnect.h, L"GET", path_and_query.c_str(),
        nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest.h) {
        err_out = "WinHttpOpenRequest failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }

    // Ensure automatic redirects keep working even across hosts (e.g. GitHub -> Azure/S3, HF -> CDN)
    WinHttpSetOption(hRequest.h, WINHTTP_OPTION_REDIRECT_POLICY, &redir, sizeof(redir));

    for (const auto & kv : headers) {
        std::wstring hdr = utf8_to_w(kv.first + ": " + kv.second + "\r\n");
        WinHttpAddRequestHeaders(hRequest.h, hdr.c_str(), (DWORD) hdr.size(),
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    if (!WinHttpSendRequest(hRequest.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0)) {
        err_out = "WinHttpSendRequest failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    if (!WinHttpReceiveResponse(hRequest.h, nullptr)) {
        err_out = "WinHttpReceiveResponse failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }

    DWORD status = 0, sz = sizeof(status);
    WinHttpQueryHeaders(hRequest.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
        WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
    status_out = (int) status;

    wchar_t cl_buf[64] = {};
    DWORD cl_sz = sizeof(cl_buf);
    content_len_out = 0;
    if (WinHttpQueryHeaders(hRequest.h, WINHTTP_QUERY_CONTENT_LENGTH,
            WINHTTP_HEADER_NAME_BY_INDEX, cl_buf, &cl_sz, WINHTTP_NO_HEADER_INDEX)) {
        content_len_out = _wcstoui64(cl_buf, nullptr, 10);
    }
    return true;
}

} // namespace

ValinorHttpResult valinor_http_get(
    const std::string & url,
    const std::map<std::string, std::string> & headers,
    int timeout_sec) {
    ValinorHttpResult res;
    WinHttpHandle hSession, hConnect, hRequest;
    uint64_t content_len = 0;
    if (!winhttp_open_request(url, headers, timeout_sec, hSession, hConnect, hRequest,
            res.status_code, content_len, res.error)) {
        return res;
    }

    std::vector<char> chunk(65536);
    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hRequest.h, &avail)) {
            res.error = "WinHttpQueryDataAvailable failed";
            return res;
        }
        if (avail == 0) {
            break;
        }
        if (chunk.size() < avail) {
            chunk.resize(avail);
        }
        DWORD read = 0;
        if (!WinHttpReadData(hRequest.h, chunk.data(), avail, &read)) {
            res.error = "WinHttpReadData failed";
            return res;
        }
        if (read == 0) {
            break;
        }
        res.body.append(chunk.data(), read);
    }

    res.ok = (res.status_code >= 200 && res.status_code < 300);
    if (!res.ok) {
        res.error = "HTTP " + std::to_string(res.status_code);
    }
    return res;
}

bool valinor_http_download(
    const std::string & url,
    const std::string & dest_path,
    const std::map<std::string, std::string> & headers,
    ValinorProgressFn on_progress,
    std::atomic<bool> * cancel_flag,
    std::string & err_out) {
    std::error_code ec;
    fs::path dst = fs::u8path(dest_path);
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    fs::path part = dst;
    part += ".part";

    uint64_t existing = 0;
    if (fs::is_regular_file(part, ec)) {
        existing = fs::file_size(part, ec);
    }

    auto req_headers = headers;
    if (existing > 0) {
        req_headers["Range"] = "bytes=" + std::to_string(existing) + "-";
    }

    WinHttpHandle hSession, hConnect, hRequest;
    int status = 0;
    uint64_t content_len = 0;
    if (!winhttp_open_request(url, req_headers, 60, hSession, hConnect, hRequest, status, content_len, err_out)) {
        return false;
    }

    if (status == 416 && existing > 0) {
        // Already complete or range invalid — retry fresh from 0
        fs::remove(part, ec);
        existing = 0;
        req_headers.erase("Range");
        WinHttpHandle s2, c2, r2;
        if (!winhttp_open_request(url, req_headers, 60, s2, c2, r2, status, content_len, err_out)) {
            return false;
        }
        std::swap(hSession.h, s2.h);
        std::swap(hConnect.h, c2.h);
        std::swap(hRequest.h, r2.h);
    }

    if (status != 200 && status != 206) {
        err_out = "Download failed: HTTP " + std::to_string(status);
        return false;
    }

    const bool resuming = (status == 206 && existing > 0);
    if (!resuming) {
        existing = 0;
    }
    const uint64_t total_bytes = (content_len > 0) ? (existing + content_len) : 0;

    std::ofstream ofs(part, std::ios::binary | (resuming ? (std::ios::app | std::ios::ate) : std::ios::trunc));
    if (!ofs.is_open()) {
        err_out = "Cannot open file for writing: " + part.u8string();
        return false;
    }

    uint64_t downloaded = existing;
    auto t_start = std::chrono::steady_clock::now();
    auto t_last_cb = t_start;
    uint64_t session_bytes = 0;

    std::vector<char> buf(256 * 1024);
    for (;;) {
        if (cancel_flag && cancel_flag->load()) {
            ofs.close();
            err_out = "Download cancelled";
            return false;
        }
        DWORD read = 0;
        if (!WinHttpReadData(hRequest.h, buf.data(), (DWORD) buf.size(), &read)) {
            err_out = "WinHttpReadData failed (" + std::to_string(GetLastError()) + ")";
            return false;
        }
        if (read == 0) {
            break;
        }
        ofs.write(buf.data(), (std::streamsize) read);
        if (!ofs.good()) {
            err_out = "Disk write failed while downloading";
            return false;
        }
        downloaded    += read;
        session_bytes += read;

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - t_last_cb).count();
        if (on_progress && dt >= 0.15) {
            double elapsed = std::max(0.001, std::chrono::duration<double>(now - t_start).count());
            on_progress({ downloaded, total_bytes, (double) session_bytes / elapsed });
            t_last_cb = now;
        }
    }
    ofs.close();

    if (on_progress) {
        double elapsed = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
        on_progress({ downloaded, total_bytes > 0 ? total_bytes : downloaded, (double) session_bytes / elapsed });
    }

    fs::remove(dst, ec);
    fs::rename(part, dst, ec);
    if (ec) {
        err_out = "Failed to finalize downloaded file: " + ec.message();
        return false;
    }
    return true;
}

#else // Linux / POSIX

namespace {

// Minimal dlopen interface to libcurl.so.4 (zero compile-time libcurl-dev dependency!)
using CURL = void;
using CURLcode = int;
struct curl_slist;

constexpr int CURLOPT_URL              = 10002;
constexpr int CURLOPT_WRITEDATA        = 10001;
constexpr int CURLOPT_WRITEFUNCTION    = 20011;
constexpr int CURLOPT_HTTPHEADER       = 10023;
constexpr int CURLOPT_USERAGENT        = 10018;
constexpr int CURLOPT_FOLLOWLOCATION   = 52;
constexpr int CURLOPT_MAXREDIRS        = 68;
constexpr int CURLOPT_CONNECTTIMEOUT   = 78;
constexpr int CURLOPT_TIMEOUT          = 13;
constexpr int CURLOPT_RESUME_FROM_LARGE = 30116;
constexpr int CURLOPT_XFERINFOFUNCTION = 20219;
constexpr int CURLOPT_XFERINFODATA     = 10057;
constexpr int CURLOPT_NOPROGRESS       = 43;
constexpr int CURLINFO_RESPONSE_CODE   = 0x200002;

struct CurlApi {
    void * handle = nullptr;
    CURL * (*easy_init)() = nullptr;
    void   (*easy_cleanup)(CURL *) = nullptr;
    CURLcode (*easy_setopt)(CURL *, int, ...) = nullptr;
    CURLcode (*easy_perform)(CURL *) = nullptr;
    CURLcode (*easy_getinfo)(CURL *, int, ...) = nullptr;
    const char * (*easy_strerror)(CURLcode) = nullptr;
    curl_slist * (*slist_append)(curl_slist *, const char *) = nullptr;
    void (*slist_free_all)(curl_slist *) = nullptr;

    bool load() {
        if (handle) return true;
        for (const char * name : { "libcurl.so.4", "libcurl-gnutls.so.4", "libcurl.so" }) {
            handle = dlopen(name, RTLD_LAZY);
            if (handle) break;
        }
        if (!handle) return false;
        easy_init      = (decltype(easy_init))      dlsym(handle, "curl_easy_init");
        easy_cleanup   = (decltype(easy_cleanup))   dlsym(handle, "curl_easy_cleanup");
        easy_setopt    = (decltype(easy_setopt))    dlsym(handle, "curl_easy_setopt");
        easy_perform   = (decltype(easy_perform))   dlsym(handle, "curl_easy_perform");
        easy_getinfo   = (decltype(easy_getinfo))   dlsym(handle, "curl_easy_getinfo");
        easy_strerror  = (decltype(easy_strerror))  dlsym(handle, "curl_easy_strerror");
        slist_append   = (decltype(slist_append))   dlsym(handle, "curl_slist_append");
        slist_free_all = (decltype(slist_free_all)) dlsym(handle, "curl_slist_free_all");
        return easy_init && easy_cleanup && easy_setopt && easy_perform && easy_getinfo && slist_append && slist_free_all;
    }
};

static CurlApi & get_curl() {
    static CurlApi api;
    api.load();
    return api;
}

static size_t curl_write_str(char * ptr, size_t size, size_t nmemb, void * userdata) {
    auto * s = static_cast<std::string *>(userdata);
    s->append(ptr, size * nmemb);
    return size * nmemb;
}

struct CurlFileCtx {
    std::ofstream * ofs = nullptr;
    std::atomic<bool> * cancel = nullptr;
    uint64_t existing = 0;
    uint64_t session_bytes = 0;
    std::chrono::steady_clock::time_point t_start;
    std::chrono::steady_clock::time_point t_last;
    ValinorProgressFn on_progress;
};

static size_t curl_write_file(char * ptr, size_t size, size_t nmemb, void * userdata) {
    auto * ctx = static_cast<CurlFileCtx *>(userdata);
    if (ctx->cancel && ctx->cancel->load()) {
        return 0;
    }
    size_t n = size * nmemb;
    ctx->ofs->write(ptr, (std::streamsize) n);
    if (!ctx->ofs->good()) {
        return 0;
    }
    ctx->session_bytes += n;
    return n;
}

static int curl_xfer_cb(void * clientp, int64_t dltotal, int64_t dlnow, int64_t, int64_t) {
    auto * ctx = static_cast<CurlFileCtx *>(clientp);
    if (ctx->cancel && ctx->cancel->load()) {
        return 1;
    }
    if (!ctx->on_progress) {
        return 0;
    }
    auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - ctx->t_last).count() >= 0.15) {
        double elapsed = std::max(0.001, std::chrono::duration<double>(now - ctx->t_start).count());
        uint64_t got = ctx->existing + (dlnow > 0 ? (uint64_t) dlnow : 0);
        uint64_t tot = (dltotal > 0) ? (ctx->existing + (uint64_t) dltotal) : 0;
        ctx->on_progress({ got, tot, (double) ctx->session_bytes / elapsed });
        ctx->t_last = now;
    }
    return 0;
}

} // namespace

ValinorHttpResult valinor_http_get(
    const std::string & url,
    const std::map<std::string, std::string> & headers,
    int timeout_sec) {
    ValinorHttpResult res;
    auto & curl = get_curl();
    if (!curl.easy_init) {
        res.error = "libcurl.so.4 not available on this system";
        return res;
    }
    CURL * c = curl.easy_init();
    if (!c) {
        res.error = "curl_easy_init failed";
        return res;
    }
    curl_slist * slist = nullptr;
    for (const auto & kv : headers) {
        std::string h = kv.first + ": " + kv.second;
        slist = curl.slist_append(slist, h.c_str());
    }
    curl.easy_setopt(c, CURLOPT_URL, url.c_str());
    curl.easy_setopt(c, CURLOPT_USERAGENT, "Valinor-Launcher/1.0");
    curl.easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl.easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
    curl.easy_setopt(c, CURLOPT_CONNECTTIMEOUT, (long) std::max(5, timeout_sec));
    curl.easy_setopt(c, CURLOPT_TIMEOUT, (long) std::max(10, timeout_sec));
    curl.easy_setopt(c, CURLOPT_WRITEFUNCTION, (void *) curl_write_str);
    curl.easy_setopt(c, CURLOPT_WRITEDATA, (void *) &res.body);
    if (slist) {
        curl.easy_setopt(c, CURLOPT_HTTPHEADER, slist);
    }

    CURLcode rc = curl.easy_perform(c);
    long code = 0;
    curl.easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    res.status_code = (int) code;
    if (slist) curl.slist_free_all(slist);
    curl.easy_cleanup(c);

    if (rc != 0) {
        res.error = curl.easy_strerror ? curl.easy_strerror(rc) : ("curl error " + std::to_string(rc));
        return res;
    }
    res.ok = (res.status_code >= 200 && res.status_code < 300);
    if (!res.ok) {
        res.error = "HTTP " + std::to_string(res.status_code);
    }
    return res;
}

bool valinor_http_download(
    const std::string & url,
    const std::string & dest_path,
    const std::map<std::string, std::string> & headers,
    ValinorProgressFn on_progress,
    std::atomic<bool> * cancel_flag,
    std::string & err_out) {
    auto & curl = get_curl();
    if (!curl.easy_init) {
        err_out = "libcurl.so.4 not available on this system";
        return false;
    }

    std::error_code ec;
    fs::path dst = fs::path(dest_path);
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
    }
    fs::path part = dst;
    part += ".part";

    uint64_t existing = 0;
    if (fs::is_regular_file(part, ec)) {
        existing = fs::file_size(part, ec);
    }

    auto run_attempt = [&](uint64_t resume_from, long & http_code_out) -> CURLcode {
        std::ofstream ofs(part, std::ios::binary | (resume_from > 0 ? (std::ios::app | std::ios::ate) : std::ios::trunc));
        if (!ofs.is_open()) {
            err_out = "Cannot open file for writing: " + part.string();
            return -1;
        }
        CURL * c = curl.easy_init();
        curl_slist * slist = nullptr;
        for (const auto & kv : headers) {
            std::string h = kv.first + ": " + kv.second;
            slist = curl.slist_append(slist, h.c_str());
        }
        CurlFileCtx ctx;
        ctx.ofs         = &ofs;
        ctx.cancel      = cancel_flag;
        ctx.existing    = resume_from;
        ctx.t_start     = std::chrono::steady_clock::now();
        ctx.t_last      = ctx.t_start;
        ctx.on_progress = on_progress;

        curl.easy_setopt(c, CURLOPT_URL, url.c_str());
        curl.easy_setopt(c, CURLOPT_USERAGENT, "Valinor-Launcher/1.0");
        curl.easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
        curl.easy_setopt(c, CURLOPT_MAXREDIRS, 10L);
        curl.easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
        curl.easy_setopt(c, CURLOPT_WRITEFUNCTION, (void *) curl_write_file);
        curl.easy_setopt(c, CURLOPT_WRITEDATA, (void *) &ctx);
        curl.easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
        curl.easy_setopt(c, CURLOPT_XFERINFOFUNCTION, (void *) curl_xfer_cb);
        curl.easy_setopt(c, CURLOPT_XFERINFODATA, (void *) &ctx);
        if (resume_from > 0) {
            curl.easy_setopt(c, CURLOPT_RESUME_FROM_LARGE, (int64_t) resume_from);
        }
        if (slist) {
            curl.easy_setopt(c, CURLOPT_HTTPHEADER, slist);
        }

        CURLcode rc = curl.easy_perform(c);
        http_code_out = 0;
        curl.easy_getinfo(c, CURLINFO_RESPONSE_CODE, &http_code_out);
        if (slist) curl.slist_free_all(slist);
        curl.easy_cleanup(c);
        ofs.close();

        if (rc == 0 && on_progress) {
            uint64_t final_sz = fs::is_regular_file(part, ec) ? fs::file_size(part, ec) : (resume_from + ctx.session_bytes);
            double elapsed = std::max(0.001, std::chrono::duration<double>(std::chrono::steady_clock::now() - ctx.t_start).count());
            on_progress({ final_sz, final_sz, (double) ctx.session_bytes / elapsed });
        }
        return rc;
    };

    long http_code = 0;
    CURLcode rc = run_attempt(existing, http_code);
    if ((rc != 0 || http_code == 416) && existing > 0 && !(cancel_flag && cancel_flag->load())) {
        fs::remove(part, ec);
        rc = run_attempt(0, http_code);
    }

    if (cancel_flag && cancel_flag->load()) {
        err_out = "Download cancelled";
        return false;
    }
    if (rc != 0) {
        if (err_out.empty()) {
            err_out = curl.easy_strerror ? curl.easy_strerror(rc) : ("curl error " + std::to_string(rc));
        }
        return false;
    }
    if (http_code < 200 || http_code >= 300) {
        err_out = "Download failed: HTTP " + std::to_string(http_code);
        return false;
    }

    fs::remove(dst, ec);
    fs::rename(part, dst, ec);
    if (ec) {
        err_out = "Failed to finalize downloaded file: " + ec.message();
        return false;
    }
    return true;
}

#endif
