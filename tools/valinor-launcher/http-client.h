#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <string>

struct ValinorHttpResult {
    bool        ok          = false;
    int         status_code = 0;
    std::string body;
    std::string error;
};

struct ValinorDownloadProgress {
    uint64_t downloaded_bytes = 0;
    uint64_t total_bytes      = 0;
    double   speed_bps        = 0.0;
};

using ValinorProgressFn = std::function<void(const ValinorDownloadProgress &)>;

// Pure C++ SHA-256 (lowercase hex string, 64 chars)
std::string valinor_sha256_bytes(const uint8_t * data, size_t len);
std::string valinor_sha256_file(const std::string & path, std::string & err_out);

// Cross-platform HTTPS/HTTP GET (WinHTTP on Windows, dlopen libcurl / curl CLI on Linux)
ValinorHttpResult valinor_http_get(
    const std::string & url,
    const std::map<std::string, std::string> & headers = {},
    int timeout_sec = 30);

// Streaming file download with automatic resume (.part file), redirect following, and cancellation
bool valinor_http_download(
    const std::string & url,
    const std::string & dest_path,
    const std::map<std::string, std::string> & headers,
    ValinorProgressFn on_progress,
    std::atomic<bool> * cancel_flag,
    std::string & err_out);

// Local HTTP GET / POST JSON helper (for communicating with local llama-server /dev/reconfigure, /health, etc.)
ValinorHttpResult valinor_local_http_request(
    const std::string & method,
    const std::string & host,
    int port,
    const std::string & path,
    const std::string & json_body = "",
    int timeout_sec = 10,
    const std::map<std::string, std::string> & headers = {});
