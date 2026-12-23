#pragma once

#include "server-http.h"
#include "server-task.h"

#include "json.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct common_params;
struct server_context_meta;

struct server_monitor_client_info {
    std::string client;   // resolved IP (or forwarded IP if via trusted proxy)
    std::string via;      // proxy IP if forwarded
    std::string site;     // Host / X-Forwarded-Host if forwarded
    std::string country;  // CF-IPCountry if present
};

struct server_monitor_slot_start {
    int         slot_id       = 0;
    int         task_id       = 0;
    int32_t     prompt_total  = 0;
    int32_t     cached_tokens = 0;
    int32_t     vision_images = 0;
    uint64_t    moe_hits      = 0;
    uint64_t    moe_probes    = 0;
    server_monitor_client_info client;
};

struct server_monitor_slot_progress {
    int     slot_id          = 0;
    int     task_id          = 0;
    bool    is_decode        = false;
    int32_t prompt_total     = 0;
    int32_t cached_tokens    = 0;
    int32_t prompt_processed = 0;
    int32_t chunk_end        = 0;   // new-token index at end of current in-flight chunk
    int32_t n_decoded        = 0;
    int32_t kv_used          = 0;
    double  chunk_rate_tps   = 0.0; // > 0 when a chunk measurement just completed
    bool    chunk_completed  = false;
    int32_t vision_images    = 0;
};

struct server_monitor_slot_finish {
    int     slot_id           = 0;
    int     task_id           = 0;
    int32_t prompt_total      = 0;
    int32_t reused            = 0;
    int32_t prompt_n          = 0;
    double  prompt_ms         = 0.0;
    bool    has_prompt_timing = false;
    int32_t gen_n             = 0;
    double  gen_ms            = 0.0;
    bool    has_gen_timing    = false;
    int32_t draft_generated   = 0;
    int32_t draft_accepted    = 0;
    uint64_t moe_hits_now     = 0;
    uint64_t moe_probes_now   = 0;
    int32_t n_tokens          = 0;
    int32_t vision_images     = 0;
    bool    truncated         = false;
    bool    cancelled         = false;
};

struct server_monitor_runtime_info {
    std::string model_name;
    std::string model_path;
    int32_t     n_ctx         = 0;
    int32_t     n_parallel    = 1;
    std::string drafter;          // e.g. "DFlash2", "DSpine", "DSpine2", "MTP", or ""
    std::string topology;         // e.g. "Single GPU", "2x GPU TP"
    bool        has_vision    = false;
    int32_t     cache_ram_mib = 0;
    std::string build_info;
    std::vector<std::string> gpu_names;
};

class valinor_monitor {
public:
    valinor_monitor();
    ~valinor_monitor();

    valinor_monitor(const valinor_monitor &) = delete;
    valinor_monitor & operator=(const valinor_monitor &) = delete;

    // Start background ticker/hardware/DNS threads and load persisted data/settings.
    void init(const common_params & params);

    // Stop background threads and flush pending data.
    void stop();

    // Server lifecycle notifications.
    void set_loading(const std::string & model_name, const std::string & model_path);
    void set_ready(const server_monitor_runtime_info & info);
    void set_router_mode(const std::string & build_info);

    // Resolve client IP and trusted reverse-proxy metadata from an incoming HTTP request.
    server_monitor_client_info resolve_client(const server_http_req & req) const;

    // Fast in-process hooks called from the server inference loop.
    void on_slot_start(const server_monitor_slot_start & ev);
    void on_slot_progress(const server_monitor_slot_progress & ev);
    void on_slot_finish(const server_monitor_slot_finish & ev);

    // Push structured internal metrics (called at most ~1 Hz or on request completion).
    void update_metrics(
            const server_metrics & metrics,
            const llama_memory_report & report,
            const server_prompt_cache_stats & pcache_stats);

    // True when at least one browser is actively streaming or recently queried the monitor.
    bool has_active_watchers() const;

    // Register HTTP routes (/api/snapshot, /api/stream, /api/requests, /api/summary,
    // /api/stats, /api/settings, /api/health).
    void register_routes(server_http_context & ctx_http);

    // Helpers for unit tests / programmatic access.
    json get_snapshot(bool include_history = false) const;
    json get_requests(int limit = 50, double before = -1.0) const;
    json get_summary() const;
    json get_stats(const std::string & range) const;
    json get_settings() const;
    json update_settings(const json & changes, std::string & err_out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
