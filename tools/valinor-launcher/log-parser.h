#pragma once

#include <cstdint>
#include <deque>
#include <string>

enum class ValinorServerPhase {
    STOPPED = 0,
    LOADING,
    READY,
    PREFILLING,
    DECODING,
    ERROR_STATE,
};

struct ValinorRequestRecord {
    std::string timestamp;      // HH:MM:SS
    int         task_id        = -1;
    int         prompt_tokens  = 0;
    double      prompt_ms      = 0.0;
    double      pp_tps         = 0.0;
    int         gen_tokens     = 0;
    double      gen_ms         = 0.0;
    double      tg_tps         = 0.0;
    double      total_ms       = 0.0;
    bool        has_draft      = false;
    double      draft_acc_pct  = 0.0;
    double      draft_mean_len = 0.0;
};

struct ValinorLogState {
    ValinorServerPhase phase = ValinorServerPhase::STOPPED;

    std::string listening_url;
    std::string last_error;

    // Live / most recent throughput readouts
    double current_pp_tps       = 0.0;
    double current_tg_tps       = 0.0;
    bool   is_live_pp           = false;
    bool   is_live_tg           = false;
    int    live_gen_tokens      = 0;
    int    live_prompt_tokens   = 0;
    double live_prompt_progress = 0.0;

    // Last draft acceptance & MoE cache telemetry
    bool   has_draft_stats      = false;
    double last_draft_acc_pct   = 0.0;
    double last_draft_mean_len  = 0.0;

    bool   has_moe_stats        = false;
    double moe_hit_pct          = 0.0;
    int    moe_pool_used        = 0;
    int    moe_pool_cap         = 0;

    // Recent completed requests (front = newest, max 12)
    std::deque<ValinorRequestRecord> recent_requests;
    static constexpr size_t MAX_RECENT_REQUESTS = 12;

    // Pending request accumulator (while slot print_timing lines arrive)
    bool                has_pending = false;
    ValinorRequestRecord pending;

    // Reset runtime telemetry when starting a new server run
    void reset_for_start();
    void mark_stopped();

    // Feed a single stdout/stderr line from llama-server.
    // Returns true if telemetry/state changed (UI should refresh).
    bool feed_line(const std::string & line, const std::string & hhmmss_now);

    // Flush pending record into recent_requests if populated.
    bool flush_pending();
};

const char * valinor_phase_label(ValinorServerPhase phase);
