#include "log-parser.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool parse_task_id(const std::string & line, int & out_task) {
    const size_t pos = line.find("| task ");
    if (pos == std::string::npos) {
        return false;
    }
    const char * p = line.c_str() + pos + 7;
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) {
        return false;
    }
    out_task = (int) v;
    return true;
}

static bool extract_double_after(const std::string & s, const char * needle, double & out) {
    const size_t pos = s.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    const char * p = s.c_str() + pos + std::strlen(needle);
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    char * end = nullptr;
    double v = std::strtod(p, &end);
    if (end == p) {
        return false;
    }
    out = v;
    return true;
}

static bool extract_int_after(const std::string & s, const char * needle, int & out) {
    const size_t pos = s.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    const char * p = s.c_str() + pos + std::strlen(needle);
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) {
        return false;
    }
    out = (int) v;
    return true;
}

} // namespace

const char * valinor_phase_label(ValinorServerPhase phase) {
    switch (phase) {
        case ValinorServerPhase::STOPPED:     return "Stopped";
        case ValinorServerPhase::LOADING:     return "Loading Model...";
        case ValinorServerPhase::READY:       return "Ready (Idle)";
        case ValinorServerPhase::PREFILLING:  return "Prefilling";
        case ValinorServerPhase::DECODING:    return "Decoding";
        case ValinorServerPhase::ERROR_STATE: return "Error";
    }
    return "Unknown";
}

void ValinorLogState::reset_for_start() {
    phase                = ValinorServerPhase::LOADING;
    listening_url.clear();
    last_error.clear();
    current_pp_tps       = 0.0;
    current_tg_tps       = 0.0;
    is_live_pp           = false;
    is_live_tg           = false;
    live_gen_tokens      = 0;
    live_prompt_tokens   = 0;
    live_prompt_progress = 0.0;
    has_draft_stats      = false;
    last_draft_acc_pct   = 0.0;
    last_draft_mean_len  = 0.0;
    has_moe_stats        = false;
    moe_hit_pct          = 0.0;
    moe_pool_used        = 0;
    moe_pool_cap         = 0;
    has_pending          = false;
    pending              = ValinorRequestRecord{};
}

void ValinorLogState::mark_stopped() {
    flush_pending();
    phase      = ValinorServerPhase::STOPPED;
    is_live_pp = false;
    is_live_tg = false;
}

bool ValinorLogState::flush_pending() {
    if (!has_pending) {
        return false;
    }
    has_pending = false;
    if (pending.prompt_tokens <= 0 && pending.gen_tokens <= 0) {
        return false;
    }
    // Skip tiny internal warm-up tasks if desired? No, keeping all real tasks is transparent,
    // and warm-up task 0 is informative too; just push to front.
    recent_requests.push_front(pending);
    while (recent_requests.size() > MAX_RECENT_REQUESTS) {
        recent_requests.pop_back();
    }
    pending = ValinorRequestRecord{};
    return true;
}

bool ValinorLogState::feed_line(const std::string & line, const std::string & hhmmss_now) {
    bool changed = false;

    // 1. Server listening / model loaded
    const size_t listen_pos = line.find("listening on http");
    if (listen_pos != std::string::npos) {
        const size_t url_start = line.find("http", listen_pos);
        if (url_start != std::string::npos) {
            size_t url_end = line.find_first_of(" \r\n\t", url_start);
            listening_url = line.substr(url_start, url_end == std::string::npos ? std::string::npos : url_end - url_start);
        }
        if (phase == ValinorServerPhase::LOADING || phase == ValinorServerPhase::STOPPED) {
            phase = ValinorServerPhase::READY;
        }
        changed = true;
    } else if (line.find("llama_server: model loaded") != std::string::npos) {
        if (phase == ValinorServerPhase::LOADING) {
            phase = ValinorServerPhase::READY;
            changed = true;
        }
    }

    // 2. Fatal errors
    if (line.find("exiting due to") != std::string::npos ||
        line.find("failed to load model") != std::string::npos ||
        line.find("error: ") != std::string::npos) {
        last_error = line;
        changed = true;
    }

    // 3. Slot active / release
    if (line.find("launch_slot_") != std::string::npos && line.find("processing task") != std::string::npos) {
        if (flush_pending()) {
            changed = true;
        }
        phase                = ValinorServerPhase::PREFILLING;
        is_live_pp           = true;
        is_live_tg           = false;
        live_gen_tokens      = 0;
        live_prompt_tokens   = 0;
        live_prompt_progress = 0.0;
        return true;
    }

    if (line.find("release:") != std::string::npos && line.find("stop processing") != std::string::npos) {
        flush_pending();
        phase      = ValinorServerPhase::READY;
        is_live_pp = false;
        is_live_tg = false;
        return true;
    }

    // 4. Live mid-request decode heartbeat:
    //    slot print_timing: id 0 | task 351 | n_gen = 365, tg = 120.75 t/s, tg_3s = 121.08 t/s
    if (line.find("n_gen =") != std::string::npos && line.find("tg =") != std::string::npos) {
        int n_gen = 0;
        double tg = 0.0;
        double tg3 = 0.0;
        extract_int_after(line, "n_gen =", n_gen);
        extract_double_after(line, "tg =", tg);
        const bool has_tg3 = extract_double_after(line, "tg_3s =", tg3);
        phase           = ValinorServerPhase::DECODING;
        live_gen_tokens = n_gen;
        current_tg_tps  = (has_tg3 && tg3 > 0.0) ? tg3 : tg;
        is_live_tg      = true;
        is_live_pp      = false;
        return true;
    }

    // 5. Live mid-request prefill heartbeat:
    //    prompt processing, n_tokens = 8192, progress = 0.50, t = 2.10 s / 3900.95 tokens per second
    if (line.find("prompt processing, n_tokens =") != std::string::npos) {
        int n_tok = 0;
        double prog = 0.0;
        double tps = 0.0;
        extract_int_after(line, "n_tokens =", n_tok);
        extract_double_after(line, "progress =", prog);
        const size_t slash = line.find(" s / ");
        if (slash != std::string::npos) {
            extract_double_after(line.substr(slash), " s / ", tps);
        }
        phase                = ValinorServerPhase::PREFILLING;
        live_prompt_tokens   = n_tok;
        live_prompt_progress = prog;
        if (tps > 0.0) {
            current_pp_tps = tps;
        }
        is_live_pp = true;
        is_live_tg = false;
        return true;
    }

    // 6. Completed request summary lines (print_timings)
    if (line.find("prompt eval time =") != std::string::npos) {
        int tid = -1;
        parse_task_id(line, tid);
        if (has_pending && pending.task_id != tid) {
            flush_pending();
        }
        has_pending       = true;
        pending.task_id   = tid;
        pending.timestamp = hhmmss_now;

        double ms = 0.0, ms_per_tok = 0.0, tps = 0.0;
        int toks = 0;
        const size_t eq = line.find("prompt eval time =");
        if (eq != std::string::npos) {
            const char * p = line.c_str() + eq + std::strlen("prompt eval time =");
            if (std::sscanf(p, " %lf ms / %d tokens ( %lf ms per token, %lf tokens per second)",
                            &ms, &toks, &ms_per_tok, &tps) >= 4) {
                pending.prompt_ms     = ms;
                pending.prompt_tokens = toks;
                pending.pp_tps        = tps;
                if (toks > 0 && tps > 0.0) {
                    current_pp_tps = tps;
                    is_live_pp     = false;
                }
            }
        }
        return true;
    }

    if (line.find("eval time =") != std::string::npos && line.find("prompt eval time =") == std::string::npos) {
        int tid = -1;
        parse_task_id(line, tid);
        if (!has_pending) {
            has_pending       = true;
            pending.task_id   = tid;
            pending.timestamp = hhmmss_now;
        }
        double ms = 0.0, ms_per_tok = 0.0, tps = 0.0;
        int toks = 0;
        const size_t eq = line.find("eval time =");
        if (eq != std::string::npos) {
            const char * p = line.c_str() + eq + std::strlen("eval time =");
            if (std::sscanf(p, " %lf ms / %d tokens ( %lf ms per token, %lf tokens per second)",
                            &ms, &toks, &ms_per_tok, &tps) >= 4) {
                pending.gen_ms     = ms;
                pending.gen_tokens = toks;
                pending.tg_tps     = tps;
                if (toks > 0 && tps > 0.0) {
                    current_tg_tps = tps;
                    is_live_tg     = false;
                }
            }
        }
        return true;
    }

    if (line.find("total time =") != std::string::npos) {
        if (has_pending) {
            double ms = 0.0;
            if (extract_double_after(line, "total time =", ms)) {
                pending.total_ms = ms;
            }
        }
        return true;
    }

    if (line.find("draft acceptance =") != std::string::npos) {
        double ratio = 0.0;
        double mean_len = 0.0;
        const bool ok_r = extract_double_after(line, "draft acceptance =", ratio);
        const bool ok_m = extract_double_after(line, "mean len =", mean_len);
        if (ok_r) {
            const double pct = ratio * 100.0;
            has_draft_stats     = true;
            last_draft_acc_pct  = pct;
            last_draft_mean_len = ok_m ? mean_len : 0.0;
            if (has_pending) {
                pending.has_draft      = true;
                pending.draft_acc_pct  = pct;
                pending.draft_mean_len = last_draft_mean_len;
            }
            return true;
        }
    }

    // 7. MoE cache hit rate telemetry:
    //    [mem] gpu ROCm0: free 1767 MiB, kv 786 MiB, pool 5497/5497 experts (10952 MiB), ..., hit 89.1% of ...
    if (line.find("[mem] gpu ") != std::string::npos && line.find("pool ") != std::string::npos) {
        const size_t pool_pos = line.find("pool ");
        int used = 0, cap = 0;
        if (pool_pos != std::string::npos &&
            std::sscanf(line.c_str() + pool_pos, "pool %d/%d experts", &used, &cap) == 2) {
            moe_pool_used = used;
            moe_pool_cap  = cap;
            has_moe_stats = true;
            changed       = true;
        }
        double hit = 0.0;
        if (extract_double_after(line, "hit ", hit)) {
            moe_hit_pct   = hit;
            has_moe_stats = true;
            changed       = true;
        }
    }

    return changed;
}
