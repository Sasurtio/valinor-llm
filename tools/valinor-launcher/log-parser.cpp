#include "log-parser.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static bool parse_slot_id(const std::string & line, int & out_slot) {
    const size_t pos = line.find("id ");
    if (pos == std::string::npos) {
        return false;
    }
    const char * p = line.c_str() + pos + 3;
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    char * end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) {
        return false;
    }
    out_slot = (int) v;
    return true;
}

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
    is_live_vision       = false;
    live_vision_images   = 0;
    has_draft_stats      = false;
    last_draft_acc_pct   = 0.0;
    last_draft_mean_len  = 0.0;
    has_moe_stats        = false;
    moe_hit_pct          = 0.0;
    moe_pool_used        = 0;
    moe_pool_cap         = 0;
    has_arena_info       = false;
    arena_alloc_mib      = 0;
    arena_used_mib       = 0;
    arena_pinned_mib     = 0;
    pinned_experts_mib   = 0;
    arena_slots          = 0;
    host_moe_mode.clear();
    arena_mib_by_gpu.clear();
    arena_pinned_by_gpu.clear();
    arena_slots_by_gpu.clear();
    has_pending          = false;
    pending              = ValinorRequestRecord{};
    active_requests.clear();
    task_vision_images.clear();
}

void ValinorLogState::mark_stopped() {
    flush_pending();
    active_requests.clear();
    phase              = ValinorServerPhase::STOPPED;
    is_live_pp         = false;
    is_live_tg         = false;
    is_live_vision     = false;
    live_vision_images = 0;
    has_arena_info     = false;
    arena_alloc_mib    = 0;
    arena_used_mib     = 0;
    arena_pinned_mib   = 0;
    pinned_experts_mib = 0;
    arena_slots        = 0;
    host_moe_mode.clear();
    arena_mib_by_gpu.clear();
    arena_pinned_by_gpu.clear();
    arena_slots_by_gpu.clear();
}

bool ValinorLogState::flush_pending() {
    if (!has_pending) {
        return false;
    }
    has_pending = false;
    if (pending.task_id >= 0) {
        task_vision_images.erase(pending.task_id);
    }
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
    auto find_active = [&](int tid, int sid) -> ValinorActiveRequest * {
        if (tid >= 0) {
            for (auto & r : active_requests) {
                if (r.task_id == tid) return &r;
            }
        }
        if (sid >= 0) {
            for (auto & r : active_requests) {
                if (r.slot_id == sid) return &r;
            }
        }
        if (active_requests.size() == 1) {
            return &active_requests.front();
        }
        return nullptr;
    };

    if (line.find("launch_slot_") != std::string::npos && line.find("processing task") != std::string::npos) {
        if (flush_pending()) {
            changed = true;
        }
        int tid = -1;
        int sid = -1;
        int n_img = 0;
        parse_task_id(line, tid);
        parse_slot_id(line, sid);
        extract_int_after(line, "vision_images =", n_img);
        if (n_img < 0) {
            n_img = 0;
        }
        active_requests.erase(
            std::remove_if(active_requests.begin(), active_requests.end(), [&](const ValinorActiveRequest & r) {
                return (tid >= 0 && r.task_id == tid) || (tid < 0 && sid >= 0 && r.slot_id == sid);
            }),
            active_requests.end());
        ValinorActiveRequest ar;
        ar.timestamp     = hhmmss_now;
        ar.task_id       = tid;
        ar.slot_id       = sid;
        ar.phase         = "prefill";
        ar.has_vision    = (n_img > 0);
        ar.vision_images = n_img;
        ar.started_at    = std::chrono::steady_clock::now();
        active_requests.insert(active_requests.begin(), std::move(ar));
        if (active_requests.size() > 32) {
            active_requests.resize(32);
        }

        phase                = ValinorServerPhase::PREFILLING;
        is_live_pp           = true;
        is_live_tg           = false;
        live_gen_tokens      = 0;
        live_prompt_tokens   = 0;
        live_prompt_progress = 0.0;
        is_live_vision       = (n_img > 0);
        live_vision_images   = n_img;
        if (tid >= 0 && n_img > 0) {
            if (task_vision_images.size() >= 64) {
                task_vision_images.clear();
            }
            task_vision_images[tid] = n_img;
        }
        return true;
    }

    if (line.find("release:") != std::string::npos && line.find("stop processing") != std::string::npos) {
        int tid = -1;
        int sid = -1;
        parse_task_id(line, tid);
        parse_slot_id(line, sid);
        if (tid >= 0 || sid >= 0) {
            active_requests.erase(
                std::remove_if(active_requests.begin(), active_requests.end(), [&](const ValinorActiveRequest & r) {
                    if (tid >= 0 && r.task_id == tid) return true;
                    if (tid < 0 && sid >= 0 && r.slot_id == sid) return true;
                    return false;
                }),
                active_requests.end());
        } else {
            active_requests.clear();
        }
        flush_pending();
        if (active_requests.empty()) {
            phase              = ValinorServerPhase::READY;
            is_live_pp         = false;
            is_live_tg         = false;
            is_live_vision     = false;
            live_vision_images = 0;
        } else {
            bool any_dec = false;
            int vis_n = 0;
            for (const auto & r : active_requests) {
                if (r.phase == "decode") any_dec = true;
                if (r.vision_images > vis_n) vis_n = r.vision_images;
            }
            phase              = any_dec ? ValinorServerPhase::DECODING : ValinorServerPhase::PREFILLING;
            is_live_tg         = any_dec;
            is_live_pp         = !any_dec;
            is_live_vision     = (vis_n > 0);
            live_vision_images = vis_n;
        }
        return true;
    }

    // 4. Live mid-request decode heartbeat:
    //    slot print_timing: id 0 | task 351 | n_gen = 365, tg = 120.75 t/s, tg_3s = 121.08 t/s
    if (line.find("n_gen =") != std::string::npos && line.find("tg =") != std::string::npos) {
        int tid = -1, sid = -1;
        parse_task_id(line, tid);
        parse_slot_id(line, sid);
        int n_gen = 0;
        double tg = 0.0;
        double tg3 = 0.0;
        extract_int_after(line, "n_gen =", n_gen);
        extract_double_after(line, "tg =", tg);
        const bool has_tg3 = extract_double_after(line, "tg_3s =", tg3);
        const double eff_tg = (has_tg3 && tg3 > 0.0) ? tg3 : tg;

        ValinorActiveRequest * ar = find_active(tid, sid);
        if (!ar) {
            ValinorActiveRequest created;
            created.timestamp  = hhmmss_now;
            created.task_id    = tid;
            created.slot_id    = sid;
            created.started_at = std::chrono::steady_clock::now();
            active_requests.insert(active_requests.begin(), std::move(created));
            ar = &active_requests.front();
        }
        ar->phase      = "decode";
        ar->gen_tokens = n_gen;
        if (eff_tg > 0.0) {
            ar->tg_tps = eff_tg;
        }

        phase           = ValinorServerPhase::DECODING;
        live_gen_tokens = n_gen;
        current_tg_tps  = eff_tg;
        is_live_tg      = true;
        is_live_pp      = false;
        return true;
    }

    // 5. Live mid-request prefill heartbeat:
    //    prompt processing, n_tokens = 8192, progress = 0.50, t = 2.10 s / 3900.95 tokens per second
    if (line.find("prompt processing, n_tokens =") != std::string::npos) {
        int tid = -1, sid = -1;
        parse_task_id(line, tid);
        parse_slot_id(line, sid);
        int n_tok = 0;
        double prog = 0.0;
        double tps = 0.0;
        extract_int_after(line, "n_tokens =", n_tok);
        extract_double_after(line, "progress =", prog);
        const size_t slash = line.find(" s / ");
        if (slash != std::string::npos) {
            extract_double_after(line.substr(slash), " s / ", tps);
        }

        ValinorActiveRequest * ar = find_active(tid, sid);
        if (!ar) {
            ValinorActiveRequest created;
            created.timestamp  = hhmmss_now;
            created.task_id    = tid;
            created.slot_id    = sid;
            created.started_at = std::chrono::steady_clock::now();
            active_requests.insert(active_requests.begin(), std::move(created));
            ar = &active_requests.front();
        }
        ar->phase           = "prefill";
        ar->prompt_tokens   = n_tok;
        ar->prompt_progress = prog;
        if (tps > 0.0) {
            ar->pp_tps     = tps;
            ar->pp_tps_est = false;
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
        if (tid >= 0) {
            auto it = task_vision_images.find(tid);
            if (it != task_vision_images.end() && it->second > 0) {
                pending.has_vision    = true;
                pending.vision_images = it->second;
            }
        }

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
        if (tid >= 0 && !pending.has_vision) {
            auto it = task_vision_images.find(tid);
            if (it != task_vision_images.end() && it->second > 0) {
                pending.has_vision    = true;
                pending.vision_images = it->second;
            }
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

    if (line.find("vision images =") != std::string::npos) {
        int tid = -1;
        int sid = -1;
        int n_img = 0;
        parse_task_id(line, tid);
        parse_slot_id(line, sid);
        if (extract_int_after(line, "vision images =", n_img) && n_img > 0) {
            if (has_pending && (pending.task_id < 0 || tid < 0 || pending.task_id == tid)) {
                pending.has_vision    = true;
                pending.vision_images = n_img;
            }
            if (auto * ar = find_active(tid, sid)) {
                ar->has_vision    = true;
                ar->vision_images = n_img;
            }
            if (tid >= 0) {
                if (task_vision_images.size() >= 64) {
                    task_vision_images.clear();
                }
                task_vision_images[tid] = n_img;
            }
            return true;
        }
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

    // 7. MoE cache hit rate & live arena usage telemetry:
    //    [mem] gpu ROCm0: free 1767 MiB, kv 786 MiB, pool 5497/5497 experts (10952 MiB), arena 12000/24576 MiB, hit 89.1% of ...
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
        const size_t ar_pos = line.find("arena ");
        if (ar_pos != std::string::npos) {
            unsigned long long ar_used = 0, ar_tot = 0;
            if (std::sscanf(line.c_str() + ar_pos, "arena %llu/%llu MiB", &ar_used, &ar_tot) == 2) {
                arena_used_mib = (uint64_t) ar_used;
                if (ar_tot > 0 || !has_arena_info) {
                    arena_alloc_mib = (uint64_t) ar_tot;
                }
                has_arena_info = true;
                changed        = true;
            }
        }
        double hit = 0.0;
        if (extract_double_after(line, "hit ", hit)) {
            moe_hit_pct   = hit;
            has_moe_stats = true;
            changed       = true;
        }
    }

    // 7b. Valinor Autopilot host RAM mode:
    //    [valinor-auto] plan: single-GPU (ROCm0), host=WIN_PAGE_CACHE (margin 3584 MiB), ...
    if (line.find("[valinor-auto]") != std::string::npos) {
        const size_t hp = line.find("host=");
        if (hp != std::string::npos) {
            const size_t start = hp + 5;
            size_t end = start;
            while (end < line.size() && line[end] != ' ' && line[end] != ',' && line[end] != '(' && line[end] != '\r' && line[end] != '\n') {
                ++end;
            }
            if (end > start) {
                host_moe_mode = line.substr(start, end - start);
                changed       = true;
            }
        }
    }

    // 7c. In-place pinned experts (PIN_ALL / WIN_PAGE_CACHE with pinning):
    //    [moe-cache] CUDA0 pin: 240 expert tensors registered (16384 MiB) in 2.1 s, ...
    if (line.find("[moe-cache]") != std::string::npos && line.find(" pin:") != std::string::npos) {
        const size_t lp = line.find("registered (");
        if (lp != std::string::npos) {
            unsigned long long pin_mib = 0;
            if (std::sscanf(line.c_str() + lp, "registered (%llu MiB)", &pin_mib) == 1 && pin_mib > 0) {
                pinned_experts_mib = (uint64_t) pin_mib;
                changed            = true;
            }
        }
    }

    // 7d. [moe-cache] CUDA%d experts: ...: page cache / registered in place
    if (line.find("[moe-cache]") != std::string::npos && line.find(" experts:") != std::string::npos) {
        if (host_moe_mode.empty()) {
            if (line.find("page cache") != std::string::npos) {
                host_moe_mode = "WIN_PAGE_CACHE";
                changed       = true;
            } else if (line.find("registered in place") != std::string::npos) {
                host_moe_mode = "PIN_ALL";
                changed       = true;
            }
        }
    }

    // 8. Allocated host MoE arena telemetry:
    //    Windows: [moe-cache] CUDA0 arena (Win Direct I/O): 1234 slots (24576 MiB committed, 16384 MiB pinned of 24576 asked, ...
    //    Linux:   [moe-cache] CUDA0 arena: 1234 slots (24576 MiB of 24576 asked, ...
    //    None:    [moe-cache] CUDA0 arena: none / nothing committed / nothing registered / no arena
    if (line.find("[moe-cache]") != std::string::npos && line.find(" arena") != std::string::npos) {
        int gpu_idx = 0;
        extract_int_after(line, "CUDA", gpu_idx);
        auto recompute_arena = [&]() {
            uint64_t tot_alloc = 0, tot_pin = 0;
            int tot_slots = 0;
            for (const auto & kv : arena_mib_by_gpu)    tot_alloc += kv.second;
            for (const auto & kv : arena_pinned_by_gpu) tot_pin   += kv.second;
            for (const auto & kv : arena_slots_by_gpu)  tot_slots += kv.second;
            arena_alloc_mib  = tot_alloc;
            arena_pinned_mib = tot_pin;
            arena_slots      = tot_slots;
            has_arena_info   = true;
            changed          = true;
        };
        const size_t slots_pos = line.find(" slots (");
        if (slots_pos != std::string::npos) {
            int slots = 0;
            unsigned long long committed_mib = 0;
            unsigned long long pinned_mib = 0;
            const size_t colon = line.rfind(':', slots_pos);
            if (colon != std::string::npos) {
                std::sscanf(line.c_str() + colon + 1, " %d slots", &slots);
            }
            const char * paren = line.c_str() + slots_pos + 7; // points to '('
            if (std::sscanf(paren, "(%llu MiB committed, %llu MiB pinned", &committed_mib, &pinned_mib) == 2) {
                arena_mib_by_gpu[gpu_idx]    = (uint64_t) committed_mib;
                arena_pinned_by_gpu[gpu_idx] = (uint64_t) pinned_mib;
                arena_slots_by_gpu[gpu_idx]  = slots > 0 ? slots : 0;
                recompute_arena();
            } else if (std::sscanf(paren, "(%llu MiB of", &committed_mib) == 1) {
                arena_mib_by_gpu[gpu_idx]    = (uint64_t) committed_mib;
                arena_pinned_by_gpu[gpu_idx] = (uint64_t) committed_mib;
                arena_slots_by_gpu[gpu_idx]  = slots > 0 ? slots : 0;
                recompute_arena();
            }
        } else if (line.find("arena: none") != std::string::npos ||
                   line.find("nothing committed") != std::string::npos ||
                   line.find("nothing registered") != std::string::npos ||
                   line.find("no arena") != std::string::npos) {
            arena_mib_by_gpu[gpu_idx]    = 0;
            arena_pinned_by_gpu[gpu_idx] = 0;
            arena_slots_by_gpu[gpu_idx]  = 0;
            recompute_arena();
        }
    }

    return changed;
}
