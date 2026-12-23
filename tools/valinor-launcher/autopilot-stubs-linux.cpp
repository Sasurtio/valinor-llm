#if !defined(_WIN32)
// Minimal standalone stubs so valinor-launcher on Linux can compile valinor-autopilot.cpp
// against ggml-base ONLY (zero DT_NEEDED on libggml-hip.so / libamdhip64.so.7),
// allowing the launcher GUI & ROCm auto-installer to boot on machines without ROCm installed yet.

#include "common.h"
#include "ggml-backend.h"
#include "log.h"
#include "speculative.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>

void common_set_env(const std::string & name, const std::string & value) {
    setenv(name.c_str(), value.c_str(), 1);
}

std::string common_get_env(const std::string & name) {
    const char * v = std::getenv(name.c_str());
    return v ? std::string(v) : std::string();
}

std::string common_speculative_type_to_str(enum common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2: return "draft-dspine2";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_NGRAM_ADAPTIVE:return "ngram-adaptive";
        default:                                    return "none";
    }
}

int common_log_get_verbosity_thold(void) {
    return 0;
}

bool common_log_get_jsonl(void) {
    return false;
}

struct common_log * common_log_main() {
    return nullptr;
}

void common_log_add(struct common_log *, enum ggml_log_level, const char *, ...) {
    // Launcher only uses valinor_probe_hw/valinor_probe_model/valinor_compute_plan;
    // quiet log stub keeps stdout/stderr clean for CLI commands (--version, --check-update).
}

ggml_backend_dev_t ggml_backend_dev_by_name(const char *) {
    return nullptr;
}

#endif // !defined(_WIN32)
