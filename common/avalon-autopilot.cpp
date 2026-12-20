#include "avalon-autopilot.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

constexpr uint64_t AVALON_MIB = 1024ull * 1024ull;

// Minimum VRAM to distinguish a discrete GPU from an APU/iGPU.
constexpr uint64_t AVALON_MIN_DISCRETE_VRAM_MIB = 8192;
// Minimum free VRAM on a card to participate in Avalon TP/serving.
constexpr uint64_t AVALON_MIN_FREE_VRAM_MIB     = 14336;
// Maximum used VRAM tolerated on a "free" desktop card if free share is < 80%.
constexpr uint64_t AVALON_MAX_DESKTOP_USED_MIB  = 3072;

static bool env_is_set(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

static bool env_truthy(const char * name, bool dflt) {
    const char * v = std::getenv(name);
    if (!v || !v[0]) {
        return dflt;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return true;
}

static void set_env_if_unset(const std::string & name, const std::string & val) {
    if (env_is_set(name.c_str())) {
        return;
    }
    common_set_env(name, val);
}

static bool is_supported_avalon_arch(const std::string & arch) {
    return arch == "qwen4exp" || arch == "nemochonk";
}

static bool parse_u64_file(const std::string & path, uint64_t & out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::string s;
    if (!std::getline(f, s)) {
        return false;
    }
    if (s == "max") {
        return false;
    }
    char * end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str()) {
        return false;
    }
    out = (uint64_t) v;
    return true;
}

static bool read_key_u64_file(const std::string & path, const char * key, uint64_t & out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    const size_t klen = std::strlen(key);
    std::string line;
    while (std::getline(f, line)) {
        if (line.size() > klen && line.compare(0, klen, key) == 0) {
            const char * p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (std::strncmp(p, "max", 3) == 0) {
                return false;
            }
            char * end = nullptr;
            unsigned long long v = std::strtoull(p, &end, 10);
            if (end != p) {
                out = (uint64_t) v;
                return true;
            }
        }
    }
    return false;
}

static std::vector<int> parse_visible_ordinal_list(const char * raw) {
    std::vector<int> out;
    if (!raw || !raw[0]) {
        return out;
    }
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t b = 0;
        while (b < tok.size() && std::isspace((unsigned char) tok[b])) {
            ++b;
        }
        size_t e = tok.size();
        while (e > b && std::isspace((unsigned char) tok[e - 1])) {
            --e;
        }
        if (b >= e) {
            continue;
        }
        char * end = nullptr;
        long idx = std::strtol(tok.c_str() + b, &end, 10);
        if (end != tok.c_str() + b && idx >= 0 && idx < 64) {
            out.push_back((int) idx);
        }
    }
    return out;
}

static bool gguf_read_uint_any(const gguf_context * ctx, const char * key, uint64_t & out) {
    const int64_t k = gguf_find_key(ctx, key);
    if (k < 0) {
        return false;
    }
    switch (gguf_get_kv_type(ctx, k)) {
        case GGUF_TYPE_UINT8:  out = gguf_get_val_u8(ctx, k);  return true;
        case GGUF_TYPE_INT8:   out = (uint64_t) std::max<int8_t>(0, gguf_get_val_i8(ctx, k));   return true;
        case GGUF_TYPE_UINT16: out = gguf_get_val_u16(ctx, k); return true;
        case GGUF_TYPE_INT16:  out = (uint64_t) std::max<int16_t>(0, gguf_get_val_i16(ctx, k)); return true;
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(ctx, k); return true;
        case GGUF_TYPE_INT32:  out = (uint64_t) std::max<int32_t>(0, gguf_get_val_i32(ctx, k)); return true;
        case GGUF_TYPE_UINT64: out = gguf_get_val_u64(ctx, k); return true;
        case GGUF_TYPE_INT64:  out = (uint64_t) std::max<int64_t>(0, gguf_get_val_i64(ctx, k)); return true;
        default: return false;
    }
}

static bool gguf_read_bool_key(const gguf_context * ctx, const char * key, bool & out) {
    const int64_t k = gguf_find_key(ctx, key);
    if (k < 0 || gguf_get_kv_type(ctx, k) != GGUF_TYPE_BOOL) {
        return false;
    }
    out = gguf_get_val_bool(ctx, k);
    return true;
}

static bool gguf_read_str_key(const gguf_context * ctx, const char * key, std::string & out) {
    const int64_t k = gguf_find_key(ctx, key);
    if (k < 0 || gguf_get_kv_type(ctx, k) != GGUF_TYPE_STRING) {
        return false;
    }
    const char * s = gguf_get_val_str(ctx, k);
    if (!s) {
        return false;
    }
    out = s;
    return true;
}

static bool is_expert_tensor_name(const char * name) {
    if (!name) {
        return false;
    }
    return std::strstr(name, "_exps") != nullptr || std::strstr(name, "ffn_exps_packed") != nullptr;
}

static void accumulate_shard_tensors(const gguf_context * ctx, uint64_t & expert_bytes, uint64_t & dense_bytes) {
    const int64_t nt = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        const uint64_t sz = (uint64_t) gguf_get_tensor_size(ctx, i);
        if (is_expert_tensor_name(name)) {
            expert_bytes += sz;
        } else {
            dense_bytes += sz;
        }
    }
}

// Reconstruct shard path from "...-00001-of-00033.gguf" -> shard index (1-based).
static std::string make_shard_path(const std::string & first_path, uint32_t shard_1based, uint32_t split_count) {
    const std::string needle = "-of-";
    const size_t pos = first_path.rfind(needle);
    if (pos == std::string::npos || pos < 6) {
        return "";
    }
    const size_t dash = first_path.rfind('-', pos - 1);
    if (dash == std::string::npos) {
        return "";
    }
    const size_t ext = first_path.rfind(".gguf");
    if (ext == std::string::npos || ext <= pos + needle.size()) {
        return "";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "-%05u-of-%05u", shard_1based, split_count);
    return first_path.substr(0, dash) + buf + first_path.substr(ext);
}

// Validate a Strata/Avalon binary expert ranking header ("STRP", ver 1 or 2, n_layers, n_experts).
static bool validate_ranking_file(const std::string & path, uint32_t block_count, uint32_t expert_count) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    char magic[4] = {};
    uint32_t hdr[5] = {};
    const bool ok_read = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, 4, 5, f) == 5;
    std::fclose(f);
    if (!ok_read || std::memcmp(magic, "STRP", 4) != 0) {
        return false;
    }
    if (hdr[0] != 1 && hdr[0] != 2) {
        return false;
    }
    const uint32_t r_layers  = hdr[1];
    const uint32_t r_experts = hdr[2];
    // Real Avalon/Strata ranking files include the MTP layer (block_count + 1).
    if (r_layers == 0 || (block_count > 0 && r_layers > block_count + 1)) {
        return false;
    }
    if (expert_count > 0 && r_experts != expert_count) {
        return false;
    }
    return true;
}

static std::string to_lower_copy(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static std::string discover_ranking_path(const std::string & model_path, uint32_t block_count, uint32_t expert_count) {
    if (model_path.empty() || expert_count == 0) {
        return "";
    }
    std::error_code ec;
    fs::path mp(model_path);
    fs::path dir = mp.parent_path();
    if (dir.empty()) {
        dir = ".";
    }
    const std::string fname_low = to_lower_copy(mp.filename().string());

    std::vector<fs::path> candidates;
    if (fname_low.find("mxfp4") != std::string::npos) {
        candidates.push_back(dir / "moe-cache-ranking-mxfp4.bin");
    }
    if (fname_low.find("iq3_xxs") != std::string::npos || fname_low.find("iq3xxs") != std::string::npos) {
        candidates.push_back(dir / "moe-cache-ranking-iq3xxs.bin");
    }
    if (fname_low.find("iq4_xs") != std::string::npos || fname_low.find("iq4xs") != std::string::npos) {
        candidates.push_back(dir / "moe-cache-ranking-iq4xs.bin");
    }
    candidates.push_back(dir / "moe-cache-ranking.bin");

    for (const auto & cand : candidates) {
        if (fs::is_regular_file(cand, ec) && validate_ranking_file(cand.string(), block_count, expert_count)) {
            return cand.string();
        }
    }
    return "";
}

static std::string discover_nemochonk_vocab_path(const std::string & model_path, const std::string & draft_path) {
    std::error_code ec;
    std::vector<fs::path> dirs;
    if (!draft_path.empty()) {
        fs::path d = fs::path(draft_path).parent_path();
        if (!d.empty()) {
            dirs.push_back(d);
        }
    }
    if (!model_path.empty()) {
        fs::path d = fs::path(model_path).parent_path();
        if (!d.empty()) {
            dirs.push_back(d);
        }
    }
    for (const auto & dir : dirs) {
        for (const char * name : { "nemochonk-en65k.bin", "draft-vocab.bin" }) {
            fs::path p = dir / name;
            if (fs::is_regular_file(p, ec)) {
                return p.string();
            }
        }
    }
    return "";
}

// Estimate KV cache size per GPU (MiB) at q8_0 K / q4_0 V for Avalon models.
static double estimate_kv_per_rank_mib(const avalon_model_snapshot & model, int32_t n_ctx, bool use_tp) {
    // Empirically measured on CT121 at 262k ctx, ctk=q8_0, ctv=q4_0:
    //   NemoChonk (8 MQA layers + GDN + indexer): ~1150 MiB/GPU under TP=2 (~2100 MiB single GPU)
    //   Qwen3.8   (12 GQA full-attn + 36 GDN + indexer): ~1800 MiB/GPU under TP=2 (~3200 MiB single GPU)
    const double ctx_scale = std::max(0.0625, (double) n_ctx / 262144.0);
    if (model.arch == "nemochonk") {
        return (use_tp ? 1200.0 : 2200.0) * ctx_scale;
    }
    return (use_tp ? 1850.0 : 3300.0) * ctx_scale;
}

static bool arg_matches_flag(const std::string & arg, const char * flag, std::string * eq_val = nullptr) {
    const size_t flen = std::strlen(flag);
    if (arg == flag) {
        return true;
    }
    if (arg.size() > flen + 1 && arg.compare(0, flen, flag) == 0 && arg[flen] == '=') {
        if (eq_val) {
            *eq_val = arg.substr(flen + 1);
        }
        return true;
    }
    return false;
}

static bool flag_in_argv(int argc, char ** argv, std::initializer_list<const char *> flags, std::string * out_val = nullptr) {
    for (int i = 1; i < argc; ++i) {
        if (!argv[i]) {
            continue;
        }
        std::string a(argv[i]);
        for (const char * f : flags) {
            std::string eq;
            if (arg_matches_flag(a, f, &eq)) {
                if (out_val) {
                    if (!eq.empty()) {
                        *out_val = eq;
                    } else if (i + 1 < argc && argv[i + 1]) {
                        *out_val = argv[i + 1];
                    }
                }
                return true;
            }
        }
    }
    return false;
}

} // namespace

const char * avalon_gpu_arch_name(avalon_gpu_arch arch) {
    switch (arch) {
        case AVALON_GPU_RDNA2: return "RDNA2";
        case AVALON_GPU_RDNA3: return "RDNA3";
        case AVALON_GPU_RDNA4: return "RDNA4";
        default:               return "Other";
    }
}

const char * avalon_draft_kind_name(avalon_draft_kind kind) {
    switch (kind) {
        case AVALON_DRAFT_DFLASH2: return "dflash2";
        case AVALON_DRAFT_DSPINE:  return "dspine";
        case AVALON_DRAFT_DSPINE2: return "dspine2";
        case AVALON_DRAFT_MTP:     return "mtp";
        case AVALON_DRAFT_OTHER:   return "draft";
        default:                   return "none";
    }
}

avalon_gpu_arch avalon_classify_gfx_version(uint32_t gfx_target_version) {
    if (gfx_target_version >= 110000 && gfx_target_version < 110100) {
        return AVALON_GPU_RDNA3;
    }
    if (gfx_target_version >= 100300 && gfx_target_version < 100400) {
        return AVALON_GPU_RDNA2;
    }
    if (gfx_target_version >= 120000 && gfx_target_version < 120100) {
        return AVALON_GPU_RDNA4;
    }
    return AVALON_GPU_OTHER;
}

avalon_hw_snapshot avalon_probe_hw() {
    avalon_hw_snapshot hw;

#if defined(__linux__)
    hw.probed = true;

    // 1. Host RAM (/proc/meminfo + cgroup v2 limit, mirroring moe_cache_room_bytes)
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    if (read_key_u64_file("/proc/meminfo", "MemTotal:", mem_total_kb)) {
        hw.ram_total_mib = mem_total_kb / 1024;
    }
    uint64_t room_bytes = UINT64_MAX;
    if (read_key_u64_file("/proc/meminfo", "MemAvailable:", mem_avail_kb)) {
        room_bytes = mem_avail_kb * 1024ull;
    }
    {
        std::ifstream cg("/proc/self/cgroup");
        std::string line;
        while (std::getline(cg, line)) {
            if (line.compare(0, 3, "0::") != 0) {
                continue;
            }
            std::string dir = "/sys/fs/cgroup" + line.substr(3);
            while (dir.size() > std::strlen("/sys/fs/cgroup")) {
                uint64_t limit = 0;
                if (parse_u64_file(dir + "/memory.max", limit)) {
                    uint64_t used = 0;
                    for (const char * key : { "anon ", "shmem ", "kernel " }) {
                        uint64_t b = 0;
                        if (read_key_u64_file(dir + "/memory.stat", key, b)) {
                            used += b;
                        }
                    }
                    const uint64_t cg_room = limit > used ? limit - used : 0;
                    room_bytes = std::min(room_bytes, cg_room);
                }
                const size_t slash = dir.rfind('/');
                if (slash == std::string::npos) {
                    break;
                }
                dir.resize(slash);
            }
        }
    }
    if (room_bytes != UINT64_MAX) {
        hw.ram_avail_mib = room_bytes / AVALON_MIB;
    }

    // 2. KFD topology -> accessible AMD GPUs -> DRM renderD<minor> VRAM stats (zero HIP init)
    struct raw_kfd_node {
        int node_id = 0;
        avalon_gpu_info info;
    };
    std::vector<raw_kfd_node> nodes;

    DIR * dir = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (dir) {
        struct dirent * ent = nullptr;
        while ((ent = readdir(dir)) != nullptr) {
            if (ent->d_name[0] < '0' || ent->d_name[0] > '9') {
                continue;
            }
            const int node_id = std::atoi(ent->d_name);
            const std::string props = std::string("/sys/class/kfd/kfd/topology/nodes/") + ent->d_name + "/properties";

            uint64_t simd_count = 0;
            uint64_t vendor_id  = 0;
            uint64_t gfx_ver    = 0;
            uint64_t render_min = 0;
            if (!read_key_u64_file(props, "simd_count ", simd_count) || simd_count == 0) {
                continue;
            }
            if (!read_key_u64_file(props, "vendor_id ", vendor_id) || vendor_id != 4098) {
                continue; // AMD PCI vendor 0x1002
            }
            if (!read_key_u64_file(props, "gfx_target_version ", gfx_ver) || gfx_ver == 0) {
                continue;
            }
            if (!read_key_u64_file(props, "drm_render_minor ", render_min) || render_min < 128) {
                continue;
            }

            avalon_gpu_info g;
            g.drm_render_minor   = (int) render_min;
            g.gfx_target_version = (uint32_t) gfx_ver;
            g.arch               = avalon_classify_gfx_version(g.gfx_target_version);

            // Container passthrough guard: KFD lists all host GPUs inside LXC even when only
            // one /dev/dri/renderD* node is bound into the container.
            const std::string dev_node = "/dev/dri/renderD" + std::to_string(g.drm_render_minor);
            g.render_accessible = (access(dev_node.c_str(), R_OK | W_OK) == 0);
            if (!g.render_accessible) {
                continue;
            }

            const std::string sys_dev = "/sys/class/drm/renderD" + std::to_string(g.drm_render_minor) + "/device";
            uint64_t vram_total = 0;
            uint64_t vram_used  = 0;
            if (parse_u64_file(sys_dev + "/mem_info_vram_total", vram_total)) {
                g.vram_total_mib = vram_total / AVALON_MIB;
            }
            if (parse_u64_file(sys_dev + "/mem_info_vram_used", vram_used)) {
                g.vram_used_mib = vram_used / AVALON_MIB;
            }
            g.vram_free_mib = g.vram_total_mib > g.vram_used_mib ? (g.vram_total_mib - g.vram_used_mib) : 0;
            g.is_discrete   = g.vram_total_mib >= AVALON_MIN_DISCRETE_VRAM_MIB;
            g.is_free       = g.is_discrete && g.render_accessible &&
                              g.vram_free_mib >= AVALON_MIN_FREE_VRAM_MIB &&
                              (g.vram_used_mib <= AVALON_MAX_DESKTOP_USED_MIB ||
                               g.vram_free_mib * 5 >= g.vram_total_mib * 4);

            nodes.push_back({ node_id, g });
        }
        closedir(dir);
    }

    std::sort(nodes.begin(), nodes.end(), [](const raw_kfd_node & a, const raw_kfd_node & b) {
        return a.node_id < b.node_id;
    });

    std::vector<avalon_gpu_info> all_gpus;
    all_gpus.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i].info.kfd_index = (int) i;
        all_gpus.push_back(nodes[i].info);
    }

    // Respect HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES if explicitly set.
    const char * vis_env = std::getenv("HIP_VISIBLE_DEVICES");
    if (!vis_env || !vis_env[0]) {
        vis_env = std::getenv("ROCR_VISIBLE_DEVICES");
    }
    if (!vis_env || !vis_env[0]) {
        vis_env = std::getenv("CUDA_VISIBLE_DEVICES");
    }

    if (vis_env && vis_env[0]) {
        hw.hip_visible_explicit = true;
        const std::vector<int> list = parse_visible_ordinal_list(vis_env);
        int ord = 0;
        for (int idx : list) {
            if (idx >= 0 && idx < (int) all_gpus.size()) {
                avalon_gpu_info g = all_gpus[(size_t) idx];
                g.rocm_ordinal = ord++;
                hw.gpus.push_back(g);
            }
        }
    } else {
        for (size_t i = 0; i < all_gpus.size(); ++i) {
            all_gpus[i].rocm_ordinal = (int) i;
            hw.gpus.push_back(all_gpus[i]);
        }
    }
#endif

    return hw;
}

avalon_model_snapshot avalon_probe_model(const std::string & model_path, const std::string & draft_path) {
    avalon_model_snapshot m;
    m.path       = model_path;
    m.draft_path = draft_path;

    if (model_path.empty()) {
        return m;
    }

    gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
    gguf_context * ctx = gguf_init_from_file(model_path.c_str(), gp);
    if (!ctx) {
        return m;
    }
    m.probed = true;

    gguf_read_str_key(ctx, "general.architecture", m.arch);

    uint64_t val = 0;
    if (!m.arch.empty()) {
        if (gguf_read_uint_any(ctx, (m.arch + ".block_count").c_str(), val)) {
            m.block_count = (uint32_t) val;
        }
        if (gguf_read_uint_any(ctx, (m.arch + ".expert_count").c_str(), val)) {
            m.expert_count = (uint32_t) val;
        }
    }
    if (gguf_read_uint_any(ctx, "split.count", val) && val >= 1 && val <= 1024) {
        m.split_count = (uint32_t) val;
    }

    accumulate_shard_tensors(ctx, m.expert_bytes, m.dense_bytes);
    gguf_free(ctx);

    // For sharded GGUF files, peek remaining shard headers (no_alloc, header-only).
    if (m.split_count > 1) {
        for (uint32_t s = 2; s <= m.split_count; ++s) {
            const std::string sp = make_shard_path(model_path, s, m.split_count);
            if (sp.empty()) {
                break;
            }
            gguf_context * sctx = gguf_init_from_file(sp.c_str(), gp);
            if (!sctx) {
                continue;
            }
            accumulate_shard_tensors(sctx, m.expert_bytes, m.dense_bytes);
            gguf_free(sctx);
        }
    }

    m.total_bytes = m.expert_bytes + m.dense_bytes;

    // Fallback if tensor table sum came up 0 (unexpected malformed metadata)
    if (m.total_bytes == 0) {
        std::error_code ec;
        if (fs::is_regular_file(model_path, ec)) {
            m.total_bytes = (uint64_t) fs::file_size(model_path, ec);
        }
    }

    // Companion expert ranking auto-discovery
    if (is_supported_avalon_arch(m.arch)) {
        m.discovered_ranking_path = discover_ranking_path(model_path, m.block_count, m.expert_count);
    }

    // Peek optional draft model GGUF header
    if (!draft_path.empty()) {
        std::error_code ec;
        if (fs::is_regular_file(draft_path, ec)) {
            m.draft_bytes = (uint64_t) fs::file_size(draft_path, ec);
        }
        gguf_context * dctx = gguf_init_from_file(draft_path.c_str(), gp);
        if (dctx) {
            std::string darch;
            gguf_read_str_key(dctx, "general.architecture", darch);
            if (darch == "dspine2" || gguf_find_key(dctx, "dspine2.block_count") >= 0) {
                m.draft_kind = AVALON_DRAFT_DSPINE2;
            } else if (darch == "dflash") {
                bool causal = false;
                if (gguf_read_bool_key(dctx, "dflash.attention.causal", causal) && causal) {
                    m.draft_kind = AVALON_DRAFT_DSPINE;
                } else {
                    m.draft_kind = AVALON_DRAFT_DFLASH2;
                }
            } else if (!darch.empty()) {
                uint64_t nextn = 0;
                if (gguf_read_uint_any(dctx, (darch + ".nextn_predict_layers").c_str(), nextn) && nextn > 0) {
                    m.draft_kind = AVALON_DRAFT_MTP;
                } else {
                    m.draft_kind = AVALON_DRAFT_OTHER;
                }
            } else {
                m.draft_kind = AVALON_DRAFT_OTHER;
            }
            gguf_free(dctx);
        }
        if (m.arch == "nemochonk") {
            m.discovered_draft_vocab_path = discover_nemochonk_vocab_path(model_path, draft_path);
        }
    }

    return m;
}

avalon_user_overrides avalon_parse_overrides(int argc, char ** argv) {
    avalon_user_overrides ov;

    if (flag_in_argv(argc, argv, { "-h", "--help", "--version", "--list-devices" })) {
        ov.skip_for_meta_cmd = true;
    }

    // --avalon-auto <on|off>, --no-avalon-auto, AVALON_AUTO=0
    ov.auto_disabled = !env_truthy("AVALON_AUTO", true);
    std::string auto_val;
    if (flag_in_argv(argc, argv, { "--avalon-auto" }, &auto_val)) {
        const std::string low = to_lower_copy(auto_val);
        ov.auto_disabled = (low == "0" || low == "off" || low == "false" || low == "no");
    }
    if (flag_in_argv(argc, argv, { "--no-avalon-auto" })) {
        ov.auto_disabled = true;
    }
    if (flag_in_argv(argc, argv, { "--avalon-auto-dry-run" })) {
        ov.dry_run = true;
    }

    // Model and draft paths (CLI > env)
    if (!flag_in_argv(argc, argv, { "-m", "--model" }, &ov.model_path)) {
        ov.model_path = common_get_env("LLAMA_ARG_MODEL");
    }
    if (!flag_in_argv(argc, argv, { "-md", "--model-draft", "--spec-draft-model" }, &ov.draft_path)) {
        ov.draft_path = common_get_env("LLAMA_ARG_SPEC_DRAFT_MODEL");
    }

    // Explicit TP env
    if (env_is_set("LLAMA_TP")) {
        ov.tp_explicit = true;
        ov.tp_value    = (std::atoi(std::getenv("LLAMA_TP")) != 0);
    }

    ov.device_explicit     = flag_in_argv(argc, argv, { "-dev", "--device" }) || env_is_set("LLAMA_ARG_DEVICE");
    ov.split_mode_explicit = flag_in_argv(argc, argv, { "-sm", "--split-mode" }) || env_is_set("LLAMA_ARG_SPLIT_MODE");
    ov.main_gpu_explicit   = flag_in_argv(argc, argv, { "-mg", "--main-gpu" }) || env_is_set("LLAMA_ARG_MAIN_GPU");
    ov.ngl_explicit        = flag_in_argv(argc, argv, { "-ngl", "--gpu-layers", "--n-gpu-layers" }) || env_is_set("LLAMA_ARG_N_GPU_LAYERS");
    ov.cmoe_explicit       = flag_in_argv(argc, argv, { "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe", "-ot", "--override-tensor" }) ||
                             env_is_set("LLAMA_ARG_CPU_MOE") || env_is_set("LLAMA_ARG_N_CPU_MOE");

    std::string ctx_str;
    if (flag_in_argv(argc, argv, { "-c", "--ctx-size" }, &ctx_str)) {
        ov.ctx_explicit = true;
        ov.ctx_value    = std::atoi(ctx_str.c_str());
    } else if (env_is_set("LLAMA_ARG_CTX_SIZE")) {
        ov.ctx_explicit = true;
        ov.ctx_value    = std::atoi(std::getenv("LLAMA_ARG_CTX_SIZE"));
    }

    ov.batch_explicit     = flag_in_argv(argc, argv, { "-b", "--batch-size" }) || env_is_set("LLAMA_ARG_BATCH");
    ov.ubatch_explicit    = flag_in_argv(argc, argv, { "-ub", "--ubatch-size" }) || env_is_set("LLAMA_ARG_UBATCH");
    ov.fa_explicit        = flag_in_argv(argc, argv, { "-fa", "--flash-attn" }) || env_is_set("LLAMA_ARG_FLASH_ATTN");
    ov.ctk_explicit       = flag_in_argv(argc, argv, { "-ctk", "--cache-type-k" }) || env_is_set("LLAMA_ARG_CACHE_TYPE_K");
    ov.ctv_explicit       = flag_in_argv(argc, argv, { "-ctv", "--cache-type-v" }) || env_is_set("LLAMA_ARG_CACHE_TYPE_V");
    ov.parallel_explicit  = flag_in_argv(argc, argv, { "-np", "--parallel" }) || env_is_set("LLAMA_ARG_N_PARALLEL");
    ov.jinja_explicit     = flag_in_argv(argc, argv, { "--jinja", "--no-jinja" }) || env_is_set("LLAMA_ARG_JINJA");
    ov.cache_ram_explicit = flag_in_argv(argc, argv, { "-cram", "--cache-ram" }) || env_is_set("LLAMA_ARG_CACHE_RAM");
    ov.ctx_checkpoints_explicit  = flag_in_argv(argc, argv, { "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints" }) || env_is_set("LLAMA_ARG_CTX_CHECKPOINTS");
    ov.park_checkpoints_explicit = flag_in_argv(argc, argv, { "--cache-ram-park-checkpoints" }) || env_is_set("LLAMA_ARG_CACHE_RAM_PARK_CHECKPOINTS");
    ov.moe_tail_skip_explicit    = flag_in_argv(argc, argv, { "--moe-tail-skip" }) || env_is_set("LLAMA_ARG_MOE_TAIL_SKIP") || env_is_set("GGML_CUDA_MOE_TAIL_SKIP");

    ov.spec_type_explicit   = flag_in_argv(argc, argv, { "--spec-type" }) || env_is_set("LLAMA_ARG_SPEC_TYPE");
    ov.spec_n_max_explicit  = flag_in_argv(argc, argv, { "--spec-draft-n-max", "--draft-max", "--draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_MAX");
    ov.spec_n_min_explicit  = flag_in_argv(argc, argv, { "--spec-draft-n-min", "--draft-min" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_MIN");
    ov.spec_p_min_explicit  = flag_in_argv(argc, argv, { "--spec-draft-p-min", "--draft-p-min" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_P_MIN");
    ov.spec_vocab_explicit  = flag_in_argv(argc, argv, { "--spec-draft-vocab" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_VOCAB");
    ov.spec_ubatch_explicit = flag_in_argv(argc, argv, { "-ubd", "--spec-draft-ubatch-size", "--ubatch-size-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_UBATCH");
    ov.spec_ctk_explicit    = flag_in_argv(argc, argv, { "-ctkd", "--spec-draft-cache-type-k", "--cache-type-k-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K");
    ov.spec_ctv_explicit    = flag_in_argv(argc, argv, { "-ctvd", "--spec-draft-cache-type-v", "--cache-type-v-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V");

    ov.preload_env_explicit      = env_is_set("GGML_CUDA_MOE_CACHE_PRELOAD") || env_is_set("GGML_CUDA_MOE_CACHE_RANKING_PRELOAD");
    ov.pct0_env_explicit         = env_is_set("GGML_TP_EXPERT_PCT0");
    ov.margin_env_explicit       = env_is_set("GGML_CUDA_MOE_ARENA_MARGIN_MB");
    ov.reserve_env_explicit      = env_is_set("GGML_CUDA_MOE_CACHE_RESERVE_MB");
    ov.shexp_stream_env_explicit = env_is_set("GGML_CUDA_MOE_SHEXP_STREAM");
    ov.hw_queues_env_explicit    = env_is_set("GPU_MAX_HW_QUEUES");
    ov.dflash_env_explicit       = env_is_set("LLAMA_DFLASH_NT") || env_is_set("LLAMA_DFLASH_HEAD_Q4") ||
                                   env_is_set("LLAMA_DFLASH_CONF") || env_is_set("LLAMA_DFLASH_FULL_WINDOW");

    return ov;
}

avalon_plan avalon_compute_plan(
        const avalon_hw_snapshot    & hw,
        const avalon_model_snapshot & model,
        const avalon_user_overrides & ov) {
    avalon_plan plan;
    plan.hw    = hw;
    plan.model = model;

    if (ov.skip_for_meta_cmd) {
        plan.skip_reason = "meta command";
        return plan;
    }
    if (ov.auto_disabled) {
        plan.skip_reason = "disabled by user (--avalon-auto=off / AVALON_AUTO=0)";
        return plan;
    }
    if (!hw.probed || hw.gpus.empty()) {
        plan.skip_reason = "no accessible AMD ROCm GPUs detected via KFD/DRM sysfs";
        return plan;
    }
    if (!model.probed || !is_supported_avalon_arch(model.arch)) {
        plan.skip_reason = model.arch.empty()
            ? "no model specified or unreadable GGUF header"
            : ("non-Avalon architecture (" + model.arch + ")");
        return plan;
    }

    // Collect free discrete AMD GPUs (and track busy discrete GPUs for diagnostics).
    std::vector<avalon_gpu_info> free_dgpus;
    std::vector<avalon_gpu_info> all_dgpus;
    bool has_igpu = false;
    for (const auto & g : hw.gpus) {
        if (!g.is_discrete) {
            has_igpu = true;
            continue;
        }
        all_dgpus.push_back(g);
        if (g.is_free) {
            free_dgpus.push_back(g);
        }
    }

    if (free_dgpus.empty()) {
        if (!all_dgpus.empty()) {
            plan.skip_reason = "discrete AMD GPU(s) detected, but none have >= 14 GiB free VRAM";
        } else {
            plan.skip_reason = "no discrete AMD GPU (>= 8 GiB VRAM) detected";
        }
        return plan;
    }

    plan.active = true;

    // -------------------------------------------------------------------------
    // 1. GPU selection & TP=2 vs single-GPU topology
    // -------------------------------------------------------------------------
    const bool user_blocked_tp = (ov.tp_explicit && !ov.tp_value) ||
                                 ov.split_mode_explicit ||
                                 ov.main_gpu_explicit ||
                                 ov.device_explicit;

    // Find a compatible pair of free discrete GPUs (matching RDNA generation: RDNA3+RDNA3 or RDNA2+RDNA2).
    int pair_a = -1;
    int pair_b = -1;
    for (size_t i = 0; i < free_dgpus.size() && pair_a < 0; ++i) {
        if (free_dgpus[i].arch != AVALON_GPU_RDNA3 && free_dgpus[i].arch != AVALON_GPU_RDNA2) {
            continue;
        }
        for (size_t j = i + 1; j < free_dgpus.size(); ++j) {
            if (free_dgpus[j].arch == free_dgpus[i].arch) {
                pair_a = (int) i;
                pair_b = (int) j;
                break;
            }
        }
    }

    const bool can_tp = (pair_a >= 0 && pair_b >= 0);
    plan.use_tp = can_tp && !user_blocked_tp;

    avalon_gpu_info gpu0 = free_dgpus[0];
    avalon_gpu_info gpu1;
    bool has_gpu1 = false;

    if (plan.use_tp) {
        gpu0 = free_dgpus[(size_t) pair_a];
        gpu1 = free_dgpus[(size_t) pair_b];
        has_gpu1 = true;

        // Mixed-VRAM pair (e.g. 7900 XT 20 GiB + 7900 XTX 24 GiB): when the user did NOT pin
        // HIP_VISIBLE_DEVICES, place the card with more free VRAM on rank 0 (hosts draft + head).
        if (!hw.hip_visible_explicit && gpu1.vram_free_mib > gpu0.vram_free_mib + 1024) {
            std::swap(gpu0, gpu1);
        }

        plan.selected_kfd_indices = { gpu0.kfd_index, gpu1.kfd_index };

        // Set HIP_VISIBLE_DEVICES if we need to hide an iGPU, skip busy cards, or reorder mixed VRAM.
        const bool need_hip_vis = !hw.hip_visible_explicit &&
                                  (has_igpu ||
                                   hw.gpus.size() != 2 ||
                                   gpu0.kfd_index != 0 ||
                                   gpu1.kfd_index != 1);
        if (need_hip_vis) {
            plan.set_hip_visible   = true;
            plan.hip_visible_value = std::to_string(gpu0.kfd_index) + "," + std::to_string(gpu1.kfd_index);
        }

        if (!ov.device_explicit) {
            plan.device_name = "ROCm0";
        }
    } else {
        // Single GPU: pick the free discrete GPU with the largest free VRAM (or first if user pinned HIP_VISIBLE_DEVICES).
        if (!hw.hip_visible_explicit) {
            auto best = std::max_element(free_dgpus.begin(), free_dgpus.end(),
                [](const avalon_gpu_info & a, const avalon_gpu_info & b) {
                    return a.vram_free_mib < b.vram_free_mib;
                });
            gpu0 = *best;
            if (has_igpu || all_dgpus.size() > 1) {
                plan.set_hip_visible   = true;
                plan.hip_visible_value = std::to_string(gpu0.kfd_index);
            }
        } else {
            gpu0 = free_dgpus[0];
        }
        plan.selected_kfd_indices = { gpu0.kfd_index };
        if (!ov.device_explicit && !ov.split_mode_explicit && !ov.main_gpu_explicit) {
            plan.device_name = "ROCm" + std::to_string(plan.set_hip_visible ? 0 : std::max(0, gpu0.rocm_ordinal));
        }

        if (all_dgpus.size() >= 2 && free_dgpus.size() == 1 && !user_blocked_tp) {
            plan.warnings.push_back("second discrete GPU is busy (< 14 GiB free VRAM); falling back to single-GPU mode");
        }
    }

    const avalon_gpu_arch active_arch = gpu0.arch;
    const uint64_t min_free_vram_mib = has_gpu1
        ? std::min(gpu0.vram_free_mib, gpu1.vram_free_mib)
        : gpu0.vram_free_mib;

    // -------------------------------------------------------------------------
    // 2. Context size, VRAM reserve, and asymmetric TP expert split (pct0)
    // -------------------------------------------------------------------------
    const bool is_nemochonk = (model.arch == "nemochonk");
    const bool is_qwen4exp  = (model.arch == "qwen4exp");
    const bool is_qwen38    = is_qwen4exp && (model.expert_count == 0 || model.expert_count >= 512);

    if (!ov.ctx_explicit) {
        if (min_free_vram_mib >= 18432) {
            plan.n_ctx = 262144;
        } else if (min_free_vram_mib >= 14336) {
            plan.n_ctx = 131072;
        } else {
            plan.n_ctx = 65536;
        }
    } else {
        plan.n_ctx = ov.ctx_value > 0 ? ov.ctx_value : 262144;
    }

    plan.cache_reserve_mib = is_nemochonk ? 768 : 1024;

    if (plan.use_tp) {
        // Estimate free VRAM slab per card after dense weights, KV cache, scratch, reserve, and rank-0 draft.
        const double dense_mib       = (double) model.dense_bytes / (double) AVALON_MIB;
        const double dense_rank_mib  = (dense_mib > 0.0 ? dense_mib : (is_nemochonk ? 4400.0 : 5200.0)) * 0.60;
        const double kv_rank_mib     = estimate_kv_per_rank_mib(model, plan.n_ctx, true);
        const double scratch_mib     = 1536.0;
        double draft_rank0_mib       = 0.0;
        if (model.draft_kind != AVALON_DRAFT_NONE) {
            const double df_file_mib = (double) model.draft_bytes / (double) AVALON_MIB;
            draft_rank0_mib = std::max(1024.0, df_file_mib + 512.0);
        }

        const double slab0 = std::max(1024.0, (double) gpu0.vram_free_mib - dense_rank_mib - kv_rank_mib - scratch_mib - (double) plan.cache_reserve_mib - draft_rank0_mib);
        const double slab1 = std::max(1024.0, (double) gpu1.vram_free_mib - dense_rank_mib - kv_rank_mib - scratch_mib - (double) plan.cache_reserve_mib);
        plan.tp_expert_pct0 = std::clamp((int) std::lround(100.0 * slab0 / (slab0 + slab1)), 35, 65);
    }

    // -------------------------------------------------------------------------
    // 3. RAM-aware host tier sizing (arena margin + prompt cache)
    // -------------------------------------------------------------------------
    const int64_t avail_mib  = (int64_t) hw.ram_avail_mib;
    const int64_t expert_mib = (int64_t) (model.expert_bytes / AVALON_MIB);

    int64_t margin_mib = 4096;
    if (avail_mib >= 96 * 1024) {
        margin_mib = 10240;
    } else if (avail_mib >= 48 * 1024) {
        margin_mib = 4096;
        // If experts barely miss PIN_ALL at 4096 MiB margin on a 64 GB host but fit at 3072 MiB,
        // nudge margin to 3072 to avoid spilling into partial arena SSD streaming.
        if (expert_mib > 0 && expert_mib > avail_mib - 4096 && expert_mib <= avail_mib - 3072) {
            margin_mib = 3072;
        }
    } else {
        margin_mib = 2048;
    }
    plan.arena_margin_mib = margin_mib;

    const int64_t ram_room_mib = avail_mib > margin_mib ? (avail_mib - margin_mib) : 0;
    const int64_t headroom_mib = ram_room_mib - expert_mib;

    plan.partial_arena_expected = (avail_mib > 0 && expert_mib > 0 && expert_mib > ram_room_mib);
    plan.host_tier_desc         = plan.partial_arena_expected ? "PARTIAL_ARENA" : "PIN_ALL";

    if (avail_mib > 0) {
        if (headroom_mib >= 40 * 1024) {
            plan.cache_ram_mib = 16384;
        } else if (headroom_mib >= 24 * 1024) {
            plan.cache_ram_mib = 10240;
        } else if (headroom_mib >= 8 * 1024) {
            plan.cache_ram_mib = (int32_t) std::min<int64_t>(4096, headroom_mib / 2);
        } else {
            plan.cache_ram_mib = 0; // protect partial host arena from prompt-cache RAM pressure
        }
    } else {
        plan.cache_ram_mib = 4096;
    }

    if (plan.partial_arena_expected) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                "experts (%.1f GiB) exceed available RAM room (%.1f GiB after %lld MiB margin): "
                "using partial host arena with --cache-ram 0 (cold experts stream from SSD)",
                (double) expert_mib / 1024.0, (double) ram_room_mib / 1024.0, (long long) margin_mib);
        plan.warnings.push_back(buf);
    }

    // -------------------------------------------------------------------------
    // 4. Model-specific CLI defaults & env vars
    // -------------------------------------------------------------------------
    plan.n_gpu_layers   = 99;
    plan.set_flash_attn = true;
    plan.set_kv_q8_q4   = true;
    plan.set_jinja      = true;
    plan.set_parallel_1 = true;

    if (is_nemochonk) {
        plan.add_cpu_moe = true;
        if (headroom_mib >= 16 * 1024 && expert_mib >= 40 * 1024) {
            plan.n_batch  = 4096;
            plan.n_ubatch = 4096;
        } else {
            plan.n_batch  = 2048;
            plan.n_ubatch = 2048;
        }
    } else if (is_qwen4exp) {
        plan.add_cpu_moe = true;
        if (plan.partial_arena_expected || (avail_mib > 0 && avail_mib < 48 * 1024)) {
            plan.n_batch  = 8192;
            plan.n_ubatch = 8192;
        } else {
            plan.n_batch  = 32768;
            plan.n_ubatch = 32768;
        }
        if (is_qwen38) {
            plan.moe_tail_skip = 5;
        }
    }

    // Draft model auto-configuration (when -md is given and --spec-type was not explicitly set)
    if (model.draft_kind != AVALON_DRAFT_NONE) {
        if (model.draft_kind == AVALON_DRAFT_DFLASH2 || model.draft_kind == AVALON_DRAFT_DSPINE) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
            plan.spec_p_min    = 0.0f;
            if (is_nemochonk) {
                plan.spec_n_max = 7;
                plan.spec_n_min = 1;
                if (!model.discovered_draft_vocab_path.empty()) {
                    plan.spec_vocab_path = model.discovered_draft_vocab_path;
                }
            } else {
                plan.spec_n_max  = 6;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            }
        } else if (model.draft_kind == AVALON_DRAFT_DSPINE2) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2;
            plan.spec_p_min    = 0.0f;
            plan.spec_n_max    = 7;
        } else if (model.draft_kind == AVALON_DRAFT_MTP) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            plan.spec_ubatch   = 256;
            plan.spec_kv_q8    = true;
            if (is_nemochonk) {
                plan.spec_n_max = 2;
                plan.spec_n_min = 1;
                plan.spec_p_min = 0.0f;
                if (!model.discovered_draft_vocab_path.empty()) {
                    plan.spec_vocab_path = model.discovered_draft_vocab_path;
                }
            } else {
                plan.spec_n_max = 4;
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. Assemble environment variables (applied with overwrite=0 before hipInit)
    // -------------------------------------------------------------------------
    auto add_env = [&](const std::string & k, const std::string & v) {
        plan.env_vars.emplace_back(k, v);
    };

    if (plan.set_hip_visible && !plan.hip_visible_value.empty()) {
        add_env("HIP_VISIBLE_DEVICES", plan.hip_visible_value);
    }

    if (plan.use_tp) {
        add_env("LLAMA_TP", "1");
        add_env("LLAMA_STAGES", "0");
        add_env("GGML_MOE_CACHE_EXPERT_SPLIT", "0");
        add_env("GGML_CUDA_MOE_SPLIT", "0");
        add_env("GGML_TP_FP16", "1");
        if (!ov.pct0_env_explicit) {
            add_env("GGML_TP_EXPERT_PCT0", std::to_string(plan.tp_expert_pct0));
        }
    }

    if (!ov.margin_env_explicit) {
        add_env("GGML_CUDA_MOE_ARENA_MARGIN_MB", std::to_string(plan.arena_margin_mib));
    }
    if (!ov.reserve_env_explicit) {
        add_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", std::to_string(plan.cache_reserve_mib));
    }

    add_env("GGML_CUDA_RDNA_HEAD", "1");
    if (plan.use_tp) {
        add_env("GGML_CUDA_MOE_GPU_FAST", "1");
    }

    if (is_nemochonk) {
        add_env("LLAMA_TP_EXPERT_VRAM", "0");
        if (!ov.shexp_stream_env_explicit) {
            add_env("GGML_CUDA_MOE_SHEXP_STREAM", "0");
        }
        if (model.draft_kind == AVALON_DRAFT_DFLASH2 || model.draft_kind == AVALON_DRAFT_DSPINE) {
            add_env("LLAMA_DFLASH_HEAD_Q4", "1");
            add_env("LLAMA_DFLASH_CONF", "0.20");
            add_env("LLAMA_DFLASH_FULL_WINDOW", "4096");
        } else if (model.draft_kind == AVALON_DRAFT_MTP) {
            add_env("LLAMA_MTP_WINDOW", "4096");
        }
    } else if (is_qwen4exp) {
        add_env("GGML_CUDA_QWEN4_HC_DP4A", "1");
        add_env("GGML_CUDA_QWEN4_HC_REPACK", "3");
        add_env("GGML_CUDA_MMQ_J_MAX", "64");
        if (active_arch == AVALON_GPU_RDNA3) {
            if (!ov.shexp_stream_env_explicit) {
                add_env("GGML_CUDA_MOE_SHEXP_STREAM", "5");
            }
            if (!ov.hw_queues_env_explicit) {
                add_env("GPU_MAX_HW_QUEUES", "3");
            }
        } else {
            // RDNA2 (gfx103x) / RDNA4: keep shared-expert side stream off for queue safety
            if (!ov.shexp_stream_env_explicit) {
                add_env("GGML_CUDA_MOE_SHEXP_STREAM", "0");
            }
        }
        if (model.draft_kind == AVALON_DRAFT_DFLASH2) {
            add_env("LLAMA_DFLASH_NT", "1");
        } else if (model.draft_kind == AVALON_DRAFT_MTP) {
            add_env("LLAMA_MTP_WINDOW", "4096");
        }
    }

    if (!ov.preload_env_explicit && !model.discovered_ranking_path.empty()) {
        add_env("GGML_CUDA_MOE_CACHE_PRELOAD", model.discovered_ranking_path);
    }

    return plan;
}

std::string avalon_format_plan_summary(const avalon_plan & plan, bool verbose) {
    std::ostringstream oss;

    if (!plan.active) {
        oss << "[avalon-auto] inactive: " << (plan.skip_reason.empty() ? "not applicable" : plan.skip_reason) << "\n";
        return oss.str();
    }

    // Line 1: detected hardware
    oss << "[avalon-auto] hw: ";
    int shown = 0;
    for (const auto & g : plan.hw.gpus) {
        if (shown > 0) {
            oss << ", ";
        }
        const uint32_t gv = g.gfx_target_version;
        char gfx_buf[24];
        if (gv >= 10000) {
            std::snprintf(gfx_buf, sizeof(gfx_buf), "gfx%u%x%x", gv / 10000, (gv / 100) % 100, gv % 100);
        } else {
            std::snprintf(gfx_buf, sizeof(gfx_buf), "gfx%u", gv);
        }
        oss << "ROCm" << g.rocm_ordinal << "=" << avalon_gpu_arch_name(g.arch)
            << "(" << gfx_buf << ", "
            << g.vram_free_mib << "/" << g.vram_total_mib << " MiB free"
            << (g.is_free ? "" : ", busy/iGPU") << ")";
        ++shown;
    }
    oss << " | RAM avail: " << (plan.hw.ram_avail_mib / 1024) << "."
        << ((plan.hw.ram_avail_mib % 1024) * 10 / 1024) << " GiB\n";

    // Line 2: detected model & draft
    const uint64_t exp_mib   = plan.model.expert_bytes / AVALON_MIB;
    const uint64_t dense_mib = plan.model.dense_bytes / AVALON_MIB;
    oss << "[avalon-auto] model: arch=" << plan.model.arch
        << " (experts " << (exp_mib / 1024) << "." << ((exp_mib % 1024) * 10 / 1024) << " GiB, "
        << "dense " << (dense_mib / 1024) << "." << ((dense_mib % 1024) * 10 / 1024) << " GiB, "
        << plan.model.split_count << " shard(s))";
    if (plan.model.draft_kind != AVALON_DRAFT_NONE) {
        oss << " | draft=" << avalon_draft_kind_name(plan.model.draft_kind);
    }
    oss << "\n";

    // Line 3: resolved plan
    oss << "[avalon-auto] plan: ";
    if (plan.use_tp) {
        oss << "TP=2 (expert split " << plan.tp_expert_pct0 << "/" << (100 - plan.tp_expert_pct0) << ")";
    } else {
        oss << "single-GPU (" << (plan.device_name.empty() ? "default" : plan.device_name) << ")";
    }
    oss << ", host=" << plan.host_tier_desc
        << " (margin " << plan.arena_margin_mib << " MiB)"
        << ", cache_ram=" << plan.cache_ram_mib << " MiB"
        << ", ctx=" << plan.n_ctx
        << ", batch=" << plan.n_batch << "/" << plan.n_ubatch
        << ", reserve=" << plan.cache_reserve_mib << " MiB";
    if (plan.moe_tail_skip >= 0) {
        oss << ", tail_skip=" << plan.moe_tail_skip;
    }
    oss << "\n";

    for (const auto & w : plan.warnings) {
        oss << "[avalon-auto] note: " << w << "\n";
    }

    if (verbose) {
        oss << "[avalon-auto] env defaults (user env always overrides):\n";
        for (const auto & kv : plan.env_vars) {
            const bool overridden = env_is_set(kv.first.c_str());
            oss << "  " << kv.first << "=" << kv.second
                << (overridden ? "  [user env kept]" : "") << "\n";
        }
        oss << "[avalon-auto] cli defaults (explicit flags always override):\n";
        if (!plan.device_name.empty()) {
            oss << "  --device " << plan.device_name << "\n";
        }
        oss << "  -ngl " << plan.n_gpu_layers
            << (plan.add_cpu_moe ? " -cmoe" : "")
            << " -c " << plan.n_ctx
            << " -b " << plan.n_batch
            << " -ub " << plan.n_ubatch
            << " -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1"
            << " --cache-ram " << plan.cache_ram_mib;
        if (plan.cache_ram_mib > 0) {
            oss << " --ctx-checkpoints " << plan.ctx_checkpoints
                << " --cache-ram-park-checkpoints " << plan.park_checkpoints;
        }
        if (plan.moe_tail_skip >= 0) {
            oss << " --moe-tail-skip " << plan.moe_tail_skip;
        }
        if (plan.set_spec_type) {
            oss << " --spec-type " << common_speculative_type_to_str(plan.spec_type);
            if (plan.spec_n_max >= 0) oss << " --spec-draft-n-max " << plan.spec_n_max;
            if (plan.spec_n_min >= 0) oss << " --spec-draft-n-min " << plan.spec_n_min;
            if (plan.spec_p_min >= 0.0f) oss << " --spec-draft-p-min " << plan.spec_p_min;
            if (plan.spec_ubatch > 0) oss << " -ubd " << plan.spec_ubatch;
            if (plan.spec_kv_q8) oss << " -ctkd q8_0 -ctvd q8_0";
            if (!plan.spec_vocab_path.empty()) oss << " --spec-draft-vocab " << plan.spec_vocab_path;
        }
        oss << "\n";
    }

    return oss.str();
}

avalon_plan avalon_autopilot_pre_init(
        int                     argc,
        char                 ** argv,
        avalon_user_overrides * out_overrides,
        bool                  * should_exit_zero) {
    if (should_exit_zero) {
        *should_exit_zero = false;
    }

    const avalon_user_overrides ov = avalon_parse_overrides(argc, argv);
    if (out_overrides) {
        *out_overrides = ov;
    }

    if (ov.skip_for_meta_cmd || (ov.auto_disabled && !ov.dry_run)) {
        avalon_plan skipped;
        skipped.skip_reason = ov.skip_for_meta_cmd ? "meta command" : "disabled by user";
        return skipped;
    }

    const avalon_hw_snapshot    hw    = avalon_probe_hw();
    const avalon_model_snapshot model = avalon_probe_model(ov.model_path, ov.draft_path);
    const avalon_plan           plan  = avalon_compute_plan(hw, model, ov);

    if (ov.dry_run) {
        std::fputs(avalon_format_plan_summary(plan, /*verbose=*/true).c_str(), stdout);
        if (should_exit_zero) {
            *should_exit_zero = true;
        }
        return plan;
    }

    if (plan.active) {
        for (const auto & kv : plan.env_vars) {
            set_env_if_unset(kv.first, kv.second);
        }
    }

    return plan;
}

void avalon_autopilot_apply_params(
        const avalon_plan           & plan,
        common_params               & params,
        const avalon_user_overrides & ov) {
    if (!plan.active) {
        return;
    }

    if (!ov.device_explicit && !plan.device_name.empty()) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(plan.device_name.c_str());
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            params.devices = { dev, nullptr };
            if (params.mmproj_use_gpu && params.mmproj_device == nullptr) {
                params.mmproj_device = dev;
            }
        }
    }

    if (!ov.ngl_explicit && plan.n_gpu_layers >= 0) {
        params.n_gpu_layers = plan.n_gpu_layers;
    }
    if (!ov.cmoe_explicit && plan.add_cpu_moe) {
        // params.tensor_buft_overrides is padded with {nullptr, nullptr} sentinels by common_params_parse;
        // write into the first sentinel slot while always preserving at least one trailing terminator.
        const auto ov_entry = llm_ffn_exps_cpu_override();
        bool placed = false;
        for (size_t i = 0; i + 1 < params.tensor_buft_overrides.size(); ++i) {
            if (params.tensor_buft_overrides[i].pattern == nullptr) {
                params.tensor_buft_overrides[i] = ov_entry;
                placed = true;
                break;
            }
        }
        if (!placed) {
            if (!params.tensor_buft_overrides.empty() && params.tensor_buft_overrides.back().pattern == nullptr) {
                params.tensor_buft_overrides.back() = ov_entry;
            } else {
                params.tensor_buft_overrides.push_back(ov_entry);
            }
            params.tensor_buft_overrides.push_back({ nullptr, nullptr });
        }
    }
    if (!ov.ctx_explicit && plan.n_ctx > 0) {
        params.n_ctx = plan.n_ctx;
    }
    if (!ov.batch_explicit && plan.n_batch > 0) {
        params.n_batch = plan.n_batch;
    }
    if (!ov.ubatch_explicit && plan.n_ubatch > 0) {
        params.n_ubatch = plan.n_ubatch;
    }
    if (!ov.fa_explicit && plan.set_flash_attn) {
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    if (!ov.ctk_explicit && plan.set_kv_q8_q4) {
        params.cache_type_k = GGML_TYPE_Q8_0;
    }
    if (!ov.ctv_explicit && plan.set_kv_q8_q4) {
        params.cache_type_v = GGML_TYPE_Q4_0;
    }
    if (!ov.jinja_explicit && plan.set_jinja) {
        params.use_jinja = true;
    }
    if (!ov.parallel_explicit && plan.set_parallel_1) {
        params.n_parallel = 1;
    }
    if (!ov.cache_ram_explicit) {
        params.cache_ram_mib = plan.cache_ram_mib;
    }
    if (params.cache_ram_mib > 0) {
        if (!ov.ctx_checkpoints_explicit) {
            params.n_ctx_checkpoints = plan.ctx_checkpoints;
        }
        if (!ov.park_checkpoints_explicit) {
            params.cache_ram_park_checkpoints = plan.park_checkpoints;
        }
    }
    if (!ov.moe_tail_skip_explicit && plan.moe_tail_skip >= 0) {
        set_env_if_unset("GGML_CUDA_MOE_TAIL_SKIP", std::to_string(plan.moe_tail_skip));
    }

    if (plan.set_spec_type) {
        if (!ov.spec_type_explicit) {
            params.speculative.types = { plan.spec_type };
            if (params.speculative.has_dft() &&
                params.moe_cache.mode != COMMON_MOE_CACHE_MODE_OFF &&
                params.speculative.draft.tensor_buft_overrides.empty()) {
                params.speculative.draft.tensor_buft_overrides.push_back(llm_ffn_exps_cpu_override());
                params.speculative.draft.tensor_buft_overrides.push_back({ nullptr, nullptr });
            }
        }
        if (!ov.spec_n_max_explicit && plan.spec_n_max >= 0) {
            params.speculative.draft.n_max = plan.spec_n_max;
        }
        if (!ov.spec_n_min_explicit && plan.spec_n_min >= 0) {
            params.speculative.draft.n_min = plan.spec_n_min;
        }
        if (!ov.spec_p_min_explicit && plan.spec_p_min >= 0.0f) {
            params.speculative.draft.p_min = plan.spec_p_min;
        }
        if (!ov.spec_ubatch_explicit && plan.spec_ubatch > 0) {
            params.speculative.draft.n_ubatch = plan.spec_ubatch;
        }
        if (!ov.spec_ctk_explicit && plan.spec_kv_q8) {
            params.speculative.draft.cache_type_k = GGML_TYPE_Q8_0;
        }
        if (!ov.spec_ctv_explicit && plan.spec_kv_q8) {
            params.speculative.draft.cache_type_v = GGML_TYPE_Q8_0;
        }
        if (!ov.spec_vocab_explicit && !plan.spec_vocab_path.empty()) {
            params.speculative.draft.vocab_path = plan.spec_vocab_path;
        }
    }

    LOG_INF("%s", avalon_format_plan_summary(plan, /*verbose=*/false).c_str());
}
