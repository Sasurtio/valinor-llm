#include "valinor-autopilot.h"
#include "../src/llama-memd-proto.h"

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
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <dxgi1_4.h>
#include <set>
#include <tuple>
#endif

namespace fs = std::filesystem;

namespace {

constexpr uint64_t VALINOR_MIB = 1024ull * 1024ull;

// Minimum VRAM to distinguish a discrete GPU from a small desktop/laptop iGPU (e.g. 610M 2 GiB).
// 8 GiB cards report ~8176 MiB; 7168 MiB floor catches 8 GiB discrete GPUs cleanly while excluding iGPUs.
constexpr uint64_t VALINOR_MIN_DISCRETE_VRAM_MIB  = 7168;
// Minimum free VRAM by card capacity class:
//   20+ GiB (7900 XT/XTX, R9700, W7800/W7900, W6800): >= 14 GiB free
//   16  GiB (9070/XT, 9060 XT 16G, 7900 GRE, 7800 XT, 7600 XT 16G, 6800/6900/6950 XT): >= 11 GiB free
//   10-12 GiB (9070 GRE 12G, 7700 XT, 6700/6750 XT): >= 8 GiB free
//   8   GiB (9060/XT 8G, 7600, 6600/6650 XT, W7500/W7600/W6600): >= 6 GiB free (guarded by dense-fit check)
constexpr uint64_t VALINOR_MIN_FREE_VRAM_20G_MIB  = 14336;
constexpr uint64_t VALINOR_MIN_FREE_VRAM_16G_MIB  = 11264;
constexpr uint64_t VALINOR_MIN_FREE_VRAM_12G_MIB  = 8192;
constexpr uint64_t VALINOR_MIN_FREE_VRAM_8G_MIB   = 6144;
// Maximum used VRAM tolerated on a "free" desktop card if free share is below the class ratio.
constexpr uint64_t VALINOR_MAX_DESKTOP_USED_MIB   = 3072;
constexpr uint64_t VALINOR_MAX_DESKTOP_USED_16G   = 3584;

static int64_t round_down_512(int64_t mib) {
    return mib > 0 ? (mib / 512) * 512 : 0;
}

static bool is_gpu_free_for_valinor(const valinor_gpu_info & g) {
    return valinor_gpu_is_free_for_plan(g);
}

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

static bool is_supported_valinor_arch(const std::string & arch) {
    return arch == "qwen4exp" || arch == "nemochonk" || arch == "muse-glimmer" || arch == "nemotron_h_moe";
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

static bool is_ple_tensor_name(const char * name) {
    return name != nullptr && std::strstr(name, "per_layer_token_embd") != nullptr;
}

static bool is_expert_tensor_name(const char * name) {
    if (!name) {
        return false;
    }
    return std::strstr(name, "_exps") != nullptr ||
           std::strstr(name, "ffn_exps_packed") != nullptr;
}

static bool is_qwmma_supported_ggml_type(const ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ3_KS:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ3_K:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ5_K:
        case GGML_TYPE_IQ6_K:
            return true;
        default:
            return false;
    }
}

static void accumulate_shard_tensors(
        const gguf_context * ctx,
        uint64_t & expert_bytes,
        uint64_t & ple_bytes,
        uint64_t & dense_bytes,
        uint64_t & q4k_dense_bytes,
        uint64_t & qwmma_dense_bytes) {
    const int64_t nt = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        const uint64_t sz = (uint64_t) gguf_get_tensor_size(ctx, i);
        if (is_ple_tensor_name(name)) {
            ple_bytes += sz;
        } else if (is_expert_tensor_name(name)) {
            expert_bytes += sz;
        } else {
            dense_bytes += sz;
            if (name == nullptr || std::strstr(name, "token_embd") == nullptr) {
                const ggml_type tt = gguf_get_tensor_type(ctx, i);
                if (tt == GGML_TYPE_Q4_K) {
                    q4k_dense_bytes += sz;
                }
                if (is_qwmma_supported_ggml_type(tt)) {
                    qwmma_dense_bytes += sz;
                }
            }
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

// Validate a Strata/Valinor binary expert ranking header ("STRP", ver 1 or 2, n_layers, n_experts).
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
    // Real Valinor/Strata ranking files include the MTP layer (block_count + 1).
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

// Estimate KV cache size per GPU (MiB) at q8_0 K / q4_0 V for Valinor models.
static double estimate_kv_per_rank_mib(const valinor_model_snapshot & model, int32_t n_ctx, bool use_tp, bool host_sparse = false) {
    // Empirically measured on RX 9070 XT (1x) & CT121 2x RX 7900 XT (TP=2) at 262K/512K/1M, ctk=q8_0, ctv=q4_0:
    //   NemoChonk (8 MQA layers, 1 KV head replicated per rank + GDN + indexer):
    //     262K: 832 MiB sparse KV + 302 MiB indexer/GDN = 1134 MiB/GPU (both 1x and TP=2)
    //   Qwen4-35B (10 QSA layers, 2 KV heads split in TP=2 + 30 GDN + indexer):
    //     262K: 2080 MiB sparse KV (1040/rank TP=2) + 743 MiB indexer/GDN
    //   Qwen3.8-125B (12 QSA layers, 2 KV heads split in TP=2 + 36 GDN + indexer):
    //     262K: ~2496 MiB sparse KV (~1248/rank TP=2) + ~890 MiB indexer/GDN
    const double ctx_scale = std::max(0.0625, (double) n_ctx / 262144.0);
    if (model.arch == "nemochonk") {
        if (host_sparse) {
            return 302.0 * ctx_scale;
        }
        return 1134.0 * ctx_scale;
    }
    if (model.arch == "muse-glimmer") {
        // 13 full-attn + 39 SWA(2048) layers, 2 KV heads (1/rank in TP=2), head_dim=128 at q8_0/q4_0
        return (use_tp ? 768.0 : 1480.0) * ctx_scale + (use_tp ? 24.0 : 48.0);
    }
    if (model.arch == "nemotron_h_moe") {
        // 6 dense NoPE GQA-2 attention layers (2 KV heads, 1/rank in TP=2, head_dim=128 at q8_0/q4_0)
        // + 23 Mamba-2 SSM layers (~92 MiB total state, ~46 MiB/rank in TP=2).
        // Empirically measured on RX 9070 XT: 126 MiB @ 32K ctx (~34 MiB KV + ~92 MiB SSM), ~362 MiB @ 262K ctx.
        return (use_tp ? 135.0 : 270.0) * ctx_scale + (use_tp ? 46.0 : 92.0);
    }
    const bool is_qwen38 = (model.expert_count == 0 || model.expert_count >= 512);
    const double idx_gdn_mib = is_qwen38 ? 890.0 : 743.0;
    const double sparse_1x   = is_qwen38 ? 2496.0 : 2080.0;
    if (host_sparse) {
        return idx_gdn_mib * ctx_scale;
    }
    return (idx_gdn_mib + (use_tp ? sparse_1x * 0.5 : sparse_1x)) * ctx_scale;
}

// Estimate total host RAM (MiB) consumed by GPU-mapped sparse K/V across all ranks when --kv-host-sparse is active.
static int64_t estimate_sparse_kv_host_mib(const valinor_model_snapshot & model, int32_t n_ctx, bool use_tp) {
    if (model.arch == "muse-glimmer" || model.arch == "nemotron_h_moe") {
        return 0;
    }
    const double ctx_scale = std::max(0.0625, (double) n_ctx / 262144.0);
    if (model.arch == "nemochonk") {
        // MQA (1 KV head) is replicated per rank in TP=2: 832 MiB/rank at 262K
        return (int64_t) std::llround((use_tp ? 1664.0 : 832.0) * ctx_scale);
    }
    // qwen4exp (QSA layers; KV heads split across ranks in TP=2 so total host bytes stay constant)
    const bool is_qwen38 = (model.expert_count == 0 || model.expert_count >= 512);
    return (int64_t) std::llround((is_qwen38 ? 2496.0 : 2080.0) * ctx_scale);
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

const char * valinor_gpu_arch_name(valinor_gpu_arch arch) {
    switch (arch) {
        case VALINOR_GPU_RDNA2: return "RDNA2";
        case VALINOR_GPU_RDNA3: return "RDNA3";
        case VALINOR_GPU_RDNA4: return "RDNA4";
        default:               return "Other";
    }
}

const char * valinor_draft_kind_name(valinor_draft_kind kind) {
    switch (kind) {
        case VALINOR_DRAFT_DFLASH2: return "dflash2";
        case VALINOR_DRAFT_DSPINE:  return "dspine";
        case VALINOR_DRAFT_DSPINE2: return "dspine2";
        case VALINOR_DRAFT_MTP:     return "mtp";
        case VALINOR_DRAFT_OTHER:   return "draft";
        default:                   return "none";
    }
}

valinor_gpu_arch valinor_classify_gfx_version(uint32_t gfx_target_version) {
    if (gfx_target_version >= 110000 && gfx_target_version < 110600) {
        return VALINOR_GPU_RDNA3;
    }
    if (gfx_target_version >= 100300 && gfx_target_version < 100400) {
        return VALINOR_GPU_RDNA2;
    }
    if (gfx_target_version >= 120000 && gfx_target_version < 120100) {
        return VALINOR_GPU_RDNA4;
    }
    return VALINOR_GPU_OTHER;
}

uint32_t valinor_classify_amd_pci_device(uint32_t pci_device_id, const std::string & description) {
    // Exact PCI Device IDs (AMD vendor 0x1002) -> KFD-style gfx_target_version (major*10000 + minor*100 + stepping)
    switch (pci_device_id) {
        // RDNA4: Navi 48 (RX 9070 XT / RX 9070 / Radeon AI PRO R9700) -> gfx1201
        case 0x7550:
        case 0x7551:
            return 120001;
        // RDNA4: Navi 44 (RX 9060 XT / RX 9060) -> gfx1200
        case 0x7590:
            return 120000;
        // RDNA3: Navi 31 (RX 7900 XTX / XT / GRE, PRO W7900 / W7800) -> gfx1100
        case 0x744C:
        case 0x7448:
        case 0x744A:
            return 110000;
        // RDNA3: Navi 32 (RX 7800 XT / 7700 XT, PRO W7700) -> gfx1101
        case 0x747E:
        case 0x7470:
        case 0x7479:
            return 110001;
        // RDNA3: Navi 33 (RX 7600 / XT, PRO W7600 / W7500) -> gfx1102
        case 0x7480:
        case 0x7483:
        case 0x7489:
            return 110002;
        // RDNA3.5: Strix Halo (Radeon 8060S / 8050S) -> gfx1151
        case 0x1586:
            return 110501;
        // RDNA2: Navi 21 (RX 6950 XT / 6900 XT / 6900 XT LC / 6800 XT / 6800, PRO W6800 / V620) -> gfx1030
        case 0x73BF:
        case 0x73A5:
        case 0x73AB:
        case 0x73AE:
        case 0x73AF:
        case 0x73A3:
        case 0x73A1:
            return 100300;
        // RDNA2: Navi 22 (RX 6750 XT / 6700 XT, PRO W6600) -> gfx1031
        case 0x73DF:
        case 0x73E3:
            return 100301;
        // RDNA2: Navi 23 (RX 6650 XT / 6600 XT / 6600) -> gfx1032
        case 0x73EF:
        case 0x73FF:
            return 100302;
        // RDNA2 iGPU: Raphael (Radeon 610M) -> gfx1036
        case 0x164E:
            return 100306;
        default:
            break;
    }

    // Fallback: match AMD marketing name in DXGI adapter description
    const std::string low = to_lower_copy(description);
    if (low.find("9070") != std::string::npos || low.find("r9700") != std::string::npos) {
        return 120001;
    }
    if (low.find("9060") != std::string::npos) {
        return 120000;
    }
    if (low.find("7900") != std::string::npos || low.find("w7900") != std::string::npos || low.find("w7800") != std::string::npos) {
        return 110000;
    }
    if (low.find("7800") != std::string::npos || low.find("7700") != std::string::npos || low.find("w7700") != std::string::npos) {
        return 110001;
    }
    if (low.find("7600") != std::string::npos || low.find("w7600") != std::string::npos || low.find("w7500") != std::string::npos) {
        return 110002;
    }
    if (low.find("8060s") != std::string::npos || low.find("8050s") != std::string::npos) {
        return 110501;
    }
    if (low.find("6950") != std::string::npos || low.find("6900") != std::string::npos ||
        low.find("6800") != std::string::npos || low.find("w6800") != std::string::npos ||
        low.find("v620") != std::string::npos) {
        return 100300;
    }
    if (low.find("6750") != std::string::npos || low.find("6700") != std::string::npos ||
        low.find("w6600") != std::string::npos) {
        return 100301;
    }
    if (low.find("6650") != std::string::npos || low.find("6600") != std::string::npos) {
        return 100302;
    }
    return 0;
}

bool valinor_gpu_is_free_for_plan(const valinor_gpu_info & g) {
    if (!g.render_accessible) {
        return false;
    }
    if (g.is_unified) {
        // Unified LPDDR5X APUs (e.g. Strix Halo gfx1151): require >= 16 GiB configured pool and >= 12 GiB free.
        return g.vram_total_mib >= 16384 && g.vram_free_mib >= 12288;
    }
    if (!g.is_discrete) {
        return false;
    }
    if (g.vram_total_mib >= 18432) {
        return g.vram_free_mib >= VALINOR_MIN_FREE_VRAM_20G_MIB &&
               (g.vram_used_mib <= VALINOR_MAX_DESKTOP_USED_MIB ||
                g.vram_free_mib * 5 >= g.vram_total_mib * 4);
    }
    if (g.vram_total_mib >= 14336) {
        return g.vram_free_mib >= VALINOR_MIN_FREE_VRAM_16G_MIB &&
               (g.vram_used_mib <= VALINOR_MAX_DESKTOP_USED_16G ||
                g.vram_free_mib * 4 >= g.vram_total_mib * 3);
    }
    if (g.vram_total_mib >= 10240) {
        return g.vram_free_mib >= VALINOR_MIN_FREE_VRAM_12G_MIB &&
               (g.vram_used_mib <= 2560 ||
                g.vram_free_mib * 4 >= g.vram_total_mib * 3);
    }
    return g.vram_free_mib >= VALINOR_MIN_FREE_VRAM_8G_MIB &&
           (g.vram_used_mib <= 1536 ||
            g.vram_free_mib * 4 >= g.vram_total_mib * 3);
}

valinor_hw_snapshot valinor_probe_hw() {
    valinor_hw_snapshot hw;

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
        hw.ram_avail_mib = room_bytes / VALINOR_MIB;
    }

    // 2. KFD topology -> accessible AMD GPUs -> DRM renderD<minor> VRAM stats (zero HIP init)
    struct raw_kfd_node {
        int node_id = 0;
        valinor_gpu_info info;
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

            valinor_gpu_info g;
            g.drm_render_minor   = (int) render_min;
            g.gfx_target_version = (uint32_t) gfx_ver;
            g.arch               = valinor_classify_gfx_version(g.gfx_target_version);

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
                g.vram_total_mib = vram_total / VALINOR_MIB;
            }
            if (parse_u64_file(sys_dev + "/mem_info_vram_used", vram_used)) {
                g.vram_used_mib = vram_used / VALINOR_MIB;
            }
            g.vram_free_mib = g.vram_total_mib > g.vram_used_mib ? (g.vram_total_mib - g.vram_used_mib) : 0;
            g.is_unified    = (g.gfx_target_version >= 110500 && g.gfx_target_version < 110600);
            g.is_discrete   = !g.is_unified && g.vram_total_mib >= VALINOR_MIN_DISCRETE_VRAM_MIB;
            g.is_free       = is_gpu_free_for_valinor(g);

            nodes.push_back({ node_id, g });
        }
        closedir(dir);
    }

    std::sort(nodes.begin(), nodes.end(), [](const raw_kfd_node & a, const raw_kfd_node & b) {
        return a.node_id < b.node_id;
    });

    std::vector<valinor_gpu_info> all_gpus;
    all_gpus.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        nodes[i].info.kfd_index = (int) i;
        all_gpus.push_back(nodes[i].info);
    }
#elif defined(_WIN32)
    hw.probed     = true;
    hw.is_windows = true;

    // 1. Host RAM via Win32 GlobalMemoryStatusEx (zero HIP init).
    //    Clamp available physical RAM by available commit charge so arena sizing never exceeds pagefile/commit headroom.
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hw.ram_total_mib = (uint64_t) (ms.ullTotalPhys / VALINOR_MIB);
        uint64_t avail_bytes = (uint64_t) ms.ullAvailPhys;
        if (ms.ullAvailPageFile > 0) {
            avail_bytes = std::min<uint64_t>(avail_bytes, (uint64_t) ms.ullAvailPageFile);
        }
        hw.ram_avail_mib = avail_bytes / VALINOR_MIB;
    }

    // 2. AMD GPUs via DXGI + D3DKMT WDDM local segment statistics (zero HIP init;
    //    matches PAL/HIP adapter enumeration order while filtering phantom display LUIDs).
    std::vector<valinor_gpu_info> all_gpus;
    HMODULE h_dxgi = LoadLibraryA("dxgi.dll");
    HMODULE h_gdi  = LoadLibraryA("gdi32.dll");
    if (h_dxgi) {
        using create_dxgi_fn = HRESULT (WINAPI *)(REFIID, void **);
        using kmt_open_fn    = NTSTATUS (APIENTRY *)(D3DKMT_OPENADAPTERFROMLUID *);
        using kmt_close_fn   = NTSTATUS (APIENTRY *)(const D3DKMT_CLOSEADAPTER *);
        using kmt_qinfo_fn   = NTSTATUS (APIENTRY *)(const D3DKMT_QUERYADAPTERINFO *);
        using kmt_qstats_fn  = NTSTATUS (APIENTRY *)(const D3DKMT_QUERYSTATISTICS *);

        auto p_create = (create_dxgi_fn) GetProcAddress(h_dxgi, "CreateDXGIFactory1");
        auto p_open   = h_gdi ? (kmt_open_fn)   GetProcAddress(h_gdi, "D3DKMTOpenAdapterFromLuid") : nullptr;
        auto p_close  = h_gdi ? (kmt_close_fn)  GetProcAddress(h_gdi, "D3DKMTCloseAdapter")        : nullptr;
        auto p_qinfo  = h_gdi ? (kmt_qinfo_fn)  GetProcAddress(h_gdi, "D3DKMTQueryAdapterInfo")    : nullptr;
        auto p_qstats = h_gdi ? (kmt_qstats_fn) GetProcAddress(h_gdi, "D3DKMTQueryStatistics")     : nullptr;

        IDXGIFactory1 * fac = nullptr;
        if (p_create && SUCCEEDED(p_create(__uuidof(IDXGIFactory1), (void **) &fac)) && fac) {
            std::set<std::tuple<UINT, UINT, UINT>> seen_bdf;
            IDXGIAdapter1 * ad = nullptr;
            for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; ++i) {
                if (!ad) {
                    continue;
                }
                DXGI_ADAPTER_DESC1 desc = {};
                const bool got_desc = SUCCEEDED(ad->GetDesc1(&desc));

                if (!got_desc || desc.VendorId != 0x1002 || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    ad->Release();
                    continue;
                }

                // Filter out phantom/indirect display LUIDs that do not support render/compute
                // and deduplicate any secondary adapter handle sharing the same PCI BDF.
                bool has_render_or_compute = true;
                bool is_sw                 = false;
                bool is_hybrid_integrated  = false;
                bool has_bdf               = false;
                UINT bus = 0, dev = 0, fn = 0;

                if (p_open && p_close && p_qinfo) {
                    D3DKMT_OPENADAPTERFROMLUID oa = {};
                    oa.AdapterLuid = desc.AdapterLuid;
                    if (p_open(&oa) == 0) {
                        D3DKMT_ADAPTERTYPE atype = {};
                        D3DKMT_QUERYADAPTERINFO qt = {};
                        qt.hAdapter              = oa.hAdapter;
                        qt.Type                  = KMTQAITYPE_ADAPTERTYPE;
                        qt.pPrivateDriverData    = &atype;
                        qt.PrivateDriverDataSize = sizeof(atype);
                        if (p_qinfo(&qt) == 0) {
                            has_render_or_compute = (atype.RenderSupported != 0 || atype.ComputeOnly != 0);
                            is_sw                 = (atype.SoftwareDevice != 0);
                            is_hybrid_integrated  = (atype.HybridIntegrated != 0);
                        }

                        D3DKMT_ADAPTERADDRESS addr = {};
                        D3DKMT_QUERYADAPTERINFO qa = {};
                        qa.hAdapter              = oa.hAdapter;
                        qa.Type                  = KMTQAITYPE_ADAPTERADDRESS;
                        qa.pPrivateDriverData    = &addr;
                        qa.PrivateDriverDataSize = sizeof(addr);
                        if (p_qinfo(&qa) == 0 && addr.BusNumber != 0xFFFFFFFFu) {
                            has_bdf = true;
                            bus     = addr.BusNumber;
                            dev     = addr.DeviceNumber;
                            fn      = addr.FunctionNumber;
                        }

                        D3DKMT_CLOSEADAPTER ca = { oa.hAdapter };
                        p_close(&ca);
                    }
                }

                if (!has_render_or_compute || is_sw) {
                    ad->Release();
                    continue;
                }
                if (has_bdf && !seen_bdf.insert(std::make_tuple(bus, dev, fn)).second) {
                    ad->Release();
                    continue;
                }

                // Convert wide adapter description to UTF-8/ASCII
                std::string desc_str;
                for (size_t c = 0; c < 128 && desc.Description[c] != L'\0'; ++c) {
                    const wchar_t wc = desc.Description[c];
                    desc_str.push_back((wc >= 32 && wc < 127) ? (char) wc : ' ');
                }

                // Query exact system-wide WDDM local VRAM (all processes), matching moe-cache.cu.
                uint64_t total_bytes = (uint64_t) desc.DedicatedVideoMemory;
                uint64_t used_bytes  = 0;
                bool got_kmt_vram    = false;

                if (p_qstats) {
                    D3DKMT_QUERYSTATISTICS q = {};
                    q.Type        = D3DKMT_QUERYSTATISTICS_ADAPTER;
                    q.AdapterLuid = desc.AdapterLuid;
                    if (p_qstats(&q) == 0) {
                        uint64_t seg_limit    = 0;
                        uint64_t seg_resident = 0;
                        const ULONG nseg = q.QueryResult.AdapterInformation.NbSegments;
                        for (ULONG s = 0; s < nseg; ++s) {
                            D3DKMT_QUERYSTATISTICS qs = {};
                            qs.Type                   = D3DKMT_QUERYSTATISTICS_SEGMENT;
                            qs.AdapterLuid            = desc.AdapterLuid;
                            qs.QuerySegment.SegmentId = s;
                            if (p_qstats(&qs) == 0 && !qs.QueryResult.SegmentInformation.Aperture) {
                                seg_limit    += (uint64_t) qs.QueryResult.SegmentInformation.CommitLimit;
                                seg_resident += (uint64_t) qs.QueryResult.SegmentInformation.BytesResident;
                            }
                        }
                        if (seg_limit > 0) {
                            total_bytes  = seg_limit;
                            used_bytes   = seg_resident;
                            got_kmt_vram = true;
                        }
                    }
                }

                // Fallback to IDXGIAdapter3::QueryVideoMemoryInfo if D3DKMT stats were unavailable.
                if (!got_kmt_vram) {
                    IDXGIAdapter3 * ad3 = nullptr;
                    if (SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), (void **) &ad3)) && ad3) {
                        DXGI_QUERY_VIDEO_MEMORY_INFO vmi = {};
                        if (SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) &&
                            vmi.Budget > 0 && total_bytes > vmi.Budget) {
                            used_bytes = total_bytes - vmi.Budget + vmi.CurrentUsage;
                        }
                        ad3->Release();
                    }
                }

                ad->Release();

                valinor_gpu_info g;
                g.kfd_index          = (int) all_gpus.size();
                g.drm_render_minor   = -1;
                g.gfx_target_version = valinor_classify_amd_pci_device(desc.DeviceId, desc_str);
                g.arch               = valinor_classify_gfx_version(g.gfx_target_version);
                g.vram_total_mib     = total_bytes / VALINOR_MIB;
                g.vram_used_mib      = used_bytes / VALINOR_MIB;
                g.vram_free_mib      = g.vram_total_mib > g.vram_used_mib ? (g.vram_total_mib - g.vram_used_mib) : 0;
                g.render_accessible  = true;
                g.is_unified         = (g.gfx_target_version >= 110500 && g.gfx_target_version < 110600);
                g.is_discrete        = !g.is_unified && !is_hybrid_integrated && g.vram_total_mib >= VALINOR_MIN_DISCRETE_VRAM_MIB;
                g.is_free            = is_gpu_free_for_valinor(g);

                all_gpus.push_back(g);
            }
            fac->Release();
        }
    }
#endif

#if defined(__linux__) || defined(_WIN32)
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
                valinor_gpu_info g = all_gpus[(size_t) idx];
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

valinor_model_snapshot valinor_probe_model(const std::string & model_path, const std::string & draft_path) {
    valinor_model_snapshot m;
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

    accumulate_shard_tensors(ctx, m.expert_bytes, m.ple_bytes, m.dense_bytes, m.q4k_dense_bytes, m.qwmma_dense_bytes);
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
            accumulate_shard_tensors(sctx, m.expert_bytes, m.ple_bytes, m.dense_bytes, m.q4k_dense_bytes, m.qwmma_dense_bytes);
            gguf_free(sctx);
        }
    }

    m.total_bytes = m.expert_bytes + m.ple_bytes + m.dense_bytes;

    // Fallback if tensor table sum came up 0 (unexpected malformed metadata)
    if (m.total_bytes == 0) {
        std::error_code ec;
        if (fs::is_regular_file(model_path, ec)) {
            m.total_bytes = (uint64_t) fs::file_size(model_path, ec);
        }
    }

    // Companion expert ranking auto-discovery
    if (is_supported_valinor_arch(m.arch)) {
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
                m.draft_kind = VALINOR_DRAFT_DSPINE2;
            } else if (darch == "dflash") {
                bool causal = false;
                if (gguf_read_bool_key(dctx, "dflash.attention.causal", causal) && causal) {
                    m.draft_kind = VALINOR_DRAFT_DSPINE;
                } else {
                    m.draft_kind = VALINOR_DRAFT_DFLASH2;
                }
            } else if (!darch.empty()) {
                uint64_t nextn = 0;
                if (gguf_read_uint_any(dctx, (darch + ".nextn_predict_layers").c_str(), nextn) && nextn > 0) {
                    m.draft_kind = VALINOR_DRAFT_MTP;
                } else {
                    m.draft_kind = VALINOR_DRAFT_OTHER;
                }
            } else {
                m.draft_kind = VALINOR_DRAFT_OTHER;
            }
            gguf_free(dctx);
        }
        if (m.arch == "nemochonk") {
            m.discovered_draft_vocab_path = discover_nemochonk_vocab_path(model_path, draft_path);
        }
    }

    return m;
}

valinor_user_overrides valinor_parse_overrides(int argc, char ** argv) {
    valinor_user_overrides ov;

    if (flag_in_argv(argc, argv, { "-h", "--help", "--version", "--list-devices" })) {
        ov.skip_for_meta_cmd = true;
    }

    // --valinor-auto <on|off>, --no-valinor-auto, VALINOR_AUTO=0
    ov.auto_disabled = !env_truthy("VALINOR_AUTO", true);
    std::string auto_val;
    if (flag_in_argv(argc, argv, { "--valinor-auto" }, &auto_val)) {
        const std::string low = to_lower_copy(auto_val);
        ov.auto_disabled = (low == "0" || low == "off" || low == "false" || low == "no");
    }
    if (flag_in_argv(argc, argv, { "--no-valinor-auto" })) {
        ov.auto_disabled = true;
    }
    if (flag_in_argv(argc, argv, { "--valinor-auto-dry-run" })) {
        ov.dry_run = true;
    }

    // Model, draft, and mmproj paths (CLI > env)
    if (!flag_in_argv(argc, argv, { "-m", "--model" }, &ov.model_path)) {
        ov.model_path = common_get_env("LLAMA_ARG_MODEL");
    }
    if (!flag_in_argv(argc, argv, { "-md", "--model-draft", "--spec-draft-model" }, &ov.draft_path)) {
        ov.draft_path = common_get_env("LLAMA_ARG_SPEC_DRAFT_MODEL");
    }
    if (!flag_in_argv(argc, argv, { "-mm", "--mmproj" }, &ov.mmproj_path)) {
        ov.mmproj_path = common_get_env("LLAMA_ARG_MMPROJ");
    }
    if (flag_in_argv(argc, argv, { "--no-mmproj-offload" })) {
        ov.mmproj_no_offload = true;
    } else if (flag_in_argv(argc, argv, { "--mmproj-offload" })) {
        ov.mmproj_no_offload = false;
    } else if (env_is_set("LLAMA_ARG_MMPROJ_OFFLOAD")) {
        ov.mmproj_no_offload = !env_truthy("LLAMA_ARG_MMPROJ_OFFLOAD", true);
    }
    std::string mmdev_str;
    if (flag_in_argv(argc, argv, { "-mmdev", "--mmproj-device" }, &mmdev_str) && to_lower_copy(mmdev_str) == "none") {
        ov.mmproj_no_offload = true;
    }
    if (flag_in_argv(argc, argv, { "--mmproj-lazy-gpu" })) {
        ov.mmproj_lazy_gpu_explicit = true;
        ov.mmproj_lazy_gpu_value    = true;
    } else if (flag_in_argv(argc, argv, { "--no-mmproj-lazy-gpu" })) {
        ov.mmproj_lazy_gpu_explicit = true;
        ov.mmproj_lazy_gpu_value    = false;
    } else if (env_is_set("LLAMA_ARG_MMPROJ_LAZY_GPU")) {
        ov.mmproj_lazy_gpu_explicit = true;
        ov.mmproj_lazy_gpu_value    = env_truthy("LLAMA_ARG_MMPROJ_LAZY_GPU", false);
    } else if (env_is_set("LLAMA_MMPROJ_LAZY_GPU")) {
        ov.mmproj_lazy_gpu_explicit = true;
        ov.mmproj_lazy_gpu_value    = env_truthy("LLAMA_MMPROJ_LAZY_GPU", false);
    }

    // Explicit TP env
    if (env_is_set("LLAMA_TP")) {
        ov.tp_explicit = true;
        ov.tp_value    = (std::atoi(std::getenv("LLAMA_TP")) != 0);
    }
    ov.tp_same_gpu_explicit = env_truthy("LLAMA_TP_SAME_GPU", false);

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

    std::string batch_str;
    if (flag_in_argv(argc, argv, { "-b", "--batch-size" }, &batch_str)) {
        ov.batch_explicit = true;
        ov.batch_value    = std::atoi(batch_str.c_str());
    } else if (env_is_set("LLAMA_ARG_BATCH")) {
        ov.batch_explicit = true;
        ov.batch_value    = std::atoi(std::getenv("LLAMA_ARG_BATCH"));
    }

    std::string ubatch_str;
    if (flag_in_argv(argc, argv, { "-ub", "--ubatch-size" }, &ubatch_str)) {
        ov.ubatch_explicit = true;
        ov.ubatch_value    = std::atoi(ubatch_str.c_str());
    } else if (env_is_set("LLAMA_ARG_UBATCH")) {
        ov.ubatch_explicit = true;
        ov.ubatch_value    = std::atoi(std::getenv("LLAMA_ARG_UBATCH"));
    }

    ov.fa_explicit        = flag_in_argv(argc, argv, { "-fa", "--flash-attn" }) || env_is_set("LLAMA_ARG_FLASH_ATTN");
    ov.ctk_explicit       = flag_in_argv(argc, argv, { "-ctk", "--cache-type-k" }) || env_is_set("LLAMA_ARG_CACHE_TYPE_K");
    ov.ctv_explicit       = flag_in_argv(argc, argv, { "-ctv", "--cache-type-v" }) || env_is_set("LLAMA_ARG_CACHE_TYPE_V");
    std::string par_str;
    if (flag_in_argv(argc, argv, { "-np", "--parallel" }, &par_str)) {
        ov.parallel_explicit = true;
        ov.parallel_value    = std::atoi(par_str.c_str());
    } else if (env_is_set("LLAMA_ARG_N_PARALLEL")) {
        ov.parallel_explicit = true;
        ov.parallel_value    = std::atoi(std::getenv("LLAMA_ARG_N_PARALLEL"));
    }
    if (flag_in_argv(argc, argv, { "-kvu", "--kv-unified" })) {
        ov.kv_unified_explicit = true;
        ov.kv_unified_value    = true;
    } else if (flag_in_argv(argc, argv, { "-no-kvu", "--no-kv-unified" })) {
        ov.kv_unified_explicit = true;
        ov.kv_unified_value    = false;
    } else if (env_is_set("LLAMA_ARG_KV_UNIFIED")) {
        ov.kv_unified_explicit = true;
        ov.kv_unified_value    = env_truthy("LLAMA_ARG_KV_UNIFIED", false);
    }
    ov.jinja_explicit     = flag_in_argv(argc, argv, { "--jinja", "--no-jinja" }) || env_is_set("LLAMA_ARG_JINJA");

    std::string cram_str;
    if (flag_in_argv(argc, argv, { "-cram", "--cache-ram" }, &cram_str)) {
        ov.cache_ram_explicit = true;
        ov.cache_ram_value    = std::atoi(cram_str.c_str());
    } else if (env_is_set("LLAMA_ARG_CACHE_RAM")) {
        ov.cache_ram_explicit = true;
        ov.cache_ram_value    = std::atoi(std::getenv("LLAMA_ARG_CACHE_RAM"));
    }

    std::string ctxcp_str;
    if (flag_in_argv(argc, argv, { "-ctxcp", "--ctx-checkpoints", "--swa-checkpoints" }, &ctxcp_str)) {
        ov.ctx_checkpoints_explicit = true;
        ov.ctx_checkpoints_value    = std::atoi(ctxcp_str.c_str());
    } else if (env_is_set("LLAMA_ARG_CTX_CHECKPOINTS")) {
        ov.ctx_checkpoints_explicit = true;
        ov.ctx_checkpoints_value    = std::atoi(std::getenv("LLAMA_ARG_CTX_CHECKPOINTS"));
    }
    ov.park_checkpoints_explicit = flag_in_argv(argc, argv, { "--cache-ram-park-checkpoints" }) || env_is_set("LLAMA_ARG_CACHE_RAM_PARK_CHECKPOINTS");

    std::string tskip_str;
    if (flag_in_argv(argc, argv, { "--moe-tail-skip" }, &tskip_str)) {
        ov.moe_tail_skip_explicit = true;
        ov.moe_tail_skip_value    = std::atoi(tskip_str.c_str());
    } else if (env_is_set("LLAMA_ARG_MOE_TAIL_SKIP")) {
        ov.moe_tail_skip_explicit = true;
        ov.moe_tail_skip_value    = std::atoi(std::getenv("LLAMA_ARG_MOE_TAIL_SKIP"));
    } else if (env_is_set("GGML_CUDA_MOE_TAIL_SKIP")) {
        ov.moe_tail_skip_explicit = true;
        ov.moe_tail_skip_value    = std::atoi(std::getenv("GGML_CUDA_MOE_TAIL_SKIP"));
    }

    ov.spec_type_explicit   = flag_in_argv(argc, argv, { "--spec-type" }) || env_is_set("LLAMA_ARG_SPEC_TYPE");
    ov.spec_n_max_explicit  = flag_in_argv(argc, argv, { "--spec-draft-n-max", "--draft-max", "--draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_MAX");
    ov.spec_n_min_explicit  = flag_in_argv(argc, argv, { "--spec-draft-n-min", "--draft-min" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_MIN");
    ov.spec_p_min_explicit  = flag_in_argv(argc, argv, { "--spec-draft-p-min", "--draft-p-min" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_P_MIN");
    ov.spec_vocab_explicit  = flag_in_argv(argc, argv, { "--spec-draft-vocab" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_VOCAB");
    ov.spec_ubatch_explicit = flag_in_argv(argc, argv, { "-ubd", "--spec-draft-ubatch-size", "--ubatch-size-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_UBATCH");
    ov.spec_ctk_explicit    = flag_in_argv(argc, argv, { "-ctkd", "--spec-draft-cache-type-k", "--cache-type-k-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K");
    ov.spec_ctv_explicit    = flag_in_argv(argc, argv, { "-ctvd", "--spec-draft-cache-type-v", "--cache-type-v-draft" }) || env_is_set("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V");

    ov.preload_env_explicit      = env_is_set("GGML_CUDA_MOE_CACHE_PRELOAD") || env_is_set("GGML_CUDA_MOE_CACHE_RANKING_PRELOAD");
    if (env_is_set("GGML_TP_EXPERT_PCT0")) {
        ov.pct0_env_explicit = true;
        ov.pct0_env_value    = std::atoi(std::getenv("GGML_TP_EXPERT_PCT0"));
    }
    if (env_is_set("GGML_CUDA_MOE_ARENA_MARGIN_MB")) {
        ov.margin_env_explicit = true;
        ov.margin_env_value    = std::atoll(std::getenv("GGML_CUDA_MOE_ARENA_MARGIN_MB"));
    }
    ov.arena_mb_env_explicit = env_is_set("GGML_CUDA_MOE_ARENA_MB");
    if (env_is_set("LLAMA_PLE_RAM")) {
        ov.ple_ram_env_explicit = true;
        ov.ple_ram_env_value    = (std::atoi(std::getenv("LLAMA_PLE_RAM")) != 0);
    }
    if (env_is_set("GGML_CUDA_MOE_CACHE_RESERVE_MB")) {
        ov.reserve_env_explicit = true;
        ov.reserve_env_value    = std::atoi(std::getenv("GGML_CUDA_MOE_CACHE_RESERVE_MB"));
    }
    if (env_is_set("GGML_CUDA_OOM_SPARE_MB")) {
        ov.oom_spare_env_explicit = true;
        ov.oom_spare_env_value    = std::atoi(std::getenv("GGML_CUDA_OOM_SPARE_MB"));
    }
    ov.shexp_stream_env_explicit = env_is_set("GGML_CUDA_MOE_SHEXP_STREAM");
    ov.hw_queues_env_explicit    = env_is_set("GPU_MAX_HW_QUEUES");
    ov.dflash_env_explicit       = env_is_set("LLAMA_DFLASH_NT") || env_is_set("LLAMA_DFLASH_HEAD_Q4") ||
                                   env_is_set("LLAMA_DFLASH_CONF") || env_is_set("LLAMA_DFLASH_FULL_WINDOW");
    ov.dflash_native_off         = env_is_set("LLAMA_DFLASH_NATIVE") && std::atoi(std::getenv("LLAMA_DFLASH_NATIVE")) == 0;
    ov.dflash_tree_off           = env_is_set("LLAMA_DFLASH_TREE") && std::atoi(std::getenv("LLAMA_DFLASH_TREE")) == 0;
    ov.q4k_planar_off            = env_is_set("GGML_CUDA_Q4K_PLANAR") && std::atoi(std::getenv("GGML_CUDA_Q4K_PLANAR")) == 0;
    ov.quant_wmma_off            = env_is_set("GGML_CUDA_QUANT_WMMA") && std::atoi(std::getenv("GGML_CUDA_QUANT_WMMA")) == 0;
    ov.tp_vocab_split_env_explicit = env_is_set("LLAMA_TP_VOCAB_SPLIT");
    if (flag_in_argv(argc, argv, { "--kv-host-sparse" })) {
        ov.kv_host_sparse_explicit = true;
        ov.kv_host_sparse_value    = true;
    } else if (flag_in_argv(argc, argv, { "--no-kv-host-sparse" })) {
        ov.kv_host_sparse_explicit = true;
        ov.kv_host_sparse_value    = false;
    } else if (env_is_set("LLAMA_ARG_KV_HOST_SPARSE")) {
        ov.kv_host_sparse_explicit = true;
        ov.kv_host_sparse_value    = env_truthy("LLAMA_ARG_KV_HOST_SPARSE", false);
    } else if (env_is_set("LLAMA_KV_HOST_SPARSE")) {
        ov.kv_host_sparse_explicit = true;
        ov.kv_host_sparse_value    = env_truthy("LLAMA_KV_HOST_SPARSE", false);
    }
    if (flag_in_argv(argc, argv, { "--ubatch-fit-nkv" })) {
        ov.ubatch_fit_nkv_explicit = true;
        ov.ubatch_fit_nkv_value    = true;
    } else if (flag_in_argv(argc, argv, { "--no-ubatch-fit-nkv" })) {
        ov.ubatch_fit_nkv_explicit = true;
        ov.ubatch_fit_nkv_value    = false;
    } else if (env_is_set("LLAMA_ARG_UBATCH_FIT_NKV")) {
        ov.ubatch_fit_nkv_explicit = true;
        ov.ubatch_fit_nkv_value    = env_truthy("LLAMA_ARG_UBATCH_FIT_NKV", false);
    } else if (env_is_set("LLAMA_UBATCH_FIT_BY_NKV")) {
        ov.ubatch_fit_nkv_explicit = true;
        ov.ubatch_fit_nkv_value    = env_truthy("LLAMA_UBATCH_FIT_BY_NKV", false);
    }
    if (flag_in_argv(argc, argv, { "--spec-skip-prefill-taps" })) {
        ov.spec_skip_prefill_taps_explicit = true;
        ov.spec_skip_prefill_taps_value    = true;
    } else if (flag_in_argv(argc, argv, { "--no-spec-skip-prefill-taps" })) {
        ov.spec_skip_prefill_taps_explicit = true;
        ov.spec_skip_prefill_taps_value    = false;
    } else if (env_is_set("LLAMA_ARG_SPEC_SKIP_PREFILL_TAPS")) {
        ov.spec_skip_prefill_taps_explicit = true;
        ov.spec_skip_prefill_taps_value    = env_truthy("LLAMA_ARG_SPEC_SKIP_PREFILL_TAPS", false);
    } else if (env_is_set("LLAMA_DFLASH_SKIP_TAPS")) {
        ov.spec_skip_prefill_taps_explicit = true;
        ov.spec_skip_prefill_taps_value    = env_truthy("LLAMA_DFLASH_SKIP_TAPS", false);
    }
    std::string spec_evict_str;
    if (flag_in_argv(argc, argv, { "--spec-prefill-evict" }, &spec_evict_str)) {
        ov.spec_prefill_evict_explicit = true;
        ov.spec_prefill_evict_value    = std::max(0, std::atoi(spec_evict_str.c_str()));
    } else if (env_is_set("LLAMA_ARG_SPEC_PREFILL_EVICT")) {
        ov.spec_prefill_evict_explicit = true;
        ov.spec_prefill_evict_value    = std::max(0, std::atoi(std::getenv("LLAMA_ARG_SPEC_PREFILL_EVICT")));
    } else if (env_is_set("LLAMA_DFLASH_PREFILL_EVICT_TOKENS")) {
        ov.spec_prefill_evict_explicit = true;
        ov.spec_prefill_evict_value    = std::max(0, std::atoi(std::getenv("LLAMA_DFLASH_PREFILL_EVICT_TOKENS")));
    }
    std::string deadline_str;
    if (flag_in_argv(argc, argv, { "--decode-deadline-ms" }, &deadline_str)) {
        ov.decode_deadline_ms_explicit = true;
        ov.decode_deadline_ms_value    = std::max(0, std::atoi(deadline_str.c_str()));
    } else if (env_is_set("LLAMA_ARG_DECODE_DEADLINE_MS")) {
        ov.decode_deadline_ms_explicit = true;
        ov.decode_deadline_ms_value    = std::max(0, std::atoi(std::getenv("LLAMA_ARG_DECODE_DEADLINE_MS")));
    } else if (env_is_set("LLAMA_DECODE_DEADLINE_MS")) {
        ov.decode_deadline_ms_explicit = true;
        ov.decode_deadline_ms_value    = std::max(0, std::atoi(std::getenv("LLAMA_DECODE_DEADLINE_MS")));
    }
    std::string mmproj_ttl_str;
    if (flag_in_argv(argc, argv, { "--mmproj-gpu-ttl" }, &mmproj_ttl_str)) {
        ov.mmproj_gpu_ttl_explicit = true;
        ov.mmproj_gpu_ttl_value    = std::max(0, std::atoi(mmproj_ttl_str.c_str()));
    } else if (env_is_set("LLAMA_ARG_MMPROJ_GPU_TTL")) {
        ov.mmproj_gpu_ttl_explicit = true;
        ov.mmproj_gpu_ttl_value    = std::max(0, std::atoi(std::getenv("LLAMA_ARG_MMPROJ_GPU_TTL")));
    } else if (env_is_set("LLAMA_MMPROJ_GPU_TTL")) {
        ov.mmproj_gpu_ttl_explicit = true;
        ov.mmproj_gpu_ttl_value    = std::max(0, std::atoi(std::getenv("LLAMA_MMPROJ_GPU_TTL")));
    }
    ov.nextgen_perf_enabled      = env_truthy("VALINOR_NEXTGEN_PERF", true);

    return ov;
}

valinor_plan valinor_compute_plan(
        const valinor_hw_snapshot    & hw,
        const valinor_model_snapshot & model,
        const valinor_user_overrides & ov) {
    valinor_plan plan;
    plan.hw    = hw;
    plan.model = model;

    if (ov.skip_for_meta_cmd) {
        plan.skip_reason = "meta command";
        return plan;
    }
    if (ov.auto_disabled) {
        plan.skip_reason = "disabled by user (--valinor-auto=off / VALINOR_AUTO=0)";
        return plan;
    }
    if (!hw.probed || hw.gpus.empty()) {
        plan.skip_reason = hw.is_windows
            ? "no accessible AMD GPUs detected via DXGI/D3DKMT"
            : "no accessible AMD ROCm GPUs detected via KFD/DRM sysfs";
        return plan;
    }
    if (!model.probed || !is_supported_valinor_arch(model.arch)) {
        plan.skip_reason = model.arch.empty()
            ? "no model specified or unreadable GGUF header"
            : ("non-Valinor architecture (" + model.arch + ")");
        return plan;
    }

    // Collect free discrete AMD GPUs, plus any free unified-memory APU (e.g. Strix Halo gfx1151).
    std::vector<valinor_gpu_info> free_dgpus;
    std::vector<valinor_gpu_info> all_dgpus;
    std::vector<valinor_gpu_info> free_unified;
    bool has_igpu = false;
    for (const auto & g : hw.gpus) {
        if (g.is_unified) {
            if (g.is_free) {
                free_unified.push_back(g);
            } else {
                has_igpu = true;
            }
            continue;
        }
        if (!g.is_discrete) {
            has_igpu = true;
            continue;
        }
        all_dgpus.push_back(g);
        if (g.is_free) {
            free_dgpus.push_back(g);
        }
    }

    // Prefer discrete GPUs whenever available; fall back to a qualifying unified-memory APU (Strix Halo).
    const bool use_unified_apu = free_dgpus.empty() && !free_unified.empty();
    if (free_dgpus.empty() && free_unified.empty()) {
        if (!all_dgpus.empty()) {
            plan.skip_reason = "discrete AMD GPU(s) detected, but none have sufficient free VRAM (>= 6 GiB on 8 GiB, >= 8 GiB on 12 GiB, >= 11 GiB on 16 GiB, >= 14 GiB on 20+ GiB cards)";
        } else {
            plan.skip_reason = "no discrete AMD GPU (>= 8 GiB VRAM) or qualifying Strix Halo unified APU (>= 16 GiB) detected";
        }
        return plan;
    }

    // -------------------------------------------------------------------------
    // 1. GPU selection & TP=2 vs single-GPU topology
    // -------------------------------------------------------------------------
    const bool user_forced_tp  = (ov.tp_explicit && ov.tp_value);
    const bool user_blocked_tp = (ov.tp_explicit && !ov.tp_value) ||
                                 (!user_forced_tp && (ov.split_mode_explicit ||
                                                      ov.main_gpu_explicit ||
                                                      ov.device_explicit));

    // Find a compatible pair of free discrete GPUs (matching RDNA generation: RDNA4, RDNA3, or RDNA2).
    int pair_a = -1;
    int pair_b = -1;
    for (size_t i = 0; i < free_dgpus.size() && pair_a < 0; ++i) {
        if (free_dgpus[i].arch != VALINOR_GPU_RDNA3 &&
            free_dgpus[i].arch != VALINOR_GPU_RDNA4 &&
            free_dgpus[i].arch != VALINOR_GPU_RDNA2) {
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

    const bool can_tp = (!use_unified_apu && pair_a >= 0 && pair_b >= 0);
    const bool want_same_gpu_tp = (!use_unified_apu && !can_tp && !user_blocked_tp &&
                                   ov.tp_explicit && ov.tp_value && ov.tp_same_gpu_explicit &&
                                   !free_dgpus.empty());
    plan.use_tp      = (can_tp && !user_blocked_tp) || want_same_gpu_tp;
    plan.same_gpu_tp = want_same_gpu_tp;

    valinor_gpu_info gpu0 = use_unified_apu ? free_unified[0] : free_dgpus[0];
    valinor_gpu_info gpu1;
    bool has_gpu1 = false;

    if (plan.use_tp && !plan.same_gpu_tp) {
        gpu0 = free_dgpus[(size_t) pair_a];
        gpu1 = free_dgpus[(size_t) pair_b];
        has_gpu1 = true;

        // Mixed-VRAM pair (e.g. 7900 XT 20 GiB + 7900 XTX 24 GiB, or W7800 32 GiB + W7900 48 GiB):
        // when the user did NOT pin HIP_VISIBLE_DEVICES, place the card with more free VRAM on rank 0.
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
        // Single GPU (or opt-in same-GPU TP diagnostic mode): pick the free GPU with the largest free VRAM.
        const auto & pool = use_unified_apu ? free_unified : free_dgpus;
        if (!hw.hip_visible_explicit) {
            auto best = std::max_element(pool.begin(), pool.end(),
                [](const valinor_gpu_info & a, const valinor_gpu_info & b) {
                    return a.vram_free_mib < b.vram_free_mib;
                });
            gpu0 = *best;
            if (has_igpu || all_dgpus.size() > 1 || (!use_unified_apu && !free_unified.empty())) {
                plan.set_hip_visible   = true;
                plan.hip_visible_value = std::to_string(gpu0.kfd_index);
            }
        } else {
            gpu0 = pool[0];
        }
        plan.selected_kfd_indices = { gpu0.kfd_index };
        if (!ov.device_explicit && !ov.split_mode_explicit && !ov.main_gpu_explicit) {
            plan.device_name = "ROCm" + std::to_string(plan.set_hip_visible ? 0 : std::max(0, gpu0.rocm_ordinal));
        }

        if (plan.same_gpu_tp) {
            plan.tp_expert_pct0 = 50;
            plan.warnings.push_back("same-GPU TP diagnostic mode enabled (2 virtual ranks sharing 1 physical GPU)");
        } else if (all_dgpus.size() >= 2 && free_dgpus.size() == 1 && !user_blocked_tp) {
            plan.warnings.push_back("second discrete GPU is busy (insufficient free VRAM); falling back to single-GPU mode");
        }
    }

    const valinor_gpu_arch active_arch = gpu0.arch;
    const bool is_rdna3_or_4 = (active_arch == VALINOR_GPU_RDNA3 || active_arch == VALINOR_GPU_RDNA4);
    const uint64_t min_free_vram_mib = plan.same_gpu_tp
        ? (gpu0.vram_free_mib / 2)
        : (has_gpu1 ? std::min(gpu0.vram_free_mib, gpu1.vram_free_mib) : gpu0.vram_free_mib);

    const bool is_nemochonk    = (model.arch == "nemochonk");
    const bool is_qwen4exp     = (model.arch == "qwen4exp");
    const bool is_muse_glimmer = (model.arch == "muse-glimmer");
    const bool is_nemotron_h   = (model.arch == "nemotron_h_moe");
    const bool is_qwen38       = is_qwen4exp && (model.expert_count == 0 || model.expert_count >= 512);

    // Dense-model TP VRAM check (muse-glimmer): load-time TP requires all layers on GPU.
    // If a huge quant (e.g. BF16 51.9 GiB on 2x 20 GiB) exceeds per-rank free VRAM, fall back
    // cleanly to layer-split / partial offload unless the user explicitly forced LLAMA_TP=1.
    const double dense_mib_total = (double) model.dense_bytes / (double) VALINOR_MIB;
    if (is_muse_glimmer && plan.use_tp && !plan.same_gpu_tp && !(ov.tp_explicit && ov.tp_value)) {
        const double dense_rank_est = dense_mib_total * 0.53 + 256.0;
        if (dense_mib_total > 0.0 && dense_rank_est + 1536.0 > (double) min_free_vram_mib) {
            plan.use_tp = false;
            plan.device_name.clear();
            plan.set_hip_visible = false;
            plan.hip_visible_value.clear();
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                    "muse-glimmer dense weights (~%.1f GiB/rank) exceed per-GPU free VRAM (%.1f GiB); "
                    "disabling auto-TP so llama-server can layer-split / partially offload",
                    dense_rank_est / 1024.0, (double) min_free_vram_mib / 1024.0);
            plan.warnings.push_back(buf);
        }
    }

    // Dense-weight safety guard for tight 8 GiB-class GPUs on MoE models (prevents guaranteed VRAM OOM on 5+ GiB dense weights).
    if (!is_muse_glimmer && !plan.same_gpu_tp && min_free_vram_mib < 8192 && dense_mib_total > 0.0) {
        const double dense_per_rank = dense_mib_total * (plan.use_tp ? 0.60 : 1.0);
        if (dense_per_rank + 2560.0 > (double) min_free_vram_mib) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                    "free VRAM (%llu MiB) is too tight for model dense weights (~%.0f MiB/rank) + KV/scratch; use a 12+ GiB GPU or smaller model",
                    (unsigned long long) min_free_vram_mib, dense_per_rank);
            plan.skip_reason = buf;
            return plan;
        }
    }

    plan.active = true;

    // -------------------------------------------------------------------------
    // 2. Context size, lazy mmproj, and sparse-KV host offload
    // -------------------------------------------------------------------------
    bool muse_partial_offload = false;
    bool muse_draft_head_q4   = false;
    bool muse_draft_weight_q4 = false;
    double muse_avail_kv_mib  = 0.0;

    if (is_muse_glimmer) {
        const double dense_rank_est = plan.use_tp
            ? (dense_mib_total * 0.53 + 256.0)
            : (dense_mib_total + 256.0);
        const bool muse_mmproj_host = ov.mmproj_no_offload || (ov.mmproj_lazy_gpu_explicit && ov.mmproj_lazy_gpu_value);
        const double mmproj_mib = muse_mmproj_host
            ? 0.0
            : ((double) model.mmproj_bytes / (double) VALINOR_MIB);
        double draft_vram_mib = 0.0;
        if (model.draft_kind != VALINOR_DRAFT_NONE) {
            if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
                // Q4_0 drafter weights + 202k head save ~2.05 GiB VRAM and ~3.3 ms/step on Muse-Glimmer
                // even on 2x TP where raw VRAM is ample (4345 MiB -> 2290 MiB).
                muse_draft_head_q4   = true;
                muse_draft_weight_q4 = true;
            } else {
                const double post_w_free = (double) gpu0.vram_free_mib - dense_rank_est - mmproj_mib;
                if (post_w_free < 8192.0) {
                    muse_draft_head_q4 = true;
                }
                if (post_w_free < 6144.0) {
                    muse_draft_weight_q4 = true;
                }
            }
            // 2.8B DFlash2 drafter + 202k head: ~4.4 GiB in Q8_0, ~3.7 GiB w/ Q4 head, ~2.4 GiB w/ Q4 weights+head
            // Plus multi-slot native DFlash2 per-slot FP16 KV rings (~18 MiB/extra slot) & batch scratch (~32 MiB)
            const int eff_par = (ov.parallel_explicit && ov.parallel_value > 1) ? ov.parallel_value : 1;
            const double extra_slots_mib = (eff_par > 1 && eff_par <= 32 && !ov.dflash_native_off)
                ? (18.0 * (double) (eff_par - 1) + 32.0)
                : 0.0;
            draft_vram_mib = (muse_draft_weight_q4 ? 2450.0 : (muse_draft_head_q4 ? 3700.0 : 4400.0)) + extra_slots_mib;
        }

        if (!plan.use_tp && dense_mib_total > 0.0 && dense_mib_total + 1536.0 > (double) gpu0.vram_free_mib) {
            muse_partial_offload = true;
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                    "muse-glimmer weights (%.1f GiB) exceed single-GPU free VRAM (%.1f GiB); leaving -ngl auto for partial offload",
                    dense_mib_total / 1024.0, (double) gpu0.vram_free_mib / 1024.0);
            plan.warnings.push_back(buf);
        }

        const double rank0_free = plan.same_gpu_tp ? (double) (gpu0.vram_free_mib / 2) : (double) gpu0.vram_free_mib;
        muse_avail_kv_mib = muse_partial_offload
            ? 2048.0
            : (rank0_free - dense_rank_est - draft_vram_mib - mmproj_mib - 1024.0);

        if (!ov.ctx_explicit) {
            if (muse_avail_kv_mib >= 2560.0) {
                plan.n_ctx = 262144;
            } else if (muse_avail_kv_mib >= 1536.0) {
                plan.n_ctx = 131072;
            } else if (muse_avail_kv_mib >= 1024.0) {
                plan.n_ctx = 65536;
            } else if (muse_avail_kv_mib >= 512.0) {
                plan.n_ctx = 32768;
            } else {
                plan.n_ctx = 16384;
            }
        } else {
            plan.n_ctx         = ov.ctx_value > 0 ? ov.ctx_value : 262144;
            plan.ctx_from_user = true;
        }
    } else if (is_nemotron_h) {
        // Hybrid Mamba-2 + 6-layer GQA-2 has ultra-compact KV+SSM state (~362 MiB at 262K 1x, ~181 MiB/rank TP=2),
        // so 262K fits comfortably on 16+ GiB GPUs (including Windows desktop headroom).
        if (!ov.ctx_explicit) {
            if (min_free_vram_mib >= 13312) {
                plan.n_ctx = 262144;
            } else if (min_free_vram_mib >= 10240) {
                plan.n_ctx = 131072;
            } else if (min_free_vram_mib >= 7168) {
                plan.n_ctx = 65536;
            } else {
                plan.n_ctx = 32768;
            }
            if (model.draft_kind != VALINOR_DRAFT_NONE && min_free_vram_mib < 10240) {
                plan.n_ctx = std::min(plan.n_ctx, 32768);
            }
        } else {
            plan.n_ctx         = ov.ctx_value > 0 ? ov.ctx_value : 262144;
            plan.ctx_from_user = true;
        }
    } else if (!ov.ctx_explicit) {
        if (min_free_vram_mib >= 18432) {
            plan.n_ctx = 262144;
        } else if (min_free_vram_mib >= 14336) {
            plan.n_ctx = 131072;
        } else if (min_free_vram_mib >= 11264) {
            plan.n_ctx = 65536;
        } else if (min_free_vram_mib >= 8192) {
            plan.n_ctx = 32768;
        } else {
            plan.n_ctx = 16384;
        }
        // Keep extra VRAM safety margin when a drafter shares a tight (< 10 GiB free) GPU.
        if (model.draft_kind != VALINOR_DRAFT_NONE) {
            if (min_free_vram_mib < 8192) {
                plan.n_ctx = std::min(plan.n_ctx, 16384);
            } else if (min_free_vram_mib < 10240) {
                plan.n_ctx = std::min(plan.n_ctx, 32768);
            }
        }
    } else {
        plan.n_ctx         = ov.ctx_value > 0 ? ov.ctx_value : 262144;
        plan.ctx_from_user = true;
    }

    int64_t raw_avail_mib = (int64_t) hw.ram_avail_mib;
    const int64_t expert_mib    = (int64_t) (model.expert_bytes / VALINOR_MIB);
    const int64_t ple_mib       = (int64_t) (model.ple_bytes    / VALINOR_MIB);
    plan.has_ple                = (ple_mib > 0);
#if defined(__linux__)
    if (const char * memd_sock = std::getenv("VALINOR_MEMD_SOCK"); memd_sock && memd_sock[0] != '\0') {
        const uint64_t memd_bytes = valinor_memd_query_resident_bytes(memd_sock);
        if (memd_bytes > 0 && raw_avail_mib > 0) {
            const int64_t memd_mib = (int64_t) (memd_bytes / VALINOR_MIB);
            const int64_t credit = std::min(memd_mib, expert_mib + ple_mib);
            raw_avail_mib = std::min<int64_t>((int64_t) hw.ram_total_mib, raw_avail_mib + credit);
        }
    }
#endif

    // Phase 3: RAM-resident --mmproj (--mmproj-lazy-gpu):
    // On discrete-GPU MoE models, keeping mmproj in host RAM and staging into moe-cache on vision calls
    // frees ~1.25+ GiB of hot expert VRAM (+5.8-7.4% text decode, -25% startup, ~18-21 ms staging)
    // as long as host RAM comfortably holds experts + mmproj + OS margin (never pushing experts to disk).
    if (!model.mmproj_path.empty() && model.mmproj_bytes > 0 && !ov.mmproj_no_offload) {
        if (ov.mmproj_lazy_gpu_explicit) {
            plan.mmproj_lazy_gpu           = ov.mmproj_lazy_gpu_value;
            plan.mmproj_lazy_gpu_from_user = true;
        } else if (!is_muse_glimmer && !gpu0.is_unified) {
            const int64_t cand_mm_mib = (int64_t) (model.mmproj_bytes / VALINOR_MIB);
            const int64_t est_pct     = hw.is_windows ? 100 : 85;
            const int64_t est_margin  = std::clamp<int64_t>(round_down_512((raw_avail_mib * est_pct) / 1000), 2048, 10240);
            if (raw_avail_mib > 0 && raw_avail_mib >= expert_mib + cand_mm_mib + est_margin + 2048) {
                plan.mmproj_lazy_gpu = true;
            }
        }
    } else if (ov.mmproj_lazy_gpu_explicit) {
        plan.mmproj_lazy_gpu           = ov.mmproj_lazy_gpu_value;
        plan.mmproj_lazy_gpu_from_user = true;
    }

    const int64_t mmproj_cpu_mib = ((ov.mmproj_no_offload || plan.mmproj_lazy_gpu) && model.mmproj_bytes > 0)
        ? (int64_t) (model.mmproj_bytes / VALINOR_MIB)
        : 0;

    // Intelligent sparse-KV host offload policy (--kv-host-sparse):
    // - Explicit user --kv-host-sparse / --no-kv-host-sparse / LLAMA_KV_HOST_SPARSE always wins.
    // - High-VRAM dual-GPU TP setups (>= 2x 20 GiB class, min_free >= 18 GiB/card => 40+ GiB combined VRAM)
    //   keep sparse KV in VRAM (--no-kv-host-sparse) by default through 512K+ context (+15-18% decode vs PCIe
    //   host sparse KV, freeing 3.3-4.2 GiB host RAM while keeping ~97.7%+ MoE cache hit rate), only auto-enabling
    //   host sparse KV under extreme footprints (>= 3.5 GiB AND >= 22% of post-dense VRAM per card, e.g. 1M Qwen4/3.8).
    // - On single-GPU or <= 16 GiB/card setups, auto-enable when host RAM comfortably holds experts + sparse KV +
    //   OS margin (never pushing experts into PARTIAL_ARENA/WIN_PAGING) AND either:
    //     (a) long context (> 262K, e.g. 512K-1M) on < 32 GiB-free cards, OR
    //     (b) sparse KV would eat >= 1.5 GiB and >= 14% of post-dense free VRAM per card (e.g. 16 GiB 9070 XT @ 262K Qwen4).
    if (!is_muse_glimmer && !is_nemotron_h) {
        if (ov.kv_host_sparse_explicit) {
            plan.kv_host_sparse           = ov.kv_host_sparse_value;
            plan.kv_host_sparse_from_user = true;
        } else if (!gpu0.is_unified) {
            const int64_t cand_host_kv_mib = estimate_sparse_kv_host_mib(model, plan.n_ctx, plan.use_tp);
            const double  vram_kv_saved    = estimate_kv_per_rank_mib(model, plan.n_ctx, plan.use_tp, false) -
                                             estimate_kv_per_rank_mib(model, plan.n_ctx, plan.use_tp, true);
            const double  dense_rank_mib   = (dense_mib_total > 0.0 ? dense_mib_total : (is_nemochonk ? 4400.0 : 5200.0)) *
                                             (plan.use_tp ? 0.60 : 1.0);
            double draft_vram_mib = 0.0;
            if (model.draft_kind != VALINOR_DRAFT_NONE) {
                draft_vram_mib = std::max(1024.0, (double) model.draft_bytes / (double) VALINOR_MIB + 512.0);
            }
            const double  post_dense_vram    = std::max(1024.0, (double) min_free_vram_mib - dense_rank_mib - draft_vram_mib);
            const int64_t est_pct            = hw.is_windows ? 100 : 85;
            const int64_t est_margin         = std::clamp<int64_t>(round_down_512((raw_avail_mib * est_pct) / 1000), 2048, 10240);
            const bool    ram_can_afford     = (raw_avail_mib > 0) &&
                                               (raw_avail_mib - mmproj_cpu_mib >= expert_mib + cand_host_kv_mib + est_margin + 2048);
            const bool    high_vram_dual_gpu = (plan.use_tp && !plan.same_gpu_tp && min_free_vram_mib >= 18432);
            const bool    long_ctx_vram      = (!high_vram_dual_gpu && plan.n_ctx > 262144 && min_free_vram_mib < 32768);
            const bool    tight_vram_kv      = high_vram_dual_gpu
                ? (vram_kv_saved >= 3584.0 && vram_kv_saved >= 0.22 * post_dense_vram)
                : (vram_kv_saved >= 1536.0 && vram_kv_saved >= 0.14 * post_dense_vram);
            if (ram_can_afford && (long_ctx_vram || tight_vram_kv)) {
                plan.kv_host_sparse = true;
            }
        }
    }
    plan.kv_host_sparse_mib = plan.kv_host_sparse ? estimate_sparse_kv_host_mib(model, plan.n_ctx, plan.use_tp) : 0;

    // -------------------------------------------------------------------------
    // 3. Continuous RAM-aware host tier sizing (handles any host RAM: 16..512 GB)
    // -------------------------------------------------------------------------
    const int64_t reserved_host_mib = mmproj_cpu_mib + plan.kv_host_sparse_mib;
    const int64_t avail_mib     = raw_avail_mib > reserved_host_mib ? (raw_avail_mib - reserved_host_mib) : 0;

    int64_t margin_mib = 4096;
    if (ov.margin_env_explicit && ov.margin_env_value >= 0) {
        margin_mib            = ov.margin_env_value;
        plan.margin_from_user = true;
    } else if (avail_mib > 0) {
        // Proportional OS/runtime safety margin sized from CURRENTLY FREE/AVAILABLE RAM
        // (8.5% Linux, 10% Windows) rounded to 512 MiB, avoiding brittle 32/64/128 GB step cliffs
        // and gracefully scaling down on low-free-RAM hosts instead of starving the arena.
        const int64_t pct = hw.is_windows ? 100 : 85; // per-mille
        int64_t min_m = hw.is_windows
            ? (avail_mib < 24576 ? 2048 : 3072)
            : (avail_mib < 20480 ? 1536 : 2048);
        if (avail_mib < (hw.is_windows ? 8192 : 6144)) {
            min_m = std::min<int64_t>(min_m, std::max<int64_t>(1024, round_down_512(avail_mib / 3)));
        }
        const int64_t max_m = 10240;
        margin_mib = std::clamp<int64_t>(round_down_512((avail_mib * pct) / 1000), min_m, max_m);

        // Unified-memory APUs share LPDDR5X with the GPU; keep extra host margin to avoid double-pressure.
        if (gpu0.is_unified && avail_mib >= 32768) {
            margin_mib = std::max<int64_t>(margin_mib, 6144);
        }

        // Gentle PIN_ALL rescue nudge (up to -1024 MiB, floored at min_m) if experts barely miss fitting in RAM.
        if (!gpu0.is_unified && expert_mib > 0) {
            const int64_t nudge_margin = std::max<int64_t>(min_m, margin_mib - 1024);
            if (expert_mib > avail_mib - margin_mib && expert_mib <= avail_mib - nudge_margin) {
                margin_mib = nudge_margin;
            }
        }

        // Under SSD streaming (Linux PARTIAL_ARENA / Windows WIN_ARENA), the host arena greedily
        // consumes RAM right up to (live_avail - margin) with zero spare expert headroom left over
        // for disk-backed PLE, KFD/WDDM page tables, long-prompt scratch, or active desktop apps.
        // Raise the streaming margin proportionally to currently free RAM (11% Linux, 15% Windows),
        // and add a smooth active-pressure cushion when >25% of total RAM is already occupied by
        // other running processes (capped at 20% Linux / 25% Windows of currently free RAM so
        // low-free-RAM hosts still keep 75-80% of free RAM for the expert arena).
        const int64_t check_room = avail_mib > margin_mib ? (avail_mib - margin_mib) : 0;
        const bool will_be_partial = (expert_mib > 0 && expert_mib > check_room);
        if (!gpu0.is_unified && will_be_partial) {
            const int64_t stream_pct = hw.is_windows ? 150 : 110;
            const int64_t stream_cap = hw.is_windows ? 12288 : 10240;
            int64_t partial_m = std::clamp<int64_t>(round_down_512((avail_mib * stream_pct) / 1000), min_m, stream_cap);
            if (avail_mib >= 48 * 1024) {
                partial_m = std::max<int64_t>(partial_m, hw.is_windows ? 7168 : 6144);
            }
            if (hw.ram_total_mib > 0 && (uint64_t) raw_avail_mib < hw.ram_total_mib) {
                const int64_t in_use_mib = (int64_t) (hw.ram_total_mib - (uint64_t) raw_avail_mib);
                const int64_t quiet_in_use = (int64_t) (hw.ram_total_mib / 4);
                if (in_use_mib > quiet_in_use) {
                    const int64_t pressure_add = std::min<int64_t>(2048, round_down_512((in_use_mib - quiet_in_use) / 16));
                    const int64_t avail_share_cap = std::max<int64_t>(
                            min_m, round_down_512((avail_mib * (hw.is_windows ? 250 : 200)) / 1000));
                    partial_m = std::min<int64_t>(stream_cap, std::min<int64_t>(avail_share_cap, partial_m + pressure_add));
                }
            }
            if (plan.use_tp && !plan.same_gpu_tp) {
                partial_m = std::min<int64_t>(partial_m + 2048, hw.is_windows ? 14336 : 12288);
            }
            margin_mib = std::max<int64_t>(margin_mib, partial_m);
        }
    }
    plan.arena_margin_mib = margin_mib;

    const int64_t ram_room_mib = avail_mib > margin_mib ? (avail_mib - margin_mib) : 0;

    plan.partial_arena_expected = (!is_muse_glimmer && avail_mib > 0 && expert_mib > 0 && expert_mib > ram_room_mib);
    if (is_muse_glimmer) {
        plan.host_tier_desc = muse_partial_offload ? "DENSE_PARTIAL" : "DENSE_VRAM";
    } else if (hw.is_windows) {
        plan.host_tier_desc = plan.partial_arena_expected ? "WIN_ARENA" : "WIN_PAGE_CACHE";
    } else {
        plan.host_tier_desc = plan.partial_arena_expected ? "PARTIAL_ARENA" : "PIN_ALL";
    }

    // PLE (per_layer_token_embd) n-gram hash table decision:
    // Mirrors llama-model.cpp (host + ple + 2 * margin <= room), and also leaves PLE on disk
    // (emitting LLAMA_PLE_RAM=0) if an explicit user --cache-ram would not fit alongside a RAM-resident PLE.
    if (ple_mib > 0) {
        const bool llama_model_ple_fits = (avail_mib > 0 && !plan.partial_arena_expected &&
                                           (expert_mib + ple_mib + 2 * margin_mib <= avail_mib));
        if (ov.ple_ram_env_explicit) {
            plan.ple_ram_from_user = true;
            plan.ple_in_ram        = ov.ple_ram_env_value;
            if (plan.ple_in_ram && avail_mib > 0 && (expert_mib + ple_mib + margin_mib > avail_mib)) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                        "LLAMA_PLE_RAM=1 forced by user, but experts (%.1f GiB) + PLE (%.1f GiB) exceed available RAM room (%.1f GiB)",
                        (double) expert_mib / 1024.0, (double) ple_mib / 1024.0, (double) ram_room_mib / 1024.0);
                plan.warnings.push_back(buf);
            }
        } else {
            plan.ple_in_ram = llama_model_ple_fits;
            if (plan.ple_in_ram && ov.cache_ram_explicit && ov.cache_ram_value != 0) {
                // Leave 1024 MiB buffer for runtime/context overhead between llama_model_load and server-context cache_ram clamp.
                const int64_t post_ple_cache_room = avail_mib - expert_mib - ple_mib - margin_mib - 1024;
                if (ov.cache_ram_value < 0 || (int64_t) ov.cache_ram_value > post_ple_cache_room) {
                    plan.ple_in_ram       = false;
                    plan.emit_ple_ram_env = true;
                    char buf[256];
                    if (ov.cache_ram_value < 0) {
                        std::snprintf(buf, sizeof(buf),
                                "PLE table (%.1f GiB) left on disk (LLAMA_PLE_RAM=0) to give unlimited --cache-ram room alongside experts (%.1f GiB)",
                                (double) ple_mib / 1024.0, (double) expert_mib / 1024.0);
                    } else {
                        std::snprintf(buf, sizeof(buf),
                                "PLE table (%.1f GiB) left on disk (LLAMA_PLE_RAM=0) so requested --cache-ram %d MiB fits alongside experts (%.1f GiB)",
                                (double) ple_mib / 1024.0, ov.cache_ram_value, (double) expert_mib / 1024.0);
                    }
                    plan.warnings.push_back(buf);
                }
            }
            if (!plan.ple_in_ram) {
                // Ensure llama-model.cpp agrees with Autopilot even if live MemAvailable fluctuates slightly at load time.
                plan.emit_ple_ram_env = true;
            }
        }
    }

    const int64_t resident_host_mib = expert_mib + (plan.ple_in_ram ? ple_mib : 0);
    const int64_t headroom_mib      = ram_room_mib - resident_host_mib;

    if (ov.cache_ram_explicit) {
        plan.cache_ram_mib       = ov.cache_ram_value;
        plan.cache_ram_from_user = true;
    } else if (avail_mib > 0) {
        if (plan.partial_arena_expected || headroom_mib < 6144) {
            plan.cache_ram_mib = 0; // protect host expert arena / page cache from prompt-cache RAM pressure
        } else {
            // Smoothly allocate excess headroom above a 4 GiB safety buffer.
            // When a large PLE table is mmap'd on disk, stay gentler so plenty of OS page cache stays warm for PLE reads.
            const int64_t excess_mib  = headroom_mib - 4096;
            const bool    ple_on_disk = (ple_mib > 0 && !plan.ple_in_ram);
            const int64_t share_pct   = ple_on_disk ? (hw.is_windows ? 25 : 30) : (hw.is_windows ? 40 : 45);
            const int64_t cache_cap   = gpu0.is_unified ? 8192 : (ple_on_disk ? 12288 : 32768);
            plan.cache_ram_mib = (int32_t) std::clamp<int64_t>(
                    round_down_512((excess_mib * share_pct) / 100), 1024, cache_cap);
        }
    } else {
        plan.cache_ram_mib = 4096;
    }

    if (ov.ctx_checkpoints_explicit && ov.ctx_checkpoints_value >= 0) {
        plan.ctx_checkpoints           = ov.ctx_checkpoints_value;
        plan.ctx_checkpoints_from_user = true;
    } else if (plan.partial_arena_expected || plan.cache_ram_mib == 0) {
        // Under PARTIAL_ARENA or tight RAM (cache_ram=0), leaving llama.cpp's default of 32
        // checkpoints lets hybrid GDN models (Qwen3.8 ~115 MiB/ckpt) grow by ~3.7 GiB of
        // anonymous RAM AFTER the mlocked host expert arena is sized. Cap to 4 (~460 MiB;
        // or 2 on < 36 GiB avail) so multi-turn sequential chat keeps reuse without OOM.
        plan.ctx_checkpoints  = (avail_mib > 0 && avail_mib < 36 * 1024) ? 2 : 4;
        plan.park_checkpoints = 0;
    } else if (plan.cache_ram_mib > 0 && plan.cache_ram_mib <= 2048) {
        plan.ctx_checkpoints  = 4;
        plan.park_checkpoints = 1;
    }

    if (plan.partial_arena_expected) {
        char buf[320];
        if (hw.is_windows) {
            std::snprintf(buf, sizeof(buf),
                    "experts (%.1f GiB) exceed available RAM room (%.1f GiB after %lld MiB margin): "
                    "using bounded Windows Direct-I/O host arena with --cache-ram 0 (cold experts stream from SSD)",
                    (double) expert_mib / 1024.0, (double) ram_room_mib / 1024.0, (long long) margin_mib);
        } else {
            std::snprintf(buf, sizeof(buf),
                    "experts (%.1f GiB) exceed available RAM room (%.1f GiB after %lld MiB margin): "
                    "using partial host arena with --cache-ram 0 (cold experts stream from SSD)",
                    (double) expert_mib / 1024.0, (double) ram_room_mib / 1024.0, (long long) margin_mib);
        }
        plan.warnings.push_back(buf);
        if (ram_room_mib <= 2048) {
            std::snprintf(buf, sizeof(buf),
                    "currently free host RAM room is very low (%.1f GiB after %lld MiB margin): "
                    "close other applications or lower GGML_CUDA_MOE_ARENA_MARGIN_MB for faster SSD streaming",
                    (double) ram_room_mib / 1024.0, (long long) margin_mib);
            plan.warnings.push_back(buf);
        }
    }

    // -------------------------------------------------------------------------
    // 4. Model-specific CLI defaults & env vars
    // -------------------------------------------------------------------------
    plan.n_gpu_layers   = (is_muse_glimmer && muse_partial_offload) ? -1 : 99;
    plan.set_flash_attn = true;
    plan.set_kv_q8_q4   = true;
    plan.set_jinja      = true;
    plan.set_parallel_1 = true;

    // Multi-slot KV unification: llama-server only auto-enables --kv-unified when -np is auto (-1).
    // Passing an explicit -np N (N > 1) without -kvu leaves kv_unified=false (n_stream=N), which
    // disables sparse QSA/DSA pos_mode on qwen4exp/nemochonk (exploding prefill compute VRAM and
    // disabling fused QSA decode) and statically partitions the KV pool on dense models.
    if (ov.parallel_explicit && ov.parallel_value > 1) {
        if (ov.kv_unified_explicit) {
            plan.set_kv_unified       = ov.kv_unified_value;
            plan.kv_unified_from_user = true;
            if (!ov.kv_unified_value && (is_qwen4exp || is_nemochonk)) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                        "--parallel %d with --no-kv-unified disables sparse pos_mode (n_stream=%d), increasing prefill compute VRAM and disabling fused QSA/DSA decode; prefer --kv-unified or --parallel 1",
                        ov.parallel_value, ov.parallel_value);
                plan.warnings.push_back(buf);
            }
        } else {
            plan.set_kv_unified = true;
            char buf[256];
            if (is_qwen4exp || is_nemochonk) {
                std::snprintf(buf, sizeof(buf),
                        "--parallel %d set without --kv-unified; auto-enabling --kv-unified to keep sparse pos_mode active (pass --no-kv-unified to force per-slot streams)",
                        ov.parallel_value);
            } else {
                std::snprintf(buf, sizeof(buf),
                        "--parallel %d set without --kv-unified; auto-enabling --kv-unified to share the KV pool across slots (pass --no-kv-unified to disable)",
                        ov.parallel_value);
            }
            plan.warnings.push_back(buf);
        }
    } else if (ov.kv_unified_explicit) {
        plan.set_kv_unified       = ov.kv_unified_value;
        plan.kv_unified_from_user = true;
    }

    // Concurrency decode-deadline scheduling: auto-enable 200 ms target max decoder gap when --parallel > 1
    // (never enabled on --parallel 1 so single-stream prefill & decode behavior is 100% unchanged).
    if (ov.decode_deadline_ms_explicit) {
        plan.decode_deadline_ms        = ov.decode_deadline_ms_value;
        plan.decode_deadline_from_user = true;
    } else if (ov.parallel_explicit && ov.parallel_value > 1) {
        plan.decode_deadline_ms = 200;
    }

    // Multi-slot vision TTL: retain lazy-loaded mmproj weights briefly across concurrent bursts on dense Muse.
    if (ov.mmproj_gpu_ttl_explicit) {
        plan.mmproj_gpu_ttl_sec       = ov.mmproj_gpu_ttl_value;
        plan.mmproj_gpu_ttl_from_user = true;
    } else if (is_muse_glimmer && plan.mmproj_lazy_gpu && ov.parallel_explicit && ov.parallel_value > 1) {
        plan.mmproj_gpu_ttl_sec = 10;
    }

    if (is_muse_glimmer) {
        plan.add_cpu_moe = false;
        if (!plan.same_gpu_tp && muse_avail_kv_mib >= 3072.0) {
            plan.n_batch  = 4096;
            plan.n_ubatch = 4096;
        } else if (muse_avail_kv_mib >= 1536.0) {
            plan.n_batch  = 2048;
            plan.n_ubatch = 2048;
        } else {
            plan.n_batch  = 1024;
            plan.n_ubatch = 1024;
        }
    } else if (is_nemochonk) {
        plan.add_cpu_moe = true;
        if (!plan.same_gpu_tp && min_free_vram_mib >= 18432 && headroom_mib >= 16 * 1024 && expert_mib >= 30 * 1024) {
            const int32_t b = ov.nextgen_perf_enabled ? 16384 : (expert_mib >= 40 * 1024 ? 4096 : 2048);
            plan.n_batch  = b;
            plan.n_ubatch = b;
        } else {
            plan.n_batch  = 2048;
            plan.n_ubatch = 2048;
        }
    } else if (is_qwen4exp) {
        plan.add_cpu_moe = true;
        if (plan.same_gpu_tp || min_free_vram_mib < 8192) {
            plan.n_batch  = 2048;
            plan.n_ubatch = 2048;
        } else if (min_free_vram_mib < 11264) {
            plan.n_batch  = 4096;
            plan.n_ubatch = 4096;
        } else if (min_free_vram_mib < 18432) {
            // 16 GiB class (9070 XT, 9060 XT 16G, 7800 XT, 7900 GRE, 6800/6900/6950 XT):
            // 8192 single-GPU avoids large scratch spikes while keeping peak prefill; 16384 for TP=2.
            const int32_t b = (plan.use_tp && !plan.partial_arena_expected && (avail_mib == 0 || avail_mib >= 48 * 1024))
                ? 16384 : 8192;
            plan.n_batch  = b;
            plan.n_ubatch = b;
        } else if (plan.partial_arena_expected || (avail_mib > 0 && avail_mib < 48 * 1024)) {
            plan.n_batch  = 8192;
            plan.n_ubatch = 8192;
        } else {
            plan.n_batch  = 32768;
            plan.n_ubatch = 32768;
        }
        if (is_qwen38) {
            plan.moe_tail_skip = 5;
        }
    } else if (is_nemotron_h) {
        plan.add_cpu_moe = true;
        if (plan.same_gpu_tp || min_free_vram_mib < 8192) {
            plan.n_batch  = 2048;
            plan.n_ubatch = 2048;
        } else if (min_free_vram_mib < 11264) {
            plan.n_batch  = 4096;
            plan.n_ubatch = 4096;
        } else {
            // 12+ GiB GPUs (1x and 2x TP): 8192 is the L2/LLC sweet spot for Mamba-2 SSD + 128-expert
            // MoE prefill on both RDNA3 (gfx1100: +14.8% vs 16384) and RDNA4 (gfx1201), while halving
            // prefill scratch VRAM and boot time.
            plan.n_batch  = 8192;
            plan.n_ubatch = 8192;
        }
    }

    // Reflect explicit CLI/env overrides into the plan summary fields (apply_params still skips writing them).
    if (ov.batch_explicit && ov.batch_value > 0) {
        plan.n_batch         = ov.batch_value;
        plan.batch_from_user = true;
    }
    if (ov.ubatch_explicit && ov.ubatch_value > 0) {
        plan.n_ubatch        = ov.ubatch_value;
        plan.batch_from_user = true;
    }
    if (ov.moe_tail_skip_explicit && ov.moe_tail_skip_value >= 0) {
        plan.moe_tail_skip       = ov.moe_tail_skip_value;
        plan.tail_skip_from_user = true;
    }

    // VRAM reserve, OOM spare, and asymmetric TP expert split (sized after n_batch/n_ubatch are resolved so
    // forward-pass headroom reflects actual batch shape rather than under-reserving on high-VRAM cards).
    if (!is_muse_glimmer) {
        if (ov.reserve_env_explicit && ov.reserve_env_value >= 0) {
            plan.cache_reserve_mib = ov.reserve_env_value;
            plan.reserve_from_user = true;
        } else if (gpu0.is_unified) {
            plan.cache_reserve_mib = 1536;
        } else if (plan.same_gpu_tp) {
            plan.cache_reserve_mib = 768;
        } else if (hw.is_windows && min_free_vram_mib < 11264) {
            plan.cache_reserve_mib = 1280;
        } else if (is_qwen4exp || plan.n_ubatch >= 16384) {
            // Safe baseline (1024 MiB) for qwen4exp and large-batch (>= 16K) MoE prefills; paired with
            // transient moe-cache rescue borrow and reusable OOM spare (users can still override via
            // GGML_CUDA_MOE_CACHE_RESERVE_MB to push for bleeding-edge decode hit rate).
            plan.cache_reserve_mib = 1024;
        } else {
            plan.cache_reserve_mib = 768;
        }

        if (ov.oom_spare_env_explicit && ov.oom_spare_env_value >= 0) {
            plan.oom_spare_mib       = ov.oom_spare_env_value;
            plan.oom_spare_from_user = true;
        } else if (plan.same_gpu_tp || min_free_vram_mib < 14336) {
            plan.oom_spare_mib = 256;
        } else {
            // Consistent 512 MiB reusable OOM spare (64 / 64 / 384 MiB blocks) on both 1-GPU and TP=2
            // 16-48 GiB cards, backing transient moe-cache borrows without shrinking decode cache heavily.
            plan.oom_spare_mib = 512;
        }
    }

    if (plan.use_tp && !plan.same_gpu_tp && !is_muse_glimmer) {
        if (ov.pct0_env_explicit) {
            plan.tp_expert_pct0 = std::clamp(ov.pct0_env_value, 10, 90);
            plan.pct0_from_user = true;
        } else {
            // Estimate free VRAM slab per card after dense weights, KV cache, scratch, reserve+spare, and rank-0 draft.
            const double dense_mib       = (double) model.dense_bytes / (double) VALINOR_MIB;
            const double dense_rank_mib  = (dense_mib > 0.0 ? dense_mib : (is_nemotron_h ? 2300.0 : (is_nemochonk ? 4400.0 : 5200.0))) * 0.60;
            const double kv_rank_mib     = estimate_kv_per_rank_mib(model, plan.n_ctx, true, plan.kv_host_sparse);
            const double scratch_mib     = min_free_vram_mib >= 14336 ? 1536.0 : 1024.0;
            const double held_vram_mib   = (double) plan.cache_reserve_mib + (double) plan.oom_spare_mib;
            double draft_rank0_mib       = 0.0;
            if (model.draft_kind != VALINOR_DRAFT_NONE) {
                const double df_file_mib = (double) model.draft_bytes / (double) VALINOR_MIB;
                const int eff_par = (ov.parallel_explicit && ov.parallel_value > 1) ? ov.parallel_value : 1;
                const double extra_slots_mib = (eff_par > 1 && eff_par <= 32 && !ov.dflash_native_off)
                    ? (24.0 * (double) (eff_par - 1) + 32.0)
                    : 0.0;
                // Multi-slot gdn_replay stash (~12 MiB/extra slot per rank, vs ~480 MiB/slot rollback planes saved)
                const double gdn_stash_mib = (eff_par > 1 && eff_par <= 32) ? (12.0 * (double) (eff_par - 1)) : 0.0;
                draft_rank0_mib = std::max(1024.0, df_file_mib + 512.0) + extra_slots_mib + gdn_stash_mib;
            }

            const double slab0 = std::max(1024.0, (double) gpu0.vram_free_mib - dense_rank_mib - kv_rank_mib - scratch_mib - held_vram_mib - draft_rank0_mib);
            const double slab1 = std::max(1024.0, (double) gpu1.vram_free_mib - dense_rank_mib - kv_rank_mib - scratch_mib - held_vram_mib);
            plan.tp_expert_pct0 = std::clamp((int) std::lround(100.0 * slab0 / (slab0 + slab1)), 35, 65);
        }
    }

    const bool muse_q4k_planar =
        is_muse_glimmer && is_rdna3_or_4 && ov.nextgen_perf_enabled && !ov.q4k_planar_off &&
        model.dense_bytes > 0 && (model.q4k_dense_bytes * 100ULL >= model.dense_bytes * 50ULL);
    const bool muse_quant_wmma =
        is_muse_glimmer && is_rdna3_or_4 && ov.nextgen_perf_enabled && !ov.quant_wmma_off &&
        model.dense_bytes > 0 && (model.qwmma_dense_bytes * 100ULL >= model.dense_bytes * 50ULL);
    const bool muse_fast_wmma = muse_q4k_planar || muse_quant_wmma;
    const bool muse_tree_dflash =
        is_muse_glimmer && ov.nextgen_perf_enabled && !ov.dflash_native_off && !ov.dflash_tree_off &&
        model.draft_kind == VALINOR_DRAFT_DFLASH2 &&
        !(ov.parallel_explicit && ov.parallel_value > 1);

    // Draft model auto-configuration (when -md is given and --spec-type was not explicitly set)
    if (model.draft_kind != VALINOR_DRAFT_NONE) {
        if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
            plan.spec_p_min    = 0.0f;
            if (is_muse_glimmer) {
                // Planar Q4_K WMMA or Universal 28-Quant FP16 WMMA makes T=16 verify flat -> 15-node branching tree.
                // Unaccelerated quants (e.g. BF16/F16 or RDNA2) peak at 4-node tree (T=5); multi-slot uses linear 7.
                plan.spec_n_max  = muse_tree_dflash ? (muse_fast_wmma ? 15 : 4) : 7;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            } else if (is_nemochonk) {
                plan.spec_n_max = 7;
                plan.spec_n_min = 1;
                if (!model.discovered_draft_vocab_path.empty()) {
                    plan.spec_vocab_path = model.discovered_draft_vocab_path;
                }
            } else if (is_nemotron_h) {
                // Cascade-3 native causal DFlash2 drafter (block_size=8 -> n_max=7)
                plan.spec_n_max  = 7;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            } else if (model.draft_kind == VALINOR_DRAFT_DSPINE) {
                // Qwen4-35B native causal DFlash2 drafter (block_size=8 -> n_max=7)
                plan.spec_n_max  = 7;
                plan.spec_n_min  = 0;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            } else {
                plan.spec_n_max  = 6;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            }
        } else if (model.draft_kind == VALINOR_DRAFT_DSPINE2) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE2;
            plan.spec_p_min    = 0.0f;
            plan.spec_n_max    = 7;
        } else if (model.draft_kind == VALINOR_DRAFT_MTP) {
            plan.set_spec_type = true;
            plan.spec_type     = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            plan.spec_ubatch   = 256;
            plan.spec_kv_q8    = true;
            if (is_muse_glimmer) {
                plan.spec_n_max  = 7;
                plan.spec_ubatch = 256;
                plan.spec_kv_q8  = true;
            } else if (is_nemochonk) {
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

    // Dynamic prefill VRAM reclamation (Phases 1, 2A, 2B):
    // Every path remains independently overrideable via CLI flag or env var; Autopilot selects
    // hardware- and RAM-safe defaults based on verified RX 9070 XT / RDNA3 benchmarks.
    if (ov.ubatch_fit_nkv_explicit) {
        plan.ubatch_fit_nkv           = ov.ubatch_fit_nkv_value;
        plan.ubatch_fit_nkv_from_user = true;
    } else if (!is_muse_glimmer) {
        // Phase 1: Live n_kv bucket ubatch_fit (--ubatch-fit-nkv).
        // Zero-cost no-op when full-ctx ubatch already fits; unlocks 2.86x-3.40x faster prefill
        // on 512K-1M contexts (and keeps Qwen4 in the compact 480 Ki qsa_tiles regime up to 491,520).
        plan.ubatch_fit_nkv = true;
    }

    const bool is_native_dflash =
        (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) &&
        !ov.dflash_native_off &&
        !(ov.parallel_explicit && ov.parallel_value > 1);

    if (ov.spec_prefill_evict_explicit) {
        plan.spec_prefill_evict_tokens    = ov.spec_prefill_evict_value;
        plan.spec_prefill_evict_from_user = true;
    } else if (!is_muse_glimmer && !gpu0.is_unified && is_native_dflash) {
        // Phase 2B: Dynamic native DFlash2/DSpine prefill VRAM eviction (--spec-prefill-evict 16384).
        // Defers native DFlash2 weight allocation into transient moe-cache borrows (reclaiming ~770 MiB
        // of hot expert/borrow VRAM for +51-68% faster 137K prefill with ~11-15 ms restore).
        // Enabled on <= 20 GiB free GPUs (or <= 24 GiB at >= 512K ctx) only when host RAM comfortably
        // holds the pinned tiled weight shadow without pushing experts into PARTIAL_ARENA/WIN_PAGING.
        const int64_t draft_shadow_mib = std::max<int64_t>(
            512, (int64_t) ((model.draft_bytes * 14ULL) / (10ULL * VALINOR_MIB)));
        const bool vram_benefits =
            (min_free_vram_mib < 22528) ||
            (plan.n_ctx >= 524288 && min_free_vram_mib < 32768);
        const bool ram_can_afford =
            !plan.partial_arena_expected &&
            (avail_mib == 0 || headroom_mib >= draft_shadow_mib + 2048);
        if (vram_benefits && ram_can_afford) {
            plan.spec_prefill_evict_tokens = 16384;
        }
    }

    if (ov.spec_skip_prefill_taps_explicit) {
        plan.spec_skip_prefill_taps           = ov.spec_skip_prefill_taps_value;
        plan.spec_skip_prefill_taps_from_user = true;
    } else if (!is_muse_glimmer && is_native_dflash &&
               (plan.spec_prefill_evict_tokens > 0 || plan.n_ctx >= 65536)) {
        // Phase 2A: Skip target layer_inp taps on non-tail prompt chunks (--spec-skip-prefill-taps).
        // Saves ~49 MiB fixed compute buffer and skips unused D2H/GPU tap copies on long prompts.
        plan.spec_skip_prefill_taps = true;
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
        if (plan.same_gpu_tp) {
            add_env("LLAMA_TP_SAME_GPU", "1");
        }
        add_env("LLAMA_STAGES", "0");
        if (!is_muse_glimmer) {
            add_env("GGML_MOE_CACHE_EXPERT_SPLIT", "0");
            add_env("GGML_CUDA_MOE_SPLIT", "0");
        }
        add_env("GGML_TP_FP16", "1");
        if (!is_muse_glimmer && !ov.pct0_env_explicit) {
            add_env("GGML_TP_EXPERT_PCT0", std::to_string(plan.tp_expert_pct0));
        }
        // Native GPU DFlash2 supports up to 32 slots; only fall back to disabling vocab-split when
        // ggml DFlash is forced (LLAMA_DFLASH_NATIVE=0 or --parallel > 32) without a cut draft vocab.
        const bool is_dflash_draft = (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE);
        const bool ggml_dflash_fallback = is_dflash_draft &&
                                          (ov.dflash_native_off || (ov.parallel_explicit && ov.parallel_value > 32));
        if (ggml_dflash_fallback && !ov.tp_vocab_split_env_explicit && !ov.spec_vocab_explicit && plan.spec_vocab_path.empty()) {
            add_env("LLAMA_TP_VOCAB_SPLIT", "0");
        }
    }

    if (!is_muse_glimmer && !ov.margin_env_explicit) {
        add_env("GGML_CUDA_MOE_ARENA_MARGIN_MB", std::to_string(plan.arena_margin_mib));
    }
    if (!is_muse_glimmer && hw.is_windows && plan.partial_arena_expected && !ov.arena_mb_env_explicit) {
        add_env("GGML_CUDA_MOE_ARENA_MB", "auto");
    }
    if (plan.emit_ple_ram_env && !ov.ple_ram_env_explicit) {
        add_env("LLAMA_PLE_RAM", "0");
    }
    if (!is_muse_glimmer && !ov.reserve_env_explicit) {
        add_env("GGML_CUDA_MOE_CACHE_RESERVE_MB", std::to_string(plan.cache_reserve_mib));
    }
    if (!is_muse_glimmer && !ov.oom_spare_env_explicit && plan.oom_spare_mib >= 0) {
        add_env("GGML_CUDA_OOM_SPARE_MB", std::to_string(plan.oom_spare_mib));
    }

    add_env("GGML_CUDA_RDNA_HEAD", "1");
    if (!is_muse_glimmer && plan.use_tp && !plan.same_gpu_tp) {
        add_env("GGML_CUDA_MOE_GPU_FAST", "1");
    }

    if (is_muse_glimmer) {
        if (muse_q4k_planar) {
            // In-place 32-row tiled planar Q4_K RDNA3/4 FP16 WMMA engine (zero extra VRAM; enabled on Q4_K-majority models).
            add_env("GGML_CUDA_Q4K_PLANAR", "1");
        }
        if (is_rdna3_or_4 && ov.nextgen_perf_enabled && !ov.quant_wmma_off) {
            // Universal 28-quant FP16 WMMA engine (accelerates IQ3_S/IQ3_XXS/Q3_K/IQ4_XS/Q2_K/NVFP4/Q6_K/Q8_0/etc.,
            // automatically skipping tensors already repacked by GGML_CUDA_Q4K_PLANAR).
            add_env("GGML_CUDA_QUANT_WMMA", "1");
        }
        if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
            add_env("LLAMA_DFLASH_NT", "1");
            if (muse_draft_head_q4) {
                add_env("LLAMA_DFLASH_HEAD_Q4", "1");
            }
            if (muse_draft_weight_q4) {
                add_env("LLAMA_DFLASH_WEIGHT_Q4", "1");
            }
            if (muse_tree_dflash) {
                add_env("LLAMA_DFLASH_TREE", "1");
                add_env("LLAMA_DFLASH_TREE_ALPHA", "0.7");
                add_env("LLAMA_DFLASH_TREE_MINP", "0.0");
            }
            if (ov.nextgen_perf_enabled) {
                add_env("LLAMA_DFLASH_LOOKUP_CHAIN", muse_fast_wmma ? "15" : "7");
                add_env("LLAMA_DFLASH_COPY_SKIP", "6");
                if (plan.use_tp && !plan.same_gpu_tp) {
                    // Calibrated dense 2x TP verification curve (used for multi-slot linear fallback or LLAMA_DFLASH_TREE=0).
                    add_env("LLAMA_DFLASH_G", muse_fast_wmma
                        ? "24.5,24.7,24.9,25.1,25.3,25.5,25.7,25.9"
                        : "19.0,20.5,22.0,23.5,25.0,26.5,28.0,29.5");
                } else if (!plan.use_tp) {
                    add_env("LLAMA_DFLASH_G", muse_fast_wmma
                        ? "34.5,34.7,34.9,35.1,35.3,35.5,35.7,35.9"
                        : "27.0,29.0,31.0,33.0,35.5,38.0,41.0,44.0");
                }
            }
        }
    } else if (is_nemochonk) {
        add_env("LLAMA_TP_EXPERT_VRAM", "0");
        if (!ov.shexp_stream_env_explicit) {
            add_env("GGML_CUDA_MOE_SHEXP_STREAM", "0");
        }
        if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
            add_env("LLAMA_DFLASH_HEAD_Q4", "1");
            add_env("LLAMA_DFLASH_CONF", "0.20");
            add_env("LLAMA_DFLASH_FULL_WINDOW", "4096");
        } else if (model.draft_kind == VALINOR_DRAFT_MTP) {
            add_env("LLAMA_MTP_WINDOW", "4096");
        }
    } else if (is_qwen4exp) {
        add_env("GGML_CUDA_QWEN4_HC_DP4A", "1");
        add_env("GGML_CUDA_QWEN4_HC_REPACK", "3");
        add_env("GGML_CUDA_MMQ_J_MAX", "64");
        // Keep shared-expert side-stream off by default: on ROCm 10.2 with HIP Graph capture + TP=2,
        // SHEXP_STREAM=5 + GPU_MAX_HW_QUEUES=3 caused ~25% decode regression and intermittent HIP graph deadlocks.
        if (!ov.shexp_stream_env_explicit) {
            add_env("GGML_CUDA_MOE_SHEXP_STREAM", "0");
        }
        if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
            add_env("LLAMA_DFLASH_NT", "1");
        } else if (model.draft_kind == VALINOR_DRAFT_MTP) {
            add_env("LLAMA_MTP_WINDOW", "4096");
        }
    } else if (is_nemotron_h) {
        add_env("LLAMA_TP_EXPERT_VRAM", "0");
        if (!ov.shexp_stream_env_explicit) {
            add_env("GGML_CUDA_MOE_SHEXP_STREAM", "0");
        }
        if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
            add_env("LLAMA_DFLASH_NT", "1");
            // Q4_0 drafter weights + 131k head cut VRAM from 1008 -> 545 MiB (-463 MiB, +~14 resident experts on 1x GPU)
            // and cut GPU draft round time from 1.98 -> 1.43 ms with equal/higher acceptance.
            add_env("LLAMA_DFLASH_HEAD_Q4", "1");
            add_env("LLAMA_DFLASH_WEIGHT_Q4", "1");
            if (ov.nextgen_perf_enabled) {
                if (plan.use_tp && !plan.same_gpu_tp) {
                    // Calibrated all-resident 2x TP verification curve (~5.2 ms base + ~0.2 ms/extra draft)
                    add_env("LLAMA_DFLASH_G", "5.2,5.4,5.6,5.8,6.0,6.2,6.4,6.6");
                } else {
                    // Calibrated single-GPU curve (protects against cold-expert miss amplification)
                    add_env("LLAMA_DFLASH_G", "7.0,7.6,8.2,8.8,9.4,10.0,10.6,11.2");
                }
            }
        }
    }

    if (!ov.preload_env_explicit && !model.discovered_ranking_path.empty()) {
        add_env("GGML_CUDA_MOE_CACHE_PRELOAD", model.discovered_ranking_path);
    }

    // WP 7.1: Verified Valinor nextgen perf profile (default ON after X399 Linux + RX 9070 XT sign-off;
    // disable with VALINOR_NEXTGEN_PERF=0; individual env vars always override via set_env_if_unset).
    if (ov.nextgen_perf_enabled) {
        if (hw.is_windows) {
            add_env("GGML_CPU_WIN_PIN", "1");
        }
        if (is_rdna3_or_4) {
            add_env("GGML_CUDA_EMBED_MAPPED_HOST", "1");
            if (!is_muse_glimmer) {
                // FP16-pair router WMMA targets MoE router gates; dense Muse-Glimmer has no router and
                // loses ~2.5 ms/step when F32 projections hit the router kernel.
                add_env("GGML_CUDA_ROUTER_F16_PAIR", "1");
            }
            if (hw.is_windows) {
                // On Linux 1x GPU where MOE_SPLIT=1 is active, throttling eviction starves GPU residency
                // and shifts cold experts onto CPU; keep smooth-swap Windows-only where WDDM PCIe bursts hurt.
                add_env("GGML_CUDA_MOE_SMOOTH_SWAP", "1");
            }
            if (plan.use_tp && !plan.same_gpu_tp && !hw.is_windows) {
                add_env("GGML_TP_PREFILL_P2P", "1");
                if (!is_qwen38) {
                    // On 125B heavy-streaming MoE (Qwen3.8-Flash-Next), continuous PCIe H2D expert fills collide with
                    // BAR1 P2P writes on PCIe 3.0 root complexes (+22-25% fill latency); keep host-RAM fused K1 there.
                    // On NemoChonk, Qwen4-35B (all-resident / 99%+ hit), and dense Muse-Glimmer, direct P2P wins cleanly.
                    add_env("GGML_TP_DECODE_P2P", "1");
                }
                if (is_muse_glimmer) {
                    // Dense Muse-Glimmer has no hosted MoE worker so ROCr SDMA-ring ABBA cannot occur; close the
                    // n_tokens = 65..1024 host-bounce dead zone for chunked prefills and concurrent mixed batches.
                    add_env("GGML_TP_SDMA_MIN_TOK", "64");
                }
            }
        }
        if (is_nemochonk) {
            add_env("GGML_MOE_SPARSE_W2", "1");
            add_env("GGML_CUDA_MOE_ROUTER_F32", "1");
            add_env("GGML_CUDA_NEMOCHONK_PREFILL_RING", "1");
            add_env("GGML_CUDA_MOE_RING_PROMOTE", "1");
            add_env("GGML_CUDA_MOE_FUSE_MERGE_REDUCE", "1");
            if (!plan.use_tp) {
                // On 2x TP, both ranks contend on the single CPU thread pool and stall GPUs on cpu_tail_wait;
                // keep concurrent CPU+ring prefill split enabled on single-GPU where the GPU owns all CPU cores.
                add_env("GGML_CUDA_MOE_PREFILL_CPU_SPLIT", "1");
            }
            add_env("LLAMA_NEMOCHONK_PREFILL_HOIST", "1");
            add_env("GGML_CUDA_WRES_FUSE_WRITE_READ", "1");
            if (is_rdna3_or_4) {
                add_env("GGML_CUDA_GDP_FUSED_DECODE", "1");
                if (plan.use_tp && !plan.same_gpu_tp && !hw.is_windows) {
                    add_env("LLAMA_TP_SHEXP_SPLIT", "1");
                    add_env("GGML_TP_FUSE_RMS_NORM", "1");
                    add_env("GGML_TP_FUSE_WRES", "1");
                }
            }
            // Note: keep GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH manual opt-in (its per-token shexp grid
            // re-reads s1/s2 T times on multi-token verify and bypasses Wave32 router deferral).
            if (model.draft_kind != VALINOR_DRAFT_NONE) {
                add_env("LLAMA_NEMOCHONK_GDP_REPLAY", "1");
            }
            if (model.draft_kind == VALINOR_DRAFT_DFLASH2 || model.draft_kind == VALINOR_DRAFT_DSPINE) {
                add_env("LLAMA_DFLASH_LOOKUP_CHAIN", "7");
                add_env("LLAMA_DFLASH_COPY_SKIP", "6");
            }
        }
        if (is_nemotron_h) {
            add_env("GGML_CUDA_MOE_ROUTER_F32", "1");
            add_env("GGML_CUDA_NEMOCHONK_PREFILL_RING", "1");
            add_env("GGML_CUDA_MOE_RING_PROMOTE", "1");
            add_env("GGML_CUDA_MOE_FUSE_MERGE_REDUCE", "1");
            add_env("GGML_CUDA_SSM_SSD", "1");
            add_env("GGML_CUDA_SSM_CONV_BIAS_FUSE", "1");
            add_env("GGML_CUDA_SSM_DT_FUSE", "1");
            add_env("GGML_CUDA_MAMBA2_POST_FUSE", "1");
        }
        if (plan.add_cpu_moe && model.expert_bytes > 0) {
            add_env("GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW", "1");
        }
    }

    return plan;
}

std::string valinor_format_plan_summary(const valinor_plan & plan, bool verbose) {
    std::ostringstream oss;

    if (!plan.active) {
        oss << "[valinor-auto] inactive: " << (plan.skip_reason.empty() ? "not applicable" : plan.skip_reason) << "\n";
        return oss.str();
    }

    // Line 1: detected hardware
    oss << "[valinor-auto] hw: ";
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
        oss << "ROCm" << g.rocm_ordinal << "=" << valinor_gpu_arch_name(g.arch)
            << "(" << gfx_buf << ", "
            << g.vram_free_mib << "/" << g.vram_total_mib << " MiB free"
            << (g.is_unified ? ", unified" : "")
            << (g.is_free ? "" : ", busy/iGPU") << ")";
        ++shown;
    }
    oss << " | RAM avail: " << (plan.hw.ram_avail_mib / 1024) << "."
        << ((plan.hw.ram_avail_mib % 1024) * 10 / 1024);
    if (plan.hw.ram_total_mib > 0) {
        oss << "/" << (plan.hw.ram_total_mib / 1024) << "."
            << ((plan.hw.ram_total_mib % 1024) * 10 / 1024);
    }
    oss << " GiB\n";

    // Line 2: detected model & draft
    const uint64_t exp_mib   = plan.model.expert_bytes / VALINOR_MIB;
    const uint64_t ple_mib   = plan.model.ple_bytes / VALINOR_MIB;
    const uint64_t dense_mib = plan.model.dense_bytes / VALINOR_MIB;
    oss << "[valinor-auto] model: arch=" << plan.model.arch
        << " (experts " << (exp_mib / 1024) << "." << ((exp_mib % 1024) * 10 / 1024) << " GiB, ";
    if (ple_mib > 0) {
        oss << "ple " << (ple_mib / 1024) << "." << ((ple_mib % 1024) * 10 / 1024) << " GiB, ";
    }
    oss << "dense " << (dense_mib / 1024) << "." << ((dense_mib % 1024) * 10 / 1024) << " GiB, "
        << plan.model.split_count << " shard(s))";
    if (plan.model.draft_kind != VALINOR_DRAFT_NONE) {
        oss << " | draft=" << valinor_draft_kind_name(plan.model.draft_kind);
    }
    oss << "\n";

    // Line 3: resolved plan
    oss << "[valinor-auto] plan: ";
    if (plan.same_gpu_tp) {
        oss << "TP=2 same-GPU diagnostic (" << (plan.device_name.empty() ? "default" : plan.device_name) << ")";
    } else if (plan.use_tp) {
        if (plan.model.arch == "muse-glimmer") {
            oss << "TP=2 (dense)";
        } else {
            oss << "TP=2 (expert split " << plan.tp_expert_pct0 << "/" << (100 - plan.tp_expert_pct0)
                << (plan.pct0_from_user ? " [user]" : "") << ")";
        }
    } else {
        oss << "single-GPU (" << (plan.device_name.empty() ? "default" : plan.device_name) << ")";
    }
    oss << ", host=" << plan.host_tier_desc;
    if (plan.model.arch != "muse-glimmer") {
        oss << " (margin " << plan.arena_margin_mib << " MiB" << (plan.margin_from_user ? " [user]" : "") << ")";
    }
    if (plan.has_ple) {
        oss << ", ple=" << (plan.ple_in_ram ? "RAM" : "disk") << (plan.ple_ram_from_user ? " [user]" : "");
    }
    oss << ", cache_ram=" << plan.cache_ram_mib << " MiB" << (plan.cache_ram_from_user ? " [user]" : "")
        << ", ckpts=" << plan.ctx_checkpoints << (plan.ctx_checkpoints_from_user ? " [user]" : "")
        << ", ctx=" << plan.n_ctx << (plan.ctx_from_user ? " [user]" : "")
        << ", batch=" << plan.n_batch << "/" << plan.n_ubatch << (plan.batch_from_user ? " [user]" : "");
    if (plan.model.arch != "muse-glimmer") {
        oss << ", reserve=" << plan.cache_reserve_mib << " MiB" << (plan.reserve_from_user ? " [user]" : "")
            << ", spare=" << plan.oom_spare_mib << " MiB" << (plan.oom_spare_from_user ? " [user]" : "");
        if (plan.kv_host_sparse) {
            oss << ", kv_host_sparse=on (~" << plan.kv_host_sparse_mib << " MiB host"
                << (plan.kv_host_sparse_from_user ? " [user]" : " [auto]") << ")";
        } else if (plan.kv_host_sparse_from_user) {
            oss << ", kv_host_sparse=off [user]";
        }
        if (plan.ubatch_fit_nkv) {
            oss << ", ubatch_fit=nkv" << (plan.ubatch_fit_nkv_from_user ? " [user]" : "");
        } else if (plan.ubatch_fit_nkv_from_user) {
            oss << ", ubatch_fit=ctx [user]";
        }
        if (plan.spec_skip_prefill_taps) {
            oss << ", skip_taps=on" << (plan.spec_skip_prefill_taps_from_user ? " [user]" : "");
        } else if (plan.spec_skip_prefill_taps_from_user) {
            oss << ", skip_taps=off [user]";
        }
        if (plan.spec_prefill_evict_tokens > 0) {
            oss << ", spec_evict=" << plan.spec_prefill_evict_tokens
                << (plan.spec_prefill_evict_from_user ? " [user]" : "");
        } else if (plan.spec_prefill_evict_from_user) {
            oss << ", spec_evict=off [user]";
        }
    }
    if (plan.mmproj_lazy_gpu) {
        oss << ", mmproj=lazy-gpu" << (plan.mmproj_lazy_gpu_from_user ? " [user]" : "");
    } else if (plan.mmproj_lazy_gpu_from_user) {
        oss << ", mmproj=static-gpu [user]";
    }
    if (plan.set_kv_unified) {
        oss << ", kv_unified=on" << (plan.kv_unified_from_user ? " [user]" : " [auto]");
    } else if (plan.kv_unified_from_user) {
        oss << ", kv_unified=off [user]";
    }
    if (plan.moe_tail_skip >= 0) {
        oss << ", tail_skip=" << plan.moe_tail_skip << (plan.tail_skip_from_user ? " [user]" : "");
    }
    if (plan.decode_deadline_ms > 0) {
        oss << ", decode_deadline=" << plan.decode_deadline_ms << "ms"
            << (plan.decode_deadline_from_user ? " [user]" : " [auto]");
    } else if (plan.decode_deadline_from_user) {
        oss << ", decode_deadline=off [user]";
    }
    oss << "\n";

    for (const auto & w : plan.warnings) {
        oss << "[valinor-auto] note: " << w << "\n";
    }

    if (verbose) {
        oss << "[valinor-auto] env defaults (user env always overrides):\n";
        for (const auto & kv : plan.env_vars) {
            const bool overridden = env_is_set(kv.first.c_str());
            oss << "  " << kv.first << "=" << kv.second
                << (overridden ? "  [user env kept]" : "") << "\n";
        }
        if (plan.pct0_from_user) {
            oss << "  GGML_TP_EXPERT_PCT0=" << plan.tp_expert_pct0 << "  [user env kept]\n";
        }
        if (plan.margin_from_user) {
            oss << "  GGML_CUDA_MOE_ARENA_MARGIN_MB=" << plan.arena_margin_mib << "  [user env kept]\n";
        }
        if (plan.ple_ram_from_user) {
            oss << "  LLAMA_PLE_RAM=" << (plan.ple_in_ram ? 1 : 0) << "  [user env kept]\n";
        }
        if (plan.reserve_from_user) {
            oss << "  GGML_CUDA_MOE_CACHE_RESERVE_MB=" << plan.cache_reserve_mib << "  [user env kept]\n";
        }
        if (plan.oom_spare_from_user) {
            oss << "  GGML_CUDA_OOM_SPARE_MB=" << plan.oom_spare_mib << "  [user env kept]\n";
        }
        oss << "[valinor-auto] cli defaults (explicit flags always override):\n";
        if (!plan.device_name.empty()) {
            oss << "  --device " << plan.device_name << "\n";
        }
        oss << "  -ngl " << plan.n_gpu_layers
            << (plan.add_cpu_moe ? " -cmoe" : "")
            << (plan.kv_host_sparse ? " --kv-host-sparse" : "")
            << (plan.ubatch_fit_nkv ? " --ubatch-fit-nkv" : "")
            << (plan.spec_skip_prefill_taps ? " --spec-skip-prefill-taps" : "")
            << (plan.mmproj_lazy_gpu ? " --mmproj-lazy-gpu" : "");
        if (plan.spec_prefill_evict_tokens > 0) {
            oss << " --spec-prefill-evict " << plan.spec_prefill_evict_tokens;
        }
        if (plan.decode_deadline_ms > 0) {
            oss << " --decode-deadline-ms " << plan.decode_deadline_ms;
        }
        if (plan.mmproj_gpu_ttl_sec > 0) {
            oss << " --mmproj-gpu-ttl " << plan.mmproj_gpu_ttl_sec;
        }
        oss << " -c " << plan.n_ctx
            << " -b " << plan.n_batch
            << " -ub " << plan.n_ubatch
            << " -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1"
            << (plan.set_kv_unified ? " --kv-unified" : "")
            << " --cache-ram " << plan.cache_ram_mib
            << " --ctx-checkpoints " << plan.ctx_checkpoints;
        if (plan.cache_ram_mib > 0) {
            oss << " --cache-ram-park-checkpoints " << plan.park_checkpoints;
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

valinor_plan valinor_autopilot_pre_init(
        int                     argc,
        char                 ** argv,
        valinor_user_overrides * out_overrides,
        bool                  * should_exit_zero) {
    if (should_exit_zero) {
        *should_exit_zero = false;
    }

    const valinor_user_overrides ov = valinor_parse_overrides(argc, argv);
    if (out_overrides) {
        *out_overrides = ov;
    }

    if (ov.skip_for_meta_cmd || (ov.auto_disabled && !ov.dry_run)) {
        valinor_plan skipped;
        skipped.skip_reason = ov.skip_for_meta_cmd ? "meta command" : "disabled by user";
        return skipped;
    }

    const valinor_hw_snapshot    hw    = valinor_probe_hw();
    valinor_model_snapshot model = valinor_probe_model(ov.model_path, ov.draft_path);
    if (!ov.mmproj_path.empty()) {
        model.mmproj_path = ov.mmproj_path;
        std::error_code ec;
        if (fs::is_regular_file(ov.mmproj_path, ec)) {
            model.mmproj_bytes = (uint64_t) fs::file_size(ov.mmproj_path, ec);
        }
    }
    const valinor_plan           plan  = valinor_compute_plan(hw, model, ov);

    if (ov.dry_run) {
        std::fputs(valinor_format_plan_summary(plan, /*verbose=*/true).c_str(), stdout);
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

void valinor_autopilot_apply_params(
        const valinor_plan           & plan,
        common_params               & params,
        const valinor_user_overrides & ov) {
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
    if (!ov.kv_unified_explicit && plan.set_kv_unified) {
        params.kv_unified = true;
    }
    if (!ov.kv_host_sparse_explicit && plan.kv_host_sparse) {
        params.kv_host_sparse = true;
    }
    if (!ov.ubatch_fit_nkv_explicit && plan.ubatch_fit_nkv) {
        params.ubatch_fit_by_nkv = true;
    }
    if (!ov.spec_skip_prefill_taps_explicit && plan.spec_skip_prefill_taps) {
        params.spec_skip_prefill_taps = true;
    }
    if (!ov.spec_prefill_evict_explicit && plan.spec_prefill_evict_tokens > 0) {
        params.spec_prefill_evict_tokens = plan.spec_prefill_evict_tokens;
    }
    if (!ov.decode_deadline_ms_explicit && plan.decode_deadline_ms > 0) {
        params.decode_deadline_ms = plan.decode_deadline_ms;
    }
    if (!ov.mmproj_lazy_gpu_explicit && plan.mmproj_lazy_gpu) {
        params.mmproj_lazy_gpu = true;
    }
    if (!ov.mmproj_gpu_ttl_explicit && plan.mmproj_gpu_ttl_sec > 0) {
        params.mmproj_gpu_ttl_sec = plan.mmproj_gpu_ttl_sec;
    }
    if (!ov.cache_ram_explicit) {
        params.cache_ram_mib = plan.cache_ram_mib;
        params.cache_ram_set = true;
    }
    if (!ov.ctx_checkpoints_explicit && plan.ctx_checkpoints >= 0) {
        params.n_ctx_checkpoints = plan.ctx_checkpoints;
    }
    if (params.cache_ram_mib > 0 && !ov.park_checkpoints_explicit) {
        params.cache_ram_park_checkpoints = plan.park_checkpoints;
    }
    if (!ov.moe_tail_skip_explicit && plan.moe_tail_skip >= 0) {
        set_env_if_unset("GGML_CUDA_MOE_TAIL_SKIP", std::to_string(plan.moe_tail_skip));
    }

    if (plan.set_spec_type) {
        if (!ov.spec_type_explicit) {
            params.speculative.types = { plan.spec_type };
            if (params.speculative.has_dft() &&
                plan.add_cpu_moe &&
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

    LOG_INF("%s", valinor_format_plan_summary(plan, /*verbose=*/false).c_str());
}
