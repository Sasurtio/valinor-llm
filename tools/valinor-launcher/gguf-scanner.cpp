#include "gguf-scanner.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>

namespace fs = std::filesystem;

namespace {

static std::string to_lower_copy(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains_ci(const std::string & hay, const std::string & needle) {
    return to_lower_copy(hay).find(to_lower_copy(needle)) != std::string::npos;
}

// Pure binary GGUF header reader (256 KiB user-space buffer avoids lseek thrash on huge tokenizer arrays)
struct BinReader {
    std::ifstream ifs;
    std::vector<char> buf;
    size_t pos = 0;
    size_t end = 0;
    bool ok = true;

    explicit BinReader(const fs::path & p) : ifs(p, std::ios::binary), buf(256 * 1024) {
        ok = ifs.is_open();
    }

    bool refill() {
        if (!ok) return false;
        if (ifs.eof()) { ok = false; return false; }
        ifs.read(buf.data(), (std::streamsize) buf.size());
        end = (size_t) ifs.gcount();
        pos = 0;
        if (end == 0) { ok = false; return false; }
        return true;
    }

    bool read_bytes(char * dst, size_t n) {
        if (!ok) return false;
        while (n > 0) {
            if (pos == end && !refill()) return false;
            size_t avail = end - pos;
            size_t take  = n < avail ? n : avail;
            std::memcpy(dst, buf.data() + pos, take);
            pos += take;
            dst += take;
            n   -= take;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T & out) {
        return read_bytes((char *) &out, sizeof(T));
    }

    bool skip(uint64_t n) {
        if (!ok) return false;
        uint64_t avail = (uint64_t) (end - pos);
        if (n <= avail) {
            pos += (size_t) n;
            return true;
        }
        n -= avail;
        pos = end = 0;
        if (ifs.eof()) { ok = false; return false; }
        ifs.seekg((std::streamoff) n, std::ios::cur);
        if (!ifs.good()) { ok = false; return false; }
        return true;
    }

    bool read_str(std::string & out, uint64_t max_len = 512 * 1024) {
        uint64_t len = 0;
        if (!read_pod(len)) return false;
        if (len > max_len) {
            if (!skip(len)) return false;
            out.clear();
            return true;
        }
        out.resize((size_t) len);
        if (len > 0 && !read_bytes(out.data(), (size_t) len)) {
            return false;
        }
        return true;
    }

    bool skip_val(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return skip(1); // u8, i8, bool
            case 2: case 3:         return skip(2); // u16, i16
            case 4: case 5: case 6: return skip(4); // u32, i32, f32
            case 10: case 11: case 12: return skip(8); // u64, i64, f64
            case 8: { // string
                uint64_t len = 0;
                if (!read_pod(len)) return false;
                return skip(len);
            }
            case 9: { // array
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!read_pod(etype) || !read_pod(count)) return false;
                if (count > 50000000ULL) { ok = false; return false; }
                switch (etype) {
                    case 0: case 1: case 7: return skip(count);
                    case 2: case 3:         return skip(count * 2);
                    case 4: case 5: case 6: return skip(count * 4);
                    case 10: case 11: case 12: return skip(count * 8);
                    default:
                        for (uint64_t i = 0; i < count; ++i) {
                            if (!skip_val(etype)) return false;
                        }
                        return true;
                }
            }
            default:
                ok = false;
                return false;
        }
    }
};

static std::string classify_family_label(const std::string & arch, const std::string & name, bool dflash_causal, const std::string & kind) {
    const std::string a = to_lower_copy(arch);
    const std::string n = to_lower_copy(name);

    if (kind == "mmproj" || a == "clip") return "Vision Projector";
    if (a == "dflash") return dflash_causal ? "DSpine Drafter" : "DFlash2 Drafter";
    if (a == "dspine2") return "DSpine2 Drafter";
    if (a == "qwen4exp" || a == "qwen4") return "Qwen4 MoE";
    if (a == "nemochonk" || n.find("nemochonk") != std::string::npos) return "NemoChonk";
    if (a == "muse_glimmer" || n.find("muse") != std::string::npos || n.find("glimmer") != std::string::npos) return "Muse-Glimmer";
    if (a == "qwen3moe" || a == "qwen3next" || a == "qwen35moe") return "Qwen3 MoE";
    if (a == "qwen3" || a == "qwen35") return "Qwen3";
    if (a == "qwen2moe") return "Qwen2 MoE";
    if (a == "qwen2") return "Qwen2";
    if (a == "deepseek2" || a == "deepseek" || n.find("deepseek") != std::string::npos) return "DeepSeek";
    if (a == "gpt-oss" || a == "gptoss" || n.find("gpt-oss") != std::string::npos) return "GPT-OSS";
    if (a == "gemma4" || n.find("gemma-4") != std::string::npos || n.find("gemma4") != std::string::npos) return "Gemma 4";
    if (a == "gemma3" || a == "gemma2" || a == "gemma") return "Gemma";
    if (a == "glm4" || a == "glm4moe" || a == "chatglm") return "GLM-4";
    if (a.rfind("glm5", 0) == 0 || n.find("glm-5") != std::string::npos) return "GLM-5";
    if (a == "llama" || a == "llama4") return "Llama";
    if (a == "mistral3" || a == "mistral") return "Mistral";
    if (a == "phi3" || a == "phi2") return "Phi";
    if (a == "command-r") return "Command-R";
    if (a == "minimax-m2" || n.find("minimax") != std::string::npos) return "MiniMax";
    if (a == "kimi" || n.find("kimi") != std::string::npos) return "Kimi";
    if (!arch.empty()) return arch;
    return "GGUF Model";
}

static void detect_reasoning_capabilities(ValinorModelCaps & caps, const std::string & chat_tmpl) {
    const std::string a = to_lower_copy(caps.arch);
    const std::string n = to_lower_copy(caps.model_name);
    const std::string t = to_lower_copy(chat_tmpl);

    if (caps.kind != "model") {
        caps.supports_thinking           = false;
        caps.supports_reasoning_effort   = false;
        caps.supports_reasoning_preserve = false;
        caps.reasoning_effort_levels.clear();
        return;
    }

    // 1. Inspect Jinja chat template directly (highest accuracy)
    if (!t.empty()) {
        if (t.find("enable_thinking") != std::string::npos ||
            t.find("<think>") != std::string::npos ||
            t.find("</think>") != std::string::npos ||
            t.find("<|thought|>") != std::string::npos ||
            t.find("<|channel>thought") != std::string::npos ||
            t.find("reasoning_content") != std::string::npos) {
            caps.supports_thinking = true;
        }
        if (t.find("reasoning_effort") != std::string::npos) {
            caps.supports_reasoning_effort = true;
            caps.supports_thinking = true;

            // Extract supported effort levels mentioned in template in canonical order
            static const char * k_levels[] = { "none", "minimal", "low", "medium", "high", "xhigh" };
            for (const char * lvl : k_levels) {
                std::string q1 = std::string("'") + lvl + "'";
                std::string q2 = std::string("\"") + lvl + "\"";
                if (t.find(q1) != std::string::npos || t.find(q2) != std::string::npos) {
                    caps.reasoning_effort_levels.push_back(lvl);
                }
            }
            // If template mentions xhigh (or low+medium) with high as implicit else-default, ensure 'high' is selectable
            auto has_lvl = [&](const char * l) {
                return std::find(caps.reasoning_effort_levels.begin(), caps.reasoning_effort_levels.end(), l) != caps.reasoning_effort_levels.end();
            };
            if ((has_lvl("xhigh") || (has_lvl("low") && has_lvl("medium"))) && !has_lvl("high")) {
                auto it = std::find(caps.reasoning_effort_levels.begin(), caps.reasoning_effort_levels.end(), "xhigh");
                caps.reasoning_effort_levels.insert(it, "high");
            }
        }
        if (t.find("preserve_reasoning") != std::string::npos) {
            caps.supports_reasoning_preserve = true;
        }
    }

    // 2. Family-level fallback if template was missing or non-standard
    const bool is_qwen_think = (a == "qwen4exp" || a == "qwen4" || a == "qwen3" || a == "qwen3moe" ||
                                a == "qwen3next" || a == "qwen35" || a == "qwen35moe" ||
                                n.find("qwen3") != std::string::npos || n.find("qwen4") != std::string::npos);
    const bool is_nemochonk  = (a == "nemochonk" || n.find("nemochonk") != std::string::npos);
    const bool is_deepseek_r = (n.find("deepseek-r1") != std::string::npos || n.find("deepseek-v3.1") != std::string::npos ||
                                n.find("deepseek-v3.2") != std::string::npos || n.find("r1-") != std::string::npos);
    const bool is_gpt_oss    = (a == "gpt-oss" || a == "gptoss" || n.find("gpt-oss") != std::string::npos);
    const bool is_gemma4     = (a == "gemma4" || n.find("gemma-4") != std::string::npos || n.find("gemma4") != std::string::npos);
    const bool is_glm_think  = (a == "glm4" || a == "glm4moe" || n.find("glm-4.5") != std::string::npos || n.find("glm-4.7") != std::string::npos);
    const bool is_thinking_name = (n.find("thinking") != std::string::npos || n.find("reason") != std::string::npos || n.find("qwq") != std::string::npos);

    if (is_qwen_think || is_nemochonk || is_deepseek_r || is_gpt_oss || is_gemma4 || is_glm_think || is_thinking_name) {
        caps.supports_thinking = true;
    }
    if (is_gpt_oss || is_gemma4 || is_nemochonk) {
        caps.supports_reasoning_effort = true;
    }

    if (caps.supports_reasoning_effort && caps.reasoning_effort_levels.empty()) {
        if (is_gpt_oss) {
            caps.reasoning_effort_levels = { "low", "medium", "high" };
        } else {
            caps.reasoning_effort_levels = { "minimal", "low", "medium", "high" };
        }
    }
}

struct ShardMatch {
    bool        is_shard = false;
    int         index    = 1;
    int         total    = 1;
    std::string base_key;
};

static ShardMatch parse_shard_suffix(const std::string & filename) {
    static const std::regex re(R"((.+?)[-_.](\d{4,5})-of-(\d{4,5})\.gguf$)", std::regex::icase);
    std::smatch m;
    if (std::regex_match(filename, m, re)) {
        ShardMatch r;
        r.is_shard = true;
        r.base_key = m[1].str();
        r.index    = std::atoi(m[2].str().c_str());
        r.total    = std::atoi(m[3].str().c_str());
        return r;
    }
    return {};
}

static bool is_draft_vocab_file(const fs::path & fp) {
    const std::string low = to_lower_copy(fp.filename().u8string());
    if (low.size() < 4 || low.substr(low.size() - 4) != ".bin") {
        return false;
    }
    if (low.find("ranking") != std::string::npos || low.find("moe-cache") != std::string::npos) {
        return false;
    }
    const std::string parent_low = to_lower_copy(fp.parent_path().filename().u8string());
    if (parent_low == "draft-vocab" || parent_low == "draft_vocab") {
        return true;
    }
    return low.find("vocab") != std::string::npos ||
           low.find("en65k") != std::string::npos ||
           low == "en-fr.bin" ||
           low.find("draft") != std::string::npos;
}

static bool is_draft_vocab_filename(const std::string & fname) {
    return is_draft_vocab_file(fs::u8path(fname));
}

static std::string normalize_tag_text(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back(' ');
    for (char c : s) {
        unsigned char uc = (unsigned char) c;
        if (std::isalnum(uc) || c == '.') out.push_back((char) std::tolower(uc));
        else out.push_back(' ');
    }
    out.push_back(' ');
    return out;
}

// Extracts an explicit model generation tag when clearly stated in name/path (e.g. "qwen4", "qwen3.6", "nemochonk")
static std::string extract_gen_tag(const std::string & raw) {
    const std::string t = normalize_tag_text(raw);
    auto has = [&](const char * pat) { return t.find(pat) != std::string::npos; };
    if (has("nemochonk")) return "nemochonk";
    if (has("muse glimmer") || has("glimmer")) return "muse_glimmer";
    if (has("qwen4") || has("qwen 4")) return "qwen4";
    if (has("qwen3.8") || has("qwen 3.8") || has("q38")) return "qwen3.8";
    if (has("qwen3.6") || has("qwen 3.6")) return "qwen3.6";
    if (has("qwen3.5") || has("qwen 3.5")) return "qwen3.5";
    if (has("qwen3") || has("qwen 3")) return "qwen3";
    if (has("qwen2.5") || has("qwen 2.5")) return "qwen2.5";
    if (has("qwen2") || has("qwen 2")) return "qwen2";
    if (has("glm 5.3") || has("glm5.3") || has("glm53")) return "glm5.3";
    if (has("glm 5.2") || has("glm5.2") || has("glm52")) return "glm5.2";
    if (has("glm 5") || has("glm5")) return "glm5";
    if (has("glm 4.7") || has("glm4.7")) return "glm4.7";
    if (has("glm 4.5") || has("glm4.5")) return "glm4.5";
    if (has("glm 4") || has("glm4")) return "glm4";
    if (has("gemma 4") || has("gemma4")) return "gemma4";
    if (has("gemma 3") || has("gemma3")) return "gemma3";
    if (has("gemma 2") || has("gemma2")) return "gemma2";
    if (has("deepseek v3.2") || has("deepseek 3.2")) return "deepseek3.2";
    if (has("deepseek v3") || has("deepseek 3")) return "deepseek3";
    if (has("deepseek r1")) return "deepseek_r1";
    if (has("step 3.5") || has("step3.5") || has("step35")) return "step3.5";
    if (has("mimo 2") || has("mimo v2") || has("mimo2")) return "mimo2";
    if (has("gpt oss") || has("gptoss")) return "gpt_oss";
    if (has("llama 4") || has("llama4")) return "llama4";
    if (has("llama 3") || has("llama3")) return "llama3";
    if (has("mistral 3") || has("mistral3") || has("pixtral")) return "mistral";
    if (has("minicpm")) return "minicpm";
    return "";
}

static bool gen_tags_compatible(const std::string & model_tag, const std::string & model_arch, const std::string & cand_tag) {
    if (cand_tag.empty()) return true;
    std::string mtag = model_tag;
    if (mtag.empty()) {
        if (model_arch == "nemochonk") mtag = "nemochonk";
        else if (model_arch == "qwen4exp") mtag = "qwen4";
        else if (model_arch == "qwen35" || model_arch == "qwen35moe") mtag = "qwen3.5";
        else if (model_arch == "qwen3" || model_arch == "qwen3moe" || model_arch == "qwen3next") mtag = "qwen3";
        else if (model_arch == "qwen2" || model_arch == "qwen2moe") mtag = "qwen2";
        else if (model_arch == "glm5-next") mtag = "glm5";
        else if (model_arch == "glm-dsa") mtag = "glm5.2";
        else if (model_arch == "glm4" || model_arch == "glm4moe") mtag = "glm4";
        else if (model_arch == "gemma4") mtag = "gemma4";
        else if (model_arch == "gemma3") mtag = "gemma3";
        else if (model_arch == "muse_glimmer") mtag = "muse_glimmer";
        else if (model_arch == "step35") mtag = "step3.5";
        else if (model_arch == "mimo2") mtag = "mimo2";
        else if (model_arch == "deepseek32") mtag = "deepseek3.2";
        else if (model_arch == "deepseek2") mtag = "deepseek3";
    }
    if (mtag.empty()) return true;
    if (mtag == cand_tag) return true;
    // qwen4exp houses both Qwen3.8-Flash-Next (embd=2560) and Qwen4 (embd=2048); embedding_length separates them
    if ((mtag == "qwen4" && cand_tag == "qwen3.8") || (mtag == "qwen3.8" && cand_tag == "qwen4")) {
        return model_arch == "qwen4exp";
    }
    // Generic family tag (e.g. glm5 matches glm5.3)
    if ((mtag == "glm5" && (cand_tag == "glm5.2" || cand_tag == "glm5.3")) ||
        (cand_tag == "glm5" && (mtag == "glm5.2" || mtag == "glm5.3"))) {
        return true;
    }
    if ((mtag == "glm4" && (cand_tag == "glm4.5" || cand_tag == "glm4.7")) ||
        (cand_tag == "glm4" && (mtag == "glm4.5" || mtag == "glm4.7"))) {
        return true;
    }
    return false;
}

static bool projector_arch_compatible(const std::string & proj_type_raw, const std::string & model_arch_raw) {
    if (proj_type_raw.empty() || model_arch_raw.empty()) return true;
    const std::string pt = to_lower_copy(proj_type_raw);
    const std::string ma = to_lower_copy(model_arch_raw);

    if (pt.find("qwen3vl") != std::string::npos || pt.find("qwen25vl") != std::string::npos || pt.find("qwen2vl") != std::string::npos) {
        return ma.rfind("qwen", 0) == 0;
    }
    if (pt.find("pixtral") != std::string::npos) {
        return ma == "nemochonk" || ma.rfind("mistral", 0) == 0 || ma.rfind("pixtral", 0) == 0 || ma == "llama";
    }
    if (pt.find("glm5") != std::string::npos) {
        return ma.rfind("glm5", 0) == 0 || ma == "glm-dsa";
    }
    if (pt.find("glm4") != std::string::npos || pt.find("glm_edge") != std::string::npos) {
        return ma.rfind("glm", 0) == 0 || ma == "chatglm";
    }
    if (pt.find("gemma4") != std::string::npos) {
        return ma == "gemma4";
    }
    if (pt.find("gemma3") != std::string::npos) {
        return ma == "gemma3" || ma == "gemma3n";
    }
    if (pt.find("muse_glimmer") != std::string::npos) {
        return ma == "muse_glimmer";
    }
    if (pt.find("ling3") != std::string::npos) {
        return ma.rfind("bailing", 0) == 0;
    }
    if (pt.find("mimo") != std::string::npos) {
        return ma.rfind("mimo", 0) == 0;
    }
    if (pt.find("llama4") != std::string::npos) {
        return ma == "llama4";
    }
    if (pt.find("minicpm") != std::string::npos) {
        return ma.rfind("minicpm", 0) == 0 || ma.rfind("qwen", 0) == 0 || ma == "llama";
    }
    // Generic projector types (mlp, mlp_norm, ldp, ldpv2, etc.) rely on projection_dim + generation tag
    return true;
}

static bool is_qwen248k_model(const ValinorModelCaps & m) {
    const std::string a = to_lower_copy(m.arch);
    const std::string pre = to_lower_copy(m.tokenizer_pre);
    if (m.vocab_size > 0 && m.vocab_size != 248320) return false;
    if (pre == "qwen4" || pre == "qwen35") return true;
    return a == "qwen4exp" || a == "qwen4" || a == "qwen35" || a == "qwen35moe";
}

} // namespace

ValinorModelCaps valinor_inspect_gguf_file(const std::string & path) {
    ValinorModelCaps caps;
    std::error_code ec;
    fs::path p = fs::u8path(path);
    if (!fs::is_regular_file(p, ec)) {
        return caps;
    }

    const std::string fname = p.filename().u8string();
    const std::string fname_low = to_lower_copy(fname);

    if (is_draft_vocab_file(p)) {
        caps.probed       = true;
        caps.kind         = "vocab";
        caps.family_label = "Draft Vocab";
        caps.model_name   = fname;
        std::ifstream vf(p, std::ios::binary);
        if (vf.is_open()) {
            vf.seekg(0, std::ios::end);
            std::streamoff sz = vf.tellg();
            if (sz >= 4 && sz <= 32 * 1024 * 1024) {
                size_t cnt = (size_t) (sz / 4);
                vf.seekg(0);
                std::vector<int32_t> tids(cnt);
                vf.read((char *) tids.data(), (std::streamsize) (cnt * sizeof(int32_t)));
                if (vf.good() || vf.gcount() == (std::streamsize) (cnt * sizeof(int32_t))) {
                    int32_t mx = 0;
                    for (int32_t id : tids) {
                        if (id > mx) mx = id;
                    }
                    caps.vocab_entry_count  = (uint32_t) cnt;
                    caps.vocab_max_token_id = mx > 0 ? (uint32_t) mx : 0;
                }
            }
        }
        return caps;
    }

    BinReader r(p);
    if (!r.ok) {
        return caps;
    }

    char magic[4] = {};
    if (!r.read_pod(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        return caps;
    }
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!r.read_pod(version) || version < 2 || version > 3) {
        return caps;
    }
    if (!r.read_pod(n_tensors) || !r.read_pod(n_kv) || n_kv > 100000ULL) {
        return caps;
    }

    std::string chat_tmpl;
    bool has_clip_vision = false;
    uint32_t nextn_predict_layers = 0;
    uint32_t vision_blocks = 0;

    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_str(key, 4096) || !r.read_pod(vtype)) {
            break;
        }

        if (key == "general.architecture" && vtype == 8) {
            r.read_str(caps.arch, 256);
        } else if (key == "general.name" && vtype == 8) {
            r.read_str(caps.model_name, 512);
        } else if (key == "tokenizer.chat_template" && vtype == 8) {
            r.read_str(chat_tmpl, 512 * 1024);
        } else if (key == "tokenizer.ggml.model" && vtype == 8) {
            r.read_str(caps.tokenizer_model, 128);
        } else if (key == "tokenizer.ggml.pre" && vtype == 8) {
            r.read_str(caps.tokenizer_pre, 128);
        } else if (key == "tokenizer.ggml.eos_token_id" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) { caps.eos_token_id = v; caps.has_eos_token_id = true; } }
            else            { uint32_t v = 0; if (r.read_pod(v)) { caps.eos_token_id = v; caps.has_eos_token_id = true; } }
        } else if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (r.read_pod(etype) && r.read_pod(count) && count <= 50000000ULL) {
                caps.vocab_size = (uint32_t) count;
                for (uint64_t j = 0; j < count; ++j) {
                    if (!r.skip_val(etype)) break;
                }
            }
        } else if (key == "clip.projector_type" && vtype == 8) {
            r.read_str(caps.projector_type, 128);
        } else if (key == "clip.vision.projection_dim" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.vision_proj_dim = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.vision_proj_dim = v; }
        } else if ((key == "dflash.target_layers" || key == "dspine2.target_layers") && vtype == 9) {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (r.read_pod(etype) && r.read_pod(count) && count <= 1024ULL) {
                for (uint64_t j = 0; j < count; ++j) {
                    if (etype == 4 || etype == 5) {
                        uint32_t v = 0;
                        if (!r.read_pod(v)) break;
                        if (j < 64) caps.target_layers.push_back(v);
                    } else if (etype == 2 || etype == 3) {
                        uint16_t v = 0;
                        if (!r.read_pod(v)) break;
                        if (j < 64) caps.target_layers.push_back(v);
                    } else {
                        if (!r.skip_val(etype)) break;
                    }
                }
            }
        } else if ((key == "dflash.causal" || key == "dflash.attention.causal") && vtype == 7) {
            uint8_t b = 0;
            if (r.read_pod(b)) caps.dflash_causal = (b != 0);
        } else if (key == "clip.has_vision_encoder" && vtype == 7) {
            uint8_t b = 0;
            if (r.read_pod(b)) has_clip_vision = (b != 0);
        } else if (key.size() > 21 && key.substr(key.size() - 21) == ".nextn_predict_layers" && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) nextn_predict_layers = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) nextn_predict_layers = v; }
        } else if ((key.find(".vision.block_count") != std::string::npos || key == "vision.block_count") && (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) vision_blocks = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) vision_blocks = v; }
        } else if (key.size() > 17 && key.substr(key.size() - 17) == ".embedding_length" &&
                   key.find(".vision.") == std::string::npos && key.find(".audio.") == std::string::npos &&
                   (vtype == 4 || vtype == 5 || vtype == 2)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.embedding_length = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.embedding_length = v; }
        } else if (key.size() > 11 && key.substr(key.size() - 11) == ".vocab_size" && (vtype == 4 || vtype == 5)) {
            uint32_t v = 0;
            if (r.read_pod(v) && caps.vocab_size == 0) caps.vocab_size = v;
        } else if (key == "split.no" && (vtype == 2 || vtype == 4)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.split_no = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.split_no = v; }
        } else if (key == "split.count" && (vtype == 2 || vtype == 4)) {
            if (vtype == 2) { uint16_t v = 0; if (r.read_pod(v)) caps.split_count = v; }
            else            { uint32_t v = 0; if (r.read_pod(v)) caps.split_count = v; }
        } else if (key.size() > 12 && key.substr(key.size() - 12) == ".block_count" && vtype == 4) {
            r.read_pod(caps.block_count);
        } else if (key.size() > 13 && key.substr(key.size() - 13) == ".expert_count" && vtype == 4) {
            r.read_pod(caps.expert_count);
        } else if (key.size() > 15 && key.substr(key.size() - 15) == ".context_length" && vtype == 4) {
            r.read_pod(caps.context_length);
        } else if (key.find("per_layer") != std::string::npos || key.find("ple_") != std::string::npos) {
            caps.has_ple_hint = true;
            r.skip_val(vtype);
        } else {
            r.skip_val(vtype);
        }
    }

    caps.nextn_predict_layers = nextn_predict_layers;
    // Skip standalone tokenizer-only GGUF stubs (e.g. *-vocab.gguf with 1 dummy layer)
    if (fname_low.find("-vocab.gguf") != std::string::npos ||
        fname_low.find("_vocab.gguf") != std::string::npos ||
        (caps.block_count <= 1 && contains_ci(caps.model_name, "vocabulary"))) {
        return caps;
    }

    caps.probed = true;
    const std::string arch_low = to_lower_copy(caps.arch);

    if (arch_low == "clip" || (has_clip_vision && caps.block_count == 0) || fname_low.find("mmproj") != std::string::npos) {
        caps.kind = "mmproj";
    } else if (arch_low == "dflash" || arch_low == "dspine2" ||
               fname_low.find("dflash") != std::string::npos ||
               fname_low.find("dspine") != std::string::npos ||
               fname_low.rfind("mtp-", 0) == 0 ||
               fname_low.rfind("mtp_", 0) == 0 ||
               fname_low.find("-mtp") != std::string::npos ||
               fname_low.find("_mtp") != std::string::npos ||
               fname_low.find("-draft") != std::string::npos ||
               fname_low.find("_draft") != std::string::npos) {
        caps.kind = "drafter";
    } else {
        caps.kind = "model";
        const bool arch_supports_mtp =
            (arch_low == "bailingmoe3" || arch_low == "cohere2moe" ||
             arch_low == "deepseek2"   || arch_low == "deepseek32" || arch_low == "deepseek4" ||
             arch_low == "glm4moe"     || arch_low == "glm-dsa"    || arch_low == "glm5-next" ||
             arch_low == "hy_v3"       || arch_low == "mimo2"      || arch_low == "nemochonk" ||
             arch_low == "nemotron_h_moe" || arch_low == "qwen35"  || arch_low == "qwen35moe" ||
             arch_low == "qwen3next"   || arch_low == "qwen4exp"   || arch_low == "step35");
        if (nextn_predict_layers > 0 && arch_supports_mtp) {
            caps.has_builtin_drafter   = true;
            caps.builtin_drafter_label = "Built-in MTP (" + std::to_string(nextn_predict_layers) + "L)";
        }
        if (has_clip_vision || vision_blocks > 0) {
            caps.has_builtin_vision   = true;
            caps.builtin_vision_label = "Built-in Vision";
        }
    }

    if (caps.model_name.empty()) {
        caps.model_name = fname;
    }
    if (arch_low == "qwen4exp" || fname_low.find("qwen3.8") != std::string::npos || fname_low.find("flash-next") != std::string::npos) {
        caps.has_ple_hint = true;
    }

    caps.family_label = classify_family_label(caps.arch, caps.model_name, caps.dflash_causal, caps.kind);
    detect_reasoning_capabilities(caps, chat_tmpl);
    return caps;
}

std::vector<std::string> valinor_default_scan_dirs() {
    std::vector<fs::path> candidates;
    std::error_code ec;

#if defined(_WIN32)
    if (const char * up = std::getenv("USERPROFILE"); up && up[0]) {
        fs::path home = fs::u8path(up);
        candidates.push_back(home / "models");
        candidates.push_back(home / "Models");
        candidates.push_back(home / "Downloads");
        candidates.push_back(home / ".lmstudio" / "models");
        candidates.push_back(home / ".cache" / "llama.cpp");
        candidates.push_back(home / ".cache" / "huggingface" / "hub");
    }
    if (const char * la = std::getenv("LOCALAPPDATA"); la && la[0]) {
        candidates.push_back(fs::u8path(la) / "Valinor" / "models");
    }
    for (const char * drv : { "C:\\models", "D:\\models", "E:\\models", "C:\\LLM", "D:\\LLM" }) {
        candidates.push_back(fs::path(drv));
    }
#else
    if (const char * home_env = std::getenv("HOME"); home_env && home_env[0]) {
        fs::path home(home_env);
        candidates.push_back(home / ".local" / "share" / "valinor" / "models");
        candidates.push_back(home / "models");
        candidates.push_back(home / "Models");
        candidates.push_back(home / ".cache" / "llama.cpp");
        candidates.push_back(home / ".lmstudio" / "models");
        candidates.push_back(home / ".cache" / "huggingface" / "hub");
    }
    candidates.push_back(fs::path("/models"));
    candidates.push_back(fs::path("/backup-models"));
#endif

    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto & p : candidates) {
        if (fs::is_directory(p, ec)) {
            fs::path canon = fs::weakly_canonical(p, ec);
            std::string s = canon.empty() ? p.u8string() : canon.u8string();
            std::string key = to_lower_copy(s);
            if (seen.insert(key).second) {
                out.push_back(s);
            }
        }
    }
    return out;
}

std::vector<ValinorLocalFileEntry> valinor_scan_local_models(
    const std::vector<std::string> & scan_dirs,
    const std::string & exe_dir) {

    std::vector<fs::path> dirs;
    std::set<std::string> seen_dirs;
    std::error_code ec;

    auto add_dir = [&](const fs::path & p) {
        if (p.empty() || !fs::is_directory(p, ec)) return;
        fs::path c = fs::weakly_canonical(p, ec);
        std::string s = c.empty() ? p.u8string() : c.u8string();
        if (seen_dirs.insert(to_lower_copy(s)).second) {
            dirs.push_back(c.empty() ? p : c);
        }
    };

    for (const auto & d : scan_dirs) {
        add_dir(fs::u8path(d));
    }

    // Also inspect bundled draft-vocab folders near executable
    if (!exe_dir.empty()) {
        fs::path p = fs::u8path(exe_dir);
        for (int depth = 0; depth < 4 && !p.empty(); ++depth) {
            add_dir(p / "data" / "draft-vocab");
            add_dir(p / "draft-vocab");
            p = p.parent_path();
        }
    }

    struct ShardGroup {
        std::string first_path;
        std::string base_name;
        std::string folder;
        uint64_t    total_bytes = 0;
        int         count       = 0;
        int         declared_total = 1;
        int         min_index   = 999999;
    };

    std::map<std::string, ShardGroup> shard_groups;
    std::vector<ValinorLocalFileEntry> results;
    std::set<std::string> seen_paths;

    for (const auto & root : dirs) {
        std::error_code it_ec;
        fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, it_ec);
        fs::recursive_directory_iterator end;
        for (; !it_ec && it != end; it.increment(it_ec)) {
            if (it.depth() > 4) {
                it.disable_recursion_pending();
                continue;
            }
            if (!it->is_regular_file(ec)) {
                continue;
            }
            const fs::path & fp = it->path();
            const std::string ext = to_lower_copy(fp.extension().u8string());
            if (ext != ".gguf" && ext != ".bin") {
                continue;
            }
            const std::string fname = fp.filename().u8string();
            if (ext == ".bin" && !is_draft_vocab_file(fp)) {
                continue;
            }

            std::string full_str = fp.u8string();
            if (!seen_paths.insert(to_lower_copy(full_str)).second) {
                continue;
            }

            uint64_t fsz = (uint64_t) fs::file_size(fp, ec);
            if (ext == ".gguf" && fsz < 1024 * 1024) {
                continue; // skip tiny corrupt/placeholder files
            }

            if (ext == ".gguf") {
                ShardMatch sm = parse_shard_suffix(fname);
                if (sm.is_shard && sm.total > 1) {
                    std::string group_key = to_lower_copy((fp.parent_path() / sm.base_key).u8string());
                    auto & g = shard_groups[group_key];
                    g.total_bytes += fsz;
                    g.count       += 1;
                    g.declared_total = std::max(g.declared_total, sm.total);
                    g.base_name   = sm.base_key;
                    g.folder      = fp.parent_path().filename().u8string();
                    if (sm.index < g.min_index) {
                        g.min_index  = sm.index;
                        g.first_path = full_str;
                    }
                    continue;
                }
            }

            ValinorLocalFileEntry entry;
            entry.path         = full_str;
            entry.display_name = fp.stem().u8string();
            entry.folder       = fp.parent_path().filename().u8string();
            entry.total_bytes  = fsz;
            entry.shard_count  = 1;
            entry.caps         = valinor_inspect_gguf_file(full_str);
            entry.kind         = entry.caps.kind.empty() ? (ext == ".bin" ? "vocab" : "model") : entry.caps.kind;
            if (entry.caps.probed) {
                results.push_back(std::move(entry));
            }
        }
    }

    for (auto & [k, g] : shard_groups) {
        if (g.first_path.empty()) continue;
        ValinorLocalFileEntry entry;
        entry.path         = g.first_path;
        entry.display_name = g.base_name;
        entry.folder       = g.folder;
        entry.total_bytes  = g.total_bytes;
        entry.shard_count  = std::max(g.count, g.declared_total);
        entry.caps         = valinor_inspect_gguf_file(g.first_path);
        entry.kind         = entry.caps.kind.empty() ? "model" : entry.caps.kind;
        if (entry.caps.probed) {
            results.push_back(std::move(entry));
        }
    }

    std::sort(results.begin(), results.end(), [](const ValinorLocalFileEntry & a, const ValinorLocalFileEntry & b) {
        if (a.kind != b.kind) return a.kind < b.kind;
        return to_lower_copy(a.display_name) < to_lower_copy(b.display_name);
    });
    return results;
}

bool valinor_is_drafter_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & drafter,
    const std::string & drafter_path) {

    if (!model.probed || model_path.empty() || !drafter.probed) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    const std::string da = to_lower_copy(drafter.arch);
    const uint32_t m_trunk = (model.block_count > model.nextn_predict_layers)
        ? (model.block_count - model.nextn_predict_layers) : model.block_count;
    const uint32_t d_trunk = (drafter.block_count > drafter.nextn_predict_layers)
        ? (drafter.block_count - drafter.nextn_predict_layers) : drafter.block_count;

    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string d_tag = extract_gen_tag(drafter.model_name + " " + drafter_path);

    // 1. DFlash / DSpine / DSpine2 drafters: require exact hidden dim, compatible target_layers, and matching tokenizer
    if (da == "dflash" || da == "dspine2") {
        if (model.embedding_length == 0 || drafter.embedding_length == 0 ||
            model.embedding_length != drafter.embedding_length) {
            return false;
        }
        if (!drafter.target_layers.empty() && m_trunk > 0) {
            uint32_t max_tl = 0;
            for (uint32_t tl : drafter.target_layers) {
                if (tl > max_tl) max_tl = tl;
            }
            if (max_tl > m_trunk) return false;
            // Drafters tap deep layers near the top of the trunk (within ~8 layers of trunk depth)
            if (m_trunk > max_tl + 10) return false;
        }
        if (drafter.vocab_size > 0 && model.vocab_size > 0 && drafter.vocab_size != model.vocab_size) {
            return false;
        }
        if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
            return false;
        }
        if (!gen_tags_compatible(m_tag, ma, d_tag)) {
            return false;
        }
        return true;
    }

    // 2. External MTP drafter (e.g. mtp-Qwen4-35B-A3B, mtp-NemoChonk-Nano, mtp-Qwen3.8-Flash-Next)
    if (drafter.nextn_predict_layers > 0) {
        if (da != ma) return false;
        if (model.embedding_length > 0 && drafter.embedding_length > 0 &&
            model.embedding_length != drafter.embedding_length) {
            return false;
        }
        if (m_trunk > 0 && d_trunk > 0 && m_trunk != d_trunk) {
            return false;
        }
        if (drafter.vocab_size > 0 && model.vocab_size > 0 && drafter.vocab_size != model.vocab_size) {
            return false;
        }
        if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
            return false;
        }
        if (!gen_tags_compatible(m_tag, ma, d_tag)) {
            return false;
        }
        return true;
    }

    // 3. Generic standalone small draft model: must share the exact tokenizer/vocab
    if (drafter.vocab_size == 0 || model.vocab_size == 0 || drafter.vocab_size != model.vocab_size) {
        return false;
    }
    if (drafter.has_eos_token_id && model.has_eos_token_id && drafter.eos_token_id != model.eos_token_id) {
        return false;
    }
    if (!drafter.tokenizer_model.empty() && !model.tokenizer_model.empty() &&
        to_lower_copy(drafter.tokenizer_model) != to_lower_copy(model.tokenizer_model)) {
        return false;
    }
    if (!gen_tags_compatible(m_tag, ma, d_tag)) {
        return false;
    }
    return true;
}

bool valinor_is_mmproj_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & mmproj,
    const std::string & mmproj_path) {

    if (!model.probed || model_path.empty() || !mmproj.probed) {
        return false;
    }
    // Hard engine requirement (mtmd.cpp: n_embd_text == clip_n_mmproj_embd)
    if (model.embedding_length == 0 || mmproj.vision_proj_dim == 0 ||
        model.embedding_length != mmproj.vision_proj_dim) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    if (!projector_arch_compatible(mmproj.projector_type, ma)) {
        return false;
    }
    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string v_tag = extract_gen_tag(mmproj.model_name + " " + mmproj_path);
    if (!gen_tags_compatible(m_tag, ma, v_tag)) {
        return false;
    }
    return true;
}

bool valinor_is_vocab_compatible(
    const ValinorModelCaps & model,
    const std::string & model_path,
    const ValinorModelCaps & vocab,
    const std::string & vocab_path) {

    if (!model.probed || model_path.empty() || !vocab.probed) {
        return false;
    }
    // Hard bounds check: every token ID in the FR-Spec .bin must be < target vocab_size
    if (model.vocab_size > 0 && vocab.vocab_max_token_id >= model.vocab_size) {
        return false;
    }
    const std::string ma = to_lower_copy(model.arch);
    fs::path vp = fs::u8path(vocab_path);
    const std::string parent_low = to_lower_copy(vp.parent_path().filename().u8string());
    const std::string fname_low  = to_lower_copy(vp.filename().u8string());

    // Bundled Valinor/Strata draft-vocab/*.bin lists (en, fr, en-fr, latin, cjk, cyrillic, arabic)
    // are specifically for the 248,320-token Qwen3.5/3.8/4 tokenizer.
    if (parent_low == "draft-vocab" || parent_low == "draft_vocab" || fname_low == "en-fr.bin") {
        return is_qwen248k_model(model);
    }

    // NemoChonk FR-Spec vocabs (nemochonk-en65k*.bin)
    if (fname_low.find("nemochonk") != std::string::npos || parent_low.find("nemochonk") != std::string::npos) {
        return ma == "nemochonk";
    }

    // Check explicit model family tag on custom vocab filenames
    const std::string m_tag = extract_gen_tag(model.model_name + " " + model_path);
    const std::string v_tag = extract_gen_tag(vocab_path);
    if (!gen_tags_compatible(m_tag, ma, v_tag)) {
        return false;
    }

    // If no explicit tag, require same directory tree as model so unrelated generic .bin files don't leak across models
    std::error_code ec;
    fs::path mp = fs::u8path(model_path).parent_path();
    fs::path vdir = vp.parent_path();
    if (v_tag.empty() && !mp.empty() && !vdir.empty()) {
        std::string mp_s = to_lower_copy(mp.u8string());
        std::string vd_s = to_lower_copy(vdir.u8string());
        if (mp_s != vd_s && mp_s.find(vd_s) == std::string::npos && vd_s.find(mp_s) == std::string::npos) {
            return false;
        }
    }
    return true;
}
