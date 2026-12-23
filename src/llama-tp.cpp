// llama-tp.cpp — tensor-parallel weight slicing for qwen4exp (plan T2).
//
// The pack loads exactly as in single-GPU production: full metadata tensors, mmap views
// intact, the loader's buffer-span logic untouched. AFTER load_all_data we slice in place:
// contiguous row slices become pointer surgery on the mapping view (zero copy), and
// multi-segment / column families are gathered into a private buffer detached from the
// mapping. Finally the hparams are localized so the graph and KV cache see rank-local
// geometry. Routed experts, router, hc_*, norms, indexer and PLE stay full (replicated).
#include "llama-tp.h"

#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <string>

// ---- T3 rank state (defined here so post_load can set them) ----
static thread_local int g_tp_rank = -1;
static int g_tp_nranks = 0;

extern "C" int llama_tp_get_rank(void) { return g_tp_rank; }
extern "C" void llama_tp_set_rank(int r) { g_tp_rank = r; }

#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-hparams.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <atomic>
#include <mutex>
#include <unordered_map>

static std::mutex g_tp_share_mu;
static void *     g_tp_ple_data  = nullptr;
static size_t     g_tp_ple_bytes = 0;
struct tp_shared_buf { void * data; size_t bytes; };
static std::unordered_map<std::string, tp_shared_buf> g_tp_shared_experts;
static std::atomic<bool> g_tp_rank0_host_experts{false};

extern "C" void llama_tp_share_ple_set(void * data, size_t bytes) {
    std::lock_guard<std::mutex> lk(g_tp_share_mu);
    if (data && bytes > 0) {
        g_tp_ple_data  = data;
        g_tp_ple_bytes = bytes;
    }
}
extern "C" void * llama_tp_share_ple_get(size_t bytes) {
    std::lock_guard<std::mutex> lk(g_tp_share_mu);
    return (g_tp_ple_data && g_tp_ple_bytes == bytes) ? g_tp_ple_data : nullptr;
}
extern "C" bool llama_tp_expert_split_on(void) {
    static const bool on = [] {
        const char * tp = getenv("LLAMA_TP");
        if (!tp || atoi(tp) == 0) return false;
        const char * es = getenv("LLAMA_TP_EXPERT_SPLIT");
        if (es && atoi(es) == 0) return false;
        const char * cm = getenv("GGML_CUDA_MOE_CACHE_MODE");
        if (cm && (strcmp(cm, "off") == 0 || strcmp(cm, "0") == 0)) return false;
        return true;
    }();
    return on && g_tp_rank0_host_experts.load(std::memory_order_relaxed);
}
extern "C" bool llama_tp_vocab_split_on(void) {
    static const bool on = [] {
        const char * tp = getenv("LLAMA_TP");
        if (!tp || atoi(tp) == 0) return false;
        const char * vs = getenv("LLAMA_TP_VOCAB_SPLIT");
        if (vs && atoi(vs) == 0) return false;
        return true;
    }();
    return on;
}
extern "C" bool llama_tp_nemochonk_shexp_split_on(void) {
    static const bool on = [] {
        const char * tp = getenv("LLAMA_TP");
        if (!tp || atoi(tp) == 0) return false;
        const char * ss = getenv("LLAMA_TP_SHEXP_SPLIT");
        if (ss && atoi(ss) == 0) return false;
        return true;
    }();
    return on;
}

namespace {

enum Mode { NONE, ROWS, COLS };

struct Range {
    int64_t begin;   // elements along the sliced axis in the FULL tensor
    int64_t count;
};

struct Geometry {
    int64_t rank;
    int64_t nr;
    int64_t K;       // full SSM group count
    int64_t V;       // full SSM v-head count (dt_rank)
    int64_t S;       // SSM state size
    int64_t H;       // full attention heads (per layer)
    int64_t HK;      // full kv heads (per layer)
    int64_t HD;      // head dim (per layer)
    int64_t FF;      // full shared-expert FFN size
};

int64_t row_bytes_of(const ggml_tensor * t) {
    return ggml_row_size(t->type, t->ne[0]);
}

bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// v-heads owned by this rank, in units of `per_head` elements per v-head
// (S for row/column blocks of state-sized data, 1 for per-head scalars).
// A v-head H reads k-head H % K (the GDN kernel). This rank holds k-heads [kb, kb+own),
// so it holds every v-head with that remainder: the V/K ranges j*K + kb, in that order.
// Local v-head h then reads local k-head h % own, which is what the kernel does after
// the head count is halved.
std::vector<Range> v_head_ranges(const Geometry & g, int64_t per_head) {
    const int64_t G   = g.V / g.K;        // v-heads per k-head
    const int64_t own = g.K / g.nr;
    const int64_t kb  = g.rank * own;
    std::vector<Range> v;
    for (int64_t j = 0; j < G; ++j) {
        v.push_back({ (j * g.K + kb) * per_head, own * per_head });
    }
    return v;
}

std::vector<Range> qkv_rows(const Geometry & g) {
    const int64_t own = g.K / g.nr;
    const int64_t kb = g.rank * own;
    std::vector<Range> r;
    r.push_back({ kb * g.S, own * g.S });                       // q rows
    r.push_back({ g.K * g.S + kb * g.S, own * g.S });           // k rows
    const int64_t v0 = 2 * g.K * g.S;
    for (const auto & x : v_head_ranges(g, g.S)) {              // v rows, strided by k-head
        r.push_back({ v0 + x.begin, x.count });
    }
    return r;
}

int64_t total_count(const std::vector<Range> & r) {
    int64_t n = 0;
    for (const auto & x : r) {
        n += x.count;
    }
    return n;
}

// classify a weight. mode != NONE means the tensor must be sliced; full_axis is the
// expected FULL length along the sliced axis (validated against the loaded tensor).
std::vector<Range> ranges_for(const std::string & name, const Geometry & g, Mode & mode, int64_t & full_axis) {
    const int64_t own_h  = g.H  / g.nr;
    const int64_t own_hk = g.HK / g.nr;

    if (ends_with(name, "attn_qkv.weight") || ends_with(name, "ssm_conv1d.weight")) {
        mode = ROWS; full_axis = 2 * g.K * g.S + g.V * g.S; return qkv_rows(g);
    }
    if (ends_with(name, "attn_gate.weight")) {
        mode = ROWS; full_axis = g.V * g.S; return v_head_ranges(g, g.S);
    }
    if (ends_with(name, "ssm_alpha.weight") || ends_with(name, "ssm_beta.weight")) {
        mode = ROWS; full_axis = g.V; return v_head_ranges(g, 1);
    }
    if (ends_with(name, "ssm_dt.bias") || ends_with(name, "ssm_a")) {
        mode = COLS; full_axis = g.V; return v_head_ranges(g, 1);
    }
    if (ends_with(name, "ssm_out.weight")) {
        mode = COLS; full_axis = g.V * g.S; return v_head_ranges(g, g.S);
    }
    // wq holds [q|gate] interleaved per head, so a head block slices as one contiguous run
    if (ends_with(name, "attn_q.weight")) {
        mode = ROWS; full_axis = 2 * g.H * g.HD;
        return { { g.rank * own_h * 2 * g.HD, own_h * 2 * g.HD } };
    }
    if (ends_with(name, "attn_k.weight") || ends_with(name, "attn_v.weight")) {
        mode = ROWS; full_axis = g.HK * g.HD; return { { g.rank * own_hk * g.HD, own_hk * g.HD } };
    }
    if (ends_with(name, "attn_output.weight")) {
        mode = COLS; full_axis = g.H * g.HD; return { { g.rank * own_h * g.HD, own_h * g.HD } };
    }
    if (ends_with(name, "ffn_gate_shexp.weight") || ends_with(name, "ffn_up_shexp.weight")) {
        mode = ROWS; full_axis = g.FF; return { { g.rank * g.FF / g.nr, g.FF / g.nr } };
    }
    if (ends_with(name, "ffn_down_shexp.weight")) {
        mode = COLS; full_axis = g.FF; return { { g.rank * g.FF / g.nr, g.FF / g.nr } };
    }
    mode = NONE; full_axis = 0; return {};
}

// NemoChonk tensor-parallel slicing:
//  - GDP layers (is_recr): split 24 heads -> 12/rank across 3 Householder steps (q[h*d], k[r][h*d], v[r][h*v])
//  - MQA layers (!is_recr): split 16 Q heads -> 8/rank; 1 KV head and DSA indexer replicated
//  - Dense FFN (4 layers): split n_ff (12288 -> 6144/rank)
//  - MoE layers (28 layers): optional shared-expert split (4096 -> 2048/rank); routed experts uploaded & sliced in VRAM after compaction
std::vector<Range> ranges_for_nemochonk(
        const std::string & name, int il, const llama_hparams & hp, int rank, int nr,
        Mode & mode, int64_t & full_axis) {
    mode = NONE; full_axis = 0;
    const bool is_recr = hp.is_recr(il);
    if (is_recr) {
        const int64_t h   = hp.ssm_n_group;
        const int64_t own = h / nr;
        const int64_t d   = hp.ssm_d_state;
        const int64_t v   = hp.ssm_d_inner / h;
        const int64_t r   = hp.ssm_householder_count;
        if (ends_with(name, "attn_q.weight")) {
            mode = ROWS; full_axis = h * d;
            return { { rank * own * d, own * d } };
        }
        if (ends_with(name, "attn_k.weight")) {
            mode = ROWS; full_axis = h * d * r;
            std::vector<Range> res;
            for (int64_t s = 0; s < r; ++s) {
                res.push_back({ s * h * d + rank * own * d, own * d });
            }
            return res;
        }
        if (ends_with(name, "attn_v.weight")) {
            mode = ROWS; full_axis = h * v * r;
            std::vector<Range> res;
            for (int64_t s = 0; s < r; ++s) {
                res.push_back({ s * h * v + rank * own * v, own * v });
            }
            return res;
        }
        if (ends_with(name, "attn_gate.weight")) {
            mode = ROWS; full_axis = h * v;
            return { { rank * own * v, own * v } };
        }
        if (ends_with(name, "attn_output.weight")) {
            mode = COLS; full_axis = h * v;
            return { { rank * own * v, own * v } };
        }
        if (ends_with(name, "ssm_conv1d.weight")) {
            mode = ROWS; full_axis = h * (d + r * (d + v));
            std::vector<Range> res;
            res.push_back({ rank * own * d, own * d }); // q
            const int64_t k0 = h * d;
            for (int64_t s = 0; s < r; ++s) {
                res.push_back({ k0 + s * h * d + rank * own * d, own * d }); // k
            }
            const int64_t v0 = h * d * (1 + r);
            for (int64_t s = 0; s < r; ++s) {
                res.push_back({ v0 + s * h * v + rank * own * v, own * v }); // v
            }
            return res;
        }
        if (ends_with(name, "ssm_alpha.weight")) {
            mode = ROWS; full_axis = h;
            return { { rank * own, own } };
        }
        if (ends_with(name, "ssm_beta.weight")) {
            mode = ROWS; full_axis = h * r;
            std::vector<Range> res;
            for (int64_t s = 0; s < r; ++s) {
                res.push_back({ s * h + rank * own, own });
            }
            return res;
        }
        if (ends_with(name, "ssm_a.weight") || ends_with(name, "ssm_a") || ends_with(name, "ssm_dt.bias")) {
            mode = COLS; full_axis = h;
            return { { rank * own, own } };
        }
        if (ends_with(name, "ssm_norm.weight")) {
            mode = COLS; full_axis = h * v;
            return { { rank * own * v, own * v } };
        }
    } else {
        const int64_t qh     = hp.n_head(il);
        const int64_t own_qh = qh / nr;
        const int64_t hd     = hp.n_embd_head_k(il);
        if (ends_with(name, "attn_q.weight")) {
            mode = ROWS; full_axis = qh * hd;
            return { { rank * own_qh * hd, own_qh * hd } };
        }
        if (ends_with(name, "attn_output.weight")) {
            mode = COLS; full_axis = qh * hd;
            return { { rank * own_qh * hd, own_qh * hd } };
        }
        // attn_k / attn_v (n_head_kv == 1) and indexer.* stay replicated
    }

    if (!hp.n_ff_exp(il) && hp.n_ff(il) > 0) {
        const int64_t ff = hp.n_ff(il);
        if (ends_with(name, "ffn_up.weight")) {
            mode = ROWS; full_axis = ff;
            return { { rank * (ff / nr), ff / nr } };
        }
        if (ends_with(name, "ffn_down.weight")) {
            mode = COLS; full_axis = ff;
            return { { rank * (ff / nr), ff / nr } };
        }
    } else if (hp.n_ff_exp(il) > 0 && llama_tp_nemochonk_shexp_split_on()) {
        const int64_t f = hp.n_ff_exp(il);
        if (ends_with(name, "ffn_up_shexp.weight")) {
            mode = ROWS; full_axis = f;
            return { { rank * (f / nr), f / nr } };
        }
        if (ends_with(name, "ffn_down_shexp.weight")) {
            mode = COLS; full_axis = f;
            return { { rank * (f / nr), f / nr } };
        }
    }
    return {};
}

bool localize_nemochonk(llama_hparams & hp, int nr, std::string & err) {
    if (hp.ssm_n_group % nr || hp.ssm_dt_rank % nr || hp.ssm_d_inner % nr) {
        err = "nemochonk tp: ssm head counts do not divide by cards";
        return false;
    }
    const uint32_t nl = hp.n_layer() + (llama_tp_draft_on() ? hp.n_layer_nextn : 0);
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] > 0) {
            if (hp.n_head_arr[il] % nr) {
                err = "nemochonk tp: layer " + std::to_string(il) + " n_head does not divide by cards";
                return false;
            }
            hp.n_head_arr[il] /= nr;
        }
        // n_head_kv_arr[il] == 1 stays replicated on MQA layers (0 on GDP layers)
        if (!hp.n_ff_exp(il) && hp.n_ff_arr[il] > 0) {
            if (hp.n_ff_arr[il] % nr) {
                err = "nemochonk tp: layer " + std::to_string(il) + " n_ff does not divide by cards";
                return false;
            }
            hp.n_ff_arr[il] /= nr;
        }
    }
    hp.ssm_n_group /= nr;
    hp.ssm_dt_rank /= nr;
    hp.ssm_d_inner /= nr;
    return true;
}

// Muse Glimmer (dense GQA + gated attention + dense SwiGLU FFN) tensor-parallel slicing:
//  - Attention: split Q heads (32 -> 16/rank), KV heads (2 -> 1/rank), attn_gate (4096 -> 2048/rank), wo cols (4096 -> 2048/rank)
//  - Dense FFN: split ffn_gate/ffn_up rows (19968 -> 9984/rank), ffn_down cols (19968 -> 9984/rank)
//  - Replicated: token_embd, all norms (incl. QK-norm), all scalar NVFP4 .scale / .input_scale tensors
std::vector<Range> ranges_for_muse_glimmer(
        const std::string & name, int il, const llama_hparams & hp, int rank, int nr,
        Mode & mode, int64_t & full_axis) {
    mode = NONE; full_axis = 0;
    const int64_t nh   = hp.n_head(il);
    const int64_t nhkv = hp.n_head_kv(il);
    const int64_t hd   = hp.n_embd_head_k(il);
    const int64_t ff   = hp.n_ff(il);

    if (ends_with(name, "attn_q.weight") || ends_with(name, "attn_gate.weight")) {
        if (nh % nr == 0) {
            const int64_t own = nh / nr;
            mode = ROWS; full_axis = nh * hd;
            return { { rank * own * hd, own * hd } };
        }
    }
    if (ends_with(name, "attn_k.weight") || ends_with(name, "attn_v.weight")) {
        if (nhkv % nr == 0) {
            const int64_t own = nhkv / nr;
            mode = ROWS; full_axis = nhkv * hd;
            return { { rank * own * hd, own * hd } };
        }
    }
    if (ends_with(name, "attn_output.weight")) {
        if (nh % nr == 0) {
            const int64_t own = nh / nr;
            mode = COLS; full_axis = nh * hd;
            return { { rank * own * hd, own * hd } };
        }
    }
    if (ends_with(name, "ffn_gate.weight") || ends_with(name, "ffn_up.weight")) {
        if (ff > 0 && ff % nr == 0) {
            const int64_t own = ff / nr;
            mode = ROWS; full_axis = ff;
            return { { rank * own, own } };
        }
    }
    if (ends_with(name, "ffn_down.weight")) {
        if (ff > 0 && ff % nr == 0) {
            const int64_t own = ff / nr;
            mode = COLS; full_axis = ff;
            return { { rank * own, own } };
        }
    }
    return {};
}

bool localize_muse_glimmer(llama_hparams & hp, int nr, std::string & err) {
    const uint32_t nl = hp.n_layer();
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] % nr || hp.n_head_kv_arr[il] % nr) {
            err = "muse-glimmer tp: layer " + std::to_string(il) + " attention heads do not divide by cards";
            return false;
        }
        if (hp.n_ff_arr[il] % nr) {
            err = "muse-glimmer tp: layer " + std::to_string(il) + " n_ff does not divide by cards";
            return false;
        }
        hp.n_head_arr[il]    /= nr;
        hp.n_head_kv_arr[il] /= nr;
        hp.n_ff_arr[il]      /= nr;
    }
    return true;
}

// Nemotron-H MoE (Cascade-3: Mamba-2 + NoPE GQA + Unclamped ReLU^2 MoE) tensor-parallel slicing:
//  - Mamba-2 layers (is_recr): split 64 heads / 8 groups -> 32 heads / 4 groups per rank
//    (ssm_in 5-range [z|x|B|C|dt], ssm_conv1d weight+bias 3-range [x|B|C], ssm_dt.bias, ssm_a, ssm_d, ssm_norm, ssm_out)
//  - NoPE Attention layers (!is_recr && n_ff==0): split Q heads (32->16), KV heads (2->1), wo cols (4096->2048)
//  - MoE FFN layers: split shared expert (3712->1856/rank); routed experts use disjoint moe-cache TP split
std::vector<Range> ranges_for_nemotron_h_moe(
        const std::string & name, int il, const llama_hparams & hp, int rank, int nr,
        Mode & mode, int64_t & full_axis) {
    mode = NONE; full_axis = 0;
    if (hp.is_recr(il)) {
        const int64_t d_inner = hp.ssm_d_inner;
        const int64_t d_state = hp.ssm_d_state;
        const int64_t n_head  = hp.ssm_dt_rank;
        const int64_t n_group = hp.ssm_n_group;
        const int64_t own_d   = d_inner / nr;
        const int64_t own_h   = n_head  / nr;
        const int64_t own_g   = n_group / nr;
        const int64_t gd      = n_group * d_state;
        const int64_t own_gd  = own_g   * d_state;

        if (ends_with(name, "ssm_in.weight")) {
            mode = ROWS;
            full_axis = 2 * d_inner + 2 * gd + n_head;
            return {
                { rank * own_d,                              own_d  }, // z
                { d_inner + rank * own_d,                    own_d  }, // x
                { 2 * d_inner + rank * own_gd,               own_gd }, // B
                { 2 * d_inner + gd + rank * own_gd,          own_gd }, // C
                { 2 * d_inner + 2 * gd + rank * own_h,       own_h  }, // dt
            };
        }
        if (ends_with(name, "ssm_conv1d.weight")) {
            mode = ROWS;
            full_axis = d_inner + 2 * gd;
            return {
                { rank * own_d,                     own_d  }, // x
                { d_inner + rank * own_gd,          own_gd }, // B
                { d_inner + gd + rank * own_gd,     own_gd }, // C
            };
        }
        if (ends_with(name, "ssm_conv1d.bias")) {
            mode = COLS;
            full_axis = d_inner + 2 * gd;
            return {
                { rank * own_d,                     own_d  }, // x
                { d_inner + rank * own_gd,          own_gd }, // B
                { d_inner + gd + rank * own_gd,     own_gd }, // C
            };
        }
        if (ends_with(name, "ssm_dt.bias")) {
            mode = COLS; full_axis = n_head;
            return { { rank * own_h, own_h } };
        }
        if (ends_with(name, "ssm_a") || ends_with(name, "ssm_d")) {
            mode = ROWS; full_axis = n_head;
            return { { rank * own_h, own_h } };
        }
        if (ends_with(name, "ssm_norm.weight")) {
            mode = ROWS; full_axis = n_group;
            return { { rank * own_g, own_g } };
        }
        if (ends_with(name, "ssm_out.weight")) {
            mode = COLS; full_axis = d_inner;
            return { { rank * own_d, own_d } };
        }
        return {};
    }

    if (hp.n_ff(il) == 0) {
        const int64_t nh   = hp.n_head(il);
        const int64_t nhkv = hp.n_head_kv(il);
        const int64_t hd   = hp.n_embd_head_k(il);
        if (ends_with(name, "attn_q.weight") && nh % nr == 0) {
            const int64_t own = nh / nr;
            mode = ROWS; full_axis = nh * hd;
            return { { rank * own * hd, own * hd } };
        }
        if ((ends_with(name, "attn_k.weight") || ends_with(name, "attn_v.weight")) && nhkv > 0 && nhkv % nr == 0) {
            const int64_t own = nhkv / nr;
            mode = ROWS; full_axis = nhkv * hd;
            return { { rank * own * hd, own * hd } };
        }
        if (ends_with(name, "attn_output.weight") && nh % nr == 0) {
            const int64_t own = nh / nr;
            mode = COLS; full_axis = nh * hd;
            return { { rank * own * hd, own * hd } };
        }
        return {};
    }

    if (hp.n_expert > 0) {
        if (hp.n_ff_shexp > 0 && hp.n_ff_shexp % nr == 0 && llama_tp_nemochonk_shexp_split_on()) {
            const int64_t f   = hp.n_ff_shexp;
            const int64_t own = f / nr;
            if (ends_with(name, "ffn_up_shexp.weight")) {
                mode = ROWS; full_axis = f;
                return { { rank * own, own } };
            }
            if (ends_with(name, "ffn_down_shexp.weight")) {
                mode = COLS; full_axis = f;
                return { { rank * own, own } };
            }
        }
    } else if (hp.n_ff(il) > 0 && hp.n_ff(il) % nr == 0) {
        const int64_t ff  = hp.n_ff(il);
        const int64_t own = ff / nr;
        if (ends_with(name, "ffn_up.weight")) {
            mode = ROWS; full_axis = ff;
            return { { rank * own, own } };
        }
        if (ends_with(name, "ffn_down.weight")) {
            mode = COLS; full_axis = ff;
            return { { rank * own, own } };
        }
    }
    return {};
}

bool localize_nemotron_h_moe(llama_hparams & hp, int nr, std::string & err) {
    if (hp.ssm_n_group % nr || hp.ssm_dt_rank % nr || hp.ssm_d_inner % nr) {
        err = "nemotron_h_moe tp: ssm dimensions do not divide by cards";
        return false;
    }
    const uint32_t nl = hp.n_layer();
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] > 0) {
            if (hp.n_head_arr[il] % nr) {
                err = "nemotron_h_moe tp: layer " + std::to_string(il) + " n_head does not divide by cards";
                return false;
            }
            hp.n_head_arr[il] /= nr;
        }
        if (hp.n_head_kv_arr[il] > 0 && hp.n_head_kv_arr[il] % nr == 0) {
            hp.n_head_kv_arr[il] /= nr;
        }
        if (hp.n_expert == 0 && hp.n_ff_arr[il] > 0) {
            if (hp.n_ff_arr[il] % nr) {
                err = "nemotron_h_moe tp: layer " + std::to_string(il) + " n_ff does not divide by cards";
                return false;
            }
            hp.n_ff_arr[il] /= nr;
        }
    }
    hp.ssm_n_group /= nr;
    hp.ssm_dt_rank /= nr;
    hp.ssm_d_inner /= nr;
    if (hp.n_expert > 0 && hp.n_ff_shexp > 0 && llama_tp_nemochonk_shexp_split_on()) {
        if (hp.n_ff_shexp % nr) {
            err = "nemotron_h_moe tp: n_ff_shexp does not divide by cards";
            return false;
        }
        hp.n_ff_shexp /= nr;
    }
    return true;
}

void fix_nb(ggml_tensor * t) {
    t->nb[0] = ggml_type_size(t->type);
    t->nb[1] = ggml_row_size(t->type, t->ne[0]);
    t->nb[2] = t->nb[1] * t->ne[1];
    t->nb[3] = t->nb[2] * t->ne[2];
}

// a private buffer to hold a gathered slice: host mappings go to plain CPU memory,
// device tensors keep their device buffer type
ggml_backend_buffer_t alloc_private(const ggml_tensor * t, size_t bytes, ggml_backend_dev_t fallback_dev) {
    ggml_backend_buffer_type_t buft = t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
    if (buft == nullptr || ggml_backend_buft_is_host(buft)) {
        // lazy tensors have no buffer yet; give the slice a real one on this rank's compute device
        ggml_backend_dev_t dev = fallback_dev ? fallback_dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        }
        buft = ggml_backend_dev_buffer_type(dev);
    }
    ggml_backend_buffer_t nb = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (nb) {
        ggml_backend_buffer_set_usage(nb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    return nb;
}

void detach_into(ggml_tensor * t, ggml_backend_buffer_t nb, const uint8_t * src, size_t bytes) {
    t->buffer = nb;
    t->data = (uint8_t *) ggml_backend_buffer_get_base(nb);
    ggml_backend_tensor_set(t, src, 0, bytes);
}

void apply_rows(const std::string & name, ggml_tensor * t, const llama_model_loader::llama_tensor_weight & w,
                llama_model_loader & ml, const std::vector<Range> & ranges, ggml_backend_dev_t fallback_dev, std::string & err) {
    const int64_t rb = row_bytes_of(t);
    const int64_t total = total_count(ranges);
    if (ml.no_alloc) {
        t->ne[1] = total;
        fix_nb(t);
        return;
    }
    if (ranges.size() == 1) {
        // contiguous slice: re-point the mapping view, no copy
        t->data = (uint8_t *) t->data + ranges[0].begin * rb;
        t->ne[1] = ranges[0].count;
        fix_nb(t);
        return;
    }
    const int64_t full_bytes = t->ne[1] * rb;
    const int64_t dst_bytes = total * rb;
    // read the full tensor straight from the shard file: the mmap span may not cover this
    // tensor (MoE CPU overrides shrink the mapped ranges), so the mapping pointer is not safe
    std::vector<uint8_t> full(full_bytes);
    ml.files[w.idx]->seek(w.offs, SEEK_SET);
    ml.files[w.idx]->read_raw_unsafe(full.data(), full_bytes);
    const uint8_t * fsrc = full.data();
    std::vector<uint8_t> dst(dst_bytes);
    int64_t i = 0;
    for (const auto & r : ranges) {
        memcpy(dst.data() + i * rb, fsrc + r.begin * rb, r.count * rb);
        i += r.count;
    }
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer) && dst_bytes <= (size_t) full_bytes) {
        ggml_backend_tensor_set(t, dst.data(), 0, dst_bytes);
    } else {
        ggml_backend_buffer_t nb = alloc_private(t, dst_bytes, fallback_dev);
        if (!nb) {
            err = "tp: alloc failed for " + name;
            return;
        }
        detach_into(t, nb, dst.data(), dst_bytes);
    }
    t->ne[1] = total;
    fix_nb(t);
}

void apply_cols(const std::string & name, ggml_tensor * t, const llama_model_loader::llama_tensor_weight & w,
                llama_model_loader & ml, const std::vector<Range> & ranges, ggml_backend_dev_t fallback_dev, std::string & err) {
    const int64_t rb_full = row_bytes_of(t);
    const int64_t ne1 = t->ne[1];
    const int64_t total = total_count(ranges);
    if (ml.no_alloc) {
        t->ne[0] = total;
        fix_nb(t);
        return;
    }
    const int64_t blk = ggml_blck_size(t->type);
    const int64_t ts  = ggml_type_size(t->type);
    const int64_t full_bytes = ne1 * rb_full;
    const int64_t dst_bytes = ne1 * total / blk * ts;
    // read the full tensor straight from the shard file: the mmap span may not cover this
    // tensor (MoE CPU overrides shrink the mapped ranges), so the mapping pointer is not safe
    std::vector<uint8_t> full(full_bytes);
    ml.files[w.idx]->seek(w.offs, SEEK_SET);
    ml.files[w.idx]->read_raw_unsafe(full.data(), full_bytes);
    const uint8_t * fsrc = full.data();
    std::vector<uint8_t> dst(dst_bytes);
    const int64_t rb_dst = total / blk * ts;
    for (int64_t i = 0; i < ne1; ++i) {
        int64_t d0 = 0;
        for (const auto & r : ranges) {
            memcpy(dst.data() + i * rb_dst + d0,
                   fsrc + i * rb_full + r.begin / blk * ts,
                   r.count / blk * ts);
            d0 += r.count / blk * ts;
        }
    }
    if (t->buffer && !ggml_backend_buffer_is_host(t->buffer) && dst_bytes <= (size_t) full_bytes) {
        ggml_backend_tensor_set(t, dst.data(), 0, dst_bytes);
    } else {
        ggml_backend_buffer_t nb = alloc_private(t, dst_bytes, fallback_dev);
        if (!nb) {
            err = "tp: alloc failed for " + name;
            return;
        }
        detach_into(t, nb, dst.data(), dst_bytes);
    }
    t->ne[0] = total;
    fix_nb(t);
}

bool localize(llama_hparams & hp, int nr, std::string & err) {
    auto even = [&](uint32_t n, const char * what) -> bool {
        if (n % nr) {
            err = std::string(what) + " does not divide by the cards";
            return false;
        }
        return true;
    };
    if (!even(hp.ssm_n_group, "ssm_n_group")) return false;
    if (hp.ssm_dt_rank % hp.ssm_n_group) { err = "ssm_dt_rank is not a multiple of ssm_n_group"; return false; }
    if (hp.ssm_n_group / nr == 0) { err = "ssm_n_group too small to split"; return false; }
    if (hp.n_ff_shexp && hp.n_ff_shexp % nr) { err = "n_ff_shexp does not divide by the cards"; return false; }

    const uint32_t nl = hp.n_layer() + (llama_tp_draft_on() ? hp.n_layer_nextn : 0);
    for (uint32_t il = 0; il < nl; ++il) {
        if (hp.n_head_arr[il] % nr || hp.n_head_kv_arr[il] % nr) {
            err = "layer " + std::to_string(il) + " heads do not divide by the cards";
            return false;
        }
        hp.n_head_arr[il]    /= nr;
        hp.n_head_kv_arr[il] /= nr;
    }
    hp.ssm_n_group /= nr;
    hp.ssm_dt_rank /= nr;
    hp.ssm_d_inner /= nr;   // derived at load time from v_heads * state_size
    if (hp.n_ff_shexp) {
        hp.n_ff_shexp /= nr;
    }
    return true;
}

} // namespace

struct tp_output_source {
    std::string path;
    size_t      offs      = 0;
    int64_t     full_rows = 0;
    int         type      = 0;
    size_t      row_bytes = 0;
};

static std::mutex g_tp_out_src_mu;
static std::unordered_map<const ggml_tensor *, tp_output_source> g_tp_out_src;

static void tp_record_output_source(const ggml_tensor * t, const std::string & path, size_t offs,
                                    int64_t full_rows, int type, size_t row_bytes) {
    std::lock_guard<std::mutex> lk(g_tp_out_src_mu);
    g_tp_out_src[t] = { path, offs, full_rows, type, row_bytes };
}

bool llama_tp_get_output_source(const ggml_tensor * output, std::string & path, size_t & offs,
                                int64_t & full_rows, int & type, size_t & row_bytes) {
    std::lock_guard<std::mutex> lk(g_tp_out_src_mu);
    auto it = g_tp_out_src.find(output);
    if (it == g_tp_out_src.end()) {
        return false;
    }
    path      = it->second.path;
    offs      = it->second.offs;
    full_rows = it->second.full_rows;
    type      = it->second.type;
    row_bytes = it->second.row_bytes;
    return true;
}

void llama_tp_erase_output_source(const ggml_tensor * output) {
    if (!output) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_tp_out_src_mu);
    g_tp_out_src.erase(output);
}

bool llama_tp_pre_alloc(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, bool & did_pre_slice, std::string & err) {
    did_pre_slice = false;
    if (model.arch != LLM_ARCH_MUSE_GLIMMER) {
        return true;
    }
    if (getenv("LLAMA_TP_NO_SLICE")) {
        g_tp_nranks = nranks;
        return true;
    }
    if (nranks <= 1 || rank < 0 || rank >= nranks) {
        err = "tp: invalid rank";
        return false;
    }
    g_tp_nranks = nranks;

    llama_hparams & hp = model.hparams;
    const auto & tmap = llama_internal_get_tensor_map((const llama_model *) &model);

    // Validate hparams divisibility upfront before mutating any tensor dimensions.
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (hp.n_head(il) % nranks || hp.n_head_kv(il) % nranks || hp.n_ff(il) % nranks) {
            err = "muse-glimmer tp: layer " + std::to_string(il) + " dimensions do not divide evenly by " + std::to_string(nranks);
            return false;
        }
    }

    ggml_tensor * t_out  = nullptr;
    ggml_tensor * t_embd = nullptr;
    for (const auto & kv : tmap) {
        if (kv.first == "output.weight") {
            t_out = kv.second;
        } else if (kv.first == "token_embd.weight") {
            t_embd = kv.second;
        }
    }

    // Vocab-split output.weight before buffer allocation
    if (llama_tp_vocab_split_on() && t_out && t_out != t_embd && t_out->ne[1] >= 1024 && (t_out->ne[1] % nranks == 0)) {
        const auto wit_out = ml.weights_map.find("output.weight");
        if (wit_out != ml.weights_map.end()) {
            const int64_t full_v = t_out->ne[1];
            const int64_t half_v = full_v / nranks;
            const size_t  rb_out = (size_t) row_bytes_of(t_out);
            const int     ty_out = (int) t_out->type;
            if (rank == 0 && !ml.no_alloc &&
                    wit_out->second.idx < ml.file_paths.size() && !ml.file_paths[wit_out->second.idx].empty()) {
                tp_record_output_source(t_out, ml.file_paths[wit_out->second.idx],
                        wit_out->second.offs, full_v, ty_out, rb_out);
            }
            t_out->ne[1] = half_v;
            fix_nb(t_out);
            if (!ml.no_alloc) {
                fprintf(stderr, "tp: rank %d pre-sliced output.weight rows [%lld, %lld) (%lld/%lld)\n",
                        rank, (long long)(rank * half_v), (long long)((rank + 1) * half_v),
                        (long long) half_v, (long long) full_v);
            }
        }
    }

    for (auto & [name, t] : tmap) {
        if (!t || name == "output.weight") {
            continue;
        }
        int il = -1;
        if (sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0 || (uint32_t) il >= hp.n_layer()) {
            continue;
        }
        if (ml.weights_map.find(name) == ml.weights_map.end()) {
            continue;
        }
        Mode mode = NONE;
        int64_t full_axis = 0;
        std::vector<Range> ranges = ranges_for_muse_glimmer(name, il, hp, rank, nranks, mode, full_axis);
        if (mode == NONE || ranges.size() != 1) {
            continue;
        }
        const int64_t axis = (mode == ROWS) ? t->ne[1] : t->ne[0];
        if (axis != full_axis) {
            err = "tp: " + name + " axis " + std::to_string(axis) + " != expected " + std::to_string(full_axis);
            return false;
        }
        if (mode == ROWS) {
            t->ne[1] = ranges[0].count;
            fix_nb(t);
        } else {
            const int64_t blk = ggml_blck_size(t->type);
            if ((ranges[0].begin % blk) != 0 || (ranges[0].count % blk) != 0) {
                err = "tp: " + name + " column slice [" + std::to_string(ranges[0].begin) + ", +" +
                      std::to_string(ranges[0].count) + ") is not aligned to quant block size " + std::to_string(blk);
                return false;
            }
            t->ne[0] = ranges[0].count;
            fix_nb(t);
        }
    }

    if (ml.no_alloc) {
        if (!localize_muse_glimmer(hp, nranks, err)) {
            return false;
        }
    }

    did_pre_slice = true;
    return true;
}

bool llama_tp_load_sliced_data(llama_model_base & model, llama_model_loader & ml,
                               const std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer *>>> & ctx_bufs,
                               int rank, int nranks,
                               bool (*progress_callback)(float progress, void * user_data),
                               void * progress_callback_user_data,
                               std::string & err) {
    if (model.arch != LLM_ARCH_MUSE_GLIMMER) {
        err = "tp: llama_tp_load_sliced_data only supports muse-glimmer";
        return false;
    }
    llama_hparams & hp = model.hparams;

    // Count total bytes to load for progress reporting
    size_t total_bytes = 0;
    for (const auto & [ctx, _] : ctx_bufs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            total_bytes += ggml_nbytes(t);
        }
    }

    const size_t kChunkBytes = 16u * 1024u * 1024u;
    std::vector<uint8_t> read_buf;
    std::vector<uint8_t> pack_buf;
    size_t loaded_bytes = 0;

    for (const auto & [ctx, _] : ctx_bufs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            const std::string name = ggml_get_name(t);
            const auto wit = ml.weights_map.find(name);
            if (wit == ml.weights_map.end()) {
                continue;
            }
            const auto & w = wit->second;
            auto & file = ml.files[w.idx];

            Mode mode = NONE;
            int64_t full_axis = 0;
            std::vector<Range> ranges;

            if (name == "output.weight" && llama_tp_vocab_split_on()) {
                const int64_t full_v = (int64_t) w.tensor->ne[1];
                if (t->ne[1] * nranks == full_v) {
                    const int64_t half_v = full_v / nranks;
                    mode = ROWS;
                    full_axis = full_v;
                    ranges = { { rank * half_v, half_v } };
                }
            } else {
                int il = -1;
                if (sscanf(name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && (uint32_t) il < hp.n_layer()) {
                    ranges = ranges_for_muse_glimmer(name, il, hp, rank, nranks, mode, full_axis);
                }
            }

            if (mode == NONE) {
                const size_t nb = ggml_nbytes(t);
                if (read_buf.size() < nb) {
                    read_buf.resize(nb);
                }
                file->seek(w.offs, SEEK_SET);
                file->read_raw_unsafe(read_buf.data(), nb);
                ggml_backend_tensor_set(t, read_buf.data(), 0, nb);
                loaded_bytes += nb;
            } else if (mode == ROWS) {
                const int64_t rb = row_bytes_of(t);
                const size_t dst_bytes = (size_t) ranges[0].count * (size_t) rb;
                const size_t src_off   = w.offs + (size_t) ranges[0].begin * (size_t) rb;
                const int64_t chunk_rows = std::max<int64_t>(1, (int64_t) (kChunkBytes / std::max<size_t>(1, (size_t) rb)));
                for (int64_t r0 = 0; r0 < ranges[0].count; r0 += chunk_rows) {
                    const int64_t nr_cur = std::min<int64_t>(chunk_rows, ranges[0].count - r0);
                    const size_t  cb     = (size_t) nr_cur * (size_t) rb;
                    if (read_buf.size() < cb) {
                        read_buf.resize(cb);
                    }
                    file->seek(src_off + (size_t) r0 * (size_t) rb, SEEK_SET);
                    file->read_raw_unsafe(read_buf.data(), cb);
                    ggml_backend_tensor_set(t, read_buf.data(), (size_t) r0 * (size_t) rb, cb);
                }
                loaded_bytes += dst_bytes;
            } else {
                // COLS slice: stream row chunks from disk, extract [begin, begin+count) per row
                const int64_t blk     = ggml_blck_size(t->type);
                const int64_t ts      = ggml_type_size(t->type);
                const int64_t ne1     = t->ne[1];
                const size_t  rb_full = (size_t) (full_axis / blk) * (size_t) ts;
                const size_t  rb_dst  = (size_t) (ranges[0].count / blk) * (size_t) ts;
                const size_t  col_off = (size_t) (ranges[0].begin / blk) * (size_t) ts;
                const int64_t chunk_rows = std::max<int64_t>(1, (int64_t) (kChunkBytes / std::max<size_t>(1, rb_full)));
                for (int64_t r0 = 0; r0 < ne1; r0 += chunk_rows) {
                    const int64_t nr_cur = std::min<int64_t>(chunk_rows, ne1 - r0);
                    const size_t  in_b   = (size_t) nr_cur * rb_full;
                    const size_t  out_b  = (size_t) nr_cur * rb_dst;
                    if (read_buf.size() < in_b) {
                        read_buf.resize(in_b);
                    }
                    if (pack_buf.size() < out_b) {
                        pack_buf.resize(out_b);
                    }
                    file->seek(w.offs + (size_t) r0 * rb_full, SEEK_SET);
                    file->read_raw_unsafe(read_buf.data(), in_b);
                    for (int64_t i = 0; i < nr_cur; ++i) {
                        memcpy(pack_buf.data() + (size_t) i * rb_dst,
                               read_buf.data() + (size_t) i * rb_full + col_off,
                               rb_dst);
                    }
                    ggml_backend_tensor_set(t, pack_buf.data(), (size_t) r0 * rb_dst, out_b);
                }
                loaded_bytes += (size_t) ne1 * rb_dst;
            }

            if (progress_callback && total_bytes > 0) {
                const float p = std::min(1.0f, (float) loaded_bytes / (float) total_bytes);
                if (!progress_callback(p, progress_callback_user_data)) {
                    err = "tp: load cancelled by progress callback";
                    return false;
                }
            }
        }
    }

    return localize_muse_glimmer(hp, nranks, err);
}

bool llama_tp_post_load(llama_model_base & model, llama_model_loader & ml,
                        int rank, int nranks, std::string & err) {
    // still exchange: NO_SLICE is a bisect (both ranks hold full weights, the sum should double)
    if (getenv("LLAMA_TP_NO_SLICE")) {
        g_tp_nranks = nranks;
        return true;
    }
    if (nranks <= 1 || rank < 0 || rank >= nranks) {
        err = "tp: invalid rank";
        return false;
    }
    g_tp_nranks = nranks;

    llama_hparams & hp = model.hparams;   // still FULL here

    const auto & tmap = llama_internal_get_tensor_map((const llama_model *) &model);

    // T4 shared host RAM: rank 0 publishes its host-backed routed-expert addresses; rank 1 points
    // straight at them so both GPUs DMA from one 48.6 GiB pinned host copy (0 extra RAM, 0 extra disk I/O).
    if (!ml.no_alloc) {
        std::lock_guard<std::mutex> lk(g_tp_share_mu);
        size_t n_shared = 0;
        for (auto & [name, t] : tmap) {
            if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) {
                continue;
            }
            const bool is_exp = (name.find("ffn_exps_packed") != std::string::npos) ||
                                (name.find("_exps.") != std::string::npos);
            if (!is_exp) {
                continue;
            }
            const size_t nb = ggml_nbytes(t);
            if (rank == 0) {
                g_tp_shared_experts[name] = { t->data, nb };
                n_shared++;
            } else {
                auto it = g_tp_shared_experts.find(name);
                if (it != g_tp_shared_experts.end() && it->second.bytes == nb && it->second.data) {
                    t->data = it->second.data;
                    n_shared++;
                }
            }
        }
        if (rank == 0) {
            g_tp_rank0_host_experts.store(n_shared > 0, std::memory_order_relaxed);
        }
        if (n_shared > 0) {
            fprintf(stderr, "tp: rank %d %s %zu host-backed expert tensors\n",
                    rank, rank == 0 ? "published" : "shared", n_shared);
        }
    }

    if (llama_tp_vocab_split_on()) {
        ggml_tensor * t_out  = nullptr;
        ggml_tensor * t_embd = nullptr;
        for (const auto & kv : tmap) {
            if (kv.first == "output.weight") {
                t_out = kv.second;
            } else if (kv.first == "token_embd.weight") {
                t_embd = kv.second;
            }
        }
        if (t_out != nullptr && t_out != t_embd && t_out->ne[1] >= 1024 && (t_out->ne[1] % nranks == 0)) {
            const auto wit_out = ml.weights_map.find("output.weight");
            if (wit_out != ml.weights_map.end()) {
                const int64_t full_v = t_out->ne[1];
                const int64_t half_v = full_v / nranks;
                const size_t  rb_out = (size_t) row_bytes_of(t_out);
                const int     ty_out = (int) t_out->type;
                std::vector<Range> ranges = { { rank * half_v, half_v } };
                ggml_backend_dev_t fallback_dev = model.devices.empty() ? nullptr : model.devices[0].dev;
                apply_rows("output.weight", t_out, wit_out->second, ml, ranges, fallback_dev, err);
                if (err.empty() && rank == 0 && !ml.no_alloc &&
                        wit_out->second.idx < ml.file_paths.size() && !ml.file_paths[wit_out->second.idx].empty()) {
                    tp_record_output_source(t_out, ml.file_paths[wit_out->second.idx],
                            wit_out->second.offs, full_v, ty_out, rb_out);
                }
                if (!err.empty()) {
                    return false;
                }
                fprintf(stderr, "tp: rank %d sliced output.weight rows [%lld, %lld) (%lld/%lld)\n",
                        rank, (long long)(rank * half_v), (long long)((rank + 1) * half_v),
                        (long long) half_v, (long long)(half_v * nranks));
            }
        }
    }

    for (auto & [name, t] : tmap) {
        int il = -1;
        if (sscanf(name.c_str(), "blk.%d.", &il) != 1) {
            continue;
        }
        if (t == nullptr) {
            continue;
        }
        const auto wit = ml.weights_map.find(name);
        if (wit == ml.weights_map.end()) {
            continue;
        }
        const auto & w = wit->second;
        Mode mode = NONE;
        int64_t full_axis = 0;
        std::vector<Range> ranges;
        if (model.arch == LLM_ARCH_NEMOCHONK) {
            if (il < 0 || (uint32_t) il >= hp.n_layer_all) {
                continue;
            }
            if ((uint32_t) il >= hp.n_layer() && !llama_tp_draft_on()) {
                continue;
            }
            ranges = ranges_for_nemochonk(name, il, hp, rank, nranks, mode, full_axis);
        } else if (model.arch == LLM_ARCH_NEMOTRON_H_MOE) {
            if (il < 0 || (uint32_t) il >= hp.n_layer()) {
                continue;
            }
            ranges = ranges_for_nemotron_h_moe(name, il, hp, rank, nranks, mode, full_axis);
        } else {
            Geometry g;
            g.rank = rank; g.nr = nranks;
            g.K  = hp.ssm_n_group;
            g.V  = hp.ssm_dt_rank;
            g.S  = hp.ssm_d_state;
            g.H  = hp.n_head(il);
            g.HK = hp.n_head_kv(il);
            g.HD = hp.n_embd_head_k(il);
            g.FF = hp.n_ff_shexp ? hp.n_ff_shexp : hp.n_ff(il);
            if (g.K == 0 || g.V == 0 || g.S == 0) {
                continue;
            }
            ranges = ranges_for(name, g, mode, full_axis);
        }
        if (mode == NONE) {
            if (getenv("LLAMA_TP_TRACE") && name.find("blk.3.") == 0) {
                fprintf(stderr, "TPSKIP %s\n", name.c_str()); fflush(stderr);
            }
            continue;
        }
        if (getenv("LLAMA_TP_TRACE") && name.find("blk.3.") == 0) {
            fprintf(stderr, "TPSLICE %s mode=%d axis_full=%ld\n", name.c_str(), (int) mode, (long) full_axis); fflush(stderr);
        }

        const int64_t axis = (mode == ROWS) ? t->ne[1] : t->ne[0];
        if (axis != full_axis) {
            err = "tp: " + name + " axis " + std::to_string(axis) + " != expected " + std::to_string(full_axis);
            return false;
        }

        ggml_backend_dev_t fallback_dev = model.devices.empty() ? nullptr : model.devices[0].dev;
        if (mode == ROWS) {
            apply_rows(name, t, w, ml, ranges, fallback_dev, err);
        } else {
            apply_cols(name, t, w, ml, ranges, fallback_dev, err);
        }
        if (!err.empty()) {
            return false;
        }
    }

    if (model.arch == LLM_ARCH_NEMOCHONK) {
        return localize_nemochonk(hp, nranks, err);
    }
    if (model.arch == LLM_ARCH_NEMOTRON_H_MOE) {
        return localize_nemotron_h_moe(hp, nranks, err);
    }
    return localize(hp, nranks, err);
}

// ---- T3: exchange (the memory belongs to the CUDA/HIP backend, ggml_backend_cuda_tp_*) ----
static int tp_nmax() {
    static const int v = [] {
        const char * e = getenv("GGML_TP_NMAX");
        int n = e ? atoi(e) : 4096;
        return n < 256 ? 256 : (n > 16384 ? 16384 : n);
    }();
    return v;
}

ggml_tensor * llama_tp_wrap(struct ggml_context * ctx, struct ggml_tensor * cur, int64_t n_tokens) {
    GGML_UNUSED(n_tokens);
    if (g_tp_rank < 0 || g_tp_nranks != 2) {
        return cur;
    }
    // LLAMA_TP_NO_SUM=1 (bisect only): each rank keeps its own partial
    static const bool no_sum = getenv("LLAMA_TP_NO_SUM") && atoi(getenv("LLAMA_TP_NO_SUM")) != 0;
    if (no_sum) {
        return cur;
    }
    if (!ggml_backend_cuda_tp_init(cur->ne[0], (int64_t) tp_nmax())) {
        GGML_ABORT("tp: the exchange memory could not be allocated (or n_embd/n_max exceeded the initial slab)");
    }
    if (!ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx, cur);
    }
    // LLAMA_TP_TRACE=1: one line per exchange op built - the two ranks must build the same sequence of row counts
    static const bool trace = getenv("LLAMA_TP_TRACE") && atoi(getenv("LLAMA_TP_TRACE")) != 0;
    if (trace) {
        fprintf(stderr, "tp trace: rank %d builds an exchange of %lld rows (%s)\n", g_tp_rank, (long long) ggml_nrows(cur),
                cur->name);
    }
    return ggml_tp_add_peer(ctx, cur, g_tp_rank);
}

extern "C" void llama_tp_check(void) {
    char msg[256];
    if (!ggml_backend_cuda_tp_check(msg, sizeof(msg))) {
        GGML_ABORT("%s", msg);
    }
}

static std::string g_tp_model_path;
extern "C" void llama_tp_set_model_path(const char * path) { g_tp_model_path = path ? path : ""; }

extern "C" unsigned llama_tp_seq(int rank) { return ggml_backend_cuda_tp_seq(rank, 0); }
extern "C" const char * llama_tp_model_path(void) {
    if (g_tp_model_path.empty()) {
        const char * env = getenv("LLAMA_TP_MODEL");
        if (env) {
            g_tp_model_path = env;
        }
    }
    return g_tp_model_path.c_str();
}

static const llama_model_tensor_buft_override * g_tp_overrides = nullptr;
extern "C" void llama_tp_set_buft_overrides(const llama_model_tensor_buft_override * o) { g_tp_overrides = o; }
static ggml_backend_buffer_type_t g_tp_cpu_buft = nullptr;
static llama_model_tensor_buft_override g_tp_def_overrides[] = {
    { "blk\\.[0-9]+\\.ffn_exps_packed",            nullptr },
    { "blk\\.[0-9]+\\.ffn_gate_exps\\.weight",     nullptr },
    { "blk\\.[0-9]+\\.ffn_up_exps\\.weight",       nullptr },
    { "blk\\.[0-9]+\\.ffn_gate_up_exps\\.weight",  nullptr },
    { "blk\\.[0-9]+\\.ffn_down_exps\\.weight",     nullptr },
    { "output\\.weight",                           nullptr },
    { nullptr, nullptr },
};
static std::vector<llama_model_tensor_buft_override> g_tp_merged_overrides;
extern "C" const llama_model_tensor_buft_override * llama_tp_buft_overrides(void) {
    if (!g_tp_cpu_buft) {
        g_tp_cpu_buft = ggml_backend_cpu_buffer_type();
    }
    const bool vsplit = llama_tp_vocab_split_on();
    if (g_tp_overrides) {
        g_tp_merged_overrides.clear();
        bool has_output = false;
        bool has_exps   = false;
        for (const auto * p = g_tp_overrides; p && p->pattern; ++p) {
            if (vsplit && strstr(p->pattern, "output") != nullptr) {
                continue;
            }
            g_tp_merged_overrides.push_back(*p);
            if (strstr(p->pattern, "output") != nullptr) {
                has_output = true;
            }
            if (strstr(p->pattern, "_exps") != nullptr && p->buft == g_tp_cpu_buft) {
                has_exps = true;
            }
        }
        // rank 1 points its routed experts at rank 0's host copies (post_load): they must be host tensors here too, also
        // when rank 0's list has no expert pattern (fit left none, e.g. while the last engine's VRAM was still being
        // released: rank 1 then tried to put all 53 GB of experts on its GPU and the load failed)
        if (!has_exps) {
            for (const auto & o : g_tp_def_overrides) {
                if (o.pattern && strstr(o.pattern, "_exps") != nullptr) {
                    g_tp_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
                }
            }
        }
        if (!has_output && !vsplit) {
            g_tp_merged_overrides.push_back({ "output\\.weight", g_tp_cpu_buft });
        }
        g_tp_merged_overrides.push_back({ nullptr, nullptr });
        return g_tp_merged_overrides.data();
    }
    if (getenv("LLAMA_TP")) {
        g_tp_merged_overrides.clear();
        for (const auto & o : g_tp_def_overrides) {
            if (o.pattern) {
                if (vsplit && strstr(o.pattern, "output") != nullptr) {
                    continue;
                }
                g_tp_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
            }
        }
        g_tp_merged_overrides.push_back({ nullptr, nullptr });
        return g_tp_merged_overrides.data();
    }
    return nullptr;
}

extern "C" bool llama_tp_draft_on(void) {
    static const bool on = getenv("LLAMA_TP") && atoi(getenv("LLAMA_TP")) != 0 &&
                           getenv("LLAMA_TP_DRAFT") && atoi(getenv("LLAMA_TP_DRAFT")) != 0;
    return on;
}

static std::string g_tp_draft_model_path;
extern "C" void llama_tp_set_draft_model_path(const char * path) { g_tp_draft_model_path = path ? path : ""; }
extern "C" const char * llama_tp_draft_model_path(void) { return g_tp_draft_model_path.c_str(); }

static const llama_model_tensor_buft_override * g_tp_draft_overrides = nullptr;
static std::vector<llama_model_tensor_buft_override> g_tp_draft_merged_overrides;
extern "C" void llama_tp_set_draft_buft_overrides(const llama_model_tensor_buft_override * o) { g_tp_draft_overrides = o; }
extern "C" const llama_model_tensor_buft_override * llama_tp_draft_buft_overrides(void) {
    if (!g_tp_cpu_buft) {
        g_tp_cpu_buft = ggml_backend_cpu_buffer_type();
    }
    const bool vsplit = llama_tp_vocab_split_on();
    g_tp_draft_merged_overrides.clear();
    bool has_output = false;
    bool has_exps   = false;
    for (const auto * p = g_tp_draft_overrides; p && p->pattern; ++p) {
        if (vsplit && strstr(p->pattern, "output") != nullptr) {
            continue;
        }
        g_tp_draft_merged_overrides.push_back(*p);
        if (strstr(p->pattern, "output") != nullptr) {
            has_output = true;
        }
        if (strstr(p->pattern, "_exps") != nullptr && p->buft == g_tp_cpu_buft) {
            has_exps = true;
        }
    }
    if (!has_exps) {
        for (const auto & o : g_tp_def_overrides) {
            if (o.pattern && strstr(o.pattern, "_exps") != nullptr) {
                g_tp_draft_merged_overrides.push_back({ o.pattern, g_tp_cpu_buft });
            }
        }
    }
    if (!has_output && !vsplit) {
        g_tp_draft_merged_overrides.push_back({ "output\\.weight", g_tp_cpu_buft });
    }
    g_tp_draft_merged_overrides.push_back({ nullptr, nullptr });
    return g_tp_draft_merged_overrides.data();
}

extern "C" void llama_tp_slots_reset(void) {
    ggml_backend_cuda_tp_reset();
}

#if !defined(GGML_USE_CUDA) && !defined(GGML_USE_HIP)
extern "C" {
bool ggml_backend_is_cuda(ggml_backend_t) { return false; }
bool ggml_backend_cuda_tp_init(int64_t, int64_t) { return false; }
void ggml_backend_cuda_tp_reset(void) {}
bool ggml_backend_cuda_tp_check(char *, size_t) { return true; }
uint32_t ggml_backend_cuda_tp_seq(int, int) { return 0; }
void ggml_backend_cuda_h2d_batch_begin(void) {}
void ggml_backend_cuda_h2d_batch_end(void) {}
bool ggml_backend_cuda_vtopk_reserve(ggml_backend_t, int64_t) { return false; }
const ggml_cuda_vtopk_row * ggml_backend_cuda_vtopk_async(ggml_backend_t, const struct ggml_tensor *, int32_t, int32_t) { return nullptr; }
bool ggml_backend_cuda_vtopk_fetch(ggml_backend_t, int32_t, int64_t, float *, int64_t) { return false; }
const ggml_cuda_gumbel_row * ggml_backend_cuda_gumbel_sample_async(
        ggml_backend_t, const struct ggml_tensor *, int32_t, int32_t, float, float, uint64_t, int64_t) { return nullptr; }
}
#endif
