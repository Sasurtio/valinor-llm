// dspine2.cu - Self-contained GGUF loader and native RDNA3/CUDA execution engine
// for Qwen4-35B-A3B DSpine2-b8 (5-layer QSA + CLSM GDN + QSP-Bridge + CausalTailCorrector).

#include "dspine2.cuh"
#include "dspine2-kernels.cuh"
#include "top-k.cuh"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Minimal zero-dependency GGUF v3 reader (handles F32, F16, BF16, Q8_0, I8, I32)
// ---------------------------------------------------------------------------

struct gguf_kv {
    uint32_t type = 0;
    uint32_t elem_type = 0;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b = false;
    std::string str;
    std::vector<int64_t> iarr;
    std::vector<std::string> sarr;
};

struct gguf_tinfo {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t ggml_type = 0;
    uint64_t offset = 0;
    size_t   bytes = 0;
};

static bool read_u32(FILE * f, uint32_t & v) { return fread(&v, 4, 1, f) == 1; }
static bool read_u64(FILE * f, uint64_t & v) { return fread(&v, 8, 1, f) == 1; }
static bool read_str(FILE * f, std::string & s) {
    uint64_t n = 0;
    if (!read_u64(f, n) || n > (1u << 24)) return false;
    s.resize((size_t) n);
    return n == 0 || fread(&s[0], 1, (size_t) n, f) == (size_t) n;
}

static bool skip_or_read_val(FILE * f, uint32_t t, gguf_kv * out) {
    uint8_t buf[8];
    switch (t) {
        case 0: case 1: // u8 / i8
            if (fread(buf, 1, 1, f) != 1) return false;
            if (out) { out->i64 = (t == 1) ? (int8_t) buf[0] : (int64_t) buf[0]; out->u64 = buf[0]; }
            return true;
        case 2: case 3: // u16 / i16
            if (fread(buf, 2, 1, f) != 1) return false;
            if (out) { uint16_t u; memcpy(&u, buf, 2); out->u64 = u; out->i64 = (t == 3) ? (int16_t) u : (int64_t) u; }
            return true;
        case 4: case 5: // u32 / i32
            if (fread(buf, 4, 1, f) != 1) return false;
            if (out) { uint32_t u; memcpy(&u, buf, 4); out->u64 = u; out->i64 = (t == 5) ? (int32_t) u : (int64_t) u; }
            return true;
        case 6: // f32
            if (fread(buf, 4, 1, f) != 1) return false;
            if (out) { float v; memcpy(&v, buf, 4); out->f64 = v; }
            return true;
        case 7: // bool
            if (fread(buf, 1, 1, f) != 1) return false;
            if (out) { out->b = buf[0] != 0; out->i64 = out->b ? 1 : 0; }
            return true;
        case 8: { // string
            std::string s;
            if (!read_str(f, s)) return false;
            if (out) out->str = std::move(s);
            return true;
        }
        case 9: { // array
            uint32_t et = 0; uint64_t n = 0;
            if (!read_u32(f, et) || !read_u64(f, n)) return false;
            if (out) out->elem_type = et;
            for (uint64_t i = 0; i < n; ++i) {
                gguf_kv elem;
                if (!skip_or_read_val(f, et, out ? &elem : nullptr)) return false;
                if (out) {
                    if (et == 8) out->sarr.push_back(std::move(elem.str));
                    else if (et <= 5 || et == 7 || et == 10 || et == 11) out->iarr.push_back(elem.i64);
                }
            }
            return true;
        }
        case 10: case 11: // u64 / i64
            if (fread(buf, 8, 1, f) != 1) return false;
            if (out) { uint64_t u; memcpy(&u, buf, 8); out->u64 = u; out->i64 = (int64_t) u; }
            return true;
        case 12: // f64
            if (fread(buf, 8, 1, f) != 1) return false;
            if (out) { double v; memcpy(&v, buf, 8); out->f64 = v; }
            return true;
        default:
            return false;
    }
}

static int32_t ds2_fmt_from_ggml(int32_t t) {
    switch (t) {
        case GGML_TYPE_F32:  return GGML_CUDA_DS2_F32;
        case GGML_TYPE_F16:  return GGML_CUDA_DS2_F16;
        case GGML_TYPE_BF16: return GGML_CUDA_DS2_BF16;
        case GGML_TYPE_Q8_0: return GGML_CUDA_DS2_Q8_0;
        case GGML_TYPE_Q4_0: return GGML_CUDA_DS2_Q4_0;
        default: return -1;
    }
}

static float ds2_bf16_host_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t) u << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t ds2_f32_to_bf16_host(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return (uint16_t) ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

static void ds2_dequant_row_host(const void * src, int32_t fmt, int64_t n, float * dst) {
    if (fmt == GGML_CUDA_DS2_F32) {
        memcpy(dst, src, (size_t) n * sizeof(float));
    } else if (fmt == GGML_CUDA_DS2_BF16) {
        const uint16_t * p = static_cast<const uint16_t *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = ds2_bf16_host_to_f32(p[i]);
    } else if (fmt == GGML_CUDA_DS2_F16) {
        const ggml_fp16_t * p = static_cast<const ggml_fp16_t *>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(p[i]);
    } else if (fmt == GGML_CUDA_DS2_Q8_0) {
        const block_q8_0 * b = static_cast<const block_q8_0 *>(src);
        const int64_t nb = n / 32;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = ggml_fp16_to_fp32(b[i].d);
            for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * (float) b[i].qs[j];
        }
    } else if (fmt == GGML_CUDA_DS2_Q4_0) {
        const block_q4_0 * b = static_cast<const block_q4_0 *>(src);
        const int64_t nb = n / 32;
        for (int64_t i = 0; i < nb; ++i) {
            const float d = ggml_fp16_to_fp32(b[i].d);
            for (int j = 0; j < 16; ++j) {
                dst[i * 32 + j]      = d * (float) ((int) (b[i].qs[j] & 0x0F) - 8);
                dst[i * 32 + j + 16] = d * (float) ((int) (b[i].qs[j] >> 4)   - 8);
            }
        }
    }
}

static bool set_err(char * err, size_t err_len, const std::string & msg) {
    if (err && err_len > 0) {
        snprintf(err, err_len, "%s", msg.c_str());
    }
    return false;
}

static bool ds2_alloc_copy(void ** dst, const void * src, size_t bytes) {
    if (cudaMalloc(dst, std::max<size_t>(bytes, 16)) != cudaSuccess) return false;
    if (bytes > 0 && cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(*dst);
        *dst = nullptr;
        return false;
    }
    return true;
}

static bool ds2_alloc_f32(float ** dst, size_t elems) {
    return cudaMalloc(reinterpret_cast<void **>(dst), std::max<size_t>(elems, 16) * sizeof(float)) == cudaSuccess;
}

} // namespace

struct ggml_cuda_dspine2 {
    int device = 0;
    cudaStream_t stream = nullptr;

    // Config
    int H = 2048;
    int V = 248320;
    int n_layers = 5;
    int dense_ff = 6144;
    int B = 7;              // num_proposals
    int group_size = 16;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
    int mask_token_id = 248077;
    int target_layers[5] = { 19, 23, 27, 31, 35 };
    int qsa_layers[5]    = { 23, 27, 31, 35, 39 };
    int qsa_nh = 16, qsa_kvh = 2, qsa_hd = 256, qsa_rot = 64;
    int gdn_layer_map[5] = { -1, -1, 34, 34, 38 };
    int gdn_mode[5]      = { 0, 0, 1, 2, 2 }; // 0=none, 1=readonly, 2=inblock_wy
    int gdn_lids[2]      = { 34, 38 };
    int gdn_hk = 16, gdn_hv = 32, gdn_hd = 128;
    int qsp_core_k = 8192, qsp_num_clusters = 1024, qsp_cluster_cap = 256, qsp_top_clusters = 2;
    int qsp_rank = 384, qsp_spine_dim = 512, qsp_nh = 8;
    int tail_ff = 2048, tail_nh = 16;
    int k_cand = 64;
    int k_cand_cap = 1024;
    int clsm_rank = 128;
    int slot_init_rank = 512;

    // Host scalars from QSP
    std::vector<float> h_raw_inv_temp, h_write_scales, h_steer_scales, h_read_res_scales;

    // Owned GPU weights
    std::vector<void *> owned_ptrs;
    ds2_weight aux_norms[5], aux_down, aux_up;
    ds2_weight mtp_enorm, mtp_hnorm, mtp_eh_proj, mtp_gate;
    ds2_weight si_enorm, si_hnorm, si_down, si_up, si_slot_embed;
    ds2_weight context_proj, context_norm, layer_fusion_weights, output_norm;

    ds2_layer_ptrs L[5];
    ds2_hop_ptrs   Hops[4];

    int32_t * d_qsp_core_ids = nullptr;
    int32_t * d_qsp_cluster_tok_ids = nullptr;
    int8_t  * d_qsp_cluster_is_novel = nullptr;
    ds2_weight qsp_pfx_q, qsp_pfx_k, qsp_pfx_v, qsp_adj_v, qsp_gate_q, qsp_gate_e;
    ds2_weight qsp_gate_biases, qsp_rec_gate_biases;
    ds2_weight qsp_innov_norm, qsp_spine_norm, qsp_innov_down, qsp_innov_up;

    ds2_weight tail_h_norm, tail_embed_norm, tail_lm_norm;
    ds2_weight tail_gate, tail_up, tail_down;
    ds2_weight tail_pfx_norm, tail_pfx_q, tail_pfx_k, tail_pfx_v, tail_pfx_o;

    // Target embed_w / lm_head_w (borrowed or owned GPU copies) + pre-gathered QSP core tables
    void *   embed_ptr = nullptr;
    int32_t  embed_fmt = GGML_CUDA_DS2_F32;
    size_t   embed_row_bytes = 0;
    void *   lm_head_ptr = nullptr;
    int32_t  lm_head_fmt = GGML_CUDA_DS2_F32;
    size_t   lm_head_row_bytes = 0;
    void *   lm_head_p1_ptr = nullptr; // either aliases lm_head_ptr or points to Q4_0 repack
    int32_t  lm_head_p1_fmt = GGML_CUDA_DS2_F32;
    size_t   lm_head_p1_row_bytes = 0;
    ds2_weight lm_core_w;      // [core_k, H] (for h_q @ lm_core_w^T)
    ds2_weight emb_core_w_T;   // [H, core_k] BF16/F32 (for p_core @ emb_core_w)
    ds2_q8_1_blk * d_x_q8 = nullptr; // activation scratch for dp4a Q8_0/Q4_0 linear

    // Pre-allocated scratch buffers (zero alloc per draft step)
    float * d_raw_ea = nullptr;
    float * d_aux_cat = nullptr, * d_aux_lat = nullptr, * d_h_fused = nullptr;
    float * d_ea_n = nullptr, * d_hf_n = nullptr, * d_cat2 = nullptr, * d_mtp_delta = nullptr;
    float * d_si_lat = nullptr, * d_tail_delta = nullptr;
    float * d_taps6 = nullptr, * d_base_ctx = nullptr, * d_ctx5_n = nullptr, * d_all_ctx_deltas = nullptr;
    float * d_h = nullptr, * d_hn = nullptr, * d_h_entry_dbg = nullptr, * d_hn_entry_dbg = nullptr;
    float * d_dyn_c = nullptr, * d_hn_conv = nullptr, * d_h_q_in = nullptr, * d_h_kv_in = nullptr;
    float * d_q_raw = nullptr, * d_k_pre = nullptr, * d_v_blk = nullptr;
    float * d_q_fin = nullptr, * d_q_gate_sig = nullptr, * d_k_blk = nullptr;
    float * d_ao_heads = nullptr, * d_ao = nullptr, * d_qsa_stats = nullptr, * d_o_ad = nullptr;
    float * d_gdn_bnd_cache[5] = {};
    float * d_gdn_q = nullptr, * d_gdn_kv = nullptr, * d_gdn_z = nullptr, * d_gdn_a = nullptr, * d_gdn_b = nullptr;
    float * d_gdn_q_hv = nullptr, * d_gdn_k_hv = nullptr, * d_gdn_v_hv = nullptr;
    float * d_gdn_o = nullptr, * d_gdn_og = nullptr, * d_go = nullptr;
    float * d_clsm_h = nullptr, * d_clsm_s = nullptr, * d_clsm_lat = nullptr, * d_clsm_dyn = nullptr;
    float * d_res_mlp = nullptr, * d_mg = nullptr, * d_mu = nullptr, * d_mo = nullptr;
    float * d_hq_n = nullptr, * d_rg = nullptr, * d_rd = nullptr, * d_hq = nullptr;
    float * d_l_core = nullptr, * d_c_logits = nullptr, * d_l_dyn = nullptr, * d_p_core = nullptr, * d_p_dyn = nullptr;
    int32_t * d_dyn_ids = nullptr;
    int8_t  * d_dyn_nov = nullptr;
    float * d_e_pred = nullptr, * d_e_in_7 = nullptr, * d_en_7 = nullptr, * d_hn_7 = nullptr;
    float * d_qp = nullptr, * d_kp = nullptr, * d_vp = nullptr, * d_adjp = nullptr;
    float * d_gqp = nullptr, * d_gep = nullptr, * d_cxp = nullptr, * d_elat = nullptr;
    float * d_u_spine = nullptr, * d_u_next = nullptr, * d_u_mod = nullptr, * d_wproj = nullptr;
    float * d_steer_in = nullptr, * d_q_steer = nullptr;
    float * d_p1_logits = nullptr, * d_topk_tmp_v = nullptr;
    int32_t * d_topk_tmp_i = nullptr, * d_cand_ids = nullptr;
    char  * d_topk_scratch = nullptr;
    float * d_qsa_split_buf = nullptr;
    static constexpr int DS2_QSA_SPLITS = 4;
    float * d_tail_e = nullptr, * d_tail_w = nullptr, * d_tail_in_cat = nullptr, * d_tail_in_lat = nullptr, * d_tail_h_base = nullptr;
    float * d_tail_hn = nullptr, * d_tail_en = nullptr, * d_tail_wn = nullptr, * d_tail_cat3 = nullptr;
    float * d_tail_g = nullptr, * d_tail_u = nullptr, * d_tail_m = nullptr, * d_tail_mn = nullptr;
    float * d_tail_q = nullptr, * d_tail_k = nullptr, * d_tail_v = nullptr, * d_tail_kc = nullptr, * d_tail_vc = nullptr;
    float * d_tail_ao = nullptr, * d_tail_hfin = nullptr, * d_tail_cand_logits = nullptr;
    int32_t * d_cur_tok = nullptr, * d_out_toks = nullptr, * d_anc_tok_buf = nullptr;
    float * d_out_probs = nullptr;

    // Debug snapshots (copied only when GGML_CUDA_DSPINE2_DEBUG=1)
    bool debug_on = false;
    bool dp4a_on  = true;

    // Persistent GPU state & QSA decode sink buffers (used by speculative.cpp)
    static constexpr int DS2_MAX_VER = 8;
    static constexpr int DS2_K_SEL   = 2304;
    float *   d_state_h_prev = nullptr;
    float *   d_state_aux_prev = nullptr;
    float *   d_state_bnd[2] = {};
    uint8_t * d_state_bnd_valid = nullptr;
    int32_t * d_state_qsa_slots[5] = {};
    int32_t * d_state_qsa_cnts[5]  = {};
    int32_t * d_sink_slots[5]      = {};
    int32_t * d_sink_cnts[5]       = {};
    int32_t * d_sink_step_tags[5]  = {};

    // P2P state & host-pinned peer staging buffers (allocated lazily if P2P disabled/unavailable)
    int       peer_checked_dev = -1;
    bool      peer_p2p_ok      = false;
    cudaStream_t peer_stream   = nullptr;
    void *    d_peer_gdn_stage[2]  = {};
    size_t    peer_gdn_stage_bytes = 0;
    void *    h_peer_gdn_bounce[2] = {};
    void *    d_peer_qsa_k_stage[5] = {};
    void *    d_peer_qsa_v_stage[5] = {};
    void *    d_peer_qsa_k_rem[5]   = {};
    void *    d_peer_qsa_v_rem[5]   = {};
    void *    h_peer_qsa_k_bounce[5] = {};
    void *    h_peer_qsa_v_bounce[5] = {};
    int32_t * d_peer_slots_rem[5]   = {};
    int32_t * d_peer_cnt_rem[5]     = {};
    int32_t * h_peer_slots_bounce[5] = {};
    int32_t * h_peer_cnt_bounce     = nullptr;
    size_t    peer_qsa_k_bytes      = 0;
    size_t    peer_qsa_v_bytes      = 0;
    int       peer_owned_dev        = -1;
    std::vector<void *> peer_owned_ptrs;
    std::vector<void *> host_pinned_ptrs;
    float * d_dbg_blk_h[5] = {};
    float * d_dbg_gdn_o[5] = {};
    float * d_dbg_hop_e[4] = {};
    float * d_dbg_hop_u[4] = {};
    float * d_dbg_hop_s[4] = {};
    float last_ms = 0.0f;
    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr;

    void track(void * p) { if (p) owned_ptrs.push_back(p); }
};

static bool ds2_upload_weight(
        ggml_cuda_dspine2 * d, FILE * f, uint64_t data_base,
        const std::map<std::string, gguf_tinfo> & tmap,
        const std::string & name, ds2_weight & out, char * err, size_t err_len, bool required = true) {
    auto it = tmap.find(name);
    if (it == tmap.end()) {
        if (!required) return true;
        return set_err(err, err_len, "dspine2: missing required tensor: " + name);
    }
    const gguf_tinfo & ti = it->second;
    const int32_t fmt = ds2_fmt_from_ggml((int32_t) ti.ggml_type);
    if (fmt < 0) {
        return set_err(err, err_len, "dspine2: unsupported ggml type for " + name);
    }
    std::vector<uint8_t> host(ti.bytes);
    if (fseek(f, (long) (data_base + ti.offset), SEEK_SET) != 0 ||
            (ti.bytes > 0 && fread(host.data(), 1, ti.bytes, f) != ti.bytes)) {
        return set_err(err, err_len, "dspine2: failed reading tensor " + name);
    }
    if (!ds2_alloc_copy(&out.data, host.data(), ti.bytes)) {
        return set_err(err, err_len, "dspine2: OOM uploading tensor " + name);
    }
    d->track(out.data);
    out.fmt = fmt;
    out.cols = ti.ne.size() >= 1 ? ti.ne[0] : 1;
    out.rows = ti.ne.size() >= 2 ? ti.ne[1] : 1;
    out.extra = ti.ne.size() >= 3 ? ti.ne[2] : 1;
    out.row_bytes = ggml_row_size((ggml_type) ti.ggml_type, out.cols);
    out.bytes = ti.bytes;
    out.owned = true;
    return true;
}

static bool ds2_upload_raw_i32_or_i8(
        ggml_cuda_dspine2 * d, FILE * f, uint64_t data_base,
        const std::map<std::string, gguf_tinfo> & tmap,
        const std::string & name, void ** out_ptr, std::vector<uint8_t> * host_copy, char * err, size_t err_len) {
    auto it = tmap.find(name);
    if (it == tmap.end()) return set_err(err, err_len, "dspine2: missing tensor: " + name);
    const gguf_tinfo & ti = it->second;
    std::vector<uint8_t> buf(ti.bytes);
    if (fseek(f, (long) (data_base + ti.offset), SEEK_SET) != 0 ||
            (ti.bytes > 0 && fread(buf.data(), 1, ti.bytes, f) != ti.bytes)) {
        return set_err(err, err_len, "dspine2: failed reading " + name);
    }
    if (!ds2_alloc_copy(out_ptr, buf.data(), ti.bytes)) {
        return set_err(err, err_len, "dspine2: OOM uploading " + name);
    }
    d->track(*out_ptr);
    if (host_copy) *host_copy = std::move(buf);
    return true;
}

static bool ds2_read_f32_vec_host(
        FILE * f, uint64_t data_base,
        const std::map<std::string, gguf_tinfo> & tmap,
        const std::string & name, std::vector<float> & out) {
    auto it = tmap.find(name);
    if (it == tmap.end()) return false;
    const gguf_tinfo & ti = it->second;
    const size_t n = ti.bytes / sizeof(float);
    out.resize(n);
    if (fseek(f, (long) (data_base + ti.offset), SEEK_SET) != 0) return false;
    return fread(out.data(), sizeof(float), n, f) == n;
}

ggml_cuda_dspine2 * ggml_backend_cuda_dspine2_init_gguf(
        int device,
        const char * gguf_path,
        const void * embd_ptr, int32_t embd_type, size_t embd_row_bytes, bool embd_is_dev,
        const void * lm_head_ptr, int32_t lm_head_type, size_t lm_head_row_bytes, bool lm_head_is_dev,
        int32_t head_q4,
        char * err, size_t err_len) {
    if (const char * ehq4 = getenv("GGML_CUDA_DSPINE2_HEAD_Q4")) {
        if (atoi(ehq4) != 0) head_q4 = 1;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        set_err(err, err_len, "dspine2: cudaSetDevice failed");
        return nullptr;
    }
    FILE * f = fopen(gguf_path, "rb");
    if (!f) {
        set_err(err, err_len, std::string("dspine2: cannot open ") + gguf_path);
        return nullptr;
    }
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0 ||
            !read_u32(f, version) || version < 2 ||
            !read_u64(f, n_tensors) || !read_u64(f, n_kv)) {
        fclose(f);
        set_err(err, err_len, "dspine2: invalid GGUF header");
        return nullptr;
    }

    std::map<std::string, gguf_kv> kvs;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!read_str(f, key) || !read_u32(f, vt)) {
            fclose(f);
            set_err(err, err_len, "dspine2: corrupt GGUF metadata");
            return nullptr;
        }
        gguf_kv kv;
        kv.type = vt;
        if (!skip_or_read_val(f, vt, &kv)) {
            fclose(f);
            set_err(err, err_len, "dspine2: failed reading KV " + key);
            return nullptr;
        }
        kvs[key] = std::move(kv);
    }

    std::map<std::string, gguf_tinfo> tmap;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        gguf_tinfo ti;
        uint32_t nd = 0;
        if (!read_str(f, ti.name) || !read_u32(f, nd) || nd > 4) {
            fclose(f);
            set_err(err, err_len, "dspine2: corrupt tensor info");
            return nullptr;
        }
        int64_t ne_rows = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dim = 0;
            if (!read_u64(f, dim)) { fclose(f); return nullptr; }
            ti.ne.push_back((int64_t) dim);
            if (d > 0) ne_rows *= (int64_t) dim;
        }
        if (!read_u32(f, ti.ggml_type) || !read_u64(f, ti.offset)) {
            fclose(f);
            return nullptr;
        }
        const int64_t ne0 = ti.ne.empty() ? 1 : ti.ne[0];
        ti.bytes = ggml_row_size((ggml_type) ti.ggml_type, ne0) * (size_t) ne_rows;
        tmap[ti.name] = std::move(ti);
    }

    uint64_t alignment = 32;
    if (kvs.count("general.alignment")) alignment = (uint64_t) kvs["general.alignment"].u64;
    const uint64_t pos_after = (uint64_t) ftell(f);
    const uint64_t data_base = ((pos_after + alignment - 1) / alignment) * alignment;

    auto * d = new ggml_cuda_dspine2();
    d->device = device;
    if (cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking) != cudaSuccess) {
        fclose(f);
        ggml_backend_cuda_dspine2_free(d);
        set_err(err, err_len, "dspine2: stream creation failed");
        return nullptr;
    }

    auto gi = [&](const char * k, int def) { return kvs.count(k) ? (int) kvs[k].i64 : def; };
    auto gf = [&](const char * k, float def) { return kvs.count(k) ? (float) kvs[k].f64 : def; };
    d->H = gi("dspine2.embedding_length", 2048);
    d->V = gi("dspine2.vocab_size", 248320);
    d->n_layers = gi("dspine2.block_count", 5);
    d->dense_ff = gi("dspine2.feed_forward_length", 6144);
    d->B = gi("dspine2.num_proposals", 7);
    d->group_size = gi("dspine2.conv_group_size", 16);
    d->rms_eps = gf("dspine2.attention.layer_norm_rms_eps", 1e-6f);
    d->rope_theta = gf("dspine2.rope.freq_base", 10000000.0f);
    d->mask_token_id = gi("tokenizer.ggml.mask_token_id", 248077);
    d->qsa_nh = gi("dspine2.attention.head_count", 16);
    d->qsa_kvh = gi("dspine2.attention.head_count_kv", 2);
    d->qsa_hd = gi("dspine2.attention.key_length", 256);
    d->qsa_rot = gi("dspine2.qsa_rotary_dim", 64);
    d->gdn_hk = gi("dspine2.gdn_num_k_heads", 16);
    d->gdn_hv = gi("dspine2.gdn_num_v_heads", 32);
    d->gdn_hd = gi("dspine2.gdn_head_dim", 128);
    d->qsp_core_k = gi("dspine2.qsp.core_k", 8192);
    d->qsp_num_clusters = gi("dspine2.qsp.num_clusters", 1024);
    d->qsp_cluster_cap = gi("dspine2.qsp.cluster_cap", 256);
    d->qsp_top_clusters = gi("dspine2.qsp.top_clusters", 2);
    d->qsp_rank = gi("dspine2.qsp.translator_rank", 384);
    d->qsp_spine_dim = gi("dspine2.qsp.spine_dim", 512);
    d->qsp_nh = gi("dspine2.qsp.num_heads", 8);
    d->tail_ff = gi("dspine2.tail.intermediate_size", 2048);
    d->tail_nh = gi("dspine2.tail.num_heads", 16);
    d->k_cand = std::min(gi("dspine2.pass1_topk_cand", 64), 1024);
    if (const char * ek = getenv("GGML_CUDA_DSPINE2_TOPK")) {
        d->k_cand = std::max(1, std::min(atoi(ek), 1024));
    }
    d->debug_on = getenv("GGML_CUDA_DSPINE2_DEBUG") && atoi(getenv("GGML_CUDA_DSPINE2_DEBUG")) != 0;
    if (const char * edp = getenv("GGML_CUDA_DSPINE2_DP4A")) {
        d->dp4a_on = atoi(edp) != 0;
    }

    if (kvs.count("dspine2.target_layers") && kvs["dspine2.target_layers"].iarr.size() == 5) {
        for (int i = 0; i < 5; ++i) d->target_layers[i] = (int) kvs["dspine2.target_layers"].iarr[i];
    }
    if (kvs.count("dspine2.qsa_target_layers") && kvs["dspine2.qsa_target_layers"].iarr.size() == 5) {
        for (int i = 0; i < 5; ++i) d->qsa_layers[i] = (int) kvs["dspine2.qsa_target_layers"].iarr[i];
    }
    if (kvs.count("dspine2.gdn_layer_map") && kvs["dspine2.gdn_layer_map"].iarr.size() == 5) {
        for (int i = 0; i < 5; ++i) d->gdn_layer_map[i] = (int) kvs["dspine2.gdn_layer_map"].iarr[i];
    }
    if (kvs.count("dspine2.gdn_modes") && kvs["dspine2.gdn_modes"].sarr.size() == 5) {
        for (int i = 0; i < 5; ++i) {
            const auto & m = kvs["dspine2.gdn_modes"].sarr[i];
            d->gdn_mode[i] = (m == "readonly") ? 1 : (m == "inblock_wy") ? 2 : 0;
        }
    }

    // Upload all weights
    bool ok = true;
    for (int t = 0; ok && t < 5; ++t) {
        ok = ds2_upload_weight(d, f, data_base, tmap, "aux_fusion.norms." + std::to_string(t) + ".weight", d->aux_norms[t], err, err_len);
    }
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "aux_fusion.down.weight", d->aux_down, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "aux_fusion.up.weight",   d->aux_up,   err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "mtp_slot0.enorm.weight",   d->mtp_enorm,   err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "mtp_slot0.hnorm.weight",   d->mtp_hnorm,   err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "mtp_slot0.eh_proj.weight", d->mtp_eh_proj, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "mtp_slot0.gate",           d->mtp_gate,    err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "slot_init.enorm.weight",      d->si_enorm,      err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "slot_init.hnorm.weight",      d->si_hnorm,      err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "slot_init.down.weight",       d->si_down,       err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "slot_init.up.weight",         d->si_up,         err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "slot_init.slot_embed.weight", d->si_slot_embed, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "context_proj.weight",  d->context_proj,         err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "context_norm.weight",  d->context_norm,         err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "layer_fusion_weights", d->layer_fusion_weights, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "output_norm.weight",   d->output_norm,          err, err_len);

    for (int li = 0; ok && li < d->n_layers; ++li) {
        const std::string p = "blk." + std::to_string(li) + ".";
        auto & L = d->L[li];
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_norm.weight", L.attn_norm, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_norm.weight",  L.ffn_norm,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ctx_inject_proj.weight", L.ctx_inject_proj, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ctx_inject_gate",        L.ctx_inject_gate, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_conv_base", L.attn_conv_base, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_conv_proj", L.attn_conv_proj, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_conv_base",  L.ffn_conv_base,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_conv_proj",  L.ffn_conv_proj,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_q.weight",  L.attn_q,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_k.weight",  L.attn_k,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_v.weight",  L.attn_v,  err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_output.weight", L.attn_output, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_q_norm.weight", L.attn_q_norm, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_k_norm.weight", L.attn_k_norm, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_q_scale",       L.attn_q_scale, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_sink_logits",   L.attn_sink_logits, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_o_adapt_down.weight", L.attn_o_adapt_down, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "attn_o_adapt_up.weight",   L.attn_o_adapt_up,   err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_gate.weight", L.ffn_gate, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_up.weight",   L.ffn_up,   err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ffn_down.weight", L.ffn_down, err, err_len);
        if (d->gdn_mode[li] >= 1) {
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_q.weight",   L.gdn_q,   err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_z.weight",   L.gdn_z,   err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_out.weight", L.gdn_out, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_conv_q",     L.gdn_conv_q, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_norm.weight", L.gdn_norm, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "clsm_gate_base_scale",    L.clsm_gate_base_scale, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "clsm_gate_h_down.weight", L.clsm_gate_h_down, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "clsm_gate_s_down.weight", L.clsm_gate_s_down_w, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "clsm_gate_s_down.bias",   L.clsm_gate_s_down_b, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "clsm_gate_up.weight",     L.clsm_gate_up, err, err_len);
            d->clsm_rank = (int) L.clsm_gate_h_down.rows;
        }
        if (d->gdn_mode[li] == 2) {
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_kv.weight",  L.gdn_kv,      err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_a.weight",   L.gdn_a,       err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_b.weight",   L.gdn_b,       err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_conv_kv",    L.gdn_conv_kv, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_dt_bias",    L.gdn_dt_bias, err, err_len);
            ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "gdn_a_log",      L.gdn_a_log,   err, err_len);
        }
    }

    std::vector<uint8_t> h_core_ids_raw;
    ok = ok && ds2_upload_raw_i32_or_i8(d, f, data_base, tmap, "qsp.core_ids", reinterpret_cast<void **>(&d->d_qsp_core_ids), &h_core_ids_raw, err, err_len);
    ok = ok && ds2_upload_raw_i32_or_i8(d, f, data_base, tmap, "qsp.cluster_token_ids", reinterpret_cast<void **>(&d->d_qsp_cluster_tok_ids), nullptr, err, err_len);
    ok = ok && ds2_upload_raw_i32_or_i8(d, f, data_base, tmap, "qsp.cluster_is_novel",  reinterpret_cast<void **>(&d->d_qsp_cluster_is_novel), nullptr, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.pfx_q.weight",  d->qsp_pfx_q,  err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.pfx_k.weight",  d->qsp_pfx_k,  err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.pfx_v.weight",  d->qsp_pfx_v,  err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.adj_v.weight",  d->qsp_adj_v,  err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.gate_q.weight", d->qsp_gate_q, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.gate_e.weight", d->qsp_gate_e, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.gate_biases",     d->qsp_gate_biases,     err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.rec_gate_biases", d->qsp_rec_gate_biases, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.innov_norm.weight", d->qsp_innov_norm, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.spine_norm.weight", d->qsp_spine_norm, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.innov_down.weight", d->qsp_innov_down, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "qsp.innov_up.weight",   d->qsp_innov_up,   err, err_len);

    ok = ok && ds2_read_f32_vec_host(f, data_base, tmap, "qsp.raw_inv_temp",    d->h_raw_inv_temp);
    ok = ok && ds2_read_f32_vec_host(f, data_base, tmap, "qsp.write_scales",    d->h_write_scales);
    ok = ok && ds2_read_f32_vec_host(f, data_base, tmap, "qsp.steer_scales",    d->h_steer_scales);
    ok = ok && ds2_read_f32_vec_host(f, data_base, tmap, "qsp.read_res_scales", d->h_read_res_scales);

    for (int hop = 0; ok && hop < 4; ++hop) {
        const std::string p = "qsp.hop." + std::to_string(hop) + ".";
        auto & hp = d->Hops[hop];
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "read_norm.weight",      hp.read_norm,      err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "read_gate.weight",      hp.read_gate,      err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "read_down.weight",      hp.read_down,      err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "read_up.weight",        hp.read_up,        err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "cluster_router.weight", hp.cluster_router, err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "emb_norm.weight",       hp.emb_norm,       err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "state_norm.weight",     hp.state_norm,     err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "ctx_mod.weight",        hp.ctx_mod,        err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "steer_e.weight",        hp.steer_e,        err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "steer_out.weight",      hp.steer_out,      err, err_len);
        ok = ok && ds2_upload_weight(d, f, data_base, tmap, p + "write_proj.weight",     hp.write_proj,     err, err_len);
    }

    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.h_norm.weight",     d->tail_h_norm,     err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.embed_norm.weight", d->tail_embed_norm, err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.lm_norm.weight",    d->tail_lm_norm,    err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.gate.weight",       d->tail_gate,       err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.up.weight",         d->tail_up,         err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.down.weight",       d->tail_down,       err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.pfx_norm.weight",   d->tail_pfx_norm,   err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.pfx_q.weight",      d->tail_pfx_q,      err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.pfx_k.weight",      d->tail_pfx_k,      err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.pfx_v.weight",      d->tail_pfx_v,      err, err_len);
    ok = ok && ds2_upload_weight(d, f, data_base, tmap, "tail.pfx_o.weight",      d->tail_pfx_o,      err, err_len);
    fclose(f);

    if (!ok) {
        ggml_backend_cuda_dspine2_free(d);
        return nullptr;
    }

    // Bind / upload target embed_w and lm_head_w
    d->embed_fmt = ds2_fmt_from_ggml(embd_type);
    d->lm_head_fmt = ds2_fmt_from_ggml(lm_head_type);
    if (d->embed_fmt < 0 || d->lm_head_fmt < 0) {
        ggml_backend_cuda_dspine2_free(d);
        set_err(err, err_len, "dspine2: unsupported embed/lm_head format");
        return nullptr;
    }
    d->embed_row_bytes = embd_row_bytes;
    d->lm_head_row_bytes = lm_head_row_bytes;
    if (embd_is_dev) {
        d->embed_ptr = const_cast<void *>(embd_ptr);
    } else {
        if (!ds2_alloc_copy(&d->embed_ptr, embd_ptr, (size_t) d->V * embd_row_bytes)) {
            ggml_backend_cuda_dspine2_free(d);
            set_err(err, err_len, "dspine2: OOM uploading embed_w");
            return nullptr;
        }
        d->track(d->embed_ptr);
    }
    if (lm_head_is_dev) {
        d->lm_head_ptr = const_cast<void *>(lm_head_ptr);
    } else {
        if (!ds2_alloc_copy(&d->lm_head_ptr, lm_head_ptr, (size_t) d->V * lm_head_row_bytes)) {
            ggml_backend_cuda_dspine2_free(d);
            set_err(err, err_len, "dspine2: OOM uploading lm_head_w");
            return nullptr;
        }
        d->track(d->lm_head_ptr);
    }

    // Optional Q4_0 Pass-1 lm_head repack (halves Pass-1 bandwidth & VRAM when head_q4 != 0)
    if (head_q4 != 0 && d->lm_head_fmt != GGML_CUDA_DS2_Q4_0 && (d->H & 31) == 0) {
        const size_t q4_rb = ggml_row_size(GGML_TYPE_Q4_0, d->H);
        const size_t q4_bytes = (size_t) d->V * q4_rb;
        if (cudaMalloc(&d->lm_head_p1_ptr, q4_bytes) != cudaSuccess) {
            ggml_backend_cuda_dspine2_free(d);
            set_err(err, err_len, "dspine2: OOM allocating Q4_0 Pass-1 lm_head");
            return nullptr;
        }
        d->track(d->lm_head_p1_ptr);
        d->lm_head_p1_fmt = GGML_CUDA_DS2_Q4_0;
        d->lm_head_p1_row_bytes = q4_rb;
        ds2_launch_quantize_rows_q4_0(d->lm_head_ptr, d->lm_head_fmt, d->lm_head_row_bytes,
                                      d->lm_head_p1_ptr, d->V, d->H, d->stream);
        (void) cudaStreamSynchronize(d->stream);
    } else {
        d->lm_head_p1_ptr = d->lm_head_ptr;
        d->lm_head_p1_fmt = d->lm_head_fmt;
        d->lm_head_p1_row_bytes = d->lm_head_row_bytes;
    }

    // Pre-gather QSP core tables: lm_core_w[core_k, H] (same fmt as lm_head) and emb_core_w_T[H, core_k] (BF16)
    const int K_core = d->qsp_core_k;
    const int H = d->H;
    {
        const size_t lm_core_bytes = (size_t) K_core * lm_head_row_bytes;
        if (cudaMalloc(&d->lm_core_w.data, lm_core_bytes) != cudaSuccess) {
            ggml_backend_cuda_dspine2_free(d);
            set_err(err, err_len, "dspine2: OOM lm_core_w");
            return nullptr;
        }
        d->track(d->lm_core_w.data);
        d->lm_core_w.fmt = d->lm_head_fmt;
        d->lm_core_w.cols = H;
        d->lm_core_w.rows = K_core;
        d->lm_core_w.row_bytes = lm_head_row_bytes;
        d->lm_core_w.bytes = lm_core_bytes;
        ds2_launch_gather_rows_same_fmt(d->lm_head_ptr, d->lm_head_fmt, lm_head_row_bytes,
                                        d->d_qsp_core_ids, K_core, d->lm_core_w.data, d->stream);
        cudaStreamSynchronize(d->stream);

        // Build emb_core_w_T[H, K_core] in BF16 (compact 32 MiB) so e_pred = p_core @ emb_core uses ds2_launch_linear
        const int32_t * core_ids = reinterpret_cast<const int32_t *>(h_core_ids_raw.data());
        std::vector<float> h_emb_core_f32((size_t) K_core * H);
        if (!embd_is_dev) {
            const uint8_t * base = static_cast<const uint8_t *>(embd_ptr);
            for (int k = 0; k < K_core; ++k) {
                ds2_dequant_row_host(base + (size_t) core_ids[k] * embd_row_bytes, d->embed_fmt, H, h_emb_core_f32.data() + (size_t) k * H);
            }
        } else {
            float * d_tmp_ec = nullptr;
            ds2_alloc_f32(&d_tmp_ec, (size_t) K_core * H);
            ds2_launch_gather_rows_f32(d->embed_ptr, d->embed_fmt, embd_row_bytes, H, d->d_qsp_core_ids, K_core, d_tmp_ec, d->stream);
            cudaStreamSynchronize(d->stream);
            cudaMemcpy(h_emb_core_f32.data(), d_tmp_ec, (size_t) K_core * H * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_tmp_ec);
        }
        std::vector<uint16_t> h_ec_T((size_t) H * K_core);
        for (int k = 0; k < K_core; ++k) {
            const float * src = h_emb_core_f32.data() + (size_t) k * H;
            for (int h = 0; h < H; ++h) {
                h_ec_T[(size_t) h * K_core + k] = ds2_f32_to_bf16_host(src[h]);
            }
        }
        const size_t ec_bytes = (size_t) H * K_core * sizeof(uint16_t);
        if (!ds2_alloc_copy(&d->emb_core_w_T.data, h_ec_T.data(), ec_bytes)) {
            ggml_backend_cuda_dspine2_free(d);
            set_err(err, err_len, "dspine2: OOM emb_core_w_T");
            return nullptr;
        }
        d->track(d->emb_core_w_T.data);
        d->emb_core_w_T.fmt = GGML_CUDA_DS2_BF16;
        d->emb_core_w_T.cols = K_core;
        d->emb_core_w_T.rows = H;
        d->emb_core_w_T.row_bytes = (size_t) K_core * sizeof(uint16_t);
        d->emb_core_w_T.bytes = ec_bytes;
    }

    // Allocate all scratch buffers
    const int B = d->B;
    const int n_snd = B - 1;
    const int ng = H / d->group_size;
    const int qsa_q_dim = d->qsa_nh * d->qsa_hd * 2;
    const int qsa_kv_dim = d->qsa_kvh * d->qsa_hd;
    const int qsa_o_dim = d->qsa_nh * d->qsa_hd;
    const int gdn_k_dim = d->gdn_hk * d->gdn_hd;
    const int gdn_v_dim = d->gdn_hv * d->gdn_hd;
    const int gdn_qkv_dim = 2 * gdn_k_dim + gdn_v_dim;
    const int K_dyn = d->qsp_top_clusters * d->qsp_cluster_cap;
    const int sp = d->qsp_spine_dim;

    auto af = [&](float * & p, size_t n) {
        if (!ds2_alloc_f32(&p, n)) return false;
        d->track(p);
        return true;
    };
    ok = ok && af(d->d_raw_ea, H);
    ok = ok && af(d->d_aux_cat, 5 * H) && af(d->d_aux_lat, d->aux_down.rows) && af(d->d_h_fused, H);
    ok = ok && af(d->d_ea_n, H) && af(d->d_hf_n, H) && af(d->d_cat2, 2 * H) && af(d->d_mtp_delta, H);
    ok = ok && af(d->d_si_lat, d->si_down.rows) && af(d->d_tail_delta, n_snd * H);
    ok = ok && af(d->d_taps6, 6 * H) && af(d->d_base_ctx, H) && af(d->d_ctx5_n, d->n_layers * H) && af(d->d_all_ctx_deltas, d->n_layers * H);
    ok = ok && af(d->d_h, B * H) && af(d->d_hn, B * H) && af(d->d_h_entry_dbg, B * H) && af(d->d_hn_entry_dbg, B * H);
    ok = ok && af(d->d_dyn_c, B * 4 * ng) && af(d->d_hn_conv, B * H) && af(d->d_h_q_in, B * H) && af(d->d_h_kv_in, B * H);
    ok = ok && af(d->d_q_raw, B * qsa_q_dim) && af(d->d_k_pre, B * qsa_kv_dim) && af(d->d_v_blk, B * qsa_kv_dim);
    ok = ok && af(d->d_q_fin, B * qsa_o_dim) && af(d->d_q_gate_sig, B * qsa_o_dim) && af(d->d_k_blk, B * qsa_kv_dim);
    ok = ok && af(d->d_ao_heads, B * qsa_o_dim) && af(d->d_ao, B * H) && af(d->d_qsa_stats, B * 2 * d->qsa_nh) && af(d->d_o_ad, B * d->L[0].attn_o_adapt_down.rows);
    for (int li = 0; li < d->n_layers; ++li) {
        if (d->gdn_mode[li] == 1) ok = ok && af(d->d_gdn_bnd_cache[li], 3 * gdn_k_dim);
        else if (d->gdn_mode[li] == 2) ok = ok && af(d->d_gdn_bnd_cache[li], 3 * gdn_qkv_dim);
    }
    ok = ok && af(d->d_gdn_q, B * gdn_k_dim) && af(d->d_gdn_kv, B * (gdn_k_dim + gdn_v_dim)) && af(d->d_gdn_z, B * gdn_v_dim);
    ok = ok && af(d->d_gdn_a, B * d->gdn_hv) && af(d->d_gdn_b, B * d->gdn_hv);
    ok = ok && af(d->d_gdn_q_hv, B * gdn_v_dim) && af(d->d_gdn_k_hv, B * gdn_v_dim) && af(d->d_gdn_v_hv, B * gdn_v_dim);
    ok = ok && af(d->d_gdn_o, B * gdn_v_dim) && af(d->d_gdn_og, B * gdn_v_dim) && af(d->d_go, B * H);
    ok = ok && af(d->d_clsm_h, B * d->clsm_rank) && af(d->d_clsm_s, B * d->clsm_rank) && af(d->d_clsm_lat, B * d->clsm_rank) && af(d->d_clsm_dyn, B * H);
    ok = ok && af(d->d_res_mlp, B * H) && af(d->d_mg, B * d->dense_ff) && af(d->d_mu, B * d->dense_ff) && af(d->d_mo, B * H);
    ok = ok && af(d->d_hq_n, n_snd * H) && af(d->d_rg, n_snd * d->qsp_rank) && af(d->d_rd, n_snd * d->qsp_rank) && af(d->d_hq, n_snd * H);
    ok = ok && af(d->d_l_core, n_snd * K_core) && af(d->d_c_logits, n_snd * d->qsp_num_clusters) && af(d->d_l_dyn, n_snd * K_dyn);
    ok = ok && af(d->d_p_core, n_snd * K_core) && af(d->d_p_dyn, n_snd * K_dyn);
    ok = ok && af(d->d_e_pred, n_snd * H) && af(d->d_e_in_7, B * H) && af(d->d_en_7, B * H) && af(d->d_hn_7, B * H);
    ok = ok && af(d->d_qp, B * sp) && af(d->d_kp, B * sp) && af(d->d_vp, B * sp) && af(d->d_adjp, B * sp);
    ok = ok && af(d->d_gqp, B * sp) && af(d->d_gep, B * sp) && af(d->d_cxp, B * sp) && af(d->d_elat, B * sp);
    ok = ok && af(d->d_u_spine, B * sp) && af(d->d_u_next, B * sp) && af(d->d_u_mod, B * sp) && af(d->d_wproj, B * H);
    ok = ok && af(d->d_steer_in, B * 2 * sp) && af(d->d_q_steer, B * H);
    ok = ok && af(d->d_p1_logits, (size_t) B * d->V) && af(d->d_topk_tmp_v, (size_t) B * 64 * d->k_cand_cap);
    ok = ok && af(d->d_tail_e, H) && af(d->d_tail_w, H) && af(d->d_tail_in_cat, H + sp) && af(d->d_tail_in_lat, d->qsp_rank) && af(d->d_tail_h_base, H);
    ok = ok && af(d->d_tail_hn, H) && af(d->d_tail_en, H) && af(d->d_tail_wn, H) && af(d->d_tail_cat3, 3 * H);
    ok = ok && af(d->d_tail_g, d->tail_ff) && af(d->d_tail_u, d->tail_ff) && af(d->d_tail_m, H) && af(d->d_tail_mn, H);
    ok = ok && af(d->d_tail_q, H) && af(d->d_tail_k, H) && af(d->d_tail_v, H) && af(d->d_tail_kc, B * H) && af(d->d_tail_vc, B * H);
    ok = ok && af(d->d_tail_ao, H) && af(d->d_tail_hfin, H) && af(d->d_tail_cand_logits, (size_t) B * d->k_cand_cap);
    ok = ok && af(d->d_out_probs, B);
    if (cudaMalloc(&d->d_dyn_ids, n_snd * K_dyn * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_dyn_ids);
    if (cudaMalloc(&d->d_dyn_nov, n_snd * K_dyn * sizeof(int8_t))  != cudaSuccess) ok = false; else d->track(d->d_dyn_nov);
    if (cudaMalloc(&d->d_topk_tmp_i, (size_t) B * 64 * d->k_cand_cap * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_topk_tmp_i);
    if (cudaMalloc(&d->d_x_q8, (size_t) 7 * (12288 / 32) * sizeof(ds2_q8_1_blk)) != cudaSuccess) ok = false; else d->track(d->d_x_q8);
    {
        const size_t tk_bytes = ggml_cuda_top_k_radix_scratch_size(d->V, B);
        if (tk_bytes > 0) {
            if (cudaMalloc(&d->d_topk_scratch, tk_bytes) != cudaSuccess) ok = false; else d->track(d->d_topk_scratch);
        }
    }
    ok = ok && af(d->d_qsa_split_buf, (size_t) d->qsa_nh * B * ggml_cuda_dspine2::DS2_QSA_SPLITS * (2 + 256));

    // Persistent target-tap state & QSA decode sink buffers (~0.6 MiB total)
    ok = ok && af(d->d_state_h_prev, H);
    ok = ok && af(d->d_state_aux_prev, 5 * H);
    ok = ok && af(d->d_state_bnd[0], 3 * H);
    ok = ok && af(d->d_state_bnd[1], 3 * H);
    if (cudaMalloc(&d->d_state_bnd_valid, 16) != cudaSuccess) ok = false; else d->track(d->d_state_bnd_valid);
    for (int i = 0; i < 5; ++i) {
        if (cudaMalloc(&d->d_state_qsa_slots[i], ggml_cuda_dspine2::DS2_K_SEL * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_state_qsa_slots[i]);
        if (cudaMalloc(&d->d_state_qsa_cnts[i],  sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_state_qsa_cnts[i]);
        if (cudaMalloc(&d->d_sink_slots[i], (size_t) ggml_cuda_dspine2::DS2_MAX_VER * ggml_cuda_dspine2::DS2_K_SEL * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_sink_slots[i]);
        if (cudaMalloc(&d->d_sink_cnts[i],  (size_t) ggml_cuda_dspine2::DS2_MAX_VER * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_sink_cnts[i]);
        if (cudaMalloc(&d->d_sink_step_tags[i], sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_sink_step_tags[i]);
    }
    if (ok) ggml_backend_cuda_dspine2_reset_state(d);
    if (cudaMalloc(&d->d_cand_ids, (size_t) B * d->k_cand_cap * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_cand_ids);
    if (cudaMalloc(&d->d_cur_tok, sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_cur_tok);
    if (cudaMalloc(&d->d_out_toks, B * sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_out_toks);
    if (cudaMalloc(&d->d_anc_tok_buf, sizeof(int32_t)) != cudaSuccess) ok = false; else d->track(d->d_anc_tok_buf);

    if (d->debug_on) {
        for (int i = 0; i < 5; ++i) ok = ok && af(d->d_dbg_blk_h[i], B * H);
        for (int i = 2; i < 5; ++i) ok = ok && af(d->d_dbg_gdn_o[i], B * gdn_v_dim);
        for (int i = 0; i < 4; ++i) ok = ok && af(d->d_dbg_hop_e[i], n_snd * H) && af(d->d_dbg_hop_u[i], B * sp) && af(d->d_dbg_hop_s[i], B * H);
    }
#if defined(GGML_USE_HIP)
    (void) hipEventCreate(&d->ev_t0);
    (void) hipEventCreate(&d->ev_t1);
#else
    cudaEventCreate(&d->ev_t0);
    cudaEventCreate(&d->ev_t1);
#endif

    if (!ok) {
        ggml_backend_cuda_dspine2_free(d);
        set_err(err, err_len, "dspine2: OOM allocating scratch buffers");
        return nullptr;
    }
    return d;
}

void ggml_backend_cuda_dspine2_free(ggml_cuda_dspine2 * d) {
    if (!d) return;
    if (d->peer_owned_dev >= 0) {
        (void) cudaSetDevice(d->peer_owned_dev);
        if (d->peer_stream) (void) cudaStreamDestroy(d->peer_stream);
        for (void * p : d->peer_owned_ptrs) (void) cudaFree(p);
    }
    for (void * p : d->host_pinned_ptrs) (void) cudaFreeHost(p);
    (void) cudaSetDevice(d->device);
    if (d->ev_t0) (void) cudaEventDestroy(d->ev_t0);
    if (d->ev_t1) (void) cudaEventDestroy(d->ev_t1);
    for (void * p : d->owned_ptrs) (void) cudaFree(p);
    if (d->stream) (void) cudaStreamDestroy(d->stream);
    delete d;
}

int ggml_backend_cuda_dspine2_taps(const ggml_cuda_dspine2 * d,
                                   int32_t * aux_layers, int max_aux,
                                   int32_t * qsa_layers, int max_qsa,
                                   int32_t * gdn_layers, int max_gdn) {
    if (!d) return 0;
    for (int i = 0; i < std::min(5, max_aux); ++i) aux_layers[i] = d->target_layers[i];
    for (int i = 0; i < std::min(5, max_qsa); ++i) qsa_layers[i] = d->qsa_layers[i];
    for (int i = 0; i < std::min(2, max_gdn); ++i) gdn_layers[i] = d->gdn_lids[i];
    return 5;
}

int32_t ggml_backend_cuda_dspine2_mask_token(const ggml_cuda_dspine2 * d) {
    return d ? d->mask_token_id : 248077;
}

void ggml_backend_cuda_dspine2_set_topk_cand(ggml_cuda_dspine2 * d, int32_t k_cand) {
    if (d && k_cand >= 1 && k_cand <= d->k_cand_cap) {
        d->k_cand = k_cand;
    }
}

float ggml_backend_cuda_dspine2_last_timing_ms(const ggml_cuda_dspine2 * d) {
    return d ? d->last_ms : 0.0f;
}

bool ggml_backend_cuda_dspine2_draft(ggml_cuda_dspine2 * d,
                                     const ggml_cuda_dspine2_step_in * in,
                                     int32_t * out_toks,
                                     float * out_probs) {
    if (!d || !in) return false;
    cudaSetDevice(d->device);
    cudaStream_t st = d->stream;
    const int H = d->H;
    const int B = d->B;
    const int n_snd = B - 1;
    const float eps = d->rms_eps;
    const int32_t vp = in->valid_prev ? 1 : 0;

    cudaEventRecord(d->ev_t0, st);
    auto lin_raw = [&](const float * x, const void * w_data, int32_t w_fmt, size_t w_rb, int K, int N,
                       const float * bias, const float * rsc, float osc, float * y, int M, bool silu, bool add) {
        ds2_launch_linear_raw_q8buf(x, d->dp4a_on ? d->d_x_q8 : nullptr, w_data, w_fmt, w_rb, K, N, bias, rsc, osc, y, M, silu, add, st);
    };
    auto lin = [&](const float * x, const ds2_weight & w, const float * bias, const float * rsc, float osc,
                   float * y, int M, bool silu, bool add) {
        ds2_launch_linear_raw_q8buf(x, d->dp4a_on ? d->d_x_q8 : nullptr, w.data, w.fmt, w.row_bytes, (int) w.cols, (int) w.rows,
                                    bias, rsc, osc, y, M, silu, add, st);
    };
    auto chk = [&](const char * tag) -> bool {
        if (!d->debug_on) return true;
        cudaError_t e = cudaStreamSynchronize(st);
        if (e != cudaSuccess) {
            fprintf(stderr, "dspine2 FAIL at %s: %s\n", tag, cudaGetErrorString(e));
            return false;
        }
        return true;
    };

    // 1. Entry & 5-layer target context conditioning
    ds2_launch_broadcast_i32(d->d_anc_tok_buf, in->anc_tok, st);
    ds2_launch_gather_rows_f32(d->embed_ptr, d->embed_fmt, d->embed_row_bytes, H, d->d_anc_tok_buf, 1, d->d_raw_ea, st);

    ds2_launch_aux_concat_norm(in->d_aux_prev,
        static_cast<const float *>(d->aux_norms[0].data),
        static_cast<const float *>(d->aux_norms[1].data),
        static_cast<const float *>(d->aux_norms[2].data),
        static_cast<const float *>(d->aux_norms[3].data),
        static_cast<const float *>(d->aux_norms[4].data),
        d->d_aux_cat, H, eps, vp, st);
    lin(d->d_aux_cat, d->aux_down, nullptr, nullptr, 1.0f, d->d_aux_lat, 1, true, false);
    cudaMemcpyAsync(d->d_h_fused, in->d_h_prev, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
    lin(d->d_aux_lat, d->aux_up, nullptr, nullptr, 1.0f, d->d_h_fused, 1, false, true);

    // mtp_slot0
    ds2_launch_rmsnorm(d->d_raw_ea, static_cast<const float *>(d->mtp_enorm.data), d->d_ea_n, 1, H, eps, false, nullptr, false, st);
    ds2_launch_rmsnorm(d->d_h_fused, static_cast<const float *>(d->mtp_hnorm.data), d->d_hf_n, 1, H, eps, false, nullptr, false, st);
    if (!vp) cudaMemsetAsync(d->d_hf_n, 0, (size_t) H * sizeof(float), st);
    ds2_launch_concat2(d->d_ea_n, d->d_hf_n, d->d_cat2, 1, H, H, st);
    lin(d->d_cat2, d->mtp_eh_proj, nullptr, static_cast<const float *>(d->mtp_gate.data), 1.0f, d->d_mtp_delta, 1, false, false);

    // slot_init
    ds2_launch_rmsnorm(d->d_raw_ea, static_cast<const float *>(d->si_enorm.data), d->d_ea_n, 1, H, eps, false, nullptr, false, st);
    ds2_launch_rmsnorm(d->d_h_fused, static_cast<const float *>(d->si_hnorm.data), d->d_hf_n, 1, H, eps, false, nullptr, false, st);
    if (!vp) cudaMemsetAsync(d->d_hf_n, 0, (size_t) H * sizeof(float), st);
    ds2_launch_concat2(d->d_ea_n, d->d_hf_n, d->d_cat2, 1, H, H, st);
    lin(d->d_cat2, d->si_down, nullptr, nullptr, 1.0f, d->d_si_lat, 1, true, false);
    ds2_launch_slot_init_up(d->d_si_lat, d->si_up, d->d_tail_delta, n_snd, (int) d->si_up.rows, H, st);

    // 5-layer context deltas
    ds2_launch_taps6_build(in->d_aux_prev, in->d_h_prev, d->d_taps6, H, vp, st);
    lin(d->d_taps6, d->context_proj, nullptr, nullptr, 1.0f, d->d_base_ctx, 1, false, false);
    ds2_launch_ctx5_combine_norm(d->d_base_ctx, d->d_taps6,
        static_cast<const float *>(d->layer_fusion_weights.data),
        static_cast<const float *>(d->context_norm.data),
        d->d_ctx5_n, d->n_layers, H, eps, st);
    for (int li = 0; li < d->n_layers; ++li) {
        lin(d->d_ctx5_n + (size_t) li * H, d->L[li].ctx_inject_proj, nullptr,
            static_cast<const float *>(d->L[li].ctx_inject_gate.data), 1.0f,
            d->d_all_ctx_deltas + (size_t) li * H, 1, false, false);
    }

    ds2_launch_entry_assemble(d->d_raw_ea, d->d_mtp_delta,
        static_cast<const float *>(d->si_slot_embed.data), d->si_slot_embed.fmt, d->si_slot_embed.row_bytes,
        d->d_tail_delta, d->d_all_ctx_deltas, d->d_h, B, H, vp, st);
    ds2_launch_rmsnorm(d->d_h, static_cast<const float *>(d->L[0].attn_norm.data), d->d_hn, B, H, eps, false, nullptr, false, st);
    if (!chk("entry")) return false;

    if (d->debug_on) {
        cudaMemcpyAsync(d->d_h_entry_dbg, d->d_h, (size_t) B * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d->d_hn_entry_dbg, d->d_hn, (size_t) B * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }

    // Pre-project GDN boundary inputs for L2 (readonly @ 34), L3 (inblock_wy @ 34), L4 (inblock_wy @ 38)
    for (int li = 0; li < d->n_layers; ++li) {
        if (d->gdn_mode[li] == 0) continue;
        const int gidx = (d->gdn_layer_map[li] == d->gdn_lids[0]) ? 0 : 1;
        const float * bx = in->d_gdn_bnd_x[gidx];
        const int k_dim = d->gdn_hk * d->gdn_hd;
        const int v_dim = d->gdn_hv * d->gdn_hd;
        if (d->gdn_mode[li] == 1) {
            lin(bx, d->L[li].gdn_q, nullptr, nullptr, 1.0f, d->d_gdn_bnd_cache[li], 3, false, false);
        } else {
            // [3, 2*k_dim + v_dim] = [gdn_q(bx), gdn_kv(bx)]
            const int bnd_stride = 2 * k_dim + v_dim;
            const int kv_dim = k_dim + v_dim;
            float * bdst = d->d_gdn_bnd_cache[li];
            for (int r = 0; r < 3; ++r) {
                lin(bx + (size_t) r * H, d->L[li].gdn_q, nullptr, nullptr, 1.0f, bdst + (size_t) r * bnd_stride, 1, false, false);
                lin(bx + (size_t) r * H, d->L[li].gdn_kv, nullptr, nullptr, 1.0f, bdst + (size_t) r * bnd_stride + k_dim, 1, false, false);
            }
            (void) kv_dim;
        }
    }
    if (!chk("gdn_bnd_preproj")) return false;

    // 2. Five-layer backbone
    bool has_steer = false;
    bool has_u = false;
    const float qsa_scale = 1.0f / sqrtf((float) d->qsa_hd);
    const float gdn_scale = 1.0f / sqrtf((float) d->gdn_hd);
    const int K_dyn = d->qsp_top_clusters * d->qsp_cluster_cap;
    const int sp = d->qsp_spine_dim;

    for (int li = 0; li < d->n_layers; ++li) {
        const auto & L = d->L[li];
        // Save residual for attn conv finish
        cudaMemcpyAsync(d->d_res_mlp, d->d_h, (size_t) B * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lin(d->d_hn, L.attn_conv_proj, nullptr, nullptr, 1.0f, d->d_dyn_c, B, false, false);
        ds2_launch_dflash_conv2_prep(d->d_hn, static_cast<const float *>(L.attn_conv_base.data), d->d_dyn_c,
            has_steer ? d->d_q_steer : nullptr, d->d_hn_conv, d->d_h_q_in, d->d_h_kv_in, B, H, d->group_size, st);

        // 2A. QSA reader
        lin(d->d_h_q_in,  L.attn_q, nullptr, nullptr, 1.0f, d->d_q_raw, B, false, false);
        lin(d->d_h_kv_in, L.attn_k, nullptr, nullptr, 1.0f, d->d_k_pre, B, false, false);
        lin(d->d_h_kv_in, L.attn_v, nullptr, nullptr, 1.0f, d->d_v_blk, B, false, false);
        ds2_launch_qsa_qkv_prep(d->d_q_raw, d->d_k_pre,
            static_cast<const float *>(L.attn_q_norm.data),
            static_cast<const float *>(L.attn_k_norm.data),
            static_cast<const float *>(L.attn_q_scale.data),
            d->d_q_fin, d->d_q_gate_sig, d->d_k_blk,
            B, d->qsa_nh, d->qsa_kvh, d->qsa_hd, d->qsa_rot, in->anc_pos,
            d->rope_theta, eps, in->qsa_kv[li]->n_rot_k, st);
        ggml_cuda_dspine2_kv_desc kv_loc = *in->qsa_kv[li];
        kv_loc.k_type = ds2_fmt_from_ggml(kv_loc.k_type);
        kv_loc.v_type = ds2_fmt_from_ggml(kv_loc.v_type);
        if (kv_loc.k_type < 0 || kv_loc.v_type < 0) return false;
        ds2_launch_qsa_attn(d->d_q_fin, d->d_q_gate_sig, d->d_k_blk, d->d_v_blk,
            static_cast<const float *>(L.attn_sink_logits.data),
            kv_loc, in->d_qsa_sel_slots[li], in->d_qsa_sel_cnts[li], ggml_cuda_dspine2::DS2_K_SEL,
            d->d_ao_heads, d->d_qsa_stats, B, d->qsa_nh, d->qsa_kvh, d->qsa_hd, qsa_scale, st,
            d->d_qsa_split_buf, ggml_cuda_dspine2::DS2_QSA_SPLITS);
        lin(d->d_ao_heads, L.attn_output, nullptr, nullptr, 1.0f, d->d_ao, B, false, false);

        // o_adapt on ao (both none & GDN layers apply it before adding GDN output)
        lin(d->d_ao, L.attn_o_adapt_down, nullptr, nullptr, 1.0f, d->d_o_ad, B, true, false);
        lin(d->d_o_ad, L.attn_o_adapt_up, nullptr, nullptr, 1.0f, d->d_ao, B, false, true);
        if (!chk(li == 0 ? "L0.qsa" : li == 1 ? "L1.qsa" : li == 2 ? "L2.qsa" : li == 3 ? "L3.qsa" : "L4.qsa")) return false;

        // 2B. CLSM GDN reader (L2 readonly, L3/L4 inblock_wy)
        if (d->gdn_mode[li] >= 1) {
            const int gidx = (d->gdn_layer_map[li] == d->gdn_lids[0]) ? 0 : 1;
            const int gcell = in->gdn_cell[gidx];
            lin(d->d_h_q_in,  L.gdn_q, nullptr, nullptr, 1.0f, d->d_gdn_q, B, false, false);
            lin(d->d_hn_conv, L.gdn_z, nullptr, nullptr, 1.0f, d->d_gdn_z, B, false, false);
            if (d->gdn_mode[li] == 1) {
                ds2_launch_gdn_conv4_prep(d->d_gdn_q, nullptr, nullptr,
                    d->d_gdn_bnd_cache[li], in->d_gdn_bnd_valid,
                    static_cast<const float *>(L.gdn_conv_q.data), nullptr,
                    d->d_gdn_q_hv, nullptr, nullptr, B, d->gdn_hk, d->gdn_hv, d->gdn_hd, false, st);
                ds2_launch_gdn_readonly(d->d_gdn_q_hv, *in->gdn_ssm[gidx], gcell, vp,
                    d->d_gdn_o, B, d->gdn_hv, d->gdn_hd, gdn_scale, st);
            } else {
                const int k_dim = d->gdn_hk * d->gdn_hd;
                const int v_dim = d->gdn_hv * d->gdn_hd;
                lin(d->d_hn_conv, L.gdn_kv, nullptr, nullptr, 1.0f, d->d_gdn_kv, B, false, false);
                lin(d->d_hn_conv, L.gdn_a,  nullptr, nullptr, 1.0f, d->d_gdn_a,  B, false, false);
                lin(d->d_hn_conv, L.gdn_b,  nullptr, nullptr, 1.0f, d->d_gdn_b,  B, false, false);
                // Split k_d and v_d cleanly (gdn_kv has [k_dim + v_dim] stride per row) into free scratch
                float * k_in_tmp = d->d_gdn_o;  // [B * v_dim] >= [B * k_dim]
                float * v_in_tmp = d->d_gdn_og; // [B * v_dim]
                for (int s = 0; s < B; ++s) {
                    cudaMemcpyAsync(k_in_tmp + (size_t) s * k_dim, d->d_gdn_kv + (size_t) s * (k_dim + v_dim),
                                    (size_t) k_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
                    cudaMemcpyAsync(v_in_tmp + (size_t) s * v_dim, d->d_gdn_kv + (size_t) s * (k_dim + v_dim) + k_dim,
                                    (size_t) v_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
                }
                ds2_launch_gdn_conv4_prep(d->d_gdn_q, k_in_tmp, v_in_tmp,
                    d->d_gdn_bnd_cache[li], in->d_gdn_bnd_valid,
                    static_cast<const float *>(L.gdn_conv_q.data),
                    static_cast<const float *>(L.gdn_conv_kv.data),
                    d->d_gdn_q_hv, d->d_gdn_k_hv, d->d_gdn_v_hv,
                    B, d->gdn_hk, d->gdn_hv, d->gdn_hd, true, st);
                ds2_launch_gdn_wy7(d->d_gdn_q_hv, d->d_gdn_k_hv, d->d_gdn_v_hv,
                    d->d_gdn_a, d->d_gdn_b,
                    static_cast<const float *>(L.gdn_a_log.data),
                    static_cast<const float *>(L.gdn_dt_bias.data),
                    *in->gdn_ssm[gidx], gcell, vp,
                    d->d_gdn_o, B, d->gdn_hv, d->gdn_hd, gdn_scale, st);
            }
            if (d->debug_on) {
                cudaMemcpyAsync(d->d_dbg_gdn_o[li], d->d_gdn_o, (size_t) B * d->gdn_hv * d->gdn_hd * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
            ds2_launch_rmsnorm_mul_sigmoid(d->d_gdn_o, static_cast<const float *>(L.gdn_norm.data), d->d_gdn_z,
                d->d_gdn_og, B, d->gdn_hv, d->gdn_hd, eps, st);
            lin(d->d_gdn_og, L.gdn_out, nullptr, nullptr, 1.0f, d->d_go, B, false, false);

            // CLSM gate
            lin(d->d_qsa_stats, L.clsm_gate_s_down_w, static_cast<const float *>(L.clsm_gate_s_down_b.data),
                nullptr, 1.0f, d->d_clsm_s, B, false, false);
            lin(d->d_hn_conv, L.clsm_gate_h_down, nullptr, nullptr, 1.0f, d->d_clsm_h, B, false, false);
            ds2_launch_clsm_gate_lat(d->d_clsm_h, d->d_clsm_s, d->d_clsm_lat, B, d->clsm_rank, st);
            lin(d->d_clsm_lat, L.clsm_gate_up, nullptr, nullptr, 1.0f, d->d_clsm_dyn, B, false, false);
            ds2_launch_clsm_gate_apply(d->d_clsm_dyn, nullptr, static_cast<const float *>(L.clsm_gate_base_scale.data),
                L.clsm_gate_up, d->d_go, d->d_ao, B, d->clsm_rank, H, st);
            if (!chk(li == 2 ? "L2.gdn" : li == 3 ? "L3.gdn" : "L4.gdn")) return false;
        }

        // 2C. Attn-Conv Finish + Post-Attn Norm + Dense SwiGLU MLP + MLP-Conv Finish
        ds2_launch_dflash_conv2_finish(d->d_ao, d->d_dyn_c, static_cast<const float *>(L.attn_conv_base.data),
            d->d_res_mlp, d->d_h, B, H, d->group_size, st);
        ds2_launch_rmsnorm(d->d_h, static_cast<const float *>(L.ffn_norm.data), d->d_hn, B, H, eps, false, nullptr, false, st);
        cudaMemcpyAsync(d->d_res_mlp, d->d_h, (size_t) B * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lin(d->d_hn, L.ffn_conv_proj, nullptr, nullptr, 1.0f, d->d_dyn_c, B, false, false);
        ds2_launch_dflash_conv2_prep(d->d_hn, static_cast<const float *>(L.ffn_conv_base.data), d->d_dyn_c,
            nullptr, d->d_hn_conv, d->d_h_q_in, d->d_h_kv_in, B, H, d->group_size, st);
        lin(d->d_hn_conv, L.ffn_gate, nullptr, nullptr, 1.0f, d->d_mg, B, false, false);
        lin(d->d_hn_conv, L.ffn_up,   nullptr, nullptr, 1.0f, d->d_mu, B, false, false);
        ds2_launch_silu_mul(d->d_mg, d->d_mu, d->d_mg, B * d->dense_ff, st);
        lin(d->d_mg, L.ffn_down, nullptr, nullptr, 1.0f, d->d_mo, B, false, false);
        ds2_launch_dflash_conv2_finish(d->d_mo, d->d_dyn_c, static_cast<const float *>(L.ffn_conv_base.data),
            d->d_res_mlp, d->d_h, B, H, d->group_size, st);

        if (d->debug_on) {
            cudaMemcpyAsync(d->d_dbg_blk_h[li], d->d_h, (size_t) B * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        if (!chk(li == 0 ? "L0.mlp" : li == 1 ? "L1.mlp" : li == 2 ? "L2.mlp" : li == 3 ? "L3.mlp" : "L4.mlp")) return false;

        // 2D. Inter-layer QSP-Bridge hop (L0..L3)
        if (li < d->n_layers - 1) {
            const auto & hp = d->Hops[li];
            ds2_launch_rmsnorm(d->d_h, static_cast<const float *>(hp.read_norm.data), d->d_hq_n, n_snd, H, eps, false, nullptr, false, st);
            lin(d->d_hq_n, hp.read_gate, nullptr, nullptr, 1.0f, d->d_rg, n_snd, false, false);
            lin(d->d_hq_n, hp.read_down, nullptr, nullptr, 1.0f, d->d_rd, n_snd, false, false);
            ds2_launch_silu_mul(d->d_rg, d->d_rd, d->d_rg, n_snd * d->qsp_rank, st);
            cudaMemcpyAsync(d->d_hq, d->d_hq_n, (size_t) n_snd * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
            lin(d->d_rg, hp.read_up, nullptr, nullptr, d->h_read_res_scales[li], d->d_hq, n_snd, false, true);

            lin(d->d_hq, d->lm_core_w, nullptr, nullptr, 1.0f, d->d_l_core, n_snd, false, false);
            lin(d->d_hq, hp.cluster_router, nullptr, nullptr, 1.0f, d->d_c_logits, n_snd, false, false);
            ds2_launch_qsp_top_clusters(d->d_c_logits, d->d_qsp_cluster_tok_ids, d->d_qsp_cluster_is_novel,
                d->d_dyn_ids, d->d_dyn_nov, n_snd, d->qsp_num_clusters, d->qsp_cluster_cap, d->qsp_top_clusters, st);
            ds2_launch_qsp_dyn_logits(d->d_hq, d->lm_head_ptr, d->lm_head_fmt, d->lm_head_row_bytes,
                d->d_dyn_ids, d->d_dyn_nov, d->d_l_dyn, n_snd, H, K_dyn, st);
            ds2_launch_qsp_softmax(d->d_l_core, d->d_l_dyn, d->d_p_core, d->d_p_dyn,
                n_snd, d->qsp_core_k, K_dyn, d->h_raw_inv_temp[li], st);
            lin(d->d_p_core, d->emb_core_w_T, nullptr, nullptr, 1.0f, d->d_e_pred, n_snd, false, false);
            ds2_launch_qsp_dyn_embed(d->d_p_dyn, d->d_dyn_ids, d->embed_ptr, d->embed_fmt, d->embed_row_bytes,
                d->d_e_pred, n_snd, H, K_dyn, st);

            // Assemble e_in_7 = [raw_ea, e_pred]
            cudaMemcpyAsync(d->d_e_in_7, d->d_raw_ea, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
            cudaMemcpyAsync(d->d_e_in_7 + H, d->d_e_pred, (size_t) n_snd * H * sizeof(float), cudaMemcpyDeviceToDevice, st);

            ds2_launch_rmsnorm(d->d_e_in_7, static_cast<const float *>(hp.emb_norm.data),   d->d_en_7, B, H, eps, false, nullptr, false, st);
            ds2_launch_rmsnorm(d->d_h,      static_cast<const float *>(hp.state_norm.data), d->d_hn_7, B, H, eps, false, nullptr, false, st);

            lin(d->d_hn_7, d->qsp_pfx_q,  nullptr, nullptr, 1.0f, d->d_qp,  B, false, false);
            lin(d->d_hn_7, d->qsp_gate_q, nullptr, nullptr, 1.0f, d->d_gqp, B, false, false);
            lin(d->d_hn_7, hp.ctx_mod,    nullptr, nullptr, 1.0f, d->d_cxp, B, false, false);

            lin(d->d_en_7, d->qsp_pfx_k,  nullptr, nullptr, 1.0f, d->d_kp,   B, false, false);
            lin(d->d_en_7, d->qsp_pfx_v,  nullptr, nullptr, 1.0f, d->d_vp,   B, false, false);
            lin(d->d_en_7, d->qsp_adj_v,  nullptr, nullptr, 1.0f, d->d_adjp, B, false, false);
            lin(d->d_en_7, d->qsp_gate_e, nullptr, nullptr, 1.0f, d->d_gep,  B, false, false);
            lin(d->d_en_7, hp.steer_e,    nullptr, nullptr, 1.0f, d->d_elat, B, false, false);

            const float * g_bias = static_cast<const float *>(d->qsp_gate_biases.data) + (size_t) li * sp;
            const float * rec_bias = (li > 0) ? (static_cast<const float *>(d->qsp_rec_gate_biases.data) + (size_t) (li - 1) * sp) : nullptr;
            ds2_launch_qsp_spine(d->d_qp, d->d_kp, d->d_vp, d->d_adjp, d->d_gqp, d->d_gep, d->d_cxp,
                g_bias, rec_bias, has_u ? d->d_u_spine : nullptr, d->d_u_next, d->d_u_mod,
                B, d->qsp_nh, sp / d->qsp_nh, has_u, st);
            cudaMemcpyAsync(d->d_u_spine, d->d_u_next, (size_t) B * sp * sizeof(float), cudaMemcpyDeviceToDevice, st);
            has_u = true;

            lin(d->d_u_mod, hp.write_proj, nullptr, nullptr, 1.0f, d->d_wproj, B, false, false);
            ds2_launch_qsp_writeback(d->d_h, d->d_wproj, d->d_all_ctx_deltas + (size_t) (li + 1) * H,
                d->h_write_scales[li], B, H, vp, st);
            ds2_launch_rmsnorm(d->d_h, static_cast<const float *>(d->L[li + 1].attn_norm.data), d->d_hn, B, H, eps, false, nullptr, false, st);

            ds2_launch_concat2(d->d_elat, d->d_u_next, d->d_steer_in, B, sp, sp, st);
            lin(d->d_steer_in, hp.steer_out, nullptr, nullptr, d->h_steer_scales[li], d->d_q_steer, B, false, false);
            has_steer = true;

            if (d->debug_on) {
                cudaMemcpyAsync(d->d_dbg_hop_e[li], d->d_e_pred,  (size_t) n_snd * H * sizeof(float), cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d->d_dbg_hop_u[li], d->d_u_next,  (size_t) B * sp * sizeof(float),    cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(d->d_dbg_hop_s[li], d->d_q_steer, (size_t) B * H * sizeof(float),     cudaMemcpyDeviceToDevice, st);
            }
            if (!chk(li == 0 ? "H0" : li == 1 ? "H1" : li == 2 ? "H2" : "H3")) return false;
        } else {
            ds2_launch_rmsnorm(d->d_h, static_cast<const float *>(d->output_norm.data), d->d_hn, B, H, eps, false, nullptr, false, st);
        }
    }

    // 3. Pass-1 full-vocab logits & top-K shortlist
    lin_raw(d->d_hn, d->lm_head_p1_ptr, d->lm_head_p1_fmt, d->lm_head_p1_row_bytes, H, d->V,
        nullptr, nullptr, 1.0f, d->d_p1_logits, B, false, false);
    if (!chk("p1_logits")) return false;
    if (d->d_topk_scratch != nullptr && d->V > 1024) {
        ggml_cuda_top_k_radix_scratch(d->d_p1_logits, d->d_cand_ids, d->V, B, d->k_cand, st, d->d_topk_scratch);
    } else {
        ds2_launch_pass1_topk(d->d_p1_logits, d->d_cand_ids, d->d_topk_tmp_v, d->d_topk_tmp_i, B, d->V, d->k_cand, st);
    }
    if (!chk("p1_topk")) return false;

    // 4. 7-step CausalTailCorrector
    cudaMemcpyAsync(d->d_cur_tok, d->d_anc_tok_buf, sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    for (int s = 0; s < B; ++s) {
        ds2_launch_tail_prepare_step(d->d_cur_tok, d->d_e_in_7, d->d_u_spine,
            d->embed_ptr, d->embed_fmt, d->embed_row_bytes,
            d->lm_head_ptr, d->lm_head_fmt, d->lm_head_row_bytes,
            static_cast<const float *>(d->qsp_innov_norm.data),
            static_cast<const float *>(d->qsp_spine_norm.data),
            d->d_tail_e, d->d_tail_w, d->d_tail_in_cat,
            s, H, sp, eps, st);
        lin(d->d_tail_in_cat, d->qsp_innov_down, nullptr, nullptr, 1.0f, d->d_tail_in_lat, 1, true, false);
        cudaMemcpyAsync(d->d_tail_h_base, d->d_hn + (size_t) s * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lin(d->d_tail_in_lat, d->qsp_innov_up, nullptr, nullptr, 1.0f, d->d_tail_h_base, 1, false, true);

        ds2_launch_rmsnorm(d->d_tail_h_base, static_cast<const float *>(d->tail_h_norm.data),     d->d_tail_hn, 1, H, eps, false, nullptr, false, st);
        ds2_launch_rmsnorm(d->d_tail_e,      static_cast<const float *>(d->tail_embed_norm.data), d->d_tail_en, 1, H, eps, false, nullptr, false, st);
        ds2_launch_rmsnorm(d->d_tail_w,      static_cast<const float *>(d->tail_lm_norm.data),    d->d_tail_wn, 1, H, eps, false, nullptr, false, st);
        ds2_launch_concat3(d->d_tail_hn, d->d_tail_en, d->d_tail_wn, d->d_tail_cat3, 1, H, H, H, st);
        lin(d->d_tail_cat3, d->tail_gate, nullptr, nullptr, 1.0f, d->d_tail_g, 1, false, false);
        lin(d->d_tail_cat3, d->tail_up,   nullptr, nullptr, 1.0f, d->d_tail_u, 1, false, false);
        ds2_launch_silu_mul(d->d_tail_g, d->d_tail_u, d->d_tail_g, d->tail_ff, st);
        cudaMemcpyAsync(d->d_tail_m, d->d_tail_h_base, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lin(d->d_tail_g, d->tail_down, nullptr, nullptr, 1.0f, d->d_tail_m, 1, false, true);

        ds2_launch_rmsnorm(d->d_tail_m, static_cast<const float *>(d->tail_pfx_norm.data), d->d_tail_mn, 1, H, eps, false, nullptr, false, st);
        lin(d->d_tail_mn, d->tail_pfx_q, nullptr, nullptr, 1.0f, d->d_tail_q, 1, false, false);
        lin(d->d_tail_mn, d->tail_pfx_k, nullptr, nullptr, 1.0f, d->d_tail_k, 1, false, false);
        lin(d->d_tail_mn, d->tail_pfx_v, nullptr, nullptr, 1.0f, d->d_tail_v, 1, false, false);
        ds2_launch_tail_attn_step(d->d_tail_q, d->d_tail_k, d->d_tail_v, d->d_tail_kc, d->d_tail_vc, d->d_tail_ao,
            s, B, d->tail_nh, H / d->tail_nh, st);
        cudaMemcpyAsync(d->d_tail_hfin, d->d_tail_m, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
        lin(d->d_tail_ao, d->tail_pfx_o, nullptr, nullptr, 1.0f, d->d_tail_hfin, 1, false, true);

        ds2_launch_tail_rescore_argmax(d->d_tail_hfin, d->d_cand_ids + (size_t) s * d->k_cand,
            d->lm_head_ptr, d->lm_head_fmt, d->lm_head_row_bytes,
            d->d_tail_cand_logits + (size_t) s * d->k_cand, d->d_cur_tok,
            d->d_out_toks + s, d->d_out_probs + s, H, d->k_cand, st,
            d->dp4a_on ? d->d_x_q8 : nullptr);
        if (!chk("tail_step")) return false;
    }

    cudaEventRecord(d->ev_t1, st);
    if (out_toks) (void) cudaMemcpyAsync(out_toks, d->d_out_toks, (size_t) B * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (out_probs) (void) cudaMemcpyAsync(out_probs, d->d_out_probs, (size_t) B * sizeof(float), cudaMemcpyDeviceToHost, st);
    const cudaError_t sync_err = cudaStreamSynchronize(st);
    if (sync_err != cudaSuccess) {
        fprintf(stderr, "dspine2 draft cudaStreamSynchronize error: %s\n", cudaGetErrorString(sync_err));
        return false;
    }
    cudaEventElapsedTime(&d->last_ms, d->ev_t0, d->ev_t1);
    return true;
}

bool ggml_backend_cuda_dspine2_debug_dump(ggml_cuda_dspine2 * d,
                                          const char * name,
                                          float * dst_f32,
                                          int32_t * dst_i32,
                                          size_t max_elems) {
    if (!d || !name) return false;
    const std::string s(name);
    const size_t B = (size_t) d->B, H = (size_t) d->H, ns = B - 1, sp = (size_t) d->qsp_spine_dim;
    const float * fp = nullptr;
    const int32_t * ip = nullptr;
    size_t n = 0;

    if (s == "h_entry")         { if (!d->debug_on) return false; fp = d->d_h_entry_dbg;  n = B * H; }
    else if (s == "hn_entry")   { if (!d->debug_on) return false; fp = d->d_hn_entry_dbg; n = B * H; }
    else if (s == "all_ctx_deltas") { fp = d->d_all_ctx_deltas; n = (size_t) d->n_layers * H; }
    else if (s == "h_raw")      { fp = d->d_hn;           n = B * H; }
    else if (s == "p1_cand_ids"){ ip = d->d_cand_ids;     n = B * (size_t) d->k_cand; }
    else if (s == "tail_cand_logits") { fp = d->d_tail_cand_logits; n = B * (size_t) d->k_cand; }
    else if (s == "out_toks")   { ip = d->d_out_toks;     n = B; }
    else if (s.rfind("blk.", 0) == 0 && s.size() >= 11) {
        const int li = s[4] - '0';
        if (li >= 0 && li < 5) {
            if (s.find(".h_out") != std::string::npos) { fp = d->d_dbg_blk_h[li]; n = B * H; }
            else if (s.find(".gdn_o_pre_norm") != std::string::npos && li >= 2) { fp = d->d_dbg_gdn_o[li]; n = B * (size_t) d->gdn_hv * d->gdn_hd; }
        }
    } else if (s.rfind("qsp.hop.", 0) == 0 && s.size() >= 14) {
        const int hop = s[8] - '0';
        if (hop >= 0 && hop < 4) {
            if (s.find(".e_pred") != std::string::npos)  { fp = d->d_dbg_hop_e[hop]; n = ns * H; }
            else if (s.find(".u_next") != std::string::npos) { fp = d->d_dbg_hop_u[hop]; n = B * sp; }
            else if (s.find(".q_steer") != std::string::npos){ fp = d->d_dbg_hop_s[hop]; n = B * H; }
        }
    }
    if (n == 0 || n > max_elems) return false;
    cudaSetDevice(d->device);
    if (fp && dst_f32) return cudaMemcpy(dst_f32, fp, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    if (ip && dst_i32) return cudaMemcpy(dst_i32, ip, n * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
    return false;
}

static bool ds2_ensure_peer_access(ggml_cuda_dspine2 * d, int peer_dev) {
    if (peer_dev < 0 || peer_dev == d->device) return true;
    if (d->peer_checked_dev == peer_dev) return d->peer_p2p_ok;
    d->peer_checked_dev = peer_dev;
#if defined(GGML_USE_HIP)
    // On RDNA3 / non-P2P ROCm hosts (e.g. X399 PCIe 3.0 x16), NEVER probe/enable P2P
    // unless explicitly opted in via GGML_CUDA_P2P=1; always default to host-pinned bounce staging.
    const char * p2p_env = getenv("GGML_CUDA_P2P");
    if (!p2p_env || atoi(p2p_env) == 0) {
        d->peer_p2p_ok = false;
        fprintf(stderr, "dspine2: using host-pinned peer staging (dev %d <- dev %d)\n", d->device, peer_dev);
        return false;
    }
    int can = 0;
    (void) hipDeviceCanAccessPeer(&can, d->device, peer_dev);
    if (can) {
        (void) hipSetDevice(d->device);
        hipError_t e = hipDeviceEnablePeerAccess(peer_dev, 0);
        if (e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled) {
            if (e == hipErrorPeerAccessAlreadyEnabled) (void) hipGetLastError();
            d->peer_p2p_ok = true;
            fprintf(stderr, "dspine2: P2P direct access enabled (dev %d -> dev %d)\n", d->device, peer_dev);
            return true;
        }
        (void) hipGetLastError();
    }
    d->peer_p2p_ok = false;
    fprintf(stderr, "dspine2: P2P unavailable (dev %d -> dev %d), using host-pinned peer staging\n", d->device, peer_dev);
    return false;
#else
    int can = 0;
    (void) cudaDeviceCanAccessPeer(&can, d->device, peer_dev);
    if (can) {
        (void) cudaSetDevice(d->device);
        cudaError_t e = cudaDeviceEnablePeerAccess(peer_dev, 0);
        if (e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled) {
            if (e == cudaErrorPeerAccessAlreadyEnabled) (void) cudaGetLastError();
            d->peer_p2p_ok = true;
            return true;
        }
        (void) cudaGetLastError();
    }
    d->peer_p2p_ok = false;
    return false;
#endif
}

void ggml_backend_cuda_dspine2_state_buffers(ggml_cuda_dspine2 * d,
                                             int32_t ** sink_slots_5,
                                             int32_t ** sink_cnts_5,
                                             int32_t ** sink_step_tag_5) {
    if (!d) return;
    for (int i = 0; i < 5; ++i) {
        if (sink_slots_5)    sink_slots_5[i]    = d->d_sink_slots[i];
        if (sink_cnts_5)     sink_cnts_5[i]     = d->d_sink_cnts[i];
        if (sink_step_tag_5) sink_step_tag_5[i] = d->d_sink_step_tags[i];
    }
}

void ggml_backend_cuda_dspine2_reset_state(ggml_cuda_dspine2 * d) {
    if (!d) return;
    (void) cudaSetDevice(d->device);
    const size_t H = (size_t) d->H;
    (void) cudaMemsetAsync(d->d_state_h_prev,   0, H * sizeof(float), d->stream);
    (void) cudaMemsetAsync(d->d_state_aux_prev, 0, 5 * H * sizeof(float), d->stream);
    (void) cudaMemsetAsync(d->d_state_bnd[0],   0, 3 * H * sizeof(float), d->stream);
    (void) cudaMemsetAsync(d->d_state_bnd[1],   0, 3 * H * sizeof(float), d->stream);
    (void) cudaMemsetAsync(d->d_state_bnd_valid, 0, 16, d->stream);
    for (int i = 0; i < 5; ++i) {
        (void) cudaMemsetAsync(d->d_state_qsa_cnts[i], 0, sizeof(int32_t), d->stream);
        (void) cudaMemsetAsync(d->d_sink_step_tags[i], 0, sizeof(int32_t), d->stream);
    }
}

void ggml_backend_cuda_dspine2_commit_step(ggml_cuda_dspine2 * d,
                                           bool is_extend,
                                           int32_t commit_len,
                                           int32_t seq_len,
                                           const float * d_embd_dev, int32_t embd_rows,
                                           const float * const d_aux_dev[5], int32_t aux_rows,
                                           const float * const d_gdn_dev[2], int32_t gdn_rows,
                                           const int32_t n_kv_used[5]) {
    if (!d) return;
    (void) cudaSetDevice(d->device);
    cudaStream_t st = d->stream;
    const int H = d->H;
    if (d_embd_dev && embd_rows > 0) {
        const int32_t r = is_extend ? (embd_rows - 1) : std::max(0, std::min(commit_len - 1, embd_rows - 1));
        (void) cudaMemcpyAsync(d->d_state_h_prev, d_embd_dev + (size_t) r * H,
                               (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }
    if (d_aux_dev && aux_rows > 0) {
        const int32_t r = is_extend ? (aux_rows - 1) : std::max(0, std::min(commit_len - 1, aux_rows - 1));
        for (int t = 0; t < 5; ++t) {
            if (d_aux_dev[t]) {
                (void) cudaMemcpyAsync(d->d_state_aux_prev + (size_t) t * H,
                                       d_aux_dev[t] + (size_t) r * H,
                                       (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, st);
            }
        }
    }
    if (d_gdn_dev && gdn_rows > 0) {
        for (int g = 0; g < 2; ++g) {
            if (d_gdn_dev[g]) {
                ds2_launch_commit_bnd(d_gdn_dev[g], gdn_rows, d->d_state_bnd[g], d->d_state_bnd_valid,
                                      is_extend, commit_len, seq_len, H, g == 1, st);
            }
        }
    }
    for (int i = 0; i < 5; ++i) {
        const int32_t nk = n_kv_used ? n_kv_used[i] : 0;
        ds2_launch_commit_qsa(d->d_sink_slots[i], d->d_sink_cnts[i], d->d_sink_step_tags[i],
                              d->d_state_qsa_slots[i], d->d_state_qsa_cnts[i],
                              is_extend, commit_len, nk,
                              ggml_cuda_dspine2::DS2_MAX_VER, ggml_cuda_dspine2::DS2_K_SEL, st);
    }
}

bool ggml_backend_cuda_dspine2_draft_state(ggml_cuda_dspine2 * d,
                                           int32_t anc_tok,
                                           int64_t anc_pos,
                                           int32_t valid_prev,
                                           const ggml_cuda_dspine2_kv_desc * const qsa_kv[5],
                                           const ggml_cuda_dspine2_gdn_desc * const gdn_ssm[2],
                                           const int32_t gdn_cell[2],
                                           int32_t * out_toks,
                                           float * out_probs) {
    if (!d || !qsa_kv || !gdn_ssm || !gdn_cell) return false;
    (void) cudaSetDevice(d->device);

    ggml_cuda_dspine2_kv_desc kv_loc[5];
    ggml_cuda_dspine2_gdn_desc gdn_loc[2];
    for (int i = 0; i < 5; ++i) kv_loc[i] = *qsa_kv[i];
    for (int g = 0; g < 2; ++g) gdn_loc[g] = *gdn_ssm[g];

    int pdev = -1;
    for (int i = 0; i < 5; ++i) if (kv_loc[i].peer_k_data && kv_loc[i].peer_dev >= 0 && kv_loc[i].peer_dev != d->device) pdev = kv_loc[i].peer_dev;
    if (pdev < 0) for (int g = 0; g < 2; ++g) if (gdn_loc[g].peer_s_data && gdn_loc[g].peer_dev >= 0 && gdn_loc[g].peer_dev != d->device) pdev = gdn_loc[g].peer_dev;

    if (pdev >= 0 && !ds2_ensure_peer_access(d, pdev)) {
        // Safe 3-phase host-pinned bounce staging (zero P2P / hipMemcpyPeer calls):
        //   1. GPU 0 -> host-pinned: selected QSA slot lists + counts
        //   2. GPU 1 -> host-pinned: active GDN cells + gathered QSA peer K/V rows (on peer_stream)
        //   3. host-pinned -> GPU 0: async H2D into staging buffers on d->stream
        const size_t gbytes = (size_t) gdn_loc[0].n_hv * gdn_loc[0].head_dim * gdn_loc[0].head_dim * sizeof(float);
        if (d->peer_gdn_stage_bytes < gbytes) {
            for (int g = 0; g < 2; ++g) {
                (void) cudaMalloc(&d->d_peer_gdn_stage[g], gbytes);
                d->track(d->d_peer_gdn_stage[g]);
                (void) cudaHostAlloc(&d->h_peer_gdn_bounce[g], gbytes, 0);
                d->host_pinned_ptrs.push_back(d->h_peer_gdn_bounce[g]);
            }
            d->peer_gdn_stage_bytes = gbytes;
        }
        const size_t k_tot = (size_t) ggml_cuda_dspine2::DS2_K_SEL * kv_loc[0].k_row_bytes;
        const size_t v_tot = (size_t) ggml_cuda_dspine2::DS2_K_SEL * kv_loc[0].v_row_bytes;
        if (d->peer_qsa_k_bytes < k_tot || d->peer_qsa_v_bytes < v_tot) {
            d->peer_owned_dev = pdev;
            (void) cudaSetDevice(pdev);
            if (!d->peer_stream) {
                (void) cudaStreamCreateWithFlags(&d->peer_stream, cudaStreamNonBlocking);
            }
            for (int i = 0; i < 5; ++i) {
                (void) cudaMalloc(&d->d_peer_qsa_k_rem[i], k_tot); d->peer_owned_ptrs.push_back(d->d_peer_qsa_k_rem[i]);
                (void) cudaMalloc(&d->d_peer_qsa_v_rem[i], v_tot); d->peer_owned_ptrs.push_back(d->d_peer_qsa_v_rem[i]);
                (void) cudaMalloc(&d->d_peer_slots_rem[i], ggml_cuda_dspine2::DS2_K_SEL * sizeof(int32_t)); d->peer_owned_ptrs.push_back(d->d_peer_slots_rem[i]);
                (void) cudaMalloc(&d->d_peer_cnt_rem[i], sizeof(int32_t)); d->peer_owned_ptrs.push_back(d->d_peer_cnt_rem[i]);
            }
            (void) cudaSetDevice(d->device);
            for (int i = 0; i < 5; ++i) {
                (void) cudaMalloc(&d->d_peer_qsa_k_stage[i], k_tot); d->track(d->d_peer_qsa_k_stage[i]);
                (void) cudaMalloc(&d->d_peer_qsa_v_stage[i], v_tot); d->track(d->d_peer_qsa_v_stage[i]);
                (void) cudaHostAlloc(&d->h_peer_qsa_k_bounce[i], k_tot, 0); d->host_pinned_ptrs.push_back(d->h_peer_qsa_k_bounce[i]);
                (void) cudaHostAlloc(&d->h_peer_qsa_v_bounce[i], v_tot, 0); d->host_pinned_ptrs.push_back(d->h_peer_qsa_v_bounce[i]);
                (void) cudaHostAlloc(&d->h_peer_slots_bounce[i], ggml_cuda_dspine2::DS2_K_SEL * sizeof(int32_t), 0); d->host_pinned_ptrs.push_back(d->h_peer_slots_bounce[i]);
            }
            if (!d->h_peer_cnt_bounce) {
                (void) cudaHostAlloc(&d->h_peer_cnt_bounce, 5 * sizeof(int32_t), 0);
                d->host_pinned_ptrs.push_back(d->h_peer_cnt_bounce);
            }
            d->peer_qsa_k_bytes = k_tot;
            d->peer_qsa_v_bytes = v_tot;
        }

        // Phase 1 (GPU 0 -> host-pinned): QSA selected slots + counts
        for (int i = 0; i < 5; ++i) {
            if (!kv_loc[i].peer_k_data) continue;
            (void) cudaMemcpyAsync(d->h_peer_slots_bounce[i], d->d_state_qsa_slots[i],
                                   ggml_cuda_dspine2::DS2_K_SEL * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, d->stream);
            (void) cudaMemcpyAsync(&d->h_peer_cnt_bounce[i], d->d_state_qsa_cnts[i],
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, d->stream);
        }
        (void) cudaStreamSynchronize(d->stream);

        // Phase 2 (GPU 1 -> host-pinned on peer_stream): GDN active cell + gathered QSA rows
        int32_t cnt_arr[5] = {};
        (void) cudaSetDevice(pdev);
        for (int g = 0; g < 2; ++g) {
            if (gdn_loc[g].peer_s_data && gdn_cell[g] >= 0) {
                const float * src = static_cast<const float *>(gdn_loc[g].peer_s_data)
                                  + (size_t) gdn_cell[g] * gdn_loc[g].cell_stride_f32;
                (void) cudaMemcpyAsync(d->h_peer_gdn_bounce[g], src, gbytes,
                                       cudaMemcpyDeviceToHost, d->peer_stream);
            }
        }
        for (int i = 0; i < 5; ++i) {
            if (!kv_loc[i].peer_k_data) continue;
            const int32_t cnt = std::max(0, std::min(d->h_peer_cnt_bounce[i], ggml_cuda_dspine2::DS2_K_SEL));
            cnt_arr[i] = cnt;
            if (cnt > 0) {
                (void) cudaMemcpyAsync(d->d_peer_slots_rem[i], d->h_peer_slots_bounce[i],
                                       (size_t) cnt * sizeof(int32_t), cudaMemcpyHostToDevice, d->peer_stream);
                (void) cudaMemcpyAsync(d->d_peer_cnt_rem[i], &d->h_peer_cnt_bounce[i],
                                       sizeof(int32_t), cudaMemcpyHostToDevice, d->peer_stream);
                ds2_launch_gather_peer_kv(kv_loc[i].peer_k_data, kv_loc[i].peer_v_data,
                    kv_loc[i].k_row_bytes, kv_loc[i].v_row_bytes,
                    d->d_peer_slots_rem[i], d->d_peer_cnt_rem[i],
                    kv_loc[i].n_cells, cnt,
                    d->d_peer_qsa_k_rem[i], d->d_peer_qsa_v_rem[i], d->peer_stream);
                (void) cudaMemcpyAsync(d->h_peer_qsa_k_bounce[i], d->d_peer_qsa_k_rem[i],
                                       (size_t) cnt * kv_loc[i].k_row_bytes, cudaMemcpyDeviceToHost, d->peer_stream);
                (void) cudaMemcpyAsync(d->h_peer_qsa_v_bounce[i], d->d_peer_qsa_v_rem[i],
                                       (size_t) cnt * kv_loc[i].v_row_bytes, cudaMemcpyDeviceToHost, d->peer_stream);
            }
        }
        (void) cudaStreamSynchronize(d->peer_stream);

        // Phase 3 (host-pinned -> GPU 0 on d->stream): upload staged GDN & QSA peer data
        (void) cudaSetDevice(d->device);
        for (int g = 0; g < 2; ++g) {
            if (gdn_loc[g].peer_s_data && gdn_cell[g] >= 0) {
                (void) cudaMemcpyAsync(d->d_peer_gdn_stage[g], d->h_peer_gdn_bounce[g], gbytes,
                                       cudaMemcpyHostToDevice, d->stream);
                gdn_loc[g].peer_s_data = d->d_peer_gdn_stage[g];
                gdn_loc[g].peer_dev = -2;
            }
        }
        for (int i = 0; i < 5; ++i) {
            if (!kv_loc[i].peer_k_data) continue;
            const int32_t cnt = cnt_arr[i];
            if (cnt > 0) {
                (void) cudaMemcpyAsync(d->d_peer_qsa_k_stage[i], d->h_peer_qsa_k_bounce[i],
                                       (size_t) cnt * kv_loc[i].k_row_bytes, cudaMemcpyHostToDevice, d->stream);
                (void) cudaMemcpyAsync(d->d_peer_qsa_v_stage[i], d->h_peer_qsa_v_bounce[i],
                                       (size_t) cnt * kv_loc[i].v_row_bytes, cudaMemcpyHostToDevice, d->stream);
            }
            kv_loc[i].peer_k_data = d->d_peer_qsa_k_stage[i];
            kv_loc[i].peer_v_data = d->d_peer_qsa_v_stage[i];
            kv_loc[i].peer_dev = -2;
        }
    }

    ggml_cuda_dspine2_step_in in = {};
    in.anc_tok    = anc_tok;
    in.anc_pos    = anc_pos;
    in.valid_prev = valid_prev;
    in.d_h_prev   = d->d_state_h_prev;
    in.d_aux_prev = d->d_state_aux_prev;
    for (int i = 0; i < 5; ++i) {
        in.d_qsa_sel_slots[i] = d->d_state_qsa_slots[i];
        in.d_qsa_sel_cnts[i]  = d->d_state_qsa_cnts[i];
        in.qsa_kv[i]          = &kv_loc[i];
    }
    for (int g = 0; g < 2; ++g) {
        in.gdn_ssm[g]    = &gdn_loc[g];
        in.gdn_cell[g]   = gdn_cell[g];
        in.d_gdn_bnd_x[g]= d->d_state_bnd[g];
    }
    in.d_gdn_bnd_valid = d->d_state_bnd_valid;
    return ggml_backend_cuda_dspine2_draft(d, &in, out_toks, out_probs);
}
