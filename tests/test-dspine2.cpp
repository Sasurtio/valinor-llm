// test-dspine2.cpp - Stage-by-stage GPU vs CPU Python oracle verifier & latency microbench
// for the native RDNA3/CUDA Qwen4-35B-A3B DSpine2-b8 engine.
//
// Usage:
//   GGML_CUDA_DSPINE2_DEBUG=1 test-dspine2 <gguf_path> <fixture.bin> [--iters 50]

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-cuda/dspine2.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct fixture_tensor {
    std::string name;
    uint32_t dtype = 0; // 0=f32, 1=i32, 2=i64, 3=u8
    std::vector<uint32_t> shape;
    std::vector<uint8_t> data;
    size_t numel() const {
        size_t n = 1;
        for (uint32_t s : shape) n *= s;
        return n;
    }
    const float *   f32() const { return reinterpret_cast<const float *>(data.data()); }
    const int32_t * i32() const { return reinterpret_cast<const int32_t *>(data.data()); }
    const int64_t * i64() const { return reinterpret_cast<const int64_t *>(data.data()); }
    const uint8_t * u8()  const { return data.data(); }
};

static bool load_fixture(const char * path, std::map<std::string, fixture_tensor> & out) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open fixture %s\n", path); return false; }
    char magic[4] = {};
    uint32_t ver = 0, n_t = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "DS2F", 4) != 0 ||
            fread(&ver, 4, 1, f) != 1 || fread(&n_t, 4, 1, f) != 1) {
        fclose(f); return false;
    }
    for (uint32_t i = 0; i < n_t; ++i) {
        fixture_tensor t;
        uint32_t nlen = 0, ndim = 0;
        if (fread(&nlen, 4, 1, f) != 1) { fclose(f); return false; }
        t.name.resize(nlen);
        if (fread(&t.name[0], 1, nlen, f) != nlen) { fclose(f); return false; }
        if (fread(&t.dtype, 4, 1, f) != 1 || fread(&ndim, 4, 1, f) != 1) { fclose(f); return false; }
        t.shape.resize(ndim);
        size_t n = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            if (fread(&t.shape[d], 4, 1, f) != 1) { fclose(f); return false; }
            n *= t.shape[d];
        }
        const size_t esz = (t.dtype == 2) ? 8 : (t.dtype == 3) ? 1 : 4;
        t.data.resize(n * esz);
        if (fread(t.data.data(), 1, t.data.size(), f) != t.data.size()) { fclose(f); return false; }
        out[t.name] = std::move(t);
    }
    fclose(f);
    return true;
}

static void compare_f32(const char * name, const float * got, const float * exp, size_t n,
                        double & min_cos, double & worst_max) {
    double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = got[i], b = exp[i];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const double e = fabs(a - b);
        if (e > max_err) max_err = e;
    }
    const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : (max_err == 0.0 ? 1.0 : 0.0);
    if (cos_v < min_cos) min_cos = cos_v;
    if (max_err > worst_max) worst_max = max_err;
    printf("  %-26s n=%6zu  cos=%.6f  max_err=%.6e\n", name, n, cos_v, max_err);
}


static float ds2_hash_f(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return ((float) (int32_t) x) * (0.05f / 2147483648.0f);
}

struct ds2_q8_0_blk { ggml_fp16_t d; int8_t qs[32]; };
static_assert(sizeof(ds2_q8_0_blk) == 34, "unexpected block_q8_0 size");

static void quantize_f32_to_q8_0(const float * src, std::vector<uint8_t> & dst, int64_t rows, int64_t cols) {
    const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, cols);
    dst.resize((size_t) rows * rb);
    const int64_t nb = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const float * sr = src + (size_t) r * cols;
        auto * dr = reinterpret_cast<ds2_q8_0_blk *>(dst.data() + (size_t) r * rb);
        for (int64_t b = 0; b < nb; ++b) {
            const float * x = sr + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, fabsf(x[j]));
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dr[b].d = ggml_fp32_to_fp16(d);
            for (int j = 0; j < 32; ++j) {
                const int v = (int) lroundf(x[j] * id);
                dr[b].qs[j] = (int8_t) std::max(-127, std::min(127, v));
            }
        }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <dspine2.gguf> <fixture.bin> [--iters N] [--v2-head] [--q8-head] [--head-q4]\n", argv[0]);
        return 2;
    }
    const char * gguf_path = argv[1];
    const char * fix_path  = argv[2];
    int iters = 50;
    bool v2_head = false;
    bool q8_head = false;
    int32_t head_q4 = 0;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--v2-head") == 0) v2_head = true;
        else if (strcmp(argv[i], "--q8-head") == 0) q8_head = true;
        else if (strcmp(argv[i], "--head-q4") == 0) head_q4 = 1;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        fprintf(stderr, "no GPU backend found\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    auto fn_init  = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_init_gguf)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_init_gguf"));
    auto fn_free  = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_free)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_free"));
    auto fn_topk  = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_set_topk_cand)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_set_topk_cand"));
    auto fn_draft = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_draft)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_draft"));
    auto fn_dump  = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_debug_dump)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_debug_dump"));
    auto fn_time  = reinterpret_cast<decltype(&ggml_backend_cuda_dspine2_last_timing_ms)>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_dspine2_last_timing_ms"));
    if (!fn_init || !fn_free || !fn_draft || !fn_dump) {
        fprintf(stderr, "dspine2 proc addresses missing on GPU backend\n");
        return 1;
    }

    std::map<std::string, fixture_tensor> fx;
    if (!load_fixture(fix_path, fx)) {
        fprintf(stderr, "failed loading fixture %s\n", fix_path);
        return 1;
    }

    const int64_t V = 248320, H = 2048;
    printf("Building deterministic embed_w / lm_head_w (%lld x %lld, %s, %s, head_q4=%d)...\n",
           (long long) V, (long long) H, v2_head ? "v2-hash" : "v1-sincos", q8_head ? "Q8_0" : "F32", head_q4);
    std::vector<float> embed_w((size_t) V * H), lm_head_w((size_t) V * H);
    if (v2_head) {
        for (int64_t v = 0; v < V; ++v) {
            float * er = embed_w.data() + (size_t) v * H;
            float * lr = lm_head_w.data() + (size_t) v * H;
            const uint32_t base = (uint32_t) (v * H);
            for (int64_t d = 0; d < H; ++d) {
                const uint32_t idx = base + (uint32_t) d;
                er[d] = ds2_hash_f(idx ^ 0x13579BDFu);
                lr[d] = ds2_hash_f(idx ^ 0x2468ACE1u);
            }
        }
    } else {
        for (int64_t v = 0; v < V; ++v) {
            float * er = embed_w.data() + (size_t) v * H;
            float * lr = lm_head_w.data() + (size_t) v * H;
            for (int64_t d = 0; d < H; ++d) {
                er[d] = 0.05f * sinf((float) ((v * 131 + d * 17) % 6283) * 0.001f);
                lr[d] = 0.05f * cosf((float) ((v * 97  + d * 29) % 6283) * 0.001f);
            }
        }
    }

    std::vector<uint8_t> embed_q8, lm_head_q8;
    const void * emb_p = embed_w.data();
    const void * lm_p  = lm_head_w.data();
    int32_t emb_t = GGML_TYPE_F32, lm_t = GGML_TYPE_F32;
    size_t emb_rb = (size_t) H * sizeof(float), lm_rb = (size_t) H * sizeof(float);
    if (q8_head) {
        quantize_f32_to_q8_0(embed_w.data(), embed_q8, V, H);
        quantize_f32_to_q8_0(lm_head_w.data(), lm_head_q8, V, H);
        emb_p = embed_q8.data();
        lm_p  = lm_head_q8.data();
        emb_t = lm_t = GGML_TYPE_Q8_0;
        emb_rb = lm_rb = ggml_row_size(GGML_TYPE_Q8_0, H);
    }

    char err[512] = {};
    auto * ds2 = fn_init(0, gguf_path,
        emb_p, emb_t, emb_rb, false,
        lm_p,  lm_t,  lm_rb,  false,
        head_q4, err, sizeof(err));
    if (!ds2) {
        fprintf(stderr, "init_gguf failed: %s\n", err);
        return 1;
    }
    fn_topk(ds2, 64);

    // Helper: upload a raw byte blob via a temporary ggml tensor on GPU backend
    ggml_init_params gp = { 64 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    auto make_dev_u8 = [&](const std::vector<uint8_t> & src) -> ggml_tensor * {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_I8, (int64_t) src.size());
        return t;
    };
    std::vector<std::pair<ggml_tensor *, const std::vector<uint8_t> *>> uploads;
    auto reg_up = [&](const fixture_tensor & ft) -> ggml_tensor * {
        ggml_tensor * t = make_dev_u8(ft.data);
        uploads.push_back({ t, &ft.data });
        return t;
    };

    ggml_tensor * t_hprev = reg_up(fx.at("h_prev"));
    ggml_tensor * t_aux   = reg_up(fx.at("aux_prev"));
    ggml_tensor * t_bval  = reg_up(fx.at("gdn_bnd_valid"));
    ggml_tensor * t_qk[5], * t_qv[5], * t_qs[5], * t_qc[5];
    for (int i = 0; i < 5; ++i) {
        t_qk[i] = reg_up(fx.at("qsa_k_pool." + std::to_string(i)));
        t_qv[i] = reg_up(fx.at("qsa_v_pool." + std::to_string(i)));
        t_qs[i] = reg_up(fx.at("qsa_sel_slots." + std::to_string(i)));
        t_qc[i] = reg_up(fx.at("qsa_sel_cnts." + std::to_string(i)));
    }
    ggml_tensor * t_gs[2], * t_gb[2];
    for (int i = 0; i < 2; ++i) {
        t_gs[i] = reg_up(fx.at("gdn_ssm_pool." + std::to_string(i)));
        t_gb[i] = reg_up(fx.at("gdn_bnd_x." + std::to_string(i)));
    }
    ggml_backend_buffer_t ubuf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, buft);
    for (auto & p : uploads) {
        ggml_backend_tensor_set(p.first, p.second->data(), 0, p.second->size());
    }
    ggml_backend_synchronize(backend);

    ggml_cuda_dspine2_kv_desc kvd[5];
    for (int i = 0; i < 5; ++i) {
        const auto & kp = fx.at("qsa_k_pool." + std::to_string(i));
        kvd[i] = {};
        kvd[i].k_data = t_qk[i]->data;
        kvd[i].v_data = t_qv[i]->data;
        kvd[i].k_type = GGML_TYPE_F32;
        kvd[i].v_type = GGML_TYPE_F32;
        kvd[i].n_kvh = (int32_t) kp.shape[1];
        kvd[i].head_dim = (int32_t) kp.shape[2];
        kvd[i].n_cells = (int32_t) kp.shape[0];
        kvd[i].k_row_bytes = (size_t) kvd[i].n_kvh * kvd[i].head_dim * sizeof(float);
        kvd[i].v_row_bytes = kvd[i].k_row_bytes;
        kvd[i].peer_dev = -1;
    }
    ggml_cuda_dspine2_gdn_desc gdd[2];
    for (int i = 0; i < 2; ++i) {
        const auto & sp = fx.at("gdn_ssm_pool." + std::to_string(i));
        gdd[i] = {};
        gdd[i].s_data = t_gs[i]->data;
        gdd[i].n_hv = (int32_t) sp.shape[1];
        gdd[i].head_dim = (int32_t) sp.shape[2];
        gdd[i].cell_stride_f32 = (int64_t) sp.shape[1] * sp.shape[2] * sp.shape[3];
        gdd[i].peer_dev = -1;
    }

    ggml_cuda_dspine2_step_in in = {};
    in.anc_tok = fx.at("anc_tok").i32()[0];
    in.anc_pos = fx.at("anc_pos").i64()[0];
    in.valid_prev = fx.at("valid_prev").u8()[0];
    in.d_h_prev = static_cast<const float *>(t_hprev->data);
    in.d_aux_prev = static_cast<const float *>(t_aux->data);
    for (int i = 0; i < 5; ++i) {
        in.d_qsa_sel_slots[i] = static_cast<const int32_t *>(t_qs[i]->data);
        in.d_qsa_sel_cnts[i]  = static_cast<const int32_t *>(t_qc[i]->data);
        in.qsa_kv[i] = &kvd[i];
    }
    for (int i = 0; i < 2; ++i) {
        in.gdn_ssm[i] = &gdd[i];
        in.gdn_cell[i] = fx.at("gdn_mamba_slots").i32()[0];
        in.d_gdn_bnd_x[i] = static_cast<const float *>(t_gb[i]->data);
    }
    in.d_gdn_bnd_valid = static_cast<const uint8_t *>(t_bval->data);

    int32_t out_toks[7] = {};
    float out_probs[7] = {};
    if (!fn_draft(ds2, &in, out_toks, out_probs)) {
        fprintf(stderr, "dspine2 draft failed!\n");
        return 1;
    }

    printf("\n=== Stage-by-stage Oracle Parity (%s) ===\n", gguf_path);
    double min_cos = 1.0, worst_max = 0.0;
    const char * f32_stages[] = {
        "h_entry", "hn_entry", "all_ctx_deltas",
        "blk.0.h_out", "blk.1.h_out", "blk.2.h_out", "blk.3.h_out", "blk.4.h_out",
        "blk.2.gdn_o_pre_norm", "blk.3.gdn_o_pre_norm", "blk.4.gdn_o_pre_norm",
        "qsp.hop.0.e_pred", "qsp.hop.0.u_next", "qsp.hop.0.q_steer",
        "qsp.hop.1.e_pred", "qsp.hop.1.u_next", "qsp.hop.1.q_steer",
        "qsp.hop.2.e_pred", "qsp.hop.2.u_next", "qsp.hop.2.q_steer",
        "qsp.hop.3.e_pred", "qsp.hop.3.u_next", "qsp.hop.3.q_steer",
        "h_raw", "tail_cand_logits",
    };
    std::vector<float> buf_f;
    for (const char * name : f32_stages) {
        const auto & ft = fx.at(std::string("exp.") + name);
        const size_t n = ft.numel();
        buf_f.resize(n);
        if (fn_dump(ds2, name, buf_f.data(), nullptr, n)) {
            compare_f32(name, buf_f.data(), ft.f32(), n, min_cos, worst_max);
        } else {
            printf("  %-26s (debug dump disabled; set GGML_CUDA_DSPINE2_DEBUG=1)\n", name);
        }
    }

    const auto & exp_toks = fx.at("exp.out_toks");
    auto get_exp_tok = [&](int i) -> int32_t {
        return (exp_toks.dtype == 2) ? (int32_t) exp_toks.i64()[i] : exp_toks.i32()[i];
    };
    int match = 0;
    printf("\n  out_toks got : [");
    for (int i = 0; i < 7; ++i) printf("%d%s", out_toks[i], i < 6 ? ", " : "");
    printf("]\n  out_toks exp : [");
    for (int i = 0; i < 7; ++i) {
        const int32_t ev = get_exp_tok(i);
        if (out_toks[i] == ev) match++;
        printf("%d%s", ev, i < 6 ? ", " : "");
    }
    printf("]\n  EXACT TOKEN MATCH: %d/7   min_cos=%.6f   worst_max_err=%.6e\n", match, min_cos, worst_max);

    // Check p1_cand_ids overlap & ID-aligned tail_cand_logits cosine
    const auto & exp_c = fx.at("exp.p1_cand_ids");
    std::vector<int32_t> got_c(exp_c.numel());
    if (fn_dump(ds2, "p1_cand_ids", nullptr, got_c.data(), got_c.size())) {
        int hit = 0;
        for (int s = 0; s < 7; ++s) {
            for (int k = 0; k < 64; ++k) {
                const int32_t g = got_c[s * 64 + k];
                for (int j = 0; j < 64; ++j) if (exp_c.i32()[s * 64 + j] == g) { hit++; break; }
            }
        }
        printf("  p1_cand_ids overlap: %d/%d (%.2f%%)\n", hit, 7 * 64, 100.0 * hit / (7 * 64));
        std::vector<float> got_lg(7 * 64);
        if (fn_dump(ds2, "tail_cand_logits", got_lg.data(), nullptr, got_lg.size())) {
            const float * exp_lg = fx.at("exp.tail_cand_logits").f32();
            double dot = 0.0, na = 0.0, nb = 0.0, me = 0.0;
            int aln = 0;
            for (int s = 0; s < 7; ++s) {
                for (int k = 0; k < 64; ++k) {
                    const int32_t g = got_c[s * 64 + k];
                    for (int j = 0; j < 64; ++j) {
                        if (exp_c.i32()[s * 64 + j] == g) {
                            const double a = got_lg[s * 64 + k], b = exp_lg[s * 64 + j];
                            dot += a * b; na += a * a; nb += b * b;
                            me = std::max(me, fabs(a - b));
                            aln++;
                            break;
                        }
                    }
                }
            }
            const double c_aln = (na > 0 && nb > 0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
            printf("  tail_cand_logits (ID-aligned, n=%d): cos=%.6f  max_err=%.6e\n", aln, c_aln, me);
        }
    }

    // Latency microbenchmark (20 warmup + iters timed)
    if (iters > 0) {
        for (int i = 0; i < 20; ++i) fn_draft(ds2, &in, out_toks, out_probs);
        double sum_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            fn_draft(ds2, &in, out_toks, out_probs);
            sum_ms += fn_time(ds2);
        }
        printf("  GPU DRAFT LATENCY (mean of %d): %.3f ms/step\n", iters, sum_ms / iters);
    }

    ggml_backend_buffer_free(ubuf);
    ggml_free(gctx);
    fn_free(ds2);
    ggml_backend_free(backend);
    return (match >= 6) ? 0 : 1;
}
