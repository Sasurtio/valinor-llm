#pragma once

// NemoChonk-specific 2-matrix ungated clamped-ReLU^2 CPU missed-expert executor for moe-cache.
// Included by ggml-cpu.c right before ggml_cpu_init so it shares OpenMP/AVX2 helpers without
// cluttering the shared SwiGLU path.

#if defined(__AVX2__)
static inline float nemochonk_hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Multi-row AVX2 MXFP4 x Q8_0 dot product: decodes each 17-byte MXFP4 block once across up to 8 rows.
static void nemochonk_vec_dot_mxfp4_q8_0_multi(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * const * vy, int nc) {
    const block_mxfp4 * GGML_RESTRICT x = (const block_mxfp4 *) vx;
    const int nb = n / QK_MXFP4;

    static const int8_t nemochonk_kvalues_mxfp4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m128i values128 = _mm_loadu_si128((const __m128i *) nemochonk_kvalues_mxfp4);
    const __m128i m4b       = _mm_set1_epi8(0x0f);
    const __m256i mone      = _mm256_set1_epi16(1);

    __m256 accum[8];
    for (int c = 0; c < nc; c++) {
        accum[c] = _mm256_setzero_ps();
    }

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m128i q4_1_lo  = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_1, m4b));
        const __m128i q4_1_hi  = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_1, 4), m4b));
        const __m128i q4_2_lo  = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits_2, m4b));
        const __m128i q4_2_hi  = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits_2, 4), m4b));
        const __m256i q4b_1    = _mm256_insertf128_si256(_mm256_castsi128_si256(q4_1_lo), q4_1_hi, 1);
        const __m256i q4b_2    = _mm256_insertf128_si256(_mm256_castsi128_si256(q4_2_lo), q4_2_hi, 1);
        const __m256i aq4_1    = _mm256_abs_epi8(q4b_1);
        const __m256i aq4_2    = _mm256_abs_epi8(q4b_2);
        const float   xe0      = GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 0].e);
        const float   xe1      = GGML_CPU_E8M0_TO_FP32_HALF(x[ib + 1].e);

        for (int c = 0; c < nc; c++) {
            const block_q8_0 * y = (const block_q8_0 *) vy[c] + ib;
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *) y[0].qs);
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *) y[1].qs);
            const __m256i p16_1 = _mm256_maddubs_epi16(aq4_1, _mm256_sign_epi8(q8b_1, q4b_1));
            const __m256i p16_2 = _mm256_maddubs_epi16(aq4_2, _mm256_sign_epi8(q8b_2, q4b_2));
            const __m256i p_1   = _mm256_madd_epi16(p16_1, mone);
            const __m256i p_2   = _mm256_madd_epi16(p16_2, mone);
            const __m256  sc0   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[0].d) * xe0);
            const __m256  sc1   = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[1].d) * xe1);
            accum[c] = _mm256_fmadd_ps(sc0, _mm256_cvtepi32_ps(p_1), accum[c]);
            accum[c] = _mm256_fmadd_ps(sc1, _mm256_cvtepi32_ps(p_2), accum[c]);
        }
    }
    for (; ib < nb; ib++) {
        const __m128i q4bits = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m128i q4_lo  = _mm_shuffle_epi8(values128, _mm_and_si128(q4bits, m4b));
        const __m128i q4_hi  = _mm_shuffle_epi8(values128, _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4b));
        const __m256i q4b    = _mm256_insertf128_si256(_mm256_castsi128_si256(q4_lo), q4_hi, 1);
        const __m256i aq4    = _mm256_abs_epi8(q4b);
        const float   xe     = GGML_CPU_E8M0_TO_FP32_HALF(x[ib].e);
        for (int c = 0; c < nc; c++) {
            const block_q8_0 * y = (const block_q8_0 *) vy[c] + ib;
            const __m256i q8b = _mm256_loadu_si256((const __m256i *) y[0].qs);
            const __m256i p16 = _mm256_maddubs_epi16(aq4, _mm256_sign_epi8(q8b, q4b));
            const __m256i p   = _mm256_madd_epi16(p16, mone);
            const __m256  sc  = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[0].d) * xe);
            accum[c] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p), accum[c]);
        }
    }
    for (int c = 0; c < nc; c++) {
        s[c] = nemochonk_hsum_float_8(accum[c]);
    }
}

typedef void (*nemochonk_multi_fn)(int, float *, const void *, const void * const *, int);
typedef void (*nemochonk_multi_f_fn)(int, float *, const void *, const void * const *, const float * const *, const float * const *, int);

static nemochonk_multi_fn nemochonk_pick_multi(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_MXFP4:   return nemochonk_vec_dot_mxfp4_q8_0_multi;
        case GGML_TYPE_IQ3_K:   return ggml_vec_dot_iq3_k_q8_0_multi;
        case GGML_TYPE_IQ3_XXS: return ggml_vec_dot_iq3_xxs_q8_0_multi;
        case GGML_TYPE_IQ3_S:   return ggml_vec_dot_iq3_s_q8_0_multi;
        case GGML_TYPE_IQ4_XS:  return ggml_vec_dot_iq4_xs_q8_0_multi;
        case GGML_TYPE_IQ4_NL:  return ggml_vec_dot_iq4_nl_q8_0_multi;
        case GGML_TYPE_Q2_0:    return ggml_vec_dot_q2_0_q8_0_multi;
        case GGML_TYPE_IQ4_K:   return ggml_vec_dot_iq4_k_q8_0_multi;
        case GGML_TYPE_IQ5_K:   return ggml_vec_dot_iq5_k_q8_0_multi;
        case GGML_TYPE_IQ6_K:   return ggml_vec_dot_iq6_k_q8_0_multi;
        default:                return NULL;
    }
}

static nemochonk_multi_f_fn nemochonk_pick_multi_f(enum ggml_type t) {
    if (t == GGML_TYPE_IQ2_S)  return ggml_vec_dot_iq2_s_q8_0_multi_f;
    if (t == GGML_TYPE_IQ3_KS) return ggml_vec_dot_iq3_ks_q8_0_multi_f;
    return NULL;
}
#endif

static bool ggml_cpu_nemochonk_moe_experts_fast(
        const struct ggml_tensor * up_w, const struct ggml_tensor * down_w,
        float relu_clamp, const float * act, const void * act_q8,
        const int32_t * experts, const void * const * src, int n, float * out,
        int n_threads) {
#if defined(__AVX2__) && defined(GGML_USE_OPENMP)
    const enum ggml_type tu = up_w->type;
    const enum ggml_type td = down_w->type;
    const int64_t n_embd = up_w->ne[0];
    const int64_t n_ff   = up_w->ne[1];
    if (n <= 0 || n > 256 || down_w->ne[0] != n_ff || down_w->ne[1] != n_embd ||
            n_embd % QK8_0 != 0 || n_ff % QK8_0 != 0 ||
            n_embd % ggml_blck_size(tu) != 0 || n_ff % ggml_blck_size(td) != 0) {
        return false;
    }
    const nemochonk_multi_fn   multi_u  = nemochonk_pick_multi(tu);
    const nemochonk_multi_f_fn multi_uf = nemochonk_pick_multi_f(tu);
    const nemochonk_multi_fn   multi_d  = nemochonk_pick_multi(td);
    const nemochonk_multi_f_fn multi_df = nemochonk_pick_multi_f(td);
    const ggml_vec_dot_t dot_u = type_traits_cpu[tu].vec_dot;
    const ggml_vec_dot_t dot_d = type_traits_cpu[td].vec_dot;
    if ((!multi_u && !multi_uf && (!dot_u || type_traits_cpu[tu].vec_dot_type != GGML_TYPE_Q8_0)) ||
        (!multi_d && !multi_df && (!dot_d || type_traits_cpu[td].vec_dot_type != GGML_TYPE_Q8_0))) {
        return false;
    }

    static _Thread_local uint8_t * buf = NULL;
    static _Thread_local size_t    buf_size = 0;
    const size_t a_row = (size_t) (n_embd / QK8_0) * sizeof(block_q8_0);
    const size_t h_row = (size_t) (n_ff / QK8_0)   * sizeof(block_q8_0);
    const size_t nb_a_sz = (size_t) (n_embd / QK8_0);
    const size_t nb_h_sz = (size_t) (n_ff / QK8_0);
    const size_t need = (size_t) n * (a_row + h_row + (size_t) n_ff * sizeof(float) +
                                      (nb_a_sz + nb_h_sz) * 2 * sizeof(float)) +
                        (size_t) 3 * n * sizeof(int32_t) + 256;
    if (buf_size < need) {
        free(buf);
        buf = (uint8_t *) malloc(need);
        buf_size = buf ? need : 0;
        if (!buf) {
            return false;
        }
    }
    uint8_t * a8    = act_q8 ? (uint8_t *) act_q8 : buf;
    uint8_t * h8    = buf + (size_t) n * a_row;
    float   * u     = (float *) GGML_PAD((uintptr_t) (h8 + (size_t) n * h_row), 64);
    int32_t * uniq  = (int32_t *) (u + (size_t) n * n_ff);
    int32_t * first = uniq + n;
    int32_t * next  = first + n;
    float   * ad    = (float *) (next + n);
    float   * as    = ad + (size_t) n * nb_a_sz;
    float   * hd    = as + (size_t) n * nb_a_sz;
    float   * hs    = hd + (size_t) n * nb_h_sz;

    int n_uniq = 0;
    for (int j = 0; j < n; j++) {
        next[j] = -1;
        int k = 0;
        while (k < n_uniq && uniq[k] != experts[j]) k++;
        if (k == n_uniq) {
            uniq[n_uniq] = experts[j];
            first[n_uniq] = j;
            n_uniq++;
        } else {
            int r = first[k];
            while (next[r] >= 0) r = next[r];
            next[r] = j;
        }
    }

    const int nb_a = (int) nb_a_sz;
    const int nb_0 = (int) nb_h_sz;
    const int rb1 = 32, n_ch1 = (int) ((n_ff + rb1 - 1) / rb1);
    const int rb3 = 16, n_ch3 = (int) ((n_embd + rb3 - 1) / rb3);
    const float inv_clamp = relu_clamp > 0.0f ? 1.0f / relu_clamp : 0.0f;

    if (multi_uf && act_q8) {
        for (int it = 0; it < n * nb_a; it++) {
            ggml_cpu_moe_block_stats((const block_q8_0 *) a8 + it, ad + it, as + it);
        }
    }

    #pragma omp parallel num_threads(n_threads)
    {
        float hrow[QK8_0];
        const void  * ys[8];
        const float * ds[8];
        const float * ss[8];
        int           rs[8];
        float         res[8];

        if (!act_q8) {
            #pragma omp for
            for (int it = 0; it < n * nb_a; it++) {
                const int j = it / nb_a, b = it % nb_a;
                quantize_row_q8_0_gpu(act + (size_t) j * n_embd + (size_t) b * QK8_0,
                                      a8 + (size_t) j * a_row + (size_t) b * sizeof(block_q8_0), QK8_0);
                if (multi_uf) {
                    ggml_cpu_moe_block_stats((const block_q8_0 *) (a8 + (size_t) j * a_row) + b, ad + it, as + it);
                }
            }
        }

        // 1. up_exps: [n_embd -> n_ff] (single matrix: half the work of SwiGLU!)
        #pragma omp for schedule(dynamic, 1)
        for (int it = 0; it < n_uniq * n_ch1; it++) {
            const int ue = it / n_ch1, ch = it % n_ch1;
            const int32_t e  = uniq[ue];
            const int     r0 = first[ue];
            const char * wb = src && src[2 * r0 + 0]
                ? (const char *) src[2 * r0 + 0]
                : (const char *) up_w->data + (size_t) e * up_w->nb[2];
            for (int64_t row = (int64_t) ch * rb1; row < (int64_t) (ch + 1) * rb1 && row < n_ff; row++) {
                const char * wr = wb + (size_t) row * up_w->nb[1];
                for (int r = r0; r >= 0; ) {
                    int nc = 0;
                    for (; r >= 0 && nc < 8; r = next[r], nc++) {
                        rs[nc] = r;
                        ys[nc] = a8 + (size_t) r * a_row;
                        ds[nc] = ad + (size_t) r * nb_a;
                        ss[nc] = as + (size_t) r * nb_a;
                    }
                    if (multi_uf) {
                        multi_uf((int) n_embd, res, wr, ys, ds, ss, nc);
                    } else if (multi_u) {
                        multi_u((int) n_embd, res, wr, ys, nc);
                    } else {
                        for (int c = 0; c < nc; c++) {
                            dot_u((int) n_embd, &res[c], 0, wr, 0, ys[c], 0, 1);
                        }
                    }
                    for (int c = 0; c < nc; c++) {
                        u[(size_t) rs[c] * n_ff + row] = res[c];
                    }
                }
            }
        }

        // 2. Clamped ReLU^2 + inline Q8_0 quantization for down_exps
        #pragma omp for
        for (int it = 0; it < n * nb_0; it++) {
            const int j = it / nb_0, b = it % nb_0;
            const float * uj = u + (size_t) j * n_ff + (size_t) b * QK8_0;
            for (int i = 0; i < QK8_0; i++) {
                const float t = relu_clamp > 0.0f ? relu_clamp * tanhf(uj[i] * inv_clamp) : uj[i];
                hrow[i] = t > 0.0f ? t * t : 0.0f;
            }
            block_q8_0 * dst_b = (block_q8_0 *) (h8 + (size_t) j * h_row) + b;
            quantize_row_q8_0_gpu(hrow, dst_b, QK8_0);
            if (multi_df) {
                ggml_cpu_moe_block_stats(dst_b, hd + it, hs + it);
            }
        }

        // 3. down_exps: [n_ff -> n_embd]
        #pragma omp for schedule(dynamic, 1)
        for (int it = 0; it < n_uniq * n_ch3; it++) {
            const int ue = it / n_ch3, ch = it % n_ch3;
            const int32_t e  = uniq[ue];
            const int     r0 = first[ue];
            const char * wb = src && src[2 * r0 + 1]
                ? (const char *) src[2 * r0 + 1]
                : (const char *) down_w->data + (size_t) e * down_w->nb[2];
            for (int64_t row = (int64_t) ch * rb3; row < (int64_t) (ch + 1) * rb3 && row < n_embd; row++) {
                const char * wr = wb + (size_t) row * down_w->nb[1];
                for (int r = r0; r >= 0; ) {
                    int nc = 0;
                    for (; r >= 0 && nc < 8; r = next[r], nc++) {
                        rs[nc] = r;
                        ys[nc] = h8 + (size_t) r * h_row;
                        ds[nc] = hd + (size_t) r * nb_0;
                        ss[nc] = hs + (size_t) r * nb_0;
                    }
                    if (multi_df) {
                        multi_df((int) n_ff, res, wr, ys, ds, ss, nc);
                    } else if (multi_d) {
                        multi_d((int) n_ff, res, wr, ys, nc);
                    } else {
                        for (int c = 0; c < nc; c++) {
                            dot_d((int) n_ff, &res[c], 0, wr, 0, ys[c], 0, 1);
                        }
                    }
                    for (int c = 0; c < nc; c++) {
                        out[(size_t) rs[c] * n_embd + row] = res[c];
                    }
                }
            }
        }
    }
    return true;
#else
    GGML_UNUSED(up_w); GGML_UNUSED(down_w); GGML_UNUSED(relu_clamp); GGML_UNUSED(act);
    GGML_UNUSED(act_q8); GGML_UNUSED(experts); GGML_UNUSED(src); GGML_UNUSED(n);
    GGML_UNUSED(out); GGML_UNUSED(n_threads);
    return false;
#endif
}

static void ggml_cpu_nemochonk_moe_experts_ungated(
        const struct ggml_tensor * up_w, const struct ggml_tensor * down_w,
        float relu_clamp, const float * act, const void * act_q8,
        const int32_t * experts, const void * const * src, int n, float * out,
        int n_threads) {
    if (ggml_cpu_nemochonk_moe_experts_fast(up_w, down_w, relu_clamp, act, act_q8, experts, src, n, out, n_threads)) {
        return;
    }
    // Portable fallback graph (non-AVX2 or unsupported vec_dot_type)
    static _Thread_local void * mem = NULL;
    static _Thread_local size_t mem_size = 0;
    static _Thread_local uint8_t * work = NULL;
    static _Thread_local size_t work_size = 0;

    const int64_t n_embd = up_w->ne[0];
    const int64_t n_ff   = up_w->ne[1];
    const size_t need = 24 * ggml_tensor_overhead() + ggml_graph_overhead_custom(24, false) +
        (size_t) n_embd * n * sizeof(float) + (size_t) n * sizeof(int32_t) +
        (size_t) (6 * n_ff + n_embd) * n * sizeof(float) + 24 * GGML_MEM_ALIGN;
    if (mem_size < need) {
        free(mem);
        mem = malloc(need);
        mem_size = mem ? need : 0;
        if (!mem) {
            return;
        }
    }
    struct ggml_init_params params = { mem_size, mem, false };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n);
    if (act) {
        memcpy(a->data, act, (size_t) n_embd * n * sizeof(float));
    } else {
        GGML_ASSERT(act_q8);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act_q8, (float *) a->data, n_embd * n);
    }
    memcpy(ids->data, experts, (size_t) n * sizeof(int32_t));

    struct ggml_tensor * h = ggml_mul_mat_id(ctx, (struct ggml_tensor *) up_w, a, ids);
    if (relu_clamp > 0.0f) {
        h = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, h, 1.0f / relu_clamp)), relu_clamp);
    }
    h = ggml_sqr(ctx, ggml_relu(ctx, h));
    struct ggml_tensor * d = ggml_mul_mat_id(ctx, (struct ggml_tensor *) down_w, h, ids);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 24, false);
    ggml_build_forward_expand(gf, d);

    struct ggml_cplan cplan = ggml_graph_plan(gf, n_threads, NULL);
    if (cplan.work_size > work_size) {
        free(work);
        work = (uint8_t *) malloc(cplan.work_size);
        work_size = work ? cplan.work_size : 0;
    }
    if (cplan.work_size > 0 && !work) {
        ggml_free(ctx);
        return;
    }
    cplan.work_data = work;
    ggml_graph_compute(gf, &cplan);
    memcpy(out, d->data, (size_t) n_embd * n * sizeof(float));
    ggml_free(ctx);
}
