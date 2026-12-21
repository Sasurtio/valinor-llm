#pragma once

// NemoChonk-specific 2-matrix ungated clamped-ReLU^2 CPU missed-expert executor for moe-cache.
// Included by ggml-cpu.c right before ggml_cpu_init so it shares OpenMP/AVX2/AVX-512 helpers
// without cluttering the shared SwiGLU path.
//
// Features:
//  - WP 1.1 (GGML_CPU_WIN_PIN=1): Windows physical-core affinity + THREAD_PRIORITY_HIGHEST
//  - WP 1.4: AVX-512 direct FP32-LUT MXFP4 GEMV/GEMM (eliminating Q8_0 act quant),
//            AVX-512 vectorized clamped ReLU^2, and L1-resident multi-token GEMM (M > 1)
//  - WP 3.2 (GGML_MOE_SPARSE_W2=1): Exact-zero column-major sparse W2 executor (AVX-512 & AVX2)
//  - Preserves all #if defined(__AVX2__) paths 100% intact for AVX2-only hosts.

#include "../ggml-cpu-win-pin.h"
#include "../ggml-moe-mxfp4-col.h"

static inline float nemochonk_e8m0_to_f32_scalar(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t) e << 23);
    float f;
    memcpy(&f, &bits, sizeof(float));
    return f;
}

#if defined(__AVX512F__)
#include <immintrin.h>

static inline float nemochonk_hsum_float_16(__m512 x) {
    return _mm512_reduce_add_ps(x);
}

// AVX-512 16-wide E8M0 -> FP32 exact conversion (handles e == 0 denormal 2^-127).
static inline __m512 nemochonk_e8m0_to_f32_avx512(__m128i e16) {
    const __m512i ei   = _mm512_cvtepu8_epi32(e16);
    const __mmask16 m0 = _mm512_cmpeq_epi32_mask(ei, _mm512_setzero_si512());
    const __m512i sh   = _mm512_slli_epi32(ei, 23);
    const __m512i bits = _mm512_mask_mov_epi32(sh, m0, _mm512_set1_epi32(0x00400000));
    return _mm512_castsi512_ps(bits);
}

// WP 1.4: Vectorized AVX-512 Clamped ReLU^2:
// y = (clamp * tanh(x / clamp))^2 for x > 0, exact +0.0f for x <= 0.
// Uses Cody-Waite range reduction + degree-7 polynomial for expm1(-2*x/clamp),
// tanh = -em1 / (em1 + 2), avoiding scalar tanhf() calls (rel_err < 1e-6 vs FP64).
static inline __m512 nemochonk_clamped_relu2_avx512(__m512 x, float clamp_limit, float inv_clamp) {
    const __m512 zero = _mm512_setzero_ps();
    const __mmask16 m_pos = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    if (clamp_limit <= 0.0f) {
        return _mm512_maskz_mul_ps(m_pos, x, x);
    }
    const __m512 u = _mm512_mul_ps(x, _mm512_set1_ps(inv_clamp));
    const __m512 z = _mm512_mul_ps(_mm512_set1_ps(-2.0f), u);
    const __mmask16 m_sat = _mm512_cmp_ps_mask(z, _mm512_set1_ps(-18.0f), _CMP_LT_OQ);
    const __m512 z_clamped = _mm512_max_ps(z, _mm512_set1_ps(-18.0f));

    // Cody-Waite range reduction: z = k * ln(2) + r, r in [-ln2/2, ln2/2]
    const __m512 kf = _mm512_roundscale_ps(_mm512_mul_ps(z_clamped, _mm512_set1_ps(1.4426950408889634f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), z_clamped);
    r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), r);

    // Degree-7 Taylor polynomial for expm1(r)
    __m512 p = _mm512_set1_ps(1.98412698e-4f); // 1/5040
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.38888889e-3f)); // 1/720
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f)); // 1/120
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f)); // 1/24
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f)); // 1/6
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));           // 1/2
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_mul_ps(p, r);

    // exp(z) - 1 = 2^k * (1 + p) - 1 = 2^k * p + (2^k - 1)
    const __m512i ki    = _mm512_cvtps_epi32(kf);
    const __m512  pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    const __mmask16 m_k0 = _mm512_cmpeq_epi32_mask(ki, _mm512_setzero_si512());
    const __m512 em1_nz = _mm512_fmadd_ps(pow2k, p, _mm512_sub_ps(pow2k, _mm512_set1_ps(1.0f)));
    const __m512 em1    = _mm512_mask_mov_ps(em1_nz, m_k0, p);

    const __m512 neg_em1 = _mm512_sub_ps(zero, em1);
    const __m512 denom   = _mm512_add_ps(em1, _mm512_set1_ps(2.0f));
    __m512 th = _mm512_div_ps(neg_em1, denom);
    th = _mm512_mask_mov_ps(th, m_sat, _mm512_set1_ps(1.0f));

    const __m512 t = _mm512_mul_ps(_mm512_set1_ps(clamp_limit), th);
    return _mm512_maskz_mul_ps(m_pos, t, t);
}

// WP 1.4: Direct FP32-LUT MXFP4 GEMV (M = 1) using AVX-512 _mm512_permutexvar_ps.
// Eliminates Q8_0 activation quantization step and quantization error on up_exps.
static inline float nemochonk_vec_dot_mxfp4_f32_avx512(
        int n, const void * GGML_RESTRICT vx, const float * GGML_RESTRICT y) {
    const block_mxfp4 * GGML_RESTRICT x = (const block_mxfp4 *) vx;
    const int nb = n / QK_MXFP4;
    static const float lut_vals[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const __m512  vlut = _mm512_loadu_ps(lut_vals);
    const __m512i m0f  = _mm512_set1_epi32(0x0F);

    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m128i q0   = _mm_loadu_si128((const __m128i *) x[ib + 0].qs);
        const __m128i q1   = _mm_loadu_si128((const __m128i *) x[ib + 1].qs);
        const __m512i u0   = _mm512_cvtepu8_epi32(q0);
        const __m512i u1   = _mm512_cvtepu8_epi32(q1);
        const __m512  w0l  = _mm512_permutexvar_ps(_mm512_and_epi32(u0, m0f), vlut);
        const __m512  w0h  = _mm512_permutexvar_ps(_mm512_srli_epi32(u0, 4),  vlut);
        const __m512  w1l  = _mm512_permutexvar_ps(_mm512_and_epi32(u1, m0f), vlut);
        const __m512  w1h  = _mm512_permutexvar_ps(_mm512_srli_epi32(u1, 4),  vlut);

        const float   s0   = nemochonk_e8m0_to_f32_scalar(x[ib + 0].e);
        const float   s1   = nemochonk_e8m0_to_f32_scalar(x[ib + 1].e);
        const __m512  a0l  = _mm512_loadu_ps(y + (ib + 0) * 32 + 0);
        const __m512  a0h  = _mm512_loadu_ps(y + (ib + 0) * 32 + 16);
        const __m512  a1l  = _mm512_loadu_ps(y + (ib + 1) * 32 + 0);
        const __m512  a1h  = _mm512_loadu_ps(y + (ib + 1) * 32 + 16);

        const __m512 d0 = _mm512_fmadd_ps(w0h, a0h, _mm512_mul_ps(w0l, a0l));
        const __m512 d1 = _mm512_fmadd_ps(w1h, a1h, _mm512_mul_ps(w1l, a1l));
        acc0 = _mm512_fmadd_ps(_mm512_set1_ps(s0), d0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_set1_ps(s1), d1, acc1);
    }
    for (; ib < nb; ib++) {
        const __m128i q   = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m512i u   = _mm512_cvtepu8_epi32(q);
        const __m512  wl  = _mm512_permutexvar_ps(_mm512_and_epi32(u, m0f), vlut);
        const __m512  wh  = _mm512_permutexvar_ps(_mm512_srli_epi32(u, 4),  vlut);
        const float   s   = nemochonk_e8m0_to_f32_scalar(x[ib].e);
        const __m512  al  = _mm512_loadu_ps(y + ib * 32 + 0);
        const __m512  ah  = _mm512_loadu_ps(y + ib * 32 + 16);
        acc0 = _mm512_fmadd_ps(_mm512_set1_ps(s), _mm512_fmadd_ps(wh, ah, _mm512_mul_ps(wl, al)), acc0);
    }
    return nemochonk_hsum_float_16(_mm512_add_ps(acc0, acc1));
}

// WP 1.4: AVX-512 multi-token L1-resident GEMM for MXFP4 weights vs M FP32 activation rows.
// Decodes one weight row ONCE into a 64-byte-aligned L1 float buffer, then computes dot products
// against groups of up to 4 activation vectors simultaneously using 4x2 ZMM accumulators.
static inline void nemochonk_vec_dot_mxfp4_f32_multi_avx512(
        int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx,
        const float * const * ys, int nc, float * GGML_RESTRICT w_l1) {
    if (nc == 1) {
        s[0] = nemochonk_vec_dot_mxfp4_f32_avx512(n, vx, ys[0]);
        return;
    }
    const block_mxfp4 * GGML_RESTRICT x = (const block_mxfp4 *) vx;
    const int nb = n / QK_MXFP4;
    static const float lut_vals[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const __m512  vlut = _mm512_loadu_ps(lut_vals);
    const __m512i m0f  = _mm512_set1_epi32(0x0F);

    // Decode row once into 64B-aligned L1 buffer
    for (int ib = 0; ib < nb; ib++) {
        const __m128i q  = _mm_loadu_si128((const __m128i *) x[ib].qs);
        const __m512i u  = _mm512_cvtepu8_epi32(q);
        const __m512  sc = _mm512_set1_ps(nemochonk_e8m0_to_f32_scalar(x[ib].e));
        const __m512  wl = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_epi32(u, m0f), vlut), sc);
        const __m512  wh = _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(u, 4),  vlut), sc);
        _mm512_store_ps(w_l1 + ib * 32 + 0,  wl);
        _mm512_store_ps(w_l1 + ib * 32 + 16, wh);
    }

    int c = 0;
    for (; c + 3 < nc; c += 4) {
        const float * y0 = ys[c + 0];
        const float * y1 = ys[c + 1];
        const float * y2 = ys[c + 2];
        const float * y3 = ys[c + 3];
        __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
        __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
        __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
        __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
        for (int k = 0; k < n; k += 32) {
            const __m512 w0 = _mm512_load_ps(w_l1 + k + 0);
            const __m512 w1 = _mm512_load_ps(w_l1 + k + 16);
            a00 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(y0 + k + 0),  a00);
            a01 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(y0 + k + 16), a01);
            a10 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(y1 + k + 0),  a10);
            a11 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(y1 + k + 16), a11);
            a20 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(y2 + k + 0),  a20);
            a21 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(y2 + k + 16), a21);
            a30 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(y3 + k + 0),  a30);
            a31 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(y3 + k + 16), a31);
        }
        s[c + 0] = nemochonk_hsum_float_16(_mm512_add_ps(a00, a01));
        s[c + 1] = nemochonk_hsum_float_16(_mm512_add_ps(a10, a11));
        s[c + 2] = nemochonk_hsum_float_16(_mm512_add_ps(a20, a21));
        s[c + 3] = nemochonk_hsum_float_16(_mm512_add_ps(a30, a31));
    }
    for (; c < nc; c++) {
        const float * yc = ys[c];
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        for (int k = 0; k < n; k += 32) {
            a0 = _mm512_fmadd_ps(_mm512_load_ps(w_l1 + k + 0),  _mm512_loadu_ps(yc + k + 0),  a0);
            a1 = _mm512_fmadd_ps(_mm512_load_ps(w_l1 + k + 16), _mm512_loadu_ps(yc + k + 16), a1);
        }
        s[c] = nemochonk_hsum_float_16(_mm512_add_ps(a0, a1));
    }
}

// WP 3.2: AVX-512 exact-zero column-major sparse W2 stripe executor (128 output rows).
// Reads only non-zero columns of W2_col, prefetched 32 columns ahead, accumulating
// in 4 independent banks of 8 ZMM registers (128 floats) grouped by column-block c_blk = c >> 5.
static inline void nemochonk_sparse_w2_stripe_avx512(
        const void * GGML_RESTRICT w_col_base,
        int64_t I_cols,
        int64_t L_rows,
        int64_t stripe_p,
        const float * GGML_RESTRICT inter,
        const int32_t * GGML_RESTRICT active_cols,
        int n_active,
        float * GGML_RESTRICT out_128) {
    static const float lut_vals[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const __m512  vlut = _mm512_loadu_ps(lut_vals);
    const __m512i m0f  = _mm512_set1_epi32(0x0F);

    const int64_t n_stripes = L_rows / 128;
    const int64_t nb        = I_cols / 32;
    const uint8_t * base    = (const uint8_t *) w_col_base;
    const uint8_t * nib_stripe = base + (size_t) stripe_p * (size_t) I_cols * 64u;
    const uint8_t * sc_stripe  = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                      + (size_t) stripe_p * (size_t) nb * 128u;

    __m512 bank[4][8];
    for (int b = 0; b < 4; ++b) {
        for (int r = 0; r < 8; ++r) {
            bank[b][r] = _mm512_setzero_ps();
        }
    }

    int idx = 0;
    while (idx < n_active) {
        const int32_t cb = active_cols[idx] >> 5;
        __m512 loc0 = _mm512_setzero_ps();
        __m512 loc1 = _mm512_setzero_ps();
        __m512 loc2 = _mm512_setzero_ps();
        __m512 loc3 = _mm512_setzero_ps();
        __m512 loc4 = _mm512_setzero_ps();
        __m512 loc5 = _mm512_setzero_ps();
        __m512 loc6 = _mm512_setzero_ps();
        __m512 loc7 = _mm512_setzero_ps();

        while (idx < n_active && (active_cols[idx] >> 5) == cb) {
            if (idx + 32 < n_active) {
                _mm_prefetch((const char *) (nib_stripe + (size_t) active_cols[idx + 32] * 64u), _MM_HINT_T0);
            }
            const int32_t c = active_cols[idx++];
            const __m512  v = _mm512_set1_ps(inter[c]);
            const uint8_t * col_nib = nib_stripe + (size_t) c * 64u;

            const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (col_nib +  0)));
            const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (col_nib + 16)));
            const __m512i b2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (col_nib + 32)));
            const __m512i b3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (col_nib + 48)));

            loc0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_epi32(b0, m0f), vlut), v, loc0);
            loc1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_epi32(b1, m0f), vlut), v, loc1);
            loc2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_epi32(b2, m0f), vlut), v, loc2);
            loc3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_and_epi32(b3, m0f), vlut), v, loc3);
            loc4 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4),  vlut), v, loc4);
            loc5 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4),  vlut), v, loc5);
            loc6 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b2, 4),  vlut), v, loc6);
            loc7 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b3, 4),  vlut), v, loc7);
        }

        // Unpack the 128 E8M0 scales for (stripe_p, cb) once per column-block
        const uint8_t * sc_blk = sc_stripe + (size_t) cb * 128u;
        uint16_t slo16[32], shi16[32];
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t w;
            memcpy(&w, sc_blk + lane * 4, sizeof(uint32_t));
            slo16[lane] = (uint16_t) (w & 0xFFFFu);
            shi16[lane] = (uint16_t) (w >> 16);
        }
        const uint8_t * s_lo = (const uint8_t *) slo16;
        const uint8_t * s_hi = (const uint8_t *) shi16;

        __m512 * acc = bank[cb & 3];
        acc[0] = _mm512_fmadd_ps(loc0, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_lo +  0))), acc[0]);
        acc[1] = _mm512_fmadd_ps(loc1, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_lo + 16))), acc[1]);
        acc[2] = _mm512_fmadd_ps(loc2, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_lo + 32))), acc[2]);
        acc[3] = _mm512_fmadd_ps(loc3, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_lo + 48))), acc[3]);
        acc[4] = _mm512_fmadd_ps(loc4, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_hi +  0))), acc[4]);
        acc[5] = _mm512_fmadd_ps(loc5, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_hi + 16))), acc[5]);
        acc[6] = _mm512_fmadd_ps(loc6, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_hi + 32))), acc[6]);
        acc[7] = _mm512_fmadd_ps(loc7, nemochonk_e8m0_to_f32_avx512(_mm_loadu_si128((const __m128i *) (s_hi + 48))), acc[7]);
    }

    for (int r = 0; r < 8; ++r) {
        const __m512 s01 = _mm512_add_ps(bank[0][r], bank[1][r]);
        const __m512 s23 = _mm512_add_ps(bank[2][r], bank[3][r]);
        _mm512_storeu_ps(out_128 + r * 16, _mm512_add_ps(s01, s23));
    }
}

// WP 3.2: AVX-512 non-zero column compaction (skips exact +0.0f only).
static inline int nemochonk_compact_nonzero_avx512(const float * GGML_RESTRICT inter, int64_t I_cols, int32_t * GGML_RESTRICT active_cols) {
    const __m512  zero = _mm512_setzero_ps();
    const __m512i step = _mm512_set1_epi32(16);
    __m512i       idx  = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    int count = 0;
    for (int64_t c = 0; c < I_cols; c += 16) {
        const __m512 v = _mm512_loadu_ps(inter + c);
        const __mmask16 m = _mm512_cmp_ps_mask(v, zero, _CMP_NEQ_UQ);
        if (m) {
            _mm512_storeu_si512((__m512i *) (active_cols + count), _mm512_maskz_compress_epi32(m, idx));
            count += (int) __builtin_popcount((unsigned int) m);
        }
        idx = _mm512_add_epi32(idx, step);
    }
    return count;
}
#endif // defined(__AVX512F__)

#if defined(__AVX2__)
static inline float nemochonk_hsum_float_8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline __m256 nemochonk_e8m0_to_f32_avx2(const uint8_t * s8) {
    const __m128i b8   = _mm_loadl_epi64((const __m128i *) s8);
    const __m256i ei   = _mm256_cvtepu8_epi32(b8);
    const __m256i m0   = _mm256_cmpeq_epi32(ei, _mm256_setzero_si256());
    const __m256i sh   = _mm256_slli_epi32(ei, 23);
    const __m256i bits = _mm256_blendv_epi8(sh, _mm256_set1_epi32(0x00400000), m0);
    return _mm256_castsi256_ps(bits);
}

// Vectorized 8-wide AVX2 Clamped ReLU^2: y = (clamp * tanh(x / clamp))^2 for x > 0, exact +0.0f for x <= 0.
// Uses Cody-Waite range reduction + degree-7 Horner polynomial for expm1(-2*x/clamp), rel_err < 1e-6 vs FP64.
static inline __m256 nemochonk_clamped_relu2_avx2(__m256 x, float clamp_limit, float inv_clamp) {
    const __m256 zero  = _mm256_setzero_ps();
    const __m256 m_pos = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
    if (clamp_limit <= 0.0f) {
        return _mm256_and_ps(m_pos, _mm256_mul_ps(x, x));
    }
    const __m256 u         = _mm256_mul_ps(x, _mm256_set1_ps(inv_clamp));
    const __m256 z         = _mm256_mul_ps(_mm256_set1_ps(-2.0f), u);
    const __m256 m_sat     = _mm256_cmp_ps(z, _mm256_set1_ps(-18.0f), _CMP_LT_OQ);
    const __m256 z_clamped = _mm256_max_ps(z, _mm256_set1_ps(-18.0f));

    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(z_clamped, _mm256_set1_ps(1.4426950408889634f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145751953125f), z_clamped);
    r        = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428606765330187e-6f), r);

    __m256 p = _mm256_set1_ps(1.98412698e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.38888889e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_mul_ps(p, r);

    const __m256i ki    = _mm256_cvtps_epi32(kf);
    const __m256  pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    const __m256  m_k0  = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ki, _mm256_setzero_si256()));
    const __m256  em1_nz = _mm256_fmadd_ps(pow2k, p, _mm256_sub_ps(pow2k, _mm256_set1_ps(1.0f)));
    const __m256  em1    = _mm256_blendv_ps(em1_nz, p, m_k0);

    const __m256 neg_em1 = _mm256_sub_ps(zero, em1);
    const __m256 denom   = _mm256_add_ps(em1, _mm256_set1_ps(2.0f));
    __m256 th = _mm256_div_ps(neg_em1, denom);
    th        = _mm256_blendv_ps(th, _mm256_set1_ps(1.0f), m_sat);

    const __m256 t = _mm256_mul_ps(_mm256_set1_ps(clamp_limit), th);
    return _mm256_and_ps(m_pos, _mm256_mul_ps(t, t));
}

// WP 3.2: AVX2 non-zero column compaction using _mm256_movemask_ps + ctz bit-scan.
static inline int nemochonk_compact_nonzero_avx2(const float * GGML_RESTRICT inter, int64_t I_cols, int32_t * GGML_RESTRICT active_cols) {
    const __m256 zero = _mm256_setzero_ps();
    int count = 0;
    for (int64_t c = 0; c < I_cols; c += 8) {
        const __m256 v = _mm256_loadu_ps(inter + c);
        unsigned int m = (unsigned int) _mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_NEQ_UQ));
        while (m) {
            const int bit = (int) __builtin_ctz(m);
            active_cols[count++] = (int32_t) (c + bit);
            m &= m - 1u;
        }
    }
    return count;
}

// WP 3.2: AVX2 exact-zero column-major sparse W2 stripe executor (128 output rows).
static inline void nemochonk_sparse_w2_stripe_avx2(
        const void * GGML_RESTRICT w_col_base,
        int64_t I_cols,
        int64_t L_rows,
        int64_t stripe_p,
        const float * GGML_RESTRICT inter,
        const int32_t * GGML_RESTRICT active_cols,
        int n_active,
        float * GGML_RESTRICT out_128) {
    static const int8_t kvals[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
    const __m128i vlut128 = _mm_loadu_si128((const __m128i *) kvals);
    const __m128i m0f     = _mm_set1_epi8(0x0F);
    const __m256  half_ps = _mm256_set1_ps(0.5f);

    const int64_t n_stripes = L_rows / 128;
    const int64_t nb        = I_cols / 32;
    const uint8_t * base    = (const uint8_t *) w_col_base;
    const uint8_t * nib_stripe = base + (size_t) stripe_p * (size_t) I_cols * 64u;
    const uint8_t * sc_stripe  = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                      + (size_t) stripe_p * (size_t) nb * 128u;

    __m256 bank[4][16];
    for (int b = 0; b < 4; ++b) {
        for (int r = 0; r < 16; ++r) {
            bank[b][r] = _mm256_setzero_ps();
        }
    }

    int idx = 0;
    while (idx < n_active) {
        const int32_t cb = active_cols[idx] >> 5;
        __m256 loc[16];
        for (int r = 0; r < 16; ++r) {
            loc[r] = _mm256_setzero_ps();
        }

        while (idx < n_active && (active_cols[idx] >> 5) == cb) {
            if (idx + 32 < n_active) {
                _mm_prefetch((const char *) (nib_stripe + (size_t) active_cols[idx + 32] * 64u), _MM_HINT_T0);
            }
            const int32_t c = active_cols[idx++];
            // Fold 0.5x into scalar activation so integer kvals (2*E2M1) decode directly with e8m0(scale)
            const __m256 v = _mm256_mul_ps(_mm256_set1_ps(inter[c]), half_ps);
            const uint8_t * col_nib = nib_stripe + (size_t) c * 64u;

            for (int g = 0; g < 4; ++g) {
                const __m128i raw = _mm_loadu_si128((const __m128i *) (col_nib + g * 16));
                const __m128i ql  = _mm_shuffle_epi8(vlut128, _mm_and_si128(raw, m0f));
                const __m128i qh  = _mm_shuffle_epi8(vlut128, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
                const __m256  fl0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql));
                const __m256  fl1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql, 8)));
                const __m256  fh0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh));
                const __m256  fh1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh, 8)));
                loc[2 * g + 0]     = _mm256_fmadd_ps(fl0, v, loc[2 * g + 0]);
                loc[2 * g + 1]     = _mm256_fmadd_ps(fl1, v, loc[2 * g + 1]);
                loc[8 + 2 * g + 0] = _mm256_fmadd_ps(fh0, v, loc[8 + 2 * g + 0]);
                loc[8 + 2 * g + 1] = _mm256_fmadd_ps(fh1, v, loc[8 + 2 * g + 1]);
            }
        }

        const uint8_t * sc_blk = sc_stripe + (size_t) cb * 128u;
        uint16_t slo16[32], shi16[32];
        for (int lane = 0; lane < 32; ++lane) {
            uint32_t w;
            memcpy(&w, sc_blk + lane * 4, sizeof(uint32_t));
            slo16[lane] = (uint16_t) (w & 0xFFFFu);
            shi16[lane] = (uint16_t) (w >> 16);
        }
        const uint8_t * s_lo = (const uint8_t *) slo16;
        const uint8_t * s_hi = (const uint8_t *) shi16;

        __m256 * acc = bank[cb & 3];
        for (int r = 0; r < 8; ++r) {
            acc[r]     = _mm256_fmadd_ps(loc[r],     nemochonk_e8m0_to_f32_avx2(s_lo + r * 8), acc[r]);
            acc[8 + r] = _mm256_fmadd_ps(loc[8 + r], nemochonk_e8m0_to_f32_avx2(s_hi + r * 8), acc[8 + r]);
        }
    }

    for (int r = 0; r < 16; ++r) {
        const __m256 s01 = _mm256_add_ps(bank[0][r], bank[1][r]);
        const __m256 s23 = _mm256_add_ps(bank[2][r], bank[3][r]);
        _mm256_storeu_ps(out_128 + r * 8, _mm256_add_ps(s01, s23));
    }
}

#ifndef GGML_NEMOCHONK_MOE_CPU_KERNELS_ONLY
// Multi-row AVX2 MXFP4 x Q8_0 dot product: decodes each 17-byte MXFP4 block once across up to 8 rows.
// Kept 100% intact for AVX2-only hosts (e.g. Threadripper 2920X).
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
#endif // GGML_NEMOCHONK_MOE_CPU_KERNELS_ONLY
#endif // defined(__AVX2__)

// Portable scalar fallback for column-major sparse W2 (used when neither AVX-512 nor AVX2 is compiled in).
static inline void nemochonk_sparse_w2_stripe_scalar(
        const void * GGML_RESTRICT w_col_base,
        int64_t I_cols,
        int64_t L_rows,
        int64_t stripe_p,
        const float * GGML_RESTRICT inter,
        const int32_t * GGML_RESTRICT active_cols,
        int n_active,
        float * GGML_RESTRICT out_128) {
    static const float lut_vals[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t n_stripes = L_rows / 128;
    const int64_t nb        = I_cols / 32;
    const uint8_t * base    = (const uint8_t *) w_col_base;
    const uint8_t * nib_stripe = base + (size_t) stripe_p * (size_t) I_cols * 64u;
    const uint8_t * sc_stripe  = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                      + (size_t) stripe_p * (size_t) nb * 128u;
    float acc[128];
    memset(acc, 0, sizeof(acc));

    int idx = 0;
    while (idx < n_active) {
        const int32_t cb = active_cols[idx] >> 5;
        float loc[128];
        memset(loc, 0, sizeof(loc));
        while (idx < n_active && (active_cols[idx] >> 5) == cb) {
            const int32_t c = active_cols[idx++];
            const float   v = inter[c];
            const uint8_t * col_nib = nib_stripe + (size_t) c * 64u;
            for (int j = 0; j < 64; ++j) {
                const uint8_t b = col_nib[j];
                loc[j]      += lut_vals[b & 0x0Fu] * v;
                loc[j + 64] += lut_vals[b >> 4]    * v;
            }
        }
        const uint8_t * sc_blk = sc_stripe + (size_t) cb * 128u;
        for (int lane = 0; lane < 32; ++lane) {
            acc[2 * lane + 0]      += loc[2 * lane + 0]      * nemochonk_e8m0_to_f32_scalar(sc_blk[lane * 4 + 0]);
            acc[2 * lane + 1]      += loc[2 * lane + 1]      * nemochonk_e8m0_to_f32_scalar(sc_blk[lane * 4 + 1]);
            acc[64 + 2 * lane + 0] += loc[64 + 2 * lane + 0] * nemochonk_e8m0_to_f32_scalar(sc_blk[lane * 4 + 2]);
            acc[64 + 2 * lane + 1] += loc[64 + 2 * lane + 1] * nemochonk_e8m0_to_f32_scalar(sc_blk[lane * 4 + 3]);
        }
    }
    memcpy(out_128, acc, sizeof(acc));
}

#ifndef GGML_NEMOCHONK_MOE_CPU_KERNELS_ONLY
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
    if (n <= 0 || down_w->ne[0] != n_ff || down_w->ne[1] != n_embd ||
            n_embd % QK8_0 != 0 || n_ff % QK8_0 != 0 ||
            n_embd % ggml_blck_size(tu) != 0 || n_ff % ggml_blck_size(td) != 0) {
        return false;
    }
    // Chunk large prefill batches cleanly so stack/thread-local scratch stays L2-friendly
    if (n > 256) {
        for (int off = 0; off < n; off += 256) {
            const int chunk = n - off > 256 ? 256 : n - off;
            const float * act_c = act ? act + (size_t) off * (size_t) n_embd : NULL;
            const void * q8_c = act_q8 ? (const uint8_t *) act_q8 + (size_t) off * (size_t) (n_embd / QK8_0) * sizeof(block_q8_0) : NULL;
            const void * const * src_c = src ? src + (size_t) 2 * off : NULL;
            if (!ggml_cpu_nemochonk_moe_experts_fast(up_w, down_w, relu_clamp, act_c, q8_c,
                    experts + off, src_c, chunk, out + (size_t) off * (size_t) n_embd, n_threads)) {
                return false;
            }
        }
        return true;
    }

    const bool down_is_col = (td == GGML_TYPE_MXFP4) && ggml_mxfp4_col_shape_ok(n_ff, n_embd) &&
                             ggml_moe_cache.down_is_col_mxfp4 != NULL &&
                             ggml_moe_cache.down_is_col_mxfp4(down_w->data);

#if defined(__AVX512F__)
    // Direct FP32-LUT MXFP4 up_exps when FP32 activations are available (or dequantized from act_q8).
    const bool use_avx512_up_f32 = (tu == GGML_TYPE_MXFP4);
#else
    const bool use_avx512_up_f32 = false;
#endif

    const nemochonk_multi_fn   multi_u  = nemochonk_pick_multi(tu);
    const nemochonk_multi_f_fn multi_uf = nemochonk_pick_multi_f(tu);
    const nemochonk_multi_fn   multi_d  = nemochonk_pick_multi(td);
    const nemochonk_multi_f_fn multi_df = nemochonk_pick_multi_f(td);
    const ggml_vec_dot_t dot_u = type_traits_cpu[tu].vec_dot;
    const ggml_vec_dot_t dot_d = type_traits_cpu[td].vec_dot;
    if ((!use_avx512_up_f32 && !multi_u && !multi_uf && (!dot_u || type_traits_cpu[tu].vec_dot_type != GGML_TYPE_Q8_0)) ||
        (!down_is_col && !multi_d && !multi_df && (!dot_d || type_traits_cpu[td].vec_dot_type != GGML_TYPE_Q8_0))) {
        return false;
    }

    static _Thread_local uint8_t * buf = NULL;
    static _Thread_local size_t    buf_size = 0;
    const size_t a_row = (size_t) (n_embd / QK8_0) * sizeof(block_q8_0);
    const size_t h_row = (size_t) (n_ff / QK8_0)   * sizeof(block_q8_0);
    const size_t nb_a_sz = (size_t) (n_embd / QK8_0);
    const size_t nb_h_sz = (size_t) (n_ff / QK8_0);
    const size_t af32_bytes = (use_avx512_up_f32 && !act) ? (size_t) n * (size_t) n_embd * sizeof(float) : 0;
    const size_t active_bytes = down_is_col ? (size_t) n * (size_t) (n_ff + 16) * sizeof(int32_t) + (size_t) n * sizeof(int32_t) : 0;
    const size_t need = (size_t) n * (a_row + h_row + (size_t) n_ff * sizeof(float) +
                                      (nb_a_sz + nb_h_sz) * 2 * sizeof(float)) +
                        (size_t) 3 * n * sizeof(int32_t) + af32_bytes + active_bytes + 512;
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
    float   * af32_scratch = (float *) GGML_PAD((uintptr_t) (hs + (size_t) n * nb_h_sz), 64);
    int32_t * active_lists = (int32_t *) ((uint8_t *) af32_scratch + af32_bytes);
    int32_t * active_cnts  = down_is_col ? active_lists + (size_t) n * (size_t) (n_ff + 16) : NULL;

    const float * act_f32 = act;
    if (use_avx512_up_f32 && !act_f32) {
        GGML_ASSERT(act_q8);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(act_q8, af32_scratch, n_embd * n);
        act_f32 = af32_scratch;
    }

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
    const int n_stripes = (int) (n_embd / 128);
    const float inv_clamp = relu_clamp > 0.0f ? 1.0f / relu_clamp : 0.0f;

    if (!use_avx512_up_f32 && multi_uf && act_q8) {
        for (int it = 0; it < n * nb_a; it++) {
            ggml_cpu_moe_block_stats((const block_q8_0 *) a8 + it, ad + it, as + it);
        }
    }

    #pragma omp parallel num_threads(n_threads)
    {
#ifdef _WIN32
        static _Thread_local int win_pinned_tid = -1;
        const int my_tid = omp_get_thread_num();
        if (win_pinned_tid != my_tid && ggml_win_pin_enabled()) {
            ggml_win_pin_current_thread(my_tid, true);
            win_pinned_tid = my_tid;
        }
#endif
        float hrow[QK8_0];
        const void  * ys[8];
        const float * yf[8];
        const float * ds[8];
        const float * ss[8];
        int           rs[8];
        float         res[8];
#if defined(__AVX512F__)
        _Alignas(64) float w_l1_stack[4096];
        float * w_l1 = (n_embd <= 4096) ? w_l1_stack : NULL;
        float * w_l1_heap = NULL;
        if (use_avx512_up_f32 && !w_l1) {
            w_l1_heap = (float *) malloc((size_t) n_embd * sizeof(float) + 64);
            w_l1 = w_l1_heap ? (float *) GGML_PAD((uintptr_t) w_l1_heap, 64) : NULL;
        }
#endif

        if (!use_avx512_up_f32 && !act_q8) {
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
                        yf[nc] = act_f32 ? act_f32 + (size_t) r * (size_t) n_embd : NULL;
                        ds[nc] = ad + (size_t) r * nb_a;
                        ss[nc] = as + (size_t) r * nb_a;
                    }
#if defined(__AVX512F__)
                    if (use_avx512_up_f32 && w_l1) {
                        nemochonk_vec_dot_mxfp4_f32_multi_avx512((int) n_embd, res, wr, yf, nc, w_l1);
                    } else
#endif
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

        // 2. Clamped ReLU^2 activation (+ optional Q8_0 quant for row-major down, OR non-zero compaction for sparse col W2)
        if (down_is_col) {
            #pragma omp for schedule(dynamic, 1)
            for (int j = 0; j < n; j++) {
                float * uj = u + (size_t) j * n_ff;
#if defined(__AVX512F__)
                for (int64_t i = 0; i < n_ff; i += 16) {
                    const __m512 xv = _mm512_loadu_ps(uj + i);
                    _mm512_storeu_ps(uj + i, nemochonk_clamped_relu2_avx512(xv, relu_clamp, inv_clamp));
                }
                active_cnts[j] = nemochonk_compact_nonzero_avx512(uj, n_ff, active_lists + (size_t) j * (size_t) (n_ff + 16));
#else
                for (int64_t i = 0; i < n_ff; i += 8) {
                    const __m256 xv = _mm256_loadu_ps(uj + i);
                    _mm256_storeu_ps(uj + i, nemochonk_clamped_relu2_avx2(xv, relu_clamp, inv_clamp));
                }
                active_cnts[j] = nemochonk_compact_nonzero_avx2(uj, n_ff, active_lists + (size_t) j * (size_t) (n_ff + 16));
#endif
            }

            // 3A. WP 3.2 Sparse-Column W2: parallelize over (row j, stripe p in 0..P-1)
            #pragma omp for schedule(dynamic, 1)
            for (int it = 0; it < n * n_stripes; it++) {
                const int j = it / n_stripes;
                const int p = it % n_stripes;
                const int32_t e = experts[j];
                const void * wb = src && src[2 * j + 1]
                    ? src[2 * j + 1]
                    : (const char *) down_w->data + (size_t) e * down_w->nb[2];
                const float * inter_j = u + (size_t) j * n_ff;
                const int32_t * acols = active_lists + (size_t) j * (size_t) (n_ff + 16);
                const int nac = active_cnts[j];
                float * dst_128 = out + (size_t) j * n_embd + (size_t) p * 128u;
#if defined(__AVX512F__)
                nemochonk_sparse_w2_stripe_avx512(wb, n_ff, n_embd, p, inter_j, acols, nac, dst_128);
#else
                nemochonk_sparse_w2_stripe_avx2(wb, n_ff, n_embd, p, inter_j, acols, nac, dst_128);
#endif
            }
        } else {
            #pragma omp for
            for (int it = 0; it < n * nb_0; it++) {
                const int j = it / nb_0, b = it % nb_0;
                const float * uj = u + (size_t) j * n_ff + (size_t) b * QK8_0;
#if defined(__AVX512F__)
                _mm512_storeu_ps(hrow + 0,  nemochonk_clamped_relu2_avx512(_mm512_loadu_ps(uj + 0),  relu_clamp, inv_clamp));
                _mm512_storeu_ps(hrow + 16, nemochonk_clamped_relu2_avx512(_mm512_loadu_ps(uj + 16), relu_clamp, inv_clamp));
#else
                for (int i = 0; i < QK8_0; i += 8) {
                    _mm256_storeu_ps(hrow + i, nemochonk_clamped_relu2_avx2(_mm256_loadu_ps(uj + i), relu_clamp, inv_clamp));
                }
#endif
                block_q8_0 * dst_b = (block_q8_0 *) (h8 + (size_t) j * h_row) + b;
                quantize_row_q8_0_gpu(hrow, dst_b, QK8_0);
                if (multi_df) {
                    ggml_cpu_moe_block_stats(dst_b, hd + it, hs + it);
                }
            }

            // 3B. Row-major down_exps: [n_ff -> n_embd]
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
#if defined(__AVX512F__)
        free(w_l1_heap);
#endif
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
#endif // GGML_NEMOCHONK_MOE_CPU_KERNELS_ONLY
