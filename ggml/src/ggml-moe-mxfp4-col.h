#pragma once

// Shared Column-Major Striped MXFP4 Layout & Vectorized Transposer (WP 3.1)
//
// Used identically by ggml-cpu (sparse W2 executor), ggml-cuda (GPU decode sparse W2 &
// GPU prefill WMMA tile reader), moe-cache (O_DIRECT arena ingest & host buffer init),
// and standalone unit tests (test-relu2-sparse-w2).
//
// Matrix W2 has shape [I_cols, L_rows] (ggml ne[0] = I_cols, ne[1] = L_rows),
// where L_rows % 128 == 0 and I_cols % 32 == 0.
// Let P = L_rows / 128 stripes and NB = I_cols / 32 column blocks.
//
// Planar byte layout (byte-for-byte identical total size to row-major MXFP4: L * (I/32) * 17):
//   1. Nibble section: P * I_cols * 64 bytes (base offset 0)
//      - Stripe p in [0, P), covering output rows r0 = p*128 .. p*128 + 127
//      - Column c in [0, I_cols) occupies 64 contiguous bytes (1 CPU cache line):
//        offset = ((size_t) p * I_cols + c) * 64 + j, for j in [0, 64)
//        low nibble  (byte & 0x0F) = weight for (row = r0 + j,      col = c)
//        high nibble (byte >> 4)   = weight for (row = r0 + j + 64, col = c)
//   2. Scale section: P * NB * 128 bytes (base offset = P * I_cols * 64)
//      - Stripe p in [0, P), column-block c_blk = c / 32 in [0, NB)
//      - 128 E8M0 scale bytes stored in 32 aligned 4-byte groups matching GPU Wave32 lane pairing:
//        offset = P * I_cols * 64 + ((size_t) p * NB + c_blk) * 128 + lane * 4 + k
//        for lane in [0, 32):
//          k = 0: scale of row (r0 + 2*lane + 0,  c_blk)
//          k = 1: scale of row (r0 + 2*lane + 1,  c_blk)
//          k = 2: scale of row (r0 + 64 + 2*lane, c_blk)
//          k = 3: scale of row (r0 + 64 + 2*lane + 1, c_blk)

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE2__) || defined(__AVX2__) || defined(_M_X64) || defined(_M_AMD64)
#include <immintrin.h>
#define GGML_MXFP4_COL_HAS_SSE2 1
#endif

enum ggml_moe_down_layout {
    GGML_MOE_DOWN_ROW_MAJOR = 0,
    GGML_MOE_DOWN_COL_MXFP4 = 1,
};

static inline bool ggml_mxfp4_col_shape_ok(int64_t I_cols, int64_t L_rows) {
    return I_cols > 0 && L_rows > 0 && (I_cols % 32) == 0 && (L_rows % 128) == 0;
}

static inline size_t ggml_mxfp4_col_nibble_bytes(int64_t I_cols, int64_t L_rows) {
    return (size_t) (L_rows / 128) * (size_t) I_cols * 64u;
}

static inline size_t ggml_mxfp4_col_scale_bytes(int64_t I_cols, int64_t L_rows) {
    return (size_t) (L_rows / 128) * (size_t) (I_cols / 32) * 128u;
}

static inline size_t ggml_mxfp4_col_total_bytes(int64_t I_cols, int64_t L_rows) {
    return ggml_mxfp4_col_nibble_bytes(I_cols, L_rows) + ggml_mxfp4_col_scale_bytes(I_cols, L_rows);
}

#if defined(GGML_MXFP4_COL_HAS_SSE2)
// Fast 16x16 byte matrix transpose using 4 stages of SSE2 unpacklo/unpackhi (works on SSE2/AVX2/AVX-512).
// Input: 16 rows of 16 bytes (row r at in[r*16 + c]). Output: 16 cols of 16 bytes (col c at out[c*16 + r]).
static inline void ggml_mxfp4_transpose_16x16_u8(const uint8_t in[16 * 16], uint8_t out[16 * 16]) {
    __m128i r[16];
    for (int i = 0; i < 16; ++i) {
        r[i] = _mm_loadu_si128((const __m128i *) (in + i * 16));
    }
    __m128i t1[16];
    for (int i = 0; i < 8; ++i) {
        t1[2 * i + 0] = _mm_unpacklo_epi8(r[2 * i + 0], r[2 * i + 1]);
        t1[2 * i + 1] = _mm_unpackhi_epi8(r[2 * i + 0], r[2 * i + 1]);
    }
    __m128i t2[16];
    for (int i = 0; i < 4; ++i) {
        t2[4 * i + 0] = _mm_unpacklo_epi16(t1[4 * i + 0], t1[4 * i + 2]);
        t2[4 * i + 1] = _mm_unpackhi_epi16(t1[4 * i + 0], t1[4 * i + 2]);
        t2[4 * i + 2] = _mm_unpacklo_epi16(t1[4 * i + 1], t1[4 * i + 3]);
        t2[4 * i + 3] = _mm_unpackhi_epi16(t1[4 * i + 1], t1[4 * i + 3]);
    }
    __m128i t3[16];
    for (int i = 0; i < 2; ++i) {
        for (int k = 0; k < 4; ++k) {
            t3[8 * i + 2 * k + 0] = _mm_unpacklo_epi32(t2[8 * i + k], t2[8 * i + 4 + k]);
            t3[8 * i + 2 * k + 1] = _mm_unpackhi_epi32(t2[8 * i + k], t2[8 * i + 4 + k]);
        }
    }
    for (int k = 0; k < 8; ++k) {
        const __m128i c0 = _mm_unpacklo_epi64(t3[k], t3[8 + k]);
        const __m128i c1 = _mm_unpackhi_epi64(t3[k], t3[8 + k]);
        _mm_storeu_si128((__m128i *) (out + (2 * k + 0) * 16), c0);
        _mm_storeu_si128((__m128i *) (out + (2 * k + 1) * 16), c1);
    }
}
#endif

// Vectorized transposer: converts one row-major MXFP4 matrix [I_cols, L_rows] (row stride = (I_cols/32)*17)
// into the column-major striped MXFP4 layout (same byte size).
// src_row_major and dst_col_major MUST NOT alias.
static inline void ggml_repack_mxfp4_row_to_col(
        const void * src_row_major,
        void * dst_col_major,
        int64_t I_cols,
        int64_t L_rows) {
    const int64_t n_stripes = L_rows / 128;
    const int64_t nb        = I_cols / 32;
    const size_t  row_bytes = (size_t) nb * 17u;
    const uint8_t * src = (const uint8_t *) src_row_major;
    uint8_t * dst_nibs   = (uint8_t *) dst_col_major;
    uint8_t * dst_scales = dst_nibs + (size_t) n_stripes * (size_t) I_cols * 64u;

    for (int64_t p = 0; p < n_stripes; ++p) {
        const int64_t r0 = p * 128;
        uint8_t * nib_stripe   = dst_nibs + (size_t) p * (size_t) I_cols * 64u;
        uint8_t * scale_stripe = dst_scales + (size_t) p * (size_t) nb * 128u;

        for (int64_t cb = 0; cb < nb; ++cb) {
            uint8_t * sc_blk = scale_stripe + (size_t) cb * 128u;
            // Pack interleaved 4-byte scale groups for lanes 0..31:
            // [row 2*lane, row 2*lane+1, row 64+2*lane, row 64+2*lane+1]
            for (int lane = 0; lane < 32; ++lane) {
                sc_blk[lane * 4 + 0] = src[(size_t) (r0 + 2 * lane + 0) * row_bytes + (size_t) cb * 17u];
                sc_blk[lane * 4 + 1] = src[(size_t) (r0 + 2 * lane + 1) * row_bytes + (size_t) cb * 17u];
                sc_blk[lane * 4 + 2] = src[(size_t) (r0 + 64 + 2 * lane + 0) * row_bytes + (size_t) cb * 17u];
                sc_blk[lane * 4 + 3] = src[(size_t) (r0 + 64 + 2 * lane + 1) * row_bytes + (size_t) cb * 17u];
            }

#if defined(GGML_MXFP4_COL_HAS_SSE2)
            // Process 4 row groups of 16 rows each: rg in [0..3] covers j = rg*16 .. rg*16 + 15
            // and paired high-nibble rows j + 64.
            // In row-major block_mxfp4, qs[0..15] low nibbles = cols 0..15, high nibbles = cols 16..31.
            uint8_t lo_in[16 * 16], hi_in[16 * 16];
            uint8_t lo_tr[16 * 16], hi_tr[16 * 16];
            const __m128i m0f = _mm_set1_epi8(0x0F);

            for (int rg = 0; rg < 4; ++rg) {
                const int j0 = rg * 16;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t * q_lo_row = src + (size_t) (r0 + j0 + i)      * row_bytes + (size_t) cb * 17u + 1u;
                    const uint8_t * q_hi_row = src + (size_t) (r0 + j0 + 64 + i) * row_bytes + (size_t) cb * 17u + 1u;
                    const __m128i a = _mm_loadu_si128((const __m128i *) q_lo_row);
                    const __m128i b = _mm_loadu_si128((const __m128i *) q_hi_row);
                    // cols 0..15: low nibble of a -> low nibble, low nibble of b -> high nibble
                    const __m128i a_c0 = _mm_and_si128(a, m0f);
                    const __m128i b_c0 = _mm_slli_epi16(_mm_and_si128(b, m0f), 4);
                    _mm_storeu_si128((__m128i *) (lo_in + i * 16), _mm_or_si128(a_c0, b_c0));
                    // cols 16..31: high nibble of a -> low nibble, high nibble of b -> high nibble
                    const __m128i a_c1 = _mm_and_si128(_mm_srli_epi16(a, 4), m0f);
                    const __m128i b_c1 = _mm_and_si128(b, _mm_set1_epi8((char) 0xF0));
                    _mm_storeu_si128((__m128i *) (hi_in + i * 16), _mm_or_si128(a_c1, b_c1));
                }
                ggml_mxfp4_transpose_16x16_u8(lo_in, lo_tr);
                ggml_mxfp4_transpose_16x16_u8(hi_in, hi_tr);

                const int64_t c_base = cb * 32;
                for (int c = 0; c < 16; ++c) {
                    memcpy(nib_stripe + (size_t) (c_base + c)      * 64u + (size_t) j0, lo_tr + c * 16, 16u);
                    memcpy(nib_stripe + (size_t) (c_base + 16 + c) * 64u + (size_t) j0, hi_tr + c * 16, 16u);
                }
            }
#else
            const int64_t c_base = cb * 32;
            for (int j = 0; j < 64; ++j) {
                const uint8_t * q_lo_row = src + (size_t) (r0 + j)      * row_bytes + (size_t) cb * 17u + 1u;
                const uint8_t * q_hi_row = src + (size_t) (r0 + j + 64) * row_bytes + (size_t) cb * 17u + 1u;
                for (int c = 0; c < 16; ++c) {
                    const uint8_t a = q_lo_row[c];
                    const uint8_t b = q_hi_row[c];
                    nib_stripe[(size_t) (c_base + c)      * 64u + (size_t) j] = (uint8_t) ((a & 0x0Fu) | ((b & 0x0Fu) << 4));
                    nib_stripe[(size_t) (c_base + 16 + c) * 64u + (size_t) j] = (uint8_t) ((a >> 4)    | (b & 0xF0u));
                }
            }
#endif
        }
    }
}

// In-place repacking wrapper using a caller-provided scratch buffer of size >= ggml_mxfp4_col_total_bytes(I_cols, L_rows).
static inline void ggml_repack_mxfp4_row_to_col_inplace(
        void * buf,
        void * scratch,
        int64_t I_cols,
        int64_t L_rows) {
    const size_t total = ggml_mxfp4_col_total_bytes(I_cols, L_rows);
    ggml_repack_mxfp4_row_to_col(buf, scratch, I_cols, L_rows);
    memcpy(buf, scratch, total);
}

// Reference scalar dequantizer for column-major striped MXFP4 (for unit testing / verification).
static inline float ggml_mxfp4_col_get_elem(
        const void * col_major,
        int64_t I_cols,
        int64_t L_rows,
        int64_t row,
        int64_t col) {
    static const float lut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t n_stripes = L_rows / 128;
    const int64_t nb        = I_cols / 32;
    const int64_t p         = row / 128;
    const int64_t r_in      = row % 128;
    const int64_t j         = r_in & 63;
    const int     hi        = (int) (r_in >> 6);
    const int64_t cb        = col >> 5;
    const int     lane      = (int) (j >> 1);
    const int     sub       = (int) (j & 1);
    const uint8_t * base    = (const uint8_t *) col_major;
    const uint8_t * nibs    = base + ((size_t) p * (size_t) I_cols + (size_t) col) * 64u;
    const uint8_t * scales  = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                   + ((size_t) p * (size_t) nb + (size_t) cb) * 128u;
    const uint8_t b    = nibs[j];
    const uint8_t code = hi ? (uint8_t) (b >> 4) : (uint8_t) (b & 0x0Fu);
    const uint8_t e    = scales[lane * 4 + hi * 2 + sub];
    uint32_t bits = (e == 0) ? 0x00400000u : ((uint32_t) e << 23);
    float scale_f;
    memcpy(&scale_f, &bits, sizeof(float));
    return lut[code] * scale_f;
}
