#pragma once

#include <stdint.h>
#include <stdbool.h>

// Packed position + 8-bit sequence membership mask for unified multi-sequence pos_mode (2 <= n_seq_max <= 8):
//   bits  0..22: position or rank in [0, GGML_POS_SEQ_POS_MASK] (8,388,607)
//   bits 23..30: 8-bit sequence mask (GGML_POS_SEQ_MASK, shift GGML_POS_SEQ_SHIFT)
//   bit  31    : sign bit (< 0 means empty / padding, e.g. -1)
// When bits 23..30 of tok_pos are 0 (single-sequence / unpacked mode), visibility reduces to the
// plain causal test 0 <= cell_pos <= tok_pos over the full 31-bit non-negative range.
#define GGML_POS_SEQ_SHIFT    23
#define GGML_POS_SEQ_MAX      8
#define GGML_POS_SEQ_POS_MASK 0x007FFFFF
#define GGML_POS_SEQ_MASK     0x7F800000

#if defined(__CUDACC__) || defined(__HIPCC__)
#define GGML_POS_SEQ_HD __host__ __device__ __forceinline__
#else
#define GGML_POS_SEQ_HD static inline
#endif

// Extract position/rank from plain or packed value (non-negative input).
GGML_POS_SEQ_HD int32_t ggml_pos_seq_pos(const int32_t v) {
    return (v & GGML_POS_SEQ_MASK) ? (v & GGML_POS_SEQ_POS_MASK) : v;
}

// Visibility of cell/pool value c for token value t (both I32, < 0 means empty/padding).
// When bits 23..30 of t are 0 (single-seq / unpacked), reduces to plain causal c <= t.
GGML_POS_SEQ_HD bool ggml_pos_seq_visible(const int32_t c, const int32_t t) {
    if (c < 0 || t < 0) {
        return false;
    }
    const int32_t tm = t & GGML_POS_SEQ_MASK;
    if (tm != 0) {
        return ((c & tm) != 0) && ((c & GGML_POS_SEQ_POS_MASK) <= (t & GGML_POS_SEQ_POS_MASK));
    }
    return c <= t;
}

#undef GGML_POS_SEQ_HD
