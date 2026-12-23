#pragma once

// Internal header included only by quant-wmma.cu inside `namespace {}` when QWMMA_HIP is defined.
//
// In-Place 64-Row 128B-Aligned Planar Traits for 25 GGUF Quant Types (ZERO extra VRAM):
//   Every quant type WT has an even super-block byte size SB_BYTES, so 64 * SB_BYTES is ALWAYS
//   an exact multiple of 128 bytes (full RDNA3/4 cache lines, zero straddling).
//
// Uniform Lane Mapping (128 threads = 4 waves per 64-row band):
//   tid  = 0..127 = (wave << 5) | (hi << 4) | l16
//   r64  = 0..63  = (wave << 4) | l16
//   hi   = 0..1   (hi=0 decodes cols [0..7] & [16..23] of each 32-weight sub-block sb8;
//                  hi=1 decodes cols [8..15] & [24..31] of each 32-weight sub-block sb8)
//   Inverse: tid128(r64, hi) = ((r64 >> 4) << 5) | (hi << 4) | (r64 & 15)

// Compact device L1 LUTs (~40 KiB total, initialized once per device by k_p64_init_luts):
__device__ uint2    g_p64_iq3s_f16[512];     // 4 KiB: iq3s_grid[i] / 8 -> { half2(g0,g1), half2(g2,g3) }
__device__ uint2    g_p64_iq3xxs_f16[256];   // 2 KiB: iq3xxs_grid[i] / 8
__device__ u4       g_p64_iq2xxs_f16[256];   // 4 KiB: iq2xxs_grid[i] / 8 -> 8 FP16
__device__ u4       g_p64_iq2xs_f16[512];    // 8 KiB: iq2xs_grid[i] / 8 -> 8 FP16
__device__ u4       g_p64_iq2s_f16[1024];    // 16 KiB: iq2s_grid[i] / 8 -> 8 FP16
__device__ uint32_t g_p64_iq4nl_pair[256];   // 1 KiB: half2(kvalues_iq4nl[a]/64, kvalues_iq4nl[b]/64)
__device__ uint32_t g_p64_mxfp4_pair[256];   // 1 KiB: half2(kvalues_mxfp4[a]*0.5, kvalues_mxfp4[b]*0.5)
__device__ uint32_t g_p64_nvfp4_pair[256];   // 1 KiB: half2(kvalues_mxfp4[a], kvalues_mxfp4[b])
__device__ uint32_t g_p64_iq4k_pair[512];    // 2 KiB: [0..255] iq4k_values[0..15]/64, [256..511] [16..31]/64
__device__ uint32_t g_p64_iq3nl_pair[128];   // 512 B: [0..63] iq3nl_values[0..7]/64, [64..127] [8..15]/64
__device__ uint8_t  g_p64_ksigns[128];       // 128 B: ksigns_iq2xs[0..127]
__device__ uint32_t g_p64_ksigns_swiz[128];  // 512 B: pre-swizzled ((even4 << 12) | (odd4 << 28)) for 1-cycle sign-apply

static __device__ __forceinline__ uint32_t p64_swizzle_signs_8_to_su(const uint32_t s8) {
    const uint32_t ev = ((s8 >> 0) & 1u) | (((s8 >> 2) & 1u) << 1) | (((s8 >> 4) & 1u) << 2) | (((s8 >> 6) & 1u) << 3);
    const uint32_t od = ((s8 >> 1) & 1u) | (((s8 >> 3) & 1u) << 1) | (((s8 >> 5) & 1u) << 2) | (((s8 >> 7) & 1u) << 3);
    return (ev << 12) | (od << 28);
}

static __device__ __forceinline__ uint16_t p64_swizzle_signs_16(const uint8_t s0, const uint8_t s1) {
    const uint32_t e0 = ((s0 >> 0) & 1u) | (((s0 >> 2) & 1u) << 1) | (((s0 >> 4) & 1u) << 2) | (((s0 >> 6) & 1u) << 3);
    const uint32_t e1 = ((s1 >> 0) & 1u) | (((s1 >> 2) & 1u) << 1) | (((s1 >> 4) & 1u) << 2) | (((s1 >> 6) & 1u) << 3);
    const uint32_t o0 = ((s0 >> 1) & 1u) | (((s0 >> 3) & 1u) << 1) | (((s0 >> 5) & 1u) << 2) | (((s0 >> 7) & 1u) << 3);
    const uint32_t o1 = ((s1 >> 1) & 1u) | (((s1 >> 3) & 1u) << 1) | (((s1 >> 5) & 1u) << 2) | (((s1 >> 7) & 1u) << 3);
    return (uint16_t) (e0 | (e1 << 4) | (o0 << 8) | (o1 << 12));
}

static __global__ void __launch_bounds__(256) k_p64_init_luts() {
    const int tid = (int) threadIdx.x;
    for (int i = tid; i < 512; i += 256) {
        const uint32_t g = iq3s_grid[i];
        g_p64_iq3s_f16[i] = make_uint2(
            pack_f16x2((float) ( g        & 0xFFu) * 0.125f, (float) ((g >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g >> 16) & 0xFFu) * 0.125f, (float) ( g >> 24         ) * 0.125f));
    }
    for (int i = tid; i < 256; i += 256) {
        const uint32_t g = iq3xxs_grid[i];
        g_p64_iq3xxs_f16[i] = make_uint2(
            pack_f16x2((float) ( g        & 0xFFu) * 0.125f, (float) ((g >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g >> 16) & 0xFFu) * 0.125f, (float) ( g >> 24         ) * 0.125f));
    }
    for (int i = tid; i < 256; i += 256) {
        const uint2 g = ((const uint2 *) iq2xxs_grid)[i];
        g_p64_iq2xxs_f16[i] = u4{
            pack_f16x2((float) ( g.x        & 0xFFu) * 0.125f, (float) ((g.x >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.x >> 16) & 0xFFu) * 0.125f, (float) ( g.x >> 24         ) * 0.125f),
            pack_f16x2((float) ( g.y        & 0xFFu) * 0.125f, (float) ((g.y >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.y >> 16) & 0xFFu) * 0.125f, (float) ( g.y >> 24         ) * 0.125f)
        };
    }
    for (int i = tid; i < 512; i += 256) {
        const uint2 g = ((const uint2 *) iq2xs_grid)[i];
        g_p64_iq2xs_f16[i] = u4{
            pack_f16x2((float) ( g.x        & 0xFFu) * 0.125f, (float) ((g.x >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.x >> 16) & 0xFFu) * 0.125f, (float) ( g.x >> 24         ) * 0.125f),
            pack_f16x2((float) ( g.y        & 0xFFu) * 0.125f, (float) ((g.y >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.y >> 16) & 0xFFu) * 0.125f, (float) ( g.y >> 24         ) * 0.125f)
        };
    }
    for (int i = tid; i < 1024; i += 256) {
        const uint2 g = ((const uint2 *) iq2s_grid)[i];
        g_p64_iq2s_f16[i] = u4{
            pack_f16x2((float) ( g.x        & 0xFFu) * 0.125f, (float) ((g.x >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.x >> 16) & 0xFFu) * 0.125f, (float) ( g.x >> 24         ) * 0.125f),
            pack_f16x2((float) ( g.y        & 0xFFu) * 0.125f, (float) ((g.y >>  8) & 0xFFu) * 0.125f),
            pack_f16x2((float) ((g.y >> 16) & 0xFFu) * 0.125f, (float) ( g.y >> 24         ) * 0.125f)
        };
    }
    for (int i = tid; i < 256; i += 256) {
        const int a = i & 0xF, b = i >> 4;
        g_p64_iq4nl_pair[i] = pack_f16x2((float) kvalues_iq4nl[a] * (1.0f / 64.0f), (float) kvalues_iq4nl[b] * (1.0f / 64.0f));
        g_p64_mxfp4_pair[i] = pack_f16x2((float) kvalues_mxfp4[a] * 0.5f,           (float) kvalues_mxfp4[b] * 0.5f);
        g_p64_nvfp4_pair[i] = pack_f16x2((float) kvalues_mxfp4[a],                  (float) kvalues_mxfp4[b]);
        g_p64_iq4k_pair[i]       = pack_f16x2((float) iq4k_values[a]      * (1.0f / 64.0f), (float) iq4k_values[b]      * (1.0f / 64.0f));
        g_p64_iq4k_pair[256 + i] = pack_f16x2((float) iq4k_values[16 + a] * (1.0f / 64.0f), (float) iq4k_values[16 + b] * (1.0f / 64.0f));
    }
    for (int i = tid; i < 64; i += 256) {
        const int a = i & 7, b = i >> 3;
        g_p64_iq3nl_pair[i]      = pack_f16x2((float) iq3nl_values[a]     * (1.0f / 64.0f), (float) iq3nl_values[b]     * (1.0f / 64.0f));
        g_p64_iq3nl_pair[64 + i] = pack_f16x2((float) iq3nl_values[8 + a] * (1.0f / 64.0f), (float) iq3nl_values[8 + b] * (1.0f / 64.0f));
    }
    for (int i = tid; i < 128; i += 256) {
        const uint8_t s = ksigns_iq2xs[i];
        g_p64_ksigns[i]      = s;
        g_p64_ksigns_swiz[i] = p64_swizzle_signs_8_to_su(s);
    }
}

static __device__ __forceinline__ int p64_tid(const int r64, const int hi) {
    return ((r64 >> 4) << 5) | (hi << 4) | (r64 & 15);
}

// Fast 2-instruction sign-apply for pre-swizzled su = ((even4 << 12) | (odd4 << 28)) onto positive FP16 grid entries!
static __device__ __forceinline__ u4 p64_signs_scale_swiz_h8(
        const uint32_t h0, const uint32_t h1, const uint32_t h2, const uint32_t h3,
        const uint32_t su, const v2h d2) {
    return u4{
        pack_v2h(unpack_v2h(h0 | ((su << 3) & 0x80008000u)) * d2),
        pack_v2h(unpack_v2h(h1 | ((su << 2) & 0x80008000u)) * d2),
        pack_v2h(unpack_v2h(h2 | ((su << 1) & 0x80008000u)) * d2),
        pack_v2h(unpack_v2h(h3 | ( su       & 0x80008000u)) * d2)
    };
}

// Fast full-rate 1-cycle shift/mask sign-XOR + packed FP16 scale (for unrepacked unswizzled sign bytes)
static __device__ __forceinline__ u4 p64_signs_scale_h8(
        const uint32_t h0, const uint32_t h1, const uint32_t h2, const uint32_t h3,
        const uint32_t s8, const v2h d2) {
    const uint32_t m0 = ((s8 & 0x01u) << 15) | ((s8 & 0x02u) << 30);
    const uint32_t m1 = ((s8 & 0x04u) << 13) | ((s8 & 0x08u) << 28);
    const uint32_t m2 = ((s8 & 0x10u) << 11) | ((s8 & 0x20u) << 26);
    const uint32_t m3 = ((s8 & 0x40u) <<  9) | ((s8 & 0x80u) << 24);
    return u4{
        pack_v2h(unpack_v2h(h0 ^ m0) * d2),
        pack_v2h(unpack_v2h(h1 ^ m1) * d2),
        pack_v2h(unpack_v2h(h2 ^ m2) * d2),
        pack_v2h(unpack_v2h(h3 ^ m3) * d2)
    };
}

// Pack 8 x 4-bit nibbles into interleaved uint32: [w0,w2,w4,w6] in lo16, [w1,w3,w5,w7] in hi16
static __device__ __forceinline__ uint32_t p64_pack8_4b_interleaved(const uint8_t w[8]) {
    return ((uint32_t) (w[0] & 0xFu) <<  0) | ((uint32_t) (w[2] & 0xFu) <<  4) |
           ((uint32_t) (w[4] & 0xFu) <<  8) | ((uint32_t) (w[6] & 0xFu) << 12) |
           ((uint32_t) (w[1] & 0xFu) << 16) | ((uint32_t) (w[3] & 0xFu) << 20) |
           ((uint32_t) (w[5] & 0xFu) << 24) | ((uint32_t) (w[7] & 0xFu) << 28);
}

// Pack 8 x 4-bit nibbles into 4 LUT pair bytes: byte j = w[2j] | (w[2j+1] << 4)
static __device__ __forceinline__ uint32_t p64_pack8_4b_pairs(const uint8_t w[8]) {
    return ((uint32_t) ((w[0] & 0xFu) | ((w[1] & 0xFu) << 4)) <<  0) |
           ((uint32_t) ((w[2] & 0xFu) | ((w[3] & 0xFu) << 4)) <<  8) |
           ((uint32_t) ((w[4] & 0xFu) | ((w[5] & 0xFu) << 4)) << 16) |
           ((uint32_t) ((w[6] & 0xFu) | ((w[7] & 0xFu) << 4)) << 24);
}

// Pack 8 x 2-bit ints into interleaved uint16: [w0,w2,w4,w6] in lo8, [w1,w3,w5,w7] in hi8
static __device__ __forceinline__ uint16_t p64_pack8_2b_interleaved(const uint8_t w[8]) {
    return (uint16_t) (((uint32_t) (w[0] & 3u) <<  0) | ((uint32_t) (w[2] & 3u) <<  2) |
                       ((uint32_t) (w[4] & 3u) <<  4) | ((uint32_t) (w[6] & 3u) <<  6) |
                       ((uint32_t) (w[1] & 3u) <<  8) | ((uint32_t) (w[3] & 3u) << 10) |
                       ((uint32_t) (w[5] & 3u) << 12) | ((uint32_t) (w[7] & 3u) << 14));
}

// Pack 8 x 3-bit ints into interleaved 24-bit uint32: [w0,w2,w4,w6] in [0..11], [w1,w3,w5,w7] in [12..23]
static __device__ __forceinline__ uint32_t p64_pack8_3b_interleaved(const uint8_t w[8]) {
    return ((uint32_t) (w[0] & 7u) <<  0) | ((uint32_t) (w[2] & 7u) <<  3) |
           ((uint32_t) (w[4] & 7u) <<  6) | ((uint32_t) (w[6] & 7u) <<  9) |
           ((uint32_t) (w[1] & 7u) << 12) | ((uint32_t) (w[3] & 7u) << 15) |
           ((uint32_t) (w[5] & 7u) << 18) | ((uint32_t) (w[7] & 7u) << 21);
}

// Pack 8 x 1-bit high bits into interleaved uint8: [h0,h2,h4,h6] in [0..3], [h1,h3,h5,h7] in [4..7]
static __device__ __forceinline__ uint8_t p64_pack8_1b_interleaved(const uint8_t h[8]) {
    return (uint8_t) (((h[0] & 1u) << 0) | ((h[2] & 1u) << 1) | ((h[4] & 1u) << 2) | ((h[6] & 1u) << 3) |
                      ((h[1] & 1u) << 4) | ((h[3] & 1u) << 5) | ((h[5] & 1u) << 6) | ((h[7] & 1u) << 7));
}

// Decode 8 interleaved 4-bit nibbles via FP16 magic (zero v_cvt!): (val + bias) * d2 + m2
static __device__ __forceinline__ u4 p64_dec8_4b_fma(const uint32_t w, const v2h bias, const v2h d2, const v2h m2) {
    return u4{
        pack_v2h((unpack_v2h(( w        & 0x000F000Fu) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((w >>  4) & 0x000F000Fu) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((w >>  8) & 0x000F000Fu) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((w >> 12) & 0x000F000Fu) | 0x64006400u) + bias) * d2 + m2)
    };
}
static __device__ __forceinline__ u4 p64_dec8_4b_mul(const uint32_t w, const v2h bias, const v2h d2) {
    return u4{
        pack_v2h((unpack_v2h(( w        & 0x000F000Fu) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((w >>  4) & 0x000F000Fu) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((w >>  8) & 0x000F000Fu) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((w >> 12) & 0x000F000Fu) | 0x64006400u) + bias) * d2)
    };
}

// Decode 8 interleaved 5-bit ints (4b lo + 1b hi) via FP16 magic!
static __device__ __forceinline__ u4 p64_dec8_5b_fma(
        const uint32_t ql, const uint32_t qh8, const v2h bias, const v2h d2, const v2h m2) {
    const uint32_t uh = (qh8 & 0x0Fu) | ((qh8 & 0xF0u) << 12); // bits [0..3] & [16..19]
    return u4{
        pack_v2h((unpack_v2h((( ql        & 0x000F000Fu) | (( uh       & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h((((ql >>  4) & 0x000F000Fu) | (((uh >> 1) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h((((ql >>  8) & 0x000F000Fu) | (((uh >> 2) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h((((ql >> 12) & 0x000F000Fu) | (((uh >> 3) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2 + m2)
    };
}
static __device__ __forceinline__ u4 p64_dec8_5b_mul(
        const uint32_t ql, const uint32_t qh8, const v2h bias, const v2h d2) {
    const uint32_t uh = (qh8 & 0x0Fu) | ((qh8 & 0xF0u) << 12);
    return u4{
        pack_v2h((unpack_v2h((( ql        & 0x000F000Fu) | (( uh       & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >>  4) & 0x000F000Fu) | (((uh >> 1) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >>  8) & 0x000F000Fu) | (((uh >> 2) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >> 12) & 0x000F000Fu) | (((uh >> 3) & 0x00010001u) << 4)) | 0x64006400u) + bias) * d2)
    };
}

// Decode 8 interleaved 6-bit ints (4b lo + 2b hi) via FP16 magic!
static __device__ __forceinline__ u4 p64_dec8_6b_mul(
        const uint32_t ql, const uint32_t qh16, const v2h bias, const v2h d2) {
    const uint32_t uh = (qh16 & 0xFFu) | ((qh16 & 0xFF00u) << 8);
    return u4{
        pack_v2h((unpack_v2h((( ql        & 0x000F000Fu) | (( uh       & 0x00030003u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >>  4) & 0x000F000Fu) | (((uh >> 2) & 0x00030003u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >>  8) & 0x000F000Fu) | (((uh >> 4) & 0x00030003u) << 4)) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h((((ql >> 12) & 0x000F000Fu) | (((uh >> 6) & 0x00030003u) << 4)) | 0x64006400u) + bias) * d2)
    };
}

// Decode 8 interleaved 3-bit ints via FP16 magic!
static __device__ __forceinline__ u4 p64_dec8_3b_mul(const uint32_t v24, const v2h bias, const v2h d2) {
    const uint32_t u = (v24 & 0x0FFFu) | ((v24 & 0x00FFF000u) << 4);
    return u4{
        pack_v2h((unpack_v2h(( u       & 0x00070007u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 3) & 0x00070007u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 6) & 0x00070007u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 9) & 0x00070007u) | 0x64006400u) + bias) * d2)
    };
}

// Decode 8 interleaved 2-bit ints via FP16 magic!
static __device__ __forceinline__ u4 p64_dec8_2b_fma(const uint32_t v16, const v2h bias, const v2h d2, const v2h m2) {
    const uint32_t u = (v16 & 0xFFu) | ((v16 & 0xFF00u) << 8);
    return u4{
        pack_v2h((unpack_v2h(( u       & 0x00030003u) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((u >> 2) & 0x00030003u) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((u >> 4) & 0x00030003u) | 0x64006400u) + bias) * d2 + m2),
        pack_v2h((unpack_v2h(((u >> 6) & 0x00030003u) | 0x64006400u) + bias) * d2 + m2)
    };
}
static __device__ __forceinline__ u4 p64_dec8_2b_mul(const uint32_t v16, const v2h bias, const v2h d2) {
    const uint32_t u = (v16 & 0xFFu) | ((v16 & 0xFF00u) << 8);
    return u4{
        pack_v2h((unpack_v2h(( u       & 0x00030003u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 2) & 0x00030003u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 4) & 0x00030003u) | 0x64006400u) + bias) * d2),
        pack_v2h((unpack_v2h(((u >> 6) & 0x00030003u) | 0x64006400u) + bias) * d2)
    };
}

// Decode 4 LUT pair bytes (8 weights) via 1 KiB L1 LUT
static __device__ __forceinline__ u4 p64_dec8_pair_lut(const uint32_t w4, const uint32_t * lut, const v2h d2) {
    const uint32_t p0 = lut[ w4        & 0xFFu];
    const uint32_t p1 = lut[(w4 >>  8) & 0xFFu];
    const uint32_t p2 = lut[(w4 >> 16) & 0xFFu];
    const uint32_t p3 = lut[ w4 >> 24         ];
    return u4{
        pack_v2h(unpack_v2h(p0) * d2),
        pack_v2h(unpack_v2h(p1) * d2),
        pack_v2h(unpack_v2h(p2) * d2),
        pack_v2h(unpack_v2h(p3) * d2)
    };
}

// Primary template (unsupported by default)
template <ggml_type WT>
struct p64_traits {
    static constexpr bool SUPPORTED = false;
    static constexpr size_t SB_BYTES = 0;
    static constexpr size_t TILE_BYTES = 0;
};

// =========================================================================================================
// 1. GGML_TYPE_IQ3_S (110 B -> 7,040 B = 55 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ3_S> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq3_s); // 110
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;      // 7,040
    struct Hdr { float d8; uint32_t sc; uint2 qh; };
    struct Raw2 { uint32_t q0, q1; uint32_t s0, s1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq3_s * x = (const block_iq3_s *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        uint32_t sc; memcpy(&sc, x->scales, 4);
        reinterpret_cast<uint32_t *>(dst_tile + 128)[r64] = sc;
        uint2 qh; memcpy(&qh, x->qh, 8);
        reinterpret_cast<uint2 *>(dst_tile + 384)[r64] = qh;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 896 + sb8 * 768;
            const uint8_t * qs = x->qs + sb8 * 8;
            const uint8_t * sg = x->signs + sb8 * 4;
            reinterpret_cast<uint32_t *>(p)[t0] =
                (uint32_t) qs[0] | ((uint32_t) qs[1] << 8) | ((uint32_t) qs[4] << 16) | ((uint32_t) qs[5] << 24);
            reinterpret_cast<uint32_t *>(p)[t1] =
                (uint32_t) qs[2] | ((uint32_t) qs[3] << 8) | ((uint32_t) qs[6] << 16) | ((uint32_t) qs[7] << 24);
            reinterpret_cast<uint16_t *>(p + 512)[t0] = p64_swizzle_signs_16(sg[0], sg[2]);
            reinterpret_cast<uint16_t *>(p + 512)[t1] = p64_swizzle_signs_16(sg[1], sg[3]);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            __half2float(reinterpret_cast<const half *>(tile)[r64]) * 8.0f,
            reinterpret_cast<const uint32_t *>(tile + 128)[r64],
            reinterpret_cast<const uint2 *>(tile + 384)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 896 + (p * 2 + 0) * 768;
        const char * p1 = tile + 896 + (p * 2 + 1) * 768;
        return Raw2{
            reinterpret_cast<const uint32_t *>(p0)[tid],
            reinterpret_cast<const uint32_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 512)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 512)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int hi, u4 out[4]) {
        const int s0 = p * 2, s1 = p * 2 + 1;
        const uint32_t qh_w = (p < 2) ? h.qh.x : h.qh.y;
        const uint32_t qh0 = (qh_w >> ((p & 1) * 16 + 0 + hi * 2)) & 0x33u;
        const uint32_t qh1 = (qh_w >> ((p & 1) * 16 + 8 + hi * 2)) & 0x33u;
        const float d16 = h.d8 * 2.0f;

        // Decode sb8_0 first, then sb8_1 to minimize live VGPRs across LUT lookups!
        const uint2 g0a = g_p64_iq3s_f16[( r.q0        & 0xFFu) | ((qh0 & 0x01u) << 8)];
        const uint2 g0b = g_p64_iq3s_f16[((r.q0 >>  8) & 0xFFu) | ((qh0 & 0x02u) << 7)];
        const uint2 g0c = g_p64_iq3s_f16[((r.q0 >> 16) & 0xFFu) | ((qh0 & 0x10u) << 4)];
        const uint2 g0d = g_p64_iq3s_f16[( r.q0 >> 24         ) | ((qh0 & 0x20u) << 3)];
        const v2h d0 = splat_v2h(fmaf((float) ((h.sc >> (s0 * 4)) & 0xFu), d16, h.d8));
        out[0] = p64_signs_scale_swiz_h8(g0a.x, g0a.y, g0b.x, g0b.y, ((r.s0 & 0x000Fu) << 12) | ((r.s0 & 0x0F00u) << 20), d0);
        out[1] = p64_signs_scale_swiz_h8(g0c.x, g0c.y, g0d.x, g0d.y, ((r.s0 & 0x00F0u) <<  8) | ((r.s0 & 0xF000u) << 16), d0);

        const uint2 g1a = g_p64_iq3s_f16[( r.q1        & 0xFFu) | ((qh1 & 0x01u) << 8)];
        const uint2 g1b = g_p64_iq3s_f16[((r.q1 >>  8) & 0xFFu) | ((qh1 & 0x02u) << 7)];
        const uint2 g1c = g_p64_iq3s_f16[((r.q1 >> 16) & 0xFFu) | ((qh1 & 0x10u) << 4)];
        const uint2 g1d = g_p64_iq3s_f16[( r.q1 >> 24         ) | ((qh1 & 0x20u) << 3)];
        const v2h d1 = splat_v2h(fmaf((float) ((h.sc >> (s1 * 4)) & 0xFu), d16, h.d8));
        out[2] = p64_signs_scale_swiz_h8(g1a.x, g1a.y, g1b.x, g1b.y, ((r.s1 & 0x000Fu) << 12) | ((r.s1 & 0x0F00u) << 20), d1);
        out[3] = p64_signs_scale_swiz_h8(g1c.x, g1c.y, g1d.x, g1d.y, ((r.s1 & 0x00F0u) <<  8) | ((r.s1 & 0xF000u) << 16), d1);
    }
};

// =========================================================================================================
// 2. GGML_TYPE_IQ3_XXS (98 B -> 6,272 B = 49 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ3_XXS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq3_xxs); // 98
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;        // 6,272
    struct Hdr { float d4; };
    struct Raw2 { uint32_t q0, q1, a0, a1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq3_xxs * x = (const block_iq3_xxs *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 128 + sb8 * 768;
            const uint8_t * qs = x->qs + sb8 * 8;
            uint32_t aux32; memcpy(&aux32, x->qs + QK_K / 4 + sb8 * 4, 4);
            reinterpret_cast<uint32_t *>(p)[t0] =
                (uint32_t) qs[0] | ((uint32_t) qs[1] << 8) | ((uint32_t) qs[4] << 16) | ((uint32_t) qs[5] << 24);
            reinterpret_cast<uint32_t *>(p)[t1] =
                (uint32_t) qs[2] | ((uint32_t) qs[3] << 8) | ((uint32_t) qs[6] << 16) | ((uint32_t) qs[7] << 24);
            reinterpret_cast<uint32_t *>(p + 512)[r64] = aux32;
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ __half2float(reinterpret_cast<const half *>(tile)[r64]) * 4.0f };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int r64) {
        const char * p0 = tile + 128 + (p * 2 + 0) * 768;
        const char * p1 = tile + 128 + (p * 2 + 1) * 768;
        return Raw2{
            reinterpret_cast<const uint32_t *>(p0)[tid],
            reinterpret_cast<const uint32_t *>(p1)[tid],
            reinterpret_cast<const uint32_t *>(p0 + 512)[r64],
            reinterpret_cast<const uint32_t *>(p1 + 512)[r64]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int, const int hi, u4 out[4]) {
        const int sh_a = hi * 7;
        const uint32_t su0a = g_p64_ksigns_swiz[(r.a0 >> sh_a) & 127u];
        const uint32_t su0b = g_p64_ksigns_swiz[(r.a0 >> (sh_a + 14)) & 127u];
        const uint2 g0a = g_p64_iq3xxs_f16[ r.q0        & 0xFFu];
        const uint2 g0b = g_p64_iq3xxs_f16[(r.q0 >>  8) & 0xFFu];
        const uint2 g0c = g_p64_iq3xxs_f16[(r.q0 >> 16) & 0xFFu];
        const uint2 g0d = g_p64_iq3xxs_f16[ r.q0 >> 24         ];
        const v2h d0 = splat_v2h(h.d4 * (0.5f + (float) (r.a0 >> 28)));
        out[0] = p64_signs_scale_swiz_h8(g0a.x, g0a.y, g0b.x, g0b.y, su0a, d0);
        out[1] = p64_signs_scale_swiz_h8(g0c.x, g0c.y, g0d.x, g0d.y, su0b, d0);

        const uint32_t su1a = g_p64_ksigns_swiz[(r.a1 >> sh_a) & 127u];
        const uint32_t su1b = g_p64_ksigns_swiz[(r.a1 >> (sh_a + 14)) & 127u];
        const uint2 g1a = g_p64_iq3xxs_f16[ r.q1        & 0xFFu];
        const uint2 g1b = g_p64_iq3xxs_f16[(r.q1 >>  8) & 0xFFu];
        const uint2 g1c = g_p64_iq3xxs_f16[(r.q1 >> 16) & 0xFFu];
        const uint2 g1d = g_p64_iq3xxs_f16[ r.q1 >> 24         ];
        const v2h d1 = splat_v2h(h.d4 * (0.5f + (float) (r.a1 >> 28)));
        out[2] = p64_signs_scale_swiz_h8(g1a.x, g1a.y, g1b.x, g1b.y, su1a, d1);
        out[3] = p64_signs_scale_swiz_h8(g1c.x, g1c.y, g1d.x, g1d.y, su1b, d1);
    }
};

// =========================================================================================================
// 3. GGML_TYPE_Q3_K (110 B -> 7,040 B = 55 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q3_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_q3_K); // 110
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;     // 7,040
    struct Hdr { float d; uint32_t sc0, sc1, sc2; };
    struct Raw2 { uint32_t a0, a1, b0, b1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q3_K * x = (const block_q3_K *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        // Unpack all 16 x 6-bit unsigned scales into 3 contiguous uint32_t (16 * 6 = 96 bits)
        uint32_t sc[3] = { 0u, 0u, 0u };
#pragma unroll
        for (int ib16 = 0; ib16 < 16; ++ib16) {
            const uint32_t us =
                ib16 <  4 ? ((x->scales[ib16 - 0] & 0xFu) | (((uint32_t) (x->scales[ib16 + 8] >> 0) & 3u) << 4)) :
                ib16 <  8 ? ((x->scales[ib16 - 0] & 0xFu) | (((uint32_t) (x->scales[ib16 + 4] >> 2) & 3u) << 4)) :
                ib16 < 12 ? ((x->scales[ib16 - 8] >>  4)  | (((uint32_t) (x->scales[ib16 + 0] >> 4) & 3u) << 4)) :
                            ((x->scales[ib16 - 8] >>  4)  | (((uint32_t) (x->scales[ib16 - 4] >> 6) & 3u) << 4));
            const int bit = ib16 * 6;
            const int w = bit >> 5, s = bit & 31;
            sc[w] |= (us << s);
            if (s > 26) sc[w + 1] |= (us >> (32 - s));
        }
        reinterpret_cast<uint32_t *>(dst_tile + 128)[r64] = sc[0];
        reinterpret_cast<uint32_t *>(dst_tile + 384)[r64] = sc[1];
        reinterpret_cast<uint32_t *>(dst_tile + 640)[r64] = sc[2];

        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const int n = sb8 >> 2;
            const int j = sb8 & 3;
            const uint8_t m = (uint8_t) (1u << (4 * n + j));
            const int sh = 2 * j;
            const uint8_t * qs = x->qs + 32 * n;
            uint8_t v[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                v[l] = (uint8_t) (((qs[l] >> sh) & 3u) | ((x->hmask[l] & m) ? 4u : 0u));
            }
            const uint32_t g0 = p64_pack8_3b_interleaved(v +  0); // hi=0 first8
            const uint32_t g1 = p64_pack8_3b_interleaved(v +  8); // hi=1 first8
            const uint32_t g2 = p64_pack8_3b_interleaved(v + 16); // hi=0 second8
            const uint32_t g3 = p64_pack8_3b_interleaved(v + 24); // hi=1 second8
            char * p = dst_tile + 896 + sb8 * 768;
            reinterpret_cast<uint32_t *>(p)[t0] = g0 | ((g2 & 0xFFu) << 24);
            reinterpret_cast<uint16_t *>(p + 512)[t0] = (uint16_t) (g2 >> 8);
            reinterpret_cast<uint32_t *>(p)[t1] = g1 | ((g3 & 0xFFu) << 24);
            reinterpret_cast<uint16_t *>(p + 512)[t1] = (uint16_t) (g3 >> 8);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            __half2float(reinterpret_cast<const half *>(tile)[r64]),
            reinterpret_cast<const uint32_t *>(tile + 128)[r64],
            reinterpret_cast<const uint32_t *>(tile + 384)[r64],
            reinterpret_cast<const uint32_t *>(tile + 640)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 896 + (p * 2 + 0) * 768;
        const char * p1 = tile + 896 + (p * 2 + 1) * 768;
        return Raw2{
            reinterpret_cast<const uint32_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 512)[tid],
            reinterpret_cast<const uint32_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 512)[tid]
        };
    }
    static __device__ __forceinline__ v2h get_sc(const Hdr & h, const int ib16) {
        const int bit = ib16 * 6, s = bit & 31;
        const uint32_t lo  = (bit < 32) ? h.sc0 : (bit < 64 ? h.sc1 : h.sc2);
        const uint32_t hiw = (bit < 32) ? h.sc1 : h.sc2;
        const uint32_t raw = (s <= 26) ? ((lo >> s) & 63u) : (((lo >> s) | (hiw << (32 - s))) & 63u);
        return splat_v2h(h.d * (float) ((int) raw - 32));
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1028.0f, (_Float16) -1028.0f };
        const int ib0 = p * 4;
        out[0] = p64_dec8_3b_mul(r.a0,                       bias, get_sc(h, ib0 + 0));
        out[1] = p64_dec8_3b_mul((r.a0 >> 24) | (r.a1 << 8), bias, get_sc(h, ib0 + 1));
        out[2] = p64_dec8_3b_mul(r.b0,                       bias, get_sc(h, ib0 + 2));
        out[3] = p64_dec8_3b_mul((r.b0 >> 24) | (r.b1 << 8), bias, get_sc(h, ib0 + 3));
    }
};

// =========================================================================================================
// 4. GGML_TYPE_IQ4_XS (136 B -> 8,704 B = 68 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ4_XS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq4_xs); // 136
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;       // 8,704
    struct Hdr { float d64; uint32_t sch, scl; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq4_xs * x = (const block_iq4_xs *) src_blk;
        uint32_t scl; memcpy(&scl, x->scales_l, 4);
        const uint16_t dh = __builtin_bit_cast(uint16_t, x->d);
        reinterpret_cast<uint2 *>(dst_tile)[r64] = make_uint2((uint32_t) dh | ((uint32_t) x->scales_h << 16), scl);
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + sb8 * 16;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j]     & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j]     >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 512 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(hi0));
            p[t1] = make_uint2(p64_pack8_4b_pairs(lo1), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint2 hdr = reinterpret_cast<const uint2 *>(tile)[r64];
        const half d_h = __builtin_bit_cast(half, (uint16_t) (hdr.x & 0xFFFFu));
        return Hdr{ __half2float(d_h) * 64.0f, hdr.x >> 16, hdr.y };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 512 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 512 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const int s0 = p * 2, s1 = p * 2 + 1;
        const int ls0 = (int) (((h.scl >> (s0 * 4)) & 0xFu) | (((h.sch >> (s0 * 2)) & 3u) << 4)) - 32;
        const int ls1 = (int) (((h.scl >> (s1 * 4)) & 0xFu) | (((h.sch >> (s1 * 2)) & 3u) << 4)) - 32;
        const v2h d0 = splat_v2h(h.d64 * (float) ls0);
        const v2h d1 = splat_v2h(h.d64 * (float) ls1);
        out[0] = p64_dec8_pair_lut(r.q0.x, g_p64_iq4nl_pair, d0);
        out[1] = p64_dec8_pair_lut(r.q0.y, g_p64_iq4nl_pair, d0);
        out[2] = p64_dec8_pair_lut(r.q1.x, g_p64_iq4nl_pair, d1);
        out[3] = p64_dec8_pair_lut(r.q1.y, g_p64_iq4nl_pair, d1);
    }
};

// =========================================================================================================
// 5. GGML_TYPE_Q2_K (84 B -> 5,376 B = 42 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q2_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_q2_K); // 84
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;     // 5,376
    struct Hdr { float d, dmin; uint4 sc; };
    struct Raw2 { uint32_t q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q2_K * x = (const block_q2_K *) src_blk;
        uint32_t dm; memcpy(&dm, &x->dm, 4);
        uint4 sc; memcpy(&sc, x->scales, 16);
        reinterpret_cast<uint32_t *>(dst_tile)[r64] = dm;
        reinterpret_cast<uint4 *>(dst_tile + 256)[r64] = sc;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const int n = sb8 >> 2;
            const int sh = 2 * (sb8 & 3);
            const uint8_t * qs = x->qs + 32 * n;
            uint8_t v[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) v[l] = (uint8_t) ((qs[l] >> sh) & 3u);
            uint32_t * p = reinterpret_cast<uint32_t *>(dst_tile + 1280 + sb8 * 512);
            p[t0] = (uint32_t) p64_pack8_2b_interleaved(v + 0) | ((uint32_t) p64_pack8_2b_interleaved(v + 16) << 16);
            p[t1] = (uint32_t) p64_pack8_2b_interleaved(v + 8) | ((uint32_t) p64_pack8_2b_interleaved(v + 24) << 16);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const half2 dm = __builtin_bit_cast(half2, reinterpret_cast<const uint32_t *>(tile)[r64]);
        return Hdr{ __half2float(dm.x), __half2float(dm.y), reinterpret_cast<const uint4 *>(tile + 256)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint32_t *>(tile + 1280 + (p * 2 + 0) * 512)[tid],
            reinterpret_cast<const uint32_t *>(tile + 1280 + (p * 2 + 1) * 512)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        const uint32_t sc4 = (p == 0) ? h.sc.x : (p == 1 ? h.sc.y : (p == 2 ? h.sc.z : h.sc.w));
        auto sc_dm = [&](const uint32_t b, v2h & d2, v2h & m2) {
            d2 = splat_v2h(h.d * (float) (b & 0xFu));
            m2 = splat_v2h(-h.dmin * (float) ((b >> 4) & 0xFu));
        };
        v2h d2, m2;
        sc_dm(sc4,       d2, m2); out[0] = p64_dec8_2b_fma(r.q0 & 0xFFFFu, bias, d2, m2);
        sc_dm(sc4 >>  8, d2, m2); out[1] = p64_dec8_2b_fma(r.q0 >> 16,     bias, d2, m2);
        sc_dm(sc4 >> 16, d2, m2); out[2] = p64_dec8_2b_fma(r.q1 & 0xFFFFu, bias, d2, m2);
        sc_dm(sc4 >> 24, d2, m2); out[3] = p64_dec8_2b_fma(r.q1 >> 16,     bias, d2, m2);
    }
};

// =========================================================================================================
// 6. GGML_TYPE_IQ2_S (82 B -> 5,248 B = 41 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ2_S> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq2_s); // 82
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;      // 5,248
    struct Hdr { float d2; uint2 sc, qh; };
    struct Raw2 { uint32_t q0, q1, s0, s1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq2_s * x = (const block_iq2_s *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        uint2 sc; memcpy(&sc, x->scales, 8);
        uint2 qh; memcpy(&qh, x->qh, 8);
        reinterpret_cast<uint2 *>(dst_tile + 128)[r64] = sc;
        reinterpret_cast<uint2 *>(dst_tile + 640)[r64] = qh;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 1152 + sb8 * 512;
            const uint8_t * qs = x->qs + sb8 * 4;
            const uint8_t * sg = x->qs + QK_K / 8 + sb8 * 4;
            reinterpret_cast<uint16_t *>(p)[t0]       = (uint16_t) ((uint32_t) qs[0] | ((uint32_t) qs[2] << 8));
            reinterpret_cast<uint16_t *>(p)[t1]       = (uint16_t) ((uint32_t) qs[1] | ((uint32_t) qs[3] << 8));
            reinterpret_cast<uint16_t *>(p + 256)[t0] = p64_swizzle_signs_16(sg[0], sg[2]);
            reinterpret_cast<uint16_t *>(p + 256)[t1] = p64_swizzle_signs_16(sg[1], sg[3]);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            __half2float(reinterpret_cast<const half *>(tile)[r64]) * 2.0f,
            reinterpret_cast<const uint2 *>(tile + 128)[r64],
            reinterpret_cast<const uint2 *>(tile + 640)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 1152 + (p * 2 + 0) * 512;
        const char * p1 = tile + 1152 + (p * 2 + 1) * 512;
        return Raw2{
            reinterpret_cast<const uint16_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 256)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 256)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int hi, u4 out[4]) {
        const uint32_t sc_w = (p < 2) ? h.sc.x : h.sc.y;
        const uint32_t qh_w = (p < 2) ? h.qh.x : h.qh.y;
        const int sh16 = (p & 1) * 16;
        const uint32_t sc0 = (sc_w >> (sh16 + 0)) & 0xFFu;
        const uint32_t sc1 = (sc_w >> (sh16 + 8)) & 0xFFu;
        const uint32_t qh0 = (qh_w >> (sh16 + 0 + hi * 2));
        const uint32_t qh1 = (qh_w >> (sh16 + 8 + hi * 2));

        const u4 g0a = g_p64_iq2s_f16[(r.q0 & 0xFFu) | ((qh0 & 3u) << 8)];
        const u4 g0b = g_p64_iq2s_f16[(r.q0 >> 8   ) | (((qh0 >> 4) & 3u) << 8)];
        out[0] = p64_signs_scale_swiz_h8(g0a.x, g0a.y, g0a.z, g0a.w, ((r.s0 & 0x000Fu) << 12) | ((r.s0 & 0x0F00u) << 20), splat_v2h(h.d2 * (0.5f + (float) (sc0 & 0xFu))));
        out[1] = p64_signs_scale_swiz_h8(g0b.x, g0b.y, g0b.z, g0b.w, ((r.s0 & 0x00F0u) <<  8) | ((r.s0 & 0xF000u) << 16), splat_v2h(h.d2 * (0.5f + (float) (sc0 >> 4))));

        const u4 g1a = g_p64_iq2s_f16[(r.q1 & 0xFFu) | ((qh1 & 3u) << 8)];
        const u4 g1b = g_p64_iq2s_f16[(r.q1 >> 8   ) | (((qh1 >> 4) & 3u) << 8)];
        out[2] = p64_signs_scale_swiz_h8(g1a.x, g1a.y, g1a.z, g1a.w, ((r.s1 & 0x000Fu) << 12) | ((r.s1 & 0x0F00u) << 20), splat_v2h(h.d2 * (0.5f + (float) (sc1 & 0xFu))));
        out[3] = p64_signs_scale_swiz_h8(g1b.x, g1b.y, g1b.z, g1b.w, ((r.s1 & 0x00F0u) <<  8) | ((r.s1 & 0xF000u) << 16), splat_v2h(h.d2 * (0.5f + (float) (sc1 >> 4))));
    }
};

// =========================================================================================================
// 7. GGML_TYPE_IQ2_XS (74 B -> 4,736 B = 37 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ2_XS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq2_xs); // 74
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;       // 4,736
    struct Hdr { float d2; uint2 sc; };
    struct Raw2 { uint32_t q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq2_xs * x = (const block_iq2_xs *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        uint2 sc; memcpy(&sc, x->scales, 8);
        reinterpret_cast<uint2 *>(dst_tile + 128)[r64] = sc;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint16_t * qs = x->qs + sb8 * 4;
            uint32_t * p = reinterpret_cast<uint32_t *>(dst_tile + 640 + sb8 * 512);
            p[t0] = (uint32_t) qs[0] | ((uint32_t) qs[2] << 16);
            p[t1] = (uint32_t) qs[1] | ((uint32_t) qs[3] << 16);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            __half2float(reinterpret_cast<const half *>(tile)[r64]) * 2.0f,
            reinterpret_cast<const uint2 *>(tile + 128)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint32_t *>(tile + 640 + (p * 2 + 0) * 512)[tid],
            reinterpret_cast<const uint32_t *>(tile + 640 + (p * 2 + 1) * 512)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t sc_w = (p < 2) ? h.sc.x : h.sc.y;
        const int sh16 = (p & 1) * 16;
        const uint32_t sc0 = (sc_w >> (sh16 + 0)) & 0xFFu;
        const uint32_t sc1 = (sc_w >> (sh16 + 8)) & 0xFFu;
        const uint32_t a0 = r.q0 & 0xFFFFu, b0 = r.q0 >> 16;
        const uint32_t a1 = r.q1 & 0xFFFFu, b1 = r.q1 >> 16;

        const u4 g0a = g_p64_iq2xs_f16[a0 & 511u];
        const u4 g0b = g_p64_iq2xs_f16[b0 & 511u];
        out[0] = p64_signs_scale_swiz_h8(g0a.x, g0a.y, g0a.z, g0a.w, g_p64_ksigns_swiz[a0 >> 9], splat_v2h(h.d2 * (0.5f + (float) (sc0 & 0xFu))));
        out[1] = p64_signs_scale_swiz_h8(g0b.x, g0b.y, g0b.z, g0b.w, g_p64_ksigns_swiz[b0 >> 9], splat_v2h(h.d2 * (0.5f + (float) (sc0 >> 4))));

        const u4 g1a = g_p64_iq2xs_f16[a1 & 511u];
        const u4 g1b = g_p64_iq2xs_f16[b1 & 511u];
        out[2] = p64_signs_scale_swiz_h8(g1a.x, g1a.y, g1a.z, g1a.w, g_p64_ksigns_swiz[a1 >> 9], splat_v2h(h.d2 * (0.5f + (float) (sc1 & 0xFu))));
        out[3] = p64_signs_scale_swiz_h8(g1b.x, g1b.y, g1b.z, g1b.w, g_p64_ksigns_swiz[b1 >> 9], splat_v2h(h.d2 * (0.5f + (float) (sc1 >> 4))));
    }
};

// =========================================================================================================
// 8. GGML_TYPE_IQ2_XXS (66 B -> 4,224 B = 33 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ2_XXS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq2_xxs); // 66
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;        // 4,224
    struct Hdr { float d2; };
    struct Raw2 { uint32_t q0, q1, a0, a1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq2_xxs * x = (const block_iq2_xxs *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 128 + sb8 * 512;
            const uint16_t * q2 = x->qs + sb8 * 4;
            const uint8_t * aux8 = (const uint8_t *) q2;
            reinterpret_cast<uint16_t *>(p)[t0] = (uint16_t) ((uint32_t) aux8[0] | ((uint32_t) aux8[2] << 8));
            reinterpret_cast<uint16_t *>(p)[t1] = (uint16_t) ((uint32_t) aux8[1] | ((uint32_t) aux8[3] << 8));
            reinterpret_cast<uint32_t *>(p + 256)[r64] = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ __half2float(reinterpret_cast<const half *>(tile)[r64]) * 2.0f };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int r64) {
        const char * p0 = tile + 128 + (p * 2 + 0) * 512;
        const char * p1 = tile + 128 + (p * 2 + 1) * 512;
        return Raw2{
            reinterpret_cast<const uint16_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p1)[tid],
            reinterpret_cast<const uint32_t *>(p0 + 256)[r64],
            reinterpret_cast<const uint32_t *>(p1 + 256)[r64]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int, const int hi, u4 out[4]) {
        const int sh = hi * 7;
        const u4 g0a = g_p64_iq2xxs_f16[r.q0 & 0xFFu];
        const u4 g0b = g_p64_iq2xxs_f16[r.q0 >> 8];
        const v2h d0 = splat_v2h(h.d2 * (0.5f + (float) (r.a0 >> 28)));
        out[0] = p64_signs_scale_swiz_h8(g0a.x, g0a.y, g0a.z, g0a.w, g_p64_ksigns_swiz[(r.a0 >> sh) & 127u],        d0);
        out[1] = p64_signs_scale_swiz_h8(g0b.x, g0b.y, g0b.z, g0b.w, g_p64_ksigns_swiz[(r.a0 >> (sh + 14)) & 127u], d0);

        const u4 g1a = g_p64_iq2xxs_f16[r.q1 & 0xFFu];
        const u4 g1b = g_p64_iq2xxs_f16[r.q1 >> 8];
        const v2h d1 = splat_v2h(h.d2 * (0.5f + (float) (r.a1 >> 28)));
        out[2] = p64_signs_scale_swiz_h8(g1a.x, g1a.y, g1a.z, g1a.w, g_p64_ksigns_swiz[(r.a1 >> sh) & 127u],        d1);
        out[3] = p64_signs_scale_swiz_h8(g1b.x, g1b.y, g1b.z, g1b.w, g_p64_ksigns_swiz[(r.a1 >> (sh + 14)) & 127u], d1);
    }
};

// =========================================================================================================
// 9. GGML_TYPE_Q8_0 (272 B = 8x34 B -> 17,408 B = 136 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q8_0> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_q8_0); // 272
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 17,408
    struct Hdr { uint4 d8; };
    struct Raw2 { uint4 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q8_0 * x = (const block_q8_0 *) src_blk;
        uint16_t dh[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) dh[sb8] = __builtin_bit_cast(uint16_t, x[sb8].d);
        uint4 d8; memcpy(&d8, dh, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = d8;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
        auto pack4 = [](const int8_t * q) -> uint32_t {
            const uint32_t u0 = (uint8_t) (q[0] ^ 0x80), u1 = (uint8_t) (q[1] ^ 0x80);
            const uint32_t u2 = (uint8_t) (q[2] ^ 0x80), u3 = (uint8_t) (q[3] ^ 0x80);
            return u0 | (u2 << 8) | (u1 << 16) | (u3 << 24);
        };
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const int8_t * qs = x[sb8].qs;
            uint4 * p = reinterpret_cast<uint4 *>(dst_tile + 1024 + sb8 * 2048);
            p[t0] = make_uint4(pack4(qs +  0), pack4(qs +  4), pack4(qs + 16), pack4(qs + 20));
            p[t1] = make_uint4(pack4(qs +  8), pack4(qs + 12), pack4(qs + 24), pack4(qs + 28));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint4 *>(tile + 1024 + (p * 2 + 0) * 2048)[tid],
            reinterpret_cast<const uint4 *>(tile + 1024 + (p * 2 + 1) * 2048)[tid]
        };
    }
    static __device__ __forceinline__ u4 dec8_q8(const uint32_t w0, const uint32_t w1, const v2h d2) {
        const v2h bias = { (_Float16) -1152.0f, (_Float16) -1152.0f };
        return u4{
            pack_v2h((unpack_v2h(( w0       & 0x00FF00FFu) | 0x64006400u) + bias) * d2),
            pack_v2h((unpack_v2h(((w0 >> 8) & 0x00FF00FFu) | 0x64006400u) + bias) * d2),
            pack_v2h((unpack_v2h(( w1       & 0x00FF00FFu) | 0x64006400u) + bias) * d2),
            pack_v2h((unpack_v2h(((w1 >> 8) & 0x00FF00FFu) | 0x64006400u) + bias) * d2)
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t dp = (p == 0) ? h.d8.x : (p == 1 ? h.d8.y : (p == 2 ? h.d8.z : h.d8.w));
        const half2 dh = __builtin_bit_cast(half2, dp);
        const v2h d0 = { (_Float16) dh.x, (_Float16) dh.x };
        const v2h d1 = { (_Float16) dh.y, (_Float16) dh.y };
        out[0] = dec8_q8(r.q0.x, r.q0.y, d0);
        out[1] = dec8_q8(r.q0.z, r.q0.w, d0);
        out[2] = dec8_q8(r.q1.x, r.q1.y, d1);
        out[3] = dec8_q8(r.q1.z, r.q1.w, d1);
    }
};

// =========================================================================================================
// 10. GGML_TYPE_Q4_K (144 B -> 9,216 B = 72 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q4_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_q4_K); // 144
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;     // 9,216
    struct Hdr { float d, dmin; uint32_t sc03, mn03, sc47, mn47; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q4_K * x = (const block_q4_K *) src_blk;
        uint4 hdr; memcpy(&hdr, x, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = hdr;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + (sb8 >> 1) * 32;
            const int sh = (sb8 & 1) * 4;
            uint8_t w[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) w[l] = (uint8_t) ((qs[l] >> sh) & 0xFu);
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 1024 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_interleaved(w + 0), p64_pack8_4b_interleaved(w + 16));
            p[t1] = make_uint2(p64_pack8_4b_interleaved(w + 8), p64_pack8_4b_interleaved(w + 24));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint4 m = reinterpret_cast<const uint4 *>(tile)[r64];
        const half2 dm = __builtin_bit_cast(half2, m.x);
        return Hdr{
            __half2float(dm.x), __half2float(dm.y),
            m.y & 0x3F3F3F3Fu,
            m.z & 0x3F3F3F3Fu,
            (m.w & 0x0F0F0F0Fu) | ((m.y >> 2) & 0x30303030u),
            ((m.w >> 4) & 0x0F0F0F0Fu) | ((m.z >> 2) & 0x30303030u)
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void get_sc(const Hdr & h, const int sb8, v2h & d2, v2h & m2) {
        const int sh = (sb8 & 3) * 8;
        d2 = splat_v2h(h.d * (float) (((sb8 < 4 ? h.sc03 : h.sc47) >> sh) & 0xFFu));
        m2 = splat_v2h(-h.dmin * (float) (((sb8 < 4 ? h.mn03 : h.mn47) >> sh) & 0xFFu));
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        v2h d2, m2;
        get_sc(h, p * 2 + 0, d2, m2);
        out[0] = p64_dec8_4b_fma(r.q0.x, bias, d2, m2);
        out[1] = p64_dec8_4b_fma(r.q0.y, bias, d2, m2);
        get_sc(h, p * 2 + 1, d2, m2);
        out[2] = p64_dec8_4b_fma(r.q1.x, bias, d2, m2);
        out[3] = p64_dec8_4b_fma(r.q1.y, bias, d2, m2);
    }
};

// =========================================================================================================
// 11. GGML_TYPE_Q5_K (176 B -> 11,264 B = 88 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q5_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_q5_K); // 176
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;     // 11,264
    struct Hdr { float d, dmin; uint32_t sc03, mn03, sc47, mn47; };
    struct Raw2 { uint2 q0, q1; uint32_t h0, h1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q5_K * x = (const block_q5_K *) src_blk;
        uint4 hdr; memcpy(&hdr, x, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = hdr;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + (sb8 >> 1) * 32;
            const int sh = (sb8 & 1) * 4;
            const uint8_t hm = (uint8_t) (1u << sb8);
            uint8_t wl[32], wh[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                wl[l] = (uint8_t) ((qs[l] >> sh) & 0xFu);
                wh[l] = (x->qh[l] & hm) ? 1u : 0u;
            }
            char * p = dst_tile + 1024 + sb8 * 1280;
            reinterpret_cast<uint2 *>(p)[t0] = make_uint2(p64_pack8_4b_interleaved(wl + 0), p64_pack8_4b_interleaved(wl + 16));
            reinterpret_cast<uint2 *>(p)[t1] = make_uint2(p64_pack8_4b_interleaved(wl + 8), p64_pack8_4b_interleaved(wl + 24));
            reinterpret_cast<uint16_t *>(p + 1024)[t0] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(wh + 0) | ((uint32_t) p64_pack8_1b_interleaved(wh + 16) << 8));
            reinterpret_cast<uint16_t *>(p + 1024)[t1] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(wh + 8) | ((uint32_t) p64_pack8_1b_interleaved(wh + 24) << 8));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint4 m = reinterpret_cast<const uint4 *>(tile)[r64];
        const half2 dm = __builtin_bit_cast(half2, m.x);
        return Hdr{
            __half2float(dm.x), __half2float(dm.y),
            m.y & 0x3F3F3F3Fu,
            m.z & 0x3F3F3F3Fu,
            (m.w & 0x0F0F0F0Fu) | ((m.y >> 2) & 0x30303030u),
            ((m.w >> 4) & 0x0F0F0F0Fu) | ((m.z >> 2) & 0x30303030u)
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 1024 + (p * 2 + 0) * 1280;
        const char * p1 = tile + 1024 + (p * 2 + 1) * 1280;
        return Raw2{
            reinterpret_cast<const uint2 *>(p0)[tid],
            reinterpret_cast<const uint2 *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 1024)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 1024)[tid]
        };
    }
    static __device__ __forceinline__ void get_sc(const Hdr & h, const int sb8, v2h & d2, v2h & m2) {
        const int sh = (sb8 & 3) * 8;
        d2 = splat_v2h(h.d * (float) (((sb8 < 4 ? h.sc03 : h.sc47) >> sh) & 0xFFu));
        m2 = splat_v2h(-h.dmin * (float) (((sb8 < 4 ? h.mn03 : h.mn47) >> sh) & 0xFFu));
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        v2h d2, m2;
        get_sc(h, p * 2 + 0, d2, m2);
        out[0] = p64_dec8_5b_fma(r.q0.x, r.h0 & 0xFFu, bias, d2, m2);
        out[1] = p64_dec8_5b_fma(r.q0.y, r.h0 >> 8,    bias, d2, m2);
        get_sc(h, p * 2 + 1, d2, m2);
        out[2] = p64_dec8_5b_fma(r.q1.x, r.h1 & 0xFFu, bias, d2, m2);
        out[3] = p64_dec8_5b_fma(r.q1.y, r.h1 >> 8,    bias, d2, m2);
    }
};

// =========================================================================================================
// 12. GGML_TYPE_Q6_K (210 B -> 13,440 B = 105 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q6_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_q6_K); // 210
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;     // 13,440
    struct Hdr { float d; uint4 sc; };
    struct Raw2 { uint2 ql0, ql1; uint32_t qh0, qh1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q6_K * x = (const block_q6_K *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        uint4 sc; memcpy(&sc, x->scales, 16);
        reinterpret_cast<uint4 *>(dst_tile + 128)[r64] = sc;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const int ip = sb8 >> 2;
            const int qgrp = sb8 & 3;
            const uint8_t * ql = x->ql + 64 * ip + ((qgrp & 1) ? 32 : 0);
            const uint8_t * qh = x->qh + 32 * ip;
            const int ql_sh = (qgrp & 2) ? 4 : 0;
            const int qh_sh = 2 * qgrp;
            uint8_t wl[32], wh[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                wl[l] = (uint8_t) ((ql[l] >> ql_sh) & 0xFu);
                wh[l] = (uint8_t) ((qh[l] >> qh_sh) & 3u);
            }
            char * p = dst_tile + 1152 + sb8 * 1536;
            reinterpret_cast<uint2 *>(p)[t0] = make_uint2(p64_pack8_4b_interleaved(wl + 0), p64_pack8_4b_interleaved(wl + 16));
            reinterpret_cast<uint2 *>(p)[t1] = make_uint2(p64_pack8_4b_interleaved(wl + 8), p64_pack8_4b_interleaved(wl + 24));
            reinterpret_cast<uint32_t *>(p + 1024)[t0] = (uint32_t) p64_pack8_2b_interleaved(wh + 0) | ((uint32_t) p64_pack8_2b_interleaved(wh + 16) << 16);
            reinterpret_cast<uint32_t *>(p + 1024)[t1] = (uint32_t) p64_pack8_2b_interleaved(wh + 8) | ((uint32_t) p64_pack8_2b_interleaved(wh + 24) << 16);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            __half2float(reinterpret_cast<const half *>(tile)[r64]),
            reinterpret_cast<const uint4 *>(tile + 128)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 1152 + (p * 2 + 0) * 1536;
        const char * p1 = tile + 1152 + (p * 2 + 1) * 1536;
        return Raw2{
            reinterpret_cast<const uint2 *>(p0)[tid],
            reinterpret_cast<const uint2 *>(p1)[tid],
            reinterpret_cast<const uint32_t *>(p0 + 1024)[tid],
            reinterpret_cast<const uint32_t *>(p1 + 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1056.0f, (_Float16) -1056.0f };
        const uint32_t sc4 = (p == 0) ? h.sc.x : (p == 1 ? h.sc.y : (p == 2 ? h.sc.z : h.sc.w));
        out[0] = p64_dec8_6b_mul(r.ql0.x, r.qh0 & 0xFFFFu, bias, splat_v2h(h.d * (float) (int8_t) (sc4 & 0xFFu)));
        out[1] = p64_dec8_6b_mul(r.ql0.y, r.qh0 >> 16,     bias, splat_v2h(h.d * (float) (int8_t) ((sc4 >>  8) & 0xFFu)));
        out[2] = p64_dec8_6b_mul(r.ql1.x, r.qh1 & 0xFFFFu, bias, splat_v2h(h.d * (float) (int8_t) ((sc4 >> 16) & 0xFFu)));
        out[3] = p64_dec8_6b_mul(r.ql1.y, r.qh1 >> 16,     bias, splat_v2h(h.d * (float) (int8_t) (sc4 >> 24)));
    }
};

// =========================================================================================================
// 13. GGML_TYPE_IQ4_NL (144 B = 8x18 B -> 9,216 B = 72 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ4_NL> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_iq4_nl); // 144
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;            // 9,216
    struct Hdr { uint4 d8; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq4_nl * x = (const block_iq4_nl *) src_blk;
        uint16_t dh[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) dh[sb8] = __builtin_bit_cast(uint16_t, x[sb8].d);
        uint4 d8; memcpy(&d8, dh, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = d8;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 1024 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(hi0));
            p[t1] = make_uint2(p64_pack8_4b_pairs(lo1), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t dp = (p == 0) ? h.d8.x : (p == 1 ? h.d8.y : (p == 2 ? h.d8.z : h.d8.w));
        const half2 dh = __builtin_bit_cast(half2, dp);
        const v2h d0 = splat_v2h(__half2float(dh.x) * 64.0f);
        const v2h d1 = splat_v2h(__half2float(dh.y) * 64.0f);
        out[0] = p64_dec8_pair_lut(r.q0.x, g_p64_iq4nl_pair, d0);
        out[1] = p64_dec8_pair_lut(r.q0.y, g_p64_iq4nl_pair, d0);
        out[2] = p64_dec8_pair_lut(r.q1.x, g_p64_iq4nl_pair, d1);
        out[3] = p64_dec8_pair_lut(r.q1.y, g_p64_iq4nl_pair, d1);
    }
};

// =========================================================================================================
// 14. GGML_TYPE_MXFP4 (136 B = 8x17 B -> 8,704 B = 68 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_MXFP4> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_mxfp4); // 136
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;           // 8,704
    struct Hdr { uint2 e8; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_mxfp4 * x = (const block_mxfp4 *) src_blk;
        uint8_t eb[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) eb[sb8] = x[sb8].e;
        uint2 e8; memcpy(&e8, eb, 8);
        reinterpret_cast<uint2 *>(dst_tile)[r64] = e8;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 512 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(hi0));
            p[t1] = make_uint2(p64_pack8_4b_pairs(lo1), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint2 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 512 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 512 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t ew = (p < 2) ? h.e8.x : h.e8.y;
        const int sh = (p & 1) * 16;
        const v2h d0 = splat_v2h(ggml_cuda_e8m0_to_fp32((uint8_t) ((ew >> (sh + 0)) & 0xFFu)));
        const v2h d1 = splat_v2h(ggml_cuda_e8m0_to_fp32((uint8_t) ((ew >> (sh + 8)) & 0xFFu)));
        out[0] = p64_dec8_pair_lut(r.q0.x, g_p64_mxfp4_pair, d0);
        out[1] = p64_dec8_pair_lut(r.q0.y, g_p64_mxfp4_pair, d0);
        out[2] = p64_dec8_pair_lut(r.q1.x, g_p64_mxfp4_pair, d1);
        out[3] = p64_dec8_pair_lut(r.q1.y, g_p64_mxfp4_pair, d1);
    }
};

// =========================================================================================================
// 15. GGML_TYPE_NVFP4 (144 B = 4x36 B -> 9,216 B = 72 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_NVFP4> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 4u * sizeof(block_nvfp4); // 144
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;           // 9,216
    struct Hdr { uint4 d16; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_nvfp4 * x = (const block_nvfp4 *) src_blk;
        uint8_t db[16];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            for (int s = 0; s < 4; ++s) db[b * 4 + s] = x[b].d[s];
        }
        uint4 d16; memcpy(&d16, db, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = d16;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const int b = sb8 >> 1;
            const uint8_t * qs0 = x[b].qs + (sb8 & 1) * 16 + 0; // first 16 weights: lo=0..7, hi=8..15
            const uint8_t * qs1 = x[b].qs + (sb8 & 1) * 16 + 8; // second 16 weights: lo=16..23, hi=24..31
            uint8_t lo0[8], hi0[8], lo1[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs0[j] & 0xFu; hi0[j] = qs0[j] >> 4;
                lo1[j] = qs1[j] & 0xFu; hi1[j] = qs1[j] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 1024 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(lo1));
            p[t1] = make_uint2(p64_pack8_4b_pairs(hi0), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t d4 = (p == 0) ? h.d16.x : (p == 1 ? h.d16.y : (p == 2 ? h.d16.z : h.d16.w));
        out[0] = p64_dec8_pair_lut(r.q0.x, g_p64_nvfp4_pair, splat_v2h(ggml_cuda_ue4m3_to_fp32((uint8_t) ( d4        & 0xFFu))));
        out[1] = p64_dec8_pair_lut(r.q0.y, g_p64_nvfp4_pair, splat_v2h(ggml_cuda_ue4m3_to_fp32((uint8_t) ((d4 >>  8) & 0xFFu))));
        out[2] = p64_dec8_pair_lut(r.q1.x, g_p64_nvfp4_pair, splat_v2h(ggml_cuda_ue4m3_to_fp32((uint8_t) ((d4 >> 16) & 0xFFu))));
        out[3] = p64_dec8_pair_lut(r.q1.y, g_p64_nvfp4_pair, splat_v2h(ggml_cuda_ue4m3_to_fp32((uint8_t) ( d4 >> 24         ))));
    }
};

// =========================================================================================================
// 16. GGML_TYPE_Q4_0 (144 B = 8x18 B -> 9,216 B = 72 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q4_0> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_q4_0); // 144
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 9,216
    struct Hdr { uint4 d8; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q4_0 * x = (const block_q4_0 *) src_blk;
        uint16_t dh[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) dh[sb8] = __builtin_bit_cast(uint16_t, x[sb8].d);
        uint4 d8; memcpy(&d8, dh, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = d8;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 1024 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_interleaved(lo0), p64_pack8_4b_interleaved(hi0));
            p[t1] = make_uint2(p64_pack8_4b_interleaved(lo1), p64_pack8_4b_interleaved(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1032.0f, (_Float16) -1032.0f };
        const uint32_t dp = (p == 0) ? h.d8.x : (p == 1 ? h.d8.y : (p == 2 ? h.d8.z : h.d8.w));
        const half2 dh = __builtin_bit_cast(half2, dp);
        const v2h d0 = { (_Float16) dh.x, (_Float16) dh.x };
        const v2h d1 = { (_Float16) dh.y, (_Float16) dh.y };
        out[0] = p64_dec8_4b_mul(r.q0.x, bias, d0);
        out[1] = p64_dec8_4b_mul(r.q0.y, bias, d0);
        out[2] = p64_dec8_4b_mul(r.q1.x, bias, d1);
        out[3] = p64_dec8_4b_mul(r.q1.y, bias, d1);
    }
};

// =========================================================================================================
// 17. GGML_TYPE_Q4_1 (160 B = 8x20 B -> 10,240 B = 80 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q4_1> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_q4_1); // 160
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 10,240
    struct Hdr { uint4 dm03, dm47; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q4_1 * x = (const block_q4_1 *) src_blk;
        uint32_t dm[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) memcpy(&dm[sb8], &x[sb8].dm, 4);
        uint4 a, b; memcpy(&a, dm, 16); memcpy(&b, dm + 4, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = a;
        reinterpret_cast<uint4 *>(dst_tile + 1024)[r64] = b;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 2048 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_interleaved(lo0), p64_pack8_4b_interleaved(hi0));
            p[t1] = make_uint2(p64_pack8_4b_interleaved(lo1), p64_pack8_4b_interleaved(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64], reinterpret_cast<const uint4 *>(tile + 1024)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 2048 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 2048 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        const uint4 g = (p < 2) ? h.dm03 : h.dm47;
        const uint32_t u0 = (p & 1) ? g.z : g.x;
        const uint32_t u1 = (p & 1) ? g.w : g.y;
        const half2 dm0 = __builtin_bit_cast(half2, u0), dm1 = __builtin_bit_cast(half2, u1);
        const v2h d0 = { (_Float16) dm0.x, (_Float16) dm0.x }, m0 = { (_Float16) dm0.y, (_Float16) dm0.y };
        const v2h d1 = { (_Float16) dm1.x, (_Float16) dm1.x }, m1 = { (_Float16) dm1.y, (_Float16) dm1.y };
        out[0] = p64_dec8_4b_fma(r.q0.x, bias, d0, m0);
        out[1] = p64_dec8_4b_fma(r.q0.y, bias, d0, m0);
        out[2] = p64_dec8_4b_fma(r.q1.x, bias, d1, m1);
        out[3] = p64_dec8_4b_fma(r.q1.y, bias, d1, m1);
    }
};

// =========================================================================================================
// 18. GGML_TYPE_Q5_0 (176 B = 8x22 B -> 11,264 B = 88 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q5_0> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_q5_0); // 176
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 11,264
    struct Hdr { uint4 d8; };
    struct Raw2 { uint2 q0, q1; uint32_t h0, h1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q5_0 * x = (const block_q5_0 *) src_blk;
        uint16_t dh[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) dh[sb8] = __builtin_bit_cast(uint16_t, x[sb8].d);
        uint4 d8; memcpy(&d8, dh, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = d8;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            uint32_t qh; memcpy(&qh, x[sb8].qh, 4);
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8], hlo0[8], hlo1[8], hhi0[8], hhi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j]  = qs[j] & 0xFu; lo1[j]  = qs[j + 8] & 0xFu;
                hi0[j]  = qs[j] >> 4;   hi1[j]  = qs[j + 8] >> 4;
                hlo0[j] = (qh >> (j +  0)) & 1u; hlo1[j] = (qh >> (j +  8)) & 1u;
                hhi0[j] = (qh >> (j + 16)) & 1u; hhi1[j] = (qh >> (j + 24)) & 1u;
            }
            char * p = dst_tile + 1024 + sb8 * 1280;
            reinterpret_cast<uint2 *>(p)[t0] = make_uint2(p64_pack8_4b_interleaved(lo0), p64_pack8_4b_interleaved(hi0));
            reinterpret_cast<uint2 *>(p)[t1] = make_uint2(p64_pack8_4b_interleaved(lo1), p64_pack8_4b_interleaved(hi1));
            reinterpret_cast<uint16_t *>(p + 1024)[t0] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(hlo0) | ((uint32_t) p64_pack8_1b_interleaved(hhi0) << 8));
            reinterpret_cast<uint16_t *>(p + 1024)[t1] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(hlo1) | ((uint32_t) p64_pack8_1b_interleaved(hhi1) << 8));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 1024 + (p * 2 + 0) * 1280;
        const char * p1 = tile + 1024 + (p * 2 + 1) * 1280;
        return Raw2{
            reinterpret_cast<const uint2 *>(p0)[tid],
            reinterpret_cast<const uint2 *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 1024)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1040.0f, (_Float16) -1040.0f };
        const uint32_t dp = (p == 0) ? h.d8.x : (p == 1 ? h.d8.y : (p == 2 ? h.d8.z : h.d8.w));
        const half2 dh = __builtin_bit_cast(half2, dp);
        const v2h d0 = { (_Float16) dh.x, (_Float16) dh.x };
        const v2h d1 = { (_Float16) dh.y, (_Float16) dh.y };
        out[0] = p64_dec8_5b_mul(r.q0.x, r.h0 & 0xFFu, bias, d0);
        out[1] = p64_dec8_5b_mul(r.q0.y, r.h0 >> 8,    bias, d0);
        out[2] = p64_dec8_5b_mul(r.q1.x, r.h1 & 0xFFu, bias, d1);
        out[3] = p64_dec8_5b_mul(r.q1.y, r.h1 >> 8,    bias, d1);
    }
};

// =========================================================================================================
// 19. GGML_TYPE_Q5_1 (192 B = 8x24 B -> 12,288 B = 96 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q5_1> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 8u * sizeof(block_q5_1); // 192
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 12,288
    struct Hdr { uint4 dm03, dm47; };
    struct Raw2 { uint2 q0, q1; uint32_t h0, h1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q5_1 * x = (const block_q5_1 *) src_blk;
        uint32_t dm[8];
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) memcpy(&dm[sb8], &x[sb8].dm, 4);
        uint4 a, b; memcpy(&a, dm, 16); memcpy(&b, dm + 4, 16);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = a;
        reinterpret_cast<uint4 *>(dst_tile + 1024)[r64] = b;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            uint32_t qh; memcpy(&qh, x[sb8].qh, 4);
            const uint8_t * qs = x[sb8].qs;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8], hlo0[8], hlo1[8], hhi0[8], hhi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j]  = qs[j] & 0xFu; lo1[j]  = qs[j + 8] & 0xFu;
                hi0[j]  = qs[j] >> 4;   hi1[j]  = qs[j + 8] >> 4;
                hlo0[j] = (qh >> (j +  0)) & 1u; hlo1[j] = (qh >> (j +  8)) & 1u;
                hhi0[j] = (qh >> (j + 16)) & 1u; hhi1[j] = (qh >> (j + 24)) & 1u;
            }
            char * p = dst_tile + 2048 + sb8 * 1280;
            reinterpret_cast<uint2 *>(p)[t0] = make_uint2(p64_pack8_4b_interleaved(lo0), p64_pack8_4b_interleaved(hi0));
            reinterpret_cast<uint2 *>(p)[t1] = make_uint2(p64_pack8_4b_interleaved(lo1), p64_pack8_4b_interleaved(hi1));
            reinterpret_cast<uint16_t *>(p + 1024)[t0] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(hlo0) | ((uint32_t) p64_pack8_1b_interleaved(hhi0) << 8));
            reinterpret_cast<uint16_t *>(p + 1024)[t1] = (uint16_t) ((uint32_t) p64_pack8_1b_interleaved(hlo1) | ((uint32_t) p64_pack8_1b_interleaved(hhi1) << 8));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint4 *>(tile)[r64], reinterpret_cast<const uint4 *>(tile + 1024)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 2048 + (p * 2 + 0) * 1280;
        const char * p1 = tile + 2048 + (p * 2 + 1) * 1280;
        return Raw2{
            reinterpret_cast<const uint2 *>(p0)[tid],
            reinterpret_cast<const uint2 *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 1024)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
        const uint4 g = (p < 2) ? h.dm03 : h.dm47;
        const uint32_t u0 = (p & 1) ? g.z : g.x;
        const uint32_t u1 = (p & 1) ? g.w : g.y;
        const half2 dm0 = __builtin_bit_cast(half2, u0), dm1 = __builtin_bit_cast(half2, u1);
        const v2h d0 = { (_Float16) dm0.x, (_Float16) dm0.x }, m0 = { (_Float16) dm0.y, (_Float16) dm0.y };
        const v2h d1 = { (_Float16) dm1.x, (_Float16) dm1.x }, m1 = { (_Float16) dm1.y, (_Float16) dm1.y };
        out[0] = p64_dec8_5b_fma(r.q0.x, r.h0 & 0xFFu, bias, d0, m0);
        out[1] = p64_dec8_5b_fma(r.q0.y, r.h0 >> 8,    bias, d0, m0);
        out[2] = p64_dec8_5b_fma(r.q1.x, r.h1 & 0xFFu, bias, d1, m1);
        out[3] = p64_dec8_5b_fma(r.q1.y, r.h1 >> 8,    bias, d1, m1);
    }
};

// =========================================================================================================
// 20. GGML_TYPE_Q2_0 (72 B = 4x18 B -> 4,608 B = 36 x 128B) — ZERO LUT, pure FP16 bit-magic!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_Q2_0> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = 4u * sizeof(block_q2_0); // 72
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;          // 4,608
    struct Hdr { uint2 d4; };
    struct Raw2 { uint32_t q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_q2_0 * x = (const block_q2_0 *) src_blk;
        uint16_t dh[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) dh[b] = __builtin_bit_cast(uint16_t, x[b].d);
        uint2 d4; memcpy(&d4, dh, 8);
        reinterpret_cast<uint2 *>(dst_tile)[r64] = d4;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x[sb8 >> 1].qs + (sb8 & 1) * 8;
            uint8_t v[32];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                v[b * 4 + 0] = (qs[b] >> 0) & 3u; v[b * 4 + 1] = (qs[b] >> 2) & 3u;
                v[b * 4 + 2] = (qs[b] >> 4) & 3u; v[b * 4 + 3] = (qs[b] >> 6) & 3u;
            }
            uint32_t * p = reinterpret_cast<uint32_t *>(dst_tile + 512 + sb8 * 512);
            p[t0] = (uint32_t) p64_pack8_2b_interleaved(v + 0) | ((uint32_t) p64_pack8_2b_interleaved(v + 16) << 16);
            p[t1] = (uint32_t) p64_pack8_2b_interleaved(v + 8) | ((uint32_t) p64_pack8_2b_interleaved(v + 24) << 16);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ reinterpret_cast<const uint2 *>(tile)[r64] };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint32_t *>(tile + 512 + (p * 2 + 0) * 512)[tid],
            reinterpret_cast<const uint32_t *>(tile + 512 + (p * 2 + 1) * 512)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const v2h bias = { (_Float16) -1025.0f, (_Float16) -1025.0f };
        const half2 dh = __builtin_bit_cast(half2, (p < 2) ? h.d4.x : h.d4.y);
        const _Float16 d = (p & 1) ? (_Float16) dh.y : (_Float16) dh.x;
        const v2h d2 = { d, d };
        out[0] = p64_dec8_2b_mul(r.q0 & 0xFFFFu, bias, d2);
        out[1] = p64_dec8_2b_mul(r.q0 >> 16,     bias, d2);
        out[2] = p64_dec8_2b_mul(r.q1 & 0xFFFFu, bias, d2);
        out[3] = p64_dec8_2b_mul(r.q1 >> 16,     bias, d2);
    }
};

// =========================================================================================================
// 21. GGML_TYPE_IQ1_S (50 B -> 3,200 B = 25 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ1_S> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq1_s); // 50
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;      // 3,200
    struct Hdr { float d; };
    struct Raw2 { uint32_t q0, q1, h0, h1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq1_s * x = (const block_iq1_s *) src_blk;
        reinterpret_cast<half *>(dst_tile)[r64] = x->d;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 128 + sb8 * 384;
            const uint8_t * qs = x->qs + sb8 * 4;
            reinterpret_cast<uint16_t *>(p)[t0] = (uint16_t) ((uint32_t) qs[0] | ((uint32_t) qs[2] << 8));
            reinterpret_cast<uint16_t *>(p)[t1] = (uint16_t) ((uint32_t) qs[1] | ((uint32_t) qs[3] << 8));
            reinterpret_cast<uint16_t *>(p + 256)[r64] = x->qh[sb8];
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{ __half2float(reinterpret_cast<const half *>(tile)[r64]) };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int r64) {
        const char * p0 = tile + 128 + (p * 2 + 0) * 384;
        const char * p1 = tile + 128 + (p * 2 + 1) * 384;
        return Raw2{
            reinterpret_cast<const uint16_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 256)[r64],
            reinterpret_cast<const uint16_t *>(p1 + 256)[r64]
        };
    }
    static __device__ __forceinline__ u4 dec8_iq1(const uint32_t g0, const float d, const float delta) {
        const uint32_t lo = g0 & 0x0f0f0f0fu;
        const uint32_t hi = (g0 >> 4) & 0x0f0f0f0fu;
        return u4{
            pack_f16x2(d * ((float) (int8_t) (lo & 0xFFu) + delta), d * ((float) (int8_t) ((lo >>  8) & 0xFFu) + delta)),
            pack_f16x2(d * ((float) (int8_t) ((lo >> 16) & 0xFFu) + delta), d * ((float) (int8_t) (lo >> 24) + delta)),
            pack_f16x2(d * ((float) (int8_t) (hi & 0xFFu) + delta), d * ((float) (int8_t) ((hi >>  8) & 0xFFu) + delta)),
            pack_f16x2(d * ((float) (int8_t) ((hi >> 16) & 0xFFu) + delta), d * ((float) (int8_t) (hi >> 24) + delta))
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int, const int hi, u4 out[4]) {
        const float d0 = h.d * (float) (2 * ((r.h0 >> 12) & 7u) + 1);
        const float dl0 = (r.h0 & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const float d1 = h.d * (float) (2 * ((r.h1 >> 12) & 7u) + 1);
        const float dl1 = (r.h1 & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
        const int sh0 = 3 * hi, sh1 = 6 + 3 * hi;
        out[0] = dec8_iq1(iq1s_grid_gpu[(r.q0 & 0xFFu) | (((r.h0 >> sh0) & 7u) << 8)], d0, dl0);
        out[1] = dec8_iq1(iq1s_grid_gpu[(r.q0 >> 8   ) | (((r.h0 >> sh1) & 7u) << 8)], d0, dl0);
        out[2] = dec8_iq1(iq1s_grid_gpu[(r.q1 & 0xFFu) | (((r.h1 >> sh0) & 7u) << 8)], d1, dl1);
        out[3] = dec8_iq1(iq1s_grid_gpu[(r.q1 >> 8   ) | (((r.h1 >> sh1) & 7u) << 8)], d1, dl1);
    }
};

// =========================================================================================================
// 22. GGML_TYPE_IQ1_M (56 B -> 3,584 B = 28 x 128B)
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ1_M> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq1_m); // 56
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;      // 3,584
    struct Hdr { float d; uint2 sc; };
    struct Raw2 { uint32_t q0, q1, h0, h1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq1_m * x = (const block_iq1_m *) src_blk;
        uint2 sc; memcpy(&sc, x->scales, 8);
        reinterpret_cast<uint2 *>(dst_tile)[r64] = sc;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            char * p = dst_tile + 512 + sb8 * 384;
            const uint8_t * qs = x->qs + sb8 * 4;
            reinterpret_cast<uint16_t *>(p)[t0] = (uint16_t) ((uint32_t) qs[0] | ((uint32_t) qs[2] << 8));
            reinterpret_cast<uint16_t *>(p)[t1] = (uint16_t) ((uint32_t) qs[1] | ((uint32_t) qs[3] << 8));
            reinterpret_cast<uint16_t *>(p + 256)[r64] = (uint16_t) ((uint32_t) x->qh[2 * sb8] | ((uint32_t) x->qh[2 * sb8 + 1] << 8));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint2 sc = reinterpret_cast<const uint2 *>(tile)[r64];
        const uint16_t s0 = sc.x & 0xFFFFu, s1 = sc.x >> 16, s2 = sc.y & 0xFFFFu, s3 = sc.y >> 16;
        iq1m_scale_t scale;
        scale.u16 = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
        return Hdr{ __half2float(scale.f16), sc };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int r64) {
        const char * p0 = tile + 512 + (p * 2 + 0) * 384;
        const char * p1 = tile + 512 + (p * 2 + 1) * 384;
        return Raw2{
            reinterpret_cast<const uint16_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 256)[r64],
            reinterpret_cast<const uint16_t *>(p1 + 256)[r64]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int hi, u4 out[4]) {
        const uint32_t sc16 = ((p < 2 ? h.sc.x : h.sc.y) >> ((p & 1) * 16)) & 0xFFFFu;
        const float d0a = h.d * (float) (2 * ((sc16 >> 0) & 7u) + 1);
        const float d0b = h.d * (float) (2 * ((sc16 >> 3) & 7u) + 1);
        const float d1a = h.d * (float) (2 * ((sc16 >> 6) & 7u) + 1);
        const float d1b = h.d * (float) (2 * ((sc16 >> 9) & 7u) + 1);
        const int sh = hi * 4;
        const uint32_t h0a = (r.h0 >> (0 + sh)) & 0xFu, h0b = (r.h0 >> (8 + sh)) & 0xFu;
        const uint32_t h1a = (r.h1 >> (0 + sh)) & 0xFu, h1b = (r.h1 >> (8 + sh)) & 0xFu;
        out[0] = p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[(r.q0 & 0xFFu) | ((h0a & 7u) << 8)], d0a, (h0a & 8u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
        out[1] = p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[(r.q0 >> 8   ) | ((h0b & 7u) << 8)], d0b, (h0b & 8u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
        out[2] = p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[(r.q1 & 0xFFu) | ((h1a & 7u) << 8)], d1a, (h1a & 8u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
        out[3] = p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[(r.q1 >> 8   ) | ((h1b & 7u) << 8)], d1b, (h1b & 8u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    }
};

// =========================================================================================================
// 23. GGML_TYPE_IQ4_KS (140 B -> 8,960 B = 70 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ4_KS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq4_ks); // 140
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;       // 8,960
    struct Hdr { float d64; uint2 sc; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq4_ks * x = (const block_iq4_ks *) src_blk;
        reinterpret_cast<float *>(dst_tile)[r64] = x->d;
        uint2 sc; memcpy(&sc, x->scales, 8);
        reinterpret_cast<uint2 *>(dst_tile + 256)[r64] = sc;
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + sb8 * 16;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 768 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(hi0));
            p[t1] = make_uint2(p64_pack8_4b_pairs(lo1), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        return Hdr{
            reinterpret_cast<const float *>(tile)[r64] * 64.0f,
            reinterpret_cast<const uint2 *>(tile + 256)[r64]
        };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 768 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 768 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t sw = (p < 2) ? h.sc.x : h.sc.y;
        const int sh = (p & 1) * 16;
        const uint32_t sb0 = (sw >> (sh + 0)) & 0xFFu;
        const uint32_t sb1 = (sw >> (sh + 8)) & 0xFFu;
        const v2h d0 = splat_v2h(h.d64 * (float) ((int) (sb0 & 254u) - 127));
        const v2h d1 = splat_v2h(h.d64 * (float) ((int) (sb1 & 254u) - 127));
        const uint32_t * lut0 = g_p64_iq4k_pair + ((sb0 & 1u) << 8);
        const uint32_t * lut1 = g_p64_iq4k_pair + ((sb1 & 1u) << 8);
        out[0] = p64_dec8_pair_lut(r.q0.x, lut0, d0);
        out[1] = p64_dec8_pair_lut(r.q0.y, lut0, d0);
        out[2] = p64_dec8_pair_lut(r.q1.x, lut1, d1);
        out[3] = p64_dec8_pair_lut(r.q1.y, lut1, d1);
    }
};

// =========================================================================================================
// 24. GGML_TYPE_IQ4_K (144 B -> 9,216 B = 72 x 128B) — 630+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ4_K> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq4_k); // 144
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;      // 9,216
    struct Hdr { float d64; uint32_t extra, sh; uint2 sl; };
    struct Raw2 { uint2 q0, q1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq4_k * x = (const block_iq4_k *) src_blk;
        uint32_t sl0, sl1, sh;
        memcpy(&sl0, x->scales_l + 0, 4);
        memcpy(&sl1, x->scales_l + 4, 4);
        memcpy(&sh,  x->scales_h,     4);
        const uint16_t dh = __builtin_bit_cast(uint16_t, x->d);
        reinterpret_cast<uint4 *>(dst_tile)[r64] = make_uint4((uint32_t) dh | ((uint32_t) x->extra << 16), sh, sl0, sl1);
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + sb8 * 16;
            uint8_t lo0[8], lo1[8], hi0[8], hi1[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lo0[j] = qs[j] & 0xFu; lo1[j] = qs[j + 8] & 0xFu;
                hi0[j] = qs[j] >> 4;   hi1[j] = qs[j + 8] >> 4;
            }
            uint2 * p = reinterpret_cast<uint2 *>(dst_tile + 1024 + sb8 * 1024);
            p[t0] = make_uint2(p64_pack8_4b_pairs(lo0), p64_pack8_4b_pairs(hi0));
            p[t1] = make_uint2(p64_pack8_4b_pairs(lo1), p64_pack8_4b_pairs(hi1));
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint4 m = reinterpret_cast<const uint4 *>(tile)[r64];
        const half d_h = __builtin_bit_cast(half, (uint16_t) (m.x & 0xFFFFu));
        return Hdr{ __half2float(d_h) * 64.0f, m.x >> 16, m.y, make_uint2(m.z, m.w) };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        return Raw2{
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 0) * 1024)[tid],
            reinterpret_cast<const uint2 *>(tile + 1024 + (p * 2 + 1) * 1024)[tid]
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const uint32_t slw = (p < 2) ? h.sl.x : h.sl.y;
        const int sb_lo = p * 2;
        auto dec1 = [&](const uint32_t w4, const int sb8, const int h_idx) -> u4 {
            const int ib = 2 * sb8 + h_idx;
            const uint32_t sl_b = (slw >> ((sb8 & 3) * 8)) & 0xFFu;
            const int ls = (int) (((sl_b >> (4 * h_idx)) & 0xFu) | (((h.sh >> (2 * ib)) & 3u) << 4)) - 32;
            const uint32_t * lut = g_p64_iq4k_pair + (((h.extra >> ib) & 1u) << 8);
            return p64_dec8_pair_lut(w4, lut, splat_v2h(h.d64 * (float) ls));
        };
        out[0] = dec1(r.q0.x, sb_lo + 0, 0);
        out[1] = dec1(r.q0.y, sb_lo + 0, 1);
        out[2] = dec1(r.q1.x, sb_lo + 1, 0);
        out[3] = dec1(r.q1.y, sb_lo + 1, 1);
    }
};

// =========================================================================================================
// 25. GGML_TYPE_IQ3_KS (104 B -> 6,656 B = 52 x 128B) — 500+ GB/s!
// =========================================================================================================
template <>
struct p64_traits<GGML_TYPE_IQ3_KS> {
    static constexpr bool   SUPPORTED  = true;
    static constexpr size_t SB_BYTES   = sizeof(block_iq3_ks); // 104
    static constexpr size_t TILE_BYTES = 64u * SB_BYTES;       // 6,656
    struct Hdr { float d64; uint32_t extra, sc; };
    struct Raw2 { uint32_t a0, a1, b0, b1; };

    static __device__ __forceinline__ void repack_row(const char * src_blk, char * dst_tile, const int r64) {
        const block_iq3_ks * x = (const block_iq3_ks *) src_blk;
        uint32_t sc; memcpy(&sc, x->scales, 4);
        const uint16_t dh = __builtin_bit_cast(uint16_t, x->d);
        reinterpret_cast<uint2 *>(dst_tile)[r64] = make_uint2((uint32_t) dh | ((uint32_t) x->extra << 16), sc);
        const int t0 = p64_tid(r64, 0), t1 = p64_tid(r64, 1);
        auto pack8_3b_pairs = [](const uint8_t * v) -> uint32_t {
            // 4 x 6-bit pairs: (v[2j] | (v[2j+1] << 3)) at bits 6*j
            return ((uint32_t) (v[0] | (v[1] << 3)) <<  0) |
                   ((uint32_t) (v[2] | (v[3] << 3)) <<  6) |
                   ((uint32_t) (v[4] | (v[5] << 3)) << 12) |
                   ((uint32_t) (v[6] | (v[7] << 3)) << 18);
        };
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs = x->qs + 32 * (sb8 >> 2);
            const int sh_l = 2 * (sb8 & 3);
            uint8_t v[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                v[l] = (uint8_t) (((qs[l] >> sh_l) & 3u) | (((x->qh[l] >> sb8) & 1u) << 2));
            }
            const uint32_t g0 = pack8_3b_pairs(v +  0);
            const uint32_t g1 = pack8_3b_pairs(v +  8);
            const uint32_t g2 = pack8_3b_pairs(v + 16);
            const uint32_t g3 = pack8_3b_pairs(v + 24);
            char * p = dst_tile + 512 + sb8 * 768;
            reinterpret_cast<uint32_t *>(p)[t0] = g0 | ((g2 & 0xFFu) << 24);
            reinterpret_cast<uint16_t *>(p + 512)[t0] = (uint16_t) (g2 >> 8);
            reinterpret_cast<uint32_t *>(p)[t1] = g1 | ((g3 & 0xFFu) << 24);
            reinterpret_cast<uint16_t *>(p + 512)[t1] = (uint16_t) (g3 >> 8);
        }
    }
    static __device__ __forceinline__ Hdr load_hdr(const char * tile, const int r64) {
        const uint2 m = reinterpret_cast<const uint2 *>(tile)[r64];
        const half d_h = __builtin_bit_cast(half, (uint16_t) (m.x & 0xFFFFu));
        return Hdr{ __half2float(d_h) * 64.0f, m.x >> 16, m.y };
    }
    static __device__ __forceinline__ Raw2 load_raw2(const char * tile, const int p, const int tid, const int) {
        const char * p0 = tile + 512 + (p * 2 + 0) * 768;
        const char * p1 = tile + 512 + (p * 2 + 1) * 768;
        return Raw2{
            reinterpret_cast<const uint32_t *>(p0)[tid],
            reinterpret_cast<const uint16_t *>(p0 + 512)[tid],
            reinterpret_cast<const uint32_t *>(p1)[tid],
            reinterpret_cast<const uint16_t *>(p1 + 512)[tid]
        };
    }
    static __device__ __forceinline__ u4 dec8_iq3nl(const uint32_t v24, const uint32_t * lut, const v2h d2) {
        const uint32_t p0 = lut[ v24        & 63u];
        const uint32_t p1 = lut[(v24 >>  6) & 63u];
        const uint32_t p2 = lut[(v24 >> 12) & 63u];
        const uint32_t p3 = lut[(v24 >> 18) & 63u];
        return u4{
            pack_v2h(unpack_v2h(p0) * d2),
            pack_v2h(unpack_v2h(p1) * d2),
            pack_v2h(unpack_v2h(p2) * d2),
            pack_v2h(unpack_v2h(p3) * d2)
        };
    }
    static __device__ __forceinline__ void decode_pair(
            const Hdr & h, const Raw2 & r, const int p, const int, u4 out[4]) {
        const int s0 = p * 2, s1 = p * 2 + 1;
        auto sc_lut = [&](const int sb8, v2h & d2, const uint32_t *& lut) {
            const uint32_t sc_b = (h.sc >> ((sb8 & 3) * 8)) & 0xFFu;
            const int ls = (int) (((sc_b >> (4 * (sb8 >> 2))) & 0xFu) | (((h.extra >> sb8) & 1u) << 4)) - 16;
            d2  = splat_v2h(h.d64 * (float) ls);
            lut = g_p64_iq3nl_pair + (((h.extra >> (8 + sb8)) & 1u) << 6);
        };
        v2h d0, d1; const uint32_t * l0, * l1;
        sc_lut(s0, d0, l0);
        sc_lut(s1, d1, l1);
        out[0] = dec8_iq3nl(r.a0,                       l0, d0);
        out[1] = dec8_iq3nl((r.a0 >> 24) | (r.a1 << 8), l0, d0);
        out[2] = dec8_iq3nl(r.b0,                       l1, d1);
        out[3] = dec8_iq3nl((r.b0 >> 24) | (r.b1 << 8), l1, d1);
    }
};

// Compile-time exactness checks: every Planar64 tile is an exact 128B-aligned 64-row multiple (0 extra VRAM!)
static_assert(p64_traits<GGML_TYPE_IQ3_S>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_IQ3_S>::TILE_BYTES   == 7040);
static_assert(p64_traits<GGML_TYPE_IQ3_XXS>::TILE_BYTES % 128 == 0 && p64_traits<GGML_TYPE_IQ3_XXS>::TILE_BYTES == 6272);
static_assert(p64_traits<GGML_TYPE_Q3_K>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q3_K>::TILE_BYTES    == 7040);
static_assert(p64_traits<GGML_TYPE_IQ4_XS>::TILE_BYTES  % 128 == 0 && p64_traits<GGML_TYPE_IQ4_XS>::TILE_BYTES  == 8704);
static_assert(p64_traits<GGML_TYPE_Q2_K>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q2_K>::TILE_BYTES    == 5376);
static_assert(p64_traits<GGML_TYPE_IQ2_S>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_IQ2_S>::TILE_BYTES   == 5248);
static_assert(p64_traits<GGML_TYPE_IQ2_XS>::TILE_BYTES  % 128 == 0 && p64_traits<GGML_TYPE_IQ2_XS>::TILE_BYTES  == 4736);
static_assert(p64_traits<GGML_TYPE_IQ2_XXS>::TILE_BYTES % 128 == 0 && p64_traits<GGML_TYPE_IQ2_XXS>::TILE_BYTES == 4224);
static_assert(p64_traits<GGML_TYPE_Q8_0>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q8_0>::TILE_BYTES    == 17408);
static_assert(p64_traits<GGML_TYPE_Q4_K>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q4_K>::TILE_BYTES    == 9216);
static_assert(p64_traits<GGML_TYPE_Q5_K>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q5_K>::TILE_BYTES    == 11264);
static_assert(p64_traits<GGML_TYPE_Q6_K>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q6_K>::TILE_BYTES    == 13440);
static_assert(p64_traits<GGML_TYPE_IQ4_NL>::TILE_BYTES  % 128 == 0 && p64_traits<GGML_TYPE_IQ4_NL>::TILE_BYTES  == 9216);
static_assert(p64_traits<GGML_TYPE_MXFP4>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_MXFP4>::TILE_BYTES   == 8704);
static_assert(p64_traits<GGML_TYPE_NVFP4>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_NVFP4>::TILE_BYTES   == 9216);
static_assert(p64_traits<GGML_TYPE_Q4_0>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q4_0>::TILE_BYTES    == 9216);
static_assert(p64_traits<GGML_TYPE_Q4_1>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q4_1>::TILE_BYTES    == 10240);
static_assert(p64_traits<GGML_TYPE_Q5_0>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q5_0>::TILE_BYTES    == 11264);
static_assert(p64_traits<GGML_TYPE_Q5_1>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q5_1>::TILE_BYTES    == 12288);
static_assert(p64_traits<GGML_TYPE_Q2_0>::TILE_BYTES    % 128 == 0 && p64_traits<GGML_TYPE_Q2_0>::TILE_BYTES    == 4608);
static_assert(p64_traits<GGML_TYPE_IQ1_S>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_IQ1_S>::TILE_BYTES   == 3200);
static_assert(p64_traits<GGML_TYPE_IQ1_M>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_IQ1_M>::TILE_BYTES   == 3584);
static_assert(p64_traits<GGML_TYPE_IQ4_KS>::TILE_BYTES  % 128 == 0 && p64_traits<GGML_TYPE_IQ4_KS>::TILE_BYTES  == 8960);
static_assert(p64_traits<GGML_TYPE_IQ4_K>::TILE_BYTES   % 128 == 0 && p64_traits<GGML_TYPE_IQ4_K>::TILE_BYTES   == 9216);
static_assert(p64_traits<GGML_TYPE_IQ3_KS>::TILE_BYTES  % 128 == 0 && p64_traits<GGML_TYPE_IQ3_KS>::TILE_BYTES  == 6656);
