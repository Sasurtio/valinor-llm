// The routed experts of a prompt on the RDNA3 matrix cores, in FP16 accumulated in FP32 (GGML_CUDA_MOE_F16=0: off), in place
// of the MMQ products of the grouped MoE block (mmq.cu, moe_block_grouped_impl): gate and up with their SwiGLU written as
// FP16 rows, then down from those rows (plain or weighted into its token's row, ggml_mul_mat_id_sum).
//
// The weights are decoded to FP16 with their scale, the activation is FP16: the products accumulate straight into FP32,
// with no epilogue per block of 32 values (MMQ's int8 products pay one, on the unit the matrix cores share). An item is
// 128 weight rows (gate/up: the 64 gate and 64 up rows of 64 features, interleaved; down: 128 output rows) against up
// to 128 routed rows of one expert; the blocks walk the items. Per stage of 64 values: the 256 threads decode the rows'
// two blocks of 32 and stage the activation in shared memory, the raw bits of the next stage read into registers
// meanwhile; the waves are 4 along the weight rows x 2 along the tokens (6 fragment loads for 8 products), a wave's
// token columns past the item's rows skipped.
//
// The structure, the int8-to-FP16 conversion by byte permutes, Q2_0's and the codebook formats' fast decode are
// Strata-rdna3's native_h11p_kernel (src/prefill/moe_fused_iq.cu, MIT, nicejunjie and the Strata contributors), itself
// after gufo's RoutedF16GEMMKernel (MIT, the gufo contributors). IQ3_K and IQ3_KS are decoded as MMQ's load tiles do.
// IQ4_XS is IQ4_NL's decode with the 6-bit scale of each 32 values (a block of 256: 8 units). IQ4_K, IQ5_K, IQ6_K (gate/up):
// their tables of 16, 32, 64 values by byte permutes, a scale and a grid bit per 16 values.
//
// RX 7900 XT, 512 experts, 10 a token, 9536 tokens (standalone bench): gate/up + SwiGLU 12.5 - 13.6 ms (46 - 50 TFLOPS;
// MMQ: ~19.3 ms and its SwiGLU and quantization), down 6.2 - 6.5 ms (MMQ ~9.1); at 32768 tokens 53 - 54 TFLOPS.

#include "common.cuh"
#include "moe-f16.cuh"
#include "moe-cache.cuh"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <mutex>
#include <vector>

using moe_f16_tile = ggml_cuda_moe_f16_tile;   // up to 128 routed rows of expert e, from row0

static constexpr int T_IQ4_NL = GGML_TYPE_IQ4_NL, T_IQ2_S = GGML_TYPE_IQ2_S, T_Q2_0 = GGML_TYPE_Q2_0, T_IQ3_K = GGML_TYPE_IQ3_K, T_IQ3_KS = GGML_TYPE_IQ3_KS, T_IQ4_XS = GGML_TYPE_IQ4_XS;
static constexpr int T_IQ4_K = GGML_TYPE_IQ4_K, T_IQ5_K = GGML_TYPE_IQ5_K, T_IQ6_K = GGML_TYPE_IQ6_K, T_IQ4_KS = GGML_TYPE_IQ4_KS;
static constexpr int T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_MXFP4 = GGML_TYPE_MXFP4;
static constexpr int T_Q4_0 = GGML_TYPE_Q4_0, T_Q4_1 = GGML_TYPE_Q4_1, T_Q5_0 = GGML_TYPE_Q5_0, T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0;
// WP 3.4: internal tag for column-major striped MXFP4 down weights (ggml-moe-mxfp4-col.h)
static constexpr int T_MXFP4_COL = -100;
static __host__ __device__ constexpr int block_bytes(int t) {
    return (t == T_MXFP4 || t == T_MXFP4_COL) ? 17 : t == T_Q4_1 ? 20 : t == T_Q5_0 ? 22 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_K ? 110 : t == T_IQ3_KS ? 104 : t == T_IQ4_XS ? 136
         : t == T_IQ4_KS ? 140 : t == T_IQ4_K ? 144 : t == T_IQ5_K ? 176 : t == T_IQ6_K ? 212 : 18;
}
static __host__ __device__ constexpr int block_vals(int t) {
    return (t == T_IQ4_NL || t == T_MXFP4 || t == T_MXFP4_COL ||
            t == T_Q4_0 || t == T_Q4_1 || t == T_Q5_0 || t == T_Q5_1 || t == T_Q8_0) ? 32 : t == T_Q2_0 ? 64 : 256;
}
static __host__ __device__ constexpr int raw_words(int t) {
    return (t == T_IQ4_KS || t == T_Q5_0 || t == T_Q5_1) ? 6
         : (t == T_IQ4_NL || t == T_IQ4_XS || t == T_IQ4_K || t == T_MXFP4 || t == T_MXFP4_COL || t == T_Q4_0 || t == T_Q4_1) ? 5
         : t == T_IQ3_XXS ? 4
         : (t == T_IQ5_K || t == T_Q8_0) ? 9
         : (t == T_IQ3_K || t == T_IQ3_KS || t == T_IQ6_K) ? 10 : 3;
}

// MOE_F16_KSCALE_F32 (1): IQ4_K, IQ5_K, IQ6_K decoded with their sub-block scale d x ls in FP32, each value rounded once
// to FP16 (0: the scale in FP16, then the product, two roundings)
// DIAGNOSTIC MOE_F16_PL_ALWAYS=1: IQ5_K and IQ6_K read their qh bit planes at every stage (no state kept in pl)
#ifndef MOE_F16_PL_ALWAYS
#define MOE_F16_PL_ALWAYS 0
#endif
#ifndef MOE_F16_KSCALE_F32
#define MOE_F16_KSCALE_F32 1
#endif

// the host pass sees the kernels too; RDNA3 and RDNA4 device passes have FP16 WMMA
#if defined(GGML_USE_HIP)
#define MOE_F16_HIP 1
#if defined(RDNA4)
#define MOE_F16_GFX12 1
#define MOE_F16_DEVICE 1
#elif defined(RDNA3)
#define MOE_F16_DEVICE 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h  __attribute__((ext_vector_type(8)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
#if defined(MOE_F16_GFX12)
typedef v8h  vfrag;
#else
typedef v16h vfrag;
#endif




typedef _Float16 h2 __attribute__((ext_vector_type(2)));
static __device__ __forceinline__ v8f wmma(const vfrag a, const vfrag b, const v8f c) {
#if defined(MOE_F16_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(MOE_F16_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif // defined(MOE_F16_HIP)
}
struct u4 { uint32_t x, y, z, w; };
constexpr int HLD = 72;   // halves per LDS row: 64 values + 8 (no bank conflicts between the rows of a fragment)
static __device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return *(const uint16_t *) p; }
static __device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return ld16(p) | (ld16(p + 2) << 16); }
static __device__ __forceinline__ vfrag ldf(const _Float16 * p) {   // 16 halves (gfx11) or 8 halves (gfx12)
#if defined(MOE_F16_GFX12)
    const int hi = (threadIdx.x & 31) >> 4;
    const u4 q0 = *(const u4 *) (p + 8*hi);
    return __builtin_bit_cast(v8h, q0);
#else
    const u4 * q = (const u4 *) p;
    struct { u4 a, b; } t{q[0], q[1]};
    return __builtin_bit_cast(v16h, t);
#endif
}


struct u2 { uint32_t x, y; };

// 4 nibbles (0..15, one per byte) through a 16-entry int8 table held in 4 words (Strata's table16_one)
static __device__ __forceinline__ uint32_t table16_one(const uint32_t x, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p), b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
// conv4_biased: input q already carries ^0x80808080u folded into the LUT; replaces (h + (-1152))*sc with hfma2(h, sc, -1152*sc)
static __device__ __forceinline__ void conv4_biased(const uint32_t u, const h2 sc, const h2 neg1152_sc, uint32_t & w0, uint32_t & w1) {
    const h2 h0 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u));
    const h2 h1 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u));
    w0 = __builtin_bit_cast(uint32_t, h0 * sc + neg1152_sc);
    w1 = __builtin_bit_cast(uint32_t, h1 * sc + neg1152_sc);
}
// conv4_dm: unsigned 0..31 codes in bytes of q -> exact q * d + m in FP16
static __device__ __forceinline__ void conv4_dm(const uint32_t q, const h2 sc, const h2 mv, uint32_t & w0, uint32_t & w1) {
    const h2 neg1024 = {(_Float16) -1024.0f, (_Float16) -1024.0f};
    const h2 h0 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, q, 0x07010700u)) + neg1024;
    const h2 h1 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, q, 0x07030702u)) + neg1024;
    w0 = __builtin_bit_cast(uint32_t, h0 * sc + mv);
    w1 = __builtin_bit_cast(uint32_t, h1 * sc + mv);
}
// 4 indices (0..31) through a 32-entry int8 table held in 8 words; 0..63 through 64 entries in 16 words
static __device__ __forceinline__ uint32_t table32_one(const uint32_t x, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3,
        const uint32_t t4, const uint32_t t5, const uint32_t t6, const uint32_t t7) {
    const uint32_t a = table16_one(x, t0, t1, t2, t3), b = table16_one(x, t4, t5, t6, t7);
    return __builtin_amdgcn_perm(b, a, ((x >> 2) & 0x04040404u) | 0x03020100u);
}
static __device__ __forceinline__ uint32_t table64_iq6(const uint32_t x) {   // iq6nl_values' first 64 entries
    const uint32_t a = table32_one(x, 0x938D8781u, 0xA8A39E98u, 0xBAB6B1ACu, 0xCAC6C2BEu, 0xD8D4D1CDu, 0xE4E1DEDBu, 0xF0EDEAE7u, 0xFBF8F5F3u);
    const uint32_t b = table32_one(x, 0x060300FEu, 0x110E0C09u, 0x1E1B1714u, 0x2C282421u, 0x3B37332Fu, 0x4D48443Fu, 0x625C5752u, 0x79736D67u);
    return __builtin_amdgcn_perm(b, a, ((x >> 3) & 0x04040404u) | 0x03020100u);
}
// 4 int8 times a scale as 4 FP16 (two words): a code c as the half 1024 + (c ^ 128), minus 1152, times the scale.
// conv4o: plus a small integer shift folded into the offset (exact: c + shift, then the scale)
static __device__ __forceinline__ void conv4o(const uint32_t q, const h2 sc, const h2 off, uint32_t & w0, uint32_t & w1) {
    const uint32_t u = q ^ 0x80808080u;
    w0 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off)*sc);
    w1 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off)*sc);
}
// conv4f: the same in FP32, rounded once to FP16: (c + shift) x sc as fma(c + 128, sc, (shift - 128) sc), sc in FP32
static __device__ __forceinline__ void conv4f(const uint32_t q, const float sc, const float osc, uint32_t & w0, uint32_t & w1) {
    const uint32_t u = q ^ 0x80808080u;
    const h2 a = {(_Float16) fmaf((float) (u & 255), sc, osc), (_Float16) fmaf((float) ((u >> 8) & 255), sc, osc)};
    const h2 b = {(_Float16) fmaf((float) ((u >> 16) & 255), sc, osc), (_Float16) fmaf((float) (u >> 24), sc, osc)};
    w0 = __builtin_bit_cast(uint32_t, a);
    w1 = __builtin_bit_cast(uint32_t, b);
}
static __device__ __forceinline__ void conv4(const uint32_t q, const h2 sc, uint32_t & w0, uint32_t & w1) {
    const h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint32_t u = q ^ 0x80808080u;
    w0 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + off)*sc);
    w1 = __builtin_bit_cast(uint32_t, (__builtin_bit_cast(h2, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + off)*sc);
}

// the raw bits of the 32 values `uj` of stage s (64 values) of a weight row
// pl (IQ3_K, IQ3_KS): the block's bit planes kept from a stage to the next ones that read them: the 2-bit plane of
// 4 units (two stages of a thread), the high-bit plane of the block's 8 units (four stages)
template <int WT> static __device__ __forceinline__ void load_unit(const uint8_t * wrow, const int s, const int uj, uint32_t (& raw)[raw_words(WT)], uint32_t (& pl)[16]) {
    if constexpr (WT == T_IQ4_NL || WT == T_Q4_0) {
        const uint8_t * bp = wrow + (2*s + uj)*18;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 2 + 4*k);
        raw[4] = ld16(bp);
    } else if constexpr (WT == T_Q4_1) {
        const uint8_t * bp = wrow + (2*s + uj)*20;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 4 + 4*k);
        raw[4] = ld32(bp); // lo16=d, hi16=m
    } else if constexpr (WT == T_Q5_0) {
        const uint8_t * bp = wrow + (2*s + uj)*22;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 6 + 4*k);
        raw[4] = ld16(bp);     // d
        raw[5] = ld32(bp + 2); // qh
    } else if constexpr (WT == T_Q5_1) {
        const uint8_t * bp = wrow + (2*s + uj)*24;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 8 + 4*k);
        raw[4] = ld32(bp);     // lo16=d, hi16=m
        raw[5] = ld32(bp + 4); // qh
    } else if constexpr (WT == T_Q8_0) {
        const uint8_t * bp = wrow + (2*s + uj)*34;
#pragma unroll
        for (int k = 0; k < 8; k++) raw[k] = ld32(bp + 2 + 4*k);
        raw[8] = ld16(bp);     // d
    } else if constexpr (WT == T_IQ4_XS) {   // IQ4_NL's values, 8 units a block of 256 with a 6-bit scale each
        const uint8_t * bp = wrow + (s >> 2)*136;
        const int ib = 2*(s & 3) + uj;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 8 + 16*ib + 4*k);
        const uint32_t ls = (((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) | (((ld16(bp + 2) >> (2*ib)) & 3) << 4);
        raw[4] = ld16(bp) | (ls << 16);
    } else if constexpr (WT == T_IQ4_KS) {   // a float scale, then a scale byte per unit of 32, then IQ4_XS's nibbles
        const uint8_t * bp = wrow + (s >> 2)*140;
        const int ib = 2*(s & 3) + uj;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 12 + 16*ib + 4*k);
        raw[4] = ld32(bp);
        raw[5] = bp[4 + ib];
    } else if constexpr (WT == T_Q2_0) {
        const uint8_t * bp = wrow + s*18;
        raw[0] = ld32(bp + 2 + 8*uj); raw[1] = ld32(bp + 6 + 8*uj); raw[2] = ld16(bp);
    } else if constexpr (WT == T_IQ2_S) {
        const uint8_t * bp = wrow + (s >> 2)*82;
        const int ib = 2*(s & 3) + uj;
        raw[0] = ld32(bp + 2 + 4*ib);
        raw[1] = ld32(bp + 34 + 4*ib);
        raw[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (WT == T_IQ3_XXS) {
        const uint8_t * bp = wrow + (s >> 2)*98;
        const int ib = 2*(s & 3) + uj;
        raw[0] = ld32(bp + 2 + 8*ib);
        raw[1] = ld32(bp + 2 + 8*ib + 4);
        raw[2] = ld32(bp + 66 + 4*ib);
        raw[3] = ld16(bp);
    } else if constexpr (WT == T_MXFP4) {
        const uint8_t * bp = wrow + (2*s + uj)*17;
        raw[4] = bp[0];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t v;
            memcpy(&v, bp + 1 + 4*k, sizeof(uint32_t));
            raw[k] = v;
        }
    } else if constexpr (WT == T_IQ4_K) {   // 16 bytes a block of 32: low nibbles its values 0..15, high ones 16..31
        const uint8_t * bp = wrow + (s >> 2)*144;
        const int ib = 2*(s & 3) + uj;
#pragma unroll
        for (int k = 0; k < 4; k++) raw[k] = ld32(bp + 16 + 16*ib + 4*k);
        // d, the scales' low nibbles, their high bits, the grid bits of the two blocks of 16
        raw[4] = ld16(bp) | ((uint32_t) bp[8 + ib] << 16) | ((((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) << 24) |
                 (((ld16(bp + 2) >> (2*ib)) & 3) << 28);
    } else if constexpr (WT == T_IQ5_K) {   // the 5-bit indices: nibble uj of 32 bytes a block of 64, bit ib of qh
        const uint8_t * bp = wrow + (s >> 2)*176;
        const int ib = 2*(s & 3) + uj;
        const uint8_t * qs = bp + 16 + 32*(s & 3);
        if (MOE_F16_PL_ALWAYS || (s & 3) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 144 + 4*m);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((ld32(qs + 4*m) >> (4*uj)) & 0x0f0f0f0fu) | (((pl[8 + m] >> ib) & 0x01010101u) << 4);
        }
        raw[8] = ld16(bp) | ((uint32_t) bp[8 + ib] << 16) | ((((uint32_t) bp[4 + ib/2] >> (4*(ib % 2))) & 15) << 24) |
                 (((ld16(bp + 2) >> (2*ib)) & 3) << 28);
    } else if constexpr (WT == T_IQ6_K) {   // the 6-bit indices: nibble uj of 32 bytes a block of 64, 2 bits of qh
        const uint8_t * bp = wrow + (s >> 2)*212;
        const int ib64 = s & 3, ib = 2*ib64 + uj;
        const uint8_t * qs = bp + 20 + 32*ib64;
        if (MOE_F16_PL_ALWAYS || (s & 1) == 0) {   // 32 bytes of qh a block of 128
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(bp + 148 + 32*(ib64/2) + 4*m);
        }
        const int sh = 4*(ib64 & 1) + 2*uj;
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((ld32(qs + 4*m) >> (4*uj)) & 0x0f0f0f0fu) | (((pl[8 + m] >> sh) & 0x03030303u) << 4);
        }
        raw[8] = ld16(bp) | (ld16(bp + 4 + 2*ib) << 16);   // d, the int8 scales of the two blocks of 16
        raw[9] = (ld16(bp + 2) >> (2*ib)) & 3;             // their grid bits
    } else {   // IQ3_K, IQ3_KS: the 3-bit indices of the 32 values, a byte each, with their grid bit
        constexpr bool KS = WT == T_IQ3_KS;
        const uint8_t * bp = wrow + (s >> 2)*block_bytes(WT);
        const int ib = 2*(s & 3) + uj;
        const uint8_t * qs = bp + (KS ? 8 : 14) + 32*(ib/4), * qh = bp + (KS ? 72 : 78);
        const uint32_t extra = ld16(bp + 2);
        const uint32_t g0 = KS ? ((extra >> (8 + ib)) & 1)*0x08080808u : ((extra >> (2*ib)) & 1)*0x08080808u;
        const uint32_t g1 = KS ? g0 : ((extra >> (2*ib + 1)) & 1)*0x08080808u;
        if ((s & 1) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[m] = ld32(qs + 4*m);
        }
        if ((s & 3) == 0) {
#pragma unroll
            for (int m = 0; m < 8; m++) pl[8 + m] = ld32(qh + 4*m);
        }
#pragma unroll
        for (int m = 0; m < 8; m++) {
            raw[m] = ((pl[m] >> (2*(ib % 4))) & 0x03030303u) | (((pl[8 + m] >> ib) & 0x01010101u) << 2) | (m < 4 ? g0 : g1);
        }
        raw[8] = ld16(bp);
        raw[9] = KS ? (((uint32_t) bp[4 + ib % 4] >> (4*(ib/4))) & 15) | (((extra >> ib) & 1) << 4)
                    : (uint32_t) bp[6 + ib] | (((ld16(bp + 4) >> (2*ib)) & 3) << 8);
    }
}

// the unit as 32 FP16 with their scale, into 4 x 16 bytes of LDS
template <int WT> static __device__ __forceinline__ void put_unit(const uint32_t (& raw)[raw_words(WT)], u4 * wdst, const uint8_t * sgrid, const u2 * ssign) {
    uint32_t hw[16];
    if constexpr (WT == T_Q4_0) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[4]);
        const h2 sc = {d, d};
        const h2 nsc = {(_Float16) (-1152.0f * (float) d), (_Float16) (-1152.0f * (float) d)};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t u_lo = (raw[k] & 0x0F0F0F0Fu) + 0x78787878u;
            const uint32_t u_hi = ((raw[k] >> 4) & 0x0F0F0F0Fu) + 0x78787878u;
            conv4_biased(u_lo, sc, nsc, hw[2*k],     hw[2*k + 1]);
            conv4_biased(u_hi, sc, nsc, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q4_1) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) (raw[4] & 0xFFFFu));
        const _Float16 m = __builtin_bit_cast(_Float16, (uint16_t) (raw[4] >> 16));
        const h2 sc = {d, d}, mv = {m, m};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            conv4_dm(raw[k] & 0x0F0F0F0Fu,        sc, mv, hw[2*k],     hw[2*k + 1]);
            conv4_dm((raw[k] >> 4) & 0x0F0F0F0Fu, sc, mv, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q5_0) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[4]);
        const uint32_t qh = raw[5];
        const h2 sc = {d, d};
        const h2 nsc = {(_Float16) (-1152.0f * (float) d), (_Float16) (-1152.0f * (float) d)};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t ql = (qh >> (4*k)) & 0xFu;
            const uint32_t qhi = (qh >> (16 + 4*k)) & 0xFu;
            const uint32_t hb_lo = ((ql & 1u) << 4) | ((ql & 2u) << 11) | ((ql & 4u) << 18) | ((ql & 8u) << 25);
            const uint32_t hb_hi = ((qhi & 1u) << 4) | ((qhi & 2u) << 11) | ((qhi & 4u) << 18) | ((qhi & 8u) << 25);
            const uint32_t u_lo = ((raw[k] & 0x0F0F0F0Fu) | hb_lo) + 0x70707070u;
            const uint32_t u_hi = (((raw[k] >> 4) & 0x0F0F0F0Fu) | hb_hi) + 0x70707070u;
            conv4_biased(u_lo, sc, nsc, hw[2*k],     hw[2*k + 1]);
            conv4_biased(u_hi, sc, nsc, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q5_1) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) (raw[4] & 0xFFFFu));
        const _Float16 m = __builtin_bit_cast(_Float16, (uint16_t) (raw[4] >> 16));
        const uint32_t qh = raw[5];
        const h2 sc = {d, d}, mv = {m, m};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t ql = (qh >> (4*k)) & 0xFu;
            const uint32_t qhi = (qh >> (16 + 4*k)) & 0xFu;
            const uint32_t hb_lo = ((ql & 1u) << 4) | ((ql & 2u) << 11) | ((ql & 4u) << 18) | ((ql & 8u) << 25);
            const uint32_t hb_hi = ((qhi & 1u) << 4) | ((qhi & 2u) << 11) | ((qhi & 4u) << 18) | ((qhi & 8u) << 25);
            conv4_dm((raw[k] & 0x0F0F0F0Fu) | hb_lo,        sc, mv, hw[2*k],     hw[2*k + 1]);
            conv4_dm(((raw[k] >> 4) & 0x0F0F0F0Fu) | hb_hi, sc, mv, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q8_0) {
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[8]);
        const h2 sc = {d, d};
        const h2 nsc = {(_Float16) (-1152.0f * (float) d), (_Float16) (-1152.0f * (float) d)};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            conv4_biased(raw[k] ^ 0x80808080u, sc, nsc, hw[2*k], hw[2*k + 1]);
        }
    } else if constexpr (WT == T_IQ4_NL || WT == T_IQ4_XS) {
        _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[4]);
        if constexpr (WT == T_IQ4_XS) {
            d = (_Float16) ((float) d*(float) ((int) (raw[4] >> 16) - 32));
        }
        const h2 sc = {d, d};
        const h2 nsc = {(_Float16) (-1152.0f * (float) d), (_Float16) (-1152.0f * (float) d)};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            // IQ4_NL/XS LUT pre-XOR'd with 0x80808080u (verified 64/64 across all 16 nibbles x 4 byte lanes)
            conv4_biased(table16_one(raw[k],      0x3f2d1801u, 0x766a5d4fu, 0xa6998d81u, 0xf1d9c5b5u), sc, nsc, hw[2*k],     hw[2*k + 1]);
            conv4_biased(table16_one(raw[k] >> 4, 0x3f2d1801u, 0x766a5d4fu, 0xa6998d81u, 0xf1d9c5b5u), sc, nsc, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_IQ4_KS) {   // iq4k_values: row 0 = IQ4_NL's, row 1 (grid bit) = row 0 + 4 (pre-XOR'd with 0x80808080u)
        const float d = __builtin_bit_cast(float, raw[4])*(float) ((int) (raw[5] & 254) - 127);
        const h2 sc = {(_Float16) d, (_Float16) d};
        const h2 nsc = {(_Float16) (-1152.0f * d), (_Float16) (-1152.0f * d)};
        const bool g = raw[5] & 1;
        const uint32_t t0 = g ? 0x43311c05u : 0x3f2d1801u, t1 = g ? 0x7a6e6153u : 0x766a5d4fu;
        const uint32_t t2 = g ? 0xaa9d9185u : 0xa6998d81u, t3 = g ? 0xf5ddc9b9u : 0xf1d9c5b5u;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            conv4_biased(table16_one(raw[k],      t0, t1, t2, t3), sc, nsc, hw[2*k],     hw[2*k + 1]);
            conv4_biased(table16_one(raw[k] >> 4, t0, t1, t2, t3), sc, nsc, hw[2*k + 8], hw[2*k + 9]);
        }
    } else if constexpr (WT == T_Q2_0) {   // a code c as the half 1024 + 256 c, / 256 - 5 = c - 1 (Strata's Q2FAST)
        const _Float16 d = __builtin_bit_cast(_Float16, (uint16_t) raw[2]);
        const h2 sc = {d, d}, k256 = {(_Float16) 0.00390625f, (_Float16) 0.00390625f}, m5 = {(_Float16) -5.0f, (_Float16) -5.0f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const uint32_t x = raw[h];
            const uint32_t A = (x & 0x03030303u) | 0x64646464u, B = ((x >> 2) & 0x03030303u) | 0x64646464u;
            const uint32_t C = ((x >> 4) & 0x03030303u) | 0x64646464u, D = ((x >> 6) & 0x03030303u) | 0x64646464u;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                const uint32_t sel = 0x0Cu | ((uint32_t) b << 8) | (0x0Cu << 16) | ((uint32_t) (4 + b) << 24);
                const h2 p0 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(B, A, sel)), p1 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(D, C, sel));
                hw[8*h + 2*b]     = __builtin_bit_cast(uint32_t, (p0*k256 + m5)*sc);
                hw[8*h + 2*b + 1] = __builtin_bit_cast(uint32_t, (p1*k256 + m5)*sc);
            }
        }
    } else if constexpr (WT == T_IQ2_S) {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[2]);
        const uint32_t qh = (raw[2] >> 16) & 255, sc = raw[2] >> 24;
        const _Float16 sa = (_Float16) (d*(0.5f + (float) (sc & 15))*0.25f), sb = (_Float16) (d*(0.5f + (float) (sc >> 4))*0.25f);
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t idx = ((raw[0] >> (8*l)) & 255) | (((qh >> (2*l)) & 3) << 8);
            const u4 g = ((const u4 *) sgrid)[idx];
            const uint32_t sg = (raw[1] >> (8*l)) & 255;
            const u2 ma = ssign[sg & 15], mb = ssign[sg >> 4];
            const h2 scl = l >= 2 ? h2{sb, sb} : h2{sa, sa};
            hw[4*l]     = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.x ^ ma.x)*scl);
            hw[4*l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.y ^ ma.y)*scl);
            hw[4*l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.z ^ mb.x)*scl);
            hw[4*l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g.w ^ mb.y)*scl);
        }
    } else if constexpr (WT == T_IQ3_XXS) {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[3]);
        const uint32_t aux32 = raw[2];
        const float scf = 0.5f * d * (0.5f + (float) (aux32 >> 28));
        const h2 scl = {(_Float16) scf, (_Float16) scf};
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const uint32_t qw = l < 2 ? raw[0] : raw[1];
            const int sh = 16 * (l & 1);
            const uint32_t idx0 = (qw >> sh) & 255u;
            const uint32_t idx1 = (qw >> (sh + 8)) & 255u;
            const uint32_t s7 = (aux32 >> (7 * l)) & 127u;
            const uint32_t sg = s7 ^ ((uint32_t) (__popc(s7) & 1) << 7);
            const u2 ma = ssign[sg & 15u], mb = ssign[sg >> 4];
            const u2 g0 = ((const u2 *) sgrid)[idx0];
            const u2 g1 = ((const u2 *) sgrid)[idx1];
            hw[4*l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g0.x ^ ma.x) * scl);
            hw[4*l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g0.y ^ ma.y) * scl);
            hw[4*l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g1.x ^ mb.x) * scl);
            hw[4*l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, g1.y ^ mb.y) * scl);
        }
    } else if constexpr (WT == T_MXFP4) {
        // Direct 3-op v_perm FP16 E2M1 decode: 2*|E2M1| in FP16 has 0x00 low byte for all 8 codes.
        constexpr uint32_t LUT_LO = 0x42403C00u;
        constexpr uint32_t LUT_HI = 0x4A484644u;
        const float d = ggml_cuda_e8m0_to_fp32((uint8_t) raw[4]) * 0.5f;
        const h2 sc = {(_Float16) d, (_Float16) d};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint32_t q  = raw[k];
            const uint32_t lo = __builtin_amdgcn_perm(LUT_HI, LUT_LO, q & 0x07070707u) | ((q << 4) & 0x80808080u);
            const uint32_t hi = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (q >> 4) & 0x07070707u) | (q & 0x80808080u);
            hw[2*k + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0u, lo, 0x010C000Cu)) * sc);
            hw[2*k + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0u, lo, 0x030C020Cu)) * sc);
            hw[2*k + 8] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0u, hi, 0x010C000Cu)) * sc);
            hw[2*k + 9] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, __builtin_amdgcn_perm(0u, hi, 0x030C020Cu)) * sc);
        }
    } else if constexpr (WT == T_IQ4_K || WT == T_IQ5_K || WT == T_IQ6_K) {
        // the shifted grid (a bit of 'extra' per block of 16) is the base grid + 4 (IQ4_K), + 2 (IQ5_K), + 1 (IQ6_K)
        // at every entry of the tables: the shift is folded into conv4o's offset, the value is the table's
        constexpr int RW = raw_words(WT);
        const uint32_t sw = raw[RW == 10 ? 8 : RW - 1];
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) sw);
        int ls0, ls1;
        uint32_t g;
        if constexpr (WT == T_IQ6_K) {
            ls0 = (int8_t) (sw >> 16); ls1 = (int8_t) (sw >> 24);
            g = raw[9];
        } else {
            const uint32_t sl = (sw >> 16) & 255, sh = (sw >> 24) & 15;
            ls0 = (int) ((sl & 15) | ((sh & 3) << 4)) - 32;
            ls1 = (int) ((sl >> 4) | ((sh >> 2) << 4)) - 32;
            g = sw >> 28;
        }
        constexpr float step = WT == T_IQ4_K ? 4.0f : WT == T_IQ5_K ? 2.0f : 1.0f;
#if MOE_F16_KSCALE_F32
        // the sub-block scale d x ls kept in FP32 and each value rounded once (FP16 d x ls, then x c: twice)
        const float sc0 = d*(float) ls0, sc1 = d*(float) ls1;
        const float osc0 = (-128.0f + step*(float) (g & 1))*sc0, osc1 = (-128.0f + step*(float) ((g >> 1) & 1))*sc1;
        if constexpr (WT == T_IQ4_K) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                conv4f(table16_one(raw[k],      0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc0, osc0, hw[2*k],     hw[2*k + 1]);
                conv4f(table16_one(raw[k] >> 4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), sc1, osc1, hw[2*k + 8], hw[2*k + 9]);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const uint32_t q = WT == T_IQ5_K
                    ? table32_one(raw[m], 0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u, 0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u)
                    : table64_iq6(raw[m]);
                conv4f(q, m < 4 ? sc0 : sc1, m < 4 ? osc0 : osc1, hw[2*m], hw[2*m + 1]);
            }
        }
#else
        const _Float16 o0 = (_Float16) (-1152.0f + step*(float) (g & 1)), o1 = (_Float16) (-1152.0f + step*(float) ((g >> 1) & 1));
        const h2 s0 = {(_Float16) (d*ls0), (_Float16) (d*ls0)}, s1 = {(_Float16) (d*ls1), (_Float16) (d*ls1)};
        const h2 f0 = {o0, o0}, f1 = {o1, o1};
        if constexpr (WT == T_IQ4_K) {   // iq4k_values' base grid is IQ4_NL's
#pragma unroll
            for (int k = 0; k < 4; k++) {
                conv4o(table16_one(raw[k],      0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), s0, f0, hw[2*k],     hw[2*k + 1]);
                conv4o(table16_one(raw[k] >> 4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u), s1, f1, hw[2*k + 8], hw[2*k + 9]);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 8; m++) {
                const uint32_t q = WT == T_IQ5_K
                    ? table32_one(raw[m], 0xA4998E82u, 0xC7BFB6ADu, 0xE2DCD5CEu, 0xFAF4EEE8u, 0x110B05FFu, 0x2B241D17u, 0x4D443B33u, 0x796D6157u)
                    : table64_iq6(raw[m]);
                conv4o(q, m < 4 ? s0 : s1, m < 4 ? f0 : f1, hw[2*m], hw[2*m + 1]);
            }
        }
#endif // MOE_F16_KSCALE_F32
    } else {
        const float d = (float) __builtin_bit_cast(_Float16, (uint16_t) raw[8]);
        float d0, d1;
        if constexpr (WT == T_IQ3_KS) {
            d0 = d1 = d*(float) ((int) raw[9] - 16);
        } else {
            const uint32_t sl = raw[9] & 255, sh = raw[9] >> 8;
            d0 = d*(float) ((int) (2*(sl & 15) + 1)*((sh & 1) ? -1 : 1));
            d1 = d*(float) ((int) (2*(sl >> 4) + 1)*((sh & 2) ? -1 : 1));
        }
        const h2 s0 = {(_Float16) d0, (_Float16) d0}, s1 = {(_Float16) d1, (_Float16) d1};
#pragma unroll
        for (int m = 0; m < 8; m++) {
            conv4(table16_one(raw[m], 0xF6E9D8C1u, 0x2F1C0D01u, 0xFAEDDCC5u, 0x33201105u), m < 4 ? s0 : s1, hw[2*m], hw[2*m + 1]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) wdst[k] = u4{hw[4*k], hw[4*k + 1], hw[4*k + 2], hw[4*k + 3]};
}

struct exp_args {
    const uint64_t * xw0, * xw1;   // each expert's rows (GU: gate, up; down: xw0), of row_bytes each
    int row_bytes;
    const _Float16 * X;       // GU: the activation [n_tok][E]; down: H [rows][F]
    const int32_t * ids;      // each routed row's token*n_used + slot
    int n_used;
    _Float16 * out16;         // GU: H [rows][F]
    float * out;              // down summed: [n_tok] rows
    float * outp[5];          // down, not summed: its rows at ids; piece i holds the rows from out_row0[i] on
    int out_row0[5];
    bool rows16;              // down, not summed: its rows as FP16
    int64_t out_stride;       // floats between two rows
    const float * sum_w;      // summed: the routing weight of each (token, slot)
    const moe_f16_tile * tiles; int n_tiles;
    // IQ2_S: the codebook as FP16 values [1024][8] in global memory (ggml_cuda_moe_f16_iq2s_grid). In shared memory its
    // 16 KB left room for two blocks a WGP only, and the compiler took 254 registers: 152 and three blocks without it.
    // 81 920 rows of 128 experts, random weights (standalone bench): gate/up 10.87 -> 9.00 ms
    const uint8_t * grid16;
};

// the IQ2_S codebook (bytes) as FP16 values
static __global__ void k_iq2s_grid16(uint8_t * out) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < 2048; i += gridDim.x*blockDim.x) {
        const uint32_t g = ((const uint32_t *) iq2s_grid)[i];
        const h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
        const h2 hh = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
        ((u2 *) out)[i] = u2{__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hh)};
    }
}

// the IQ3_XXS codebook (256 x 4 uint8 magnitudes) as FP16 values (2048 bytes total)
static __global__ void k_iq3xxs_grid16(uint8_t * out) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < 256) {
        const uint32_t g = iq3xxs_grid[i];
        const h2 lo = {(_Float16) (float) (g & 255u), (_Float16) (float) ((g >> 8) & 255u)};
        const h2 hh = {(_Float16) (float) ((g >> 16) & 255u), (_Float16) (float) (g >> 24)};
        ((u2 *) out)[i] = u2{__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hh)};
    }
}

// a barrier after LDS stores that other waves read: their wait made explicit. ROCm 10.2's clang drops the
// s_waitcnt lgkmcnt(0) of __syncthreads' release fence on the loop's back edge when the weights come by flat loads
// (IQ3_K / IQ3_KS / IQ5_K / IQ6_K: only vmcnt(0) before s_barrier); in WGP mode another wave then reads the stage's
// tiles before the stores land: wrong, varying results (bit-for-bit runs differ). MOE_F16_LDS_WAIT=0 to compare
#ifndef MOE_F16_LDS_WAIT
#define MOE_F16_LDS_WAIT 1
#endif
static __device__ __forceinline__ void lds_barrier() {
#if MOE_F16_LDS_WAIT && (defined(MOE_F16_GFX12) || defined(MOE_F16_DEVICE))
    ggml_lds_barrier();
#else
    __syncthreads();
#endif
}

// GU: gate and up of 64 features (128 weight rows, interleaved) with their SwiGLU, written as FP16 rows; else down, 128
// output rows, SUM: weighted into its token's row
// at least 6 waves a SIMD (240 registers at most), which leaves room for a third block a WGP: the compiler took 246
// (down Q2_0), 247 (down IQ4_NL) and 256 (gate/up IQ4_NL), a choice and not a need: 238, 147 and 152 with the bound
// (Strata-rdna3's STRATA_NH_WPE does the same for its Q2_0 down). Standalone bench, 81 920 rows of 128 experts: gate/up
// IQ4_NL 8.75 -> 7.93 ms, down IQ4_NL 4.98 -> 4.30. IQ2_S gate/up keeps its 254 (two blocks a WGP by its shared memory)
// E, F: the layer's sizes (n_embd, an expert's n_ff): Qwen3.8-Flash-Next 2560 / 640, Qwen4-35B-A3B 2048 / 512
// WP 3.4: Column-major striped MXFP4 tile loader & transposed LDS writer for k_exp_f16 (down pass, !GU).
// Each thread (lane = tid & 31, col_grp = tid >> 5) reads 1 aligned uint32_t scale word + 8 coalesced
// uint16_t nibble pairs across 8 adjacent columns in 1 c_blk, decodes via v_perm FP4->FP16 LUT,
// and stores 4 x u4 (16B) coalesced rows into wt[128][HLD] with zero bank conflicts.
static __device__ __forceinline__ void load_unit_mxfp4_col(
        const uint8_t * nib_stripe, const uint8_t * scale_stripe,
        const int s, const int lane, const int col_grp, uint32_t (& raw)[5]) {
    const int c_base = 64 * s + col_grp * 8;
    const int cb     = 2 * s + (col_grp >> 2);
    raw[4] = *(const uint32_t *) (scale_stripe + (size_t) cb * 128u + (size_t) lane * 4u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t n0 = *(const uint16_t *) (nib_stripe + (size_t) (c_base + 2 * k + 0) * 64u + (size_t) lane * 2u);
        const uint32_t n1 = *(const uint16_t *) (nib_stripe + (size_t) (c_base + 2 * k + 1) * 64u + (size_t) lane * 2u);
        raw[k] = n0 | (n1 << 16);
    }
}

static __device__ __forceinline__ void put_unit_mxfp4_col(
        const uint32_t (& raw)[5], _Float16 (* wt)[HLD], const int lane, const int col_grp) {
    constexpr uint32_t LUT_LO = 0x42403C00u;
    constexpr uint32_t LUT_HI = 0x4A484644u;
    const uint32_t sc4 = raw[4];
    const float f0 = ggml_cuda_e8m0_to_fp32((uint8_t) (sc4 & 0xFFu)) * 0.5f;
    const float f1 = ggml_cuda_e8m0_to_fp32((uint8_t) ((sc4 >> 8) & 0xFFu)) * 0.5f;
    const float f2 = ggml_cuda_e8m0_to_fp32((uint8_t) ((sc4 >> 16) & 0xFFu)) * 0.5f;
    const float f3 = ggml_cuda_e8m0_to_fp32((uint8_t) ((sc4 >> 24) & 0xFFu)) * 0.5f;
    const h2 s0 = { (_Float16) f0, (_Float16) f0 };
    const h2 s1 = { (_Float16) f1, (_Float16) f1 };
    const h2 s2 = { (_Float16) f2, (_Float16) f2 };
    const h2 s3 = { (_Float16) f3, (_Float16) f3 };
    uint32_t r0[4], r1[4], r2[4], r3[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = raw[k]; // low 16 = col 2k (b0,b1), high 16 = col 2k+1 (b0,b1)
        // Row 2*lane + 0: nibbles (w & 0xF) and ((w >> 16) & 0xF)
        {
            const uint32_t c0 = w & 0x0Fu, c1 = (w >> 16) & 0x0Fu;
            const uint32_t sel = ((c1 & 7u) << 24) | ((c0 & 7u) << 8);
            const uint32_t p = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
            r0[k] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p) * s0);
        }
        // Row 2*lane + 1: nibbles ((w >> 8) & 0xF) and ((w >> 24) & 0xF)
        {
            const uint32_t c0 = (w >> 8) & 0x0Fu, c1 = (w >> 24) & 0x0Fu;
            const uint32_t sel = ((c1 & 7u) << 24) | ((c0 & 7u) << 8);
            const uint32_t p = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
            r1[k] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p) * s1);
        }
        // Row 64 + 2*lane + 0: nibbles ((w >> 4) & 0xF) and ((w >> 20) & 0xF)
        {
            const uint32_t c0 = (w >> 4) & 0x0Fu, c1 = (w >> 20) & 0x0Fu;
            const uint32_t sel = ((c1 & 7u) << 24) | ((c0 & 7u) << 8);
            const uint32_t p = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
            r2[k] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p) * s2);
        }
        // Row 64 + 2*lane + 1: nibbles ((w >> 12) & 0xF) and ((w >> 28) & 0xF)
        {
            const uint32_t c0 = (w >> 12) & 0x0Fu, c1 = (w >> 28) & 0x0Fu;
            const uint32_t sel = ((c1 & 7u) << 24) | ((c0 & 7u) << 8);
            const uint32_t p = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
            r3[k] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p) * s3);
        }
    }
    const int c_off = col_grp * 8;
    *(u4 *) &wt[2 * lane + 0][c_off]      = u4{ r0[0], r0[1], r0[2], r0[3] };
    *(u4 *) &wt[2 * lane + 1][c_off]      = u4{ r1[0], r1[1], r1[2], r1[3] };
    *(u4 *) &wt[64 + 2 * lane + 0][c_off] = u4{ r2[0], r2[1], r2[2], r2[3] };
    *(u4 *) &wt[64 + 2 * lane + 1][c_off] = u4{ r3[0], r3[1], r3[2], r3[3] };
}

template <int WT, bool GU, bool SUM, int E, int F>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) k_exp_f16(const exp_args a) {
    static_assert(E % 128 == 0 && F % 64 == 0, "the tiles: 64 features of gate/up, 128 output rows of down, stages of 64");
    constexpr int K = GU ? E : F, NS = K/64, NFB = (GU ? F : E) / (GU ? 64 : 128);
    constexpr bool HG = WT == T_IQ2_S || WT == T_IQ3_XXS;
    __shared__ __attribute__((aligned(32))) _Float16 smem[(128 + 128)*HLD];
    const uint8_t * sgrid = a.grid16;
    __shared__ u2 ssign[16];
    __shared__ int srow[128];
    _Float16 (* wt)[HLD] = (_Float16 (*)[HLD]) smem;
    _Float16 (* bt)[HLD] = (_Float16 (*)[HLD]) (smem + 128*HLD);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1;
    if constexpr (HG) {   // a sign nibble as the FP16 sign bits of its 4 values
        if (tid < 16) {
            ssign[tid] = u2{(tid & 1)*0x8000u | ((tid >> 1) & 1)*0x80000000u, ((tid >> 2) & 1)*0x8000u | ((tid >> 3) & 1)*0x80000000u};
        }
    }
    const int nwork = a.n_tiles*NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const moe_f16_tile t = a.tiles[w / NFB];
        const int fb = w % NFB, nrows = t.n;
        const uint8_t * exp_base   = (const uint8_t *) (uintptr_t) a.xw0[t.e];
        const uint8_t * nib_stripe = exp_base + (size_t) fb * (size_t) K * 64u;
        const uint8_t * sc_stripe  = exp_base + (size_t) NFB * (size_t) K * 64u + (size_t) fb * (size_t) (K / 32) * 128u;
        const uint8_t * wrow = GU
#if defined(MOE_F16_GFX12)
            ? (const uint8_t *) (uintptr_t) ((ur & 8) ? a.xw1 : a.xw0)[t.e] + (int64_t) (fb*64 + (((ur >> 4) << 3) | (ur & 7)))*a.row_bytes
#else
            ? (const uint8_t *) (uintptr_t) ((ur & 1) ? a.xw1 : a.xw0)[t.e] + (int64_t) (fb*64 + (ur >> 1))*a.row_bytes
#endif
            : exp_base + (int64_t) (fb*128 + ur)*a.row_bytes;
        u4 * bdst = (u4 *) &bt[ur][32*uj];
        u4 * wdst = (u4 *) &wt[ur][32*uj];
        uint32_t raw[raw_words(WT)];
        uint32_t pl[16];
        lds_barrier();   // the previous item is done with the buffers (and the tables are written)
        if (tid < 128) {
            const int r = t.row0 + min(tid, nrows - 1);   // rows past the item's end repeat its last one
            srow[tid] = GU ? a.ids[r] / a.n_used : r;
        }
        if constexpr (WT == T_MXFP4_COL) {
            load_unit_mxfp4_col(nib_stripe, sc_stripe, 0, lane, wave, raw);
        } else {
            load_unit<WT>(wrow, 0, uj, raw, pl);
        }
        lds_barrier();
        const u4 * bsrc = (const u4 *) (a.X + (int64_t) srow[ur]*K + 32*uj);
        u4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        if constexpr (WT == T_MXFP4_COL) {
            put_unit_mxfp4_col(raw, wt, lane, wave);
        } else {
            put_unit<WT>(raw, wdst, sgrid, ssign);
        }
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        if constexpr (WT == T_MXFP4_COL) {
            load_unit_mxfp4_col(nib_stripe, sc_stripe, 1, lane, wave, raw);
        } else {
            load_unit<WT>(wrow, 1, uj, raw, pl);
        }
        b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];
        const bool on = 64*wn < nrows;
        const int ncol = min(4, (nrows - 64*wn + 15) >> 4);
        v8f acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[mt][nt] = (v8f) 0.0f;
#pragma unroll 1
        for (int s = 0; s < NS; s++) {
            lds_barrier();   // stage s is in LDS
            if (on) {
                if (ncol == 4) {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const vfrag B0 = ldf(&bt[64*wn + l16][16*q]), B1 = ldf(&bt[64*wn + 16 + l16][16*q]);
                        const vfrag B2 = ldf(&bt[64*wn + 32 + l16][16*q]), B3 = ldf(&bt[64*wn + 48 + l16][16*q]);
                        const vfrag A0 = ldf(&wt[32*wm + l16][16*q]), A1 = ldf(&wt[32*wm + 16 + l16][16*q]);
                        acc[0][0] = wmma(A0, B0, acc[0][0]);
                        acc[0][1] = wmma(A0, B1, acc[0][1]);
                        acc[0][2] = wmma(A0, B2, acc[0][2]);
                        acc[0][3] = wmma(A0, B3, acc[0][3]);
                        acc[1][0] = wmma(A1, B0, acc[1][0]);
                        acc[1][1] = wmma(A1, B1, acc[1][1]);
                        acc[1][2] = wmma(A1, B2, acc[1][2]);
                        acc[1][3] = wmma(A1, B3, acc[1][3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const vfrag A0 = ldf(&wt[32*wm + l16][16*q]), A1 = ldf(&wt[32*wm + 16 + l16][16*q]);
#pragma unroll
                        for (int nt = 0; nt < 3; nt++) {
                            if (nt < ncol) {
                                const vfrag Bn = ldf(&bt[64*wn + 16*nt + l16][16*q]);
                                acc[0][nt] = wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                lds_barrier();   // every wave is done with stage s
                if constexpr (WT == T_MXFP4_COL) {
                    put_unit_mxfp4_col(raw, wt, lane, wave);
                } else {
                    put_unit<WT>(raw, wdst, sgrid, ssign);
                }
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) {
                    if constexpr (WT == T_MXFP4_COL) {
                        load_unit_mxfp4_col(nib_stripe, sc_stripe, s + 2, lane, wave, raw);
                    } else {
                        load_unit<WT>(wrow, s + 2, uj, raw, pl);
                    }
                    b0 = bsrc[8*(s + 2)]; b1 = bsrc[8*(s + 2) + 1]; b2 = bsrc[8*(s + 2) + 2]; b3 = bsrc[8*(s + 2) + 3];
                }
            }
        }
        if (!on) {
            continue;
        }
        if constexpr (GU) {
            // lane l < 16: for token column l, the gate of features 16 wm + 8 mt + i; their up rows in lane l + 16
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    float hv[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float up = __shfl_xor(acc[mt][nt][i], 16);
                        const float gt = acc[mt][nt][i];
                        hv[i] = gt / (1.0f + __expf(-gt)) * up;
                    }
                    const int r = 64*wn + 16*nt + l16;
                    if (hi == 0 && r < nrows) {
                        uint32_t hw[4];
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const h2 v = {(_Float16) fminf(fmaxf(hv[2*j], -65504.0f), 65504.0f), (_Float16) fminf(fmaxf(hv[2*j + 1], -65504.0f), 65504.0f)};
                            hw[j] = __builtin_bit_cast(uint32_t, v);
                        }
                        *(u4 *) (a.out16 + (int64_t) (t.row0 + r)*F + fb*64 + 16*wm + 8*mt) = u4{hw[0], hw[1], hw[2], hw[3]};
                    }
                }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const int r = 64*wn + 16*nt + l16;
                    if (r < nrows) {
                        const int idx = a.ids[t.row0 + r];
                        if constexpr (SUM) {   // weighted into its token's row; the adds' order varies
#if defined(MOE_F16_GFX12)
                            float * d = a.out + (int64_t) (idx / a.n_used)*a.out_stride + fb*128 + 32*wm + 16*mt + 8*hi;
                            const float wgt = a.sum_w[idx];
#pragma unroll
                            for (int i = 0; i < 8; i++) unsafeAtomicAdd(d + i, wgt*acc[mt][nt][i]);
#else
                            float * d = a.out + (int64_t) (idx / a.n_used)*a.out_stride + fb*128 + 32*wm + 16*mt + hi;
                            const float wgt = a.sum_w[idx];
#pragma unroll
                            for (int i = 0; i < 8; i++) unsafeAtomicAdd(d + 2*i, wgt*acc[mt][nt][i]);
#endif
                        } else {
                            const int pc = (idx >= a.out_row0[1]) + (idx >= a.out_row0[2]) + (idx >= a.out_row0[3]) + (idx >= a.out_row0[4]);
#if defined(MOE_F16_GFX12)
                            const int64_t at = (int64_t) (idx - a.out_row0[pc])*a.out_stride + fb*128 + 32*wm + 16*mt + 8*hi;
                            if (a.rows16) {
                                _Float16 * d = (_Float16 *) a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[i] = (_Float16) fminf(fmaxf(acc[mt][nt][i], -65504.0f), 65504.0f);
                            } else {
                                float * d = a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[i] = acc[mt][nt][i];
                            }
#else
                            const int64_t at = (int64_t) (idx - a.out_row0[pc])*a.out_stride + fb*128 + 32*wm + 16*mt + hi;
                            if (a.rows16) {
                                _Float16 * d = (_Float16 *) a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[2*i] = (_Float16) fminf(fmaxf(acc[mt][nt][i], -65504.0f), 65504.0f);
                            } else {
                                float * d = a.outp[pc] + at;
#pragma unroll
                                for (int i = 0; i < 8; i++) d[2*i] = acc[mt][nt][i];
                            }
#endif
                        }
                    }
                }
        }
    }
}

// the activation of a prompt batch as FP16 rows
__global__ void k_moe_f16_act(const float * __restrict__ x, const int64_t x_stride, _Float16 * __restrict__ y, const int64_t n_embd) {
    const float * xs = x + (int64_t) blockIdx.x*x_stride;
    _Float16 * ys = y + (int64_t) blockIdx.x*n_embd;
    for (int64_t i = threadIdx.x; i < n_embd/2; i += blockDim.x) {
        const float2 v = ((const float2 *) xs)[i];
        const h2 h = {(_Float16) fminf(fmaxf(v.x, -65504.0f), 65504.0f), (_Float16) fminf(fmaxf(v.y, -65504.0f), 65504.0f)};
        ((uint32_t *) ys)[i] = __builtin_bit_cast(uint32_t, h);
    }
}

// n_tiles: the work items are each tile's feature blocks (gate/up: F/64 of them, down: E/128)
template <int WT, bool GU, bool SUM, int E, int F> void launch(const exp_args & a, const int n_tiles, cudaStream_t stream) {
    const int n_items = n_tiles * (GU ? F/64 : E/128);
    // a block an item: the items are of unequal work (an expert's last tile has fewer rows), which blocks walking a fixed
    // share of them (504, GGML_CUDA_MOE_F16_BLOCKS=504) do not balance. 81 920 rows of 128 experts (standalone bench on
    // Strata-rdna3's pf_f16_bench data): gate/up IQ3_KS 9.41 -> 8.70 ms, IQ3_K 9.14 -> 8.56, IQ4_NL 9.09 -> 8.79, IQ2_S
    // 10.11 -> 9.99; down IQ4_NL 4.63 -> 4.34, Q2_0 4.60 -> 4.35
    static const int blocks = getenv("GGML_CUDA_MOE_F16_BLOCKS") ? atoi(getenv("GGML_CUDA_MOE_F16_BLOCKS")) : 0;
    const unsigned grid = (unsigned) (blocks > 0 ? std::min(n_items, blocks) : n_items);
    {   // GGML_CUDA_MOE_F16_REGS=1: each instance's registers and shared memory, once
        static bool said = false;
        if (!said && getenv("GGML_CUDA_MOE_F16_REGS")) {
            said = true;
            hipFuncAttributes fa{};
            (void) hipFuncGetAttributes(&fa, (const void *) k_exp_f16<WT, GU, SUM, E, F>);
            GGML_LOG_INFO("k_exp_f16 type %d %s%s E %d F %d: %d registers, %d B of shared memory, %d B of private memory (spills), grid %d for %d items\n",
                WT, GU ? "gate/up" : "down", SUM ? " summed" : "", E, F, fa.numRegs, (int) fa.sharedSizeBytes, (int) fa.localSizeBytes, (int) grid, n_items);
        }
    }
    k_exp_f16<WT, GU, SUM, E, F><<<grid, 256, 0, stream>>>(a);
}

// DIAGNOSTIC (ggml_cuda_moe_f16_decode_rows): the rows as the kernels see them, through load_unit and put_unit, a thread
// a (row, half of a stage), its stages in order (the bit planes kept in pl), into out [n_rows][K] as FP16
template <int WT>
__global__ void k_moe_f16_decode(const uint8_t * w, const int64_t row_bytes, const int n_rows, const int K, _Float16 * out) {
    const int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= 2*n_rows) {
        return;
    }
    const int row = t >> 1, uj = t & 1;
    const uint8_t * wrow = w + (int64_t) row*row_bytes;
    uint32_t raw[raw_words(WT)];
    uint32_t pl[16] = {};
    for (int s = 0; s < K/64; s++) {
        load_unit<WT>(wrow, s, uj, raw, pl);
        u4 v[4];
        put_unit<WT>(raw, v, nullptr, nullptr);
        u4 * o = (u4 *) (out + (int64_t) row*K + 64*s + 32*uj);
        for (int k = 0; k < 4; k++) o[k] = v[k];
    }
}

} // namespace
#endif // defined(GGML_USE_HIP)

// DIAGNOSTIC: n_rows rows of K values of a type the FP16 kernels decode (not IQ2_S), from device memory, into out (device,
// FP16) as the kernels decode them; synchronous. Returns false for a type it does not decode
bool ggml_cuda_moe_f16_decode_rows(const int type, const void * w, const int64_t row_bytes, const int64_t n_rows, const int64_t K, void * out) {
#if defined(MOE_F16_HIP)
    const unsigned grid = (unsigned) ((2*n_rows + 255)/256);
    const uint8_t * wp = (const uint8_t *) w;
    _Float16 * op = (_Float16 *) out;
    switch (type) {
        case GGML_TYPE_IQ4_NL: k_moe_f16_decode<T_IQ4_NL><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ4_XS: k_moe_f16_decode<T_IQ4_XS><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ4_K:  k_moe_f16_decode<T_IQ4_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ5_K:  k_moe_f16_decode<T_IQ5_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ6_K:  k_moe_f16_decode<T_IQ6_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ3_K:  k_moe_f16_decode<T_IQ3_K><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_IQ3_KS: k_moe_f16_decode<T_IQ3_KS><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        case GGML_TYPE_Q2_0:   k_moe_f16_decode<T_Q2_0><<<grid, 256>>>(wp, row_bytes, (int) n_rows, (int) K, op); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return true;
#else
    GGML_UNUSED_VARS(type, w, row_bytes, n_rows, K, out);
    return false;
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
// down's separate rows (row t n_used + k: the k-th expert of token t; piece i holds the rows from row0[i] on) weighted
// and summed into the tokens' rows, 4 values a thread
struct moe_f16_pieces {
    const float * p[5];
    int row0[5];
};

static __global__ void k_moe_f16_combine(const moe_f16_pieces D, const float * __restrict__ w, float * __restrict__ out,
        const int64_t out_stride, const int n_used, const int n) {
    const int t = blockIdx.x;
    float wk[16];
    const float4 * rk[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const int r  = t*n_used + min(k, n_used - 1);
        const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
        wk[k] = k < n_used ? w[t*n_used + k] : 0.0f;
        rk[k] = (const float4 *) (D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_used; k++) {
            const float4 v = rk[k][c];
            s.x += wk[k]*v.x; s.y += wk[k]*v.y; s.z += wk[k]*v.z; s.w += wk[k]*v.w;
        }
        float * o = out + t*out_stride + 4*c;
        o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
    }
}

// the same from FP16 rows
static __global__ void k_moe_f16_combine16(const moe_f16_pieces D, const float * __restrict__ w, float * __restrict__ out,
        const int64_t out_stride, const int n_used, const int n) {
    const int t = blockIdx.x;
    float wk[16];
    const uint64_t * rk[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        const int r  = t*n_used + min(k, n_used - 1);
        const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
        wk[k] = k < n_used ? w[t*n_used + k] : 0.0f;
        rk[k] = (const uint64_t *) ((const _Float16 *) D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < n_used; k++) {
            struct h4 { _Float16 x, y, z, w; };
            const h4 v = __builtin_bit_cast(h4, rk[k][c]);
            s.x += wk[k]*(float) v.x; s.y += wk[k]*(float) v.y; s.z += wk[k]*(float) v.z; s.w += wk[k]*(float) v.w;
        }
        float * o = out + t*out_stride + 4*c;
        o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
    }
}

#endif // defined(MOE_F16_HIP)

#if defined(MOE_F16_HIP)
// down's rows of one pass (the rows lo .. hi - 1 of the order by expert, row r at r - lo in the pieces), weighted and
// summed into the tokens' rows: written by the first pass, added by the next ones. inv: the row of each (token, slot).
// A token's rows are summed in the order of its slots within a pass, the passes in their order
template <bool H16>
static __global__ void k_moe_f16_combine_part(const moe_f16_pieces D, const float * __restrict__ w, const int32_t * __restrict__ inv,
        const int lo, const int hi, const bool first, float * __restrict__ out, const int64_t out_stride, const int n_used, const int n,
        const int32_t * __restrict__ row_idx) {
    const int t = blockIdx.x;
    float wk[16];
    const char * rk[16];
    int m = 0;
    for (int k = 0; k < n_used; k++) {
        const int r = inv[t*n_used + k];
        if (r >= lo && r < hi) {
            const int rr = row_idx ? row_idx[r] : (r - lo);
            if (rr < 0) {
                continue;
            }
            const int pc = (rr >= D.row0[1]) + (rr >= D.row0[2]) + (rr >= D.row0[3]) + (rr >= D.row0[4]);
            wk[m] = w[t*n_used + k];
            rk[m] = (const char *) D.p[pc] + (int64_t) (rr - D.row0[pc])*n*(H16 ? 2 : 4);
            m++;
        }
    }
    for (int c = threadIdx.x; c < n/4; c += blockDim.x) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < m; k++) {
            if constexpr (H16) {
                struct h4 { _Float16 x, y, z, w; };
                const h4 v = __builtin_bit_cast(h4, ((const uint64_t *) rk[k])[c]);
                s.x += wk[k]*(float) v.x; s.y += wk[k]*(float) v.y; s.z += wk[k]*(float) v.z; s.w += wk[k]*(float) v.w;
            } else {
                const float4 v = ((const float4 *) rk[k])[c];
                s.x += wk[k]*v.x; s.y += wk[k]*v.y; s.z += wk[k]*v.z; s.w += wk[k]*v.w;
            }
        }
        float * o = out + t*out_stride + 4*c;
        if (first) {
            o[0] = s.x; o[1] = s.y; o[2] = s.z; o[3] = s.w;
        } else {
            o[0] += s.x; o[1] += s.y; o[2] += s.z; o[3] += s.w;
        }
    }
}

// each row's index in its pass: r - the last start at or before r
struct moe_f16_pass_starts {
    int n;
    int start[16];
};
static __global__ void k_moe_f16_pass_rows(int32_t * __restrict__ idx, const int rows, const moe_f16_pass_starts P) {
    for (int r = blockIdx.x*blockDim.x + threadIdx.x; r < rows; r += gridDim.x*blockDim.x) {
        int base = 0;
        for (int i = 1; i < P.n; i++) {
            base = r >= P.start[i] ? P.start[i] : base;
        }
        idx[r] = r - base;
    }
}

static __global__ void k_moe_f16_mask_rows(int32_t * __restrict__ idx, const int32_t * __restrict__ bounds,
        const uint8_t * __restrict__ skip_expert) {
    const int e = blockIdx.x;
    if (!skip_expert[e]) {
        return;
    }
    const int r0 = bounds[e];
    const int r1 = bounds[e + 1];
    for (int r = r0 + threadIdx.x; r < r1; r += blockDim.x) {
        idx[r] = -1;
    }
}
#endif // defined(MOE_F16_HIP)

// GGML_CUDA_MOE_DOWN_PASSES=N (2): down's separate rows are combined in N passes over the experts, each expert launched
// once: the block holds the rows of a pass (1 / N of them and a group's margin) and not all of them. 1: one pass
int ggml_cuda_moe_f16_down_passes() {
    static const int n = getenv("GGML_CUDA_MOE_DOWN_PASSES") ? std::min(std::max(atoi(getenv("GGML_CUDA_MOE_DOWN_PASSES")), 1), 16) : 2;
    return n;
}

void ggml_cuda_moe_f16_pass_rows(int32_t * idx, const int64_t rows, const int32_t * starts, const int n_starts, cudaStream_t stream,
        const int32_t * bounds_dev, const uint8_t * skip_expert_dev, const int n_expert) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_starts >= 1 && n_starts <= 16 && rows <= INT32_MAX);
    moe_f16_pass_starts P = {};
    P.n = n_starts;
    for (int i = 0; i < n_starts; i++) {
        P.start[i] = starts[i];
    }
    k_moe_f16_pass_rows<<<(unsigned) std::min<int64_t>((rows + 255)/256, 1024), 256, 0, stream>>>(idx, (int) rows, P);
    if (bounds_dev && skip_expert_dev && n_expert > 0) {
        k_moe_f16_mask_rows<<<(unsigned) n_expert, 256, 0, stream>>>(idx, bounds_dev, skip_expert_dev);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(idx, rows, starts, n_starts, stream, bounds_dev, skip_expert_dev, n_expert);
#endif // defined(MOE_F16_HIP)
}

// the rows lo .. hi - 1 (by expert) of down, held from row 0 of the pieces, into out: written (first) or added
void ggml_cuda_moe_f16_combine_part(float * const * pieces, const int64_t * piece_rows, const float * w, const int32_t * inv, const int64_t lo,
        const int64_t hi, const bool first, const int64_t n_tok, const int n_used, const int64_t n, float * out, const int64_t out_stride,
        cudaStream_t stream, const int32_t * row_idx) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_used >= 1 && n_used <= 16 && n % 4 == 0 && n_tok*n_used <= INT32_MAX);
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        GGML_ASSERT((uintptr_t) pieces[i] % 16 == 0);
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    GGML_ASSERT(row_idx != nullptr || row0 >= hi - lo);
    if (ggml_cuda_moe_f16_rows16()) {
        k_moe_f16_combine_part<true><<<(unsigned) n_tok, 256, 0, stream>>>(D, w, inv, (int) lo, (int) hi, first, out, out_stride, n_used, (int) n, row_idx);
    } else {
        k_moe_f16_combine_part<false><<<(unsigned) n_tok, 256, 0, stream>>>(D, w, inv, (int) lo, (int) hi, first, out, out_stride, n_used, (int) n, row_idx);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, w, inv, lo, hi, first, n_tok, n_used, n, out, out_stride, stream, row_idx);
#endif // defined(MOE_F16_HIP)
}

bool ggml_cuda_moe_f16_rows16() {
    static const bool on = !getenv("GGML_CUDA_MOE_DOWN_ROWS16") || atoi(getenv("GGML_CUDA_MOE_DOWN_ROWS16")) != 0;
    return on;
}

// down's separate rows [n_tok n_used][n] in 5 pieces of memory (16-byte aligned, piece_rows[i] rows in pieces[i], in
// order) into out[n_tok] rows of out_stride floats, weighted by w
void ggml_cuda_moe_f16_combine(float * const * pieces, const int64_t * piece_rows, const float * w, const int64_t n_tok, const int n_used,
        const int64_t n, float * out, const int64_t out_stride, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n_used >= 1 && n_used <= 16 && n % 4 == 0 && n_tok*n_used <= INT32_MAX);
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        GGML_ASSERT((uintptr_t) pieces[i] % 16 == 0);
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    GGML_ASSERT(row0 >= n_tok*n_used);
    if (ggml_cuda_moe_f16_rows16()) {
        k_moe_f16_combine16<<<(unsigned) n_tok, 256, 0, stream>>>(D, w, out, out_stride, n_used, (int) n);
    } else {
        k_moe_f16_combine<<<(unsigned) n_tok, 256, 0, stream>>>(D, w, out, out_stride, n_used, (int) n);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, w, n_tok, n_used, n, out, out_stride, stream);
#endif // defined(MOE_F16_HIP)
}

// the grouped MoE block of a prompt by these kernels, for the types they decode at the model's sizes, on RDNA3
// (GGML_CUDA_MOE_F16=0: MMQ)
bool ggml_cuda_moe_f16_applies(const int cc, const ggml_tensor * wg, const ggml_tensor * wd) {
#if defined(MOE_F16_HIP)
    static const bool on = !getenv("GGML_CUDA_MOE_F16") || atoi(getenv("GGML_CUDA_MOE_F16")) != 0;
    // the layer's sizes the kernels are built for (k_exp_f16's E, F): Qwen3.8-Flash-Next and Qwen4-35B-A3B
    const int64_t E = wg->ne[0], F = wg->ne[1];
    const bool shape_ok = (E == 2560 && F == 640) || (E == 2048 && F == 512);
    // the types of 256 values a block for down only when its rows (F values) are a whole number of them (Qwen4's 512,
    // not Qwen3.8's 640)
    const auto gu_ok = [](ggml_type t) { return t == GGML_TYPE_IQ2_S || t == GGML_TYPE_IQ3_K || t == GGML_TYPE_IQ3_KS || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS ||
                                                t == GGML_TYPE_IQ4_K || t == GGML_TYPE_IQ5_K || t == GGML_TYPE_IQ6_K || t == GGML_TYPE_IQ4_KS; };
    const auto d_ok  = [&](ggml_type t) { return t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_Q2_0 ||
                                                 (F % 256 == 0 && (t == GGML_TYPE_IQ4_K || t == GGML_TYPE_IQ5_K || t == GGML_TYPE_IQ6_K)); };
    // DIAGNOSTIC GGML_CUDA_MOE_F16_ONLY_GU=T / _ONLY_D=T: only the layers whose gate/up (down) is of ggml type T
    static const int only_gu = getenv("GGML_CUDA_MOE_F16_ONLY_GU") ? atoi(getenv("GGML_CUDA_MOE_F16_ONLY_GU")) : -1;
    static const int only_d  = getenv("GGML_CUDA_MOE_F16_ONLY_D")  ? atoi(getenv("GGML_CUDA_MOE_F16_ONLY_D"))  : -1;
    // DIAGNOSTIC GGML_CUDA_MOE_F16_NO_GU=T: not the layers whose gate/up is of ggml type T
    static const int no_gu = getenv("GGML_CUDA_MOE_F16_NO_GU") ? atoi(getenv("GGML_CUDA_MOE_F16_NO_GU")) : -1;
    if ((only_gu >= 0 && (int) wg->type != only_gu) || (only_d >= 0 && (int) wd->type != only_d) || (int) wg->type == no_gu) {
        return false;
    }
    return on && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && shape_ok && gu_ok(wg->type) && d_ok(wd->type) &&
        wd->ne[0] == F && wd->ne[1] == E &&
        wg->nb[1] == (size_t) (E/block_vals(wg->type)*block_bytes(wg->type)) &&
        wd->nb[1] == (size_t) (F/block_vals(wd->type)*block_bytes(wd->type));
#else
    GGML_UNUSED_VARS(cc, wg, wd);
    return false;
#endif // defined(MOE_F16_HIP)
}

// the rows of H the buffers hold: H is written by a group's gate / up launch and read by its down launch, so the rows
// of one launch are enough, an eighth of them all and never less than one expert's (n_tok at most); a larger group is
// launched by parts (ggml_cuda_moe_f16_group's h_row0). GGML_CUDA_MOE_F16_H_GROUP=0: all the rows
int64_t ggml_cuda_moe_f16_h_rows(const int64_t n_tok, const int64_t rows) {
    static const bool on = !getenv("GGML_CUDA_MOE_F16_H_GROUP") || atoi(getenv("GGML_CUDA_MOE_F16_H_GROUP")) != 0;
    return on ? std::min(rows, std::max(rows/8 + 1, n_tok)) : rows;
}

// the bytes its buffers take: the activation [n_tok][n_embd] and H [ggml_cuda_moe_f16_h_rows][n_ff] as FP16, the tiles, a tail
size_t ggml_cuda_moe_f16_bytes(const int64_t n_tok, const int64_t rows, const int64_t n_expert, const int64_t n_embd, const int64_t n_ff) {
    return (size_t) n_tok*n_embd*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*n_ff*2 +
        (size_t) (rows/128 + n_expert + 1)*sizeof(moe_f16_tile) + 256;
}

// the layer's tiles from the rows' bounds by expert (tile_first: n_expert + 1), and the activation as FP16.
// buf: ggml_cuda_moe_f16_bytes, aligned to 64 bytes
// skip: the experts the CPU computes (the prefill ring's CPU share), without tiles
void ggml_cuda_moe_f16_begin(char * buf, const float * x, const int64_t x_stride, const int64_t n_tok, const int64_t rows,
        const std::vector<int32_t> & bounds, std::vector<int32_t> & tile_first, cudaStream_t stream,
        const std::vector<uint8_t> * skip, const int64_t n_embd, const int64_t n_ff) {
#if defined(MOE_F16_HIP)
    const int64_t n_expert = (int64_t) bounds.size() - 1;
    std::vector<moe_f16_tile> tiles;
    tile_first.assign(n_expert + 1, 0);
    for (int64_t e = 0; e < n_expert; e++) {
        tile_first[e] = (int32_t) tiles.size();
        if (skip && (*skip)[e]) {
            continue;
        }
        for (int r = bounds[e]; r < bounds[e + 1]; r += 128) {
            tiles.push_back({(int) e, r, std::min(128, bounds[e + 1] - r)});
        }
    }
    tile_first[n_expert] = (int32_t) tiles.size();
    char * tl = buf + (size_t) n_tok*n_embd*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*n_ff*2;
    if (!tiles.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(tl, tiles.data(), tiles.size()*sizeof(moe_f16_tile), cudaMemcpyHostToDevice, stream));
    }
    k_moe_f16_act<<<(unsigned) n_tok, 256, 0, stream>>>(x, x_stride, (_Float16 *) buf, n_embd);
#else
    GGML_UNUSED_VARS(buf, x, x_stride, n_tok, rows, bounds, tile_first, stream, skip, n_embd, n_ff);
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
// the prefill ring's CPU share: row j of src (FP16, n values, host memory the device reads) into down's row idx[j] of the
// pieces (their FP16 rows)
static __global__ void k_moe_f16_rows_in(const moe_f16_pieces D, const uint4 * __restrict__ src, const int32_t * __restrict__ idx,
        const int n) {
    const int r  = idx[blockIdx.x];
    const int pc = (r >= D.row0[1]) + (r >= D.row0[2]) + (r >= D.row0[3]) + (r >= D.row0[4]);
    uint4 * d = (uint4 *) ((_Float16 *) D.p[pc] + (int64_t) (r - D.row0[pc])*n);
    const uint4 * s = src + (int64_t) blockIdx.x*(n/8);
    for (int c = threadIdx.x; c < n/8; c += blockDim.x) {
        d[c] = s[c];
    }
}
#endif // defined(MOE_F16_HIP)

// the prefill ring's CPU share: n_rows rows of n FP16 values (src, idx: device addresses of host memory) into down's
// rows idx[j] of the pieces (ggml_cuda_moe_f16_combine's layout, FP16 rows)
void ggml_cuda_moe_f16_rows_in(float * const * pieces, const int64_t * piece_rows, const void * src, const int32_t * idx,
        const int n_rows, const int64_t n, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    GGML_ASSERT(n % 8 == 0 && ggml_cuda_moe_f16_rows16());
    if (n_rows <= 0) {
        return;
    }
    moe_f16_pieces D;
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        D.p[i]    = pieces[i];
        D.row0[i] = (int) std::min<int64_t>(row0, INT32_MAX);
        row0 += piece_rows[i];
    }
    k_moe_f16_rows_in<<<(unsigned) n_rows, 256, 0, stream>>>(D, (const uint4 *) src, idx, (int) n);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(pieces, piece_rows, src, idx, n_rows, n, stream);
#endif // defined(MOE_F16_HIP)
}

// the IQ2_S codebook as FP16 values on the current device (16 KB, made once and kept), ready for the kernels launched on
// `stream` after this call
const uint8_t * ggml_cuda_moe_f16_iq2s_grid(cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    static std::mutex mutex;
    static uint8_t * grids[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mutex);
    const int device = ggml_cuda_get_device();
    if (grids[device] == nullptr) {
        CUDA_CHECK(cudaMalloc(&grids[device], 1024*16));
        k_iq2s_grid16<<<8, 256, 0, stream>>>(grids[device]);
        CUDA_CHECK(cudaGetLastError());
        // the kernels of any stream read it from now on
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return grids[device];
#else
    GGML_UNUSED(stream);
    return nullptr;
#endif // defined(MOE_F16_HIP)
}

#if defined(MOE_F16_HIP)
template <int E, int F>
static void moe_f16_group_impl(char * buf, const int64_t n_tok, const int64_t rows, const int64_t n_expert, const std::vector<int32_t> & tile_first,
        const int64_t e0, const int64_t e1, const ggml_type type_gu, const ggml_type type_d, const uint64_t * xe, const size_t row_gu,
        const size_t row_d, const int32_t * ids, const int n_used, float * down, const int64_t down_stride, const float * sum_w,
        cudaStream_t stream, float * const * down_pieces, const int64_t * down_piece_rows, const int32_t * down_piece_ids, const int64_t h_row0) {
    const int n_tiles = tile_first[e1] - tile_first[e0];
    if (n_tiles <= 0) {
        return;
    }
    // H holds the rows from h_row0 on (the first row of e0 or before): the kernels address it by the row
    _Float16 * x16 = (_Float16 *) buf;
    _Float16 * h16 = (_Float16 *) ((uintptr_t) (x16 + (size_t) n_tok*E) - (uintptr_t) h_row0*F*sizeof(_Float16));
    const moe_f16_tile * tiles = (const moe_f16_tile *) (buf + (size_t) n_tok*E*2 + (size_t) ggml_cuda_moe_f16_h_rows(n_tok, rows)*F*2) + tile_first[e0];
    exp_args a = {};
    a.ids = ids; a.n_used = n_used; a.tiles = tiles; a.n_tiles = n_tiles;
    a.grid16 = type_gu == GGML_TYPE_IQ2_S ? ggml_cuda_moe_f16_iq2s_grid(stream) : nullptr;
    a.xw0 = xe; a.xw1 = xe + n_expert; a.row_bytes = (int) row_gu; a.X = x16; a.out16 = h16;
    switch (type_gu) {
        case GGML_TYPE_IQ2_S:  launch<T_IQ2_S, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_K:  launch<T_IQ3_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_KS: launch<T_IQ3_KS, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_NL: launch<T_IQ4_NL, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_XS: launch<T_IQ4_XS, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_K:  launch<T_IQ4_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ5_K:  launch<T_IQ5_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ6_K:  launch<T_IQ6_K, true, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_KS: launch<T_IQ4_KS, true, false, E, F>(a, n_tiles, stream); break;
        default: GGML_ABORT("fatal error");
    }
    a.xw0 = xe + 2*n_expert; a.xw1 = nullptr; a.row_bytes = (int) row_d; a.X = h16; a.out16 = nullptr;
    a.out = down; a.out_stride = down_stride; a.sum_w = sum_w;
    a.rows16 = down_pieces && ggml_cuda_moe_f16_rows16();
    if (down_pieces && down_piece_ids) {
        a.ids = down_piece_ids;   // the passes: a row goes to its index in its pass
    }
    int64_t row0 = 0;
    for (int i = 0; i < 5; i++) {
        a.outp[i]     = down_pieces ? down_pieces[i] : down;
        a.out_row0[i] = down_pieces ? (int) std::min<int64_t>(row0, INT32_MAX) : (i == 0 ? 0 : INT32_MAX);
        row0 += down_pieces ? down_piece_rows[i] : 0;
    }
    if (type_d == GGML_TYPE_IQ4_NL) {
        if (sum_w) launch<T_IQ4_NL, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ4_NL, false, false, E, F>(a, n_tiles, stream);
    } else if (type_d == GGML_TYPE_Q2_0) {
        if (sum_w) launch<T_Q2_0, false, true, E, F>(a, n_tiles, stream); else launch<T_Q2_0, false, false, E, F>(a, n_tiles, stream);
    } else if constexpr (F % 256 == 0) {   // the types of 256 values a block (Qwen4's rows of 512)
        switch (type_d) {
            case GGML_TYPE_IQ4_K: if (sum_w) launch<T_IQ4_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ4_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_IQ5_K: if (sum_w) launch<T_IQ5_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ5_K, false, false, E, F>(a, n_tiles, stream); break;
            case GGML_TYPE_IQ6_K: if (sum_w) launch<T_IQ6_K, false, true, E, F>(a, n_tiles, stream); else launch<T_IQ6_K, false, false, E, F>(a, n_tiles, stream); break;
            default: GGML_ABORT("fatal error");
        }
    } else {
        GGML_ABORT("fatal error");
    }
}
#endif // defined(MOE_F16_HIP)

// the experts e0 .. e1 - 1 (their weights on the device): gate, up and SwiGLU into H, then down.
// xe: each expert's gate, up and down rows (3 x n_expert addresses, on the device); ids: each row's token*n_used + slot;
// sum_w: ggml_mul_mat_id_sum's weights (down then holds a row per token, zeroed before the first group), else nullptr;
// down_pieces: down's rows, not summed, in 5 pieces of memory of down_piece_rows[i] rows, else in down
// down_piece_ids: each row's index in the pieces (the passes), else ids
// h_row0: the first row H holds for this launch (its rows up to e1's end: ggml_cuda_moe_f16_h_rows at most)
void ggml_cuda_moe_f16_group(char * buf, const int64_t n_tok, const int64_t rows, const int64_t n_expert, const std::vector<int32_t> & tile_first,
        const int64_t e0, const int64_t e1, const ggml_type type_gu, const ggml_type type_d, const uint64_t * xe, const size_t row_gu,
        const size_t row_d, const int32_t * ids, const int n_used, float * down, const int64_t down_stride, const float * sum_w,
        cudaStream_t stream, float * const * down_pieces, const int64_t * down_piece_rows, const int32_t * down_piece_ids, const int64_t h_row0, const int64_t n_embd, const int64_t n_ff) {
#if defined(MOE_F16_HIP)
    if (n_embd == 2560 && n_ff == 640) {
        moe_f16_group_impl<2560, 640>(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0);
    } else if (n_embd == 2048 && n_ff == 512) {
        moe_f16_group_impl<2048, 512>(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0);
    } else {
        GGML_ABORT("%s: no kernels for a layer of %lld / %lld", __func__, (long long) n_embd, (long long) n_ff);
    }
#else
    GGML_UNUSED_VARS(buf, n_tok, rows, n_expert, tile_first, e0, e1, type_gu, type_d, xe, row_gu, row_d, ids, n_used, down, down_stride, sum_w, stream, down_pieces, down_piece_rows, down_piece_ids, h_row0, n_embd, n_ff);
#endif // defined(MOE_F16_HIP)
}

// ---------------------------------------------------------------------------------------------------------------------
// Ungated ReLU^2-clamped MoE prefill on RDNA3 FP16 WMMA (NemoChonk: E=768, F=4096, IQ3_XXS / MXFP4 / IQ3_KS / IQ4_NL)
// Matches: MUL_MAT_ID(up_exps) -> SCALE(s1) -> TANH -> SCALE(s2) -> RELU -> SQR -> MUL_MAT_ID(down_exps)
// Skips negative expert ids (-1) from direct-VRAM TP/EP cleanly; zero impact on gated MoE models.
// Kill switch: GGML_CUDA_MOE_UNGATED_F16=0
// ---------------------------------------------------------------------------------------------------------------------

#if defined(MOE_F16_HIP)
namespace {

const uint8_t * ggml_cuda_moe_f16_iq3xxs_grid(cudaStream_t stream) {
    static std::mutex mutex;
    static uint8_t * grids[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mutex);
    const int device = ggml_cuda_get_device();
    if (grids[device] == nullptr) {
        CUDA_CHECK(cudaMalloc(&grids[device], 256 * 8));
        k_iq3xxs_grid16<<<1, 256, 0, stream>>>(grids[device]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return grids[device];
}

template <int WT, int E, int F>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
k_exp_f16_up_relu2(const exp_args a, const float s1, const float s2) {
    static_assert(E % 64 == 0 && F % 64 == 0, "E multiple of 64, F multiple of 64");
    constexpr int K = E, NS = K / 64, NFB = (F + 127) / 128;
    constexpr bool F_TAIL = (F % 128) != 0;
    constexpr bool HG = WT == T_IQ2_S || WT == T_IQ3_XXS;
    __shared__ __attribute__((aligned(32))) _Float16 smem[(128 + 128) * HLD];
    const uint8_t * sgrid = a.grid16;
    __shared__ u2 ssign[16];
    __shared__ int srow[128];
    _Float16 (* wt)[HLD] = (_Float16 (*)[HLD]) smem;
    _Float16 (* bt)[HLD] = (_Float16 (*)[HLD]) (smem + 128 * HLD);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1;
    if constexpr (HG) {
        if (tid < 16) {
            ssign[tid] = u2{(tid & 1) * 0x8000u | ((tid >> 1) & 1) * 0x80000000u,
                            ((tid >> 2) & 1) * 0x8000u | ((tid >> 3) & 1) * 0x80000000u};
        }
    }
    const int nwork = a.n_tiles * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const moe_f16_tile t = a.tiles[w / NFB];
        const int fb = w % NFB, nrows = t.n;
        const bool row_ok = !F_TAIL || (fb * 128 + ur < F);
        const uint8_t * wrow = (const uint8_t *) (uintptr_t) a.xw0[t.e] + (int64_t) (fb * 128 + ur) * a.row_bytes;
        u4 * bdst = (u4 *) &bt[ur][32 * uj];
        u4 * wdst = (u4 *) &wt[ur][32 * uj];
        uint32_t raw[raw_words(WT)];
        uint32_t pl[16];
        lds_barrier();
        if (tid < 128) {
            const int r = t.row0 + min(tid, nrows - 1);
            srow[tid] = a.ids[r] / a.n_used;
        }
        if (row_ok) {
            load_unit<WT>(wrow, 0, uj, raw, pl);
        }
        lds_barrier();
        const u4 * bsrc = (const u4 *) (a.X + (int64_t) srow[ur] * K + 32 * uj);
        u4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        if (row_ok) {
            put_unit<WT>(raw, wdst, sgrid, ssign);
        } else {
            wdst[0] = u4{0, 0, 0, 0}; wdst[1] = u4{0, 0, 0, 0}; wdst[2] = u4{0, 0, 0, 0}; wdst[3] = u4{0, 0, 0, 0};
        }
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        if (row_ok) {
            load_unit<WT>(wrow, 1, uj, raw, pl);
        }
        b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];
        const bool on = 64 * wn < nrows;
        const int ncol = min(4, (nrows - 64 * wn + 15) >> 4);
        v8f acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++) acc[mt][nt] = (v8f) 0.0f;
#pragma unroll 1
        for (int s = 0; s < NS; s++) {
            lds_barrier();
            if (on) {
                if (ncol == 4) {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const vfrag B0 = ldf(&bt[64 * wn + l16][16 * q]),      B1 = ldf(&bt[64 * wn + 16 + l16][16 * q]);
                        const vfrag B2 = ldf(&bt[64 * wn + 32 + l16][16 * q]), B3 = ldf(&bt[64 * wn + 48 + l16][16 * q]);
                        const vfrag A0 = ldf(&wt[32 * wm + l16][16 * q]),      A1 = ldf(&wt[32 * wm + 16 + l16][16 * q]);
                        acc[0][0] = wmma(A0, B0, acc[0][0]);
                        acc[0][1] = wmma(A0, B1, acc[0][1]);
                        acc[0][2] = wmma(A0, B2, acc[0][2]);
                        acc[0][3] = wmma(A0, B3, acc[0][3]);
                        acc[1][0] = wmma(A1, B0, acc[1][0]);
                        acc[1][1] = wmma(A1, B1, acc[1][1]);
                        acc[1][2] = wmma(A1, B2, acc[1][2]);
                        acc[1][3] = wmma(A1, B3, acc[1][3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const vfrag A0 = ldf(&wt[32 * wm + l16][16 * q]), A1 = ldf(&wt[32 * wm + 16 + l16][16 * q]);
#pragma unroll
                        for (int nt = 0; nt < 3; nt++) {
                            if (nt < ncol) {
                                const vfrag Bn = ldf(&bt[64 * wn + 16 * nt + l16][16 * q]);
                                acc[0][nt] = wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                lds_barrier();
                if (row_ok) {
                    put_unit<WT>(raw, wdst, sgrid, ssign);
                }
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) {
                    if (row_ok) {
                        load_unit<WT>(wrow, s + 2, uj, raw, pl);
                    }
                    b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3];
                }
            }
        }
        if (!on) {
            continue;
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            if constexpr (F_TAIL) {
                if (fb * 128 + 32 * wm + 16 * mt >= F) {
                    continue;
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int r = 64 * wn + 16 * nt + l16;
                if (r < nrows) {
#if defined(MOE_F16_GFX12)
                    _Float16 * d = a.out16 + (int64_t) (t.row0 + r) * F + fb * 128 + 32 * wm + 16 * mt + 8 * hi;
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float v = acc[mt][nt][i];
                        float y = 0.0f;
                        if (v > 0.0f) {
                            const float th = s1 > 0.0f ? (tanhf(s1 * v) * s2) : v;
                            y = fminf(th * th, 65504.0f);
                        }
                        d[i] = (_Float16) y;
                    }
#else
                    _Float16 * d = a.out16 + (int64_t) (t.row0 + r) * F + fb * 128 + 32 * wm + 16 * mt + hi;
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const float v = acc[mt][nt][i];
                        float y = 0.0f;
                        if (v > 0.0f) {
                            const float th = s1 > 0.0f ? (tanhf(s1 * v) * s2) : v;
                            y = fminf(th * th, 65504.0f);
                        }
                        d[2 * i] = (_Float16) y;
                    }
#endif
                }
            }
        }
    }
}

template <int E, int F>
void launch_ungated_up(const ggml_type t, const exp_args & a, const int n_tiles, const float s1, const float s2, cudaStream_t stream) {
    const unsigned grid = (unsigned) (n_tiles * ((F + 127) / 128));
    switch (t) {
        case GGML_TYPE_Q2_0:    k_exp_f16_up_relu2<T_Q2_0,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_Q4_0:    k_exp_f16_up_relu2<T_Q4_0,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_Q4_1:    k_exp_f16_up_relu2<T_Q4_1,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_Q5_0:    k_exp_f16_up_relu2<T_Q5_0,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_Q5_1:    k_exp_f16_up_relu2<T_Q5_1,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_Q8_0:    k_exp_f16_up_relu2<T_Q8_0,    E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_IQ3_XXS: k_exp_f16_up_relu2<T_IQ3_XXS, E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_MXFP4:   k_exp_f16_up_relu2<T_MXFP4,   E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_IQ3_KS:  k_exp_f16_up_relu2<T_IQ3_KS,  E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_IQ3_K:   k_exp_f16_up_relu2<T_IQ3_K,   E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_IQ4_NL:  k_exp_f16_up_relu2<T_IQ4_NL,  E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        case GGML_TYPE_IQ4_XS:  k_exp_f16_up_relu2<T_IQ4_XS,  E, F><<<grid, 256, 0, stream>>>(a, s1, s2); break;
        default: GGML_ABORT("moe_ungated_f16: unsupported up type %d", (int) t);
    }
}

template <int E, int F>
void launch_ungated_down(const ggml_type t, const exp_args & a, const int n_tiles, cudaStream_t stream, const bool is_col = false) {
    if (is_col && t == GGML_TYPE_MXFP4) {
        launch<T_MXFP4_COL, false, false, E, F>(a, n_tiles, stream);
        return;
    }
    switch (t) {
        case GGML_TYPE_Q2_0:    launch<T_Q2_0,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q4_0:    launch<T_Q4_0,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q4_1:    launch<T_Q4_1,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q5_0:    launch<T_Q5_0,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q5_1:    launch<T_Q5_1,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_Q8_0:    launch<T_Q8_0,    false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_XXS: launch<T_IQ3_XXS, false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_MXFP4:   launch<T_MXFP4,   false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_KS:  launch<T_IQ3_KS,  false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ3_K:   launch<T_IQ3_K,   false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_NL:  launch<T_IQ4_NL,  false, false, E, F>(a, n_tiles, stream); break;
        case GGML_TYPE_IQ4_XS:  launch<T_IQ4_XS,  false, false, E, F>(a, n_tiles, stream); break;
        default: GGML_ABORT("moe_ungated_f16: unsupported down type %d", (int) t);
    }
}

bool ungated_f16_type_ok(const ggml_type t, int64_t K) {
    if (K % block_vals(t) != 0) {
        return false;
    }
    return t == GGML_TYPE_Q2_0    || t == GGML_TYPE_Q4_0  || t == GGML_TYPE_Q4_1  ||
           t == GGML_TYPE_Q5_0    || t == GGML_TYPE_Q5_1  || t == GGML_TYPE_Q8_0  ||
           t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_MXFP4 || t == GGML_TYPE_IQ3_KS ||
           t == GGML_TYPE_IQ3_K   || t == GGML_TYPE_IQ4_NL || t == GGML_TYPE_IQ4_XS;
}

} // namespace
#endif // defined(MOE_F16_HIP)

bool ggml_cuda_moe_ungated_f16_types_ok(int cc, const ggml_tensor * wu, const ggml_tensor * wd) {
#if defined(MOE_F16_HIP)
    static const bool on = !getenv("GGML_CUDA_MOE_UNGATED_F16") || atoi(getenv("GGML_CUDA_MOE_UNGATED_F16")) != 0;
    if (!on || !wu || !wd || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    const int64_t E = wu->ne[0], F = wu->ne[1], n_expert = wu->ne[2];
    const bool shape_ok = (E == 768 && F == 4096) || (E == 2688 && F == 1856);
    if (!shape_ok || wu->ne[3] != 1 || wd->ne[3] != 1 ||
            wd->ne[0] != F || wd->ne[1] != E || wd->ne[2] != n_expert) {
        return false;
    }
    if (!ungated_f16_type_ok(wu->type, E) || !ungated_f16_type_ok(wd->type, F)) {
        return false;
    }
    return wu->nb[1] == (size_t) (E / block_vals(wu->type) * block_bytes(wu->type)) &&
           wd->nb[1] == (size_t) (F / block_vals(wd->type) * block_bytes(wd->type));
#else
    GGML_UNUSED_VARS(cc, wu, wd);
    return false;
#endif // defined(MOE_F16_HIP)
}

static bool ggml_cuda_moe_ungated_f16_match_common(const ggml_cgraph * cgraph, int i, int cc, bool host_weights, int64_t min_tok) {
#if defined(MOE_F16_HIP)
    static const bool on = !getenv("GGML_CUDA_MOE_UNGATED_F16") || atoi(getenv("GGML_CUDA_MOE_UNGATED_F16")) != 0;
    if (!on || i + 3 >= cgraph->n_nodes || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    const ggml_tensor * up   = cgraph->nodes[i];
    const ggml_tensor * down = nullptr;
    bool clamped = false;
    if (up->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    // 7-node clamped ReLU^2 (NemoChonk)
    if (i + 6 < cgraph->n_nodes) {
        const ggml_tensor * s1_n = cgraph->nodes[i + 1];
        const ggml_tensor * th_n = cgraph->nodes[i + 2];
        const ggml_tensor * s2_n = cgraph->nodes[i + 3];
        const ggml_tensor * rl_n = cgraph->nodes[i + 4];
        const ggml_tensor * sq_n = cgraph->nodes[i + 5];
        const ggml_tensor * dn_n = cgraph->nodes[i + 6];
        if (s1_n->op == GGML_OP_SCALE && th_n->op == GGML_OP_UNARY &&
                s2_n->op == GGML_OP_SCALE && rl_n->op == GGML_OP_UNARY && sq_n->op == GGML_OP_SQR &&
                dn_n->op == GGML_OP_MUL_MAT_ID &&
                ggml_get_unary_op(th_n) == GGML_UNARY_OP_TANH && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                s1_n->src[0] == up && th_n->src[0] == s1_n && s2_n->src[0] == th_n &&
                rl_n->src[0] == s2_n && sq_n->src[0] == rl_n && dn_n->src[1] == sq_n &&
                ggml_get_op_params_f32(s1_n, 1) == 0.0f && ggml_get_op_params_f32(s2_n, 1) == 0.0f &&
                ggml_get_op_params_f32(s1_n, 0) > 0.0f && ggml_get_op_params_f32(s2_n, 0) > 0.0f) {
            down = dn_n;
            clamped = true;
        }
    }
    // 4-node unclamped ReLU^2 (Nemotron-H MoE / Cascade-3)
    if (!down) {
        const ggml_tensor * rl_n = cgraph->nodes[i + 1];
        const ggml_tensor * sq_n = cgraph->nodes[i + 2];
        const ggml_tensor * dn_n = cgraph->nodes[i + 3];
        if (rl_n->op == GGML_OP_UNARY && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                sq_n->op == GGML_OP_SQR && dn_n->op == GGML_OP_MUL_MAT_ID &&
                rl_n->src[0] == up && sq_n->src[0] == rl_n && dn_n->src[1] == sq_n) {
            down = dn_n;
            clamped = false;
        }
    }
    if (!down) {
        return false;
    }
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * wd  = down->src[0];
    if (down->src[2] != ids || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || down->type != GGML_TYPE_F32 ||
            x->ne[1] != 1 || x->ne[3] != 1 || wu->ne[3] != 1 || wd->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            !ggml_is_contiguous(x) || ids->nb[0] != sizeof(int32_t) || ids->nb[1] < (size_t) ids->ne[0] * sizeof(int32_t) ||
            !ggml_is_contiguous(down)) {
        return false;
    }
    if (!wu->buffer || !wd->buffer) {
        return false;
    }
    if (host_weights) {
        if (!ggml_backend_buffer_is_host(wu->buffer) || !ggml_backend_buffer_is_host(wd->buffer)) {
            return false;
        }
    } else {
        if (ggml_backend_buffer_is_host(wu->buffer) || ggml_backend_buffer_is_host(wd->buffer) ||
                ggml_cuda_moe_prefill_table(wu->data) || ggml_cuda_moe_prefill_table(wd->data)) {
            return false;
        }
    }
    const int64_t E = wu->ne[0];
    const int64_t n_tok = ids->ne[1];
    if (n_tok < min_tok || x->ne[0] != E || x->ne[2] != n_tok) {
        return false;
    }
    if (!ggml_cuda_moe_ungated_f16_types_ok(cc, wu, wd)) {
        return false;
    }
    if (clamped) {
        const int nodes[7] = { i, i + 1, i + 2, i + 3, i + 4, i + 5, i + 6 };
        const enum ggml_op ops[7] = { GGML_OP_MUL_MAT_ID, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE,
                                      GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT_ID };
        const int out_idx = i + 6;
        return ggml_can_fuse_subgraph_ext(cgraph, nodes, 7, ops, &out_idx, 1);
    } else {
        const int nodes[4] = { i, i + 1, i + 2, i + 3 };
        const enum ggml_op ops[4] = { GGML_OP_MUL_MAT_ID, GGML_OP_UNARY, GGML_OP_SQR, GGML_OP_MUL_MAT_ID };
        const int out_idx = i + 3;
        return ggml_can_fuse_subgraph_ext(cgraph, nodes, 4, ops, &out_idx, 1);
    }
#else
    GGML_UNUSED_VARS(cgraph, i, cc, host_weights, min_tok);
    return false;
#endif // defined(MOE_F16_HIP)
}

bool ggml_cuda_moe_ungated_f16_match(const ggml_cgraph * cgraph, int i, int cc) {
    static const int64_t min_tok = getenv("GGML_CUDA_MOE_UNGATED_F16_MIN") ? atoll(getenv("GGML_CUDA_MOE_UNGATED_F16_MIN")) : 32;
    return ggml_cuda_moe_ungated_f16_match_common(cgraph, i, cc, /*host_weights =*/ false, min_tok);
}

bool ggml_cuda_moe_ungated_f16_host_match(const ggml_cgraph * cgraph, int i, int cc) {
    static const bool on = !getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16") || atoi(getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16")) != 0;
    return on && ggml_cuda_moe_ungated_f16_match_common(cgraph, i, cc, /*host_weights =*/ true, /*min_tok =*/ 65);
}

void ggml_cuda_moe_ungated_f16_act(
        const float * x, int64_t x_stride, void * x16_d, int64_t n_tok, int64_t E, cudaStream_t stream) {
#if defined(MOE_F16_HIP)
    k_moe_f16_act<<<(unsigned) n_tok, 256, 0, stream>>>(x, x_stride, (_Float16 *) x16_d, E);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(x, x_stride, x16_d, n_tok, E, stream);
#endif
}

void ggml_cuda_moe_ungated_f16_run_tiles(
        ggml_type up_type, ggml_type dn_type,
        int64_t E, int64_t F,
        const void * x16_d, void * h_base,
        const ggml_cuda_moe_f16_tile * tiles_d, int n_tiles,
        const int32_t * ids_d, int n_used,
        const uint64_t * xe_d, int64_t n_expert,
        int up_row_bytes, int dn_row_bytes,
        float s1, float s2,
        float * down_d, int64_t down_stride,
        cudaStream_t stream,
        bool dn_is_col) {
#if defined(MOE_F16_HIP)
    if (n_tiles <= 0) {
        return;
    }
    const uint8_t * grid_up = up_type == GGML_TYPE_IQ3_XXS ? ggml_cuda_moe_f16_iq3xxs_grid(stream) : nullptr;
    const uint8_t * grid_dn = dn_type == GGML_TYPE_IQ3_XXS ? ggml_cuda_moe_f16_iq3xxs_grid(stream) : nullptr;

    exp_args a = {};
    a.ids       = ids_d;
    a.n_used    = n_used;
    a.tiles     = tiles_d;
    a.n_tiles   = n_tiles;
    a.grid16    = grid_up;
    a.xw0       = xe_d;
    a.row_bytes = up_row_bytes;
    a.X         = (const _Float16 *) x16_d;
    a.out16     = (_Float16 *) h_base;
    if (E == 2688 && F == 1856) {
        launch_ungated_up<2688, 1856>(up_type, a, n_tiles, s1, s2, stream);
    } else {
        launch_ungated_up<768, 4096>(up_type, a, n_tiles, s1, s2, stream);
    }

    a.grid16      = grid_dn;
    a.xw0         = xe_d + n_expert;
    a.row_bytes   = dn_row_bytes;
    a.X           = (const _Float16 *) h_base;
    a.out16       = nullptr;
    a.out         = down_d;
    a.out_stride  = down_stride;
    a.rows16      = false;
    a.outp[0]     = down_d;
    a.out_row0[0] = 0;
    for (int p = 1; p < 5; p++) {
        a.outp[p]     = down_d;
        a.out_row0[p] = INT32_MAX;
    }
    if (E == 2688 && F == 1856) {
        launch_ungated_down<2688, 1856>(dn_type, a, n_tiles, stream, dn_is_col);
    } else {
        launch_ungated_down<768, 4096>(dn_type, a, n_tiles, stream, dn_is_col);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(up_type, dn_type, E, F, x16_d, h_base, tiles_d, n_tiles, ids_d, n_used, xe_d, n_expert,
                     up_row_bytes, dn_row_bytes, s1, s2, down_d, down_stride, stream, dn_is_col);
#endif
}

int ggml_cuda_moe_ungated_f16(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
#if defined(MOE_F16_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_moe_ungated_f16_match(cgraph, i, cc)) {
        return 0;
    }
    const ggml_tensor * up   = cgraph->nodes[i];
    const bool clamped = cgraph->nodes[i + 1]->op == GGML_OP_SCALE;
    const int  skip    = clamped ? 6 : 3;
    const ggml_tensor * down = cgraph->nodes[i + skip];
    const float s1 = clamped ? ggml_get_op_params_f32(cgraph->nodes[i + 1], 0) : 0.0f;
    const float s2 = clamped ? ggml_get_op_params_f32(cgraph->nodes[i + 3], 0) : 0.0f;
    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * wd  = down->src[0];
    const int64_t E = wu->ne[0], F = wu->ne[1], n_expert = wu->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];

    // Check down does not overlap x or ids (ids may be a strided view of argsort output on 1-GPU)
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
        const size_t b_span = b->ne[1] > 1 ? (size_t) b->nb[1] * (size_t) b->ne[1] : ggml_nbytes(b);
        const char * b0 = (const char *) b->data, * b1 = b0 + std::max(ggml_nbytes(b), b_span);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(down, x) || overlaps(down, ids)) {
        return 0;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t total_slots = n_used * n_tok;
    static thread_local std::vector<int32_t>      h_ids;
    static thread_local std::vector<int32_t>      bounds;
    static thread_local std::vector<int32_t>      cur;
    static thread_local std::vector<int32_t>      sorted_ids;
    static thread_local std::vector<moe_f16_tile> tiles;
    static thread_local std::vector<int32_t>      tile_first;
    static thread_local std::vector<uint64_t>     xe_host;

    h_ids.resize((size_t) total_slots);
    if (ids->nb[1] == (size_t) n_used * sizeof(int32_t)) {
        CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), ids->data, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(h_ids.data(), (size_t) n_used * sizeof(int32_t),
                ids->data, ids->nb[1], (size_t) n_used * sizeof(int32_t), (size_t) n_tok,
                cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    bounds.assign((size_t) n_expert + 1, 0);
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert) {
            bounds[e + 1]++;
        }
    }
    int64_t max_exp_rows = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (bounds[e + 1] > max_exp_rows) {
            max_exp_rows = bounds[e + 1];
        }
        bounds[e + 1] += bounds[e];
    }
    const int64_t owned_rows = bounds[n_expert];

    if (owned_rows < total_slots) {
        CUDA_CHECK(cudaMemsetAsync(down->data, 0, ggml_nbytes(down), stream));
    }
    if (owned_rows == 0) {
        return skip;
    }

    cur = bounds;
    sorted_ids.resize((size_t) owned_rows);
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert) {
            sorted_ids[cur[e]++] = (int32_t) k;
        }
    }

    tiles.clear();
    tile_first.assign((size_t) n_expert + 1, 0);
    tiles.reserve((size_t) (owned_rows / 128 + n_expert + 1));
    for (int64_t e = 0; e < n_expert; ++e) {
        tile_first[e] = (int32_t) tiles.size();
        for (int32_t r = bounds[e]; r < bounds[e + 1]; r += 128) {
            tiles.push_back({ (int) e, r, std::min(128, bounds[e + 1] - r) });
        }
    }
    tile_first[n_expert] = (int32_t) tiles.size();

    xe_host.resize((size_t) (2 * n_expert));
    for (int64_t e = 0; e < n_expert; ++e) {
        xe_host[e]            = (uint64_t) (uintptr_t) ((const char *) wu->data + (size_t) e * wu->nb[2]);
        xe_host[n_expert + e] = (uint64_t) (uintptr_t) ((const char *) wd->data + (size_t) e * wd->nb[2]);
    }

    const int64_t h_cap = std::max<int64_t>(max_exp_rows, std::min<int64_t>(owned_rows, std::max<int64_t>(n_tok, owned_rows / 4 + 1)));
    const size_t x_bytes    = (size_t) n_tok * E * sizeof(_Float16);
    const size_t h_bytes    = (size_t) h_cap * F * sizeof(_Float16);
    const size_t t_bytes    = tiles.size() * sizeof(moe_f16_tile);
    const size_t ids_bytes  = sorted_ids.size() * sizeof(int32_t);
    const size_t xe_bytes   = xe_host.size() * sizeof(uint64_t);
    const auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63); };
    const size_t off_h   = align64(x_bytes);
    const size_t off_t   = align64(off_h + h_bytes);
    const size_t off_ids = align64(off_t + t_bytes);
    const size_t off_xe  = align64(off_ids + ids_bytes);
    const size_t total_b = align64(off_xe + xe_bytes);

    ggml_cuda_pool_alloc<char> pool_buf(ctx.pool(), total_b);
    char * base = pool_buf.get();
    _Float16 *     x16_d   = (_Float16 *) base;
    _Float16 *     h16_d   = (_Float16 *) (base + off_h);
    moe_f16_tile * tiles_d = (moe_f16_tile *) (base + off_t);
    int32_t *      ids_d   = (int32_t *) (base + off_ids);
    uint64_t *     xe_d    = (uint64_t *) (base + off_xe);

    CUDA_CHECK(cudaMemcpyAsync(tiles_d, tiles.data(), t_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ids_d, sorted_ids.data(), ids_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(xe_d, xe_host.data(), xe_bytes, cudaMemcpyHostToDevice, stream));

    k_moe_f16_act<<<(unsigned) n_tok, 256, 0, stream>>>((const float *) x->data, (int64_t) (x->nb[2] / sizeof(float)), x16_d, E);

    const uint8_t * grid_up = wu->type == GGML_TYPE_IQ3_XXS ? ggml_cuda_moe_f16_iq3xxs_grid(stream) : nullptr;
    const uint8_t * grid_dn = wd->type == GGML_TYPE_IQ3_XXS ? ggml_cuda_moe_f16_iq3xxs_grid(stream) : nullptr;

    for (int64_t e0 = 0; e0 < n_expert; ) {
        if (bounds[e0] == bounds[e0 + 1]) {
            e0++;
            continue;
        }
        int64_t e1 = e0 + 1;
        while (e1 < n_expert && bounds[e1 + 1] - bounds[e0] <= h_cap) {
            e1++;
        }
        const int n_tiles = tile_first[e1] - tile_first[e0];
        if (n_tiles > 0) {
            const int64_t h_row0 = bounds[e0];
            _Float16 * h_base = (_Float16 *) ((uintptr_t) h16_d - (uintptr_t) h_row0 * F * sizeof(_Float16));
            exp_args a = {};
            a.ids       = ids_d;
            a.n_used    = (int) n_used;
            a.tiles     = tiles_d + tile_first[e0];
            a.n_tiles   = n_tiles;
            a.grid16    = grid_up;
            a.xw0       = xe_d;
            a.row_bytes = (int) wu->nb[1];
            a.X         = x16_d;
            a.out16     = h_base;
            if (E == 2688 && F == 1856) {
                launch_ungated_up<2688, 1856>(wu->type, a, n_tiles, s1, s2, stream);
            } else {
                launch_ungated_up<768, 4096>(wu->type, a, n_tiles, s1, s2, stream);
            }

            a.grid16     = grid_dn;
            a.xw0        = xe_d + n_expert;
            a.row_bytes  = (int) wd->nb[1];
            a.X          = h_base;
            a.out16      = nullptr;
            a.out        = (float *) down->data;
            a.out_stride = (int64_t) (down->nb[1] / sizeof(float));
            a.rows16     = false;
            a.outp[0]    = (float *) down->data;
            a.out_row0[0] = 0;
            for (int p = 1; p < 5; p++) {
                a.outp[p]     = (float *) down->data;
                a.out_row0[p] = INT32_MAX;
            }
            const bool is_col_mxfp4 = wd->type == GGML_TYPE_MXFP4 && ggml_cuda_down_is_col_mxfp4(wd->data);
            if (E == 2688 && F == 1856) {
                launch_ungated_down<2688, 1856>(wd->type, a, n_tiles, stream, is_col_mxfp4);
            } else {
                launch_ungated_down<768, 4096>(wd->type, a, n_tiles, stream, is_col_mxfp4);
            }
        }
        e0 = e1;
    }
    CUDA_CHECK(cudaGetLastError());
    return skip;
#else
    GGML_UNUSED_VARS(ctx, cgraph, i);
    return 0;
#endif // defined(MOE_F16_HIP)
}
