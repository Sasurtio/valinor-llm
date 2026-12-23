#include "moe-cache-nemochonk.cuh"
#include "moe-cache.cuh"
#include "moe-f16.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include "../ggml-backend-moe-cache.h"
#include "../ggml-moe-mxfp4-col.h"
#include "amd-lds-barrier.cuh"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

bool ggml_cuda_nemochonk_match_ungated_moe(
        const ggml_cgraph * cgraph, int i,
        ggml_tensor ** up_out,
        ggml_tensor ** down_out,
        float * clamp_out,
        int * skip_out) {
    if (!cgraph || i < 0 || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * up = cgraph->nodes[i + 0];
    if (up->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    // 7-node clamped ReLU^2 (NemoChonk): up -> scale(1/c) -> tanh -> scale(c) -> relu -> sqr -> down
    if (i + 6 < cgraph->n_nodes) {
        ggml_tensor * s1_n = cgraph->nodes[i + 1];
        ggml_tensor * th_n = cgraph->nodes[i + 2];
        ggml_tensor * s2_n = cgraph->nodes[i + 3];
        ggml_tensor * rl_n = cgraph->nodes[i + 4];
        ggml_tensor * sq_n = cgraph->nodes[i + 5];
        ggml_tensor * down = cgraph->nodes[i + 6];
        if (s1_n->op == GGML_OP_SCALE && th_n->op == GGML_OP_UNARY &&
                s2_n->op == GGML_OP_SCALE && rl_n->op == GGML_OP_UNARY && sq_n->op == GGML_OP_SQR &&
                down->op == GGML_OP_MUL_MAT_ID &&
                ggml_get_unary_op(th_n) == GGML_UNARY_OP_TANH && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                s1_n->src[0] == up && th_n->src[0] == s1_n && s2_n->src[0] == th_n &&
                rl_n->src[0] == s2_n && sq_n->src[0] == rl_n && down->src[1] == sq_n &&
                up->src[2] == down->src[2] &&
                ggml_get_op_params_f32(s1_n, 1) == 0.0f && ggml_get_op_params_f32(s2_n, 1) == 0.0f) {
            const float s1 = ggml_get_op_params_f32(s1_n, 0);
            const float s2 = ggml_get_op_params_f32(s2_n, 0);
            if (s1 > 0.0f && s2 > 0.0f && fabsf(s1 * s2 - 1.0f) <= 1e-3f) {
                if (up_out)    *up_out    = up;
                if (down_out)  *down_out  = down;
                if (clamp_out) *clamp_out = s2;
                if (skip_out)  *skip_out  = 6;
                return true;
            }
        }
    }
    // 4-node unclamped ReLU^2 (Nemotron-H MoE / Cascade-3): up -> relu -> sqr -> down
    {
        ggml_tensor * rl_n = cgraph->nodes[i + 1];
        ggml_tensor * sq_n = cgraph->nodes[i + 2];
        ggml_tensor * down = cgraph->nodes[i + 3];
        if (rl_n->op == GGML_OP_UNARY && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                sq_n->op == GGML_OP_SQR && down->op == GGML_OP_MUL_MAT_ID &&
                rl_n->src[0] == up && sq_n->src[0] == rl_n && down->src[1] == sq_n &&
                up->src[2] == down->src[2]) {
            if (up_out)    *up_out    = up;
            if (down_out)  *down_out  = down;
            if (clamp_out) *clamp_out = 0.0f;
            if (skip_out)  *skip_out  = 3;
            return true;
        }
    }
    return false;
}

static __global__ void k_nemochonk_relu2_q8_1(
        const float * __restrict__ up_f32,
        const uint64_t * __restrict__ plan_up,
        block_q8_1 * __restrict__ q8_mid,
        const int64_t n_ff,
        const int64_t padded_ff,
        const float clamp_limit,
        const float inv_clamp) {
    const int row = (int) blockIdx.y;
    if (plan_up && plan_up[row] == 0ULL) {
        return;
    }
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= padded_ff) {
        return;
    }
    float xi = 0.0f;
    if (i0 < n_ff) {
        const float raw = up_f32[(int64_t) row * n_ff + i0];
        const float t = clamp_limit > 0.0f ? clamp_limit * tanhf(raw * inv_clamp) : raw;
        xi = t > 0.0f ? t * t : 0.0f;
    }
    float amax = fabsf(xi);
    float sum  = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);

    const int64_t ib  = ((int64_t) row * padded_ff + i0) / QK8_1;
    const int64_t iqs = i0 & (QK8_1 - 1);

    q8_mid[ib].qs[iqs] = q;
    if (iqs == 0) {
        q8_mid[ib].ds = make_half2(d, sum);
    }
}

void ggml_cuda_nemochonk_relu2_q8_1(
        const float * up_f32,
        const uint64_t * plan_up,
        void * q8_mid,
        int64_t n_ff,
        int64_t padded_ff,
        int rows,
        float clamp_limit,
        cudaStream_t stream) {
    if (rows <= 0 || padded_ff <= 0) {
        return;
    }
    const int block_sz = 256;
    const dim3 grid((unsigned) ((padded_ff + block_sz - 1) / block_sz), (unsigned) rows);
    const dim3 block(block_sz, 1, 1);
    const float inv_clamp = clamp_limit > 0.0f ? 1.0f / clamp_limit : 0.0f;
    k_nemochonk_relu2_q8_1<<<grid, block, 0, stream>>>(
        up_f32, plan_up, (block_q8_1 *) q8_mid, n_ff, padded_ff, clamp_limit, inv_clamp);
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 3.1/3.3: GPU transposer from row-major MXFP4 [I_cols, L_rows] -> column-major striped MXFP4.
// Bit-identical to ggml_repack_mxfp4_row_to_col() in ggml-moe-mxfp4-col.h.
static __global__ void __launch_bounds__(64)
k_nemochonk_repack_mxfp4_row_to_col(
        const uint8_t * __restrict__ src,
        uint8_t * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows) {
    const int64_t n_stripes = L_rows >> 7;
    const int64_t nb        = I_cols >> 5;
    const size_t  row_bytes = (size_t) nb * 17u;
    const int64_t p         = (int64_t) blockIdx.x;
    const int64_t cb        = (int64_t) blockIdx.y;
    const int     j         = (int) threadIdx.x; // 0..63
    const int64_t r0        = p * 128;

    uint8_t * nib_stripe = dst + (size_t) p * (size_t) I_cols * 64u;
    uint8_t * sc_blk     = dst + (size_t) n_stripes * (size_t) I_cols * 64u
                               + ((size_t) p * (size_t) nb + (size_t) cb) * 128u;

    if (j < 32) {
        sc_blk[j * 4 + 0] = src[(size_t) (r0 + 2 * j + 0)      * row_bytes + (size_t) cb * 17u];
        sc_blk[j * 4 + 1] = src[(size_t) (r0 + 2 * j + 1)      * row_bytes + (size_t) cb * 17u];
        sc_blk[j * 4 + 2] = src[(size_t) (r0 + 64 + 2 * j + 0) * row_bytes + (size_t) cb * 17u];
        sc_blk[j * 4 + 3] = src[(size_t) (r0 + 64 + 2 * j + 1) * row_bytes + (size_t) cb * 17u];
    }

    __shared__ uint8_t s_lo[16][68];
    __shared__ uint8_t s_hi[16][68];

    const uint8_t * q_lo = src + (size_t) (r0 + j)      * row_bytes + (size_t) cb * 17u + 1u;
    const uint8_t * q_hi = src + (size_t) (r0 + j + 64) * row_bytes + (size_t) cb * 17u + 1u;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        const uint8_t a = q_lo[c];
        const uint8_t b = q_hi[c];
        s_lo[c][j] = (uint8_t) ((a & 0x0Fu) | ((b & 0x0Fu) << 4));
        s_hi[c][j] = (uint8_t) ((a >> 4)    | (b & 0xF0u));
    }
    __syncthreads();

    // 64 threads x 32 bytes = 2048 bytes = 32 columns x 64 bytes
    const int half_sel = j >> 5;       // 0 = cols 0..15, 1 = cols 16..31
    const int c_in     = (j >> 1) & 15;
    const int h_half   = j & 1;        // 0 = bytes 0..31, 1 = bytes 32..63
    const uint8_t * sp = (half_sel == 0 ? s_lo[c_in] : s_hi[c_in]) + h_half * 32;
    uint32_t * dp      = reinterpret_cast<uint32_t *>(
            nib_stripe + (size_t) (cb * 32 + half_sel * 16 + c_in) * 64u + (size_t) h_half * 32u);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t v = (uint32_t) sp[4 * w + 0]
                         | ((uint32_t) sp[4 * w + 1] << 8)
                         | ((uint32_t) sp[4 * w + 2] << 16)
                         | ((uint32_t) sp[4 * w + 3] << 24);
        dp[w] = v;
    }
}

void ggml_cuda_nemochonk_repack_mxfp4_row_to_col(
        const void * d_src_row_major,
        void * d_dst_col_major,
        int64_t I_cols,
        int64_t L_rows,
        cudaStream_t stream) {
    GGML_ASSERT(ggml_mxfp4_col_shape_ok(I_cols, L_rows));
    const dim3 grid((unsigned) (L_rows >> 7), (unsigned) (I_cols >> 5), 1);
    const dim3 block(64, 1, 1);
    k_nemochonk_repack_mxfp4_row_to_col<<<grid, block, 0, stream>>>(
            (const uint8_t *) d_src_row_major, (uint8_t *) d_dst_col_major, I_cols, L_rows);
    CUDA_CHECK(cudaGetLastError());
}

// WP 3.3 (GGML_MOE_SPARSE_W2=1): GPU Decode Sparse-Column W2 Kernel (Column-Major Striped MXFP4)
// Grid: (P = L/128, rows, 1), Block: 128 threads (4 Wave32 waves).
// Phase A: wave-parallel clamped-ReLU^2 + Wave32 ballot exact-zero compaction into LDS (0 cross-wave barrier).
// Phase B: burst-fetched (B=8) sparse column GEMV with 4-op v_perm FP4->FP16 decode + E8M0 scale grouped by c_blk.
// Phase C: 4-wave LDS reduction with ggml_lds_barrier().
// ---------------------------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float nc_e8m0_to_f32(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t) e << 23);
    return __uint_as_float(bits);
}

// Fast 4-nibble MXFP4 -> 2x half2 (2x-scaled |E2M1| with exact sign) in 3 RDNA3 perm instructions.
// Byte 0 of nb2 holds (lo0 = low nibble, hi0 = high nibble); byte 1 holds (lo1 = low nibble, hi1 = high nibble).
static __device__ __forceinline__ void nc_decode_mxfp4_quad_2x(
        uint32_t nb2, float & w_lo0, float & w_lo1, float & w_hi0, float & w_hi1) {
#if defined(GGML_USE_HIP)
    // Pack the 4 nibbles into 4 bytes: byte0=lo0, byte1=lo1, byte2=hi0, byte3=hi1.
    const uint32_t b4 = (nb2 & 0x000Fu) | ((nb2 & 0x0F00u) >> 0) | ((nb2 & 0x00F0u) << 12) | ((nb2 & 0xF000u) << 12);
    // 2 * |E2M1| = {0, 1, 2, 3, 4, 6, 8, 12} -> FP16 high bytes (low bytes are all 0x00).
    constexpr uint32_t LUT_LO = 0x42403C00u;
    constexpr uint32_t LUT_HI = 0x4A484644u;
    const uint32_t hi_bytes = __builtin_amdgcn_perm(LUT_HI, LUT_LO, b4 & 0x07070707u) | ((b4 << 4) & 0x80808080u);
    const half2 h_lo = __builtin_bit_cast(half2, __builtin_amdgcn_perm(0u, hi_bytes, 0x010C000Cu));
    const half2 h_hi = __builtin_bit_cast(half2, __builtin_amdgcn_perm(0u, hi_bytes, 0x030C020Cu));
    const float2 f_lo = __half22float2(h_lo);
    const float2 f_hi = __half22float2(h_hi);
    w_lo0 = f_lo.x;
    w_lo1 = f_lo.y;
    w_hi0 = f_hi.x;
    w_hi1 = f_hi.y;
#else
    static constexpr float lut2x[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
       -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
    };
    w_lo0 = lut2x[nb2 & 0x0Fu];
    w_lo1 = lut2x[(nb2 >> 8) & 0x0Fu];
    w_hi0 = lut2x[(nb2 >> 4) & 0x0Fu];
    w_hi1 = lut2x[(nb2 >> 12) & 0x0Fu];
#endif
}

static __device__ __forceinline__ float2 nc_decode_mxfp4_pair_2x(uint32_t c0, uint32_t c1) {
#if defined(GGML_USE_HIP)
    // 2 * |E2M1| = {0, 1, 2, 3, 4, 6, 8, 12} -> FP16 high bytes, low bytes are all 0x00 (LUT_LO byte 0).
    constexpr uint32_t LUT_LO = 0x42403C00u;
    constexpr uint32_t LUT_HI = 0x4A484644u;
    const uint32_t m0 = c0 & 7u;
    const uint32_t m1 = c1 & 7u;
    const uint32_t sel = (m1 << 24) | (m0 << 8);
    const uint32_t raw = __builtin_amdgcn_perm(LUT_HI, LUT_LO, sel) | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
    const half2 h = __builtin_bit_cast(half2, raw);
    return __half22float2(h);
#else
    static constexpr float lut2x[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
       -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
    };
    return make_float2(lut2x[c0], lut2x[c1]);
#endif
}

static __device__ __forceinline__ float nc_fast_tanh_pos(float z) {
    // For z > 0: tanh(z) = 1 - 2 / (exp(2z) + 1). Exact to < 1e-6; clamp at 10.0f so exp(20) never overflows.
    if (z >= 10.0f) {
        return 1.0f;
    }
    const float e2z = __expf(2.0f * z);
    return 1.0f - __fdividef(2.0f, e2z + 1.0f);
}

static __device__ __forceinline__ float nc_readlane_f32(float val, int src_lane) {
#if defined(GGML_USE_HIP)
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(uint32_t, val), src_lane));
#else
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
#endif
}

static __device__ __forceinline__ uint32_t nc_readlane_u32(uint32_t val, int src_lane) {
#if defined(GGML_USE_HIP)
    return __builtin_amdgcn_readlane(val, src_lane);
#else
    return __shfl_sync(0xFFFFFFFFu, val, src_lane);
#endif
}

// Compact 6.75 KiB shared LDS struct (fits 8 CTAs/CU on RDNA3/4) reused across NC=1..4 via chunked flushes.
struct nc_sparse_w2_lds {
    static constexpr int CAP1 = 256;
    static constexpr int CAP2 = 112;
    static constexpr int CAP3 = 64;
    static constexpr int CAP4 = 48;
    union {
        struct {
            float    val[4][CAP1 + 32]; // 4,608 B
            uint16_t col[4][CAP1 + 32]; // 2,304 B
        } n1;
        struct {
            float    val[4][2][CAP2 + 32]; // 4,608 B
            uint16_t col[4][CAP2 + 32];    // 1,152 B
        } n2;
        struct {
            float    val[4][3][CAP3 + 32]; // 4,608 B
            uint16_t col[4][CAP3 + 32];    //   768 B
        } n3;
        struct {
            float    val[4][4][CAP4 + 32]; // 5,120 B
            uint16_t col[4][CAP4 + 32];    //   640 B
        } n4;
        float red[4][128];                 // 2,048 B
    } u;
};

static __device__ __forceinline__ void nc_accum_col_mxfp4(
        uint32_t nb2, float v,
        float & blk_lo0, float & blk_lo1, float & blk_hi0, float & blk_hi1) {
    const float2 w_lo = nc_decode_mxfp4_pair_2x(nb2 & 0x0Fu, (nb2 >> 8) & 0x0Fu);
    const float2 w_hi = nc_decode_mxfp4_pair_2x((nb2 >> 4) & 0x0Fu, (nb2 >> 12) & 0x0Fu);
    blk_lo0 = fmaf(w_lo.x, v, blk_lo0);
    blk_lo1 = fmaf(w_lo.y, v, blk_lo1);
    blk_hi0 = fmaf(w_hi.x, v, blk_hi0);
    blk_hi1 = fmaf(w_hi.y, v, blk_hi1);
}

static __device__ __forceinline__ int nc_mbcnt_lo(uint32_t mask, int lane) {
#if defined(GGML_USE_HIP)
    (void) lane;
    return (int) __builtin_amdgcn_mbcnt_lo(mask, 0u);
#else
    return __popc(mask & ((1u << lane) - 1u));
#endif
}

static __device__ __forceinline__ void nc_sparse_w2_col_mxfp4_single_addr(
        const int p,
        const int row,
        const uint64_t w_addr,
        const float * __restrict__ up_f32,
        float * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows,
        const float clamp_limit,
        const float inv_clamp,
        nc_sparse_w2_lds & lds) {
    if (w_addr == 0ULL) {
        return;
    }

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int64_t n_stripes = L_rows >> 7;
    const int     nb_total  = (int) (I_cols >> 5);
    const uint8_t * base    = (const uint8_t *) (uintptr_t) w_addr;
    const uint8_t * nib_stripe   = base + (size_t) p * (size_t) I_cols * 64u;
    const uint8_t * scale_stripe = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                        + (size_t) p * (size_t) nb_total * 128u;
    const float * up_row = up_f32 + (int64_t) row * I_cols;

    const uint8_t * nib_lane = nib_stripe   + (size_t) lane * 2u;
    const uint8_t * sc_lane  = scale_stripe + (size_t) lane * 4u;

    const int cb_per_wave = (nb_total + 3) >> 2;
    const int cb_beg      = wave * cb_per_wave;
    const int cb_end      = (cb_beg + cb_per_wave < nb_total) ? (cb_beg + cb_per_wave) : nb_total;

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;

    constexpr int BURST = 32;
    int n_act = 0;
    uint16_t last_c = (uint16_t) (cb_beg << 5);

    auto flush_act = [&]() {
        if (n_act <= 0) {
            return;
        }
        // Pad with zero activation and last_c so full 32-column bursts need no inner branches.
        lds.u.n1.val[wave][n_act + lane] = 0.0f;
        lds.u.n1.col[wave][n_act + lane] = last_c;

#pragma unroll 1
        for (int i = 0; i < n_act; i += BURST) {
            const uint32_t cv = (uint32_t) lds.u.n1.col[wave][i + lane];
            const float    xv = lds.u.n1.val[wave][i + lane];
            uint32_t nb[BURST];
            uint32_t sc[BURST];
#pragma unroll
            for (int j = 0; j < BURST; ++j) {
                const uint32_t c = nc_readlane_u32(cv, j);
                nb[j] = (uint32_t) *(const uint16_t *) (nib_lane + (size_t) c * 64u);
                sc[j] = *(const uint32_t *) (sc_lane + (size_t) (c >> 5) * 128u);
            }
#if defined(GGML_USE_HIP)
            // Keep all 32 column+scale loads in flight before the first waitcnt/FMA.
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int j = 0; j < BURST; ++j) {
                const float v = nc_readlane_f32(xv, j);
                float w_lo0, w_lo1, w_hi0, w_hi1;
                nc_decode_mxfp4_quad_2x(nb[j], w_lo0, w_lo1, w_hi0, w_hi1);
                const uint32_t sc4 = sc[j];
                acc_lo0 = fmaf(w_lo0, v * nc_e8m0_to_f32((uint8_t) (sc4 & 0xFFu)),         acc_lo0);
                acc_lo1 = fmaf(w_lo1, v * nc_e8m0_to_f32((uint8_t) ((sc4 >> 8) & 0xFFu)),  acc_lo1);
                acc_hi0 = fmaf(w_hi0, v * nc_e8m0_to_f32((uint8_t) ((sc4 >> 16) & 0xFFu)), acc_hi0);
                acc_hi1 = fmaf(w_hi1, v * nc_e8m0_to_f32((uint8_t) ((sc4 >> 24) & 0xFFu)), acc_hi1);
            }
        }
        n_act = 0;
    };

    // Load up_row in 4-block bursts (128 floats/wave) to hide GDDR6 latency on activations.
#pragma unroll 1
    for (int cb = cb_beg; cb < cb_end; cb += 4) {
        float raw4[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            raw4[s] = (cb + s < cb_end) ? up_row[((cb + s) << 5) + lane] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (cb + s >= cb_end) {
                break;
            }
            const float raw = raw4[s];
            float y_half = 0.0f;
            if (raw > 0.0f) {
                const float t = clamp_limit > 0.0f ? clamp_limit * nc_fast_tanh_pos(raw * inv_clamp) : raw;
                y_half = 0.5f * t * t;
            }
            const bool nz = (y_half > 0.0f);
#if defined(GGML_USE_HIP)
            const uint32_t mask = (uint32_t) __ballot(nz);
#else
            const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
#endif
            if (mask != 0u) {
                const int cnt = __popc(mask);
                if (n_act + cnt > nc_sparse_w2_lds::CAP1) {
                    flush_act();
                }
                const int c_idx = ((cb + s) << 5) + lane;
                const int at = n_act + nc_mbcnt_lo(mask, lane);
                if (nz) {
                    lds.u.n1.val[wave][at] = y_half;
                    lds.u.n1.col[wave][at] = (uint16_t) c_idx;
                }
                n_act += cnt;
                last_c = (uint16_t) (((cb + s) << 5) + (31 - __clz(mask)));
            }
        }
    }
    flush_act();

    ggml_lds_barrier();
    lds.u.red[wave][2 * lane + 0]      = acc_lo0;
    lds.u.red[wave][2 * lane + 1]      = acc_lo1;
    lds.u.red[wave][64 + 2 * lane + 0] = acc_hi0;
    lds.u.red[wave][64 + 2 * lane + 1] = acc_hi1;
    ggml_lds_barrier();

    const float total = lds.u.red[0][tid] + lds.u.red[1][tid] + lds.u.red[2][tid] + lds.u.red[3][tid];
    dst[(int64_t) row * L_rows + (int64_t) p * 128 + tid] = total;
}

static __device__ __forceinline__ void nc_sparse_w2_col_mxfp4_device(
        const int p,
        const int row,
        const float * __restrict__ up_f32,
        const uint64_t * __restrict__ plan_down,
        float * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows,
        const float clamp_limit,
        const float inv_clamp,
        nc_sparse_w2_lds & lds) {
    const uint64_t w_addr = plan_down ? plan_down[row] : 0ULL;
    nc_sparse_w2_col_mxfp4_single_addr(p, row, w_addr, up_f32, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
}

// Grouped sparse-column MXFP4 W2 for NC in {2, 3, 4} rows sharing the exact same expert weight `w_addr`.
// Wave-compacted across cb blocks with 16-wide (NC=2) / 8-wide (NC=3,4) parallel nibble bursts and
// overlapped per-cb E8M0 scale loads (zero serial per-cb remainder stalls, 6.75 KiB LDS -> 4+ CTAs/CU).
template <int NC>
static __device__ __forceinline__ void nc_sparse_w2_col_mxfp4_grouped_n(
        const int p,
        const int32_t * __restrict__ chunk_rows,
        const uint64_t w_addr,
        const float * __restrict__ up_f32,
        float * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows,
        const float clamp_limit,
        const float inv_clamp,
        nc_sparse_w2_lds & lds) {
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int64_t n_stripes = L_rows >> 7;
    const int     nb_total  = (int) (I_cols >> 5);
    const uint8_t * base    = (const uint8_t *) (uintptr_t) w_addr;
    const uint8_t * nib_stripe   = base + (size_t) p * (size_t) I_cols * 64u;
    const uint8_t * scale_stripe = base + (size_t) n_stripes * (size_t) I_cols * 64u
                                        + (size_t) p * (size_t) nb_total * 128u;
    const uint8_t * nib_lane = nib_stripe   + (size_t) lane * 2u;
    const uint8_t * sc_lane  = scale_stripe + (size_t) lane * 4u;

    int rows_k[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        rows_k[k] = chunk_rows[k];
    }

    float acc_lo0[NC], acc_lo1[NC], acc_hi0[NC], acc_hi1[NC];
    float blk_lo0[NC], blk_lo1[NC], blk_hi0[NC], blk_hi1[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        acc_lo0[k] = 0.0f; acc_lo1[k] = 0.0f; acc_hi0[k] = 0.0f; acc_hi1[k] = 0.0f;
        blk_lo0[k] = 0.0f; blk_lo1[k] = 0.0f; blk_hi0[k] = 0.0f; blk_hi1[k] = 0.0f;
    }

    const int cb_per_wave = (nb_total + 3) >> 2;
    const int cb_beg      = wave * cb_per_wave;
    const int cb_end      = (cb_beg + cb_per_wave < nb_total) ? (cb_beg + cb_per_wave) : nb_total;

    constexpr int CAP   = (NC == 2) ? nc_sparse_w2_lds::CAP2 : ((NC == 3) ? nc_sparse_w2_lds::CAP3 : nc_sparse_w2_lds::CAP4);
    constexpr int BURST = (NC == 2) ? 16 : 8;

    auto col_ptr = [&]() -> uint16_t * {
        if constexpr (NC == 2) return lds.u.n2.col[wave];
        else if constexpr (NC == 3) return lds.u.n3.col[wave];
        else return lds.u.n4.col[wave];
    };
    auto val_ptr = [&](int k) -> float * {
        if constexpr (NC == 2) return lds.u.n2.val[wave][k];
        else if constexpr (NC == 3) return lds.u.n3.val[wave][k];
        else return lds.u.n4.val[wave][k];
    };

    uint32_t prev_cb = 0xFFFFFFFFu;
    uint32_t sc_cur  = 0u;
    int n_act = 0;
    uint16_t last_c = (uint16_t) (cb_beg << 5);

    auto flush_blk_scales = [&](uint32_t sc4) {
        const float s0 = nc_e8m0_to_f32((uint8_t) (sc4 & 0xFFu));
        const float s1 = nc_e8m0_to_f32((uint8_t) ((sc4 >> 8) & 0xFFu));
        const float s2 = nc_e8m0_to_f32((uint8_t) ((sc4 >> 16) & 0xFFu));
        const float s3 = nc_e8m0_to_f32((uint8_t) ((sc4 >> 24) & 0xFFu));
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            acc_lo0[k] = fmaf(blk_lo0[k], s0, acc_lo0[k]);
            acc_lo1[k] = fmaf(blk_lo1[k], s1, acc_lo1[k]);
            acc_hi0[k] = fmaf(blk_hi0[k], s2, acc_hi0[k]);
            acc_hi1[k] = fmaf(blk_hi1[k], s3, acc_hi1[k]);
            blk_lo0[k] = blk_lo1[k] = blk_hi0[k] = blk_hi1[k] = 0.0f;
        }
    };

    auto flush_act = [&]() {
        if (n_act <= 0) {
            return;
        }
        uint16_t * c_lds = col_ptr();
        c_lds[n_act + lane] = last_c;
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            val_ptr(k)[n_act + lane] = 0.0f;
        }

#pragma unroll 1
        for (int i = 0; i < n_act; i += BURST) {
            const uint32_t cv = (lane < BURST) ? (uint32_t) c_lds[i + lane] : (uint32_t) last_c;
            float xv[NC];
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                xv[k] = (lane < BURST) ? val_ptr(k)[i + lane] : 0.0f;
            }
            uint32_t nb[BURST];
            uint32_t c_arr[BURST];
#pragma unroll
            for (int j = 0; j < BURST; ++j) {
                const uint32_t c = nc_readlane_u32(cv, j);
                c_arr[j] = c;
                nb[j] = (uint32_t) *(const uint16_t *) (nib_lane + (size_t) c * 64u);
            }
#if defined(GGML_USE_HIP)
            // Keep all BURST column loads in flight before the first waitcnt/FMA.
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int j = 0; j < BURST; ++j) {
                const uint32_t cb_cur = c_arr[j] >> 5;
                if (cb_cur != prev_cb) {
                    const uint32_t sc_next = *(const uint32_t *) (sc_lane + (size_t) cb_cur * 128u);
                    if (prev_cb != 0xFFFFFFFFu) {
                        flush_blk_scales(sc_cur);
                    }
                    prev_cb = cb_cur;
                    sc_cur  = sc_next;
                }
                const uint32_t nb2 = nb[j];
                const float2 w_lo  = nc_decode_mxfp4_pair_2x(nb2 & 0x0Fu, (nb2 >> 8) & 0x0Fu);
                const float2 w_hi  = nc_decode_mxfp4_pair_2x((nb2 >> 4) & 0x0Fu, (nb2 >> 12) & 0x0Fu);
#pragma unroll
                for (int k = 0; k < NC; ++k) {
                    const float v = nc_readlane_f32(xv[k], j);
                    blk_lo0[k] = fmaf(w_lo.x, v, blk_lo0[k]);
                    blk_lo1[k] = fmaf(w_lo.y, v, blk_lo1[k]);
                    blk_hi0[k] = fmaf(w_hi.x, v, blk_hi0[k]);
                    blk_hi1[k] = fmaf(w_hi.y, v, blk_hi1[k]);
                }
            }
        }
        n_act = 0;
    };

#pragma unroll 1
    for (int cb = cb_beg; cb < cb_end; ++cb) {
        const int c_base = cb << 5;
        float yh[NC];
        bool any_nz = false;
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            const float raw = up_f32[(int64_t) rows_k[k] * I_cols + c_base + lane];
            float y_half = 0.0f;
            if (raw > 0.0f) {
                const float t = clamp_limit > 0.0f ? clamp_limit * nc_fast_tanh_pos(raw * inv_clamp) : raw;
                y_half = 0.5f * t * t;
                any_nz = true;
            }
            yh[k] = y_half;
        }
#if defined(GGML_USE_HIP)
        const uint32_t mask = (uint32_t) __ballot(any_nz);
#else
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, any_nz);
#endif
        if (mask != 0u) {
            const int cnt = __popc(mask);
            if (n_act + cnt > CAP) {
                flush_act();
            }
            const int at = n_act + nc_mbcnt_lo(mask, lane);
            if (any_nz) {
                col_ptr()[at] = (uint16_t) (c_base + lane);
#pragma unroll
                for (int k = 0; k < NC; ++k) {
                    val_ptr(k)[at] = yh[k];
                }
            }
            n_act += cnt;
            last_c = (uint16_t) (c_base + (31 - __clz(mask)));
        }
    }
    flush_act();

    if (prev_cb != 0xFFFFFFFFu) {
        flush_blk_scales(sc_cur);
    }

    ggml_lds_barrier();
#pragma unroll
    for (int k = 0; k < NC; ++k) {
        lds.u.red[wave][2 * lane + 0]      = acc_lo0[k];
        lds.u.red[wave][2 * lane + 1]      = acc_lo1[k];
        lds.u.red[wave][64 + 2 * lane + 0] = acc_hi0[k];
        lds.u.red[wave][64 + 2 * lane + 1] = acc_hi1[k];
        ggml_lds_barrier();
        const float total = lds.u.red[0][tid] + lds.u.red[1][tid] + lds.u.red[2][tid] + lds.u.red[3][tid];
        dst[(int64_t) rows_k[k] * L_rows + (int64_t) p * 128 + tid] = total;
        if (k + 1 < NC) {
            ggml_lds_barrier();
        }
    }
}

static __global__ void __launch_bounds__(128)
k_nemochonk_sparse_w2_col_mxfp4(
        const float * __restrict__ up_f32,
        const uint64_t * __restrict__ plan_down,
        float * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows,
        const float clamp_limit,
        const float inv_clamp) {
    __shared__ nc_sparse_w2_lds lds;
    nc_sparse_w2_col_mxfp4_device(
            (int) blockIdx.x, (int) blockIdx.y,
            up_f32, plan_down, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
}

static __global__ void __launch_bounds__(128)
k_nemochonk_sparse_w2_col_mxfp4_grouped(
        const float * __restrict__ up_f32,
        const uint64_t * __restrict__ plan_down,
        const int32_t * __restrict__ groups,
        float * __restrict__ dst,
        const int64_t I_cols,
        const int64_t L_rows,
        const float clamp_limit,
        const float inv_clamp) {
    __shared__ nc_sparse_w2_lds lds;
    const int p = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    if (c >= groups[0]) {
        return;
    }
    const int nc = groups[1 + c];
    const int32_t * chunk_rows = groups + 1 + MOE_GROUP_MAX_ROWS + MOE_GROUP_COLS * c;
    const uint64_t w_addr = (groups[MOE_GROUP_WORDS] == MOE_GROUP_ENT_MAGIC)
        ? ((const uint64_t *) (groups + MOE_GROUP_ENTRIES_OFF))[3 * c + 2]
        : plan_down[chunk_rows[0]];
    if (w_addr == 0ULL) {
        return;
    }
    if (nc == 1) {
        nc_sparse_w2_col_mxfp4_single_addr(p, chunk_rows[0], w_addr, up_f32, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
    } else if (nc == 2) {
        nc_sparse_w2_col_mxfp4_grouped_n<2>(p, chunk_rows, w_addr, up_f32, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
    } else if (nc == 3) {
        nc_sparse_w2_col_mxfp4_grouped_n<3>(p, chunk_rows, w_addr, up_f32, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
    } else if (nc == 4) {
        nc_sparse_w2_col_mxfp4_grouped_n<4>(p, chunk_rows, w_addr, up_f32, dst, I_cols, L_rows, clamp_limit, inv_clamp, lds);
    }
}

void ggml_cuda_nemochonk_sparse_w2_col_mxfp4(
        const float * up_f32,
        const uint64_t * plan_down,
        float * dst,
        int64_t n_ff,
        int64_t n_embd,
        int rows,
        float clamp_limit,
        cudaStream_t stream,
        const int32_t * groups) {
    if (rows <= 0 || !ggml_mxfp4_col_shape_ok(n_ff, n_embd)) {
        return;
    }
    const unsigned n_stripes = (unsigned) (n_embd >> 7);
    const dim3 grid(n_stripes, (unsigned) rows, 1);
    const dim3 block(128, 1, 1);
    const float inv_clamp = clamp_limit > 0.0f ? 1.0f / clamp_limit : 0.0f;
    if (groups != nullptr) {
        k_nemochonk_sparse_w2_col_mxfp4_grouped<<<grid, block, 0, stream>>>(
            up_f32, plan_down, groups, dst, n_ff, n_embd, clamp_limit, inv_clamp);
    } else {
        k_nemochonk_sparse_w2_col_mxfp4<<<grid, block, 0, stream>>>(
            up_f32, plan_down, dst, n_ff, n_embd, clamp_limit, inv_clamp);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 4: Fused RDNA3/4 FP16 WMMA streaming prefill for host-backed ungated MoE (NemoChonk)
// Extended with WP 4.1 (multi-slot ring + promotion), WP 4.2 (hybrid CPU+PCIe split), WP 4.3 (hoist), WP 4.4 (borrow).
// ---------------------------------------------------------------------------------------------------------------------

bool ggml_cuda_nemochonk_prefill_f16_enabled() {
    static const bool on = (!getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16") || atoi(getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16")) != 0) &&
                           (!getenv("GGML_CUDA_MOE_UNGATED_F16") || atoi(getenv("GGML_CUDA_MOE_UNGATED_F16")) != 0);
    return on;
}

bool ggml_cuda_nemochonk_prefill_ring_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_NEMOCHONK_PREFILL_RING", false);
    return on;
}

bool ggml_cuda_nemochonk_prefill_nvme_overlap_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_NEMOCHONK_PREFILL_NVME_OVERLAP", true);
    return on;
}

static inline bool nc_prefill_cpu_split_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_MOE_PREFILL_CPU_SPLIT", false);
    return on;
}

static inline int64_t nc_prefill_cpu_max_tasks() {
    static const int64_t v = []() -> int64_t {
        const char * e = getenv("GGML_CUDA_MOE_PREFILL_CPU_MAX_TASKS");
        return (e && *e) ? std::max<int64_t>(0, atoll(e)) : 2048;
    }();
    return v;
}

static inline double nc_prefill_pcie_us_override() {
    static const double v = []() -> double {
        const char * e = getenv("GGML_CUDA_MOE_PREFILL_PCIE_US");
        return (e && *e) ? std::max(0.0, atof(e)) : 0.0;
    }();
    return v;
}

static inline bool nc_prefill_hoist_enabled() {
    static const bool on = getenv("LLAMA_NEMOCHONK_PREFILL_HOIST") && atoi(getenv("LLAMA_NEMOCHONK_PREFILL_HOIST")) != 0;
    return on;
}

static inline bool nc_prefill_scratch_borrow_enabled() {
    static const bool on = getenv("GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW") && atoi(getenv("GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW")) != 0;
    return on;
}

int ggml_cuda_nemochonk_prefill_chunk_experts() {
    static const int chunk = [] {
        const char * e = getenv("GGML_CUDA_NEMOCHONK_PREFILL_CHUNK");
        const int v = e ? atoi(e) : (ggml_cuda_nemochonk_prefill_ring_enabled() ? 12 : 16);
        return std::min(std::max(v, 4), 64);
    }();
    return chunk;
}

static inline int ggml_cuda_nemochonk_ring_total_slots() {
    static const int slots = [] {
        const char * e = getenv("GGML_CUDA_NEMOCHONK_RING_SLOTS");
        const int v = e ? atoi(e) : 144; // 12 parts x 12 experts (preloaded during decode, borrowed on prefill)
        return std::min(std::max(v, 24), 256);
    }();
    return slots;
}

size_t ggml_cuda_nemochonk_prefill_zone_bytes(int cc, const ggml_tensor * up_w, const ggml_tensor * down_w) {
    if (!ggml_cuda_nemochonk_prefill_f16_enabled() || !ggml_cuda_moe_ungated_f16_types_ok(cc, up_w, down_w)) {
        return 0;
    }
    const size_t up_stride = GGML_PAD((size_t) up_w->nb[2], 256);
    const size_t dn_stride = GGML_PAD((size_t) down_w->nb[2], 256);
    // Two zones hold the full prefill staging ring; during decode those slots hold preloaded hot experts.
    // Cap ring slots for smaller expert-count models (e.g. 128-expert Cascade-3) so staging never exceeds
    // a fraction of a layer's experts.
    const int n_exp = (int) up_w->ne[2];
    const int ring_slots_cap = n_exp <= 128 ? std::min(48, std::max(16, n_exp / 2)) : ggml_cuda_nemochonk_ring_total_slots();
    const size_t experts_per_zone = ggml_cuda_nemochonk_prefill_ring_enabled()
        ? (size_t) ((std::min(ggml_cuda_nemochonk_ring_total_slots(), ring_slots_cap) + 1) / 2)
        : (size_t) std::min(ggml_cuda_nemochonk_prefill_chunk_experts(), std::max(8, n_exp / 4));
    const size_t per_zone = experts_per_zone * (up_stride + dn_stride);
    return GGML_PAD(per_zone, 4096);
}

// WP 4.2: scatter CPU-computed cold expert output rows [n_cpu_rows, E] into down_d[dst_idx[j] * down_stride]
static __global__ void k_moe_prefill_scatter(
        const float * __restrict__ cpu_out,
        const int32_t * __restrict__ dst_idx,
        float * __restrict__ down_d,
        const int64_t E,
        const int64_t down_stride,
        const int n_cpu_rows) {
    const int j = (int) blockIdx.x;
    if (j >= n_cpu_rows) {
        return;
    }
    const int32_t slot = dst_idx[j];
    const float * src = cpu_out + (int64_t) j * E;
    float *       dst = down_d  + (int64_t) slot * down_stride;
    for (int64_t c = threadIdx.x; c < E; c += blockDim.x) {
        dst[c] = src[c];
    }
}

namespace {

static constexpr int NC_MAX_RING_PARTS = 12;

struct nemochonk_prefill_dev {
    std::mutex   mu;
    bool         init             = false;
    cudaStream_t fb_copy_stream   = nullptr;
    cudaStream_t last_copy_stream = nullptr;
    cudaEvent_t  part_ready[NC_MAX_RING_PARTS] = {};
    cudaEvent_t  part_free[NC_MAX_RING_PARTS]  = {};
    bool         part_used[NC_MAX_RING_PARTS]  = {};
    cudaEvent_t  fb_ready[2]      = { nullptr, nullptr };
    cudaEvent_t  fb_free[2]       = { nullptr, nullptr };
    cudaEvent_t  last_compute     = nullptr;
    cudaEvent_t  nc_copy_done     = nullptr;
    bool         compute_used     = false;
    bool         copy_used        = false;
    std::atomic<bool> copy_ev_armed{false};
    void *       last_stage_base  = nullptr;

    // Persistent pinned host staging for routing ids (never freed during inference to avoid ROCm hipHostFree syncs)
    int32_t *    h_ids_pinned     = nullptr;
    int64_t      h_ids_cap        = 0;

    // WP 4.3 (LLAMA_NEMOCHONK_PREFILL_HOIST=1): dedicated SDMA D2H stream & pre-mixer events
    cudaStream_t hoist_d2h_stream = nullptr;
    cudaEvent_t  hoist_ready_ev   = nullptr;
    cudaEvent_t  hoist_ev         = nullptr;
    cudaEvent_t  x_d2h_ev         = nullptr;
    const void * hoist_ids_ptr    = nullptr;
    int64_t      hoist_slots      = 0;
    bool         hoist_armed      = false;
    const void * hoist_x_ptr      = nullptr;
    int64_t      hoist_x_floats   = 0;
    bool         hoist_x_armed    = false;

    // WP 4.2 (GGML_CUDA_MOE_PREFILL_CPU_SPLIT=1): PCIe calibration, self-tuning CPU EMA, pinned host staging,
    // and persistent background CPU worker so CPU cold experts overlap concurrently with GPU ring streaming.
    struct cpu_split_worker {
        std::mutex              mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<void()>   fn;
        bool                    has_work = false;
        bool                    done     = true;
        int                     device   = 0;
        std::thread             th;

        explicit cpu_split_worker(int dev) : device(dev) {
            th = std::thread([this]() {
                ggml_cuda_set_device(device);
                for (;;) {
                    std::function<void()> job;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [this]() { return has_work; });
                        job = std::move(fn);
                        has_work = false;
                    }
                    if (job) {
                        job();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        done = true;
                    }
                    cv_done.notify_one();
                }
            });
            th.detach();
        }

        void submit(std::function<void()> job) {
            {
                std::lock_guard<std::mutex> lk(mu);
                fn       = std::move(job);
                has_work = true;
                done     = false;
            }
            cv_work.notify_one();
        }

        void wait() {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [this]() { return done; });
        }
    };
    cpu_split_worker * cpu_worker = nullptr;

    bool         pcie_calibrated  = false;
    double       t_pcie_us        = 130.0;
#if defined(__AVX512F__)
    double       ema_cpu_read_us  = 40.0;
    double       ema_cpu_tok_us   = 2.2;
#else
    // Conservative AVX2 / older-DDR4 initial prior (adapts live via EMA so cpu_tail_wait stays ~0)
    double       ema_cpu_read_us  = 160.0;
    double       ema_cpu_tok_us   = 6.0;
#endif
    float *      h_cpu_x_pinned   = nullptr;
    size_t       h_cpu_x_cap      = 0;
    float *      h_cpu_out_pinned = nullptr;
    size_t       h_cpu_out_cap    = 0;
    int32_t *    h_cpu_idx_pinned = nullptr;
    size_t       h_cpu_idx_cap    = 0;

    // Diagnostics / telemetry
    uint64_t     layers_run       = 0;
    uint64_t     exp_resident     = 0;
    uint64_t     exp_copied       = 0;
    uint64_t     dma_calls        = 0;
    uint64_t     dma_bytes        = 0;

    // WP 0.2 (GGML_CUDA_MOE_PERF_STATS=1): fine-grained prefill microsecond breakdown
    uint64_t     perf_wait_routing_us  = 0;
    uint64_t     perf_host_plan_us     = 0;
    uint64_t     perf_gpu_launch_us    = 0;
    uint64_t     perf_cpu_compute_us   = 0;
    uint64_t     perf_cpu_tail_wait_us = 0;
    uint64_t     perf_final_sync_us    = 0;
    uint64_t     perf_cpu_experts      = 0;
};

static inline bool nc_perf_stats_enabled() {
    static const bool on = getenv("GGML_CUDA_MOE_PERF_STATS") && atoi(getenv("GGML_CUDA_MOE_PERF_STATS")) != 0;
    return on;
}

nemochonk_prefill_dev g_nc_dev[GGML_CUDA_MAX_DEVICES];

void nc_ensure_init(nemochonk_prefill_dev & st, int device) {
    if (st.init) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.init) {
        return;
    }
    ggml_cuda_set_device(device);
    for (int b = 0; b < NC_MAX_RING_PARTS; b++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.part_ready[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.part_free[b],  cudaEventDisableTiming));
        st.part_used[b] = false;
    }
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.fb_ready[b],  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.fb_free[b],   cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&st.last_compute,    cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&st.nc_copy_done,    cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&st.hoist_ready_ev,  cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&st.hoist_ev,        cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&st.x_d2h_ev,        cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st.hoist_d2h_stream, cudaStreamNonBlocking));
    constexpr int64_t init_cap = 524288; // 2 MiB: covers up to 32,768 tokens x 16 experts (ub=32768 pinned)
    void * p = nullptr;
    if (cudaHostAlloc(&p, (size_t) init_cap * sizeof(int32_t), cudaHostAllocPortable) == cudaSuccess) {
        st.h_ids_pinned = (int32_t *) p;
        st.h_ids_cap    = init_cap;
    } else {
        (void) cudaGetLastError();
    }
    st.init = true;
}

bool nc_ensure_cpu_split_bufs(nemochonk_prefill_dev & st, size_t need_x_floats, size_t need_out_floats, size_t need_idx) {
    if (need_x_floats > st.h_cpu_x_cap) {
        const size_t cap = std::max(need_x_floats, (size_t) 4096 * 768);
        void * p = nullptr;
        if (cudaHostAlloc(&p, cap * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (st.h_cpu_x_pinned) { (void) cudaFreeHost(st.h_cpu_x_pinned); }
        st.h_cpu_x_pinned = (float *) p;
        st.h_cpu_x_cap    = cap;
    }
    if (need_out_floats > st.h_cpu_out_cap) {
        const size_t cap = std::max(need_out_floats, (size_t) 2048 * 768);
        void * p = nullptr;
        if (cudaHostAlloc(&p, cap * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (st.h_cpu_out_pinned) { (void) cudaFreeHost(st.h_cpu_out_pinned); }
        st.h_cpu_out_pinned = (float *) p;
        st.h_cpu_out_cap    = cap;
    }
    if (need_idx > st.h_cpu_idx_cap) {
        const size_t cap = std::max(need_idx, (size_t) 4096);
        void * p = nullptr;
        if (cudaHostAlloc(&p, cap * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (st.h_cpu_idx_pinned) { (void) cudaFreeHost(st.h_cpu_idx_pinned); }
        st.h_cpu_idx_pinned = (int32_t *) p;
        st.h_cpu_idx_cap    = cap;
    }
    return true;
}

cudaStream_t nc_fallback_copy_stream(nemochonk_prefill_dev & st, int device) {
    if (!st.fb_copy_stream) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.fb_copy_stream) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&st.fb_copy_stream, cudaStreamNonBlocking));
        }
    }
    return st.fb_copy_stream;
}

void nc_h2d_copy(char * dst, const char * src, size_t nbytes, bool pinned, cudaStream_t stream) {
    if (nbytes == 0) {
        return;
    }
#if defined(GGML_USE_HIP)
    if (!pinned && ggml_cuda_host_copy_bounce(dst, 0, src, 0, nbytes, 1, stream)) {
        return;
    }
#else
    GGML_UNUSED(pinned);
#endif
    CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
}

} // namespace

void ggml_cuda_nemochonk_prefill_hoist_notify(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * ids,
        const ggml_tensor * latent_opt) {
    if (!nc_prefill_hoist_enabled() || !ids || !ids->data || ids->type != GGML_TYPE_I32 || ids->ne[1] <= 64) {
        return;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    const int64_t total_slots = n_used * n_tok;
    if (total_slots <= 0) {
        return;
    }
    nemochonk_prefill_dev & st = g_nc_dev[ctx.device];
    nc_ensure_init(st, ctx.device);
    if (!st.h_ids_pinned || total_slots > st.h_ids_cap) {
        return;
    }
    cudaStream_t compute_s = ctx.stream();
    cudaStream_t d2h_s     = st.hoist_d2h_stream ? st.hoist_d2h_stream : compute_s;
    if (d2h_s != compute_s) {
        CUDA_CHECK(cudaEventRecord(st.hoist_ready_ev, compute_s));
        (void) cudaStreamQuery(compute_s); // kick GPU queue immediately before mixer starts
        CUDA_CHECK(cudaStreamWaitEvent(d2h_s, st.hoist_ready_ev, 0));
    }
    if (ids->nb[1] == (size_t) n_used * sizeof(int32_t)) {
        CUDA_CHECK(cudaMemcpyAsync(st.h_ids_pinned, ids->data, (size_t) total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, d2h_s));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(st.h_ids_pinned, (size_t) n_used * sizeof(int32_t),
                ids->data, ids->nb[1], (size_t) n_used * sizeof(int32_t), (size_t) n_tok,
                cudaMemcpyDeviceToHost, d2h_s));
    }
    CUDA_CHECK(cudaEventRecord(st.hoist_ev, d2h_s));
    st.hoist_ids_ptr = ids->data;
    st.hoist_slots   = total_slots;
    st.hoist_armed   = true;

    // Also hoist latent_down activation D2H onto the dedicated SDMA stream while GDP/MQA runs!
    // Skip when PARTIAL_ARENA is active because CPU split is disabled there (avoids pinning/copying unused latent).
    st.hoist_x_armed = false;
    if (nc_prefill_cpu_split_enabled() && !ggml_cuda_moe_device_has_arena(ctx.device) &&
            latent_opt && latent_opt->data &&
            latent_opt->type == GGML_TYPE_F32 && ggml_is_contiguous(latent_opt)) {
        const int64_t x_floats = latent_opt->ne[0] * latent_opt->ne[1];
        if (x_floats > 0 && nc_ensure_cpu_split_bufs(st, (size_t) x_floats, 0, 0)) {
            CUDA_CHECK(cudaMemcpyAsync(st.h_cpu_x_pinned, latent_opt->data,
                                       (size_t) x_floats * sizeof(float), cudaMemcpyDeviceToHost, d2h_s));
            CUDA_CHECK(cudaEventRecord(st.x_d2h_ev, d2h_s));
            st.hoist_x_ptr    = latent_opt->data;
            st.hoist_x_floats = x_floats;
            st.hoist_x_armed  = true;
        }
    }
    (void) cudaStreamQuery(d2h_s);
}

void ggml_cuda_nemochonk_prefill_drain(int device, bool log_stats) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    nemochonk_prefill_dev & st = g_nc_dev[device];
    if (!st.init) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    ggml_cuda_set_device(device);
    if (st.copy_used && st.last_copy_stream) {
        CUDA_CHECK(cudaStreamSynchronize(st.last_copy_stream));
        st.copy_used = false;
    }
    st.copy_ev_armed.store(false, std::memory_order_release);
    if (st.compute_used && st.last_compute) {
        CUDA_CHECK(cudaEventSynchronize(st.last_compute));
        st.compute_used = false;
    }
    for (int b = 0; b < NC_MAX_RING_PARTS; b++) {
        st.part_used[b] = false;
    }
    st.last_stage_base = nullptr;
    st.hoist_armed     = false;
    st.hoist_ids_ptr   = nullptr;
    st.hoist_x_armed   = false;
    st.hoist_x_ptr     = nullptr;

    if ((log_stats || nc_perf_stats_enabled()) && st.layers_run > 0) {
        const uint64_t tot = st.exp_resident + st.exp_copied + st.perf_cpu_experts;
        if (log_stats) {
            fprintf(stderr, "[moe-cache] CUDA%d nemochonk-f16 prefill: %llu layers, %llu resident + %llu copied (%.1f%% in-place), "
                    "%llu DMA calls (%.1f MiB)\n",
                    device, (unsigned long long) st.layers_run, (unsigned long long) st.exp_resident,
                    (unsigned long long) st.exp_copied, tot ? 100.0 * (double) st.exp_resident / (double) tot : 100.0,
                    (unsigned long long) st.dma_calls, (double) st.dma_bytes / 1048576.0);
        }
        if (nc_perf_stats_enabled()) {
            fprintf(stderr,
                    "[moe-perf-stats] CUDA%d prefill (%llu layers): wait_routing_us=%llu host_plan_us=%llu "
                    "gpu_launch_us=%llu cpu_compute_us=%llu cpu_tail_wait_us=%llu final_sync_us=%llu dma_bytes=%llu "
                    "resident_experts=%llu gpu_streamed_experts=%llu cpu_computed_experts=%llu\n",
                    device, (unsigned long long) st.layers_run,
                    (unsigned long long) st.perf_wait_routing_us,
                    (unsigned long long) st.perf_host_plan_us,
                    (unsigned long long) st.perf_gpu_launch_us,
                    (unsigned long long) st.perf_cpu_compute_us,
                    (unsigned long long) st.perf_cpu_tail_wait_us,
                    (unsigned long long) st.perf_final_sync_us,
                    (unsigned long long) st.dma_bytes,
                    (unsigned long long) st.exp_resident,
                    (unsigned long long) st.exp_copied,
                    (unsigned long long) st.perf_cpu_experts);
            fflush(stderr);
        }
        st.layers_run   = 0;
        st.exp_resident = 0;
        st.exp_copied   = 0;
        st.dma_calls    = 0;
        st.dma_bytes    = 0;
        st.perf_wait_routing_us  = 0;
        st.perf_host_plan_us     = 0;
        st.perf_gpu_launch_us    = 0;
        st.perf_cpu_compute_us   = 0;
        st.perf_cpu_tail_wait_us = 0;
        st.perf_final_sync_us    = 0;
        st.perf_cpu_experts      = 0;
    }
}

void ggml_cuda_nemochonk_prefill_wait_copy(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    nemochonk_prefill_dev & st = g_nc_dev[device];
    if (!st.init || !st.copy_ev_armed.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.copy_ev_armed.load(std::memory_order_relaxed) && st.nc_copy_done) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaEventSynchronize(st.nc_copy_done));
        st.copy_ev_armed.store(false, std::memory_order_release);
    }
}

int ggml_cuda_nemochonk_prefill_exec(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
        int i,
        const uint64_t * res_up,
        const uint64_t * res_dn,
        const uint8_t * owned,
        bool up_pinned,
        bool dn_pinned,
        void * staging_base,
        size_t staging_bytes,
        cudaStream_t copy_stream,
        int64_t * out_resident,
        int64_t * out_copied,
        bool tp_split,
        std::vector<ggml_cuda_nemochonk_staged_expert> * out_intact_staged,
        const ggml_cuda_nc_arena_sources * arena) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_moe_ungated_f16_host_match(cgraph, i, cc)) {
        return 0;
    }

    ggml_tensor * up_t   = nullptr;
    ggml_tensor * down_t = nullptr;
    float clamp_val      = 0.0f;
    int   skip_nodes     = 0;
    if (!ggml_cuda_nemochonk_match_ungated_moe(cgraph, i, &up_t, &down_t, &clamp_val, &skip_nodes)) {
        return 0;
    }
    const ggml_tensor * up   = up_t;
    const ggml_tensor * down = down_t;
    const float s1 = clamp_val > 0.0f ? (1.0f / clamp_val) : 0.0f;
    const float s2 = clamp_val;

    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * wd  = down->src[0];
    const int64_t E = wu->ne[0], F = wu->ne[1], n_expert = wu->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];

    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
        const size_t b_span = b->ne[1] > 1 ? (size_t) b->nb[1] * (size_t) b->ne[1] : ggml_nbytes(b);
        const char * b0 = (const char *) b->data, * b1 = b0 + std::max(ggml_nbytes(b), b_span);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(down, x) || overlaps(down, ids)) {
        return 0;
    }

    nemochonk_prefill_dev & st = g_nc_dev[ctx.device];
    nc_ensure_init(st, ctx.device);

    cudaStream_t compute_stream = ctx.stream();
    const int64_t total_slots = n_used * n_tok;

    static thread_local std::vector<int32_t>                h_ids_vec;
    static thread_local std::vector<int32_t>                counts;
    static thread_local std::vector<int32_t>                res_experts;
    static thread_local std::vector<int32_t>                miss_experts;
    static thread_local std::vector<int32_t>                cpu_experts;
    static thread_local std::vector<int32_t>                gpu_miss_experts;
    static thread_local std::vector<int32_t>                ord_experts;
    static thread_local std::vector<int32_t>                exp_row0;
    static thread_local std::vector<int32_t>                exp_cur;
    static thread_local std::vector<int32_t>                exp_row0_ord;
    static thread_local std::vector<int32_t>                exp_rows_ord;
    static thread_local std::vector<int32_t>                exp_tile_start;
    static thread_local std::vector<int32_t>                exp_tile_end;
    static thread_local std::vector<int32_t>                sorted_ids;
    static thread_local std::vector<ggml_cuda_moe_f16_tile> tiles;
    static thread_local std::vector<uint64_t>               xe_host;

    int32_t * h_ids = nullptr;
    if (st.h_ids_pinned && total_slots <= st.h_ids_cap) {
        h_ids = st.h_ids_pinned;
    } else {
        h_ids_vec.resize((size_t) total_slots);
        h_ids = h_ids_vec.data();
    }

    const bool perf_on = nc_perf_stats_enabled();
    const int64_t t_route0 = perf_on ? ggml_time_us() : 0;
    // WP 4.3: if hoisted routing already copied ids asynchronously ahead of GDP/MQA mixer,
    // wait ONLY on the lightweight pre-mixer event instead of synchronizing compute_stream!
    if (st.hoist_armed && st.hoist_ids_ptr == ids->data && st.hoist_slots == total_slots && h_ids == st.h_ids_pinned) {
        CUDA_CHECK(cudaEventSynchronize(st.hoist_ev));
        st.hoist_armed = false;
    } else {
        st.hoist_armed = false;
        if (ids->nb[1] == (size_t) n_used * sizeof(int32_t)) {
            CUDA_CHECK(cudaMemcpyAsync(h_ids, ids->data, (size_t) total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(h_ids, (size_t) n_used * sizeof(int32_t),
                    ids->data, ids->nb[1], (size_t) n_used * sizeof(int32_t), (size_t) n_tok,
                    cudaMemcpyDeviceToHost, compute_stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    }
    const int64_t t_plan0 = perf_on ? ggml_time_us() : 0;
    if (perf_on) {
        st.perf_wait_routing_us += (uint64_t) std::max<int64_t>(0, t_plan0 - t_route0);
    }

    counts.assign((size_t) n_expert, 0);
    int64_t owned_rows = 0;
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert && (!owned || owned[e])) {
            counts[e]++;
            owned_rows++;
        }
    }

    if (owned_rows < total_slots) {
        CUDA_CHECK(cudaMemsetAsync(down->data, 0, ggml_nbytes(down), compute_stream));
    }
    if (owned_rows == 0) {
        if (out_resident) *out_resident = 0;
        if (out_copied)   *out_copied   = 0;
        return skip_nodes;
    }

    res_experts.clear();
    miss_experts.clear();
    int64_t max_exp_rows = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (counts[e] <= 0) {
            continue;
        }
        if (counts[e] > max_exp_rows) {
            max_exp_rows = counts[e];
        }
        if (res_up && res_dn && res_up[e] != 0ULL && res_dn[e] != 0ULL) {
            res_experts.push_back((int32_t) e);
        } else {
            miss_experts.push_back((int32_t) e);
        }
    }

    const size_t up_raw = (size_t) wu->nb[1] * (size_t) wu->ne[1];
    const size_t dn_raw = (size_t) wd->nb[1] * (size_t) wd->ne[1];
    const size_t up_host_stride = (size_t) wu->nb[2];
    const size_t dn_host_stride = (size_t) wd->nb[2];
    const size_t dn_off_packed = ((uintptr_t) wd->data > (uintptr_t) wu->data)
            ? (size_t) ((const char *) wd->data - (const char *) wu->data) : 0;
    const bool is_packed = (up_host_stride == dn_host_stride && dn_off_packed > 0 &&
                            dn_off_packed + dn_raw <= up_host_stride);
    const size_t up_bytes  = up_raw;
    const size_t dn_bytes  = dn_raw;
    const size_t up_stride = GGML_PAD(up_bytes, 256);
    const size_t dn_stride = GGML_PAD(dn_bytes, 256);
    const size_t packed_stage_stride = GGML_PAD(up_host_stride, 256);
    const size_t exp_stage_bytes = is_packed ? packed_stage_stride : (up_stride + dn_stride);

    // WP 4.2 (GGML_CUDA_MOE_PREFILL_CPU_SPLIT=1): partition missed experts between CPU (fewest tokens first)
    // and GPU PCIe streaming (heaviest experts) using calibrated PCIe latency + live self-tuning CPU EMA.
    cpu_experts.clear();
    gpu_miss_experts.clear();
    int64_t cpu_total_rows = 0;
    const int res_count = (int) res_experts.size();
    const int raw_miss_count = (int) miss_experts.size();
    const double hit_rate = (res_count + raw_miss_count) > 0
            ? (double) res_count / (double) (res_count + raw_miss_count) : 1.0;

    const bool want_async_arena = arena && arena->begin && arena->wait_range && arena->finish &&
                                  raw_miss_count > 0 && ggml_cuda_nemochonk_prefill_nvme_overlap_enabled();
    static thread_local std::vector<int32_t> ready_misses;
    static thread_local std::vector<int32_t> pending_misses;
    static thread_local std::vector<int32_t> mapping_misses;
    bool use_async_loop = false;
    int  n_ready_misses = 0;

    std::vector<const void *> up_sources, dn_sources;
    if (arena && raw_miss_count) {
        up_sources.resize(n_expert);
        dn_sources.resize(n_expert);
        if (want_async_arena) {
            const int n_pending_nvme = arena->begin(arena->context, miss_experts, up_sources.data(), dn_sources.data(),
                                                    &ready_misses, &pending_misses, &mapping_misses);
            if (n_pending_nvme == 0) {
                // Fast path: all misses resolved from RAM arena/ahead (or mapping); keep exact legacy loop.
                arena->finish(arena->context, miss_experts, up_sources.data(), dn_sources.data());
            } else {
                use_async_loop = true;
                n_ready_misses = (int) ready_misses.size();
            }
        } else {
            arena->acquire(arena->context, miss_experts, up_sources.data(), dn_sources.data());
        }
    }
    const auto * arena_up = arena ? up_sources.data() : nullptr;
    const auto * arena_dn = arena ? dn_sources.data() : nullptr;
    if (!arena && nc_prefill_cpu_split_enabled() && raw_miss_count > 2 && hit_rate < 0.95 &&
            ggml_moe_cache.cpu_experts_ungated != nullptr && x->type == GGML_TYPE_F32 &&
            x->nb[2] == (size_t) E * sizeof(float)) {
        const double pcie_ovr = nc_prefill_pcie_us_override();
        if (pcie_ovr > 0.0) {
            st.t_pcie_us = pcie_ovr;
            st.pcie_calibrated = true;
        } else if (!st.pcie_calibrated && staging_base && staging_bytes >= exp_stage_bytes && copy_stream) {
            double best_us = 1e9;
            const char * probe_src = (const char *) wu->data;
            for (int it = 0; it < 4; ++it) {
                const int64_t t0 = ggml_time_us();
                nc_h2d_copy((char *) staging_base, probe_src, std::min(exp_stage_bytes, up_bytes), up_pinned, copy_stream);
                CUDA_CHECK(cudaStreamSynchronize(copy_stream));
                const double dt = (double) std::max<int64_t>(1, ggml_time_us() - t0);
                const double full_dt = dt * (double) exp_stage_bytes / (double) std::max<size_t>(1, std::min(exp_stage_bytes, up_bytes));
                if (full_dt < best_us) best_us = full_dt;
            }
            st.t_pcie_us = std::max(10.0, std::min(best_us, 5000.0));
            st.pcie_calibrated = true;
        }

        std::vector<int32_t> sorted_miss = miss_experts;
        std::stable_sort(sorted_miss.begin(), sorted_miss.end(), [&](int32_t a, int32_t b) {
            return counts[a] < counts[b];
        });

        const int64_t tasks_cap = nc_prefill_cpu_max_tasks();
        const double tp_cpu_mult = tp_split ? 1.8 : 1.0;
        double cum_cpu_us = 0.0;
        int n_cpu_exp = 0;
        for (int k = 0; k < raw_miss_count; ++k) {
            const int32_t e = sorted_miss[k];
            const int64_t c = counts[e];
            if (cpu_total_rows + c > tasks_cap) {
                break;
            }
            const double exp_us = tp_cpu_mult * std::max(st.ema_cpu_read_us, (double) c * st.ema_cpu_tok_us);
            // Keep a 30% safety margin below GPU streaming time so CPU finishes before GPU (zero tail wait)
            const double pcie_rem_us = 0.70 * (double) (raw_miss_count - (n_cpu_exp + 1)) * st.t_pcie_us;
            if (cum_cpu_us + exp_us > pcie_rem_us) {
                break;
            }
            cum_cpu_us += exp_us;
            cpu_total_rows += c;
            n_cpu_exp++;
        }

        if (n_cpu_exp > 0 && cpu_total_rows > 0 &&
                nc_ensure_cpu_split_bufs(st, (size_t) n_tok * (size_t) E, (size_t) cpu_total_rows * (size_t) E, (size_t) cpu_total_rows)) {
            cpu_experts.assign(sorted_miss.begin(), sorted_miss.begin() + n_cpu_exp);
            gpu_miss_experts.assign(sorted_miss.begin() + n_cpu_exp, sorted_miss.end());
            std::sort(gpu_miss_experts.begin(), gpu_miss_experts.end());
        } else {
            gpu_miss_experts = miss_experts;
            cpu_total_rows = 0;
        }
    } else if (use_async_loop) {
        gpu_miss_experts.reserve((size_t) raw_miss_count);
        gpu_miss_experts.insert(gpu_miss_experts.end(), ready_misses.begin(), ready_misses.end());
        gpu_miss_experts.insert(gpu_miss_experts.end(), pending_misses.begin(), pending_misses.end());
        gpu_miss_experts.insert(gpu_miss_experts.end(), mapping_misses.begin(), mapping_misses.end());
    } else {
        gpu_miss_experts = miss_experts;
    }

    const int miss_count = (int) gpu_miss_experts.size();
    const int cpu_count  = (int) cpu_experts.size();
    const int ord_count  = res_count + miss_count;

    ord_experts.resize((size_t) ord_count);
    for (int j = 0; j < res_count; ++j)  ord_experts[j] = res_experts[j];
    for (int j = 0; j < miss_count; ++j) ord_experts[res_count + j] = gpu_miss_experts[j];

    static thread_local std::vector<uint8_t> is_cpu_exp;
    is_cpu_exp.assign((size_t) n_expert, 0u);
    for (int j = 0; j < cpu_count; ++j) {
        is_cpu_exp[cpu_experts[j]] = 1u;
    }

    exp_row0.assign((size_t) n_expert, 0);
    exp_row0_ord.resize((size_t) ord_count);
    exp_rows_ord.resize((size_t) ord_count);
    int32_t row_off = 0;
    for (int o = 0; o < ord_count; ++o) {
        const int32_t e = ord_experts[o];
        exp_row0[e]     = row_off;
        exp_row0_ord[o] = row_off;
        exp_rows_ord[o] = counts[e];
        row_off        += counts[e];
    }
    const int64_t gpu_owned_rows = row_off;

    static thread_local std::vector<int32_t> cpu_exp_row0;
    static thread_local std::vector<int32_t> cpu_exp_cur;
    static thread_local std::vector<int32_t> cpu_row_ids;
    static thread_local std::vector<int32_t> cpu_row_exp;
    if (cpu_count > 0) {
        std::reverse(cpu_experts.begin(), cpu_experts.end());
        cpu_exp_row0.assign((size_t) n_expert, 0);
        int32_t coff = 0;
        for (int j = 0; j < cpu_count; ++j) {
            const int32_t e = cpu_experts[j];
            cpu_exp_row0[e] = coff;
            coff += counts[e];
        }
        cpu_exp_cur = cpu_exp_row0;
        cpu_row_ids.resize((size_t) cpu_total_rows);
        cpu_row_exp.resize((size_t) cpu_total_rows);
    }

    exp_cur = exp_row0;
    sorted_ids.resize((size_t) gpu_owned_rows);
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert && (!owned || owned[e])) {
            if (is_cpu_exp[e]) {
                const int32_t idx = cpu_exp_cur[e]++;
                cpu_row_ids[idx] = (int32_t) k;
                cpu_row_exp[idx] = e;
            } else {
                sorted_ids[exp_cur[e]++] = (int32_t) k;
            }
        }
    }

    tiles.clear();
    tiles.reserve((size_t) (gpu_owned_rows / 128 + ord_count + 1));
    exp_tile_start.resize((size_t) ord_count);
    exp_tile_end.resize((size_t) ord_count);
    for (int o = 0; o < ord_count; ++o) {
        const int32_t e = ord_experts[o];
        exp_tile_start[o] = (int32_t) tiles.size();
        const int32_t r0 = exp_row0_ord[o];
        const int32_t r1 = r0 + exp_rows_ord[o];
        for (int32_t r = r0; r < r1; r += 128) {
            tiles.push_back({ (int) e, r, std::min(128, r1 - r) });
        }
        exp_tile_end[o] = (int32_t) tiles.size();
    }

    // WP 4.1 (GGML_CUDA_NEMOCHONK_PREFILL_RING=1): dynamic multi-slot ring (R = 2..12 decoupled parts)
    int  R = 2;
    int  C = 0;
    int  n_chunks = 0;
    bool use_fallback_stage = false;
    char * part_ptr[NC_MAX_RING_PARTS] = {};
    ggml_cuda_pool_alloc<char> fallback_stage(ctx.pool());
    cudaStream_t active_copy = copy_stream;
    cudaEvent_t * ev_ready = st.part_ready;
    cudaEvent_t * ev_free  = st.part_free;
    bool fb_used[2] = { false, false };
    bool * part_used = st.part_used;

    if (miss_count > 0) {
        const int chunk_max = ggml_cuda_nemochonk_prefill_chunk_experts();
        const int total_slots_in_stage = (staging_base && staging_bytes >= 2 * exp_stage_bytes)
            ? (int) (staging_bytes / exp_stage_bytes) : 0;
        if (total_slots_in_stage >= 2 && active_copy != nullptr) {
            if (ggml_cuda_nemochonk_prefill_ring_enabled()) {
                const int r_want = std::min(NC_MAX_RING_PARTS, std::max(2, (int) (n_tok / 128)));
                const int s_min  = 4;
                R = std::min(r_want, std::max(2, total_slots_in_stage / s_min));
                C = std::min(chunk_max, std::max(1, total_slots_in_stage / R));
                R = std::min(NC_MAX_RING_PARTS, std::max(2, total_slots_in_stage / C));
            } else {
                R = 2;
                C = std::min(total_slots_in_stage / 2, chunk_max);
            }
            if (staging_base != st.last_stage_base) {
                for (int b = 0; b < NC_MAX_RING_PARTS; b++) st.part_used[b] = false;
                st.last_stage_base = staging_base;
            }
            for (int b = 0; b < R; ++b) {
                part_ptr[b] = (char *) staging_base + (size_t) b * (size_t) C * exp_stage_bytes;
            }
        } else {
            use_fallback_stage = true;
            R = 2;
            C = std::min(miss_count, 4);
            fallback_stage.alloc(2 * (size_t) C * exp_stage_bytes);
            part_ptr[0] = fallback_stage.get();
            part_ptr[1] = part_ptr[0] + (size_t) C * exp_stage_bytes;
            active_copy = nc_fallback_copy_stream(st, ctx.device);
            ev_ready    = st.fb_ready;
            ev_free     = st.fb_free;
            part_used   = fb_used;
        }
        n_chunks = (miss_count + C - 1) / C;
    }

    xe_host.assign((size_t) (2 * n_expert), 0ULL);
    for (int j = 0; j < res_count; ++j) {
        const int32_t e = res_experts[j];
        xe_host[e]            = res_up[e];
        xe_host[n_expert + e] = res_dn[e];
    }
    for (int g = 0; g < n_chunks; ++g) {
        const int b = g % R;
        const int k0 = g * C;
        const int k1 = std::min(k0 + C, miss_count);
        for (int k = k0; k < k1; ++k) {
            const int32_t e = gpu_miss_experts[k];
            const int slot  = k - k0;
            if (is_packed) {
                char * entry_dst = part_ptr[b] + (size_t) slot * packed_stage_stride;
                xe_host[e]            = (uint64_t) (uintptr_t) entry_dst;
                xe_host[n_expert + e] = (uint64_t) (uintptr_t) (entry_dst + dn_off_packed);
            } else {
                xe_host[e]            = (uint64_t) (uintptr_t) (part_ptr[b] + (size_t) slot * up_stride);
                xe_host[n_expert + e] = (uint64_t) (uintptr_t) (part_ptr[b] + (size_t) C * up_stride + (size_t) slot * dn_stride);
            }
        }
    }

    // WP 4.4: clamp FP16 WMMA workspace safely for large chunks (>4096 tokens) so 16 GB cards never OOM.
    int64_t h_cap_limit = 2048;
    if (nc_prefill_scratch_borrow_enabled() && n_tok > 4096) {
        const int64_t q4 = gpu_owned_rows / 4;
        const int64_t clamped_lo = q4 > 2048 ? q4 : 2048;
        h_cap_limit = clamped_lo < 8192 ? clamped_lo : 8192;
    }
    const int64_t rows_pos = gpu_owned_rows > 1 ? gpu_owned_rows : 1;
    const int64_t rows_cap = rows_pos < h_cap_limit ? rows_pos : h_cap_limit;
    const int64_t h_cap    = max_exp_rows > rows_cap ? max_exp_rows : rows_cap;
    const size_t x_bytes   = (size_t) n_tok * (size_t) E * 2;
    const size_t h_bytes   = (size_t) h_cap * (size_t) F * 2;
    const size_t t_bytes   = std::max<size_t>(1, tiles.size()) * sizeof(ggml_cuda_moe_f16_tile);
    const size_t ids_bytes = std::max<size_t>(1, sorted_ids.size()) * sizeof(int32_t);
    const size_t xe_bytes  = xe_host.size() * sizeof(uint64_t);
    const size_t cpu_out_b = cpu_total_rows > 0 ? (size_t) cpu_total_rows * (size_t) E * sizeof(float) : 0;
    const size_t cpu_idx_b = cpu_total_rows > 0 ? (size_t) cpu_total_rows * sizeof(int32_t) : 0;
    const auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63); };
    const size_t off_h       = align64(x_bytes);
    const size_t off_t       = align64(off_h + h_bytes);
    const size_t off_ids     = align64(off_t + t_bytes);
    const size_t off_xe      = align64(off_ids + ids_bytes);
    const size_t off_cpu_out = align64(off_xe + xe_bytes);
    const size_t off_cpu_idx = align64(off_cpu_out + cpu_out_b);
    const size_t total_b     = align64(off_cpu_idx + cpu_idx_b);

    ggml_cuda_pool_alloc<char> pool_buf(ctx.pool(), total_b);
    char * base = pool_buf.get();
    void *                   x16_d     = base;
    void *                   h16_d     = base + off_h;
    ggml_cuda_moe_f16_tile * tiles_d   = (ggml_cuda_moe_f16_tile *) (base + off_t);
    int32_t *                ids_d     = (int32_t *) (base + off_ids);
    uint64_t *               xe_d      = (uint64_t *) (base + off_xe);
    float *                  cpu_out_d = cpu_total_rows > 0 ? (float *) (base + off_cpu_out) : nullptr;
    int32_t *                cpu_idx_d = cpu_total_rows > 0 ? (int32_t *) (base + off_cpu_idx) : nullptr;

    const int64_t t_launch0 = ggml_time_us();
    if (perf_on) {
        const int64_t plan_dt = t_launch0 - t_plan0;
        st.perf_host_plan_us += (uint64_t) (plan_dt > 0 ? plan_dt : 0);
    }

    cudaEvent_t x_d2h_ev = nullptr;
    if (cpu_total_rows > 0) {
        const int64_t x_floats = n_tok * E;
        if (st.hoist_x_armed && st.hoist_x_ptr == x->data && st.hoist_x_floats == x_floats) {
            // WP 4.3: latent activation D2H was already launched on hoist_d2h_stream ahead of GDP/MQA!
            x_d2h_ev = st.x_d2h_ev;
        } else {
            CUDA_CHECK(cudaMemcpyAsync(st.h_cpu_x_pinned, x->data, (size_t) x_floats * sizeof(float),
                                       cudaMemcpyDeviceToHost, compute_stream));
            x_d2h_ev = st.x_d2h_ev;
            CUDA_CHECK(cudaEventRecord(x_d2h_ev, compute_stream));
        }
        st.hoist_x_armed = false;
    } else {
        st.hoist_x_armed = false;
    }

    if (!tiles.empty()) {
        CUDA_CHECK(cudaMemcpyAsync(tiles_d, tiles.data(), tiles.size() * sizeof(ggml_cuda_moe_f16_tile), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(ids_d, sorted_ids.data(), sorted_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(xe_d, xe_host.data(), xe_bytes, cudaMemcpyHostToDevice, compute_stream));
        ggml_cuda_moe_ungated_f16_act((const float *) x->data, (int64_t) (x->nb[2] / sizeof(float)), x16_d, n_tok, E, compute_stream);
    }

    // WP 4.2: launch CPU cold-expert compute CONCURRENTLY on persistent background worker BEFORE
    // entering the GPU ring-streaming loop so bounce-ring H2D copies and GPU WMMA overlap 100% with CPU!
    double cpu_worker_us = 0.0;
    if (cpu_total_rows > 0) {
        (void) cudaStreamQuery(compute_stream);
        for (int64_t j = 0; j < cpu_total_rows; ++j) {
            st.h_cpu_idx_pinned[j] = cpu_row_ids[j];
        }
        if (!st.cpu_worker) {
            st.cpu_worker = new nemochonk_prefill_dev::cpu_split_worker(ctx.device);
        }
        const unsigned hw_logical = std::max(1u, std::thread::hardware_concurrency());
        const unsigned hw_phys    = hw_logical >= 4u ? hw_logical / 2u : hw_logical;
        // Reserve 2 physical cores for main thread (bounce-ring memcpy + HIP submission) + WDDM/OS
        const int n_thr = std::max(1, (int) (tp_split ? std::max(1u, hw_phys / 2u)
                                                      : (hw_phys > 2u ? hw_phys - 2u : hw_phys)));
        const int32_t * row_ids_ptr = cpu_row_ids.data();
        const int32_t * row_exp_ptr = cpu_row_exp.data();
        const int64_t   n_cpu_rows  = cpu_total_rows;
        st.cpu_worker->submit([&st, &cpu_worker_us, wu, wd, s2, E, n_used, n_cpu_rows, row_ids_ptr, row_exp_ptr, x_d2h_ev, n_thr]() {
            if (x_d2h_ev) {
                CUDA_CHECK(cudaEventSynchronize(x_d2h_ev));
            }
            const int64_t t_cpu0 = ggml_time_us();
            static thread_local std::vector<float> cpu_act_gathered;
            cpu_act_gathered.resize((size_t) n_cpu_rows * (size_t) E);
            for (int64_t j = 0; j < n_cpu_rows; ++j) {
                const int32_t tok = row_ids_ptr[j] / (int32_t) n_used;
                std::memcpy(cpu_act_gathered.data() + (size_t) j * (size_t) E,
                            st.h_cpu_x_pinned + (size_t) tok * (size_t) E,
                            (size_t) E * sizeof(float));
            }
            ggml_moe_cache.cpu_experts_ungated(
                    wu, wd, s2, cpu_act_gathered.data(), nullptr,
                    row_exp_ptr, nullptr, (int) n_cpu_rows, st.h_cpu_out_pinned, n_thr);
            const int64_t dt = ggml_time_us() - t_cpu0;
            cpu_worker_us = (double) (dt > 1 ? dt : 1);
        });
    }

    uint64_t layer_dma_calls = 0;
    uint64_t layer_dma_bytes = 0;
    int layer_arena_sources = 0;

    auto issue_miss_chunk = [&](int g) {
        const int b  = g % R;
        const int k0 = g * C;
        const int k1 = std::min(k0 + C, miss_count);
        if (part_used[b]) {
            CUDA_CHECK(cudaStreamWaitEvent(active_copy, ev_free[b], 0));
        }
        const char * up_host = (const char *) wu->data;
        const char * dn_host = (const char *) wd->data;
        char * up_dst_base = part_ptr[b];
        char * dn_dst_base = part_ptr[b] + (size_t) C * up_stride;

        if (is_packed) {
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (!arena_up && packed_stage_stride == up_host_stride) {
                    while (k + r < k1 && gpu_miss_experts[k + r] == gpu_miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0 = gpu_miss_experts[k];
                const size_t  nb = (size_t) r * up_host_stride;
                const void * src = arena_up ? arena_up[e0] : nullptr;
                nc_h2d_copy(up_dst_base + (size_t) (k - k0) * packed_stage_stride,
                            src ? static_cast<const char *>(src) : up_host + (size_t) e0 * up_host_stride,
                            nb, src || up_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
        } else {
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (!arena_up && up_stride == up_bytes && up_host_stride == up_bytes) {
                    while (k + r < k1 && gpu_miss_experts[k + r] == gpu_miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0  = gpu_miss_experts[k];
                const size_t  nb  = (size_t) r * up_bytes;
                const void * src = arena_up ? arena_up[e0] : nullptr;
                layer_arena_sources += src != nullptr;
                nc_h2d_copy(up_dst_base + (size_t) (k - k0) * up_stride,
                            src ? static_cast<const char *>(src) : up_host + (size_t) e0 * up_host_stride,
                            nb, src || up_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (!arena_dn && dn_stride == dn_bytes && dn_host_stride == dn_bytes) {
                    while (k + r < k1 && gpu_miss_experts[k + r] == gpu_miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0  = gpu_miss_experts[k];
                const size_t  nb  = (size_t) r * dn_bytes;
                const void * src = arena_dn ? arena_dn[e0] : nullptr;
                layer_arena_sources += src != nullptr;
                nc_h2d_copy(dn_dst_base + (size_t) (k - k0) * dn_stride,
                            src ? static_cast<const char *>(src) : dn_host + (size_t) e0 * dn_host_stride,
                            nb, src || dn_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
        }
        CUDA_CHECK(cudaEventRecord(ev_ready[b], active_copy));
        if (!use_fallback_stage) {
            st.last_copy_stream = active_copy;
            st.copy_used = true;
        }
    };

    auto run_expert_range = [&](int o_begin, int o_end, bool is_col_mxfp4) {
        for (int o0 = o_begin; o0 < o_end; ) {
            int64_t batch_rows = exp_rows_ord[o0];
            int o1 = o0 + 1;
            while (o1 < o_end && batch_rows + exp_rows_ord[o1] <= h_cap) {
                batch_rows += exp_rows_ord[o1];
                o1++;
            }
            const int t0      = exp_tile_start[o0];
            const int n_tiles = exp_tile_end[o1 - 1] - t0;
            if (n_tiles > 0) {
                const int64_t h_row0 = exp_row0_ord[o0];
                void * h_base = (void *) ((uintptr_t) h16_d - (uintptr_t) h_row0 * (size_t) F * 2);
                ggml_cuda_moe_ungated_f16_run_tiles(
                    wu->type, wd->type, E, F, x16_d, h_base,
                    tiles_d + t0, n_tiles, ids_d, (int) n_used,
                    xe_d, n_expert, (int) wu->nb[1], (int) wd->nb[1],
                    s1, s2, (float *) down->data, (int64_t) (down->nb[1] / sizeof(float)),
                    compute_stream,
                    is_col_mxfp4);
            }
            o0 = o1;
        }
    };

    const bool res_is_col  = wd->type == GGML_TYPE_MXFP4 && ggml_cuda_down_is_vram_col_mxfp4(wd->data);
    const bool host_is_col = wd->type == GGML_TYPE_MXFP4 && ggml_cuda_down_is_col_mxfp4(wd->data);

    // When host experts are pinned, pre-issuing R async SDMA chunks before launching resident experts
    // takes <50 us CPU and overlaps SDMA with resident WMMA immediately. When unpinned (pageable bounce),
    // launch resident WMMA FIRST (and flush stream) so the GPU stays 100% busy while the CPU stages
    // the first 2 chunks via bounce memcpy instead of stalling GPU startup for ~90 ms!
    bool arena_all_pinned = false;
    if (use_async_loop) {
        arena_all_pinned = (miss_count > 0 && mapping_misses.empty());
    } else {
        arena_all_pinned = (arena_up != nullptr && arena_dn != nullptr && miss_count > 0);
        if (arena_all_pinned) {
            for (int k = 0; k < miss_count; ++k) {
                const int32_t e = gpu_miss_experts[k];
                if (!arena_up[e] || !arena_dn[e]) {
                    arena_all_pinned = false;
                    break;
                }
            }
        }
    }
    const bool both_pinned = (up_pinned && dn_pinned) || arena_all_pinned;
    const int pre_issue = std::min(n_chunks, both_pinned ? R : std::min(R, 2));
    if (use_async_loop) {
        int issued = 0;
        auto ensure_chunk_issued = [&](int cg) {
            const int k0 = cg * C;
            const int k1 = std::min(k0 + C, miss_count);
            if (k1 > n_ready_misses) {
                // Flush queued GPU/SDMA work immediately before blocking on this chunk's NVMe reads.
                (void) cudaStreamQuery(compute_stream);
                (void) cudaStreamQuery(active_copy);
                arena->wait_range(arena->context, gpu_miss_experts.data() + k0, k1 - k0,
                                  up_sources.data(), dn_sources.data());
            }
            issue_miss_chunk(cg);
        };
        while (issued < pre_issue) {
            const int k1 = std::min((issued + 1) * C, miss_count);
            if (k1 > n_ready_misses) {
                break;
            }
            issue_miss_chunk(issued);
            issued++;
        }
        if (res_count > 0) {
            run_expert_range(0, res_count, res_is_col);
        }
        for (int g = 0; g < n_chunks; ++g) {
            const int b = g % R;
            if (issued <= g) {
                ensure_chunk_issued(g);
                issued = g + 1;
            }
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ready[b], 0));
            run_expert_range(res_count + g * C, res_count + std::min((g + 1) * C, miss_count), host_is_col);
            CUDA_CHECK(cudaEventRecord(ev_free[b], compute_stream));
            part_used[b] = true;
            if (issued < n_chunks && issued < g + pre_issue) {
                ensure_chunk_issued(issued);
                issued++;
            }
        }
        if (!use_fallback_stage && n_chunks > 0 && st.nc_copy_done) {
            CUDA_CHECK(cudaEventRecord(st.nc_copy_done, active_copy));
            st.copy_ev_armed.store(true, std::memory_order_release);
        }
        arena->finish(arena->context, miss_experts, up_sources.data(), dn_sources.data());
    } else {
        if (both_pinned) {
            for (int g = 0; g < pre_issue; ++g) {
                issue_miss_chunk(g);
            }
            if (res_count > 0) {
                run_expert_range(0, res_count, res_is_col);
            }
        } else {
            if (res_count > 0) {
                run_expert_range(0, res_count, res_is_col);
                (void) cudaStreamQuery(compute_stream);
            }
            for (int g = 0; g < pre_issue; ++g) {
                issue_miss_chunk(g);
            }
        }

        for (int g = 0; g < n_chunks; ++g) {
            const int b = g % R;
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ready[b], 0));
            run_expert_range(res_count + g * C, res_count + std::min((g + 1) * C, miss_count), host_is_col);
            CUDA_CHECK(cudaEventRecord(ev_free[b], compute_stream));
            part_used[b] = true;
            if (g + pre_issue < n_chunks) {
                issue_miss_chunk(g + pre_issue);
            }
        }
        if (!use_fallback_stage && n_chunks > 0 && st.nc_copy_done) {
            CUDA_CHECK(cudaEventRecord(st.nc_copy_done, active_copy));
            st.copy_ev_armed.store(true, std::memory_order_release);
        }
    }

    const int64_t t_after_gpu_launch = ggml_time_us();
    const int64_t gpu_launch_dt = t_after_gpu_launch - t_launch0;
    if (perf_on) {
        st.perf_gpu_launch_us += (uint64_t) (gpu_launch_dt > 0 ? gpu_launch_dt : 0);
    }

    if (cpu_total_rows > 0) {
        const int64_t t_tail0 = perf_on ? ggml_time_us() : 0;
        st.cpu_worker->wait();
        if (perf_on) {
            const int64_t tail_dt = ggml_time_us() - t_tail0;
            st.perf_cpu_tail_wait_us += (uint64_t) (tail_dt > 0 ? tail_dt : 0);
        }

        const double cpu_us = cpu_worker_us > 1.0 ? cpu_worker_us : 1.0;
        const double obs_tok_us = cpu_us / (double) (cpu_total_rows > 1 ? cpu_total_rows : 1);
        const double obs_exp_us = cpu_us / (double) (cpu_count > 1 ? cpu_count : 1);
        st.ema_cpu_tok_us  = 0.80 * st.ema_cpu_tok_us  + 0.20 * obs_tok_us;
        st.ema_cpu_read_us = 0.80 * st.ema_cpu_read_us + 0.20 * (obs_exp_us < 500.0 ? obs_exp_us : 500.0);

        // On unpinned host (Windows WIN_PAGE_CACHE), gpu_launch_dt reflects true bounce-ring streaming
        // wall time per expert; adapt t_pcie_us slowly so CPU split balances against actual streaming time!
        if (!up_pinned && miss_count >= 16 && gpu_launch_dt > 500 && nc_prefill_pcie_us_override() <= 0.0) {
            const double obs_stream_us = (double) gpu_launch_dt / (double) miss_count;
            const double clamped = obs_stream_us < 40.0 ? 40.0 : (obs_stream_us > 1500.0 ? 1500.0 : obs_stream_us);
            st.t_pcie_us = 0.85 * st.t_pcie_us + 0.15 * clamped;
        }

        if (perf_on) {
            st.perf_cpu_compute_us += (uint64_t) cpu_us;
        }
        st.perf_cpu_experts += (uint64_t) cpu_count;

        CUDA_CHECK(cudaMemcpyAsync(cpu_out_d, st.h_cpu_out_pinned, cpu_out_b, cudaMemcpyHostToDevice, compute_stream));
        CUDA_CHECK(cudaMemcpyAsync(cpu_idx_d, st.h_cpu_idx_pinned, cpu_idx_b, cudaMemcpyHostToDevice, compute_stream));
        k_moe_prefill_scatter<<<(unsigned) cpu_total_rows, 256, 0, compute_stream>>>(
                cpu_out_d, cpu_idx_d, (float *) down->data, E, (int64_t) (down->nb[1] / sizeof(float)), (int) cpu_total_rows);
    }

    if (out_intact_staged && n_chunks > 0 && !use_fallback_stage) {
        out_intact_staged->clear();
        const int g_start = std::max(0, n_chunks - R);
        for (int g = g_start; g < n_chunks; ++g) {
            const int k0 = g * C;
            const int k1 = std::min(k0 + C, miss_count);
            for (int k = k0; k < k1; ++k) {
                const int32_t e = gpu_miss_experts[k];
                ggml_cuda_nemochonk_staged_expert se;
                se.expert     = e;
                se.token_rows = counts[e];
                se.up_ptr     = (void *) (uintptr_t) xe_host[e];
                se.dn_ptr     = (void *) (uintptr_t) xe_host[n_expert + e];
                out_intact_staged->push_back(se);
            }
        }
    }

    const int64_t t_sync0 = perf_on ? ggml_time_us() : 0;
    if (use_fallback_stage) {
        CUDA_CHECK(cudaStreamSynchronize(active_copy));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    } else {
        CUDA_CHECK(cudaEventRecord(st.last_compute, compute_stream));
        st.compute_used = true;
    }
    if (perf_on) {
        st.perf_final_sync_us += (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_sync0);
    }

    st.layers_run++;
    if (layer_arena_sources > 0) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            // Match the existing Stage 4 telemetry; the server log filter can suppress ggml INFO.
            fprintf(stderr, "[moe-cache] NemoChonk prefill arena: direct sources (%d in first fused layer)\n", layer_arena_sources);
            fflush(stderr);
        }
    }
    st.exp_resident += (uint64_t) res_count;
    st.exp_copied   += (uint64_t) miss_count;
    st.dma_calls    += layer_dma_calls;
    st.dma_bytes    += layer_dma_bytes;

    if (out_resident) *out_resident = res_count;
    if (out_copied)   *out_copied   = miss_count;
    CUDA_CHECK(cudaGetLastError());
    return skip_nodes;
}

bool ggml_cuda_nemochonk_match_ungated_shexp(
        const ggml_cgraph * cgraph, int start, int n_tokens,
        const ggml_tensor * routed_down,
        ggml_cuda_nemochonk_shexp_match * out) {
    if (!cgraph || start < 0 || start + 3 >= cgraph->n_nodes ||
            n_tokens < 1 || n_tokens > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    const auto on_device_q = [](const ggml_tensor * w) {
        return w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
               ggml_is_contiguous(w) && ggml_is_quantized(w->type) &&
               w->ne[2] == 1 && w->ne[3] == 1 && (w->ne[0] % QK8_1) == 0;
    };

    const auto try_at = [&](int pos) -> bool {
        if (pos + 3 >= cgraph->n_nodes) {
            return false;
        }
        ggml_tensor * up   = cgraph->nodes[pos + 0];
        if (up->op != GGML_OP_MUL_MAT) {
            return false;
        }
        ggml_tensor * sq_n = nullptr;
        ggml_tensor * down = nullptr;
        float clamp_limit  = 0.0f;
        int   n_nodes      = 0;

        // 7-node clamped ReLU^2 shared expert (NemoChonk)
        if (pos + 6 < cgraph->n_nodes) {
            ggml_tensor * s1_n = cgraph->nodes[pos + 1];
            ggml_tensor * th_n = cgraph->nodes[pos + 2];
            ggml_tensor * s2_n = cgraph->nodes[pos + 3];
            ggml_tensor * rl_n = cgraph->nodes[pos + 4];
            ggml_tensor * sq_c = cgraph->nodes[pos + 5];
            ggml_tensor * dn_c = cgraph->nodes[pos + 6];
            if (s1_n->op == GGML_OP_SCALE && th_n->op == GGML_OP_UNARY &&
                    s2_n->op == GGML_OP_SCALE && rl_n->op == GGML_OP_UNARY && sq_c->op == GGML_OP_SQR &&
                    dn_c->op == GGML_OP_MUL_MAT &&
                    ggml_get_unary_op(th_n) == GGML_UNARY_OP_TANH && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                    s1_n->src[0] == up && th_n->src[0] == s1_n && s2_n->src[0] == th_n &&
                    rl_n->src[0] == s2_n && sq_c->src[0] == rl_n && dn_c->src[1] == sq_c &&
                    ggml_get_op_params_f32(s1_n, 1) == 0.0f && ggml_get_op_params_f32(s2_n, 1) == 0.0f) {
                const float s1 = ggml_get_op_params_f32(s1_n, 0);
                const float s2 = ggml_get_op_params_f32(s2_n, 0);
                if (s1 > 0.0f && s2 > 0.0f && fabsf(s1 * s2 - 1.0f) <= 1e-3f) {
                    sq_n        = sq_c;
                    down        = dn_c;
                    clamp_limit = s2;
                    n_nodes     = 7;
                }
            }
        }
        // 4-node unclamped ReLU^2 shared expert (Nemotron-H MoE / Cascade-3)
        if (!down) {
            ggml_tensor * rl_n = cgraph->nodes[pos + 1];
            ggml_tensor * sq_c = cgraph->nodes[pos + 2];
            ggml_tensor * dn_c = cgraph->nodes[pos + 3];
            if (rl_n->op == GGML_OP_UNARY && ggml_get_unary_op(rl_n) == GGML_UNARY_OP_RELU &&
                    sq_c->op == GGML_OP_SQR && dn_c->op == GGML_OP_MUL_MAT &&
                    rl_n->src[0] == up && sq_c->src[0] == rl_n && dn_c->src[1] == sq_c) {
                sq_n        = sq_c;
                down        = dn_c;
                clamp_limit = 0.0f;
                n_nodes     = 4;
            }
        }
        if (!down) {
            return false;
        }
        const ggml_tensor * wu = up->src[0];
        const ggml_tensor * x  = up->src[1];
        const ggml_tensor * wd = down->src[0];
        if (!wu || !x || !wd || x == routed_down || x->view_src == routed_down) {
            return false;
        }
        if (!on_device_q(wu) || !on_device_q(wd)) {
            return false;
        }
        if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
                x->ne[0] != wu->ne[0] || x->ne[1] != n_tokens || x->ne[2] != 1 || x->ne[3] != 1) {
            return false;
        }
        if (up->type != GGML_TYPE_F32 || !ggml_is_contiguous(up) ||
                down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
                wd->ne[0] != wu->ne[1] || (wu->ne[1] % QK8_1) != 0) {
            return false;
        }
        // Ensure none of the intermediate tensors are consumed outside this chain.
        for (int k = pos + n_nodes; k < std::min(pos + 64, cgraph->n_nodes); ++k) {
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = cgraph->nodes[k]->src[j];
                const ggml_tensor * r = (s && s->view_src) ? s->view_src : s;
                if (r) {
                    for (int m = 0; m < n_nodes - 1; ++m) {
                        if (r == cgraph->nodes[pos + m]) {
                            return false;
                        }
                    }
                }
            }
        }
        if (out) {
            out->up          = up;
            out->sq          = sq_n;
            out->down        = down;
            out->clamp_limit = clamp_limit;
            out->start_idx   = pos;
            out->n_nodes     = n_nodes;
        }
        return true;
    };

    // Exact match at `start` (NemoChonk), or scan forward past routed expert weight-sum nodes (Nemotron-H MoE)
    if (try_at(start)) {
        return true;
    }
    const int scan_end = std::min(start + 24, cgraph->n_nodes - 3);
    for (int pos = start + 1; pos < scan_end; ++pos) {
        if (cgraph->nodes[pos]->op == GGML_OP_MUL_MAT_ID) {
            break;
        }
        if (try_at(pos)) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_nemochonk_shexp_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nemochonk_shexp_match & m,
        char * q8_x_buf,
        char * q8_mid_buf,
        int n_tokens,
        cudaStream_t stream1) {
    const ggml_tensor * wu = m.up->src[0];
    const ggml_tensor * x  = m.up->src[1];
    const ggml_tensor * wd = m.down->src[0];
    const int64_t n_embd   = wu->ne[0];
    const int64_t n_ff     = wu->ne[1];
    const int64_t pad_embd = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const int64_t pad_ff   = GGML_PAD(n_ff,   MATRIX_ROW_PADDING);

    quantize_row_q8_1_cuda(
            (const float *) x->data, nullptr, q8_x_buf, wu->type,
            n_embd, n_embd, (int64_t) n_tokens * n_embd, (int64_t) n_tokens * n_embd,
            pad_embd, n_tokens, 1, 1, stream1);

    ggml_cuda_op_mul_mat_vec_q(
            ctx, wu, x, m.up,
            (const char *) wu->data, nullptr, q8_x_buf, (float *) m.up->data,
            0, n_ff, n_tokens, pad_embd, stream1);

    ggml_cuda_nemochonk_relu2_q8_1(
            (const float *) m.up->data, nullptr, q8_mid_buf,
            n_ff, pad_ff, n_tokens, m.clamp_limit, stream1);

    ggml_cuda_op_mul_mat_vec_q(
            ctx, wd, m.sq, m.down,
            (const char *) wd->data, nullptr, q8_mid_buf, (float *) m.down->data,
            0, wd->ne[1], n_tokens, pad_ff, stream1);
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 5.3 (GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH=1): Single-Stream Fused Shared-Expert + Resident-Routed-Expert &
// Fused Router + Latent-Down (0 extra HW queues, HIP-graph safe).
// ---------------------------------------------------------------------------------------------------------------------

bool ggml_cuda_nemochonk_fuse_shexp_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH", false);
    return on;
}

template <ggml_type WTYPE>
static __device__ __forceinline__ float nc_wave_dot_q8_1(
        const void * __restrict__ row_w,
        const block_q8_1 * __restrict__ row_q8,
        const int n_blocks,
        const int lane) {
    float acc = 0.0f;
    if constexpr (WTYPE == GGML_TYPE_MXFP4) {
        const int iqs = (lane & 1) * 2;
        for (int kb = lane >> 1; kb < n_blocks; kb += 16) {
            acc += vec_dot_mxfp4_q8_1(row_w, row_q8 + kb, kb, iqs);
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q8_0) {
        const int iqs = (lane & 3) * 2;
        for (int kb = lane >> 2; kb < n_blocks; kb += 8) {
            acc += vec_dot_q8_0_q8_1(row_w, row_q8 + kb, kb, iqs);
        }
    }
    return warp_reduce_sum(acc);
}

template <ggml_type WTYPE>
static __device__ __forceinline__ size_t nc_row_bytes_q(const int n_blocks) {
    if constexpr (WTYPE == GGML_TYPE_MXFP4) {
        return (size_t) n_blocks * sizeof(block_mxfp4);
    } else {
        return (size_t) n_blocks * sizeof(block_q8_0);
    }
}

// Fused ffn1: single grid (N_routed_blocks + N_shexp_blocks) on main compute stream.
// Scheduled routed FIRST (longest wave) and shared SECOND. Each 128-thread block computes 32 output rows
// (= 1 full Q8_1 block) so clamped-ReLU^2 + Q8_1 quantization completes in-block via 1 LDS barrier with 0 atomics.
template <ggml_type WT_ROUTED, ggml_type WT_SHEXP, bool ROUTED_WRITE_Q8>
static __global__ void __launch_bounds__(128, 2)
k_nemochonk_fused_ffn1(
        const int n_routed_blocks,
        const int routed_blocks_per_row,
        const char * __restrict__ q8_act_routed,
        const int64_t q8_act_routed_stride_blks,
        const uint64_t * __restrict__ plan_up,
        const int32_t * __restrict__ act_ids,
        float * __restrict__ glu_routed,
        block_q8_1 * __restrict__ q8_mid_routed,
        const int64_t q8_mid_routed_stride_blks,
        const int n_in_routed_blks,
        const int n_ff_routed,
        const int n_tokens,
        const float clamp_routed,
        const float inv_clamp_routed,
        const void * __restrict__ sx_wu,
        const char * __restrict__ q8_sx_x,
        const int64_t q8_sx_x_stride_blks,
        block_q8_1 * __restrict__ q8_sx_mid,
        const int64_t q8_sx_mid_stride_blks,
        const int n_in_sx_blks,
        const int n_ff_sx,
        const int sx_blocks_per_tok,
        const float clamp_sx,
        const float inv_clamp_sx) {
    const int bid  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_act[32];

    if (bid < n_routed_blocks) {
        const int row    = bid / routed_blocks_per_row;
        const int blk32  = bid - row * routed_blocks_per_row;
        const uint64_t w_addr = plan_up[row];
        if (w_addr == 0ULL) {
            return;
        }
        const int act_row = act_ids ? act_ids[row] : (row % n_tokens);
        const block_q8_1 * q8_x = (const block_q8_1 *) q8_act_routed + (int64_t) act_row * q8_act_routed_stride_blks;
        const size_t row_bytes = nc_row_bytes_q<WT_ROUTED>(n_in_routed_blks);
        const char * w_base = (const char *) (uintptr_t) w_addr;

        // 4 waves x 8 rows = 32 output rows per block
        const int out_base = blk32 * 32 + wave * 8;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = out_base + r;
            float val = 0.0f;
            if (o < n_ff_routed) {
                val = nc_wave_dot_q8_1<WT_ROUTED>(w_base + (size_t) o * row_bytes, q8_x, n_in_routed_blks, lane);
            }
            if (lane == 0) {
                if constexpr (ROUTED_WRITE_Q8) {
                    float y = 0.0f;
                    if (val > 0.0f) {
                        const float t = clamp_routed > 0.0f ? clamp_routed * tanhf(val * inv_clamp_routed) : val;
                        y = t * t;
                    }
                    s_act[wave * 8 + r] = y;
                } else {
                    if (o < n_ff_routed) {
                        glu_routed[(int64_t) row * n_ff_routed + o] = val;
                    }
                }
            }
        }
        if constexpr (ROUTED_WRITE_Q8) {
            ggml_lds_barrier();
            if (wave == 0) {
                const float xi = s_act[lane];
                const float amax = warp_reduce_max<32>(fabsf(xi));
                const float sum  = warp_reduce_sum<32>(xi);
                const float d    = amax / 127.0f;
                const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
                block_q8_1 * dst_b = q8_mid_routed + (int64_t) row * q8_mid_routed_stride_blks + blk32;
                dst_b->qs[lane] = q;
                if (lane == 0) {
                    dst_b->ds = make_half2(d, sum);
                }
            }
        }
        return;
    }

    // Shared expert s1 + clamped-ReLU^2 + Q8_1 quantization
    const int sbid  = bid - n_routed_blocks;
    const int tok   = sbid / sx_blocks_per_tok;
    const int blk32 = sbid - tok * sx_blocks_per_tok;
    const block_q8_1 * q8_x = (const block_q8_1 *) q8_sx_x + (int64_t) tok * q8_sx_x_stride_blks;
    const size_t row_bytes = nc_row_bytes_q<WT_SHEXP>(n_in_sx_blks);
    const char * w_base = (const char *) sx_wu;

    const int out_base = blk32 * 32 + wave * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int o = out_base + r;
        float val = 0.0f;
        if (o < n_ff_sx) {
            val = nc_wave_dot_q8_1<WT_SHEXP>(w_base + (size_t) o * row_bytes, q8_x, n_in_sx_blks, lane);
        }
        if (lane == 0) {
            float y = 0.0f;
            if (val > 0.0f) {
                const float t = clamp_sx > 0.0f ? clamp_sx * tanhf(val * inv_clamp_sx) : val;
                y = t * t;
            }
            s_act[wave * 8 + r] = y;
        }
    }
    ggml_lds_barrier();
    if (wave == 0) {
        const float xi = s_act[lane];
        const float amax = warp_reduce_max<32>(fabsf(xi));
        const float sum  = warp_reduce_sum<32>(xi);
        const float d    = amax / 127.0f;
        const int8_t q   = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        block_q8_1 * dst_b = q8_sx_mid + (int64_t) tok * q8_sx_mid_stride_blks + blk32;
        dst_b->qs[lane] = q;
        if (lane == 0) {
            dst_b->ds = make_half2(d, sum);
        }
    }
}

// Fused ffn2: single grid (N_routed_blocks + N_shexp_blocks) on main compute stream.
// Routed blocks run either WP 3.3 sparse-column MXFP4 W2 (from raw FP32 glu) or dense MXFP4/Q8_0 (from q8_mid);
// Shared blocks run s2 (Q8_0/MXFP4) from q8_sx_mid into sx_down.
template <bool SPARSE_COL_W2, ggml_type WT_ROUTED_DN, ggml_type WT_SHEXP_DN>
static __global__ void __launch_bounds__(128, 2)
k_nemochonk_fused_ffn2(
        const int n_routed_blocks,
        const int routed_blocks_per_row,
        const float * __restrict__ up_f32_routed,
        const block_q8_1 * __restrict__ q8_mid_routed,
        const int64_t q8_mid_routed_stride_blks,
        const uint64_t * __restrict__ plan_down,
        float * __restrict__ down_routed,
        const int64_t n_ff_routed,
        const int64_t n_embd_routed,
        const float clamp_routed,
        const float inv_clamp_routed,
        const void * __restrict__ sx_wd,
        const block_q8_1 * __restrict__ q8_sx_mid,
        const int64_t q8_sx_mid_stride_blks,
        float * __restrict__ sx_down,
        const int n_ff_sx_blks,
        const int n_embd_sx,
        const int sx_blocks_per_tok) {
    const int bid  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (bid < n_routed_blocks) {
        if constexpr (SPARSE_COL_W2) {
            __shared__ nc_sparse_w2_lds lds;
            const int row = bid / routed_blocks_per_row;
            const int p   = bid - row * routed_blocks_per_row;
            nc_sparse_w2_col_mxfp4_device(
                    p, row, up_f32_routed, plan_down, down_routed,
                    n_ff_routed, n_embd_routed, clamp_routed, inv_clamp_routed, lds);
        } else {
            const int row = bid / routed_blocks_per_row;
            const int blk = bid - row * routed_blocks_per_row;
            const uint64_t w_addr = plan_down[row];
            if (w_addr == 0ULL) {
                return;
            }
            const int n_in_blks = (int) (n_ff_routed >> 5);
            const block_q8_1 * q8_x = q8_mid_routed + (int64_t) row * q8_mid_routed_stride_blks;
            const size_t row_bytes = nc_row_bytes_q<WT_ROUTED_DN>(n_in_blks);
            const char * w_base = (const char *) (uintptr_t) w_addr;
            // 4 waves x 4 rows = 16 output rows per block
            const int o0 = blk * 16 + wave * 4;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int o = o0 + r;
                if (o < (int) n_embd_routed) {
                    const float val = nc_wave_dot_q8_1<WT_ROUTED_DN>(w_base + (size_t) o * row_bytes, q8_x, n_in_blks, lane);
                    if (lane == 0) {
                        down_routed[(int64_t) row * n_embd_routed + o] = val;
                    }
                }
            }
        }
        return;
    }

    // Shared expert s2: 4 waves x 4 rows = 16 output rows per block
    const int sbid = bid - n_routed_blocks;
    const int tok  = sbid / sx_blocks_per_tok;
    const int blk  = sbid - tok * sx_blocks_per_tok;
    const block_q8_1 * q8_x = q8_sx_mid + (int64_t) tok * q8_sx_mid_stride_blks;
    const size_t row_bytes = nc_row_bytes_q<WT_SHEXP_DN>(n_ff_sx_blks);
    const char * w_base = (const char *) sx_wd;
    const int o0 = blk * 16 + wave * 4;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int o = o0 + r;
        if (o < n_embd_sx) {
            const float val = nc_wave_dot_q8_1<WT_SHEXP_DN>(w_base + (size_t) o * row_bytes, q8_x, n_ff_sx_blks, lane);
            if (lane == 0) {
                sx_down[(int64_t) tok * n_embd_sx + o] = val;
            }
        }
    }
}

bool ggml_cuda_nemochonk_fused_ffn1_ffn2_supported(
        ggml_type routed_up_type,
        ggml_type routed_dn_type,
        bool down_is_col_mxfp4,
        const ggml_cuda_nemochonk_shexp_match & m,
        int64_t n_embd_routed,
        int64_t n_ff_routed) {
    if (!m.up || !m.down) {
        return false;
    }
    const auto is_q_ok = [](ggml_type t) { return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_Q8_0; };
    const ggml_type sx_up_t = m.up->src[0]->type;
    const ggml_type sx_dn_t = m.down->src[0]->type;
    if (!is_q_ok(routed_up_type) || !is_q_ok(routed_dn_type) || !is_q_ok(sx_up_t) || !is_q_ok(sx_dn_t)) {
        return false;
    }
    if ((n_embd_routed % QK8_1) != 0 || (n_ff_routed % QK8_1) != 0) {
        return false;
    }
    if (down_is_col_mxfp4 && !ggml_mxfp4_col_shape_ok(n_ff_routed, n_embd_routed)) {
        return false;
    }
    return true;
}

void ggml_cuda_nemochonk_fused_ffn1_ffn2(
        ggml_backend_cuda_context & ctx,
        ggml_type routed_up_type,
        ggml_type routed_dn_type,
        bool down_is_col_mxfp4,
        const char * q8_act_routed,
        const uint64_t * plan,
        const int32_t * act_ids_dev,
        float * glu_routed,
        char * q8_mid_routed,
        float * down_routed,
        int64_t n_embd_routed,
        int64_t n_ff_routed,
        int64_t padded_ff_routed,
        int rows_routed,
        int n_tokens,
        float clamp_routed,
        const ggml_cuda_nemochonk_shexp_match & sx,
        char * q8_sx_x_buf,
        char * q8_sx_mid_buf,
        cudaStream_t stream) {
    const ggml_tensor * sx_wu = sx.up->src[0];
    const ggml_tensor * sx_x  = sx.up->src[1];
    const ggml_tensor * sx_wd = sx.down->src[0];
    const int64_t n_embd_sx   = sx_wu->ne[0];
    const int64_t n_ff_sx     = sx_wu->ne[1];
    const int64_t n_out_sx    = sx_wd->ne[1];
    const int64_t pad_embd_r  = GGML_PAD(n_embd_routed, MATRIX_ROW_PADDING);
    const int64_t pad_embd_sx = GGML_PAD(n_embd_sx, MATRIX_ROW_PADDING);
    const int64_t pad_ff_sx   = GGML_PAD(n_ff_sx, MATRIX_ROW_PADDING);

    // Quantize shared expert input x once (or reuse if already quantized in ctx.q8_1_reuse).
    const char * q8_sx_x = (const char *) ggml_cuda_q8_1_reuse(ctx, (const float *) sx_x->data,
            n_embd_sx, n_embd_sx, n_tokens * n_embd_sx, n_tokens * n_embd_sx,
            pad_embd_sx, n_tokens, 1, 1, stream);
    if (!q8_sx_x) {
        quantize_row_q8_1_cuda((const float *) sx_x->data, nullptr, q8_sx_x_buf, sx_wu->type,
                n_embd_sx, n_embd_sx, (int64_t) n_tokens * n_embd_sx, (int64_t) n_tokens * n_embd_sx,
                pad_embd_sx, n_tokens, 1, 1, stream);
        q8_sx_x = q8_sx_x_buf;
    }

    const int r_blks_per_row = (int) ((n_ff_routed + 31) / 32);
    const int n_r_blks_1     = rows_routed * r_blks_per_row;
    const int sx_blks_per_t1 = (int) ((n_ff_sx + 31) / 32);
    const int n_sx_blks_1    = n_tokens * sx_blks_per_t1;
    const float inv_cr       = clamp_routed > 0.0f ? 1.0f / clamp_routed : 0.0f;
    const float inv_cs       = sx.clamp_limit > 0.0f ? 1.0f / sx.clamp_limit : 0.0f;

    auto launch_ffn1 = [&](auto tag_r, auto tag_s, auto tag_q8) {
        constexpr ggml_type WTR = decltype(tag_r)::value;
        constexpr ggml_type WTS = decltype(tag_s)::value;
        constexpr bool WR_Q8    = decltype(tag_q8)::value;
        k_nemochonk_fused_ffn1<WTR, WTS, WR_Q8><<<(unsigned) (n_r_blks_1 + n_sx_blks_1), 128, 0, stream>>>(
                n_r_blks_1, r_blks_per_row,
                q8_act_routed, pad_embd_r / QK8_1,
                plan, act_ids_dev,
                glu_routed, (block_q8_1 *) q8_mid_routed, padded_ff_routed / QK8_1,
                (int) (n_embd_routed / QK8_1), (int) n_ff_routed, n_tokens,
                clamp_routed, inv_cr,
                sx_wu->data, q8_sx_x, pad_embd_sx / QK8_1,
                (block_q8_1 *) q8_sx_mid_buf, pad_ff_sx / QK8_1,
                (int) (n_embd_sx / QK8_1), (int) n_ff_sx, sx_blks_per_t1,
                sx.clamp_limit, inv_cs);
    };

    const bool r_mxfp4 = (routed_up_type == GGML_TYPE_MXFP4);
    const bool s_mxfp4 = (sx_wu->type == GGML_TYPE_MXFP4);
    const bool wr_q8   = !down_is_col_mxfp4;
    if (r_mxfp4 && !s_mxfp4 && !wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::false_type{});
    } else if (r_mxfp4 && !s_mxfp4 && wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::true_type{});
    } else if (r_mxfp4 && s_mxfp4 && !wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::false_type{});
    } else if (r_mxfp4 && s_mxfp4 && wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::true_type{});
    } else if (!r_mxfp4 && !s_mxfp4 && wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::true_type{});
    } else if (!r_mxfp4 && !s_mxfp4 && !wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::false_type{});
    } else if (!r_mxfp4 && s_mxfp4 && wr_q8) {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::true_type{});
    } else {
        launch_ffn1(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::false_type{});
    }

    const int r_blks_per_row2 = down_is_col_mxfp4 ? (int) (n_embd_routed >> 7) : (int) ((n_embd_routed + 15) / 16);
    const int n_r_blks_2      = rows_routed * r_blks_per_row2;
    const int sx_blks_per_t2  = (int) ((n_out_sx + 15) / 16);
    const int n_sx_blks_2     = n_tokens * sx_blks_per_t2;

    auto launch_ffn2 = [&](auto tag_sp, auto tag_rd, auto tag_sd) {
        constexpr bool SP         = decltype(tag_sp)::value;
        constexpr ggml_type WTRD  = decltype(tag_rd)::value;
        constexpr ggml_type WTSD  = decltype(tag_sd)::value;
        k_nemochonk_fused_ffn2<SP, WTRD, WTSD><<<(unsigned) (n_r_blks_2 + n_sx_blks_2), 128, 0, stream>>>(
                n_r_blks_2, r_blks_per_row2,
                glu_routed, (const block_q8_1 *) q8_mid_routed, padded_ff_routed / QK8_1,
                plan + 2 * rows_routed, down_routed,
                n_ff_routed, n_embd_routed, clamp_routed, inv_cr,
                sx_wd->data, (const block_q8_1 *) q8_sx_mid_buf, pad_ff_sx / QK8_1,
                (float *) sx.down->data, (int) (n_ff_sx / QK8_1), (int) n_out_sx, sx_blks_per_t2);
    };

    const bool rd_mxfp4 = (routed_dn_type == GGML_TYPE_MXFP4);
    const bool sd_mxfp4 = (sx_wd->type == GGML_TYPE_MXFP4);
    if (down_is_col_mxfp4 && !sd_mxfp4) {
        launch_ffn2(std::true_type{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else if (down_is_col_mxfp4 && sd_mxfp4) {
        launch_ffn2(std::true_type{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
    } else if (rd_mxfp4 && !sd_mxfp4) {
        launch_ffn2(std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else if (rd_mxfp4 && sd_mxfp4) {
        launch_ffn2(std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
    } else if (!rd_mxfp4 && !sd_mxfp4) {
        launch_ffn2(std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else {
        launch_ffn2(std::false_type{}, std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}, std::integral_constant<ggml_type, GGML_TYPE_MXFP4>{});
    }
}

// Single-launch fused router (F32/BF16/F16) + latent_down (Q8_0/MXFP4/BF16/F16) reading F32 xr once from L1/L2.
// Multi-token template T=1..8 reuses every loaded weight across all T tokens with zero Q8_1 quant launch.
template <ggml_type WT_GATE, ggml_type WT_LAT, int T>
static __global__ void __launch_bounds__(128, 2)
k_nemochonk_fused_router_latent(
        const int n_gate_blocks,
        const void * __restrict__ w_gate,
        float * __restrict__ dst_gate,
        const int n_gate,
        const void * __restrict__ w_lat,
        float * __restrict__ dst_lat,
        const int n_lat,
        const float * __restrict__ x,
        const int K) {
    const int bid  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if (bid < n_gate_blocks) {
        const int row = bid * 4 + wave;
        if (row >= n_gate) {
            return;
        }
        if constexpr (WT_GATE == GGML_TYPE_F32) {
            const float4 * wr4 = (const float4 *) ((const float *) w_gate + (int64_t) row * K);
            const int K4 = K >> 2;
            for (int c4 = lane; c4 < K4; c4 += 32) {
                const float4 wv = wr4[c4];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 xv = ((const float4 *) (x + (int64_t) t * K))[c4];
                    acc[t] = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc[t]))));
                }
            }
        } else if constexpr (WT_GATE == GGML_TYPE_BF16) {
            const uint2 * wr2 = (const uint2 *) ((const uint16_t *) w_gate + (int64_t) row * K);
            const int K4 = K >> 2;
            for (int c4 = lane; c4 < K4; c4 += 32) {
                const uint2 p = wr2[c4];
                const float w0 = __uint_as_float((p.x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float(p.x & 0xFFFF0000u);
                const float w2 = __uint_as_float((p.y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float(p.y & 0xFFFF0000u);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 xv = ((const float4 *) (x + (int64_t) t * K))[c4];
                    acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
                }
            }
        } else { // GGML_TYPE_F16
            const uint2 * wr2 = (const uint2 *) ((const half *) w_gate + (int64_t) row * K);
            const int K4 = K >> 2;
            for (int c4 = lane; c4 < K4; c4 += 32) {
                const uint2 p = wr2[c4];
                const float2 f0 = __half22float2(__builtin_bit_cast(half2, p.x));
                const float2 f1 = __half22float2(__builtin_bit_cast(half2, p.y));
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float4 xv = ((const float4 *) (x + (int64_t) t * K))[c4];
                    acc[t] = fmaf(f0.x, xv.x, fmaf(f0.y, xv.y, fmaf(f1.x, xv.z, fmaf(f1.y, xv.w, acc[t]))));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float s = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                dst_gate[(int64_t) t * n_gate + row] = s;
            }
        }
        return;
    }

    const int lbid = bid - n_gate_blocks;
    const int row  = lbid * 4 + wave;
    if (row >= n_lat) {
        return;
    }
    const int n_blks = K >> 5;
    if constexpr (WT_LAT == GGML_TYPE_Q8_0) {
        const block_q8_0 * wb = (const block_q8_0 *) w_lat + (int64_t) row * n_blks;
        // 8 lanes per Q8_0 block (4 elements/lane) -> 4 blocks per warp step
        const int g = lane & 7;
        for (int kb = lane >> 3; kb < n_blks; kb += 4) {
            const block_q8_0 * b = wb + kb;
            const float d = __half2float(b->d);
            const int q4  = get_int_b2(b->qs, g);
            const float w0 = d * (float) (int8_t) (q4 & 0xFF);
            const float w1 = d * (float) (int8_t) ((q4 >> 8) & 0xFF);
            const float w2 = d * (float) (int8_t) ((q4 >> 16) & 0xFF);
            const float w3 = d * (float) (int8_t) ((q4 >> 24) & 0xFF);
            const int c4 = kb * 8 + g;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = ((const float4 *) (x + (int64_t) t * K))[c4];
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
            }
        }
    } else if constexpr (WT_LAT == GGML_TYPE_MXFP4) {
        const block_mxfp4 * wb = (const block_mxfp4 *) w_lat + (int64_t) row * n_blks;
        // 4 lanes per MXFP4 block (8 elements/lane: 4 lo nibbles + 4 hi nibbles) -> 8 blocks per warp step
        const int g = lane & 3;
        for (int kb = lane >> 2; kb < n_blks; kb += 8) {
            const block_mxfp4 * b = wb + kb;
            const float d = nc_e8m0_to_f32(b->e) * 0.5f;
            const uint32_t q4 = (uint32_t) get_int_b1(b->qs, g);
            const float2 lo01 = nc_decode_mxfp4_pair_2x(q4 & 0xFu, (q4 >> 8) & 0xFu);
            const float2 lo23 = nc_decode_mxfp4_pair_2x((q4 >> 16) & 0xFu, (q4 >> 24) & 0xFu);
            const float2 hi01 = nc_decode_mxfp4_pair_2x((q4 >> 4) & 0xFu, (q4 >> 12) & 0xFu);
            const float2 hi23 = nc_decode_mxfp4_pair_2x((q4 >> 20) & 0xFu, (q4 >> 28) & 0xFu);
            const int c4_lo = kb * 8 + g;
            const int c4_hi = kb * 8 + 4 + g;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 * x4 = (const float4 *) (x + (int64_t) t * K);
                const float4 xlo = x4[c4_lo];
                const float4 xhi = x4[c4_hi];
                float dot = fmaf(lo01.x, xlo.x, fmaf(lo01.y, xlo.y, fmaf(lo23.x, xlo.z, lo23.y * xlo.w)));
                dot       = fmaf(hi01.x, xhi.x, fmaf(hi01.y, xhi.y, fmaf(hi23.x, xhi.z, fmaf(hi23.y, xhi.w, dot))));
                acc[t]    = fmaf(dot, d, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            dst_lat[(int64_t) t * n_lat + row] = s;
        }
    }
}

bool ggml_cuda_nemochonk_fused_router_latent_supported(
        const ggml_tensor * w0, const ggml_tensor * d0,
        const ggml_tensor * w1, const ggml_tensor * d1,
        const ggml_tensor * x) {
    if (!w0 || !d0 || !w1 || !d1 || !x) {
        return false;
    }
    const auto is_float_w = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_BF16 || t == GGML_TYPE_F16; };
    const auto is_quant_w = [](ggml_type t) { return t == GGML_TYPE_Q8_0 || t == GGML_TYPE_MXFP4; };
    const bool order_01 = is_float_w(w0->type) && is_quant_w(w1->type);
    const bool order_10 = is_float_w(w1->type) && is_quant_w(w0->type);
    if (!order_01 && !order_10) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[1] < 1 || x->ne[1] > MMVQ_MAX_BATCH_SIZE || x->ne[2] != 1 || x->ne[3] != 1 ||
            ((uintptr_t) x->data & 15) != 0) {
        return false;
    }
    if (w0->ne[0] != x->ne[0] || w1->ne[0] != x->ne[0] || (x->ne[0] % 32) != 0 ||
            w0->ne[2] != 1 || w0->ne[3] != 1 || w1->ne[2] != 1 || w1->ne[3] != 1 ||
            !ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) ||
            d0->type != GGML_TYPE_F32 || d1->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(d0) || !ggml_is_contiguous(d1)) {
        return false;
    }
    if (!w0->buffer || ggml_backend_buffer_is_host(w0->buffer) ||
            !w1->buffer || ggml_backend_buffer_is_host(w1->buffer)) {
        return false;
    }
    return true;
}

template <ggml_type WT_GATE, ggml_type WT_LAT>
static void nc_launch_fused_router_latent_t(
        const int n_gate_blocks, const int n_total_blocks,
        const void * w_gate, float * dst_gate, const int n_gate,
        const void * w_lat,  float * dst_lat,  const int n_lat,
        const float * x, const int K, const int T, cudaStream_t stream) {
    switch (T) {
        case 1: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 1><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 2: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 2><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 3: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 3><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 4: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 4><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 5: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 5><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 6: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 6><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 7: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 7><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        case 8: k_nemochonk_fused_router_latent<WT_GATE, WT_LAT, 8><<<(unsigned) n_total_blocks, 128, 0, stream>>>(n_gate_blocks, w_gate, dst_gate, n_gate, w_lat, dst_lat, n_lat, x, K); break;
        default: GGML_ABORT("unsupported T=%d in fused_router_latent", T);
    }
}

void ggml_cuda_nemochonk_fused_router_latent(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w0, ggml_tensor * d0,
        const ggml_tensor * w1, ggml_tensor * d1,
        const ggml_tensor * x) {
    const bool w0_is_float = (w0->type == GGML_TYPE_F32 || w0->type == GGML_TYPE_BF16 || w0->type == GGML_TYPE_F16);
    const ggml_tensor * wg = w0_is_float ? w0 : w1;
    ggml_tensor *       dg = w0_is_float ? d0 : d1;
    const ggml_tensor * wl = w0_is_float ? w1 : w0;
    ggml_tensor *       dl = w0_is_float ? d1 : d0;

    const int K = (int) x->ne[0];
    const int T = (int) x->ne[1];
    const int n_gate = (int) wg->ne[1];
    const int n_lat  = (int) wl->ne[1];
    const int n_gate_blocks = (n_gate + 3) / 4;
    const int n_lat_blocks  = (n_lat + 3) / 4;
    const int n_total       = n_gate_blocks + n_lat_blocks;
    cudaStream_t stream = ctx.stream();

    if (wg->type == GGML_TYPE_F32) {
        if (wl->type == GGML_TYPE_Q8_0) {
            nc_launch_fused_router_latent_t<GGML_TYPE_F32, GGML_TYPE_Q8_0>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        } else {
            nc_launch_fused_router_latent_t<GGML_TYPE_F32, GGML_TYPE_MXFP4>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        }
    } else if (wg->type == GGML_TYPE_BF16) {
        if (wl->type == GGML_TYPE_Q8_0) {
            nc_launch_fused_router_latent_t<GGML_TYPE_BF16, GGML_TYPE_Q8_0>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        } else {
            nc_launch_fused_router_latent_t<GGML_TYPE_BF16, GGML_TYPE_MXFP4>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        }
    } else {
        if (wl->type == GGML_TYPE_Q8_0) {
            nc_launch_fused_router_latent_t<GGML_TYPE_F16, GGML_TYPE_Q8_0>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        } else {
            nc_launch_fused_router_latent_t<GGML_TYPE_F16, GGML_TYPE_MXFP4>(n_gate_blocks, n_total, wg->data, (float *) dg->data, n_gate, wl->data, (float *) dl->data, n_lat, (const float *) x->data, K, T, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}
