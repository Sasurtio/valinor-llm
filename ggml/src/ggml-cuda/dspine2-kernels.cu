#include "dspine2-kernels.cuh"
#include "amd-lds-barrier.cuh"

#include <cfloat>
#include <cmath>
#include <cstdio>

namespace {

constexpr int DS2_WARP = 32;

__device__ __forceinline__ float ds2_sigmoid(float x) {
    x = fminf(fmaxf(x, -88.0f), 88.0f);
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ds2_silu(float x) {
    return x * ds2_sigmoid(x);
}

__device__ __forceinline__ float ds2_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(fminf(fmaxf(x, -88.0f), 20.0f)));
}

__device__ __forceinline__ float ds2_bf16_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}

__device__ __forceinline__ float ds2_f16_to_f32(uint16_t u) {
    __half h;
    *reinterpret_cast<uint16_t *>(&h) = u;
    return __half2float(h);
}

__device__ __forceinline__ float ds2_wave_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float ds2_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void ds2_wave_argmax(float & bv, int32_t & bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

// Load a single float element from a row of format ds2_fmt
__device__ __forceinline__ float ds2_load_elem(const void * row, int32_t fmt, int idx) {
    switch (fmt) {
        case GGML_CUDA_DS2_F32:
            return static_cast<const float *>(row)[idx];
        case GGML_CUDA_DS2_F16:
            return __half2float(static_cast<const half *>(row)[idx]);
        case GGML_CUDA_DS2_BF16:
            return ds2_bf16_to_f32(static_cast<const uint16_t *>(row)[idx]);
        case GGML_CUDA_DS2_Q8_0: {
            const block_q8_0 * blk = static_cast<const block_q8_0 *>(row) + (idx >> 5);
            return __half2float(blk->d) * (float) blk->qs[idx & 31];
        }
        case GGML_CUDA_DS2_Q4_0: {
            const block_q4_0 * blk = static_cast<const block_q4_0 *>(row) + (idx >> 5);
            const int j = idx & 31;
            const int q = (j < 16) ? ((blk->qs[j] & 0x0F) - 8) : ((blk->qs[j - 16] >> 4) - 8);
            return __half2float(blk->d) * (float) q;
        }
        default:
            return 0.0f;
    }
}

// Fast dot product of row (format fmt) with float vector x[K], distributed over 32 lanes
__device__ __forceinline__ float ds2_row_dot_f32_lane(const void * row, int32_t fmt, const float * __restrict__ x, int K, int lane) {
    float acc = 0.0f;
    if (fmt == GGML_CUDA_DS2_BF16) {
        const uint16_t * wp = static_cast<const uint16_t *>(row);
        if ((K & 3) == 0 && (((uintptr_t) wp) & 7u) == 0 && (((uintptr_t) x) & 15u) == 0) {
            const uint2 * wp2 = reinterpret_cast<const uint2 *>(wp);
            const float4 * x4 = reinterpret_cast<const float4 *>(x);
            const int n4 = K >> 2;
            for (int i = lane; i < n4; i += 32) {
                const uint2 u = wp2[i];
                const float4 xv = x4[i];
                acc = fmaf(__uint_as_float(u.x << 16),         xv.x, acc);
                acc = fmaf(__uint_as_float(u.x & 0xFFFF0000u), xv.y, acc);
                acc = fmaf(__uint_as_float(u.y << 16),         xv.z, acc);
                acc = fmaf(__uint_as_float(u.y & 0xFFFF0000u), xv.w, acc);
            }
        } else {
            for (int i = lane; i < K; i += 32) {
                acc = fmaf(ds2_bf16_to_f32(wp[i]), x[i], acc);
            }
        }
    } else if (fmt == GGML_CUDA_DS2_Q8_0) {
        const block_q8_0 * wb = static_cast<const block_q8_0 *>(row);
        const int nb = K >> 5;
        for (int b = lane; b < nb; b += 32) {
            const float d = __half2float(wb[b].d);
            const int8_t * qs = wb[b].qs;
            const float * xb = x + (b << 5);
            float bsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                bsum = fmaf((float) qs[j + 0], xb[j + 0], bsum);
                bsum = fmaf((float) qs[j + 1], xb[j + 1], bsum);
                bsum = fmaf((float) qs[j + 2], xb[j + 2], bsum);
                bsum = fmaf((float) qs[j + 3], xb[j + 3], bsum);
            }
            acc = fmaf(d, bsum, acc);
        }
    } else if (fmt == GGML_CUDA_DS2_F32) {
        const float * wp = static_cast<const float *>(row);
        if ((K & 3) == 0 && (((uintptr_t) wp) & 15u) == 0 && (((uintptr_t) x) & 15u) == 0) {
            const float4 * w4 = reinterpret_cast<const float4 *>(wp);
            const float4 * x4 = reinterpret_cast<const float4 *>(x);
            const int n4 = K >> 2;
            for (int i = lane; i < n4; i += 32) {
                const float4 wv = w4[i];
                const float4 xv = x4[i];
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
            }
        } else {
            for (int i = lane; i < K; i += 32) {
                acc = fmaf(wp[i], x[i], acc);
            }
        }
    } else if (fmt == GGML_CUDA_DS2_F16) {
        const half * wp = static_cast<const half *>(row);
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(__half2float(wp[i]), x[i], acc);
        }
    } else if (fmt == GGML_CUDA_DS2_Q4_0) {
        const block_q4_0 * wb = static_cast<const block_q4_0 *>(row);
        const int nb = K >> 5;
        for (int b = lane; b < nb; b += 32) {
            const float d = __half2float(wb[b].d);
            const uint8_t * qs = wb[b].qs;
            const float * xb = x + (b << 5);
            float bsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = qs[j];
                bsum = fmaf((float) ((int) (byte & 0x0F) - 8), xb[j], bsum);
                bsum = fmaf((float) ((int) (byte >> 4)   - 8), xb[j + 16], bsum);
            }
            acc = fmaf(d, bsum, acc);
        }
    }
    return ds2_wave_sum(acc);
}

// Multi-token linear kernel (1 <= M <= 7): 1 Wave32 per output row, reads weight row ONCE across all M tokens.
template <int MAX_M, int FMT>
__launch_bounds__(256)
static __global__ void ds2_linear_m_kernel(
        const float * __restrict__ x,
        const char * __restrict__ w, size_t w_row_bytes,
        const float * __restrict__ bias,
        const float * __restrict__ row_scale,
        float out_scale,
        float * __restrict__ y,
        int M, int K, int N, bool silu_out, bool add_to_y) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wave;
    if (n >= N) {
        return;
    }
    const char * wrow = w + (size_t) n * w_row_bytes;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if constexpr (FMT == GGML_CUDA_DS2_BF16) {
        const uint2 * wp2 = reinterpret_cast<const uint2 *>(wrow);
        const int n4 = K >> 2;
        if ((K & 3) == 0 && (((uintptr_t) wrow) & 7u) == 0 && (((uintptr_t) x) & 15u) == 0) {
            for (int i = lane; i < n4; i += 32) {
                const uint2 u = wp2[i];
                const float w0 = __uint_as_float(u.x << 16);
                const float w1 = __uint_as_float(u.x & 0xFFFF0000u);
                const float w2 = __uint_as_float(u.y << 16);
                const float w3 = __uint_as_float(u.y & 0xFFFF0000u);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4 xv = reinterpret_cast<const float4 *>(x + (size_t) m * K)[i];
                        acc[m] = fmaf(w0, xv.x, acc[m]);
                        acc[m] = fmaf(w1, xv.y, acc[m]);
                        acc[m] = fmaf(w2, xv.z, acc[m]);
                        acc[m] = fmaf(w3, xv.w, acc[m]);
                    }
                }
            }
        } else {
            const uint16_t * wp = reinterpret_cast<const uint16_t *>(wrow);
            for (int i = lane; i < K; i += 32) {
                const float wv = ds2_bf16_to_f32(wp[i]);
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) acc[m] = fmaf(wv, x[(size_t) m * K + i], acc[m]);
                }
            }
        }
    } else if constexpr (FMT == GGML_CUDA_DS2_Q8_0) {
        const block_q8_0 * wb = reinterpret_cast<const block_q8_0 *>(wrow);
        const int nb = K >> 5;
        for (int b = lane; b < nb; b += 32) {
            const float d = __half2float(wb[b].d);
            const int8_t * qs = wb[b].qs;
            float bsum[MAX_M];
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.0f;
            for (int j = 0; j < 32; j += 4) {
                const float q0 = (float) qs[j + 0];
                const float q1 = (float) qs[j + 1];
                const float q2 = (float) qs[j + 2];
                const float q3 = (float) qs[j + 3];
                const int col = (b << 5) + j;
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float * xm = x + (size_t) m * K + col;
                        bsum[m] = fmaf(q0, xm[0], bsum[m]);
                        bsum[m] = fmaf(q1, xm[1], bsum[m]);
                        bsum[m] = fmaf(q2, xm[2], bsum[m]);
                        bsum[m] = fmaf(q3, xm[3], bsum[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(d, bsum[m], acc[m]);
            }
        }
    } else if constexpr (FMT == GGML_CUDA_DS2_F32) {
        const float * wp = reinterpret_cast<const float *>(wrow);
        if ((K & 3) == 0 && (((uintptr_t) wrow) & 15u) == 0 && (((uintptr_t) x) & 15u) == 0) {
            const float4 * w4 = reinterpret_cast<const float4 *>(wp);
            const int n4 = K >> 2;
            for (int i = lane; i < n4; i += 32) {
                const float4 wv = w4[i];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) {
                        const float4 xv = reinterpret_cast<const float4 *>(x + (size_t) m * K)[i];
                        acc[m] = fmaf(wv.x, xv.x, acc[m]);
                        acc[m] = fmaf(wv.y, xv.y, acc[m]);
                        acc[m] = fmaf(wv.z, xv.z, acc[m]);
                        acc[m] = fmaf(wv.w, xv.w, acc[m]);
                    }
                }
            }
        } else {
            for (int i = lane; i < K; i += 32) {
                const float wv = wp[i];
#pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < M) acc[m] = fmaf(wv, x[(size_t) m * K + i], acc[m]);
                }
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float wv = ds2_load_elem(wrow, FMT, i);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) acc[m] = fmaf(wv, x[(size_t) m * K + i], acc[m]);
            }
        }
    }

    const float sc = (row_scale ? row_scale[n] : 1.0f) * out_scale;
    const float bv = bias ? bias[n] : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = ds2_wave_sum(acc[m]) * sc + bv;
            if (silu_out) v = ds2_silu(v);
            float * dst = y + (size_t) m * N + n;
            *dst = add_to_y ? (*dst + v) : v;
        }
    }
}

// Quantize activation matrix x[M, K] into ds2_q8_1_blk[M, K/32] using 1 Wave32 per 32-elem block (zero LDS).
__launch_bounds__(256)
static __global__ void ds2_quantize_q8_1_kernel(
        const float * __restrict__ x, ds2_q8_1_blk * __restrict__ out, int M, int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int b = blockIdx.x * 8 + wave;
    const int m = blockIdx.y;
    if (m >= M || b >= nb) return;

    const float v = x[(size_t) m * K + (b << 5) + lane];
    const float amax = ds2_wave_max(fabsf(v));
    const float sum  = ds2_wave_sum(v);
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t qv = max(-127, min(127, __float2int_rn(v * inv_d))) & 0xFF;

    const int32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, qv, 1, 32);
    const int32_t q2 = __shfl_xor_sync(0xFFFFFFFFu, qv, 2, 32);
    const int32_t q3 = __shfl_xor_sync(0xFFFFFFFFu, qv, 3, 32);
    ds2_q8_1_blk & dst = out[(size_t) m * nb + b];
    if ((lane & 3) == 0) {
        dst.q[lane >> 2] = qv | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) {
        dst.d = d;
        dst.s = sum;
    }
}

// Fast RDNA3 dp4a multi-token linear kernel for Q8_0 and Q4_0 weights (reads weight row ONCE across M tokens).
template <int MAX_M, int FMT>
__launch_bounds__(256)
static __global__ void ds2_linear_dp4a_kernel(
        const ds2_q8_1_blk * __restrict__ x_q8,
        const char * __restrict__ w, size_t w_row_bytes,
        const float * __restrict__ bias,
        const float * __restrict__ row_scale,
        float out_scale,
        float * __restrict__ y,
        int M, int K, int N, bool silu_out, bool add_to_y) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wave;
    if (n >= N) return;

    const char * wrow = w + (size_t) n * w_row_bytes;
    const int nb = K >> 5;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if constexpr (FMT == GGML_CUDA_DS2_Q8_0) {
        const block_q8_0 * wb = reinterpret_cast<const block_q8_0 *>(wrow);
        for (int b = lane; b < nb; b += 32) {
            const float d_w = __half2float(wb[b].d);
            const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(wb[b].qs);
            int32_t wq[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                wq[j] = (int32_t) ((uint32_t) wp16[2 * j] | ((uint32_t) wp16[2 * j + 1] << 16));
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const ds2_q8_1_blk & xb = x_q8[(size_t) m * nb + b];
                    int32_t idot = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        idot = ggml_cuda_dp4a(wq[j], xb.q[j], idot);
                    }
                    acc[m] = fmaf(d_w * xb.d, (float) idot, acc[m]);
                }
            }
        }
    } else if constexpr (FMT == GGML_CUDA_DS2_Q4_0) {
        const block_q4_0 * wb = reinterpret_cast<const block_q4_0 *>(wrow);
        for (int b = lane; b < nb; b += 32) {
            const float d_w = __half2float(wb[b].d);
            const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(wb[b].qs);
            int32_t lo[4], hi[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = (uint32_t) wp16[2 * j] | ((uint32_t) wp16[2 * j + 1] << 16);
                lo[j] = (int32_t) (raw & 0x0F0F0F0Fu);
                hi[j] = (int32_t) ((raw >> 4) & 0x0F0F0F0Fu);
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const ds2_q8_1_blk & xb = x_q8[(size_t) m * nb + b];
                    int32_t idot = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        idot = ggml_cuda_dp4a(lo[j], xb.q[j],     idot);
                        idot = ggml_cuda_dp4a(hi[j], xb.q[j + 4], idot);
                    }
                    acc[m] = fmaf(d_w, fmaf(xb.d, (float) idot, -8.0f * xb.s), acc[m]);
                }
            }
        }
    }

    const float sc = (row_scale ? row_scale[n] : 1.0f) * out_scale;
    const float bv = bias ? bias[n] : 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = ds2_wave_sum(acc[m]) * sc + bv;
            if (silu_out) v = ds2_silu(v);
            float * dst = y + (size_t) m * N + n;
            *dst = add_to_y ? (*dst + v) : v;
        }
    }
}

// One-time GPU quantizer to Q4_0 for optional Pass-1 lm_head compression (head_q4 != 0).
__launch_bounds__(256)
static __global__ void ds2_quantize_rows_q4_0_kernel(
        const char * __restrict__ src, int32_t src_fmt, size_t src_row_bytes,
        block_q4_0 * __restrict__ dst, int rows, int K) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = K >> 5;
    const int b = blockIdx.x * 8 + wave;
    const int r = blockIdx.y;
    if (r >= rows || b >= nb) return;

    const float v = ds2_load_elem(src + (size_t) r * src_row_bytes, src_fmt, (b << 5) + lane);
    const float amax = ds2_wave_max(fabsf(v));
    const float d = (amax > 0.0f) ? (amax / 7.5f) : 0.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(0, min(15, __float2int_rn(v * inv_d) + 8));
    const int q_hi = __shfl_xor_sync(0xFFFFFFFFu, q, 16, 32);

    block_q4_0 & out_b = dst[(size_t) r * nb + b];
    if (lane == 0) out_b.d = __float2half(d);
    if (lane < 16) out_b.qs[lane] = (uint8_t) (q | (q_hi << 4));
}

__launch_bounds__(256)
static __global__ void ds2_gather_rows_f32_kernel(
        const char * __restrict__ table, int32_t fmt, size_t row_bytes, int H,
        const int32_t * __restrict__ ids, int n_ids, float * __restrict__ dst) {
    const int i = blockIdx.x;
    if (i >= n_ids) return;
    const int id = ids[i];
    const char * src = table + (size_t) id * row_bytes;
    float * out = dst + (size_t) i * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        out[d] = ds2_load_elem(src, fmt, d);
    }
}

__launch_bounds__(256)
static __global__ void ds2_gather_rows_same_fmt_kernel(
        const char * __restrict__ table, size_t row_bytes,
        const int32_t * __restrict__ ids, int n_ids, char * __restrict__ dst) {
    const int i = blockIdx.x;
    if (i >= n_ids) return;
    const int id = ids[i];
    const char * src = table + (size_t) id * row_bytes;
    char * out = dst + (size_t) i * row_bytes;
    const size_t n4 = row_bytes / 4;
    for (size_t j = threadIdx.x; j < n4; j += blockDim.x) {
        reinterpret_cast<uint32_t *>(out)[j] = reinterpret_cast<const uint32_t *>(src)[j];
    }
    for (size_t j = n4 * 4 + threadIdx.x; j < row_bytes; j += blockDim.x) {
        out[j] = src[j];
    }
}

__launch_bounds__(256)
static __global__ void ds2_rmsnorm_kernel(
        const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
        int M, int H, float eps, bool one_plus_w, const int32_t * __restrict__ valid_flag, bool mask_by_valid) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float * xm = x + (size_t) m * H;
    float * ym = y + (size_t) m * H;
    if (mask_by_valid && valid_flag && *valid_flag == 0) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) ym[i] = 0.0f;
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xm[i];
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float) H + eps);
    }
    ggml_lds_barrier();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float wv = one_plus_w ? (1.0f + w[i]) : w[i];
        ym[i] = xm[i] * inv * wv;
    }
}

__launch_bounds__(256)
static __global__ void ds2_rmsnorm_mul_sigmoid_kernel(
        const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
        float * __restrict__ y, int M, int G, int D, float eps) {
    const int idx = blockIdx.x;
    if (idx >= M * G) return;
    const int m = idx / G;
    const int g = idx % G;
    const float * xg = x + ((size_t) g * M + m) * D; // input layout from GDN: [G, M, D]
    const float * zg = z + ((size_t) m * G + g) * D; // z layout: [M, G, D]
    float * yg       = y + ((size_t) m * G + g) * D; // output layout: [M, G, D]
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xg[i];
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float) D + eps);
    }
    ggml_lds_barrier();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yg[i] = (xg[i] * inv * w[i]) * ds2_sigmoid(zg[i]);
    }
}

__launch_bounds__(256)
static __global__ void ds2_aux_concat_norm_kernel(
        const float * __restrict__ aux_prev,
        const float * __restrict__ n0, const float * __restrict__ n1, const float * __restrict__ n2,
        const float * __restrict__ n3, const float * __restrict__ n4,
        float * __restrict__ out_cat, int H, float eps, int32_t valid_prev) {
    const int t = blockIdx.x;
    const float * xm = aux_prev + (size_t) t * H;
    float * ym = out_cat + (size_t) t * H;
    if (!valid_prev) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) ym[i] = 0.0f;
        return;
    }
    const float * nw = (t == 0) ? n0 : (t == 1) ? n1 : (t == 2) ? n2 : (t == 3) ? n3 : n4;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xm[i];
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float) H + eps);
    }
    ggml_lds_barrier();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) ym[i] = xm[i] * inv * nw[i];
}

__launch_bounds__(256)
static __global__ void ds2_taps6_build_kernel(
        const float * __restrict__ aux_prev, const float * __restrict__ h_prev,
        float * __restrict__ taps6, int H, int32_t valid_prev) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = 6 * H;
    if (i >= tot) return;
    if (!valid_prev) {
        taps6[i] = 0.0f;
        return;
    }
    taps6[i] = (i < 5 * H) ? aux_prev[i] : h_prev[i - 5 * H];
}

__launch_bounds__(256)
static __global__ void ds2_ctx5_combine_norm_kernel(
        const float * __restrict__ base_ctx, const float * __restrict__ taps6,
        const float * __restrict__ fusion_w, const float * __restrict__ ctx_norm_w,
        float * __restrict__ ctx5_n, int n_layers, int H, float eps) {
    const int li = blockIdx.x;
    if (li >= n_layers) return;
    float p[6];
    float mx = -FLT_MAX;
    for (int t = 0; t < 6; ++t) {
        const float v = fusion_w[li * 6 + t];
        mx = fmaxf(mx, v);
    }
    float sm = 0.0f;
    for (int t = 0; t < 6; ++t) {
        p[t] = expf(fusion_w[li * 6 + t] - mx);
        sm += p[t];
    }
    const float inv_s = 1.0f / fmaxf(sm, 1e-30f);
    for (int t = 0; t < 6; ++t) p[t] *= inv_s;

    float * ym = ctx5_n + (size_t) li * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = base_ctx[i];
        for (int t = 0; t < 6; ++t) v = fmaf(p[t], taps6[(size_t) t * H + i], v);
        ym[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = rsqrtf(tot / (float) H + eps);
    }
    ggml_lds_barrier();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        ym[i] = ym[i] * inv * ctx_norm_w[i];
    }
}

__launch_bounds__(256)
static __global__ void ds2_concat2_kernel(
        const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out,
        int M, int Da, int Db) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int D = Da + Db;
    if (i >= M * D) return;
    const int m = i / D;
    const int c = i % D;
    out[i] = (c < Da) ? a[(size_t) m * Da + c] : b[(size_t) m * Db + (c - Da)];
}

__launch_bounds__(256)
static __global__ void ds2_concat3_kernel(
        const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ c_in,
        float * __restrict__ out, int M, int Da, int Db, int Dc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int D = Da + Db + Dc;
    if (i >= M * D) return;
    const int m = i / D;
    const int c = i % D;
    if (c < Da) out[i] = a[(size_t) m * Da + c];
    else if (c < Da + Db) out[i] = b[(size_t) m * Db + (c - Da)];
    else out[i] = c_in[(size_t) m * Dc + (c - Da - Db)];
}

__launch_bounds__(256)
static __global__ void ds2_add_kernel(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

__launch_bounds__(256)
static __global__ void ds2_sub_kernel(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] - b[i];
}

__launch_bounds__(256)
static __global__ void ds2_silu_mul_kernel(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = ds2_silu(g[i]) * u[i];
}

__launch_bounds__(256)
static __global__ void ds2_add_scale_kernel(const float * __restrict__ x, const float * __restrict__ d, float sc, float * __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i] + sc * d[i];
}

// tail_delta[s, h] = sum_r si_lat[s, r] * si_up[s, r, h]
// GGUF layout of slot_init.up.weight: numpy (6, rank=512, H=2048) -> ggml ne=(2048, 512, 6), so [s, r, h] contiguous!
__launch_bounds__(256)
static __global__ void ds2_slot_init_up_kernel(
        const float * __restrict__ si_lat, const char * __restrict__ si_up, int32_t fmt, size_t row_bytes,
        float * __restrict__ tail_delta, int n_snd, int rank, int H) {
    const int s = blockIdx.y;
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_snd || h >= H) return;
    const float * lr = si_lat + (size_t) s * rank;
    const char * base = si_up + (size_t) s * rank * row_bytes;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float wv = ds2_load_elem(base + (size_t) r * row_bytes, fmt, h);
        acc = fmaf(lr[r], wv, acc);
    }
    tail_delta[(size_t) s * H + h] = acc;
}

__launch_bounds__(256)
static __global__ void ds2_entry_assemble_kernel(
        const float * __restrict__ raw_ea, const float * __restrict__ mtp_delta,
        const char * __restrict__ slot_embed, int32_t se_fmt, size_t se_row_bytes,
        const float * __restrict__ tail_delta, const float * __restrict__ ctx0,
        float * __restrict__ h_out, int B, int H, int32_t valid_prev) {
    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = raw_ea[i];
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = sqrtf(fmaxf(tot / (float) H, 1e-6f));
    }
    ggml_lds_barrier();
    const float anc_rms = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float c0 = valid_prev ? ctx0[i] : 0.0f;
        h_out[i] = (valid_prev ? (raw_ea[i] + mtp_delta[i]) : raw_ea[i]) + c0;
        for (int s = 1; s < B; ++s) {
            const float se = ds2_load_elem(slot_embed + (size_t) (s - 1) * se_row_bytes, se_fmt, i);
            const float td = valid_prev ? tail_delta[(size_t) (s - 1) * H + i] : 0.0f;
            h_out[(size_t) s * H + i] = anc_rms * (se + td) + c0;
        }
    }
}

__launch_bounds__(256)
static __global__ void ds2_dflash_conv2_prep_kernel(
        const float * __restrict__ hn, const float * __restrict__ base_k, const float * __restrict__ dyn_c,
        const float * __restrict__ q_steer,
        float * __restrict__ hn_conv, float * __restrict__ h_q_in, float * __restrict__ h_kv_in,
        int B, int H, int group_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * H) return;
    const int s = i / H;
    const int d = i % H;
    const int ng = H / group_size;
    const int g = d / group_size;
    const float * cs = dyn_c + (size_t) s * (4 * ng);
    const float b0 = base_k[d];
    const float b1 = base_k[H + d];
    float v = (b0 + cs[g]) * hn[i];
    if (s > 0) {
        v = fmaf(b1 + cs[ng + g], hn[(size_t) (s - 1) * H + d], v);
    }
    hn_conv[i] = v;
    if (q_steer) {
        const float qs = q_steer[i];
        h_q_in[i]  = v + qs;
        h_kv_in[i] = fmaf(0.5f, qs, v);
    } else {
        h_q_in[i]  = v;
        h_kv_in[i] = v;
    }
}

__launch_bounds__(256)
static __global__ void ds2_dflash_conv2_finish_kernel(
        const float * __restrict__ sub, const float * __restrict__ dyn_c, const float * __restrict__ base_k,
        const float * __restrict__ resid, float * __restrict__ out,
        int B, int H, int group_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * H) return;
    const int s = i / H;
    const int d = i % H;
    const int ng = H / group_size;
    const int g = d / group_size;
    const float * cs = dyn_c + (size_t) s * (4 * ng);
    const float b0 = base_k[2 * H + d];
    const float b1 = base_k[3 * H + d];
    float delta = (b0 + cs[2 * ng + g]) * sub[i];
    if (s > 0) {
        delta = fmaf(b1 + cs[3 * ng + g], sub[(size_t) (s - 1) * H + d], delta);
    }
    out[i] = resid[i] + delta;
}

// QSA Q/K prep: deinterleave [q(hd), gate(hd)] per head, Gemma 1+w RMSNorm, partial NeoX split-half RoPE,
// 1+q_scale, sigmoid(gate). One Wave32 per (s, head) for hd=256 (8 floats per lane).
__launch_bounds__(256)
static __global__ void ds2_qsa_qkv_prep_kernel(
        const float * __restrict__ q_raw, const float * __restrict__ k_pre,
        const float * __restrict__ q_norm_w, const float * __restrict__ k_norm_w,
        const float * __restrict__ q_scale_w,
        float * __restrict__ q_fin, float * __restrict__ q_gate_sig, float * __restrict__ k_blk,
        int B, int n_qh, int n_kvh, int hd, int rot_dim, int64_t anc_pos,
        float rope_theta, float eps) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int task = blockIdx.x * 8 + wave;
    const int n_q_tasks = B * n_qh;
    const int n_tot = n_q_tasks + B * n_kvh;
    if (task >= n_tot) return;

    const bool is_q = task < n_q_tasks;
    const int idx = is_q ? task : (task - n_q_tasks);
    const int nh  = is_q ? n_qh : n_kvh;
    const int s   = idx / nh;
    const int h   = idx % nh;
    const int64_t pos = anc_pos + s;

    const float * src = is_q
        ? (q_raw + ((size_t) s * n_qh + h) * (2 * hd))
        : (k_pre + ((size_t) s * n_kvh + h) * hd);
    const float * nw = is_q ? q_norm_w : k_norm_w;

    float v[8]; // hd == 256 -> 32 * 8
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        const float val = (d < hd) ? src[d] : 0.0f;
        v[j] = val;
        ss = fmaf(val, val, ss);
    }
    ss = ds2_wave_sum(ss);
    const float inv = rsqrtf(ss / (float) hd + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        v[j] = (d < hd) ? (v[j] * inv * (1.0f + nw[d])) : 0.0f;
    }

    // Partial NeoX split-half RoPE on first rot_dim (=64): v[0] is d=lane in 0..31, v[1] is d=32+lane in 32..63
    if (rot_dim == 64 && lane < 32) {
        const float inv_freq = 1.0f / powf(rope_theta, (float) (2 * lane) / (float) rot_dim);
        const float ang = (float) pos * inv_freq;
        float sv, cv;
        sincosf(ang, &sv, &cv);
        const float x1 = v[0];
        const float x2 = v[1];
        v[0] = x1 * cv - x2 * sv;
        v[1] = x2 * cv + x1 * sv;
    }

    if (is_q) {
        float * q_dst = q_fin + ((size_t) h * B + s) * hd;
        float * g_dst = q_gate_sig + ((size_t) s * n_qh + h) * hd;
        const float * qs = q_scale_w + (size_t) h * hd;
        const float * gsrc = src + hd;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) {
                q_dst[d] = v[j] * (1.0f + qs[d]);
                g_dst[d] = ds2_sigmoid(gsrc[d]);
            }
        }
    } else {
        float * k_dst = k_blk + ((size_t) h * B + s) * hd;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) k_dst[d] = v[j];
        }
    }
}

// Normalized Sylvester FWHT in-place on a single head vector of size N (64, 128, or 256) using 1 Wave32.
template <int N>
__device__ __forceinline__ void ds2_fwht_wave(float * r, int lane, float scale) {
    constexpr int el = N / 32;
#pragma unroll
    for (int i = 0; i < el; ++i) r[i] *= scale;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < el; ++j) {
            const float val = r[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFFu, val, h, 32);
            r[j] = (lane & h) == 0 ? (val + val2) : (val2 - val);
        }
    }
#pragma unroll
    for (int h = 32; h < N; h *= 2) {
        const int step = h / 32;
#pragma unroll
        for (int j = 0; j < el; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = r[j + k];
                const float y = r[j + k + step];
                r[j + k]        = x + y;
                r[j + k + step] = x - y;
            }
        }
    }
}

// Coalesced Q8_0 wave dot/load helpers for hd=256 (8 blocks of 32 bytes/lane):
// All 32 lanes read the same block_q8_0 scale (uniform) and contiguous qs[lane].
__device__ __forceinline__ float ds2_q8_row_dot_hd256(const char * row, const float * qr, int lane) {
    const block_q8_0 * b = reinterpret_cast<const block_q8_0 *>(row);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float d = __half2float(b[j].d);
        dot = fmaf(qr[j] * d, (float) b[j].qs[lane], dot);
    }
    return dot;
}

__device__ __forceinline__ void ds2_q8_row_accum_hd256(const char * row, float p, float alpha, float * acc, int lane) {
    const block_q8_0 * b = reinterpret_cast<const block_q8_0 *>(row);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float pd = p * __half2float(b[j].d);
        acc[j] = fmaf(pd, (float) b[j].qs[lane], acc[j] * alpha);
    }
}

// Split-K prefix attention partial kernel (when split_buf != nullptr and n_splits > 1).
// split_buf layout: [n_qh * B * n_splits * (2 + 256)] floats:
//   per (qh, s, sp): [m, l, acc_pre[0..255]]
__launch_bounds__(32)
static __global__ void ds2_qsa_attn_split_kernel(
        const float * __restrict__ q_fin,
        ggml_cuda_dspine2_kv_desc kv,
        const int32_t * __restrict__ sel_slots,
        const int32_t * __restrict__ sel_cnt,
        int k_sel_cap,
        float * __restrict__ split_buf,
        int B, int n_qh, int n_kvh_total, int hd, float scale, int n_splits) {
    const int qh = blockIdx.x;
    const int s  = blockIdx.y;
    const int sp = blockIdx.z;
    const int lane = threadIdx.x;
    const int g_per_kv = n_qh / n_kvh_total;
    const int kvh_g = qh / g_per_kv;

    const bool use_peer = (kv.peer_k_data != nullptr && kvh_g >= kv.n_kvh);
    const int kvh_l = use_peer ? (kvh_g - kv.n_kvh) : kvh_g;
    const char * k_pool = static_cast<const char *>(use_peer ? kv.peer_k_data : kv.k_data);
    const char * v_pool = static_cast<const char *>(use_peer ? kv.peer_v_data : kv.v_data);
    const size_t k_head_bytes = kv.k_row_bytes / (size_t) kv.n_kvh;
    const size_t v_head_bytes = kv.v_row_bytes / (size_t) kv.n_kvh;

    const int cnt = sel_cnt ? min(k_sel_cap, max(*sel_cnt, 0)) : 0;
    const int per = (cnt + n_splits - 1) / n_splits;
    const int i0 = sp * per;
    const int i1 = min(cnt, i0 + per);

    float * out_p = split_buf + (((size_t) qh * B + s) * n_splits + sp) * (2 + 256);
    if (i0 >= i1) {
        if (lane == 0) {
            out_p[0] = -FLT_MAX;
            out_p[1] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) out_p[2 + j * 32 + lane] = 0.0f;
        return;
    }

    const float * q_ptr = q_fin + ((size_t) qh * B + s) * hd;
    float qr_rot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qr_rot[j] = q_ptr[j * 32 + lane];
    if (kv.n_rot_k == 256) {
        ds2_fwht_wave<256>(qr_rot, lane, 1.0f / 16.0f);
    } else if (kv.n_rot_k == 128) {
        ds2_fwht_wave<128>(qr_rot, lane, 1.0f / sqrtf(128.0f));
        ds2_fwht_wave<128>(qr_rot + 4, lane, 1.0f / sqrtf(128.0f));
    } else if (kv.n_rot_k == 64) {
#pragma unroll
        for (int c = 0; c < 4; ++c) ds2_fwht_wave<64>(qr_rot + c * 2, lane, 0.125f);
    }

    float acc_pre[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc_pre[j] = 0.0f;
    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const bool fast_k_q8 = (kv.k_type == GGML_CUDA_DS2_Q8_0 && hd == 256);
    const bool fast_v_q8 = (kv.v_type == GGML_CUDA_DS2_Q8_0 && hd == 256);
    for (int i = i0; i < i1; ++i) {
        const int32_t slot = sel_slots[i];
        if (slot < 0 || slot >= kv.n_cells) continue;
        const int32_t r_idx = (use_peer && kv.peer_dev == -2) ? i : slot;
        const char * k_row = k_pool + (size_t) r_idx * kv.k_row_bytes + (size_t) kvh_l * k_head_bytes;
        const char * v_row = v_pool + (size_t) r_idx * kv.v_row_bytes + (size_t) kvh_l * v_head_bytes;
        float dot = 0.0f;
        if (fast_k_q8) {
            dot = ds2_q8_row_dot_hd256(k_row, qr_rot, lane);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qr_rot[j], ds2_load_elem(k_row, kv.k_type, j * 32 + lane), dot);
        }
        const float sc = ds2_wave_sum(dot) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(sc - m_new);
        l_run = l_run * alpha + p;
        if (fast_v_q8) {
            ds2_q8_row_accum_hd256(v_row, p, alpha, acc_pre, lane);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc_pre[j] = fmaf(p, ds2_load_elem(v_row, kv.v_type, j * 32 + lane), acc_pre[j] * alpha);
        }
        m_run = m_new;
    }
    if (lane == 0) {
        out_p[0] = m_run;
        out_p[1] = l_run;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) out_p[2 + j * 32 + lane] = acc_pre[j];
}

__launch_bounds__(32)
static __global__ void ds2_qsa_attn_merge_kernel(
        const float * __restrict__ q_fin,
        const float * __restrict__ q_gate_sig,
        const float * __restrict__ k_blk,
        const float * __restrict__ v_blk,
        const float * __restrict__ sink_logits,
        int n_rot_v,
        const float * __restrict__ split_buf,
        float * __restrict__ ao_heads,
        float * __restrict__ qsa_stats,
        int B, int n_qh, int n_kvh_total, int hd, float scale, int n_splits) {
    const int qh = blockIdx.x;
    const int s  = blockIdx.y;
    const int lane = threadIdx.x;
    const int g_per_kv = n_qh / n_kvh_total;
    const int kvh_g = qh / g_per_kv;

    float acc_pre[8];
    float acc_blk[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc_pre[j] = 0.0f; acc_blk[j] = 0.0f; }
    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const float * sp_base = split_buf + ((size_t) qh * B + s) * n_splits * (2 + 256);
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * p_in = sp_base + (size_t) sp * (2 + 256);
        const float m_s = p_in[0];
        const float l_s = p_in[1];
        if (l_s <= 0.0f || m_s == -FLT_MAX) continue;
        const float m_new = fmaxf(m_run, m_s);
        const float a_run = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float a_s   = expf(m_s - m_new);
        l_run = l_run * a_run + l_s * a_s;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_pre[j] = fmaf(a_s, p_in[2 + j * 32 + lane], acc_pre[j] * a_run);
        }
        m_run = m_new;
    }

    // 2. Causal in-block K/V (0..s) — unrotated
    const float * q_ptr = q_fin + ((size_t) qh * B + s) * hd;
    float qr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) qr[j] = q_ptr[j * 32 + lane];
    const float * kb_h = k_blk + (size_t) kvh_g * B * hd;
    for (int t = 0; t <= s; ++t) {
        const float * kt = kb_h + (size_t) t * hd;
        const float * vt = v_blk + ((size_t) t * n_kvh_total + kvh_g) * hd;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], kt[j * 32 + lane], dot);
        const float sc = ds2_wave_sum(dot) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(sc - m_new);
        l_run = l_run * alpha + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_pre[j] *= alpha;
            acc_blk[j] = fmaf(p, vt[j * 32 + lane], acc_blk[j] * alpha);
        }
        m_run = m_new;
    }

    if (n_rot_v == 256) {
        ds2_fwht_wave<256>(acc_pre, lane, 1.0f / 16.0f);
    } else if (n_rot_v == 128) {
        ds2_fwht_wave<128>(acc_pre, lane, 1.0f / sqrtf(128.0f));
        ds2_fwht_wave<128>(acc_pre + 4, lane, 1.0f / sqrtf(128.0f));
    } else if (n_rot_v == 64) {
#pragma unroll
        for (int c = 0; c < 4; ++c) ds2_fwht_wave<64>(acc_pre + c * 2, lane, 0.125f);
    }

    const float s_sink = sink_logits[qh];
    const float lse_kv = m_run + logf(fmaxf(l_run, 1e-30f));
    const float p_sink = ds2_sigmoid(s_sink - lse_kv);
    const float m_all = fmaxf(lse_kv, s_sink);
    const float lse_all = m_all + logf(expf(lse_kv - m_all) + expf(s_sink - m_all));
    const float norm_inv = expf(m_run - lse_all);

    float * ao_dst = ao_heads + ((size_t) s * n_qh + qh) * hd;
    const float * gs_ptr = q_gate_sig + ((size_t) s * n_qh + qh) * hd;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        ao_dst[d] = (acc_pre[j] + acc_blk[j]) * norm_inv * gs_ptr[d];
    }
    if (lane == 0) {
        float * st = qsa_stats + (size_t) s * (2 * n_qh);
        st[qh] = p_sink;
        st[n_qh + qh] = 2.0f * ds2_sigmoid(0.2f * lse_kv) - 1.0f;
    }
}

// QSA prefix + causal in-block attention with learned sink_logits and exact stats = [p_sink, 2*sigmoid(0.2*lse_kv)-1].
// Grid (n_qh, B), 1 Wave32 (32 threads) per (qh, s) — zero LDS, exact online softmax!
// Supports KV cache types F32, F16, BF16, Q8_0, Q4_0 and optional TP peer KV pool + FWHT rotation.
__launch_bounds__(32)
static __global__ void ds2_qsa_attn_kernel(
        const float * __restrict__ q_fin,
        const float * __restrict__ q_gate_sig,
        const float * __restrict__ k_blk,
        const float * __restrict__ v_blk,
        const float * __restrict__ sink_logits,
        ggml_cuda_dspine2_kv_desc kv,
        const int32_t * __restrict__ sel_slots,
        const int32_t * __restrict__ sel_cnt,
        int k_sel_cap,
        float * __restrict__ ao_heads,
        float * __restrict__ qsa_stats,
        int B, int n_qh, int n_kvh_total, int hd, float scale) {
    const int qh = blockIdx.x;
    const int s  = blockIdx.y;
    const int lane = threadIdx.x;
    const int g_per_kv = n_qh / n_kvh_total;
    const int kvh_g = qh / g_per_kv;

    const bool use_peer = (kv.peer_k_data != nullptr && kvh_g >= kv.n_kvh);
    const int kvh_l = use_peer ? (kvh_g - kv.n_kvh) : kvh_g;
    const char * k_pool = static_cast<const char *>(use_peer ? kv.peer_k_data : kv.k_data);
    const char * v_pool = static_cast<const char *>(use_peer ? kv.peer_v_data : kv.v_data);
    const size_t k_head_bytes = kv.k_row_bytes / (size_t) kv.n_kvh;
    const size_t v_head_bytes = kv.v_row_bytes / (size_t) kv.n_kvh;

    const float * q_ptr = q_fin + ((size_t) qh * B + s) * hd;
    float qr[8];
    float qr_rot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float qv = q_ptr[j * 32 + lane];
        qr[j] = qv;
        qr_rot[j] = qv;
    }
    if (kv.n_rot_k == 256) {
        ds2_fwht_wave<256>(qr_rot, lane, 1.0f / 16.0f);
    } else if (kv.n_rot_k == 128) {
        ds2_fwht_wave<128>(qr_rot, lane, 1.0f / sqrtf(128.0f));
        ds2_fwht_wave<128>(qr_rot + 4, lane, 1.0f / sqrtf(128.0f));
    } else if (kv.n_rot_k == 64) {
#pragma unroll
        for (int c = 0; c < 4; ++c) ds2_fwht_wave<64>(qr_rot + c * 2, lane, 0.125f);
    }

    float acc_pre[8];
    float acc_blk[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { acc_pre[j] = 0.0f; acc_blk[j] = 0.0f; }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    // 1. Selected prefix KV cells
    const int cnt = sel_cnt ? min(k_sel_cap, max(*sel_cnt, 0)) : 0;
    for (int i = 0; i < cnt; ++i) {
        const int32_t slot = sel_slots[i];
        if (slot < 0 || slot >= kv.n_cells) continue;
        const int32_t r_idx = (use_peer && kv.peer_dev == -2) ? i : slot;
        const char * k_row = k_pool + (size_t) r_idx * kv.k_row_bytes + (size_t) kvh_l * k_head_bytes;
        const char * v_row = v_pool + (size_t) r_idx * kv.v_row_bytes + (size_t) kvh_l * v_head_bytes;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dot = fmaf(qr_rot[j], ds2_load_elem(k_row, kv.k_type, j * 32 + lane), dot);
        }
        const float sc = ds2_wave_sum(dot) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(sc - m_new);
        l_run = l_run * alpha + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_pre[j] = fmaf(p, ds2_load_elem(v_row, kv.v_type, j * 32 + lane), acc_pre[j] * alpha);
        }
        m_run = m_new;
    }

    // 2. Causal in-block K/V (0..s) — unrotated
    const float * kb_h = k_blk + (size_t) kvh_g * B * hd;
    for (int t = 0; t <= s; ++t) {
        const float * kt = kb_h + (size_t) t * hd;
        const float * vt = v_blk + ((size_t) t * n_kvh_total + kvh_g) * hd;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) dot = fmaf(qr[j], kt[j * 32 + lane], dot);
        const float sc = ds2_wave_sum(dot) * scale;
        const float m_new = fmaxf(m_run, sc);
        const float alpha = (m_run == -FLT_MAX) ? 0.0f : expf(m_run - m_new);
        const float p = expf(sc - m_new);
        l_run = l_run * alpha + p;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_pre[j] *= alpha;
            acc_blk[j] = fmaf(p, vt[j * 32 + lane], acc_blk[j] * alpha);
        }
        m_run = m_new;
    }

    // Undo FWHT on prefix V accumulator if rotated
    if (kv.n_rot_v == 256) {
        ds2_fwht_wave<256>(acc_pre, lane, 1.0f / 16.0f);
    } else if (kv.n_rot_v == 128) {
        ds2_fwht_wave<128>(acc_pre, lane, 1.0f / sqrtf(128.0f));
        ds2_fwht_wave<128>(acc_pre + 4, lane, 1.0f / sqrtf(128.0f));
    } else if (kv.n_rot_v == 64) {
#pragma unroll
        for (int c = 0; c < 4; ++c) ds2_fwht_wave<64>(acc_pre + c * 2, lane, 0.125f);
    }

    const float s_sink = sink_logits[qh];
    const float lse_kv = m_run + logf(fmaxf(l_run, 1e-30f));
    const float p_sink = ds2_sigmoid(s_sink - lse_kv);
    const float m_all = fmaxf(lse_kv, s_sink);
    const float lse_all = m_all + logf(expf(lse_kv - m_all) + expf(s_sink - m_all));
    const float norm_inv = expf(m_run - lse_all);

    float * ao_dst = ao_heads + ((size_t) s * n_qh + qh) * hd;
    const float * gs_ptr = q_gate_sig + ((size_t) s * n_qh + qh) * hd;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        ao_dst[d] = (acc_pre[j] + acc_blk[j]) * norm_inv * gs_ptr[d];
    }
    if (lane == 0) {
        float * st = qsa_stats + (size_t) s * (2 * n_qh);
        st[qh] = p_sink;
        // Exact match to _qsa_combine_blk7_sink_gate_kernel: 2*sigmoid(0.2*lse_kv) - 1 == tanh(0.1*lse_kv)
        st[n_qh + qh] = 2.0f * ds2_sigmoid(0.2f * lse_kv) - 1.0f;
    }
}

// GDN Conv4 + SiLU + L2-norm (Q/K) / SiLU (V); repeats K/Q heads from n_hk -> n_hv
__launch_bounds__(256)
static __global__ void ds2_gdn_conv4_prep_kernel(
        const float * __restrict__ q_d, const float * __restrict__ k_d, const float * __restrict__ v_d,
        const float * __restrict__ qkv_bnd, const uint8_t * __restrict__ bnd_valid,
        const float * __restrict__ conv_q_w, const float * __restrict__ conv_kv_w,
        float * __restrict__ q_hv, float * __restrict__ k_hv, float * __restrict__ v_hv,
        int B, int n_hk, int n_hv, int hd, bool has_kv) {
    // 1 warp per (s, head_kind_idx)
    const int k_dim = n_hk * hd;
    const int v_dim = n_hv * hd;
    const int bnd_stride = has_kv ? (2 * k_dim + v_dim) : k_dim;
    const int n_heads_tot = has_kv ? (2 * n_hk + n_hv) : n_hk;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int task = blockIdx.x * 8 + wave;
    if (task >= B * n_heads_tot) return;
    const int s = task / n_heads_tot;
    const int hh = task % n_heads_tot;

    const bool is_q = hh < n_hk;
    const bool is_k = has_kv && hh >= n_hk && hh < 2 * n_hk;
    const int h_local = is_q ? hh : is_k ? (hh - n_hk) : (hh - 2 * n_hk);
    const int bnd_off = hh * hd;
    const float * cw = is_q ? (conv_q_w + (size_t) h_local * hd * 4)
                            : is_k ? (conv_kv_w + (size_t) h_local * hd * 4)
                                   : (conv_kv_w + (size_t) (k_dim + h_local * hd) * 4);
    const float * draft_base = is_q ? q_d : is_k ? k_d : v_d;
    const int draft_stride = is_q ? k_dim : is_k ? k_dim : v_dim;
    const int draft_off = h_local * hd;

    float v[4]; // hd == 128 -> 32 * 4
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = j * 32 + lane;
        const float * cd = cw + (size_t) d * 4;
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const int pos = s + tap; // into [bnd0, bnd1, bnd2, draft0..B-1]
            float xval = 0.0f;
            if (pos < 3) {
                if (!bnd_valid || bnd_valid[pos]) {
                    xval = qkv_bnd[(size_t) pos * bnd_stride + bnd_off + d];
                }
            } else {
                xval = draft_base[(size_t) (pos - 3) * draft_stride + draft_off + d];
            }
            acc = fmaf(cd[tap], xval, acc);
        }
        const float sv = ds2_silu(acc);
        v[j] = sv;
        ss = fmaf(sv, sv, ss);
    }
    if (is_q || is_k) {
        ss = ds2_wave_sum(ss);
        const float inv = rsqrtf(ss + 1e-6f);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= inv;
        const int rep = n_hv / n_hk;
        float * base_dst = is_q ? q_hv : k_hv;
        for (int r = 0; r < rep; ++r) {
            const int hv = h_local * rep + r;
            float * dst = base_dst + ((size_t) hv * B + s) * hd;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[j * 32 + lane] = v[j];
        }
    } else {
        float * dst = v_hv + ((size_t) h_local * B + s) * hd;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[j * 32 + lane] = v[j];
    }
}

// GDN readonly (L2): o[hv, s, d] = sum_k q[hv, s, k] * s_kv[hv, k, d] * scale
// State pool layout K_LAST: S[v, k] contiguous across k (hd floats).
// Grid (n_hv, B), 128 threads (4 waves), each wave handles 32 value dims.
__launch_bounds__(128)
static __global__ void ds2_gdn_readonly_kernel(
        const float * __restrict__ q_hv, ggml_cuda_dspine2_gdn_desc ssm, int32_t cell, int32_t valid_prev,
        float * __restrict__ o_gdn, int B, int n_hv_total, int hd, float scale) {
    const int hv = blockIdx.x;
    const int s  = blockIdx.y;
    const int v_col = threadIdx.x; // 0..127
    if (v_col >= hd) return;
    float * out_ptr = o_gdn + ((size_t) hv * B + s) * hd + v_col;
    if (!valid_prev || cell < 0) {
        *out_ptr = 0.0f;
        return;
    }
    const bool use_peer = (ssm.peer_s_data != nullptr && hv >= ssm.n_hv);
    const int hv_l = use_peer ? (hv - ssm.n_hv) : hv;
    const int32_t cell_l = (use_peer && ssm.peer_dev == -2) ? 0 : cell;
    const float * sp = static_cast<const float *>(use_peer ? ssm.peer_s_data : ssm.s_data)
                     + (size_t) cell_l * ssm.cell_stride_f32
                     + ((size_t) hv_l * hd + v_col) * hd;
    const float * q = q_hv + ((size_t) hv * B + s) * hd;
    float acc = 0.0f;
    for (int k = 0; k < hd; ++k) acc = fmaf(q[k], sp[k], acc);
    *out_ptr = acc * scale;
}

// GDN exact 7x7 nilpotent WY solve (L3/L4): (I - L)(I + L^2)(I + L^4)
// Grid (n_hv), 128 threads (1 thread per value dim v_col in 0..127).
__launch_bounds__(128)
static __global__ void ds2_gdn_wy7_kernel(
        const float * __restrict__ q_hv, const float * __restrict__ k_hv, const float * __restrict__ v_hv,
        const float * __restrict__ a_d, const float * __restrict__ b_d,
        const float * __restrict__ a_log, const float * __restrict__ dt_bias,
        ggml_cuda_dspine2_gdn_desc ssm, int32_t cell, int32_t valid_prev,
        float * __restrict__ o_gdn, int B, int n_hv_total, int hd, float scale) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_inv[8][8];
    __shared__ float s_qk[8][8];
    __shared__ float s_g[8], s_bt[8], s_cg[8], s_exp_cg[8];
    __shared__ float s_L[8][8], s_L2[8][8], s_T1[8][8], s_L4[8][8];
    __shared__ float s_qk_red[4];

    if (tid == 0) {
        const float exp_a = expf(a_log[hv]);
        const float dtb = dt_bias[hv];
        for (int i = 0; i < B; ++i) {
            s_g[i]  = -exp_a * ds2_softplus(a_d[(size_t) i * n_hv_total + hv] + dtb);
            s_bt[i] = ds2_sigmoid(b_d[(size_t) i * n_hv_total + hv]);
            s_cg[i] = (i == 0 ? 0.0f : s_cg[i - 1]) + s_g[i];
            s_exp_cg[i] = expf(fminf(fmaxf(s_cg[i], -88.0f), 88.0f));
        }
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                s_L[i][j] = 0.0f;
                s_qk[i][j] = 0.0f;
            }
        }
    }
    ggml_lds_barrier();

    // Parallel 128-thread dot products for j <= i (only 28 pairs for B=7)
    const int wave = tid >> 5;
    const int lane = tid & 31;
    for (int i = 0; i < B; ++i) {
        const float qd = (tid < hd) ? q_hv[((size_t) hv * B + i) * hd + tid] : 0.0f;
        const float kd = (tid < hd) ? k_hv[((size_t) hv * B + i) * hd + tid] : 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float kjd = (tid < hd) ? k_hv[((size_t) hv * B + j) * hd + tid] : 0.0f;
            const float pqk = ds2_wave_sum(qd * kjd);
            const float pkk = (j < i) ? ds2_wave_sum(kd * kjd) : 0.0f;
            if (lane == 0) s_qk_red[wave] = pqk;
            ggml_lds_barrier();
            float qk_tot = 0.0f;
            if (tid == 0) {
                qk_tot = s_qk_red[0] + s_qk_red[1] + s_qk_red[2] + s_qk_red[3];
                const float pd = (j < i) ? expf(fminf(fmaxf(s_cg[i] - s_cg[j], -88.0f), 88.0f)) : 0.0f;
                s_qk[i][j] = qk_tot * scale * (pd + (i == j ? 1.0f : 0.0f));
            }
            if (j < i) {
                if (lane == 0) s_qk_red[wave] = pkk;
                ggml_lds_barrier();
                if (tid == 0) {
                    const float kk_tot = s_qk_red[0] + s_qk_red[1] + s_qk_red[2] + s_qk_red[3];
                    const float pd = expf(fminf(fmaxf(s_cg[i] - s_cg[j], -88.0f), 88.0f));
                    s_L[i][j] = kk_tot * s_bt[i] * pd;
                }
            }
            ggml_lds_barrier();
        }
    }

    if (tid == 0) {
        // L2 = L * L
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int m = 0; m < B; ++m) s = fmaf(s_L[i][m], s_L[m][j], s);
                s_L2[i][j] = s;
            }
        // L4 = L2 * L2
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int m = 0; m < B; ++m) s = fmaf(s_L2[i][m], s_L2[m][j], s);
                s_L4[i][j] = s;
            }
        // T1 = (I - L) * (I + L2)
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int m = 0; m < B; ++m) {
                    const float a = (i == m ? 1.0f : 0.0f) - s_L[i][m];
                    const float b = (m == j ? 1.0f : 0.0f) + s_L2[m][j];
                    s = fmaf(a, b, s);
                }
                s_T1[i][j] = s;
            }
        // s_inv = T1 * (I + L4)
        for (int i = 0; i < B; ++i)
            for (int j = 0; j < B; ++j) {
                float s = 0.0f;
                for (int m = 0; m < B; ++m) {
                    const float b = (m == j ? 1.0f : 0.0f) + s_L4[m][j];
                    s = fmaf(s_T1[i][m], b, s);
                }
                s_inv[i][j] = s;
            }
    }
    ggml_lds_barrier();

    if (tid >= hd) return;
    const bool s_valid = (valid_prev != 0 && cell >= 0);
    const bool use_peer = (ssm.peer_s_data != nullptr && hv >= ssm.n_hv);
    const int hv_l = use_peer ? (hv - ssm.n_hv) : hv;
    const int32_t cell_l = (use_peer && ssm.peer_dev == -2) ? 0 : cell;
    const float * sp = s_valid
        ? (static_cast<const float *>(use_peer ? ssm.peer_s_data : ssm.s_data)
           + (size_t) cell_l * ssm.cell_stride_f32
           + ((size_t) hv_l * hd + tid) * hd)
        : nullptr;

    float rq[8], rhs[8], delta[8];
    for (int i = 0; i < B; ++i) {
        const float * qi = q_hv + ((size_t) hv * B + i) * hd;
        const float * ki = k_hv + ((size_t) hv * B + i) * hd;
        float q_dot = 0.0f, k_dot = 0.0f;
        if (sp) {
            for (int d = 0; d < hd; ++d) {
                const float sv = sp[d];
                q_dot = fmaf(qi[d], sv, q_dot);
                k_dot = fmaf(ki[d], sv, k_dot);
            }
        }
        rq[i] = q_dot;
        const float vi = v_hv[((size_t) hv * B + i) * hd + tid];
        const float bt = ds2_sigmoid(b_d[(size_t) i * n_hv_total + hv]);
        rhs[i] = (vi - k_dot * s_exp_cg[i]) * bt;
    }
    for (int i = 0; i < B; ++i) {
        float s = 0.0f;
        for (int j = 0; j < B; ++j) s = fmaf(s_inv[i][j], rhs[j], s);
        delta[i] = s;
    }
    for (int i = 0; i < B; ++i) {
        float s = rq[i] * scale * s_exp_cg[i];
        for (int j = 0; j <= i; ++j) s = fmaf(s_qk[i][j], delta[j], s);
        o_gdn[((size_t) hv * B + i) * hd + tid] = s;
    }
}

__launch_bounds__(256)
static __global__ void ds2_clsm_gate_lat_kernel(
        const float * __restrict__ h_lat, const float * __restrict__ s_lat,
        float * __restrict__ lat_g, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) lat_g[i] = ds2_silu(h_lat[i] + s_lat[i]);
}

__launch_bounds__(256)
static __global__ void ds2_clsm_apply_kernel(
        const float * __restrict__ dyn_g, const float * __restrict__ base_scale,
        const float * __restrict__ go, float * __restrict__ ao, int B, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * H) return;
    const int d = i % H;
    const float gate = base_scale[d] + 0.5f * tanhf(dyn_g[i]);
    ao[i] += go[i] * gate;
}

// QSP top-k clusters per slot (M = B-1 = 6, num_clusters = 1024, top_k_c = 2)
__launch_bounds__(256)
static __global__ void ds2_qsp_top_clusters_kernel(
        const float * __restrict__ c_logits,
        const int32_t * __restrict__ cluster_tok_ids,
        const int8_t * __restrict__ cluster_is_novel,
        int32_t * __restrict__ dyn_ids,
        int8_t * __restrict__ dyn_nov,
        int M, int num_clusters, int cluster_cap, int top_k_c) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float * lr = c_logits + (size_t) m * num_clusters;
    __shared__ int32_t s_best[16];
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int k = 0; k < top_k_c; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (int c = threadIdx.x; c < num_clusters; c += blockDim.x) {
            bool picked = false;
            for (int p = 0; p < k; ++p) if (s_best[p] == c) picked = true;
            if (!picked) {
                const float v = lr[c];
                if (v > bv || (v == bv && c < bi)) {
                    bv = v;
                    bi = c;
                }
            }
        }
        ds2_wave_argmax(bv, bi);
        if (lane == 0) { wv[wave] = bv; wi[wave] = bi; }
        ggml_lds_barrier();
        if (threadIdx.x == 0) {
            float gv = -FLT_MAX;
            int32_t gi = 0x7fffffff;
            for (int w = 0; w < 8; ++w) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
            }
            s_best[k] = gi;
        }
        ggml_lds_barrier();
    }

    const int K_dyn = top_k_c * cluster_cap;
    for (int j = threadIdx.x; j < K_dyn; j += blockDim.x) {
        const int ck = j / cluster_cap;
        const int off = j % cluster_cap;
        const int c = s_best[ck];
        dyn_ids[(size_t) m * K_dyn + j] = cluster_tok_ids[(size_t) c * cluster_cap + off];
        dyn_nov[(size_t) m * K_dyn + j] = cluster_is_novel[(size_t) c * cluster_cap + off];
    }
}

__launch_bounds__(256)
static __global__ void ds2_qsp_dyn_logits_kernel(
        const float * __restrict__ h_q, const char * __restrict__ lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const int32_t * __restrict__ dyn_ids, const int8_t * __restrict__ dyn_nov,
        float * __restrict__ l_dyn, int M, int H, int K_dyn) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + wave;
    if (idx >= M * K_dyn) return;
    const int id = dyn_ids[idx];
    if (!dyn_nov[idx] || id < 0) {
        if (lane == 0) l_dyn[idx] = -1e9f;
        return;
    }
    const int m = idx / K_dyn;
    const float dot = ds2_row_dot_f32_lane(lm_head + (size_t) id * lm_row_bytes, lm_fmt, h_q + (size_t) m * H, H, lane);
    if (lane == 0) l_dyn[idx] = dot;
}

__launch_bounds__(256)
static __global__ void ds2_qsp_softmax_kernel(
        const float * __restrict__ l_core, const float * __restrict__ l_dyn,
        float * __restrict__ p_core, float * __restrict__ p_dyn,
        int M, int K_core, int K_dyn, float beta) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float * lc = l_core + (size_t) m * K_core;
    const float * ld = l_dyn  + (size_t) m * K_dyn;
    float * pc = p_core + (size_t) m * K_core;
    float * pd = p_dyn  + (size_t) m * K_dyn;

    float mx = -FLT_MAX;
    for (int i = threadIdx.x; i < K_core; i += blockDim.x) mx = fmaxf(mx, lc[i] * beta);
    for (int i = threadIdx.x; i < K_dyn; i += blockDim.x) {
        if (ld[i] > -1e8f) mx = fmaxf(mx, ld[i] * beta);
    }
    mx = ds2_wave_max(mx);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = mx;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float gm = -FLT_MAX;
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, smem[w]);
        smem[0] = gm;
    }
    ggml_lds_barrier();
    const float gmax = smem[0];

    float sm = 0.0f;
    for (int i = threadIdx.x; i < K_core; i += blockDim.x) {
        const float e = expf(fmaxf(lc[i] * beta - gmax, -88.0f));
        pc[i] = e;
        sm += e;
    }
    for (int i = threadIdx.x; i < K_dyn; i += blockDim.x) {
        const float e = (ld[i] <= -1e8f) ? 0.0f : expf(fmaxf(ld[i] * beta - gmax, -88.0f));
        pd[i] = e;
        sm += e;
    }
    sm = ds2_wave_sum(sm);
    if (lane == 0) smem[wave] = sm;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float gs = 0.0f;
        for (int w = 0; w < 8; ++w) gs += smem[w];
        smem[0] = 1.0f / fmaxf(gs, 1e-30f);
    }
    ggml_lds_barrier();
    const float inv = smem[0];
    for (int i = threadIdx.x; i < K_core; i += blockDim.x) pc[i] *= inv;
    for (int i = threadIdx.x; i < K_dyn;  i += blockDim.x) pd[i] *= inv;
}

// e_pred[m, d] += sum_j p_dyn[m, j] * embed[dyn_ids[m, j], d]
__launch_bounds__(256)
static __global__ void ds2_qsp_dyn_embed_kernel(
        const float * __restrict__ p_dyn, const int32_t * __restrict__ dyn_ids,
        const char * __restrict__ embed, int32_t emb_fmt, size_t emb_row_bytes,
        float * __restrict__ e_pred, int M, int H, int K_dyn) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    const float * pd = p_dyn + (size_t) m * K_dyn;
    const int32_t * id = dyn_ids + (size_t) m * K_dyn;
    float acc = 0.0f;
    for (int j = 0; j < K_dyn; ++j) {
        const float w = pd[j];
        const int32_t tok = id[j];
        if (w > 0.0f && tok >= 0) {
            acc = fmaf(w, ds2_load_elem(embed + (size_t) tok * emb_row_bytes, emb_fmt, d), acc);
        }
    }
    e_pred[(size_t) m * H + d] += acc;
}

// QSP 8-head causal ALiBi spine (exact match to oracle!)
// Grid (n_heads), 64 threads (hd == 64), processes all B slots in registers/LDS.
__launch_bounds__(64)
static __global__ void ds2_qsp_spine_kernel(
        const float * __restrict__ q_p, const float * __restrict__ k_p, const float * __restrict__ v_p,
        const float * __restrict__ adj_p, const float * __restrict__ gq_p, const float * __restrict__ ge_p,
        const float * __restrict__ cx_p, const float * __restrict__ g_bias, const float * __restrict__ rec_g_bias,
        const float * __restrict__ u_prev, float * __restrict__ u_next, float * __restrict__ u_mod,
        int B, int n_heads, int hd, bool has_prev) {
    const int h = blockIdx.x;
    const int d = threadIdx.x; // 0..hd-1
    if (h >= n_heads || d >= hd) return;
    const int spine_dim = n_heads * hd;
    const float slope = -0.25f * powf(2.0f, (float) h / (float) max(1, n_heads - 1));
    const float scale = rsqrtf((float) hd);
    const int col = h * hd + d;
    const float gb = g_bias[col];
    const float rec_g = (has_prev && rec_g_bias) ? ds2_sigmoid(rec_g_bias[col]) : 0.0f;

    __shared__ float s_dot[8][64];
    __shared__ float s_w[8];

    for (int i = 0; i < B; ++i) {
        const float qv = q_p[(size_t) i * spine_dim + col];
        for (int j = 0; j <= i; ++j) {
            s_dot[j][d] = qv * k_p[(size_t) j * spine_dim + col];
        }
        ggml_lds_barrier();
        if (d == 0) {
            float mx = -FLT_MAX;
            for (int j = 0; j <= i; ++j) {
                float sm = 0.0f;
                for (int t = 0; t < hd; ++t) sm += s_dot[j][t];
                const float sc = sm * scale + slope * (float) (i - j);
                s_w[j] = sc;
                mx = fmaxf(mx, sc);
            }
            float l = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float e = expf(fmaxf(s_w[j] - mx, -88.0f));
                s_w[j] = e;
                l += e;
            }
            const float inv = 1.0f / fmaxf(l, 1e-30f);
            for (int j = 0; j <= i; ++j) s_w[j] *= inv;
        }
        ggml_lds_barrier();
        float agg = 0.0f;
        for (int j = 0; j <= i; ++j) {
            agg = fmaf(s_w[j], v_p[(size_t) j * spine_dim + col], agg);
        }
        const float gate_i = ds2_sigmoid(gq_p[(size_t) i * spine_dim + col] + ge_p[(size_t) i * spine_dim + col] + gb);
        const float msg_i = gate_i * (agg + adj_p[(size_t) i * spine_dim + col]);
        const float u_i = (has_prev && u_prev) ? fmaf(rec_g, u_prev[(size_t) i * spine_dim + col], msg_i) : msg_i;
        u_next[(size_t) i * spine_dim + col] = u_i;
        const float ctx_m = 2.0f * ds2_sigmoid(2.0f * cx_p[(size_t) i * spine_dim + col]) - 1.0f;
        u_mod[(size_t) i * spine_dim + col] = u_i * (1.0f + ctx_m);
        ggml_lds_barrier();
    }
}

__launch_bounds__(256)
static __global__ void ds2_qsp_writeback_kernel(
        float * __restrict__ h, const float * __restrict__ wproj_out, const float * __restrict__ ctx_delta_next,
        float w_scale, int B, int H, int32_t valid_prev) {
    const int s = blockIdx.x;
    if (s >= B) return;
    float * hs = h + (size_t) s * H;
    const float * ws = wproj_out + (size_t) s * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = hs[i];
        ss = fmaf(v, v, ss);
    }
    ss = ds2_wave_sum(ss);
    __shared__ float smem[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wave] = ss;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += smem[k];
        smem[0] = sqrtf(fmaxf(tot / (float) H, 1e-30f)) * w_scale;
    }
    ggml_lds_barrier();
    const float sc = smem[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float cd = (valid_prev && ctx_delta_next) ? ctx_delta_next[i] : 0.0f;
        hs[i] = fmaf(sc, ws[i], hs[i]) + cd;
    }
}

__launch_bounds__(256)
static __global__ void ds2_add_ctx_delta_kernel(
        float * __restrict__ h, const float * __restrict__ ctx_delta, int B, int H, int32_t valid_prev) {
    if (!valid_prev) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * H) h[i] += ctx_delta[i % H];
}

// 2-stage exact stable top-K per row (supports k_cand up to 1024; for k_cand=64 super fast!)
// Stage 1: Each block (16 blocks per row) finds top-K_cand within its shard of V, writing to tmp_vals/tmp_ids.
// Wait — even simpler & cleaner for k_cand <= 128 on V=248320:
// Stage 1: 64 blocks per row, each finds top-1 (NO, could collide!) -> better: 32 blocks per row, each finds top-8/16/64 using register/shared bitonic/insertion?
// Let's use an exact heap-free iterative threshold / warp selection:
// Actually, for a single slot s and k_cand <= 64, 1 block with shared top-64 array using thread-local best -> wave reduce -> mark -inf works in ~0.04ms per slot!
// Wait: for k_cand = 64 on V = 248320, 64 iterations x 248k reads = 15M reads if uncached (~0.2ms on 800 GB/s). We can do better:
// Stage 1: Grid (64 blocks, B rows) — each block keeps its local top-k_cand? No, just 1 block finds top-1 of its 3880-elem shard (WAIT: 64 blocks x k_cand candidates could lose if all top-64 sit in 1 shard!).
// Better: 16 blocks per row, each block scans its V/16 = 15520 elements keeping a sorted local top-k_cand? No, in 15520 elements, finding top-64 by maintaining a local min-heap of size K in shared memory takes 1 pass over VRAM!
__launch_bounds__(256)
static __global__ void ds2_pass1_topk_stage1_kernel(
        const float * __restrict__ logits, int V, int k_cand, int n_splits,
        float * __restrict__ tmp_vals, int32_t * __restrict__ tmp_ids) {
    const int sp = blockIdx.x;
    const int s  = blockIdx.y;
    const int per = (V + n_splits - 1) / n_splits;
    const int i0 = sp * per;
    const int i1 = min(V, i0 + per);
    const float * lr = logits + (size_t) s * V;

    // Shared sorted array (descending) of size k_cand? For k_cand up to 1024, just do fast min-tracking insertion by thread 0?
    // Even faster: keep per-block buffer of candidates above threshold (or exact k_cand via wave max loops on tiny shared shard? no, L1 holds 60 KB = 15520 floats!)
    // On RDNA3 256 KB VRAM-cache per WGP, reading 15520 floats hits L1/L2 on repeat passes.
    // Let's keep a per-block exact top-k using a clean insertion min-index scan only when v > cur_min (rare after warmup!).
    extern __shared__ float smem_f[];
    float * best_v = smem_f;
    int32_t * best_i = reinterpret_cast<int32_t *>(smem_f + k_cand);
    __shared__ int32_t s_n_cand;
    __shared__ float s_cand_v[256];
    __shared__ int32_t s_cand_i[256];

    // Exact binary min-heap rooted at index 0: parent is WORSE than children
    // (smaller value, or equal value with larger index).
    for (int j = threadIdx.x; j < k_cand; j += blockDim.x) {
        best_v[j] = -FLT_MAX;
        best_i[j] = 0x7fffffff;
    }
    if (threadIdx.x == 0) s_n_cand = 0;
    ggml_lds_barrier();

    const int lane = threadIdx.x & 31;
    for (int base = i0; base < i1; base += 256) {
        const int idx = base + threadIdx.x;
        const float val = (idx < i1) ? lr[idx] : -FLT_MAX;
        const float mv = best_v[0];
        const int32_t mi = best_i[0];
        const bool pass = (idx < i1) && (val > mv || (val == mv && idx < mi));

        const unsigned mask = (unsigned) __ballot_sync(0xFFFFFFFFull, pass);
        int wp = 0;
        if (mask != 0u) {
            if (lane == 0) wp = atomicAdd(&s_n_cand, __popc(mask));
            wp = __shfl_sync(0xFFFFFFFFull, wp, 0, 32);
            if (pass) {
                const int p = wp + __popc(mask & ((1u << lane) - 1u));
                s_cand_v[p] = val;
                s_cand_i[p] = idx;
            }
        }
        ggml_lds_barrier();
        const int nc = s_n_cand;
        if (nc > 0) {
            if (threadIdx.x == 0) {
                float r_v = best_v[0];
                int32_t r_i = best_i[0];
                for (int c = 0; c < nc; ++c) {
                    const float cv = s_cand_v[c];
                    const int32_t ci = s_cand_i[c];
                    if (cv > r_v || (cv == r_v && ci < r_i)) {
                        int pos = 0;
                        best_v[0] = cv;
                        best_i[0] = ci;
                        while (true) {
                            const int l = (pos << 1) + 1;
                            if (l >= k_cand) break;
                            int sm = pos;
                            float sv = cv;
                            int32_t si = ci;
                            const float lv = best_v[l];
                            const int32_t li = best_i[l];
                            if (lv < sv || (lv == sv && li > si)) {
                                sm = l; sv = lv; si = li;
                            }
                            const int r = l + 1;
                            if (r < k_cand) {
                                const float rv = best_v[r];
                                const int32_t ri = best_i[r];
                                if (rv < sv || (rv == sv && ri > si)) {
                                    sm = r; sv = rv; si = ri;
                                }
                            }
                            if (sm == pos) break;
                            best_v[pos] = sv;
                            best_i[pos] = si;
                            best_v[sm] = cv;
                            best_i[sm] = ci;
                            pos = sm;
                        }
                        r_v = best_v[0];
                        r_i = best_i[0];
                    }
                }
                s_n_cand = 0;
            }
        }
        ggml_lds_barrier();
    }

    float * tv = tmp_vals + ((size_t) s * n_splits + sp) * k_cand;
    int32_t * ti = tmp_ids + ((size_t) s * n_splits + sp) * k_cand;
    for (int j = threadIdx.x; j < k_cand; j += blockDim.x) {
        tv[j] = best_v[j];
        ti[j] = best_i[j];
    }
}

__launch_bounds__(256)
static __global__ void ds2_pass1_topk_stage2_kernel(
        const float * __restrict__ tmp_vals, const int32_t * __restrict__ tmp_ids,
        int n_splits, int k_cand, int32_t * __restrict__ cand_ids) {
    const int s = blockIdx.x;
    const int tot = n_splits * k_cand;
    const float * tv = tmp_vals + (size_t) s * tot;
    const int32_t * ti = tmp_ids + (size_t) s * tot;
    // Single-block exact stable sort top-k_cand via wave argmax loop (with used mask? No, overwrite tmp copy? Better: track threshold!)
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    __shared__ int32_t wp[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Wait: we can mutate tmp_vals directly because it's scratch!
    float * tv_mut = const_cast<float *>(tv);
    for (int k = 0; k < k_cand; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        int32_t bp = -1;
        for (int i = threadIdx.x; i < tot; i += blockDim.x) {
            const float v = tv_mut[i];
            const int32_t id = ti[i];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
                bp = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off, 32);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off, 32);
            const int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0) { wv[wave] = bv; wi[wave] = bi; wp[wave] = bp; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gv = -FLT_MAX;
            int32_t gi = 0x7fffffff;
            int32_t gp = -1;
            for (int w = 0; w < 8; ++w) {
                if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; gp = wp[w]; }
            }
            cand_ids[(size_t) s * k_cand + k] = gi;
            if (gp >= 0) tv_mut[gp] = -FLT_MAX;
        }
        __syncthreads();
    }
}

__launch_bounds__(256)
static __global__ void ds2_tail_prepare_step_kernel(
        const int32_t * __restrict__ cur_tok, const float * __restrict__ e_in_last, const float * __restrict__ u_spine,
        const char * __restrict__ embed, int32_t emb_fmt, size_t emb_row_bytes,
        const char * __restrict__ lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const float * __restrict__ innov_norm_w, const float * __restrict__ spine_norm_w,
        float * __restrict__ e_t, float * __restrict__ w_t, float * __restrict__ in_cat,
        int s, int H, int spine_dim, float eps) {
    const int tok = *cur_tok;
    const char * erow = embed + (size_t) tok * emb_row_bytes;
    const char * wrow = lm_head + (size_t) tok * lm_row_bytes;
    const float * ein = e_in_last + (size_t) s * H;
    const float * usp = u_spine + (size_t) s * spine_dim;

    float ss_d = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float ev = ds2_load_elem(erow, emb_fmt, i);
        const float wv = ds2_load_elem(wrow, lm_fmt, i);
        e_t[i] = ev;
        w_t[i] = wv;
        const float df = ev - ein[i];
        in_cat[i] = df;
        ss_d = fmaf(df, df, ss_d);
    }
    float ss_u = 0.0f;
    for (int i = threadIdx.x; i < spine_dim; i += blockDim.x) {
        const float uv = usp[i];
        ss_u = fmaf(uv, uv, ss_u);
    }
    ss_d = ds2_wave_sum(ss_d);
    ss_u = ds2_wave_sum(ss_u);
    __shared__ float sd[8], su[8];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { sd[wave] = ss_d; su[wave] = ss_u; }
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float td = 0.0f, tu = 0.0f;
        for (int k = 0; k < 8; ++k) { td += sd[k]; tu += su[k]; }
        sd[0] = rsqrtf(td / (float) H + eps);
        su[0] = rsqrtf(tu / (float) spine_dim + eps);
    }
    ggml_lds_barrier();
    const float inv_d = sd[0];
    const float inv_u = su[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        in_cat[i] = in_cat[i] * inv_d * innov_norm_w[i];
    }
    for (int i = threadIdx.x; i < spine_dim; i += blockDim.x) {
        in_cat[H + i] = usp[i] * inv_u * spine_norm_w[i];
    }
}

// Tail 16-head causal ALiBi prefix attention step s (hd=128)
__launch_bounds__(128)
static __global__ void ds2_tail_attn_step_kernel(
        const float * __restrict__ q_t, const float * __restrict__ k_t, const float * __restrict__ v_t,
        float * __restrict__ k_cache, float * __restrict__ v_cache, float * __restrict__ ao_t,
        int s, int B, int n_heads, int hd) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_heads || d >= hd) return;
    const int col = h * hd + d;
    k_cache[((size_t) h * B + s) * hd + d] = k_t[col];
    v_cache[((size_t) h * B + s) * hd + d] = v_t[col];
    if (s == 0) {
        ao_t[col] = v_t[col];
        return;
    }
    const float qv = q_t[col];
    const float slope = -0.25f * powf(2.0f, (float) h / (float) max(1, n_heads - 1));
    const float scale = rsqrtf((float) hd);
    __shared__ float s_dot[8][128];
    __shared__ float s_w[8];
    for (int j = 0; j <= s; ++j) {
        s_dot[j][d] = qv * k_cache[((size_t) h * B + j) * hd + d];
    }
    ggml_lds_barrier();
    if (d == 0) {
        float mx = -FLT_MAX;
        for (int j = 0; j <= s; ++j) {
            float sm = 0.0f;
            for (int t = 0; t < hd; ++t) sm += s_dot[j][t];
            const float sc = sm * scale + slope * (float) (s - j);
            s_w[j] = sc;
            mx = fmaxf(mx, sc);
        }
        float l = 0.0f;
        for (int j = 0; j <= s; ++j) {
            const float e = expf(fmaxf(s_w[j] - mx, -88.0f));
            s_w[j] = e;
            l += e;
        }
        const float inv = 1.0f / fmaxf(l, 1e-30f);
        for (int j = 0; j <= s; ++j) s_w[j] *= inv;
    }
    ggml_lds_barrier();
    float acc = 0.0f;
    for (int j = 0; j <= s; ++j) {
        acc = fmaf(s_w[j], v_cache[((size_t) h * B + j) * hd + d], acc);
    }
    ao_t[col] = acc;
}

template <int FMT>
__launch_bounds__(256)
static __global__ void ds2_tail_rescore_dp4a_kernel(
        const ds2_q8_1_blk * __restrict__ x_q8,
        const int32_t * __restrict__ cand_ids_s,
        const char * __restrict__ lm_head, size_t lm_row_bytes,
        float * __restrict__ cand_logits_s,
        int H, int k_cand) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = blockIdx.x * 8 + wave;
    if (c >= k_cand) return;
    const int id = cand_ids_s[c];
    const char * wrow = lm_head + (size_t) id * lm_row_bytes;
    const int nb = H >> 5;
    float acc = 0.0f;
    if constexpr (FMT == GGML_CUDA_DS2_Q8_0) {
        const block_q8_0 * wb = reinterpret_cast<const block_q8_0 *>(wrow);
        for (int b = lane; b < nb; b += 32) {
            const float d_w = __half2float(wb[b].d);
            const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(wb[b].qs);
            const ds2_q8_1_blk & xb = x_q8[b];
            int32_t idot = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t wq = (int32_t) ((uint32_t) wp16[2 * j] | ((uint32_t) wp16[2 * j + 1] << 16));
                idot = ggml_cuda_dp4a(wq, xb.q[j], idot);
            }
            acc = fmaf(d_w * xb.d, (float) idot, acc);
        }
    } else if constexpr (FMT == GGML_CUDA_DS2_Q4_0) {
        const block_q4_0 * wb = reinterpret_cast<const block_q4_0 *>(wrow);
        for (int b = lane; b < nb; b += 32) {
            const float d_w = __half2float(wb[b].d);
            const uint16_t * wp16 = reinterpret_cast<const uint16_t *>(wb[b].qs);
            const ds2_q8_1_blk & xb = x_q8[b];
            int32_t idot = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t raw = (uint32_t) wp16[2 * j] | ((uint32_t) wp16[2 * j + 1] << 16);
                idot = ggml_cuda_dp4a((int32_t) (raw & 0x0F0F0F0Fu), xb.q[j], idot);
                idot = ggml_cuda_dp4a((int32_t) ((raw >> 4) & 0x0F0F0F0Fu), xb.q[j + 4], idot);
            }
            acc = fmaf(d_w, fmaf(xb.d, (float) idot, -8.0f * xb.s), acc);
        }
    }
    const float v = ds2_wave_sum(acc);
    if (lane == 0) cand_logits_s[c] = v;
}

__launch_bounds__(256)
static __global__ void ds2_tail_argmax_softmax_kernel(
        const float * __restrict__ cand_logits_s,
        const int32_t * __restrict__ cand_ids_s,
        int32_t * __restrict__ cur_tok,
        int32_t * __restrict__ out_tok_s,
        float * __restrict__ out_prob_s,
        int k_cand) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int c = threadIdx.x; c < k_cand; c += 256) {
        const float v = cand_logits_s[c];
        if (v > bv || (v == bv && c < bi)) {
            bv = v;
            bi = c;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    if (lane == 0) { wv[wave] = bv; wi[wave] = bi; }
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float gv = wv[0];
        int32_t gi = wi[0];
        for (int w = 1; w < 8; ++w) {
            if (wv[w] > gv || (wv[w] == gv && wi[w] < gi)) { gv = wv[w]; gi = wi[w]; }
        }
        wv[0] = gv;
        wi[0] = gi;
    }
    ggml_lds_barrier();
    const float max_v = wv[0];
    const int32_t best_i = wi[0];
    float ls = 0.0f;
    for (int c = threadIdx.x; c < k_cand; c += 256) {
        ls += expf(fmaxf(cand_logits_s[c] - max_v, -88.0f));
    }
    ls = ds2_wave_sum(ls);
    if (lane == 0) wv[wave] = ls;
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += wv[w];
        const int32_t tok = cand_ids_s[best_i];
        *cur_tok = tok;
        if (out_tok_s) *out_tok_s = tok;
        if (out_prob_s) *out_prob_s = 1.0f / fmaxf(tot, 1e-30f);
    }
}

__launch_bounds__(256)
static __global__ void ds2_tail_rescore_argmax_kernel(
        const float * __restrict__ h_fin, const int32_t * __restrict__ cand_ids_s,
        const char * __restrict__ lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        float * __restrict__ cand_logits_s, int32_t * __restrict__ cur_tok,
        int32_t * __restrict__ out_tok_s, float * __restrict__ out_prob_s,
        int H, int k_cand) {
    // 1 block, 8 waves loop over k_cand candidates
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int c = wave; c < k_cand; c += 8) {
        const int id = cand_ids_s[c];
        const float dot = ds2_row_dot_f32_lane(lm_head + (size_t) id * lm_row_bytes, lm_fmt, h_fin, H, lane);
        if (lane == 0) cand_logits_s[c] = dot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float best_v = cand_logits_s[0];
        int best_i = 0;
        for (int c = 1; c < k_cand; ++c) {
            if (cand_logits_s[c] > best_v) {
                best_v = cand_logits_s[c];
                best_i = c;
            }
        }
        float lsum = 0.0f;
        for (int c = 0; c < k_cand; ++c) {
            lsum += expf(fmaxf(cand_logits_s[c] - best_v, -88.0f));
        }
        const int32_t tok = cand_ids_s[best_i];
        *cur_tok = tok;
        if (out_tok_s) *out_tok_s = tok;
        if (out_prob_s) *out_prob_s = 1.0f / fmaxf(lsum, 1e-30f);
    }
}

__global__ void ds2_broadcast_i32_kernel(int32_t * dst, int32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

} // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

void ds2_launch_linear_raw(
        const float * x, const void * w_data, int32_t w_fmt, size_t w_row_bytes, int K, int N,
        const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream) {
    const dim3 grid((unsigned) ((N + 7) / 8));
    const char * wp = static_cast<const char *>(w_data);
#define DS2_DISP_FMT(MM, FF) ds2_linear_m_kernel<MM, FF><<<grid, 256, 0, stream>>>(x, wp, w_row_bytes, bias, row_scale, out_scale, y, M, K, N, silu_out, add_to_y)
#define DS2_DISP_M(MM) \
    switch (w_fmt) { \
        case GGML_CUDA_DS2_BF16: DS2_DISP_FMT(MM, GGML_CUDA_DS2_BF16); break; \
        case GGML_CUDA_DS2_Q8_0: DS2_DISP_FMT(MM, GGML_CUDA_DS2_Q8_0); break; \
        case GGML_CUDA_DS2_F32:  DS2_DISP_FMT(MM, GGML_CUDA_DS2_F32);  break; \
        case GGML_CUDA_DS2_F16:  DS2_DISP_FMT(MM, GGML_CUDA_DS2_F16);  break; \
        case GGML_CUDA_DS2_Q4_0: DS2_DISP_FMT(MM, GGML_CUDA_DS2_Q4_0); break; \
        default: GGML_ABORT("ds2_launch_linear_raw: unsupported fmt %d", w_fmt); \
    }
    if (M <= 1) {
        DS2_DISP_M(1);
    } else if (M <= 6) {
        DS2_DISP_M(6);
    } else {
        DS2_DISP_M(7);
    }
#undef DS2_DISP_M
#undef DS2_DISP_FMT
}

void ds2_launch_linear_raw_q8buf(
        const float * x, ds2_q8_1_blk * x_q8_scratch,
        const void * w_data, int32_t w_fmt, size_t w_row_bytes, int K, int N,
        const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream) {
    if (x_q8_scratch != nullptr &&
            (w_fmt == GGML_CUDA_DS2_Q8_0 || w_fmt == GGML_CUDA_DS2_Q4_0) &&
            (K & 31) == 0 &&
            (int64_t) N * (int64_t) K >= 262144) {
        const int nb = K >> 5;
        ds2_quantize_q8_1_kernel<<<dim3((unsigned) ((nb + 7) / 8), (unsigned) M), 256, 0, stream>>>(
            x, x_q8_scratch, M, K);
        const dim3 grid((unsigned) ((N + 7) / 8));
        const char * wp = static_cast<const char *>(w_data);
#define DS2_DP4A(MM, FF) ds2_linear_dp4a_kernel<MM, FF><<<grid, 256, 0, stream>>>(x_q8_scratch, wp, w_row_bytes, bias, row_scale, out_scale, y, M, K, N, silu_out, add_to_y)
#define DS2_DP4A_M(MM) if (w_fmt == GGML_CUDA_DS2_Q8_0) { DS2_DP4A(MM, GGML_CUDA_DS2_Q8_0); } else { DS2_DP4A(MM, GGML_CUDA_DS2_Q4_0); }
        if (M <= 1)      { DS2_DP4A_M(1); }
        else if (M <= 6) { DS2_DP4A_M(6); }
        else             { DS2_DP4A_M(7); }
#undef DS2_DP4A_M
#undef DS2_DP4A
        return;
    }
    ds2_launch_linear_raw(x, w_data, w_fmt, w_row_bytes, K, N, bias, row_scale, out_scale, y, M, silu_out, add_to_y, stream);
}

void ds2_launch_quantize_rows_q4_0(
        const void * src, int32_t src_fmt, size_t src_row_bytes,
        void * dst_q4_0, int rows, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const dim3 grid((unsigned) ((nb + 7) / 8), (unsigned) rows);
    ds2_quantize_rows_q4_0_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const char *>(src), src_fmt, src_row_bytes,
        static_cast<block_q4_0 *>(dst_q4_0), rows, K);
}

void ds2_launch_linear(
        const float * x, const ds2_weight & w, const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream) {
    ds2_launch_linear_raw(x, w.data, w.fmt, w.row_bytes, (int) w.cols, (int) w.rows,
                          bias, row_scale, out_scale, y, M, silu_out, add_to_y, stream);
}

void ds2_launch_gather_rows_f32(
        const void * table, int32_t fmt, size_t row_bytes, int H,
        const int32_t * ids, int n_ids, float * dst, cudaStream_t stream) {
    ds2_gather_rows_f32_kernel<<<(unsigned) n_ids, 256, 0, stream>>>(
        static_cast<const char *>(table), fmt, row_bytes, H, ids, n_ids, dst);
}

void ds2_launch_gather_rows_same_fmt(
        const void * table, int32_t fmt, size_t row_bytes,
        const int32_t * ids, int n_ids, void * dst, cudaStream_t stream) {
    (void) fmt;
    ds2_gather_rows_same_fmt_kernel<<<(unsigned) n_ids, 256, 0, stream>>>(
        static_cast<const char *>(table), row_bytes, ids, n_ids, static_cast<char *>(dst));
}

void ds2_launch_rmsnorm(
        const float * x, const float * w, float * y, int M, int H, float eps,
        bool one_plus_w, const int32_t * valid_flag, bool mask_by_valid, cudaStream_t stream) {
    ds2_rmsnorm_kernel<<<(unsigned) M, 256, 0, stream>>>(x, w, y, M, H, eps, one_plus_w, valid_flag, mask_by_valid);
}

void ds2_launch_rmsnorm_groups(
        const float * x, const float * w, float * y, int M, int G, int D, float eps,
        bool one_plus_w, cudaStream_t stream) {
    ds2_rmsnorm_kernel<<<(unsigned) (M * G), 256, 0, stream>>>(x, w, y, M * G, D, eps, one_plus_w, nullptr, false);
}

void ds2_launch_rmsnorm_mul_sigmoid(
        const float * x, const float * w, const float * z, float * y,
        int M, int G, int D, float eps, cudaStream_t stream) {
    ds2_rmsnorm_mul_sigmoid_kernel<<<(unsigned) (M * G), 256, 0, stream>>>(x, w, z, y, M, G, D, eps);
}

void ds2_launch_aux_concat_norm(
        const float * aux_prev,
        const float * n0, const float * n1, const float * n2, const float * n3, const float * n4,
        float * out_cat, int H, float eps, int32_t valid_prev, cudaStream_t stream) {
    ds2_aux_concat_norm_kernel<<<5, 256, 0, stream>>>(aux_prev, n0, n1, n2, n3, n4, out_cat, H, eps, valid_prev);
}

void ds2_launch_taps6_build(
        const float * aux_prev, const float * h_prev, float * taps6, int H, int32_t valid_prev, cudaStream_t stream) {
    const int tot = 6 * H;
    ds2_taps6_build_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(aux_prev, h_prev, taps6, H, valid_prev);
}

void ds2_launch_ctx5_combine_norm(
        const float * base_ctx, const float * taps6, const float * fusion_w, const float * ctx_norm_w,
        float * ctx5_n, int n_layers, int H, float eps, cudaStream_t stream) {
    ds2_ctx5_combine_norm_kernel<<<(unsigned) n_layers, 256, 0, stream>>>(base_ctx, taps6, fusion_w, ctx_norm_w, ctx5_n, n_layers, H, eps);
}

void ds2_launch_concat2(
        const float * a, const float * b, float * out, int M, int Da, int Db, cudaStream_t stream) {
    const int tot = M * (Da + Db);
    ds2_concat2_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(a, b, out, M, Da, Db);
}

void ds2_launch_concat3(
        const float * a, const float * b, const float * c, float * out, int M, int Da, int Db, int Dc, cudaStream_t stream) {
    const int tot = M * (Da + Db + Dc);
    ds2_concat3_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(a, b, c, out, M, Da, Db, Dc);
}

void ds2_launch_add(const float * a, const float * b, float * out, int N, cudaStream_t stream) {
    ds2_add_kernel<<<(unsigned) ((N + 255) / 256), 256, 0, stream>>>(a, b, out, N);
}

void ds2_launch_diff_i32_sub(const float * a, const float * b, float * out, int N, cudaStream_t stream) {
    ds2_sub_kernel<<<(unsigned) ((N + 255) / 256), 256, 0, stream>>>(a, b, out, N);
}

void ds2_launch_silu_mul(const float * gate, const float * up, float * out, int N, cudaStream_t stream) {
    ds2_silu_mul_kernel<<<(unsigned) ((N + 255) / 256), 256, 0, stream>>>(gate, up, out, N);
}

void ds2_launch_add_residual_scale(const float * x, const float * delta, float scale, float * out, int N, cudaStream_t stream) {
    ds2_add_scale_kernel<<<(unsigned) ((N + 255) / 256), 256, 0, stream>>>(x, delta, scale, out, N);
}

void ds2_launch_slot_init_up(
        const float * si_lat, const ds2_weight & si_up, float * tail_delta,
        int n_snd, int rank, int H, cudaStream_t stream) {
    const dim3 grid((unsigned) ((H + 255) / 256), (unsigned) n_snd);
    ds2_slot_init_up_kernel<<<grid, 256, 0, stream>>>(si_lat, static_cast<const char *>(si_up.data), si_up.fmt, si_up.row_bytes, tail_delta, n_snd, rank, H);
}

void ds2_launch_entry_assemble(
        const float * raw_ea, const float * mtp_delta, const float * slot_embed, int32_t se_fmt, size_t se_row_bytes,
        const float * tail_delta, const float * ctx0, float * h_out,
        int B, int H, int32_t valid_prev, cudaStream_t stream) {
    ds2_entry_assemble_kernel<<<1, 256, 0, stream>>>(
        raw_ea, mtp_delta, reinterpret_cast<const char *>(slot_embed), se_fmt, se_row_bytes,
        tail_delta, ctx0, h_out, B, H, valid_prev);
}

void ds2_launch_dflash_conv2_prep(
        const float * hn, const float * base_k, const float * dyn_c, const float * q_steer,
        float * hn_conv, float * h_q_in, float * h_kv_in,
        int B, int H, int group_size, cudaStream_t stream) {
    const int tot = B * H;
    ds2_dflash_conv2_prep_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(
        hn, base_k, dyn_c, q_steer, hn_conv, h_q_in, h_kv_in, B, H, group_size);
}

void ds2_launch_dflash_conv2_finish(
        const float * sub, const float * dyn_c, const float * base_k, const float * resid,
        float * out, int B, int H, int group_size, cudaStream_t stream) {
    const int tot = B * H;
    ds2_dflash_conv2_finish_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(
        sub, dyn_c, base_k, resid, out, B, H, group_size);
}

void ds2_launch_qsa_qkv_prep(
        const float * q_raw, const float * k_pre,
        const float * q_norm_w, const float * k_norm_w, const float * q_scale_w,
        float * q_fin, float * q_gate_sig, float * k_blk,
        int B, int n_qh, int n_kvh, int hd, int rot_dim, int64_t anc_pos,
        float rope_theta, float eps, int n_rot_k, cudaStream_t stream) {
    (void) n_rot_k;
    const int n_tot = B * (n_qh + n_kvh);
    ds2_qsa_qkv_prep_kernel<<<(unsigned) ((n_tot + 7) / 8), 256, 0, stream>>>(
        q_raw, k_pre, q_norm_w, k_norm_w, q_scale_w, q_fin, q_gate_sig, k_blk,
        B, n_qh, n_kvh, hd, rot_dim, anc_pos, rope_theta, eps);
}

void ds2_launch_qsa_attn(
        const float * q_fin, const float * q_gate_sig,
        const float * k_blk, const float * v_blk,
        const float * sink_logits,
        const ggml_cuda_dspine2_kv_desc & kv,
        const int32_t * sel_slots, const int32_t * sel_cnt, int k_sel_cap,
        float * ao_heads, float * qsa_stats,
        int B, int n_qh, int n_kvh, int hd, float scale, cudaStream_t stream,
        float * split_buf, int n_splits) {
    if (split_buf != nullptr && n_splits > 1 && hd == 256) {
        const dim3 g_sp((unsigned) n_qh, (unsigned) B, (unsigned) n_splits);
        ds2_qsa_attn_split_kernel<<<g_sp, 32, 0, stream>>>(
            q_fin, kv, sel_slots, sel_cnt, k_sel_cap, split_buf,
            B, n_qh, n_kvh, hd, scale, n_splits);
        const dim3 g_mg((unsigned) n_qh, (unsigned) B);
        ds2_qsa_attn_merge_kernel<<<g_mg, 32, 0, stream>>>(
            q_fin, q_gate_sig, k_blk, v_blk, sink_logits, kv.n_rot_v,
            split_buf, ao_heads, qsa_stats, B, n_qh, n_kvh, hd, scale, n_splits);
        return;
    }
    const dim3 grid((unsigned) n_qh, (unsigned) B);
    ds2_qsa_attn_kernel<<<grid, 32, 0, stream>>>(
        q_fin, q_gate_sig, k_blk, v_blk, sink_logits, kv, sel_slots, sel_cnt, k_sel_cap,
        ao_heads, qsa_stats, B, n_qh, n_kvh, hd, scale);
}

void ds2_launch_gdn_conv4_prep(
        const float * q_d, const float * k_d, const float * v_d,
        const float * qkv_bnd, const uint8_t * bnd_valid,
        const float * conv_q_w, const float * conv_kv_w,
        float * q_hv, float * k_hv, float * v_hv,
        int B, int n_hk, int n_hv, int hd, bool has_kv, cudaStream_t stream) {
    const int n_tot = B * (has_kv ? (2 * n_hk + n_hv) : n_hk);
    ds2_gdn_conv4_prep_kernel<<<(unsigned) ((n_tot + 7) / 8), 256, 0, stream>>>(
        q_d, k_d, v_d, qkv_bnd, bnd_valid, conv_q_w, conv_kv_w, q_hv, k_hv, v_hv,
        B, n_hk, n_hv, hd, has_kv);
}

void ds2_launch_gdn_readonly(
        const float * q_hv, const ggml_cuda_dspine2_gdn_desc & ssm, int32_t cell, int32_t valid_prev,
        float * o_gdn, int B, int n_hv, int hd, float scale, cudaStream_t stream) {
    const dim3 grid((unsigned) n_hv, (unsigned) B);
    ds2_gdn_readonly_kernel<<<grid, 128, 0, stream>>>(q_hv, ssm, cell, valid_prev, o_gdn, B, n_hv, hd, scale);
}

void ds2_launch_gdn_wy7(
        const float * q_hv, const float * k_hv, const float * v_hv,
        const float * a_d, const float * b_d, const float * a_log, const float * dt_bias,
        const ggml_cuda_dspine2_gdn_desc & ssm, int32_t cell, int32_t valid_prev,
        float * o_gdn, int B, int n_hv, int hd, float scale, cudaStream_t stream) {
    ds2_gdn_wy7_kernel<<<(unsigned) n_hv, 128, 0, stream>>>(
        q_hv, k_hv, v_hv, a_d, b_d, a_log, dt_bias, ssm, cell, valid_prev, o_gdn, B, n_hv, hd, scale);
}

void ds2_launch_clsm_gate_lat(
        const float * h_lat, const float * s_lat, float * lat_g, int B, int rank, cudaStream_t stream) {
    const int tot = B * rank;
    ds2_clsm_gate_lat_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(h_lat, s_lat, lat_g, tot);
}

void ds2_launch_clsm_gate_apply(
        const float * h_lat, const float * s_lat, const float * base_scale,
        const ds2_weight & gate_up, const float * go, float * ao,
        int B, int rank, int H, cudaStream_t stream) {
    (void) h_lat; (void) s_lat; (void) rank; (void) gate_up;
    // Called after dyn_g is computed into go-sized scratch by ds2_launch_linear
    const int tot = B * H;
    ds2_clsm_apply_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(h_lat, base_scale, go, ao, B, H);
}

void ds2_launch_qsp_top_clusters(
        const float * c_logits, const int32_t * cluster_tok_ids, const int8_t * cluster_is_novel,
        int32_t * dyn_ids, int8_t * dyn_nov,
        int M, int num_clusters, int cluster_cap, int top_k_c, cudaStream_t stream) {
    ds2_qsp_top_clusters_kernel<<<(unsigned) M, 256, 0, stream>>>(
        c_logits, cluster_tok_ids, cluster_is_novel, dyn_ids, dyn_nov, M, num_clusters, cluster_cap, top_k_c);
}

void ds2_launch_qsp_dyn_logits(
        const float * h_q, const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const int32_t * dyn_ids, const int8_t * dyn_nov, float * l_dyn,
        int M, int H, int K_dyn, cudaStream_t stream) {
    const int tot = M * K_dyn;
    ds2_qsp_dyn_logits_kernel<<<(unsigned) ((tot + 7) / 8), 256, 0, stream>>>(
        h_q, static_cast<const char *>(lm_head), lm_fmt, lm_row_bytes, dyn_ids, dyn_nov, l_dyn, M, H, K_dyn);
}

void ds2_launch_qsp_softmax(
        const float * l_core, const float * l_dyn, float * p_core, float * p_dyn,
        int M, int K_core, int K_dyn, float raw_inv_temp, cudaStream_t stream) {
    const float beta = 0.5f + 11.5f * (1.0f / (1.0f + expf(-raw_inv_temp)));
    ds2_qsp_softmax_kernel<<<(unsigned) M, 256, 0, stream>>>(l_core, l_dyn, p_core, p_dyn, M, K_core, K_dyn, beta);
}

void ds2_launch_qsp_dyn_embed(
        const float * p_dyn, const int32_t * dyn_ids,
        const void * embed, int32_t emb_fmt, size_t emb_row_bytes,
        float * e_pred, int M, int H, int K_dyn, cudaStream_t stream) {
    const dim3 grid((unsigned) ((H + 255) / 256), (unsigned) M);
    ds2_qsp_dyn_embed_kernel<<<grid, 256, 0, stream>>>(
        p_dyn, dyn_ids, static_cast<const char *>(embed), emb_fmt, emb_row_bytes, e_pred, M, H, K_dyn);
}

void ds2_launch_qsp_spine(
        const float * q_p, const float * k_p, const float * v_p,
        const float * adj_p, const float * gq_p, const float * ge_p, const float * cx_p,
        const float * g_bias, const float * rec_g_bias, const float * u_prev,
        float * u_next, float * u_mod,
        int B, int n_heads, int hd, bool has_prev, cudaStream_t stream) {
    ds2_qsp_spine_kernel<<<(unsigned) n_heads, 64, 0, stream>>>(
        q_p, k_p, v_p, adj_p, gq_p, ge_p, cx_p, g_bias, rec_g_bias, u_prev, u_next, u_mod,
        B, n_heads, hd, has_prev);
}

void ds2_launch_qsp_writeback(
        float * h, const float * wproj_out, const float * ctx_delta_next,
        float w_scale, int B, int H, int32_t valid_prev, cudaStream_t stream) {
    ds2_qsp_writeback_kernel<<<(unsigned) B, 256, 0, stream>>>(h, wproj_out, ctx_delta_next, w_scale, B, H, valid_prev);
}

void ds2_launch_add_ctx_delta(
        float * h, const float * ctx_delta, int B, int H, int32_t valid_prev, cudaStream_t stream) {
    const int tot = B * H;
    ds2_add_ctx_delta_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, stream>>>(h, ctx_delta, B, H, valid_prev);
}

void ds2_launch_pass1_topk(
        const float * p1_logits, int32_t * cand_ids, float * tmp_vals, int32_t * tmp_ids,
        int B, int V, int k_cand, cudaStream_t stream) {
    constexpr int n_splits = 64;
    const size_t smem = (size_t) k_cand * (sizeof(float) + sizeof(int32_t));
    ds2_pass1_topk_stage1_kernel<<<dim3(n_splits, (unsigned) B), 256, smem, stream>>>(
        p1_logits, V, k_cand, n_splits, tmp_vals, tmp_ids);
    ds2_pass1_topk_stage2_kernel<<<(unsigned) B, 256, 0, stream>>>(
        tmp_vals, tmp_ids, n_splits, k_cand, cand_ids);
}

void ds2_launch_tail_prepare_step(
        const int32_t * cur_tok, const float * e_in_last, const float * u_spine,
        const void * embed, int32_t emb_fmt, size_t emb_row_bytes,
        const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const float * innov_norm_w, const float * spine_norm_w,
        float * e_t, float * w_t, float * in_cat,
        int s, int H, int spine_dim, float eps, cudaStream_t stream) {
    ds2_tail_prepare_step_kernel<<<1, 256, 0, stream>>>(
        cur_tok, e_in_last, u_spine,
        static_cast<const char *>(embed), emb_fmt, emb_row_bytes,
        static_cast<const char *>(lm_head), lm_fmt, lm_row_bytes,
        innov_norm_w, spine_norm_w, e_t, w_t, in_cat, s, H, spine_dim, eps);
}

void ds2_launch_tail_attn_step(
        const float * q_t, const float * k_t, const float * v_t,
        float * k_cache, float * v_cache, float * ao_t,
        int s, int B, int n_heads, int hd, cudaStream_t stream) {
    ds2_tail_attn_step_kernel<<<(unsigned) n_heads, 128, 0, stream>>>(
        q_t, k_t, v_t, k_cache, v_cache, ao_t, s, B, n_heads, hd);
}

void ds2_launch_tail_rescore_argmax(
        const float * h_fin, const int32_t * cand_ids_s,
        const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        float * cand_logits_s, int32_t * cur_tok, int32_t * out_tok_s, float * out_prob_s,
        int H, int k_cand, cudaStream_t stream, ds2_q8_1_blk * x_q8_scratch) {
    if (x_q8_scratch != nullptr &&
            (lm_fmt == GGML_CUDA_DS2_Q8_0 || lm_fmt == GGML_CUDA_DS2_Q4_0) &&
            (H & 31) == 0) {
        const int nb = H >> 5;
        ds2_quantize_q8_1_kernel<<<dim3((unsigned) ((nb + 7) / 8), 1), 256, 0, stream>>>(
            h_fin, x_q8_scratch, 1, H);
        const unsigned blocks = (unsigned) ((k_cand + 7) / 8);
        if (lm_fmt == GGML_CUDA_DS2_Q8_0) {
            ds2_tail_rescore_dp4a_kernel<GGML_CUDA_DS2_Q8_0><<<blocks, 256, 0, stream>>>(
                x_q8_scratch, cand_ids_s, static_cast<const char *>(lm_head), lm_row_bytes, cand_logits_s, H, k_cand);
        } else {
            ds2_tail_rescore_dp4a_kernel<GGML_CUDA_DS2_Q4_0><<<blocks, 256, 0, stream>>>(
                x_q8_scratch, cand_ids_s, static_cast<const char *>(lm_head), lm_row_bytes, cand_logits_s, H, k_cand);
        }
        ds2_tail_argmax_softmax_kernel<<<1, 256, 0, stream>>>(
            cand_logits_s, cand_ids_s, cur_tok, out_tok_s, out_prob_s, k_cand);
        return;
    }
    ds2_tail_rescore_argmax_kernel<<<1, 256, 0, stream>>>(
        h_fin, cand_ids_s, static_cast<const char *>(lm_head), lm_fmt, lm_row_bytes,
        cand_logits_s, cur_tok, out_tok_s, out_prob_s, H, k_cand);
}

void ds2_launch_broadcast_i32(int32_t * dst, int32_t val, cudaStream_t stream) {
    ds2_broadcast_i32_kernel<<<1, 1, 0, stream>>>(dst, val);
}

// Shift & update 3-row GDN boundary ring [3, H] + validity flags [3] (mirrors SGLang _commit_extend/verify_states_kernel).
__launch_bounds__(256)
static __global__ void ds2_commit_bnd_kernel(
        const float * __restrict__ src, int32_t src_rows,
        float * __restrict__ ring, uint8_t * __restrict__ bval,
        bool is_extend, int32_t commit_len, int32_t seq_len,
        int32_t H, bool update_valid) {
    const int32_t cl = max(0, min(commit_len, src_rows));
    const int32_t last_off = src_rows - 1;
    const int32_t ver_last = max(0, min(commit_len - 1, src_rows - 1));
    const int32_t base_off = is_extend ? last_off : ver_last;

    const bool ob1 = (!is_extend) && (bval[1] != 0);
    const bool ob2 = (!is_extend) && (bval[2] != 0);

    for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < H; i += blockDim.x * gridDim.x) {
        const float o1 = ob1 ? ring[(size_t) 1 * H + i] : 0.0f;
        const float o2 = ob2 ? ring[(size_t) 2 * H + i] : 0.0f;
        float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f;
        if (cl == 1) {
            n0 = o1;
            n1 = o2;
            n2 = src[(size_t) (is_extend ? last_off : 0) * H + i];
        } else if (cl == 2) {
            n0 = o2;
            n1 = src[(size_t) (is_extend ? (last_off - 1) : 0) * H + i];
            n2 = src[(size_t) (is_extend ? last_off : 1) * H + i];
        } else if (cl >= 3) {
            n0 = src[(size_t) (base_off - 2) * H + i];
            n1 = src[(size_t) (base_off - 1) * H + i];
            n2 = src[(size_t) base_off * H + i];
        }
        if (cl >= 1) {
            ring[(size_t) 0 * H + i] = n0;
            ring[(size_t) 1 * H + i] = n1;
            ring[(size_t) 2 * H + i] = n2;
        }
    }
    if (update_valid && blockIdx.x == 0 && threadIdx.x == 0 && cl >= 1) {
        if (is_extend) {
            bval[0] = (cl >= 3) ? 1 : 0;
            bval[1] = (cl >= 2) ? 1 : 0;
            bval[2] = 1;
        } else if (cl == 1) {
            bval[0] = (ob1 && seq_len >= 3) ? 1 : 0;
            bval[1] = (ob2 && seq_len >= 2) ? 1 : 0;
            bval[2] = (seq_len >= 1) ? 1 : 0;
        } else if (cl == 2) {
            bval[0] = (ob2 && seq_len >= 3) ? 1 : 0;
            bval[1] = (seq_len >= 2) ? 1 : 0;
            bval[2] = (seq_len >= 1) ? 1 : 0;
        } else {
            bval[0] = (seq_len >= 3) ? 1 : 0;
            bval[1] = (seq_len >= 2) ? 1 : 0;
            bval[2] = (seq_len >= 1) ? 1 : 0;
        }
    }
}

__launch_bounds__(256)
static __global__ void ds2_commit_qsa_kernel(
        const int32_t * __restrict__ sink_slots,
        const int32_t * __restrict__ sink_cnts,
        int32_t * __restrict__ sink_step_tag,
        int32_t * __restrict__ dst_slots,
        int32_t * __restrict__ dst_cnt,
        bool is_extend, int32_t commit_len, int32_t n_kv_used,
        int32_t max_rows, int32_t k_sel_cap) {
    const int32_t tag = sink_step_tag ? *sink_step_tag : 0;
    const bool use_sink = (!is_extend) && (tag > 0);
    if (use_sink) {
        const int32_t n_t = min(tag, max_rows);
        const int32_t r = max(0, min(commit_len - 1, n_t - 1));
        const int32_t cnt = max(0, min(sink_cnts[r], k_sel_cap));
        const int32_t * src = sink_slots + (size_t) r * k_sel_cap;
        for (int i = threadIdx.x; i < k_sel_cap; i += blockDim.x) {
            dst_slots[i] = (i < cnt) ? src[i] : -1;
        }
        if (threadIdx.x == 0) {
            *dst_cnt = cnt;
            *sink_step_tag = 0;
        }
    } else {
        const int32_t cnt = max(0, min(n_kv_used, k_sel_cap));
        const int32_t base = max(0, n_kv_used - cnt);
        for (int i = threadIdx.x; i < k_sel_cap; i += blockDim.x) {
            dst_slots[i] = (i < cnt) ? (base + i) : -1;
        }
        if (threadIdx.x == 0) {
            *dst_cnt = cnt;
            if (sink_step_tag) *sink_step_tag = 0;
        }
    }
}

__launch_bounds__(256)
static __global__ void ds2_gather_peer_kv_kernel(
        const char * __restrict__ src_k, const char * __restrict__ src_v,
        size_t k_row_bytes, size_t v_row_bytes,
        const int32_t * __restrict__ slots, const int32_t * __restrict__ cnt_ptr,
        int32_t n_cells, int32_t k_sel_cap,
        char * __restrict__ dst_k, char * __restrict__ dst_v) {
    const int i = blockIdx.x;
    const int cnt = cnt_ptr ? max(0, min(*cnt_ptr, k_sel_cap)) : 0;
    if (i >= cnt) return;
    const int32_t slot = slots[i];
    if (slot < 0 || slot >= n_cells) return;
    const char * sk = src_k + (size_t) slot * k_row_bytes;
    const char * sv = src_v + (size_t) slot * v_row_bytes;
    char * dk = dst_k + (size_t) i * k_row_bytes;
    char * dv = dst_v + (size_t) i * v_row_bytes;
    for (size_t j = threadIdx.x; j < k_row_bytes; j += blockDim.x) dk[j] = sk[j];
    for (size_t j = threadIdx.x; j < v_row_bytes; j += blockDim.x) dv[j] = sv[j];
}

void ds2_launch_commit_bnd(
        const float * gdn_src, int32_t gdn_rows,
        float * bnd_ring, uint8_t * bnd_valid,
        bool is_extend, int32_t commit_len, int32_t seq_len,
        int32_t H, bool update_valid, cudaStream_t stream) {
    if (!gdn_src || gdn_rows <= 0) return;
    // Run 1 block when update_valid so bval is updated cleanly after ring reads
    ds2_commit_bnd_kernel<<<1, 256, 0, stream>>>(
        gdn_src, gdn_rows, bnd_ring, bnd_valid, is_extend, commit_len, seq_len, H, update_valid);
}

void ds2_launch_commit_qsa(
        const int32_t * sink_slots, const int32_t * sink_cnts, int32_t * sink_step_tag,
        int32_t * dst_slots, int32_t * dst_cnt,
        bool is_extend, int32_t commit_len, int32_t n_kv_used,
        int32_t max_rows, int32_t k_sel_cap, cudaStream_t stream) {
    ds2_commit_qsa_kernel<<<1, 256, 0, stream>>>(
        sink_slots, sink_cnts, sink_step_tag, dst_slots, dst_cnt,
        is_extend, commit_len, n_kv_used, max_rows, k_sel_cap);
}

void ds2_launch_gather_peer_kv(
        const void * src_k, const void * src_v,
        size_t k_row_bytes, size_t v_row_bytes,
        const int32_t * slots, const int32_t * cnt_ptr,
        int32_t n_cells, int32_t k_sel_cap,
        void * dst_k, void * dst_v, cudaStream_t stream) {
    ds2_gather_peer_kv_kernel<<<(unsigned) k_sel_cap, 256, 0, stream>>>(
        static_cast<const char *>(src_k), static_cast<const char *>(src_v),
        k_row_bytes, v_row_bytes, slots, cnt_ptr, n_cells, k_sel_cap,
        static_cast<char *>(dst_k), static_cast<char *>(dst_v));
}
