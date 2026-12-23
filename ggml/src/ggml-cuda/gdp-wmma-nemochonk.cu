#include "gdp-wmma-nemochonk.cuh"
#include "../ggml-dev-config.h"

#include <algorithm>
#include <cstdlib>

// Chunked RDNA3 FP16 WMMA prefill for NemoChonk's rectangular rank-3 Householder Gated Delta Product:
//   S_k = 128, S_v = 64, R = 3 Householder steps per token.
//   Each chunk processes C = 16 tokens = M = 48 Householder steps (3 WMMA 16x16 tiles).
//
// Within a chunk (token t = 0..15, Householder step p = 3*t + u in 0..47):
//   G_tok[t] = sum_{tau=0..t} g_{t0+tau},  G[p] = G_tok[p / 3]   (decay applied once per token at u = 0)
//   A[p, j]  = beta_p * exp(G[p] - G[j]) * (k_p . k_j)   for 0 <= j < p < 48, else 0
//   T        = (I + A)^-1                                 (48x48 unit lower triangular)
//   P[t, j]  = exp(G_tok[t] - G[j]) * (q_t . k_j)         for 0 <= j <= 3*t + 2, else 0   (16x48)
//   X        = K S0                                       (48x64)
//   Y[p, :]  = beta_p * (V[p, :] - exp(G[p]) * X[p, :])   (48x64)
//   D        = T Y                                        (48x64)
//   O        = scale * (exp(G_tok) * (Q S0) + P D)        (16x64)
//   S        = exp(G_last) * S0 + K^T (exp(G_last - G) D) (128x64)
//
// Control: GGML_CUDA_GDP_WMMA=0 disables (falls back to scalar Householder kernel).
//          GGML_CUDA_GDP_WMMA_MIN_T=N overrides the minimum token count (default 32).

#if defined(GGML_USE_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
                              defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx11_generic__) || defined(__GFX11__))
#define GDP_WMMA_DEVICE 1
#endif

namespace {

constexpr int GDP_SK = 128;          // key head dimension (8 WMMA tiles)
constexpr int GDP_SV = 64;           // value head dimension (4 WMMA tiles)
constexpr int GDP_R  = 3;            // Householder reflections per token
constexpr int GDP_CK = 16;           // tokens per chunk (1 WMMA tile)
constexpr int GDP_M  = GDP_CK * GDP_R; // 48 Householder steps per chunk (3 WMMA tiles)
constexpr int GDP_KP = GDP_SK + 8;   // 136 halves (272 B, 16-byte aligned, bank-friendly)
constexpr int GDP_MP = GDP_M + 8;    // 56 halves (112 B, 16-byte aligned, bank-friendly)

constexpr int GDP_TP_HALVES = GDP_M * GDP_M + GDP_CK * GDP_M; // 2304 + 768 = 3072 halves (6 KiB) per (chunk, head)

#ifdef GGML_USE_HIP

typedef _Float16 gdp_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gdp_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 gdp_h2  __attribute__((ext_vector_type(2)));
typedef float    gdp_f8  __attribute__((ext_vector_type(8)));
typedef float    gdp_f4  __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ gdp_f8 gdp_mma(gdp_h16 a, gdp_h16 b, gdp_f8 c) {
#ifdef GDP_WMMA_DEVICE
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct gdp_sel_t { unsigned even, odd; };

static __device__ __forceinline__ gdp_sel_t gdp_sel(int hi) {
    return hi ? gdp_sel_t{0x01000504u, 0x03020706u} : gdp_sel_t{0x05040100u, 0x07060302u};
}

static __device__ __forceinline__ gdp_h16 gdp_acc_to_b(gdp_f8 x, gdp_sel_t ps) {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gdp_h2 p = {(_Float16) x[2 * m], (_Float16) x[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#ifdef GDP_WMMA_DEVICE
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m]     = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gdp_h16, wd);
}

static __device__ __forceinline__ gdp_h16 gdp_ld(const _Float16 * p) {
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gdp_h16, ab);
}

static __device__ __forceinline__ gdp_h16 gdp_ldT(const _Float16 * src, int pitch, int col_base, int row_base, int lo) {
    gdp_h16 r;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        r[e] = src[(row_base + e) * pitch + col_base + lo];
    }
    return r;
}

static __device__ __forceinline__ void gdp_lds_wait() {
#ifdef GDP_WMMA_DEVICE
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

static __device__ __forceinline__ void gdp_lds_barrier() {
#if GGML_CUDA_LDS_BARRIER && defined(GDP_WMMA_DEVICE)
    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    ggml_lds_barrier();
#endif
}

// Prep kernel: 1 block per (head h, chunk ch), 4 waves (128 threads).
// Computes T = (I + A)^-1 (48x48 FP16) and P (16x48 FP16) into tp[(ch * H + h) * 3072].
__global__ void __launch_bounds__(128) gdp_wmma_prep_kernel(
        const ggml_cuda_gdp_wmma_args a, _Float16 * __restrict__ tp) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GDP_M * GDP_KP];
    __shared__ __attribute__((aligned(16))) _Float16 sq[GDP_CK * GDP_KP];
    __shared__ __attribute__((aligned(16))) _Float16 sT[GDP_M * GDP_MP];
    __shared__ float sAdiag[3][16 * 16];
    __shared__ float sg[GDP_CK];
    __shared__ float sb[GDP_M];

    const int h   = blockIdx.x;
    const int ch  = blockIdx.y;
    const int tid = threadIdx.x;
    const int w   = tid >> 5;
    const int l   = tid & 31;
    const int lo  = l & 15;
    const int hi  = l >> 4;
    const gdp_sel_t ps = gdp_sel(hi);

    const int64_t H    = a.H;
    const int64_t t0   = (int64_t) ch * GDP_CK;
    const int     rows = (int) min((int64_t) GDP_CK, a.n_tokens - t0);
    const int     live_steps = rows * GDP_R;

    // 1. Stage K (48 x 128) and Q (16 x 128) into LDS as FP16, and zero sT (48 x 56).
#pragma unroll
    for (int u = 0; u < 6; ++u) {
        const int idx = tid + 128 * u;
        const int p   = idx >> 4;
        const int c   = (idx & 15) * 8;
        const int t   = (unsigned) p / 3u;
        const int r_u = p - 3 * t;
        if (t < rows) {
            const float * kp = a.k + (t0 + t) * a.sk2 + (r_u * H + h) * a.sk1 + c;
            const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(kp);
            const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(kp + 4);
            gdp_h8 hv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hv[i]     = (_Float16) x0[i];
                hv[i + 4] = (_Float16) x1[i];
            }
            *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
        } else {
            *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + 128 * u;
        const int t   = idx >> 4;
        const int c   = (idx & 15) * 8;
        if (t < rows) {
            const float * qp = a.q + (t0 + t) * a.sq2 + h * a.sq1 + c;
            const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(qp);
            const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(qp + 4);
            gdp_h8 hv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hv[i]     = (_Float16) x0[i];
                hv[i + 4] = (_Float16) x1[i];
            }
            *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
        } else {
            *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
        }
    }
    for (int i = tid; i < GDP_M * GDP_MP / 8; i += 128) {
        reinterpret_cast<uint4 *>(sT)[i] = make_uint4(0, 0, 0, 0);
    }
    if (tid < GDP_CK) {
        float g = tid < rows ? a.g[(t0 + tid) * a.sg2 + h * a.sg1] : 0.0f;
#pragma unroll
        for (int o = 1; o < GDP_CK; o <<= 1) {
            const float u = __shfl_up(g, o, GDP_CK);
            if (tid >= o) {
                g += u;
            }
        }
        sg[tid] = g;
    }
    if (tid < GDP_M) {
        const int t   = (unsigned) tid / 3u;
        const int r_u = tid - 3 * t;
        sb[tid] = t < rows ? a.beta[(t0 + t) * a.sb2 + (r_u * H + h) * a.sb1] : 0.0f;
    }
    gdp_lds_barrier();

    _Float16 * const t_out = tp + ((int64_t) ch * H + h) * GDP_TP_HALVES;
    _Float16 * const p_out = t_out + GDP_M * GDP_M;

    // 2. Compute the 6 lower-triangle 16x16 tiles of K K^T -> A.
    static constexpr int tile_mt[6] = { 0, 1, 1, 2, 2, 2 };
    static constexpr int tile_nt[6] = { 0, 0, 1, 0, 1, 2 };
    for (int ti = w; ti < 6; ti += 4) {
        const int mt = tile_mt[ti];
        const int nt = tile_nt[ti];
        gdp_f8 kk = {};
#pragma unroll
        for (int s = 0; s < GDP_SK / 16; ++s) {
            kk = gdp_mma(gdp_ld(sk + (mt * 16 + lo) * GDP_KP + 16 * s),
                         gdp_ld(sk + (nt * 16 + lo) * GDP_KP + 16 * s), kk);
        }
        if (mt == nt) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = 2 * v + hi;
                const int p = mt * 16 + r;
                const int j = nt * 16 + lo;
                const bool live = (lo < r) && (p < live_steps);
                sAdiag[mt][r * 16 + lo] = live ? sb[p] * __expf(sg[(unsigned) p / 3u] - sg[(unsigned) j / 3u]) * kk[v] : 0.0f;
            }
        } else {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int p = mt * 16 + 2 * v + hi;
                const int j = nt * 16 + lo;
                const bool live = p < live_steps;
                const float val = live ? sb[p] * __expf(sg[(unsigned) p / 3u] - sg[(unsigned) j / 3u]) * kk[v] : 0.0f;
                sT[p * GDP_MP + j] = (_Float16) val;
            }
        }
    }

    // 3. Compute the 3 tiles of Q K^T -> P (16 x 48 FP16) directly to global scratch.
    if (w < 3) {
        gdp_f8 qk = {};
#pragma unroll
        for (int s = 0; s < GDP_SK / 16; ++s) {
            qk = gdp_mma(gdp_ld(sq + lo * GDP_KP + 16 * s),
                         gdp_ld(sk + (w * 16 + lo) * GDP_KP + 16 * s), qk);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            const int j = w * 16 + lo;
            const bool live = (t < rows) && (j <= 3 * t + 2);
            const float val = live ? __expf(sg[t] - sg[(unsigned) j / 3u]) * qk[v] : 0.0f;
            p_out[t * GDP_M + j] = (_Float16) val;
        }
    }
    gdp_lds_barrier();

    // 4. Invert the 3 diagonal 16x16 blocks D_w = (I + A_ww)^-1 in FP32 (waves 0, 1, 2 in parallel).
    if (w < 3) {
        float d[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < i; ++j) {
                acc = fmaf(sAdiag[w][i * 16 + j], d[j], acc);
            }
            d[i] = (lo == i ? 1.0f : 0.0f) - acc;
        }
        if (l < 16) {
            const int b0 = w * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sT[(b0 + i) * GDP_MP + b0 + lo] = (_Float16) d[i];
            }
        }
    }
    gdp_lds_barrier();

    // 5. Blocked 48x48 triangular inversion using WMMA:
    //    M10 = -D1 A10 D0  (written immediately to sT[16:32, 0:16])
    //    M21 = -D2 A21 D1  (held in registers so A21 remains intact for M20)
    gdp_f8 m21 = {};
    if (w == 0) {
        const gdp_f8 x = gdp_mma(gdp_ld(sT + (16 + lo) * GDP_MP + 0),
                                 gdp_ldT(sT, GDP_MP, 0, 0, lo), gdp_f8{});
        const gdp_f8 y = gdp_mma(gdp_ld(sT + (16 + lo) * GDP_MP + 16),
                                 gdp_acc_to_b(x, ps), gdp_f8{});
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            sT[(16 + 2 * v + hi) * GDP_MP + lo] = (_Float16) (-y[v]);
        }
    } else if (w == 1) {
        const gdp_f8 x = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_MP + 16),
                                 gdp_ldT(sT, GDP_MP, 16, 16, lo), gdp_f8{});
        m21 = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_MP + 32),
                      gdp_acc_to_b(x, ps), gdp_f8{});
    }
    gdp_lds_barrier();

    //    M20 = -D2 (A20 D0 + A21 M10)
    gdp_f8 m20 = {};
    if (w == 0) {
        gdp_f8 z = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_MP + 0),
                           gdp_ldT(sT, GDP_MP, 0, 0, lo), gdp_f8{});
        z = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_MP + 16),
                    gdp_ldT(sT, GDP_MP, 0, 16, lo), z);
        m20 = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_MP + 32),
                      gdp_acc_to_b(z, ps), gdp_f8{});
    }
    gdp_lds_barrier();

    // Write M20 and M21 into sT now that A20 and A21 are no longer needed.
    if (w == 0) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            sT[(32 + 2 * v + hi) * GDP_MP + lo] = (_Float16) (-m20[v]);
        }
    } else if (w == 1) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            sT[(32 + 2 * v + hi) * GDP_MP + 16 + lo] = (_Float16) (-m21[v]);
        }
    }
    gdp_lds_barrier();

    // 6. Store T (48 x 48 FP16) coalesced to global scratch.
    for (int idx = tid; idx < GDP_M * (GDP_M / 8); idx += 128) {
        const int r = idx / (GDP_M / 8);
        const int c = (idx % (GDP_M / 8)) * 8;
        *reinterpret_cast<uint4 *>(&t_out[r * GDP_M + c]) = *reinterpret_cast<const uint4 *>(&sT[r * GDP_MP + c]);
    }
}

// Scan kernel: 1 wave (32 threads) per (head h, value-tile vt in 0..3) -> 4 * H blocks (48 blocks for H=12).
// Single-wave CTA uses ~26.3 KiB LDS (fits 2 CTAs/CU) and requires zero cross-wave __syncthreads() barriers.
__global__ void __launch_bounds__(32) gdp_wmma_scan_kernel(
        const ggml_cuda_gdp_wmma_args a, const _Float16 * __restrict__ tp) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[GDP_M * GDP_KP];
    __shared__ __attribute__((aligned(16))) _Float16 sq[GDP_CK * GDP_KP];
    __shared__ __attribute__((aligned(16))) _Float16 sT[GDP_M * GDP_M];
    __shared__ __attribute__((aligned(16))) _Float16 sP[GDP_CK * GDP_M];
    __shared__ __attribute__((aligned(16))) float    sv[GDP_M * 16];
    __shared__ float sg[GDP_CK];
    __shared__ float sb[GDP_M];

    const int h   = blockIdx.x;
    const int vt  = blockIdx.y;
    const int l   = threadIdx.x;
    const int lo  = l & 15;
    const int hi  = l >> 4;
    const int col = vt * 16 + lo;
    const gdp_sel_t ps = gdp_sel(hi);

    const int64_t H = a.H;
    const int64_t T = a.n_tokens;
    const float out_scale = a.scale;

    // Load initial state S[128 x 16] into 8 WMMA accumulator tiles (transposed layout: col contiguous).
    const int64_t state_in_off = (a.state_ids ? (int64_t) a.state_ids[0] * a.state_row_stride : 0) + (int64_t) h * GDP_SK * GDP_SV;
    const float * s_in = a.curr_state + state_in_off + col * GDP_SK;
    gdp_f8 s[GDP_SK / 16];
#pragma unroll
    for (int j = 0; j < GDP_SK / 16; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            s[j][v] = s_in[16 * j + 2 * v + hi];
        }
    }

    for (int64_t t0 = 0, ch = 0; t0 < T; t0 += GDP_CK, ++ch) {
        const int rows = (int) min((int64_t) GDP_CK, T - t0);

        // Stage K (48 x 128) -> FP16 LDS
#pragma unroll
        for (int u = 0; u < 24; ++u) {
            const int idx = l + 32 * u;
            const int p   = idx >> 4;
            const int c   = (idx & 15) * 8;
            const int t   = (unsigned) p / 3u;
            const int r_u = p - 3 * t;
            if (t < rows) {
                const float * kp = a.k + (t0 + t) * a.sk2 + (r_u * H + h) * a.sk1 + c;
                const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(kp);
                const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(kp + 4);
                gdp_h8 hv;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hv[i]     = (_Float16) x0[i];
                    hv[i + 4] = (_Float16) x1[i];
                }
                *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
            } else {
                *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
            }
        }

        // Stage Q (16 x 128) -> FP16 LDS
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = l + 32 * u;
            const int t   = idx >> 4;
            const int c   = (idx & 15) * 8;
            if (t < rows) {
                const float * qp = a.q + (t0 + t) * a.sq2 + h * a.sq1 + c;
                const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(qp);
                const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(qp + 4);
                gdp_h8 hv;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hv[i]     = (_Float16) x0[i];
                    hv[i + 4] = (_Float16) x1[i];
                }
                *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
            } else {
                *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
            }
        }

        // Stage V (48 x 16) -> FP32 LDS
#pragma unroll
        for (int p0 = 0; p0 < GDP_M; p0 += 2) {
            const int p   = p0 + hi;
            const int t   = (unsigned) p / 3u;
            const int r_u = p - 3 * t;
            sv[p * 16 + lo] = t < rows ? a.v[(t0 + t) * a.sv2 + (r_u * H + h) * a.sv1 + col] : 0.0f;
        }

        // Stage T (48 x 48) and P (16 x 48) -> FP16 LDS
        const uint4 * const tp_u4 = reinterpret_cast<const uint4 *>(tp + (ch * H + h) * GDP_TP_HALVES);
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            const int idx = l + 32 * u;
            reinterpret_cast<uint4 *>(sT)[idx] = tp_u4[idx];
        }
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int idx = l + 32 * u;
            reinterpret_cast<uint4 *>(sP)[idx] = tp_u4[288 + idx];
        }

        // Stage cumulative G_tok[0..15] and beta[0..47]
        if (l < GDP_CK) {
            float g = l < rows ? a.g[(t0 + l) * a.sg2 + h * a.sg1] : 0.0f;
#pragma unroll
            for (int o = 1; o < GDP_CK; o <<= 1) {
                const float u = __shfl_up(g, o, GDP_CK);
                if (l >= o) {
                    g += u;
                }
            }
            sg[l] = g;
        }
        {
            const int p0  = l;
            const int t0p = (unsigned) p0 / 3u;
            const int r0p = p0 - 3 * t0p;
            sb[p0] = t0p < rows ? a.beta[(t0 + t0p) * a.sb2 + (r0p * H + h) * a.sb1] : 0.0f;
            if (l < 16) {
                const int p1  = 32 + l;
                const int t1p = (unsigned) p1 / 3u;
                const int r1p = p1 - 3 * t1p;
                sb[p1] = t1p < rows ? a.beta[(t0 + t1p) * a.sb2 + (r1p * H + h) * a.sb1] : 0.0f;
            }
        }
        gdp_lds_wait();

        // X = K S0 (48 x 16) and QS = Q S0 (16 x 16)
        gdp_f8 x0 = {}, x1 = {}, x2 = {}, qs = {};
#pragma unroll
        for (int j = 0; j < GDP_SK / 16; ++j) {
            const gdp_h16 b = gdp_acc_to_b(s[j], ps);
            x0 = gdp_mma(gdp_ld(sk + ( 0 + lo) * GDP_KP + 16 * j), b, x0);
            x1 = gdp_mma(gdp_ld(sk + (16 + lo) * GDP_KP + 16 * j), b, x1);
            x2 = gdp_mma(gdp_ld(sk + (32 + lo) * GDP_KP + 16 * j), b, x2);
            qs = gdp_mma(gdp_ld(sq + (     lo) * GDP_KP + 16 * j), b, qs);
        }

        // Y = beta * (V - exp(G) * X)
        gdp_f8 y0, y1, y2;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int p0 =  0 + 2 * v + hi;
            const int p1 = 16 + 2 * v + hi;
            const int p2 = 32 + 2 * v + hi;
            y0[v] = sb[p0] * (sv[p0 * 16 + lo] - __expf(sg[(unsigned) p0 / 3u]) * x0[v]);
            y1[v] = sb[p1] * (sv[p1 * 16 + lo] - __expf(sg[(unsigned) p1 / 3u]) * x1[v]);
            y2[v] = sb[p2] * (sv[p2 * 16 + lo] - __expf(sg[(unsigned) p2 / 3u]) * x2[v]);
        }

        // D = T Y (T is lower triangular: 6 tile WMMAs)
        const gdp_h16 yb0 = gdp_acc_to_b(y0, ps);
        const gdp_h16 yb1 = gdp_acc_to_b(y1, ps);
        const gdp_h16 yb2 = gdp_acc_to_b(y2, ps);
        const gdp_f8 d0 = gdp_mma(gdp_ld(sT + ( 0 + lo) * GDP_M +  0), yb0, gdp_f8{});
        gdp_f8 d1 = gdp_mma(gdp_ld(sT + (16 + lo) * GDP_M +  0), yb0, gdp_f8{});
        d1        = gdp_mma(gdp_ld(sT + (16 + lo) * GDP_M + 16), yb1, d1);
        gdp_f8 d2 = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_M +  0), yb0, gdp_f8{});
        d2        = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_M + 16), yb1, d2);
        d2        = gdp_mma(gdp_ld(sT + (32 + lo) * GDP_M + 32), yb2, d2);

        // O = scale * (exp(G_tok) * QS + P D)
        gdp_f8 o;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            o[v] = __expf(sg[2 * v + hi]) * qs[v];
        }
        o = gdp_mma(gdp_ld(sP + lo * GDP_M +  0), gdp_acc_to_b(d0, ps), o);
        o = gdp_mma(gdp_ld(sP + lo * GDP_M + 16), gdp_acc_to_b(d1, ps), o);
        o = gdp_mma(gdp_ld(sP + lo * GDP_M + 32), gdp_acc_to_b(d2, ps), o);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int64_t t = t0 + 2 * v + hi;
            if (t < T) {
                a.dst[(t * H + h) * GDP_SV + col] = o[v] * out_scale;
            }
        }

        // State update: S = exp(G_last) * S + K^T (exp(G_last - G) * D)
        const float gl = sg[GDP_CK - 1];
        gdp_f8 dd0, dd1, dd2;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int p0 =  0 + 2 * v + hi;
            const int p1 = 16 + 2 * v + hi;
            const int p2 = 32 + 2 * v + hi;
            dd0[v] = __expf(gl - sg[(unsigned) p0 / 3u]) * d0[v];
            dd1[v] = __expf(gl - sg[(unsigned) p1 / 3u]) * d1[v];
            dd2[v] = __expf(gl - sg[(unsigned) p2 / 3u]) * d2[v];
        }
        const gdp_h16 db0 = gdp_acc_to_b(dd0, ps);
        const gdp_h16 db1 = gdp_acc_to_b(dd1, ps);
        const gdp_h16 db2 = gdp_acc_to_b(dd2, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < GDP_SK / 16; ++j) {
            s[j] = s[j] * eg;
            s[j] = gdp_mma(gdp_ldT(sk, GDP_KP, 16 * j,  0, lo), db0, s[j]);
            s[j] = gdp_mma(gdp_ldT(sk, GDP_KP, 16 * j, 16, lo), db1, s[j]);
            s[j] = gdp_mma(gdp_ldT(sk, GDP_KP, 16 * j, 32, lo), db2, s[j]);
        }
        gdp_lds_wait();
    }

    // Store final state S[128 x 16] (column contiguous).
    float * s_out = a.state + (int64_t) h * GDP_SK * GDP_SV + col * GDP_SK;
#pragma unroll
    for (int j = 0; j < GDP_SK / 16; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            s_out[16 * j + 2 * v + hi] = s[j][v];
        }
    }
}

#endif // GGML_USE_HIP

} // namespace

bool ggml_cuda_gdp_wmma_usable(const ggml_tensor * dst) {
#ifndef GGML_USE_HIP
    (void) dst;
    return false;
#else
    // Live-reloadable via POST /dev/reconfigure (GGML_CUDA_GDP_WMMA=1 enables chunked FP16 WMMA prefill).
    GGML_DEV_ENV_BOOL(enabled, "GGML_CUDA_GDP_WMMA", false);
    GGML_DEV_ENV_INT(min_t_raw, "GGML_CUDA_GDP_WMMA_MIN_T", 32);
    const int min_t = std::max(1, min_t_raw);
    if (!enabled) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc)) {
        return false;
    }
    const ggml_tensor * q  = dst->src[0];
    const ggml_tensor * k  = dst->src[1];
    const ggml_tensor * v  = dst->src[2];
    const ggml_tensor * g  = dst->src[3];
    const ggml_tensor * b  = dst->src[4];
    const ggml_tensor * st = dst->src[5];
    const int K    = ggml_get_op_params_i32(dst, 0);
    const int r_hh = ggml_get_op_params_i32(dst, 2);
    const int64_t tail = K > 1 ? (int64_t) K : 0;
    if (r_hh != GDP_R) {
        return false;
    }
    if (q->ne[0] != GDP_SK || v->ne[0] != GDP_SV || v->ne[3] != 1 || v->ne[2] - tail < min_t) {
        return false;
    }
    if (q->ne[1] != st->ne[2] || q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) ||
        v->nb[0] != sizeof(float) || g->nb[0] != sizeof(float) || b->nb[0] != sizeof(float)) {
        return false;
    }
    // 16-byte alignment required for vectorized float4 loads in prep & scan kernels.
    if ((((uintptr_t) q->data | (uintptr_t) k->data | q->nb[1] | q->nb[2] | k->nb[1] | k->nb[2]) & 15u) != 0) {
        return false;
    }
    return true;
#endif
}

size_t ggml_cuda_gdp_wmma_scratch_size(int64_t n_tokens, int64_t H) {
    const int64_t n_chunks = (n_tokens + GDP_CK - 1) / GDP_CK;
    return (size_t) n_chunks * (size_t) H * (size_t) GDP_TP_HALVES * sizeof(uint16_t);
}

void ggml_cuda_gdp_wmma_launch(const ggml_cuda_gdp_wmma_args & args, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("[gdp-wmma] RDNA3 FP16 WMMA rank-3 Householder prefill active (S_k=%d, S_v=%d, C=%d, M=%d)\n",
                      GDP_SK, GDP_SV, GDP_CK, GDP_M);
    }
    const int64_t n_chunks = (args.n_tokens + GDP_CK - 1) / GDP_CK;
    _Float16 * tp = reinterpret_cast<_Float16 *>(args.scratch);
    gdp_wmma_prep_kernel<<<dim3((unsigned) args.H, (unsigned) n_chunks, 1), dim3(128, 1, 1), 0, stream>>>(args, tp);
    gdp_wmma_scan_kernel<<<dim3((unsigned) args.H, GDP_SV / 16, 1), dim3(32, 1, 1), 0, stream>>>(args, tp);
#else
    (void) args;
    (void) stream;
    GGML_ABORT("ggml_cuda_gdp_wmma_launch called on non-HIP target");
#endif
}
