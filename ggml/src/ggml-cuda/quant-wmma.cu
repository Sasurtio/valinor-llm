// Universal Multi-Quant FP16 WMMA Engine v5 for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
//
// Two-Tier Architecture (28 GGUF quant formats, zero extra VRAM, zero quantize_q8_1 pass):
//   - Tier 1 — In-Place 64-Row 128B-Aligned Planar FP16 WMMA (25 major GGUF quant types):
//       IQ3_S, IQ3_XXS, Q3_K, IQ4_XS, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, Q8_0, Q4_K, Q5_K, Q6_K,
//       IQ4_NL, MXFP4, NVFP4, Q4_0, Q4_1, Q5_0, Q5_1, Q2_0, IQ1_S, IQ1_M, IQ4_KS, IQ4_K, IQ3_KS.
//       * Zero permanent VRAM overhead: 64 * sizeof(block) is ALWAYS an exact multiple of 128B,
//         repacked in-place once via a <= 32 MiB chunk scratch buffer (identical safety model to q4k-planar).
//       * Decode (T = 1..16): 4 waves (128 threads) per 64-row band, 4.6 KiB double-buffered sX LDS ONLY
//         (zero sRaw, zero sW, zero sRed, 100%-coalesced non-duplicate HBM loads, hi-split half-decode,
//         compact L1 FP16 LUTs, single-launch L2-coherent self-reducing split-K).
//       * Fused SwiGLU (gate+up): all 25 homogeneous types + 18 hot heterogeneous dynamic-quant pairs.
//       * Fused Multi-Mat (Q/K/V/gate): up to 8 same-type planar matrices sharing sX.
//       * Prefill (T >= 17): 8-wave (256-thread) on-the-fly Planar64 -> LDS FP16 WMMA (BM=128, BN=128, BK=64).
//       * Universal safe fallback: k_p64_dequant_f16_t -> temp FP16 buffer if any non-WMMA op touches it.
//   - Tier 2 — Unrepacked Zero-sW Direct-to-WMMA Fallback (all 28 types, N % 64 != 0, or GGML_CUDA_QUANT_WMMA_PLANAR=0):
//       Covers IQ3_K, IQ5_K, IQ6_K and any tensor not eligible for in-place 64-row planar repacking.

#include "quant-wmma.cuh"
#include "q4k-planar.cuh"
#include "q8-planar.cuh"
#include "mmvq.cuh"
#include "dequantize.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(GGML_USE_HIP)
#define QWMMA_HIP 1
#if defined(RDNA3)
#define QWMMA_DEVICE 1
#elif defined(RDNA4)
#define QWMMA_DEVICE 1
#define QWMMA_GFX12 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 v2h  __attribute__((ext_vector_type(2)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
#if defined(QWMMA_GFX12)
using vfrag = v8h;
#else
using vfrag = v16h;
#endif
struct u4 { uint32_t x, y, z, w; };

constexpr int QWMMA_SX_STRIDE = 264;

static __host__ __device__ constexpr int qwmma_sb_bytes_constexpr(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:    return sizeof(block_q2_K);         // 84
        case GGML_TYPE_Q3_K:    return sizeof(block_q3_K);         // 110
        case GGML_TYPE_Q4_K:    return sizeof(block_q4_K);         // 144
        case GGML_TYPE_Q5_K:    return sizeof(block_q5_K);         // 176
        case GGML_TYPE_Q6_K:    return sizeof(block_q6_K);         // 210
        case GGML_TYPE_IQ3_S:   return sizeof(block_iq3_s);        // 110
        case GGML_TYPE_IQ3_XXS: return sizeof(block_iq3_xxs);      // 98
        case GGML_TYPE_IQ4_XS:  return sizeof(block_iq4_xs);       // 136
        case GGML_TYPE_IQ2_S:   return sizeof(block_iq2_s);        // 82
        case GGML_TYPE_IQ2_XS:  return sizeof(block_iq2_xs);       // 74
        case GGML_TYPE_IQ2_XXS: return sizeof(block_iq2_xxs);      // 66
        case GGML_TYPE_IQ1_S:   return sizeof(block_iq1_s);        // 50
        case GGML_TYPE_IQ1_M:   return sizeof(block_iq1_m);        // 56
        case GGML_TYPE_IQ4_NL:  return 8 * sizeof(block_iq4_nl);   // 144
        case GGML_TYPE_MXFP4:   return 8 * sizeof(block_mxfp4);    // 136
        case GGML_TYPE_NVFP4:   return 4 * sizeof(block_nvfp4);    // 144
        case GGML_TYPE_Q8_0:    return 8 * sizeof(block_q8_0);     // 272
        case GGML_TYPE_Q4_0:    return 8 * sizeof(block_q4_0);     // 144
        case GGML_TYPE_Q4_1:    return 8 * sizeof(block_q4_1);     // 160
        case GGML_TYPE_Q5_0:    return 8 * sizeof(block_q5_0);     // 176
        case GGML_TYPE_Q5_1:    return 8 * sizeof(block_q5_1);     // 192
        case GGML_TYPE_Q2_0:    return 4 * sizeof(block_q2_0);     // 72
        case GGML_TYPE_IQ3_KS:  return sizeof(block_iq3_ks);       // 104
        case GGML_TYPE_IQ4_KS:  return sizeof(block_iq4_ks);       // 140
        case GGML_TYPE_IQ3_K:   return sizeof(block_iq3_k);        // 110
        case GGML_TYPE_IQ4_K:   return sizeof(block_iq4_k);        // 144
        case GGML_TYPE_IQ5_K:   return sizeof(block_iq5_k);        // 176
        case GGML_TYPE_IQ6_K:   return sizeof(block_iq6_k);        // 212
        default:                return 0;
    }
}

static __host__ __device__ constexpr bool qwmma_planar_supported_constexpr(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_KS:
        case GGML_TYPE_IQ4_K:
        case GGML_TYPE_IQ3_KS:
            return true;
        default:
            return false;
    }
}

static __device__ __forceinline__ int qwmma_readfirstlane(const int v) {
#if defined(QWMMA_DEVICE)
    return __builtin_amdgcn_readfirstlane(v);
#else
    return v;
#endif
}

static __device__ __forceinline__ v8f wmma_f16(const vfrag a, const vfrag b, const v8f c) {
#if defined(QWMMA_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(QWMMA_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif
}

static __device__ __forceinline__ vfrag load_a_frag(const _Float16 * p, const int hi) {
#if defined(QWMMA_GFX12)
    return __builtin_bit_cast(v8h, *(const u4 *) (p + 8 * hi));
#else
    GGML_UNUSED(hi);
    struct { u4 a, b; } t{ *(const u4 *) p, *(const u4 *) (p + 8) };
    return __builtin_bit_cast(v16h, t);
#endif
}

static __device__ __forceinline__ vfrag make_b_frag(const u4 mine, const int hi) {
#if defined(QWMMA_GFX12)
    GGML_UNUSED(hi);
    return __builtin_bit_cast(v8h, mine);
#elif defined(QWMMA_DEVICE)
    const u4 other = {
        __shfl_xor(mine.x, 16, 32),
        __shfl_xor(mine.y, 16, 32),
        __shfl_xor(mine.z, 16, 32),
        __shfl_xor(mine.w, 16, 32)
    };
    struct { u4 lo, hi; } t{ hi ? other : mine, hi ? mine : other };
    return __builtin_bit_cast(v16h, t);
#else
    GGML_UNUSED_VARS(mine, hi);
    return vfrag{};
#endif
}

static __device__ __forceinline__ uint32_t pack_f16x2(const float a, const float b) {
#if defined(QWMMA_GFX12)
    return ggml_cuda_pack_f16x2_rtz(a, b);
#else
    const v2h v = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, v);
#endif
}

static __device__ __forceinline__ uint32_t pack_v2h(const v2h v) {
    return __builtin_bit_cast(uint32_t, v);
}

static __device__ __forceinline__ v2h unpack_v2h(const uint32_t u) {
    return __builtin_bit_cast(v2h, u);
}

static __device__ __forceinline__ v2h splat_v2h(const float f) {
    const _Float16 h = (_Float16) f;
    return v2h{ h, h };
}

static __device__ __forceinline__ u4 fetch_x8_f16(
        const char * __restrict__ X, const size_t nbx, const int tok, const int T, const int k_col) {
    if (tok < T) {
        const float4 * p = (const float4 *) (X + (size_t) tok * nbx + (size_t) k_col * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
    }
    return u4{ 0u, 0u, 0u, 0u };
}

static __device__ __forceinline__ void store_glc_f32(float * p, const float v) {
#if defined(QWMMA_DEVICE)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float load_glc_f32(const float * p) {
#if defined(QWMMA_DEVICE)
    return __hip_atomic_load(const_cast<float *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}

// =========================================================================================================
// Tier 1: In-Place 64-Row 128B-Aligned Planar Traits & Generic Kernels (25 GGUF Quant Types!)
// =========================================================================================================

#include "quant-wmma-planar-traits.cuh"

// One-time in-place 64-row planar repacker
template <ggml_type WT>
static __global__ void __launch_bounds__(256)
k_p64_repack_t(const char * __restrict__ src, char * __restrict__ dst, const int64_t n_bands, const int64_t n_sb) {
    constexpr size_t SB_B   = p64_traits<WT>::SB_BYTES;
    constexpr size_t TILE_B = p64_traits<WT>::TILE_BYTES;
    const int64_t total = n_bands * n_sb * 64;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     r64  = (int) (idx & 63);
        const int64_t t    = idx >> 6;
        const int64_t sb   = t % n_sb;
        const int64_t band = t / n_sb;
        const char * s_blk = src + ((size_t) (band * 64 + r64) * (size_t) n_sb + (size_t) sb) * SB_B;
        char *       d_til = dst + ((size_t) band * (size_t) n_sb + (size_t) sb) * TILE_B;
        p64_traits<WT>::repack_row(s_blk, d_til, r64);
    }
}

// Forward declare unrepacked 8-weight decoder for optional 32-row tail band when N % 64 == 32 (e.g. TP=2 output.weight)
template <ggml_type WT>
static __device__ __forceinline__ u4 dequant8_unrepacked_t(const void * raw, const int k_col);

// Universal safe fallback: Planar64 (+ optional 32-row unrepacked tail) -> dense FP16 [N][K]
template <ggml_type WT>
static __global__ void __launch_bounds__(256)
k_p64_dequant_f16_t(const char * __restrict__ src, half * __restrict__ dst, const int64_t N, const int64_t n_sb) {
    constexpr size_t SB_B   = p64_traits<WT>::SB_BYTES;
    constexpr size_t TILE_B = p64_traits<WT>::TILE_BYTES;
    const int64_t K          = n_sb * 256;
    const int64_t n_bands64  = N / 64;
    const int64_t total_p64  = n_bands64 * n_sb * 128;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total_p64; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     tid128 = (int) (idx & 127);
        const int     r64    = (tid128 >> 5) * 16 + (tid128 & 15);
        const int     hi     = (tid128 >> 4) & 1;
        const int64_t t      = idx >> 7;
        const int64_t sb     = t % n_sb;
        const int64_t band   = t / n_sb;
        const char *  tile   = src + ((size_t) band * (size_t) n_sb + (size_t) sb) * TILE_B;
        const auto    hdr    = p64_traits<WT>::load_hdr(tile, r64);
        _Float16 * out_row   = (_Float16 *) (dst + (size_t) (band * 64 + r64) * (size_t) K + (size_t) sb * 256u);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const auto raw = p64_traits<WT>::load_raw2(tile, p, tid128, r64);
            u4 w[4];
            p64_traits<WT>::decode_pair(hdr, raw, p, hi, w);
            const int k0 = p * 64 + hi * 8;
            *(u4 *) (out_row + k0 +  0) = w[0];
            *(u4 *) (out_row + k0 + 16) = w[1];
            *(u4 *) (out_row + k0 + 32) = w[2];
            *(u4 *) (out_row + k0 + 48) = w[3];
        }
    }
    const int64_t tail_rows = N - n_bands64 * 64;
    if (tail_rows > 0) {
        const int64_t total_tail = tail_rows * n_sb * 32;
        const size_t  nbw = (size_t) n_sb * SB_B;
        for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total_tail; idx += (int64_t) gridDim.x * blockDim.x) {
            const int     g8  = (int) (idx & 31);
            const int64_t t   = idx >> 5;
            const int64_t sb  = t % n_sb;
            const int64_t row = n_bands64 * 64 + (t / n_sb);
            const char *  raw = src + (size_t) row * nbw + (size_t) sb * SB_B;
            _Float16 * out_row = (_Float16 *) (dst + (size_t) row * (size_t) K + (size_t) sb * 256u);
            *(u4 *) (out_row + g8 * 8) = dequant8_unrepacked_t<WT>(raw, g8 * 8);
        }
    }
}

// Planar64 Decode Kernel (T = 1..16): 4 waves (128 threads) = 64 rows/WG, 4.6 KiB sX LDS ONLY,
// software-pipelined next-p raw HBM weight prefetch overlapping L1 LUT + dequant + 4 WMMAs!
// Handles N % 64 == 32 seamlessly via a zero-overhead tail band for the last 32 unrepacked rows.
template <ggml_type WT>
static __global__ void __launch_bounds__(128)
k_p64_decode_t(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const float * __restrict__ x_scale,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    constexpr size_t SB_B   = p64_traits<WT>::SB_BYTES;
    constexpr size_t TILE_B = p64_traits<WT>::TILE_BYTES;
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x; // 0..127
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r64  = wave * 16 + l16;

    const int band = (int) blockIdx.x;
    const int sk   = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k;
    const int sb1  = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    const int x_tok = tid >> 3;
    const int x_q4  = (tid & 7) * 8;
    *(u4 *) &sX[0][x_tok][x_q4] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4);
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;
    const int row = band * 64 + r64;

    if (band < (N >> 6)) {
        const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * TILE_B;
        auto cur_hdr = p64_traits<WT>::load_hdr(tile, r64);
        auto cur_raw = p64_traits<WT>::load_raw2(tile, 0, tid, r64);

        for (int sb = sb0; sb < sb1; ++sb, tile += TILE_B) {
            typename p64_traits<WT>::Hdr nxt_hdr{};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int  buf      = p & 1;
                const int  nbuf     = buf ^ 1;
                const bool has_next = (p < 3) || (sb + 1 < sb1);

                typename p64_traits<WT>::Raw2 nxt_raw{};
                u4 rx0{};
                if (has_next) {
                    if (p < 3) {
                        nxt_raw = p64_traits<WT>::load_raw2(tile, p + 1, tid, r64);
                        rx0     = fetch_x8_f16(X, nbx, x_tok, T, sb * 256 + (p + 1) * 64 + x_q4);
                    } else {
                        const char * ntile = tile + TILE_B;
                        nxt_hdr = p64_traits<WT>::load_hdr(ntile, r64);
                        nxt_raw = p64_traits<WT>::load_raw2(ntile, 0, tid, r64);
                        rx0     = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_q4);
                    }
                }

                u4 w[4];
                p64_traits<WT>::decode_pair(cur_hdr, cur_raw, p, hi, w);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(w[0], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(w[1], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(w[2], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(w[3], hi), acc);

                cur_raw = nxt_raw;
                if (has_next) {
                    *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                    ggml_cuda_lds_barrier();
                }
            }
            cur_hdr = nxt_hdr;
        }
    } else {
        const size_t nbw = (size_t) n_sb * SB_B;
        const bool r_ok = row < N;
        const char * w_row = r_ok ? (W + (size_t) row * nbw) : W;
        for (int sb = sb0; sb < sb1; ++sb) {
            const char * raw_sb = w_row + (size_t) sb * SB_B;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int  buf      = p & 1;
                const int  nbuf     = buf ^ 1;
                const bool has_next = (p < 3) || (sb + 1 < sb1);
                u4 rx0{};
                if (has_next) {
                    const int next_base = (p < 3) ? (sb * 256 + (p + 1) * 64) : ((sb + 1) * 256);
                    rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_base + x_q4);
                }
                const int k0 = p * 64 + hi * 8;
                const u4 w0 = r_ok ? dequant8_unrepacked_t<WT>(raw_sb, k0 +  0) : u4{ 0u, 0u, 0u, 0u };
                const u4 w1 = r_ok ? dequant8_unrepacked_t<WT>(raw_sb, k0 + 16) : u4{ 0u, 0u, 0u, 0u };
                const u4 w2 = r_ok ? dequant8_unrepacked_t<WT>(raw_sb, k0 + 32) : u4{ 0u, 0u, 0u, 0u };
                const u4 w3 = r_ok ? dequant8_unrepacked_t<WT>(raw_sb, k0 + 48) : u4{ 0u, 0u, 0u, 0u };
                acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(w0, hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(w1, hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(w2, hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(w3, hi), acc);
                if (has_next) {
                    *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                    ggml_cuda_lds_barrier();
                }
            }
        }
    }

    const float sc_val = x_scale ? *x_scale : 1.0f;
    if (split_k <= 1) {
        if (row < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
                const int m = 8 * hi + e;
#else
                const int m = 2 * e + hi;
#endif
                if (m < T) {
                    Y[(size_t) m * ldy + row] = acc[e] * sc_val;
                }
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 64u;
    float * p_band = partial + (size_t) band * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + (size_t) m * 64u + r64, acc[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 64;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 6;
            const int r = idx & 63;
            if (band * 64 + r < N) {
                float sum = load_glc_f32(p_band + idx);
                for (int s = 1; s < split_k; ++s) {
                    sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
                }
                Y[(size_t) m * ldy + (band * 64 + r)] = sum * sc_val;
            }
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// Planar64 Fused Gate + Up + SwiGLU Decode Kernel (homogeneous OR heterogeneous <WT_G, WT_U>!)
template <ggml_type WT_G, ggml_type WT_U>
static __global__ void __launch_bounds__(128)
k_p64_glu_t(
        const char * __restrict__ Wg,
        const char * __restrict__ Wu,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const float * __restrict__ g_scale,
        const float * __restrict__ u_scale,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    constexpr size_t TILE_G = p64_traits<WT_G>::TILE_BYTES;
    constexpr size_t TILE_U = p64_traits<WT_U>::TILE_BYTES;
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x;
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r64  = wave * 16 + l16;

    const int band = (int) blockIdx.x;
    const int sk   = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k;
    const int sb1  = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    const int x_tok = tid >> 3;
    const int x_q4  = (tid & 7) * 8;
    *(u4 *) &sX[0][x_tok][x_q4] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4);
    ggml_cuda_lds_barrier();

    v8f acc_g = (v8f) 0.0f;
    v8f acc_u = (v8f) 0.0f;
    const char * tile_g = Wg + ((size_t) band * (size_t) n_sb + (size_t) sb0) * TILE_G;
    const char * tile_u = Wu + ((size_t) band * (size_t) n_sb + (size_t) sb0) * TILE_U;
    auto cur_hdr_g = p64_traits<WT_G>::load_hdr(tile_g, r64);
    auto cur_hdr_u = p64_traits<WT_U>::load_hdr(tile_u, r64);
    auto cur_raw_g = p64_traits<WT_G>::load_raw2(tile_g, 0, tid, r64);
    auto cur_raw_u = p64_traits<WT_U>::load_raw2(tile_u, 0, tid, r64);

    for (int sb = sb0; sb < sb1; ++sb, tile_g += TILE_G, tile_u += TILE_U) {
        typename p64_traits<WT_G>::Hdr nxt_hdr_g{};
        typename p64_traits<WT_U>::Hdr nxt_hdr_u{};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int  buf      = p & 1;
            const int  nbuf     = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            typename p64_traits<WT_G>::Raw2 nxt_raw_g{};
            typename p64_traits<WT_U>::Raw2 nxt_raw_u{};
            u4 rx0{};
            if (has_next) {
                if (p < 3) {
                    nxt_raw_g = p64_traits<WT_G>::load_raw2(tile_g, p + 1, tid, r64);
                    nxt_raw_u = p64_traits<WT_U>::load_raw2(tile_u, p + 1, tid, r64);
                    rx0       = fetch_x8_f16(X, nbx, x_tok, T, sb * 256 + (p + 1) * 64 + x_q4);
                } else {
                    const char * ntg = tile_g + TILE_G;
                    const char * ntu = tile_u + TILE_U;
                    nxt_hdr_g = p64_traits<WT_G>::load_hdr(ntg, r64);
                    nxt_hdr_u = p64_traits<WT_U>::load_hdr(ntu, r64);
                    nxt_raw_g = p64_traits<WT_G>::load_raw2(ntg, 0, tid, r64);
                    nxt_raw_u = p64_traits<WT_U>::load_raw2(ntu, 0, tid, r64);
                    rx0       = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_q4);
                }
            }

            u4 wg[4];
            p64_traits<WT_G>::decode_pair(cur_hdr_g, cur_raw_g, p, hi, wg);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(wg[0], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(wg[1], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(wg[2], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(wg[3], hi), acc_g);

            u4 wu[4];
            p64_traits<WT_U>::decode_pair(cur_hdr_u, cur_raw_u, p, hi, wu);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(wu[0], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(wu[1], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(wu[2], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(wu[3], hi), acc_u);

            cur_raw_g = nxt_raw_g;
            cur_raw_u = nxt_raw_u;
            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                ggml_cuda_lds_barrier();
            }
        }
        cur_hdr_g = nxt_hdr_g;
        cur_hdr_u = nxt_hdr_u;
    }

    const float gs = g_scale ? *g_scale : 1.0f;
    const float us = u_scale ? *u_scale : 1.0f;
    const int row = band * 64 + r64;
    if (split_k <= 1) {
        if (row < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
                const int m = 8 * hi + e;
#else
                const int m = 2 * e + hi;
#endif
                if (m < T) {
                    const float g = acc_g[e] * gs;
                    const float v = acc_u[e] * us;
                    Y[(size_t) m * ldy + row] = (g / (1.0f + expf(-g))) * v;
                }
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 64u * 2u;
    float * p_band = partial + (size_t) band * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + ((size_t) m * 64u + r64) * 2u + 0u, acc_g[e]);
            store_glc_f32(p_sk + ((size_t) m * 64u + r64) * 2u + 1u, acc_u[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 64;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 6;
            const int r = idx & 63;
            if (band * 64 + r < N) {
                float g = load_glc_f32(p_band + (size_t) idx * 2u + 0u);
                float v = load_glc_f32(p_band + (size_t) idx * 2u + 1u);
                for (int s = 1; s < split_k; ++s) {
                    g += load_glc_f32(p_band + (size_t) s * band_stride + (size_t) idx * 2u + 0u);
                    v += load_glc_f32(p_band + (size_t) s * band_stride + (size_t) idx * 2u + 1u);
                }
                g *= gs;
                v *= us;
                Y[(size_t) m * ldy + (band * 64 + r)] = (g / (1.0f + expf(-g))) * v;
            }
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// Universal dynamic Planar64 tile-pair decoder (uniform SGPR switch over all 25 Planar64 quant types)
// Used by k_p64_multi_hetero (heterogeneous Q+K+V+gate fusion) and k_p64_glu_dynamic (all 625 heterogeneous GLU pairs!).
static __device__ __noinline__ void p64_decode_tile_p_any(
        const ggml_type wt, const char * __restrict__ tile,
        const int p, const int tid, const int r64, const int hi, u4 out[4]) {
    switch (wt) {
#define P64_DYN_CASE(WT) \
        case WT: { \
            const auto hdr = p64_traits<WT>::load_hdr(tile, r64); \
            const auto raw = p64_traits<WT>::load_raw2(tile, p, tid, r64); \
            p64_traits<WT>::decode_pair(hdr, raw, p, hi, out); \
            return; \
        }
        P64_DYN_CASE(GGML_TYPE_IQ3_S)
        P64_DYN_CASE(GGML_TYPE_IQ3_XXS)
        P64_DYN_CASE(GGML_TYPE_Q3_K)
        P64_DYN_CASE(GGML_TYPE_IQ4_XS)
        P64_DYN_CASE(GGML_TYPE_Q2_K)
        P64_DYN_CASE(GGML_TYPE_IQ2_S)
        P64_DYN_CASE(GGML_TYPE_IQ2_XS)
        P64_DYN_CASE(GGML_TYPE_IQ2_XXS)
        P64_DYN_CASE(GGML_TYPE_Q8_0)
        P64_DYN_CASE(GGML_TYPE_Q4_K)
        P64_DYN_CASE(GGML_TYPE_Q5_K)
        P64_DYN_CASE(GGML_TYPE_Q6_K)
        P64_DYN_CASE(GGML_TYPE_IQ4_NL)
        P64_DYN_CASE(GGML_TYPE_MXFP4)
        P64_DYN_CASE(GGML_TYPE_NVFP4)
        P64_DYN_CASE(GGML_TYPE_Q4_0)
        P64_DYN_CASE(GGML_TYPE_Q4_1)
        P64_DYN_CASE(GGML_TYPE_Q5_0)
        P64_DYN_CASE(GGML_TYPE_Q5_1)
        P64_DYN_CASE(GGML_TYPE_Q2_0)
        P64_DYN_CASE(GGML_TYPE_IQ1_S)
        P64_DYN_CASE(GGML_TYPE_IQ1_M)
        P64_DYN_CASE(GGML_TYPE_IQ4_KS)
        P64_DYN_CASE(GGML_TYPE_IQ4_K)
        P64_DYN_CASE(GGML_TYPE_IQ3_KS)
#undef P64_DYN_CASE
        default:
            out[0] = out[1] = out[2] = out[3] = u4{ 0u, 0u, 0u, 0u };
            return;
    }
}

// Universal fallback fused SwiGLU for ANY rare heterogeneous (WT_G, WT_U) pair among all 25 Planar64 quant types!
static __global__ void __launch_bounds__(128)
k_p64_glu_dynamic(
        const char * __restrict__ Wg, const ggml_type tg, const size_t tile_g_bytes,
        const char * __restrict__ Wu, const ggml_type tu, const size_t tile_u_bytes,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const float * __restrict__ g_scale,
        const float * __restrict__ u_scale,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x;
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r64  = wave * 16 + l16;

    const int band = (int) blockIdx.x;
    const int sk   = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k;
    const int sb1  = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) return;

    const int x_tok = tid >> 3;
    const int x_q4  = (tid & 7) * 8;
    *(u4 *) &sX[0][x_tok][x_q4] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4);
    ggml_cuda_lds_barrier();

    v8f acc_g = (v8f) 0.0f;
    v8f acc_u = (v8f) 0.0f;
    const char * tile_g = Wg + ((size_t) band * (size_t) n_sb + (size_t) sb0) * tile_g_bytes;
    const char * tile_u = Wu + ((size_t) band * (size_t) n_sb + (size_t) sb0) * tile_u_bytes;

    for (int sb = sb0; sb < sb1; ++sb, tile_g += tile_g_bytes, tile_u += tile_u_bytes) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int  buf      = p & 1;
            const int  nbuf     = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);
            u4 rx0{};
            if (has_next) {
                const int next_base = (p < 3) ? (sb * 256 + (p + 1) * 64) : ((sb + 1) * 256);
                rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_base + x_q4);
            }
            u4 wg[4];
            p64_decode_tile_p_any(tg, tile_g, p, tid, r64, hi, wg);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(wg[0], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(wg[1], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(wg[2], hi), acc_g);
            acc_g = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(wg[3], hi), acc_g);

            u4 wu[4];
            p64_decode_tile_p_any(tu, tile_u, p, tid, r64, hi, wu);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(wu[0], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(wu[1], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(wu[2], hi), acc_u);
            acc_u = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(wu[3], hi), acc_u);

            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                ggml_cuda_lds_barrier();
            }
        }
    }

    const float gs = g_scale ? *g_scale : 1.0f;
    const float us = u_scale ? *u_scale : 1.0f;
    const int row = band * 64 + r64;
    if (split_k <= 1) {
        if (row < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
                const int m = 8 * hi + e;
#else
                const int m = 2 * e + hi;
#endif
                if (m < T) {
                    const float g = acc_g[e] * gs;
                    const float v = acc_u[e] * us;
                    Y[(size_t) m * ldy + row] = (g / (1.0f + expf(-g))) * v;
                }
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 64u * 2u;
    float * p_band = partial + (size_t) band * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + ((size_t) m * 64u + r64) * 2u + 0u, acc_g[e]);
            store_glc_f32(p_sk + ((size_t) m * 64u + r64) * 2u + 1u, acc_u[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 64;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 6;
            const int r = idx & 63;
            if (band * 64 + r < N) {
                float g = load_glc_f32(p_band + (size_t) idx * 2u + 0u);
                float v = load_glc_f32(p_band + (size_t) idx * 2u + 1u);
                for (int s = 1; s < split_k; ++s) {
                    g += load_glc_f32(p_band + (size_t) s * band_stride + (size_t) idx * 2u + 0u);
                    v += load_glc_f32(p_band + (size_t) s * band_stride + (size_t) idx * 2u + 1u);
                }
                g *= gs;
                v *= us;
                Y[(size_t) m * ldy + (band * 64 + r)] = (g / (1.0f + expf(-g))) * v;
            }
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// Planar64 Multi-Mat Decode Kernel (up to 8 homogeneous OR heterogeneous matrices sharing sX in ONE launch!)
struct p64_multi_desc {
    const char * W[8];
    float *      Y[8];
    size_t       ldy[8];
    size_t       tile_bytes[8];
    ggml_type    type[8];
    int          band_off[9];
    int          n_mats;
};

template <ggml_type WT>
static __global__ void __launch_bounds__(128)
k_p64_multi_t(
        const p64_multi_desc desc,
        const char * __restrict__ X,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int n_sb,
        const size_t nbx, const int split_k) {
    constexpr size_t TILE_B = p64_traits<WT>::TILE_BYTES;
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x;
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r64  = wave * 16 + l16;

    const int gband = (int) blockIdx.x;
    const int sk    = (int) blockIdx.y;
    const int sb0   = (sk * n_sb) / split_k;
    const int sb1   = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    int mi = 0;
#pragma unroll
    for (int m = 1; m < 8; ++m) {
        if (m < desc.n_mats && gband >= desc.band_off[m]) {
            mi = m;
        }
    }
    const char * W    = desc.W[mi];
    float *      Y    = desc.Y[mi];
    const size_t ldy  = desc.ldy[mi];
    const int    band = gband - desc.band_off[mi];

    const int x_tok = tid >> 3;
    const int x_q4  = (tid & 7) * 8;
    *(u4 *) &sX[0][x_tok][x_q4] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4);
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * TILE_B;
    auto cur_hdr = p64_traits<WT>::load_hdr(tile, r64);
    auto cur_raw = p64_traits<WT>::load_raw2(tile, 0, tid, r64);

    for (int sb = sb0; sb < sb1; ++sb, tile += TILE_B) {
        typename p64_traits<WT>::Hdr nxt_hdr{};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int  buf      = p & 1;
            const int  nbuf     = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            typename p64_traits<WT>::Raw2 nxt_raw{};
            u4 rx0{};
            if (has_next) {
                if (p < 3) {
                    nxt_raw = p64_traits<WT>::load_raw2(tile, p + 1, tid, r64);
                    rx0     = fetch_x8_f16(X, nbx, x_tok, T, sb * 256 + (p + 1) * 64 + x_q4);
                } else {
                    const char * ntile = tile + TILE_B;
                    nxt_hdr = p64_traits<WT>::load_hdr(ntile, r64);
                    nxt_raw = p64_traits<WT>::load_raw2(ntile, 0, tid, r64);
                    rx0     = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_q4);
                }
            }

            u4 w[4];
            p64_traits<WT>::decode_pair(cur_hdr, cur_raw, p, hi, w);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(w[0], hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(w[1], hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(w[2], hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(w[3], hi), acc);

            cur_raw = nxt_raw;
            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                ggml_cuda_lds_barrier();
            }
        }
        cur_hdr = nxt_hdr;
    }

    const int row = band * 64 + r64;
    if (split_k <= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
            const int m = 8 * hi + e;
#else
            const int m = 2 * e + hi;
#endif
            if (m < T) {
                Y[(size_t) m * ldy + row] = acc[e];
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 64u;
    float * p_band = partial + (size_t) gband * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + (size_t) m * 64u + r64, acc[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[gband], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[gband], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 64;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 6;
            const int r = idx & 63;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) m * ldy + (band * 64 + r)] = sum;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[gband], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[gband] = 0u;
#endif
        }
    }
}

// Heterogeneous Planar64 Multi-Mat Decode Kernel (fuses up to 8 mixed-quant projections e.g. Q+K+V+gate into 1 launch!)
// Each WG owns a single 64-row band of one matrix mi -> zero intra-WG divergence on wtype!
static __global__ void __launch_bounds__(128)
k_p64_multi_hetero(
        const p64_multi_desc desc,
        const char * __restrict__ X,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int n_sb,
        const size_t nbx, const int split_k) {
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x;
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r64  = wave * 16 + l16;

    const int gband = (int) blockIdx.x;
    const int sk    = (int) blockIdx.y;
    const int sb0   = (sk * n_sb) / split_k;
    const int sb1   = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) return;

    int mi = 0;
#pragma unroll
    for (int m = 1; m < 8; ++m) {
        if (m < desc.n_mats && gband >= desc.band_off[m]) {
            mi = m;
        }
    }
    const char *    W      = desc.W[mi];
    float *         Y      = desc.Y[mi];
    const size_t    ldy    = desc.ldy[mi];
    const size_t    tile_b = desc.tile_bytes[mi];
    const ggml_type wtype  = desc.type[mi];
    const int       band   = gband - desc.band_off[mi];

    const int x_tok = tid >> 3;
    const int x_q4  = (tid & 7) * 8;
    *(u4 *) &sX[0][x_tok][x_q4] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4);
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * tile_b;

    // Fast path for the 10 hottest dynamic-quant attention types (zero function-call overhead, pipelined per-sb!)
    auto run_typed = [&](auto tag) {
        constexpr ggml_type WT = decltype(tag)::value;
        constexpr size_t TB = p64_traits<WT>::TILE_BYTES;
        const char * t = tile;
        auto cur_hdr = p64_traits<WT>::load_hdr(t, r64);
        auto cur_raw = p64_traits<WT>::load_raw2(t, 0, tid, r64);
        for (int sb = sb0; sb < sb1; ++sb, t += TB) {
            typename p64_traits<WT>::Hdr nxt_hdr{};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int  buf      = p & 1;
                const int  nbuf     = buf ^ 1;
                const bool has_next = (p < 3) || (sb + 1 < sb1);
                typename p64_traits<WT>::Raw2 nxt_raw{};
                u4 rx0{};
                if (has_next) {
                    if (p < 3) {
                        nxt_raw = p64_traits<WT>::load_raw2(t, p + 1, tid, r64);
                        rx0     = fetch_x8_f16(X, nbx, x_tok, T, sb * 256 + (p + 1) * 64 + x_q4);
                    } else {
                        const char * nt = t + TB;
                        nxt_hdr = p64_traits<WT>::load_hdr(nt, r64);
                        nxt_raw = p64_traits<WT>::load_raw2(nt, 0, tid, r64);
                        rx0     = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_q4);
                    }
                }
                u4 w[4];
                p64_traits<WT>::decode_pair(cur_hdr, cur_raw, p, hi, w);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(w[0], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(w[1], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(w[2], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(w[3], hi), acc);
                cur_raw = nxt_raw;
                if (has_next) {
                    *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                    ggml_cuda_lds_barrier();
                }
            }
            cur_hdr = nxt_hdr;
        }
    };
    if (wtype == GGML_TYPE_IQ3_S) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ3_S>{});
    } else if (wtype == GGML_TYPE_IQ3_XXS) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ3_XXS>{});
    } else if (wtype == GGML_TYPE_Q3_K) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q3_K>{});
    } else if (wtype == GGML_TYPE_IQ2_S) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ2_S>{});
    } else if (wtype == GGML_TYPE_IQ2_XS) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XS>{});
    } else if (wtype == GGML_TYPE_Q8_0) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
    } else if (wtype == GGML_TYPE_Q2_K) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q2_K>{});
    } else if (wtype == GGML_TYPE_IQ4_XS) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ4_XS>{});
    } else if (wtype == GGML_TYPE_IQ2_XXS) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ2_XXS>{});
    } else if (wtype == GGML_TYPE_Q4_K) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q4_K>{});
    } else if (wtype == GGML_TYPE_NVFP4) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_NVFP4>{});
    } else if (wtype == GGML_TYPE_IQ1_S) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ1_S>{});
    } else if (wtype == GGML_TYPE_IQ1_M) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_IQ1_M>{});
    } else if (wtype == GGML_TYPE_Q5_K) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q5_K>{});
    } else if (wtype == GGML_TYPE_Q6_K) {
        run_typed(std::integral_constant<ggml_type, GGML_TYPE_Q6_K>{});
    } else {
        // Universal fallback for any remaining Planar64 type (Q4_0/1, Q5_0/1, Q2_0, MXFP4, IQ4_NL/K/KS, IQ3_KS)
        for (int sb = sb0; sb < sb1; ++sb, tile += tile_b) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int  buf      = p & 1;
                const int  nbuf     = buf ^ 1;
                const bool has_next = (p < 3) || (sb + 1 < sb1);
                u4 rx0{};
                if (has_next) {
                    const int next_base = (p < 3) ? (sb * 256 + (p + 1) * 64) : ((sb + 1) * 256);
                    rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_base + x_q4);
                }
                u4 w[4];
                p64_decode_tile_p_any(wtype, tile, p, tid, r64, hi, w);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), make_b_frag(w[0], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), make_b_frag(w[1], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), make_b_frag(w[2], hi), acc);
                acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), make_b_frag(w[3], hi), acc);
                if (has_next) {
                    *(u4 *) &sX[nbuf][x_tok][x_q4] = rx0;
                    ggml_cuda_lds_barrier();
                }
            }
        }
    }

    const int row = band * 64 + r64;
    if (split_k <= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
            const int m = 8 * hi + e;
#else
            const int m = 2 * e + hi;
#endif
            if (m < T) {
                Y[(size_t) m * ldy + row] = acc[e];
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 64u;
    float * p_band = partial + (size_t) gband * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + (size_t) m * 64u + r64, acc[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[gband], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[gband], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 64;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 6;
            const int r = idx & 63;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) m * ldy + (band * 64 + r)] = sum;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[gband], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[gband] = 0u;
#endif
        }
    }
}

// Planar64 Prefill Kernel (T >= 17): On-the-fly Planar64 -> LDS FP16 WMMA (BM=128, BN=256, BK=64)
// 256 threads (8 waves): 55.3 KiB LDS, 4x4=16 WMMAs/ks (matching q4k-planar arithmetic intensity!),
// prefetching A + pass-0 raw weights across WMMAs and overlapping pass-1 HBM loads with pass-0 decode (0 spills!).
constexpr int P64_BM = 128, P64_BN = 256, P64_BK = 64, P64_LDK = P64_BK + 8, P64_GM = 8;

template <ggml_type WT>
static __global__ void __launch_bounds__(256)
k_p64_prefill_t(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const float * __restrict__ x_scale,
        const int M, const int N, const int K,
        const size_t nbx, const size_t ldy) {
    constexpr size_t TILE_B = p64_traits<WT>::TILE_BYTES;
    __shared__ __align__(16) _Float16 sA[P64_BM][P64_LDK]; // 18,432 B
    __shared__ __align__(16) _Float16 sB[P64_BN][P64_LDK]; // 36,864 B

    const int tid   = (int) threadIdx.x; // 0..255
    const int wave  = qwmma_readfirstlane(tid >> 5);
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int wm    = wave & 1;   // 0..1 -> 64 M-rows/wave (4 x 16)
    const int wn    = wave >> 1;  // 0..3 -> 64 N-rows/wave (4 x 16)

    const int num_m = (M + P64_BM - 1) / P64_BM;
    const int num_n = (N + P64_BN - 1) / P64_BN;
    const int b     = (int) blockIdx.x;
    const int group = b / (P64_GM * num_n);
    const int first_m = group * P64_GM;
    const int gsize = min(P64_GM, num_m - first_m);
    const int m0    = (first_m + (b % (P64_GM * num_n)) % gsize) * P64_BM;
    const int n0    = ((b % (P64_GM * num_n)) / gsize) * P64_BN;

    const int sr = tid >> 3, sq = tid & 7; // A loader: 32 rows x 4 passes = 128 rows
    // B loader: 256 threads = 2 bands of 64 rows per pass x 2 passes = 256 rows!
    const int b_half  = tid >> 7;          // 0..1
    const int tid128  = tid & 127;
    const int r64_b   = (tid128 >> 5) * 16 + (tid128 & 15);
    const int hi_b    = (tid128 >> 4) & 1;
    const int n_sb    = K >> 8;
    const int n_bands = N >> 6;
    const int band_b0 = min((n0 >> 6) + b_half,     n_bands - 1);
    const int band_b1 = min((n0 >> 6) + 2 + b_half, n_bands - 1);
    const char * W_band0 = W + (size_t) band_b0 * (size_t) n_sb * TILE_B;
    const char * W_band1 = W + (size_t) band_b1 * (size_t) n_sb * TILE_B;
    const int sB_row0 = b_half * 64 + r64_b;
    const int sB_row1 = (2 + b_half) * 64 + r64_b;

    const auto ldA = [&](const int k0, const int r) -> u4 {
        const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
    };

    u4 ra0, ra1, ra2, ra3;
    typename p64_traits<WT>::Hdr  rh0{}, rh1{};
    typename p64_traits<WT>::Raw2 rr0;
    int rp_cur = 0, rsb_cur = 0;

    // Load A + pass-0 compressed B during WMMA loop; cache superblock headers rh0/rh1 once per 256 cols!
    const auto load_raw = [&](const int k0) {
        ra0 = ldA(k0, sr +  0);
        ra1 = ldA(k0, sr + 32);
        ra2 = ldA(k0, sr + 64);
        ra3 = ldA(k0, sr + 96);
        rsb_cur = k0 >> 8;
        rp_cur  = (k0 >> 6) & 3;
        const char * tile0 = W_band0 + (size_t) rsb_cur * TILE_B;
        if (rp_cur == 0) {
            rh0 = p64_traits<WT>::load_hdr(tile0, r64_b);
            rh1 = p64_traits<WT>::load_hdr(W_band1 + (size_t) rsb_cur * TILE_B, r64_b);
        }
        rr0 = p64_traits<WT>::load_raw2(tile0, rp_cur, tid128, r64_b);
    };

    // Store A, overlap pass-1 raw B load with pass-0 decode, then store both halves into sB!
    const auto store_ab = [&]() {
        *(u4 *) &sA[sr +  0][8 * sq] = ra0;
        *(u4 *) &sA[sr + 32][8 * sq] = ra1;
        *(u4 *) &sA[sr + 64][8 * sq] = ra2;
        *(u4 *) &sA[sr + 96][8 * sq] = ra3;

        const char * tile1 = W_band1 + (size_t) rsb_cur * TILE_B;
        const auto rr1 = p64_traits<WT>::load_raw2(tile1, rp_cur, tid128, r64_b);

        u4 rb0[4];
        p64_traits<WT>::decode_pair(rh0, rr0, rp_cur, hi_b, rb0);
        *(u4 *) &sB[sB_row0][hi_b * 8 +  0] = rb0[0];
        *(u4 *) &sB[sB_row0][hi_b * 8 + 16] = rb0[1];
        *(u4 *) &sB[sB_row0][hi_b * 8 + 32] = rb0[2];
        *(u4 *) &sB[sB_row0][hi_b * 8 + 48] = rb0[3];

        u4 rb1[4];
        p64_traits<WT>::decode_pair(rh1, rr1, rp_cur, hi_b, rb1);
        *(u4 *) &sB[sB_row1][hi_b * 8 +  0] = rb1[0];
        *(u4 *) &sB[sB_row1][hi_b * 8 + 16] = rb1[1];
        *(u4 *) &sB[sB_row1][hi_b * 8 + 32] = rb1[2];
        *(u4 *) &sB[sB_row1][hi_b * 8 + 48] = rb1[3];
    };

    v8f acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (v8f) 0.0f;
        }
    }

    load_raw(0);
    store_ab();
    ggml_cuda_lds_barrier();

    const int ar = 64 * wm + l16;
    const int br = 64 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += P64_BK) {
        const bool more = k0 + P64_BK < K;
        if (more) {
            load_raw(k0 + P64_BK);
        }
#pragma unroll
        for (int ks = 0; ks < P64_BK; ks += 16) {
            const vfrag a0 = load_a_frag(&sA[ar +  0][ks], hi);
            const vfrag a1 = load_a_frag(&sA[ar + 16][ks], hi);
            const vfrag a2 = load_a_frag(&sA[ar + 32][ks], hi);
            const vfrag a3 = load_a_frag(&sA[ar + 48][ks], hi);
            const vfrag b0 = load_a_frag(&sB[br +  0][ks], hi);
            const vfrag b1 = load_a_frag(&sB[br + 16][ks], hi);
            const vfrag b2 = load_a_frag(&sB[br + 32][ks], hi);
            const vfrag b3 = load_a_frag(&sB[br + 48][ks], hi);
#define P64_PF_ROW(i, a)                    \
    acc[i][0] = wmma_f16(a, b0, acc[i][0]); \
    acc[i][1] = wmma_f16(a, b1, acc[i][1]); \
    acc[i][2] = wmma_f16(a, b2, acc[i][2]); \
    acc[i][3] = wmma_f16(a, b3, acc[i][3]);
            P64_PF_ROW(0, a0) P64_PF_ROW(1, a1) P64_PF_ROW(2, a2) P64_PF_ROW(3, a3)
#undef P64_PF_ROW
#if defined(QWMMA_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(QWMMA_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();
            store_ab();
            ggml_cuda_lds_barrier();
        }
    }

    const float sc_val = x_scale ? *x_scale : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int g_n = n0 + 64 * wn + 16 * j + l16;
            if (g_n < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
                    const int g_m = m0 + 64 * wm + 16 * i + 8 * hi + e;
#else
                    const int g_m = m0 + 64 * wm + 16 * i + 2 * e + hi;
#endif
                    if (g_m < M) {
                        Y[(size_t) g_m * ldy + g_n] = acc[i][j][e] * sc_val;
                    }
                }
            }
        }
    }
}

// =========================================================================================================
// Tier 2: Unrepacked Zero-sW Direct-to-WMMA Fallback (for IQ3_K/IQ5_K/IQ6_K, N%64!=0, or PLANAR=0)
// =========================================================================================================

template <ggml_type WT>
struct sb_raw_regs_t {
    static constexpr int BYTES     = qwmma_sb_bytes_constexpr(WT);
    static constexpr bool ALIGN4   = (BYTES & 3) == 0;
    static constexpr int N32       = ALIGN4 ? (BYTES >> 2) : ((BYTES + 2) >> 2);
    static constexpr int RAW_WORDS = N32 | 1;
    static constexpr int NW        = (N32 + 31) / 32;
    uint32_t w[NW > 0 ? NW : 1];
};

template <ggml_type WT>
static __device__ __forceinline__ sb_raw_regs_t<WT> fetch_sb_regs_t(
        const char * __restrict__ src, const int lane) {
    sb_raw_regs_t<WT> r;
    constexpr int N32 = sb_raw_regs_t<WT>::N32;
    const uint32_t * __restrict__ p;
    if constexpr (sb_raw_regs_t<WT>::ALIGN4) {
        p = (const uint32_t *) src;
    } else {
        const ptrdiff_t off2 = (ptrdiff_t) (((uintptr_t) src) & 2u);
        p = (const uint32_t *) (src - off2);
    }
#pragma unroll
    for (int k = 0; k < sb_raw_regs_t<WT>::NW; ++k) {
        const int idx = lane + k * 32;
        if (idx < N32) {
            r.w[k] = p[idx];
        }
    }
    return r;
}

template <ggml_type WT>
static __device__ __forceinline__ void write_sb_regs_to_lds_t(
        uint32_t * __restrict__ dst32, const sb_raw_regs_t<WT> & r, const int lane) {
    constexpr int N32 = sb_raw_regs_t<WT>::N32;
#pragma unroll
    for (int k = 0; k < sb_raw_regs_t<WT>::NW; ++k) {
        const int idx = lane + k * 32;
        if (idx < N32) {
            dst32[idx] = r.w[k];
        }
    }
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq3_s(const void * raw, const int k_col) {
    const block_iq3_s * x = (const block_iq3_s *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const uint16_t qs2 = ((const uint16_t *) x->qs)[4 * ib + il];
    const uint32_t qh  = x->qh[ib];
    const uint2 g1 = g_p64_iq3s_f16[(qs2 & 0xFFu) | ((qh << (8 - 2 * il)) & 256u)];
    const uint2 g2 = g_p64_iq3s_f16[(qs2 >> 8   ) | ((qh << (7 - 2 * il)) & 256u)];
    const v2h d2 = splat_v2h(__half2float(x->d) * (float) (8 + 16 * ((x->scales[ib >> 1] >> (4 * (ib & 1))) & 0xF)));
    return p64_signs_scale_h8(g1.x, g1.y, g2.x, g2.y, x->signs[4 * ib + il], d2);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq3_xxs(const void * raw, const int k_col) {
    const block_iq3_xxs * x = (const block_iq3_xxs *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const uint16_t qs2 = ((const uint16_t *) x->qs)[4 * ib + il];
    const uint16_t * gas = (const uint16_t *) (x->qs + QK_K / 4) + 2 * ib;
    const uint2 g1 = g_p64_iq3xxs_f16[qs2 & 0xFFu];
    const uint2 g2 = g_p64_iq3xxs_f16[qs2 >> 8];
    const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
    const v2h d2 = splat_v2h(__half2float(x->d) * (0.5f + (float) (aux32 >> 28)) * 4.0f);
    return p64_signs_scale_h8(g1.x, g1.y, g2.x, g2.y, g_p64_ksigns[(aux32 >> (7 * il)) & 127u], d2);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q3_K(const void * raw, const int k_col) {
    const block_q3_K * x = (const block_q3_K *) raw;
    const int ib16 = k_col >> 4, half8 = (k_col >> 3) & 1, n = ib16 >> 3, j = (ib16 >> 1) & 3, is0 = ib16 & 1;
    const uint32_t m = 1u << (4 * n + j);
    const int shift = 2 * j;
    const int us = ib16 <  4 ? ((x->scales[ib16 - 0] & 0xF) | (((x->scales[ib16 + 8] >> 0) & 3) << 4)) :
                   ib16 <  8 ? ((x->scales[ib16 - 0] & 0xF) | (((x->scales[ib16 + 4] >> 2) & 3) << 4)) :
                   ib16 < 12 ? ((x->scales[ib16 - 8] >>  4) | (((x->scales[ib16 + 0] >> 4) & 3) << 4)) :
                               ((x->scales[ib16 - 8] >>  4) | (((x->scales[ib16 - 4] >> 6) & 3) << 4));
    const v2h dl2 = splat_v2h(__half2float(x->d) * (float) (us - 32));
    const int l0 = 16 * is0 + 8 * half8;
    const uint16_t * q16 = (const uint16_t *) (x->qs + 32 * n + l0);
    const uint16_t * hm16 = (const uint16_t *) (x->hmask + l0);
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t qv = q16[g], hv = hm16[g];
        const v2h q2 = { (_Float16) ((int) (((qv     ) >> shift) & 3u) - ((hv & m) ? 0 : 4)),
                         (_Float16) ((int) (((qv >> 8) >> shift) & 3u) - (((hv >> 8) & m) ? 0 : 4)) };
        op[g] = pack_v2h(q2 * dl2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq4_xs(const void * raw, const int k_col) {
    const block_iq4_xs * x = (const block_iq4_xs *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const int ls = (((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((x->scales_h >> (2 * ib)) & 3) << 4)) - 32;
    const v2h d2 = splat_v2h(__half2float(x->d) * (float) ls * 64.0f);
    const uint32_t * q32 = (const uint32_t *) (x->qs + 16 * ib + j0);
    const uint32_t w0 = q32[0] >> (half16 * 4), w1 = q32[1] >> (half16 * 4);
    const uint32_t i0 = (w0 & 0x0Fu) | ((w0 >>  4) & 0xF0u), i1 = ((w0 >> 16) & 0x0Fu) | ((w0 >> 20) & 0xF0u);
    const uint32_t i2 = (w1 & 0x0Fu) | ((w1 >>  4) & 0xF0u), i3 = ((w1 >> 16) & 0x0Fu) | ((w1 >> 20) & 0xF0u);
    return u4{
        pack_v2h(unpack_v2h(g_p64_iq4nl_pair[i0]) * d2), pack_v2h(unpack_v2h(g_p64_iq4nl_pair[i1]) * d2),
        pack_v2h(unpack_v2h(g_p64_iq4nl_pair[i2]) * d2), pack_v2h(unpack_v2h(g_p64_iq4nl_pair[i3]) * d2)
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q2_K(const void * raw, const int k_col) {
    const block_q2_K * x = (const block_q2_K *) raw;
    const int ib16 = k_col >> 4, half8 = (k_col >> 3) & 1, n = ib16 >> 3, qgrp = (ib16 >> 1) & 3, is0 = ib16 & 1;
    const float2 dm = __half22float2(x->dm);
    const uint8_t sc = x->scales[ib16];
    const v2h dl2 = splat_v2h(dm.x * (float) (sc & 0xF)), nml2 = splat_v2h(-dm.y * (float) (sc >> 4));
    const uint32_t * q32 = (const uint32_t *) (x->qs + 32 * n + 16 * is0 + 8 * half8);
    const uint32_t w0 = q32[0] >> (2 * qgrp), w1 = q32[1] >> (2 * qgrp);
    return u4{
        pack_v2h(v2h{ (_Float16) (int) (w0 & 3u),         (_Float16) (int) ((w0 >>  8) & 3u) } * dl2 + nml2),
        pack_v2h(v2h{ (_Float16) (int) ((w0 >> 16) & 3u), (_Float16) (int) ((w0 >> 24) & 3u) } * dl2 + nml2),
        pack_v2h(v2h{ (_Float16) (int) (w1 & 3u),         (_Float16) (int) ((w1 >>  8) & 3u) } * dl2 + nml2),
        pack_v2h(v2h{ (_Float16) (int) ((w1 >> 16) & 3u), (_Float16) (int) ((w1 >> 24) & 3u) } * dl2 + nml2)
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq2_s(const void * raw, const int k_col) {
    const block_iq2_s * x = (const block_iq2_s *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const int idx = x->qs[4 * ib + il] | (((uint32_t) x->qh[ib] << (8 - 2 * il)) & 0x300u);
    const u4 g = g_p64_iq2s_f16[idx];
    const v2h d2 = splat_v2h(__half2float(x->d) * (0.5f + (float) ((x->scales[ib] >> (4 * (il >> 1))) & 0xF)) * 2.0f);
    return p64_signs_scale_h8(g.x, g.y, g.z, g.w, x->qs[QK_K / 8 + 4 * ib + il], d2);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq2_xs(const void * raw, const int k_col) {
    const block_iq2_xs * x = (const block_iq2_xs *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const uint16_t q2 = x->qs[4 * ib + il];
    const u4 g = g_p64_iq2xs_f16[q2 & 511u];
    const v2h d2 = splat_v2h(__half2float(x->d) * (0.5f + (float) ((x->scales[ib] >> (4 * (il >> 1))) & 0xF)) * 2.0f);
    return p64_signs_scale_h8(g.x, g.y, g.z, g.w, g_p64_ksigns[q2 >> 9], d2);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq2_xxs(const void * raw, const int k_col) {
    const block_iq2_xxs * x = (const block_iq2_xxs *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const uint16_t * q2 = x->qs + 4 * ib;
    const u4 g = g_p64_iq2xxs_f16[((const uint8_t *) q2)[il]];
    const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
    const v2h d2 = splat_v2h(__half2float(x->d) * (0.5f + (float) (aux32 >> 28)) * 2.0f);
    return p64_signs_scale_h8(g.x, g.y, g.z, g.w, g_p64_ksigns[(aux32 >> (7 * il)) & 127u], d2);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q4_K(const void * raw, const int k_col) {
    const block_q4_K * x = (const block_q4_K *) raw;
    const int il64 = k_col >> 6, half32 = (k_col >> 5) & 1, j0 = k_col & 31, is = 2 * il64 + half32;
    uint8_t sc, mn; get_scale_min_k4(is, x->scales, sc, mn);
    const float2 dm = __half22float2(x->dm);
    const v2h dl2 = splat_v2h(dm.x * (float) sc), nm2 = splat_v2h(-dm.y * (float) mn);
    const uint32_t * q32 = (const uint32_t *) (x->qs + 32 * il64 + j0);
    const uint32_t w0 = q32[0] >> (half32 * 4), w1 = q32[1] >> (half32 * 4);
    return u4{
        pack_v2h(v2h{ (_Float16) (int) (w0 & 0xFu),         (_Float16) (int) ((w0 >>  8) & 0xFu) } * dl2 + nm2),
        pack_v2h(v2h{ (_Float16) (int) ((w0 >> 16) & 0xFu), (_Float16) (int) ((w0 >> 24) & 0xFu) } * dl2 + nm2),
        pack_v2h(v2h{ (_Float16) (int) (w1 & 0xFu),         (_Float16) (int) ((w1 >>  8) & 0xFu) } * dl2 + nm2),
        pack_v2h(v2h{ (_Float16) (int) ((w1 >> 16) & 0xFu), (_Float16) (int) ((w1 >> 24) & 0xFu) } * dl2 + nm2)
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q5_K(const void * raw, const int k_col) {
    const block_q5_K * x = (const block_q5_K *) raw;
    const int il64 = k_col >> 6, half32 = (k_col >> 5) & 1, j0 = k_col & 31, is = 2 * il64 + half32;
    uint8_t sc, mn; get_scale_min_k4(is, x->scales, sc, mn);
    const float2 dm = __half22float2(x->dm);
    const v2h dl2 = splat_v2h(dm.x * (float) sc), nm2 = splat_v2h(-dm.y * (float) mn);
    const uint32_t hm = 1u << is;
    const uint8_t * ql = x->qs + 32 * il64 + j0, * qh = x->qh + j0;
    const int sh = half32 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const v2h q2 = { (_Float16) ((int) ((ql[2 * g + 0] >> sh) & 0xF) + ((qh[2 * g + 0] & hm) ? 16 : 0)),
                         (_Float16) ((int) ((ql[2 * g + 1] >> sh) & 0xF) + ((qh[2 * g + 1] & hm) ? 16 : 0)) };
        op[g] = pack_v2h(q2 * dl2 + nm2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q6_K(const void * raw, const int k_col) {
    const block_q6_K * x = (const block_q6_K *) raw;
    const int ib16 = k_col >> 4, half8 = (k_col >> 3) & 1, ip = ib16 >> 3, qgrp = (ib16 >> 1) & 3, is0 = ib16 & 1;
    const v2h dl2 = splat_v2h(__half2float(x->d) * (float) x->scales[ib16]);
    const int il_base = 16 * is0 + 8 * half8;
    const uint16_t * ql16 = (const uint16_t *) (x->ql + 64 * ip + ((qgrp & 1) ? 32 : 0) + il_base);
    const uint16_t * qh16 = (const uint16_t *) (x->qh + 32 * ip + il_base);
    const int ql_sh = (qgrp & 2) ? 4 : 0, qh_sh = 2 * qgrp;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t qlv = ql16[g], qhv = qh16[g];
        const v2h q2 = { (_Float16) ((int) (((qlv >> ql_sh) & 0xFu) | (((qhv >> qh_sh) & 3u) << 4)) - 32),
                         (_Float16) ((int) ((((qlv >> 8) >> ql_sh) & 0xFu) | ((((qhv >> 8) >> qh_sh) & 3u) << 4)) - 32) };
        op[g] = pack_v2h(q2 * dl2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q8_0(const void * raw, const int k_col) {
    const block_q8_0 * x = (const block_q8_0 *) raw;
    const int ib = k_col >> 5, j0 = k_col & 31;
    const float d = __half2float(x[ib].d);
    const int8_t * qs = x[ib].qs + j0;
    return u4{
        pack_f16x2(d * (float) qs[0], d * (float) qs[1]), pack_f16x2(d * (float) qs[2], d * (float) qs[3]),
        pack_f16x2(d * (float) qs[4], d * (float) qs[5]), pack_f16x2(d * (float) qs[6], d * (float) qs[7])
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq1_s(const void * raw, const int k_col) {
    const block_iq1_s * x = (const block_iq1_s *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const float delta = (x->qh[ib] & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const float d = __half2float(x->d) * (float) (2 * ((x->qh[ib] >> 12) & 7) + 1);
    return p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[x->qs[4 * ib + il] | (((x->qh[ib] >> (3 * il)) & 7u) << 8)], d, delta);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq1_m(const void * raw, const int k_col) {
    const block_iq1_m * x = (const block_iq1_m *) raw;
    const int ib = k_col >> 5, il = (k_col >> 3) & 3;
    const uint16_t * sc = (const uint16_t *) x->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u);
    const int ib16 = 2 * ib + (il >> 1);
    const float d = __half2float(scale.f16) * (float) (2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 7) + 1);
    const float delta = (x->qh[ib16] & (0x08u << (4 * (il & 1)))) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
    return p64_traits<GGML_TYPE_IQ1_S>::dec8_iq1(iq1s_grid_gpu[x->qs[4 * ib + il] | (((x->qh[ib16] >> (4 * (il & 1))) & 7u) << 8)], d, delta);
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq4_nl(const void * raw, const int k_col) {
    const block_iq4_nl * x = (const block_iq4_nl *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const v2h d2 = splat_v2h(__half2float(x[ib].d) * 64.0f);
    const uint16_t * q16 = (const uint16_t *) (x[ib].qs + j0);
    const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = q16[g] >> sh;
        op[g] = pack_v2h(unpack_v2h(g_p64_iq4nl_pair[(w & 0x0Fu) | ((w >> 4) & 0xF0u)]) * d2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_mxfp4(const void * raw, const int k_col) {
    const block_mxfp4 * x = (const block_mxfp4 *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const v2h d2 = splat_v2h(ggml_cuda_e8m0_to_fp32(x[ib].e));
    const uint8_t * qs = x[ib].qs + j0;
    const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t i = ((qs[2 * g + 0] >> sh) & 0x0Fu) | (((qs[2 * g + 1] >> sh) & 0x0Fu) << 4);
        op[g] = pack_v2h(unpack_v2h(g_p64_mxfp4_pair[i]) * d2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_nvfp4(const void * raw, const int k_col) {
    const block_nvfp4 * x = (const block_nvfp4 *) raw;
    const int b = k_col >> 6, sub = (k_col >> 4) & 3, half8 = (k_col >> 3) & 1;
    const v2h d2 = splat_v2h(ggml_cuda_ue4m3_to_fp32(x[b].d[sub]));
    const uint32_t * q32 = (const uint32_t *) (x[b].qs + sub * 8);
    const uint32_t w0 = q32[0] >> (half8 * 4), w1 = q32[1] >> (half8 * 4);
    return u4{
        pack_v2h(unpack_v2h(g_p64_nvfp4_pair[(w0 & 0x0Fu) | ((w0 >>  4) & 0xF0u)]) * d2),
        pack_v2h(unpack_v2h(g_p64_nvfp4_pair[((w0 >> 16) & 0x0Fu) | ((w0 >> 20) & 0xF0u)]) * d2),
        pack_v2h(unpack_v2h(g_p64_nvfp4_pair[(w1 & 0x0Fu) | ((w1 >>  4) & 0xF0u)]) * d2),
        pack_v2h(unpack_v2h(g_p64_nvfp4_pair[((w1 >> 16) & 0x0Fu) | ((w1 >> 20) & 0xF0u)]) * d2)
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q4_0(const void * raw, const int k_col) {
    const block_q4_0 * x = (const block_q4_0 *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const v2h d2 = splat_v2h(__half2float(x[ib].d));
    const uint8_t * qs = x[ib].qs + j0; const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        op[g] = pack_v2h(v2h{ (_Float16) ((int) ((qs[2 * g + 0] >> sh) & 0xF) - 8),
                              (_Float16) ((int) ((qs[2 * g + 1] >> sh) & 0xF) - 8) } * d2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q4_1(const void * raw, const int k_col) {
    const block_q4_1 * x = (const block_q4_1 *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const float2 dm = __half22float2(x[ib].dm);
    const v2h d2 = splat_v2h(dm.x), m2 = splat_v2h(dm.y);
    const uint8_t * qs = x[ib].qs + j0; const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        op[g] = pack_v2h(v2h{ (_Float16) (int) ((qs[2 * g + 0] >> sh) & 0xF),
                              (_Float16) (int) ((qs[2 * g + 1] >> sh) & 0xF) } * d2 + m2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q5_0(const void * raw, const int k_col) {
    const block_q5_0 * x = (const block_q5_0 *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const v2h d2 = splat_v2h(__half2float(x[ib].d));
    uint32_t qh; memcpy(&qh, x[ib].qh, 4);
    const uint8_t * qs = x[ib].qs + j0; const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = j0 + 2 * g + 0, i1 = j0 + 2 * g + 1;
        const int xh0 = half16 ? ((qh >> (i0 + 12)) & 0x10) : (((qh >> i0) << 4) & 0x10);
        const int xh1 = half16 ? ((qh >> (i1 + 12)) & 0x10) : (((qh >> i1) << 4) & 0x10);
        op[g] = pack_v2h(v2h{ (_Float16) (((int) ((qs[2 * g + 0] >> sh) & 0xF) | xh0) - 16),
                              (_Float16) (((int) ((qs[2 * g + 1] >> sh) & 0xF) | xh1) - 16) } * d2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q5_1(const void * raw, const int k_col) {
    const block_q5_1 * x = (const block_q5_1 *) raw;
    const int ib = k_col >> 5, half16 = (k_col >> 4) & 1, j0 = ((k_col >> 3) & 1) * 8;
    const float2 dm = __half22float2(x[ib].dm);
    const v2h d2 = splat_v2h(dm.x), m2 = splat_v2h(dm.y);
    uint32_t qh; memcpy(&qh, x[ib].qh, 4);
    const uint8_t * qs = x[ib].qs + j0; const int sh = half16 * 4;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = j0 + 2 * g + 0, i1 = j0 + 2 * g + 1;
        const int xh0 = half16 ? ((qh >> (i0 + 12)) & 0x10) : (((qh >> i0) << 4) & 0x10);
        const int xh1 = half16 ? ((qh >> (i1 + 12)) & 0x10) : (((qh >> i1) << 4) & 0x10);
        op[g] = pack_v2h(v2h{ (_Float16) ((int) ((qs[2 * g + 0] >> sh) & 0xF) | xh0),
                              (_Float16) ((int) ((qs[2 * g + 1] >> sh) & 0xF) | xh1) } * d2 + m2);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_q2_0(const void * raw, const int k_col) {
    const block_q2_0 * x = (const block_q2_0 *) raw;
    const int ib = k_col >> 6, b0 = (k_col & 63) >> 2;
    const v2h d2 = splat_v2h(__half2float(x[ib].d));
    const uint32_t q0 = x[ib].qs[b0 + 0], q1 = x[ib].qs[b0 + 1];
    return u4{
        pack_v2h(v2h{ (_Float16) ((int) ((q0 >> 0) & 3u) - 1), (_Float16) ((int) ((q0 >> 2) & 3u) - 1) } * d2),
        pack_v2h(v2h{ (_Float16) ((int) ((q0 >> 4) & 3u) - 1), (_Float16) ((int) ((q0 >> 6) & 3u) - 1) } * d2),
        pack_v2h(v2h{ (_Float16) ((int) ((q1 >> 0) & 3u) - 1), (_Float16) ((int) ((q1 >> 2) & 3u) - 1) } * d2),
        pack_v2h(v2h{ (_Float16) ((int) ((q1 >> 4) & 3u) - 1), (_Float16) ((int) ((q1 >> 6) & 3u) - 1) } * d2)
    };
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq3_ks(const void * raw, const int k_col) {
    const block_iq3_ks * x = (const block_iq3_ks *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31;
    const uint8_t * qs = x->qs + 32 * (ib32 >> 2) + j0, * qh = x->qh + j0;
    const uint16_t extra = x->extra;
    const int ls = (int) (((x->scales[ib32 & 3] >> (4 * (ib32 >> 2))) & 0xf) | (((extra >> ib32) & 1) << 4)) - 16;
    const float d = __half2float(x->d) * (float) ls;
    const int8_t * vals = ((extra >> (8 + ib32)) & 1) ? (iq3nl_values + 8) : iq3nl_values;
    const int sh_l = 2 * (ib32 & 3), sh_h = ib32 & 7;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = ((qs[2 * g + 0] >> sh_l) & 3) | (((qh[2 * g + 0] >> sh_h) & 1) << 2);
        const int i1 = ((qs[2 * g + 1] >> sh_l) & 3) | (((qh[2 * g + 1] >> sh_h) & 1) << 2);
        op[g] = pack_f16x2(d * (float) vals[i0], d * (float) vals[i1]);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq4_ks(const void * raw, const int k_col) {
    const block_iq4_ks * x = (const block_iq4_ks *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31;
    const uint8_t sb = x->scales[ib32];
    const float d = x->d * (float) ((int) (sb & 254) - 127);
    const int8_t * vals = (sb & 1) ? (iq4k_values + 16) : iq4k_values;
    const uint8_t * qs = x->qs + 16 * ib32 + (j0 & 15);
    const int sh = (j0 & 16) ? 4 : 0;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        op[g] = pack_f16x2(d * (float) vals[(qs[2 * g + 0] >> sh) & 0xf],
                           d * (float) vals[(qs[2 * g + 1] >> sh) & 0xf]);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq3_k(const void * raw, const int k_col) {
    const block_iq3_k * x = (const block_iq3_k *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31, ib = 2 * ib32 + (j0 >> 4);
    const uint8_t * qs = x->qs + 32 * (ib32 >> 2) + j0, * qh = x->qh + j0;
    const float d = __half2float(x->d) * (float) ((2 * ((x->scales_l[ib32] >> (4 * (ib & 1))) & 0xf) + 1) * (((x->scales_h >> ib) & 1) ? -1 : 1));
    const int8_t * vals = ((x->extra >> ib) & 1) ? (iq3nl_values + 8) : iq3nl_values;
    const int sh_l = 2 * (ib32 & 3), sh_h = ib32 & 7;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = ((qs[2 * g + 0] >> sh_l) & 3) | (((qh[2 * g + 0] >> sh_h) & 1) << 2);
        const int i1 = ((qs[2 * g + 1] >> sh_l) & 3) | (((qh[2 * g + 1] >> sh_h) & 1) << 2);
        op[g] = pack_f16x2(d * (float) vals[i0], d * (float) vals[i1]);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq4_k(const void * raw, const int k_col) {
    const block_iq4_k * x = (const block_iq4_k *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31, h = j0 >> 4, ib = 2 * ib32 + h;
    const int ls = (((x->scales_l[ib32] >> (4 * h)) & 0xf) | (((x->scales_h[ib32 >> 1] >> (4 * (ib32 & 1) + 2 * h)) & 3) << 4)) - 32;
    const float d = __half2float(x->d) * (float) ls;
    const int8_t * vals = iq4k_values + (((x->extra >> ib) & 1) << 4);
    const uint8_t * qs = x->qs + 16 * ib32 + (j0 & 15);
    const int sh = 4 * h;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        op[g] = pack_f16x2(d * (float) vals[(qs[2 * g + 0] >> sh) & 0xf],
                           d * (float) vals[(qs[2 * g + 1] >> sh) & 0xf]);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq5_k(const void * raw, const int k_col) {
    const block_iq5_k * x = (const block_iq5_k *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31, ib = 2 * ib32 + (j0 >> 4), ib64 = ib32 >> 1, hi = ib32 & 1;
    const int ls = (((x->scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((x->scales_h[ib >> 2] >> (2 * (ib & 3))) & 3) << 4)) - 32;
    const float d = __half2float(x->d) * (float) ls;
    const int8_t * vals = iq5nl_values + (((x->extra >> ib) & 1) << 5);
    const uint8_t * qs = x->qs + 32 * ib64 + j0, * qh = x->qh + 32 * (ib64 >> 2) + j0;
    const int sh = 2 * (ib64 & 3) + hi;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = ((qs[2 * g + 0] >> (4 * hi)) & 0xf) | (((qh[2 * g + 0] >> sh) & 1) << 4);
        const int i1 = ((qs[2 * g + 1] >> (4 * hi)) & 0xf) | (((qh[2 * g + 1] >> sh) & 1) << 4);
        op[g] = pack_f16x2(d * (float) vals[i0], d * (float) vals[i1]);
    }
    return out;
}

static __device__ __forceinline__ u4 dequant8_unrepacked_iq6_k(const void * raw, const int k_col) {
    const block_iq6_k * x = (const block_iq6_k *) raw;
    const int ib32 = k_col >> 5, j0 = k_col & 31, ib = 2 * ib32 + (j0 >> 4), ib64 = ib32 >> 1, hi = ib32 & 1;
    const float d = __half2float(x->d) * (float) x->scales[ib];
    const int8_t * vals = iq6nl_values + (((x->extra >> ib) & 1) << 6);
    const uint8_t * qs = x->qs + 32 * ib64 + j0, * qh = x->qh + 32 * (ib64 >> 1) + j0;
    const int sh = 4 * (ib64 & 1) + 2 * hi;
    u4 out; uint32_t * op = &out.x;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int i0 = ((qs[2 * g + 0] >> (4 * hi)) & 0xf) | (((qh[2 * g + 0] >> sh) & 3) << 4);
        const int i1 = ((qs[2 * g + 1] >> (4 * hi)) & 0xf) | (((qh[2 * g + 1] >> sh) & 3) << 4);
        op[g] = pack_f16x2(d * (float) vals[i0], d * (float) vals[i1]);
    }
    return out;
}

template <ggml_type WT>
static __device__ __forceinline__ u4 dequant8_unrepacked_t(const void * raw, const int k_col) {
    if constexpr      (WT == GGML_TYPE_IQ3_S)   return dequant8_unrepacked_iq3_s(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ3_XXS) return dequant8_unrepacked_iq3_xxs(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q3_K)    return dequant8_unrepacked_q3_K(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ4_XS)  return dequant8_unrepacked_iq4_xs(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q2_K)    return dequant8_unrepacked_q2_K(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ2_S)   return dequant8_unrepacked_iq2_s(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ2_XS)  return dequant8_unrepacked_iq2_xs(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ2_XXS) return dequant8_unrepacked_iq2_xxs(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q4_K)    return dequant8_unrepacked_q4_K(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q5_K)    return dequant8_unrepacked_q5_K(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q6_K)    return dequant8_unrepacked_q6_K(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q8_0)    return dequant8_unrepacked_q8_0(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ1_S)   return dequant8_unrepacked_iq1_s(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ1_M)   return dequant8_unrepacked_iq1_m(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ4_NL)  return dequant8_unrepacked_iq4_nl(raw, k_col);
    else if constexpr (WT == GGML_TYPE_MXFP4)   return dequant8_unrepacked_mxfp4(raw, k_col);
    else if constexpr (WT == GGML_TYPE_NVFP4)   return dequant8_unrepacked_nvfp4(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q4_0)    return dequant8_unrepacked_q4_0(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q4_1)    return dequant8_unrepacked_q4_1(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q5_0)    return dequant8_unrepacked_q5_0(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q5_1)    return dequant8_unrepacked_q5_1(raw, k_col);
    else if constexpr (WT == GGML_TYPE_Q2_0)    return dequant8_unrepacked_q2_0(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ3_KS)  return dequant8_unrepacked_iq3_ks(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ4_KS)  return dequant8_unrepacked_iq4_ks(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ3_K)   return dequant8_unrepacked_iq3_k(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ4_K)   return dequant8_unrepacked_iq4_k(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ5_K)   return dequant8_unrepacked_iq5_k(raw, k_col);
    else if constexpr (WT == GGML_TYPE_IQ6_K)   return dequant8_unrepacked_iq6_k(raw, k_col);
    else return u4{ 0u, 0u, 0u, 0u };
}

static __device__ __forceinline__ void load_x32_to_lds(
        const char * __restrict__ X, const size_t nbx,
        const int tok, const int T, const int col_global,
        _Float16 * __restrict__ dst_row, const int col_lds) {
    if (tok < T) {
        const float4 * p = (const float4 *) (X + (size_t) tok * nbx + (size_t) col_global * sizeof(float));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 a = p[2 * g + 0], b = p[2 * g + 1];
            *(u4 *) (dst_row + col_lds + g * 8) = u4{
                pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(b.x, b.y), pack_f16x2(b.z, b.w)
            };
        }
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            *(u4 *) (dst_row + col_lds + g * 8) = u4{ 0u, 0u, 0u, 0u };
        }
    }
}

template <ggml_type WT>
static __global__ void __launch_bounds__(128)
k_qwmma_unrepacked_decode_t(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const float * __restrict__ x_scale,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbw, const size_t nbx, const size_t ldy, const int split_k) {
    constexpr int RAW_W = sb_raw_regs_t<WT>::RAW_WORDS;
    __shared__ __align__(16) union {
        _Float16 sX[16][QWMMA_SX_STRIDE];
        float    sRed[4][16][16];
    } u;
    __shared__ __align__(16) uint32_t sRaw[16][RAW_W];
    __shared__ int s_is_last;

    const int tid  = (int) threadIdx.x;
    const int wave = qwmma_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int band = (int) blockIdx.x, sk = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k, sb1 = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) return;

    constexpr int SB_BYTES = qwmma_sb_bytes_constexpr(WT);
    const int row0 = band * 16, wrow0 = row0 + wave * 4;
    const int x_tok = tid >> 3, x_col = (tid & 7) * 32;
    const int n_valid = max(0, min(4, N - wrow0));
    const char * wb0 = (n_valid > 0) ? (W + (size_t) (wrow0 + 0) * nbw) : W;
    const char * wb1 = (n_valid > 1) ? (W + (size_t) (wrow0 + 1) * nbw) : W;
    const char * wb2 = (n_valid > 2) ? (W + (size_t) (wrow0 + 2) * nbw) : W;
    const char * wb3 = (n_valid > 3) ? (W + (size_t) (wrow0 + 3) * nbw) : W;

    const bool row_valid = (row0 + l16) < N;
    const int off2_l16 = sb_raw_regs_t<WT>::ALIGN4 ? 0 : (int) (((uintptr_t) (W + (size_t) (row0 + l16) * nbw) >> 1) & 1u);

    sb_raw_regs_t<WT> r0, r1, r2, r3;
    const size_t sb0_off = (size_t) sb0 * (size_t) SB_BYTES;
    if (n_valid > 0) r0 = fetch_sb_regs_t<WT>(wb0 + sb0_off, lane);
    if (n_valid > 1) r1 = fetch_sb_regs_t<WT>(wb1 + sb0_off, lane);
    if (n_valid > 2) r2 = fetch_sb_regs_t<WT>(wb2 + sb0_off, lane);
    if (n_valid > 3) r3 = fetch_sb_regs_t<WT>(wb3 + sb0_off, lane);

    v8f acc = (v8f) 0.0f;
    const int k_base = wave * 64, wloc0 = wave * 4;

    for (int sb = sb0; sb < sb1; ++sb) {
        load_x32_to_lds(X, nbx, x_tok, T, sb * 256 + x_col, u.sX[x_tok], x_col);
        if (n_valid > 0) write_sb_regs_to_lds_t<WT>(sRaw[wloc0 + 0], r0, lane);
        if (n_valid > 1) write_sb_regs_to_lds_t<WT>(sRaw[wloc0 + 1], r1, lane);
        if (n_valid > 2) write_sb_regs_to_lds_t<WT>(sRaw[wloc0 + 2], r2, lane);
        if (n_valid > 3) write_sb_regs_to_lds_t<WT>(sRaw[wloc0 + 3], r3, lane);
        ggml_cuda_lds_barrier();

        if (sb + 1 < sb1) {
            const size_t nxt_off = (size_t) (sb + 1) * (size_t) SB_BYTES;
            if (n_valid > 0) r0 = fetch_sb_regs_t<WT>(wb0 + nxt_off, lane);
            if (n_valid > 1) r1 = fetch_sb_regs_t<WT>(wb1 + nxt_off, lane);
            if (n_valid > 2) r2 = fetch_sb_regs_t<WT>(wb2 + nxt_off, lane);
            if (n_valid > 3) r3 = fetch_sb_regs_t<WT>(wb3 + nxt_off, lane);
        }

        const int off2 = sb_raw_regs_t<WT>::ALIGN4 ? 0 : ((off2_l16 ^ (sb & 1)) & 1);
        const void * raw_l16 = (const void *) ((const char *) sRaw[l16] + (off2 << 1));
#pragma unroll 1
        for (int kp = 0; kp < 64; kp += 16) {
            const vfrag fa = load_a_frag(&u.sX[l16][k_base + kp], hi);
            const u4 w8 = row_valid ? dequant8_unrepacked_t<WT>(raw_l16, k_base + kp + hi * 8) : u4{ 0u, 0u, 0u, 0u };
            acc = wmma_f16(fa, make_b_frag(w8, hi), acc);
        }
        if (sb + 1 < sb1) ggml_cuda_lds_barrier();
    }

    ggml_cuda_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        u.sRed[wave][m][l16] = acc[e];
    }
    ggml_cuda_lds_barrier();

    const float sc_val = x_scale ? *x_scale : 1.0f;
    const int row = row0 + l16;
    if (split_k <= 1) {
        if (wave == 0 && row < N) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
                const int m = 8 * hi + e;
#else
                const int m = 2 * e + hi;
#endif
                if (m < T) {
                    const float sum = ((u.sRed[0][m][l16] + u.sRed[1][m][l16]) + u.sRed[2][m][l16]) + u.sRed[3][m][l16];
                    Y[(size_t) m * ldy + row] = sum * sc_val;
                }
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 16u;
    float * p_band = partial + (size_t) band * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
    if (wave == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(QWMMA_GFX12)
            const int m = 8 * hi + e;
#else
            const int m = 2 * e + hi;
#endif
            if (m < T) {
                const float sum = ((u.sRed[0][m][l16] + u.sRed[1][m][l16]) + u.sRed[2][m][l16]) + u.sRed[3][m][l16];
                store_glc_f32(p_sk + (size_t) m * 16u + l16, sum);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(QWMMA_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 16;
        for (int idx = tid; idx < n_out; idx += 128) {
            const int m = idx >> 4, r = idx & 15;
            if (row0 + r < N) {
                float sum = load_glc_f32(p_band + idx);
                for (int s = 1; s < split_k; ++s) sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
                Y[(size_t) m * ldy + (row0 + r)] = sum * sc_val;
            }
        }
        __syncthreads();
        if (tid == 0) {
#if defined(QWMMA_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// =========================================================================================================
// Per-Device Planar64 Registry, L1 LUT Init, & Split-K Pool (HIP-Graph-Safe!)
// =========================================================================================================

struct qwmma_planar_cache_t {
    std::mutex mu;
    std::unordered_map<const void *, ggml_cuda_quant_wmma_planar_info> map;
    std::unordered_set<const void *> rejected;
    bool luts_ready = false;
};

static qwmma_planar_cache_t g_qwmma_cache[GGML_CUDA_MAX_DEVICES];

static void qwmma_ensure_luts(const int dev, cudaStream_t stream) {
    auto & c = g_qwmma_cache[dev];
    std::lock_guard<std::mutex> lk(c.mu);
    if (!c.luts_ready) {
        k_p64_init_luts<<<1, 256, 0, stream>>>();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        c.luts_ready = true;
    }
}

struct qwmma_splitk_pool {
    std::mutex mu;
    float *    partial     = nullptr;
    size_t     partial_cap = 0;
    uint32_t * done        = nullptr;
    size_t     done_cap    = 0;
};

static qwmma_splitk_pool g_qwmma_pool[GGML_CUDA_MAX_DEVICES];

static bool ensure_qwmma_splitk_pool(
        const int dev, const size_t need_floats, const size_t need_bands,
        float *& out_partial, uint32_t *& out_done) {
    auto & p = g_qwmma_pool[dev];
    std::lock_guard<std::mutex> lk(p.mu);
    if (need_floats > p.partial_cap) {
        if (p.partial) { (void) hipFree(p.partial); p.partial = nullptr; p.partial_cap = 0; }
        const size_t alloc_f = std::max<size_t>(need_floats, 4u * 1024u * 1024u);
        if (hipMalloc((void **) &p.partial, alloc_f * sizeof(float)) != hipSuccess) return false;
        p.partial_cap = alloc_f;
    }
    if (need_bands > p.done_cap) {
        if (p.done) { (void) hipFree(p.done); p.done = nullptr; p.done_cap = 0; }
        const size_t alloc_b = std::max<size_t>(need_bands, 16384u);
        if (hipMalloc((void **) &p.done, alloc_b * sizeof(uint32_t)) != hipSuccess) return false;
        if (hipMemset(p.done, 0, alloc_b * sizeof(uint32_t)) != hipSuccess) return false;
        p.done_cap = alloc_b;
    }
    out_partial = p.partial;
    out_done    = p.done;
    return true;
}

static bool qwmma_planar_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_QUANT_WMMA_PLANAR", true);
    return on;
}

static bool qwmma_arch_supported(const int cc) {
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
}

static int choose_p64_split_k(const int dev, const int n_bands, const int n_sb, const bool is_glu) {
    GGML_DEV_ENV_INT(sk_force, "GGML_CUDA_QUANT_WMMA_SPLITK", 0);
    if (sk_force > 0) return std::min(sk_force, std::max(1, n_sb));
    if (n_sb <= 1) return 1;
    // Note: on RDNA3/4 HIP, devices[dev].nsm reports WGPs (e.g. 42 on RX 7900 XT = 84 CUs),
    // so twg_mult=14 targets ~588 WGs (~7 WGs/CU) for single/multi and ~504 WGs (~6 WGs/CU) for GLU.
    const int n_sm = std::max(1, ggml_cuda_info().devices[dev].nsm);
    GGML_DEV_ENV_INT(twg_mult, "GGML_CUDA_QUANT_WMMA_TWG", 14);
    const int target_wgs = is_glu ? (n_sm * std::max(6, twg_mult - 2)) : (n_sm * std::max(8, twg_mult));
    if (n_bands >= target_wgs) return 1;
    int sk = (target_wgs + n_bands - 1) / n_bands;
    // Keep at least 4 superblocks (1024 K-cols) per split when n_bands already spans >= 2*n_sm WGPs,
    // avoiding excessive L2-bypass partial traffic on small-K projections like attn_o (K=4096).
    const int min_sb_per_split = (n_bands >= n_sm * 2) ? 4 : 2;
    sk = std::min(sk, std::min(8, std::max(1, n_sb / min_sb_per_split)));
    return std::max(1, sk);
}

static int choose_unrepacked_split_k(const int dev, const int n_bands, const int n_sb) {
    GGML_DEV_ENV_INT(sk_force, "GGML_CUDA_QUANT_WMMA_SPLITK", 0);
    if (sk_force > 0) return std::min(sk_force, std::max(1, n_sb));
    if (n_sb <= 1) return 1;
    const int n_sm = std::max(1, ggml_cuda_info().devices[dev].nsm);
    const int target_wgs = n_sm * 12;
    if (n_bands >= target_wgs) return 1;
    int sk = (target_wgs + n_bands - 1) / n_bands;
    return std::max(1, std::min(sk, std::min(8, n_sb)));
}

static bool qwmma_not_other_planar(const int device, const ggml_tensor * w) {
    if (w->type == GGML_TYPE_Q4_K && ggml_cuda_q4k_planar_lookup(device, w->data, nullptr)) return false;
    if (w->type == GGML_TYPE_Q8_0 && (ggml_cuda_q8_planar_lookup(device, w->data, nullptr) || ggml_cuda_head_prune_planar(w))) return false;
    return true;
}

static bool qwmma_weight_ok(const int device, const ggml_tensor * w, const bool check_min_n) {
    if (!w || !w->data || !ggml_cuda_quant_wmma_type_supported(w->type)) return false;
    if (!qwmma_not_other_planar(device, w)) return false;
    if (w->ne[2] != 1 || w->ne[3] != 1 || (w->ne[0] % 256) != 0 || w->ne[0] < 256) return false;
    if (w->nb[0] != ggml_type_size(w->type) || !ggml_is_contiguous(w)) return false;
    if (!w->buffer || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(device) ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (check_min_n) {
        GGML_DEV_ENV_INT(min_n, "GGML_CUDA_QUANT_WMMA_MIN_N", 128);
        if (w->ne[1] < min_n) return false;
    }
    return true;
}

#define P64_DISPATCH_TYPE(TYPE, LAUNCH) \
    switch (TYPE) { \
        case GGML_TYPE_IQ3_S:   LAUNCH(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ3_XXS: LAUNCH(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_Q3_K:    LAUNCH(GGML_TYPE_Q3_K);    break; \
        case GGML_TYPE_IQ4_XS:  LAUNCH(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_Q2_K:    LAUNCH(GGML_TYPE_Q2_K);    break; \
        case GGML_TYPE_IQ2_S:   LAUNCH(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  LAUNCH(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: LAUNCH(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_Q8_0:    LAUNCH(GGML_TYPE_Q8_0);    break; \
        case GGML_TYPE_Q4_K:    LAUNCH(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_Q5_K:    LAUNCH(GGML_TYPE_Q5_K);    break; \
        case GGML_TYPE_Q6_K:    LAUNCH(GGML_TYPE_Q6_K);    break; \
        case GGML_TYPE_IQ4_NL:  LAUNCH(GGML_TYPE_IQ4_NL);  break; \
        case GGML_TYPE_MXFP4:   LAUNCH(GGML_TYPE_MXFP4);   break; \
        case GGML_TYPE_NVFP4:   LAUNCH(GGML_TYPE_NVFP4);   break; \
        case GGML_TYPE_Q4_0:    LAUNCH(GGML_TYPE_Q4_0);    break; \
        case GGML_TYPE_Q4_1:    LAUNCH(GGML_TYPE_Q4_1);    break; \
        case GGML_TYPE_Q5_0:    LAUNCH(GGML_TYPE_Q5_0);    break; \
        case GGML_TYPE_Q5_1:    LAUNCH(GGML_TYPE_Q5_1);    break; \
        case GGML_TYPE_Q2_0:    LAUNCH(GGML_TYPE_Q2_0);    break; \
        case GGML_TYPE_IQ1_S:   LAUNCH(GGML_TYPE_IQ1_S);   break; \
        case GGML_TYPE_IQ1_M:   LAUNCH(GGML_TYPE_IQ1_M);   break; \
        case GGML_TYPE_IQ4_KS:  LAUNCH(GGML_TYPE_IQ4_KS);  break; \
        case GGML_TYPE_IQ4_K:   LAUNCH(GGML_TYPE_IQ4_K);   break; \
        case GGML_TYPE_IQ3_KS:  LAUNCH(GGML_TYPE_IQ3_KS);  break; \
        default: break; \
    }

#define QWMMA_ALL_DISPATCH_TYPE(TYPE, LAUNCH) \
    switch (TYPE) { \
        case GGML_TYPE_Q2_K:    LAUNCH(GGML_TYPE_Q2_K);    break; \
        case GGML_TYPE_Q3_K:    LAUNCH(GGML_TYPE_Q3_K);    break; \
        case GGML_TYPE_Q4_K:    LAUNCH(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_Q5_K:    LAUNCH(GGML_TYPE_Q5_K);    break; \
        case GGML_TYPE_Q6_K:    LAUNCH(GGML_TYPE_Q6_K);    break; \
        case GGML_TYPE_IQ3_S:   LAUNCH(GGML_TYPE_IQ3_S);   break; \
        case GGML_TYPE_IQ3_XXS: LAUNCH(GGML_TYPE_IQ3_XXS); break; \
        case GGML_TYPE_IQ4_XS:  LAUNCH(GGML_TYPE_IQ4_XS);  break; \
        case GGML_TYPE_IQ2_S:   LAUNCH(GGML_TYPE_IQ2_S);   break; \
        case GGML_TYPE_IQ2_XS:  LAUNCH(GGML_TYPE_IQ2_XS);  break; \
        case GGML_TYPE_IQ2_XXS: LAUNCH(GGML_TYPE_IQ2_XXS); break; \
        case GGML_TYPE_IQ1_S:   LAUNCH(GGML_TYPE_IQ1_S);   break; \
        case GGML_TYPE_IQ1_M:   LAUNCH(GGML_TYPE_IQ1_M);   break; \
        case GGML_TYPE_IQ4_NL:  LAUNCH(GGML_TYPE_IQ4_NL);  break; \
        case GGML_TYPE_MXFP4:   LAUNCH(GGML_TYPE_MXFP4);   break; \
        case GGML_TYPE_NVFP4:   LAUNCH(GGML_TYPE_NVFP4);   break; \
        case GGML_TYPE_Q8_0:    LAUNCH(GGML_TYPE_Q8_0);    break; \
        case GGML_TYPE_Q4_0:    LAUNCH(GGML_TYPE_Q4_0);    break; \
        case GGML_TYPE_Q4_1:    LAUNCH(GGML_TYPE_Q4_1);    break; \
        case GGML_TYPE_Q5_0:    LAUNCH(GGML_TYPE_Q5_0);    break; \
        case GGML_TYPE_Q5_1:    LAUNCH(GGML_TYPE_Q5_1);    break; \
        case GGML_TYPE_Q2_0:    LAUNCH(GGML_TYPE_Q2_0);    break; \
        case GGML_TYPE_IQ3_KS:  LAUNCH(GGML_TYPE_IQ3_KS);  break; \
        case GGML_TYPE_IQ4_KS:  LAUNCH(GGML_TYPE_IQ4_KS);  break; \
        case GGML_TYPE_IQ3_K:   LAUNCH(GGML_TYPE_IQ3_K);   break; \
        case GGML_TYPE_IQ4_K:   LAUNCH(GGML_TYPE_IQ4_K);   break; \
        case GGML_TYPE_IQ5_K:   LAUNCH(GGML_TYPE_IQ5_K);   break; \
        case GGML_TYPE_IQ6_K:   LAUNCH(GGML_TYPE_IQ6_K);   break; \
        default: break; \
    }

static bool p64_glu_pair_supported(const ggml_type tg, const ggml_type tu) {
    // ALL 25 x 25 = 625 homogeneous & heterogeneous Planar64 quant pairs are supported!
    return qwmma_planar_supported_constexpr(tg) && qwmma_planar_supported_constexpr(tu);
}

} // namespace

bool ggml_cuda_quant_wmma_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_QUANT_WMMA", false);
    return on;
}

bool ggml_cuda_quant_wmma_type_supported(const ggml_type type) {
    return qwmma_sb_bytes_constexpr(type) > 0;
}

bool ggml_cuda_quant_wmma_planar_type_supported(const ggml_type type) {
    return qwmma_planar_supported_constexpr(type);
}

bool ggml_cuda_quant_wmma_planar_lookup(const int device, const void * ptr, ggml_cuda_quant_wmma_planar_info * out) {
    if (!ptr || device < 0 || device >= GGML_CUDA_MAX_DEVICES) return false;
    auto & c = g_qwmma_cache[device];
    std::lock_guard<std::mutex> lk(c.mu);
    const auto it = c.map.find(ptr);
    if (it == c.map.end()) return false;
    if (out) *out = it->second;
    return true;
}

void ggml_cuda_quant_wmma_release(const int device, const void * base, const size_t size) {
    if (!base || size == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) return;
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    auto & c = g_qwmma_cache[device];
    std::lock_guard<std::mutex> lk(c.mu);
    for (auto it = c.map.begin(); it != c.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) it = c.map.erase(it);
        else ++it;
    }
    for (auto it = c.rejected.begin(); it != c.rejected.end(); ) {
        const uintptr_t p = (uintptr_t) (*it);
        if (p >= lo && p < hi) it = c.rejected.erase(it);
        else ++it;
    }
}

void ggml_cuda_quant_wmma_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_quant_wmma_enabled() || !cgraph) return;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!qwmma_arch_supported(cc)) return;

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return;
    }

    // Initialize tiny L1 FP16 LUTs once per device (used by both Planar64 and Tier-2 fallback)
    qwmma_ensure_luts(ctx.device, stream);
    if (!qwmma_planar_enabled()) return;

    GGML_DEV_ENV_INT(min_n, "GGML_CUDA_QUANT_WMMA_MIN_N", 128);
    GGML_DEV_ENV_BOOL(allow_head, "GGML_CUDA_QUANT_WMMA_HEAD", true);

    std::unordered_set<const void *> forbidden;
    std::unordered_set<const void *> cand_seen;
    std::vector<const ggml_tensor *> candidates;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src || !src->data || !qwmma_planar_supported_constexpr(src->type)) continue;
            const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(n, 0);
            const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(n, 3);
            const bool is_standard_mm_w = (n->op == GGML_OP_MUL_MAT && s == 0 &&
                n->src[1] && n->src[1]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 &&
                (acc_p == GGML_PREC_DEFAULT || acc_p == GGML_PREC_F16) &&
                (src_p == GGML_PREC_DEFAULT || src_p == GGML_PREC_F16) &&
                src->ne[2] == 1 && src->ne[3] == 1 &&
                n->src[1]->ne[2] == 1 && n->src[1]->ne[3] == 1);
            if (!is_standard_mm_w) {
                forbidden.insert(src->data);
            }
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && qwmma_planar_supported_constexpr(n->src[0]->type)) {
            const ggml_tensor * w = n->src[0];
            if (!qwmma_not_other_planar(ctx.device, w)) continue;
            const bool is_head = (std::strcmp(w->name, "output.weight") == 0 || std::strstr(w->name, "output_head") != nullptr);
            if (w->op == GGML_OP_NONE && w->view_src == nullptr && w->data &&
                    w->buffer && ggml_backend_buffer_get_type(w->buffer) == ggml_backend_cuda_buffer_type(ctx.device) &&
                    ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    w->ne[2] == 1 && w->ne[3] == 1 &&
                    w->ne[0] >= 256 && (w->ne[0] % 256) == 0 &&
                    w->ne[1] >= std::max(64, min_n) && (w->ne[1] % 32) == 0 &&
                    w->nb[0] == ggml_type_size(w->type) && w->nb[1] == ggml_row_size(w->type, w->ne[0]) &&
                    ((uintptr_t) w->data % 16) == 0 &&
                    std::strstr(w->name, "embd") == nullptr &&
                    (!is_head || allow_head)) {
                if (cand_seen.insert(w->data).second) {
                    candidates.push_back(w);
                }
            }
        }
    }

    if (candidates.empty()) return;

    auto & cache = g_qwmma_cache[ctx.device];
    std::vector<const ggml_tensor *> to_convert;
    size_t max_chunk_bytes = 0;
    constexpr size_t kCapChunkBytes = 32u * 1024u * 1024u;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const void * fp : forbidden) {
            if (cache.map.find(fp) == cache.map.end()) cache.rejected.insert(fp);
        }
        for (const ggml_tensor * w : candidates) {
            if (cache.map.find(w->data) != cache.map.end() || cache.rejected.find(w->data) != cache.rejected.end()) continue;
            if (forbidden.find(w->data) != forbidden.end()) { cache.rejected.insert(w->data); continue; }
            const size_t tile_bytes = 64u * (size_t) qwmma_sb_bytes_constexpr(w->type);
            const size_t band_bytes = (size_t) (w->ne[0] / 256) * tile_bytes;
            const size_t n_bands    = (size_t) (w->ne[1] / 64);
            const size_t c_bands    = std::min<size_t>(n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));
            max_chunk_bytes = std::max(max_chunk_bytes, c_bands * band_bytes);
            to_convert.push_back(w);
        }
    }

    if (to_convert.empty()) return;

    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), max_chunk_bytes);
    size_t total_bytes = 0;
    for (const ggml_tensor * w : to_convert) {
        const int64_t K          = w->ne[0];
        const int64_t N          = w->ne[1];
        const int64_t n_sb       = K / 256;
        const int64_t n_bands    = N / 64;
        const size_t  tile_bytes = 64u * (size_t) qwmma_sb_bytes_constexpr(w->type);
        const size_t  band_bytes = (size_t) n_sb * tile_bytes;
        const int64_t c_bands    = (int64_t) std::min<size_t>((size_t) n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));

        for (int64_t b0 = 0; b0 < n_bands; b0 += c_bands) {
            const int64_t nb = std::min<int64_t>(c_bands, n_bands - b0);
            const size_t  chunk_bytes = (size_t) nb * band_bytes;
            char * w_chunk = (char *) w->data + (size_t) b0 * band_bytes;
            const unsigned grid = (unsigned) std::min<int64_t>((nb * n_sb * 64 + 255) / 256, 8192);
#define LAUNCH_REPACK(WT) k_p64_repack_t<WT><<<grid, 256, 0, stream>>>(w_chunk, tmp.get(), nb, n_sb)
            P64_DISPATCH_TYPE(w->type, LAUNCH_REPACK);
#undef LAUNCH_REPACK
            CUDA_CHECK(cudaMemcpyAsync(w_chunk, tmp.get(), chunk_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        total_bytes += ggml_nbytes(w);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const ggml_tensor * w : to_convert) {
            cache.map[w->data] = ggml_cuda_quant_wmma_planar_info{ w->type, w->ne[0], w->ne[1] };
        }
    }
    // Pre-allocate split-K pool before any HIP graph capture
    float * dummy_p = nullptr; uint32_t * dummy_d = nullptr;
    (void) ensure_qwmma_splitk_pool(ctx.device, 4u * 1024u * 1024u, 16384u, dummy_p, dummy_d);

    GGML_LOG_INFO("[quant-wmma] dev=%d converted %zu weight tensors to 64-row planar in-place (%.1f MiB, 0 extra VRAM)\n",
            ctx.device, to_convert.size(), (double) total_bytes / (1024.0 * 1024.0));
}

void ggml_cuda_quant_wmma_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_quant_wmma_planar_info & info, half * dst) {
    const int64_t n_sb    = info.K / 256;
    const int64_t n_bands = (info.N + 63) / 64;
    const unsigned grid   = (unsigned) std::min<int64_t>((n_bands * n_sb * 128 + 255) / 256, 8192);
#define LAUNCH_DEQ(WT) k_p64_dequant_f16_t<WT><<<grid, 256, 0, stream>>>((const char *) src, dst, info.N, n_sb)
    P64_DISPATCH_TYPE(info.type, LAUNCH_DEQ);
#undef LAUNCH_DEQ
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_quant_wmma_decode_applies(
        const int cc, const int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_quant_wmma_enabled() || !qwmma_arch_supported(cc)) return false;
    if (!src0 || !src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (src1->ne[1] < 1 || src1->ne[1] > 16 || src1->ne[0] != src0->ne[0]) return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 || (src1->data && ((uintptr_t) src1->data % 16) != 0)) return false;
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) return false;

    ggml_cuda_quant_wmma_planar_info pinfo;
    if (ggml_cuda_quant_wmma_planar_lookup(device, src0->data, &pinfo)) {
        return src0->type == pinfo.type && src0->ne[0] == pinfo.K && src0->ne[1] == pinfo.N &&
               src0->ne[2] == 1 && src0->ne[3] == 1;
    }
    return qwmma_weight_ok(device, src0, /*check_min_n=*/true);
}

void ggml_cuda_quant_wmma_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * x_scale) {
    const int T    = (int) src1->ne[1];
    const int N    = (int) src0->ne[1];
    const int n_sb = (int) (src0->ne[0] / 256);
    const size_t nbx = src1->nb[1];
    const size_t ldy = dst->nb[1] / sizeof(float);
    const float * sc_p = (x_scale && x_scale->type == GGML_TYPE_F32) ? (const float *) x_scale->data : nullptr;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_quant_wmma_planar_info pinfo;
    if (ggml_cuda_quant_wmma_planar_lookup(ctx.device, src0->data, &pinfo)) {
        const int n_bands = (N + 63) / 64;
        int split_k = choose_p64_split_k(ctx.device, n_bands, n_sb, /*is_glu=*/false);
        float * partial = nullptr; uint32_t * done = nullptr;
        if (split_k > 1) {
            const size_t need_f = (size_t) n_bands * (size_t) split_k * (size_t) T * 64u;
            if (!ensure_qwmma_splitk_pool(ctx.device, need_f, (size_t) n_bands, partial, done)) split_k = 1;
        }
        const dim3 grid(n_bands, split_k, 1);
#define LAUNCH_P64_DEC(WT) \
        k_p64_decode_t<WT><<<grid, 128, 0, stream>>>( \
            (const char *) src0->data, (const char *) src1->data, (float *) dst->data, \
            sc_p, partial, done, T, N, n_sb, nbx, ldy, split_k)
        P64_DISPATCH_TYPE(src0->type, LAUNCH_P64_DEC);
#undef LAUNCH_P64_DEC
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Tier-2 Unrepacked fallback
    const int n_bands = (N + 15) / 16;
    const size_t nbw  = src0->nb[1];
    int split_k = choose_unrepacked_split_k(ctx.device, n_bands, n_sb);
    float * partial = nullptr; uint32_t * done = nullptr;
    if (split_k > 1) {
        const size_t need_f = (size_t) n_bands * (size_t) split_k * (size_t) T * 16u;
        if (!ensure_qwmma_splitk_pool(ctx.device, need_f, (size_t) n_bands, partial, done)) split_k = 1;
    }
    const dim3 grid(n_bands, split_k, 1);
#define LAUNCH_UNR_DEC(WT) \
    k_qwmma_unrepacked_decode_t<WT><<<grid, 128, 0, stream>>>( \
        (const char *) src0->data, (const char *) src1->data, (float *) dst->data, \
        sc_p, partial, done, T, N, n_sb, nbw, nbx, ldy, split_k)
    QWMMA_ALL_DISPATCH_TYPE(src0->type, LAUNCH_UNR_DEC);
#undef LAUNCH_UNR_DEC
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_quant_wmma_glu_applies(
        const int cc, const int device, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * glu) {
    GGML_DEV_ENV_BOOL(glu_on, "GGML_CUDA_QUANT_WMMA_GLU", true);
    if (!glu_on || !ggml_cuda_quant_wmma_enabled() || !qwmma_arch_supported(cc)) return false;
    if (!w_gate || !w_up || !src1 || !glu) return false;
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) return false;
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1]) return false;
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || glu->ne[2] != 1 || glu->ne[3] != 1) return false;
    if (src1->ne[1] < 1 || src1->ne[1] > 16 || src1->ne[0] != w_gate->ne[0]) return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 || (src1->data && ((uintptr_t) src1->data % 16) != 0)) return false;
    if (glu->nb[0] != sizeof(float) || (glu->nb[1] % sizeof(float)) != 0) return false;

    ggml_cuda_quant_wmma_planar_info ig, iu;
    if (!ggml_cuda_quant_wmma_planar_lookup(device, w_gate->data, &ig) ||
        !ggml_cuda_quant_wmma_planar_lookup(device, w_up->data, &iu)) {
        return false;
    }
    return ig.K == iu.K && ig.N == iu.N && (ig.N % 64) == 0 &&
           w_gate->type == ig.type && w_up->type == iu.type &&
           w_gate->ne[0] == ig.K && w_gate->ne[1] == ig.N &&
           w_up->ne[0] == iu.K && w_up->ne[1] == iu.N &&
           p64_glu_pair_supported(w_gate->type, w_up->type);
}

void ggml_cuda_quant_wmma_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu,
        const ggml_tensor * gate_scale, const ggml_tensor * up_scale) {
    const int T       = (int) src1->ne[1];
    const int N       = (int) w_gate->ne[1];
    const int n_sb    = (int) (w_gate->ne[0] / 256);
    const int n_bands = N / 64;
    const size_t nbx  = src1->nb[1];
    const size_t ldy  = glu->nb[1] / sizeof(float);
    const float * gs_p = (gate_scale && gate_scale->type == GGML_TYPE_F32) ? (const float *) gate_scale->data : nullptr;
    const float * us_p = (up_scale   && up_scale->type   == GGML_TYPE_F32) ? (const float *) up_scale->data   : nullptr;

    int split_k = choose_p64_split_k(ctx.device, n_bands, n_sb, /*is_glu=*/true);
    float * partial = nullptr; uint32_t * done = nullptr;
    if (split_k > 1) {
        const size_t need_f = (size_t) n_bands * (size_t) split_k * (size_t) T * 64u * 2u;
        if (!ensure_qwmma_splitk_pool(ctx.device, need_f, (size_t) n_bands, partial, done)) split_k = 1;
    }

    const dim3 grid(n_bands, split_k, 1);
    cudaStream_t stream = ctx.stream();
    const ggml_type tg = w_gate->type, tu = w_up->type;

#define LAUNCH_P64_GLU(TG, TU) \
    k_p64_glu_t<TG, TU><<<grid, 128, 0, stream>>>( \
        (const char *) w_gate->data, (const char *) w_up->data, \
        (const char *) src1->data, (float *) glu->data, \
        gs_p, us_p, partial, done, T, N, n_sb, nbx, ldy, split_k)

    if (tg == tu) {
#define LAUNCH_P64_GLU_SAME(WT) LAUNCH_P64_GLU(WT, WT)
        P64_DISPATCH_TYPE(tg, LAUNCH_P64_GLU_SAME);
#undef LAUNCH_P64_GLU_SAME
    } else if (tg == GGML_TYPE_IQ3_XXS && tu == GGML_TYPE_IQ3_S)   { LAUNCH_P64_GLU(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S); }
    else if   (tg == GGML_TYPE_IQ3_S   && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_Q3_K    && tu == GGML_TYPE_IQ3_S)   { LAUNCH_P64_GLU(GGML_TYPE_Q3_K,    GGML_TYPE_IQ3_S); }
    else if   (tg == GGML_TYPE_IQ3_S   && tu == GGML_TYPE_Q3_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ3_S,   GGML_TYPE_Q3_K); }
    else if   (tg == GGML_TYPE_Q3_K    && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_Q3_K,    GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ3_XXS && tu == GGML_TYPE_Q3_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q3_K); }
    else if   (tg == GGML_TYPE_Q2_K    && tu == GGML_TYPE_IQ3_S)   { LAUNCH_P64_GLU(GGML_TYPE_Q2_K,    GGML_TYPE_IQ3_S); }
    else if   (tg == GGML_TYPE_IQ3_XXS && tu == GGML_TYPE_Q2_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_K); }
    else if   (tg == GGML_TYPE_Q2_K    && tu == GGML_TYPE_Q3_K)    { LAUNCH_P64_GLU(GGML_TYPE_Q2_K,    GGML_TYPE_Q3_K); }
    else if   (tg == GGML_TYPE_IQ3_XXS && tu == GGML_TYPE_IQ2_S)   { LAUNCH_P64_GLU(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S); }
    else if   (tg == GGML_TYPE_Q2_K    && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_Q2_K,    GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ2_S   && tu == GGML_TYPE_IQ3_S)   { LAUNCH_P64_GLU(GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_S); }
    else if   (tg == GGML_TYPE_IQ2_S   && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ2_S   && tu == GGML_TYPE_Q3_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ2_S,   GGML_TYPE_Q3_K); }
    else if   (tg == GGML_TYPE_Q5_K    && tu == GGML_TYPE_Q4_K)    { LAUNCH_P64_GLU(GGML_TYPE_Q5_K,    GGML_TYPE_Q4_K); }
    else if   (tg == GGML_TYPE_Q4_K    && tu == GGML_TYPE_Q5_K)    { LAUNCH_P64_GLU(GGML_TYPE_Q4_K,    GGML_TYPE_Q5_K); }
    else if   (tg == GGML_TYPE_Q6_K    && tu == GGML_TYPE_Q4_K)    { LAUNCH_P64_GLU(GGML_TYPE_Q6_K,    GGML_TYPE_Q4_K); }
    else if   (tg == GGML_TYPE_Q4_K    && tu == GGML_TYPE_Q6_K)    { LAUNCH_P64_GLU(GGML_TYPE_Q4_K,    GGML_TYPE_Q6_K); }
    else if   (tg == GGML_TYPE_IQ2_XXS && tu == GGML_TYPE_Q2_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K); }
    else if   (tg == GGML_TYPE_IQ2_XS  && tu == GGML_TYPE_IQ2_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XXS); }
    else if   (tg == GGML_TYPE_Q4_K    && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_Q4_K,    GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ4_XS  && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ2_XXS && tu == GGML_TYPE_IQ3_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_XXS); }
    else if   (tg == GGML_TYPE_IQ3_S   && tu == GGML_TYPE_IQ2_XXS) { LAUNCH_P64_GLU(GGML_TYPE_IQ3_S,   GGML_TYPE_IQ2_XXS); }
    else if   (tg == GGML_TYPE_IQ2_XS  && tu == GGML_TYPE_IQ3_S)   { LAUNCH_P64_GLU(GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ3_S); }
    else if   (tg == GGML_TYPE_IQ2_S   && tu == GGML_TYPE_IQ1_M)   { LAUNCH_P64_GLU(GGML_TYPE_IQ2_S,   GGML_TYPE_IQ1_M); }
    else if   (tg == GGML_TYPE_Q3_K    && tu == GGML_TYPE_IQ1_S)   { LAUNCH_P64_GLU(GGML_TYPE_Q3_K,    GGML_TYPE_IQ1_S); }
    else if   (tg == GGML_TYPE_Q4_K    && tu == GGML_TYPE_IQ4_XS)  { LAUNCH_P64_GLU(GGML_TYPE_Q4_K,    GGML_TYPE_IQ4_XS); }
    else if   (tg == GGML_TYPE_IQ4_XS  && tu == GGML_TYPE_Q4_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ4_XS,  GGML_TYPE_Q4_K); }
    else if   (tg == GGML_TYPE_Q5_K    && tu == GGML_TYPE_IQ4_XS)  { LAUNCH_P64_GLU(GGML_TYPE_Q5_K,    GGML_TYPE_IQ4_XS); }
    else if   (tg == GGML_TYPE_IQ4_XS  && tu == GGML_TYPE_Q5_K)    { LAUNCH_P64_GLU(GGML_TYPE_IQ4_XS,  GGML_TYPE_Q5_K); }
    else {
        k_p64_glu_dynamic<<<grid, 128, 0, stream>>>(
            (const char *) w_gate->data, tg, 64u * (size_t) qwmma_sb_bytes_constexpr(tg),
            (const char *) w_up->data,   tu, 64u * (size_t) qwmma_sb_bytes_constexpr(tu),
            (const char *) src1->data, (float *) glu->data,
            gs_p, us_p, partial, done, T, N, n_sb, nbx, ldy, split_k);
    }
#undef LAUNCH_P64_GLU
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_quant_wmma_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        const int n, const ggml_tensor * src1) {
    GGML_ASSERT(n >= 1 && n <= 8);
    const ggml_type wtype = w[0]->type;
    const int T    = (int) src1->ne[1];
    const int n_sb = (int) (src1->ne[0] / 256);
    const size_t nbx = src1->nb[1];

    // If all members are Planar64 (homogeneous OR heterogeneous!), launch ONE fused multi kernel!
    bool all_planar = true;
    bool all_same_type = true;
    for (int m = 0; m < n; ++m) {
        if ((w[m]->ne[1] % 64) != 0 || !ggml_cuda_quant_wmma_planar_lookup(ctx.device, w[m]->data, nullptr)) {
            all_planar = false;
            break;
        }
        if (w[m]->type != wtype) {
            all_same_type = false;
        }
    }
    if (!all_planar) {
        for (int m = 0; m < n; ++m) {
            ggml_cuda_quant_wmma_decode_f32(ctx, w[m], src1, d[m]);
        }
        return;
    }

    p64_multi_desc desc{};
    desc.n_mats      = n;
    desc.band_off[0] = 0;
    for (int m = 0; m < n; ++m) {
        desc.W[m]            = (const char *) w[m]->data;
        desc.Y[m]            = (float *) d[m]->data;
        desc.ldy[m]          = d[m]->nb[1] / sizeof(float);
        desc.type[m]         = w[m]->type;
        desc.tile_bytes[m]   = 64u * (size_t) qwmma_sb_bytes_constexpr(w[m]->type);
        desc.band_off[m + 1] = desc.band_off[m] + (int) (w[m]->ne[1] / 64);
    }
    const int total_bands = desc.band_off[n];

    int split_k = choose_p64_split_k(ctx.device, total_bands, n_sb, /*is_glu=*/false);
    float * partial = nullptr; uint32_t * done = nullptr;
    if (split_k > 1) {
        const size_t need_f = (size_t) total_bands * (size_t) split_k * (size_t) T * 64u;
        if (!ensure_qwmma_splitk_pool(ctx.device, need_f, (size_t) total_bands, partial, done)) split_k = 1;
    }

    const dim3 grid(total_bands, split_k, 1);
    cudaStream_t stream = ctx.stream();
    if (all_same_type) {
#define LAUNCH_P64_MULTI(WT) \
        k_p64_multi_t<WT><<<grid, 128, 0, stream>>>(desc, (const char *) src1->data, partial, done, T, n_sb, nbx, split_k)
        P64_DISPATCH_TYPE(wtype, LAUNCH_P64_MULTI);
#undef LAUNCH_P64_MULTI
    } else {
        k_p64_multi_hetero<<<grid, 128, 0, stream>>>(desc, (const char *) src1->data, partial, done, T, n_sb, nbx, split_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_quant_wmma_prefill_applies(
        const int cc, const int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    GGML_DEV_ENV_BOOL(pf_on, "GGML_CUDA_QUANT_WMMA_PREFILL", true);
    if (!pf_on || !ggml_cuda_quant_wmma_enabled() || !qwmma_arch_supported(cc)) return false;
    if (!src0 || !src1 || !dst || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) return false;
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) return false;
    if (src1->ne[1] < 17 || src1->ne[0] != src0->ne[0]) return false;
    if (src1->nb[0] != sizeof(float) || (src1->nb[1] % 16) != 0 || (src1->data && ((uintptr_t) src1->data % 16) != 0)) return false;
    if (dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) return false;

    ggml_cuda_quant_wmma_planar_info pinfo;
    if (!ggml_cuda_quant_wmma_planar_lookup(device, src0->data, &pinfo)) return false;
    // Small-N matrices (e.g. N=128..256 GQA K/V) under-utilize BN=256 (1-8 WGs on 84 CUs);
    // fall back to fast dequant_f16 (~5 us) + split-K rocBLAS instead!
    if ((pinfo.N % 64) != 0 || pinfo.N < 512) return false;
    return src0->type == pinfo.type && src0->ne[0] == pinfo.K && src0->ne[1] == pinfo.N &&
           src0->ne[2] == 1 && src0->ne[3] == 1;
}

void ggml_cuda_quant_wmma_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * x_scale) {
    const int M = (int) src1->ne[1];
    const int N = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const size_t nbx = src1->nb[1];
    const size_t ldy = dst->nb[1] / sizeof(float);
    const float * sc_p = (x_scale && x_scale->type == GGML_TYPE_F32) ? (const float *) x_scale->data : nullptr;

    const unsigned grid = (unsigned) (((M + P64_BM - 1) / P64_BM) * ((N + P64_BN - 1) / P64_BN));
#define LAUNCH_P64_PF(WT) \
    k_p64_prefill_t<WT><<<grid, 256, 0, stream>>>( \
        (const char *) src0->data, (const char *) src1->data, (float *) dst->data, \
        sc_p, M, N, K, nbx, ldy)
    P64_DISPATCH_TYPE(src0->type, LAUNCH_P64_PF);
#undef LAUNCH_P64_PF
    CUDA_CHECK(cudaGetLastError());
}

#else // !GGML_USE_HIP

bool ggml_cuda_quant_wmma_enabled() { return false; }
bool ggml_cuda_quant_wmma_type_supported(ggml_type) { return false; }
bool ggml_cuda_quant_wmma_planar_type_supported(ggml_type) { return false; }
void ggml_cuda_quant_wmma_prepare(ggml_backend_cuda_context &, const ggml_cgraph *) {}
bool ggml_cuda_quant_wmma_planar_lookup(int, const void *, ggml_cuda_quant_wmma_planar_info *) { return false; }
void ggml_cuda_quant_wmma_release(int, const void *, size_t) {}
void ggml_cuda_quant_wmma_dequant_f16(cudaStream_t, const void *, const ggml_cuda_quant_wmma_planar_info &, half *) {}
bool ggml_cuda_quant_wmma_decode_applies(int, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_quant_wmma_decode_f32(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *) {}
bool ggml_cuda_quant_wmma_glu_applies(int, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_quant_wmma_glu_f32(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *, const ggml_tensor *) {}
void ggml_cuda_quant_wmma_multi_f32(ggml_backend_cuda_context &, const ggml_tensor * const *, ggml_tensor * const *, int, const ggml_tensor *) {}
bool ggml_cuda_quant_wmma_prefill_applies(int, int, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_quant_wmma_prefill_f16(cudaStream_t, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, const ggml_tensor *) {}

#endif // GGML_USE_HIP
