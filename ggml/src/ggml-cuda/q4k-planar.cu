// In-place 32-row tiled planar Q4_K FP16 WMMA engine for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
//
// Zero extra VRAM: each 32-row band x 256-column superblock occupies the exact same 32 * 144 = 4,608 bytes
// (36 x 128B cache lines) as standard interleaved Q4_K, repacked in-place using a small <= 32 MiB chunk buffer:
//   - [0 .. 511]          : 32 x uint4 superblock headers (dm[4B] + scales[12B], one per row r = 0..31)
//   - [512 + sb8*512 .. ] : 8 sub-blocks (sb8 = 0..7) of 32 x uint4 nibbles (bit-interleaved so each uint32
//                           decodes 4 packed FP16 pairs via (w >> 4*t) & 0x000F000F | 0x64006400, minus 1024.0h,
//                           then FMA with sub-block (d*sc, -dmin*m)).
//
// Kernels:
//   1. Decode (T = 1..16): 2-wave (64-thread) Wave32 FP16 WMMA with 64-col double-buffered 4.6 KiB LDS sX,
//      pipelined sub-block loads, zero quantize_q8_1 pass, CU-aware deterministic split-K across single,
//      fused SwiGLU (gate+up), and multi-mat (Q+K+V+gate) projections.
//   2. Prefill (T >= 17): 8-wave (256-thread) on-the-fly planar Q4_K -> LDS FP16 WMMA (BM=128, BN=256, BK=64),
//      zero weight scratch memory and zero quantize_q8_1 pass.

#include "q4k-planar.cuh"
#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(GGML_USE_HIP)
#define Q4K_PLANAR_HIP 1
#if defined(RDNA3)
#define Q4K_PLANAR_DEVICE 1
#elif defined(RDNA4)
#define Q4K_PLANAR_DEVICE 1
#define Q4K_PLANAR_GFX12 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 v2h  __attribute__((ext_vector_type(2)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
#if defined(Q4K_PLANAR_GFX12)
using vfrag = v8h;
#else
using vfrag = v16h;
#endif
struct u4 { uint32_t x, y, z, w; };

constexpr size_t Q4K_TILE_BYTES = 32u * sizeof(block_q4_K); // 4,608 bytes (128B aligned)

static __device__ __forceinline__ v8f wmma_f16(const vfrag a, const vfrag b, const v8f c) {
#if defined(Q4K_PLANAR_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(Q4K_PLANAR_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif
}

static __device__ __forceinline__ vfrag load_a_frag(const _Float16 * p, const int hi) {
#if defined(Q4K_PLANAR_GFX12)
    return __builtin_bit_cast(v8h, *(const u4 *) (p + 8 * hi));
#else
    GGML_UNUSED(hi);
    struct { u4 a, b; } t{ *(const u4 *) p, *(const u4 *) (p + 8) };
    return __builtin_bit_cast(v16h, t);
#endif
}

static __device__ __forceinline__ uint32_t pack_f16x2(const float a, const float b) {
#if defined(Q4K_PLANAR_GFX12)
    return ggml_cuda_pack_f16x2_rtz(a, b);
#else
    const v2h v = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, v);
#endif
}

static __device__ __forceinline__ void unpack_scales_q4k(
        const uint4 meta, float & d, float & dmin,
        uint32_t & sc03, uint32_t & mn03, uint32_t & sc47, uint32_t & mn47) {
    const half2 dm = __builtin_bit_cast(half2, meta.x);
    d    = __half2float(dm.x);
    dmin = __half2float(dm.y);
    const uint32_t s0 = meta.y;
    const uint32_t s1 = meta.z;
    const uint32_t s2 = meta.w;
    sc03 = s0 & 0x3F3F3F3Fu;
    mn03 = s1 & 0x3F3F3F3Fu;
    sc47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    mn47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

static __device__ __forceinline__ void get_sb8_sc_nm(
        const int sb8, const float d, const float dmin,
        const uint32_t sc03, const uint32_t mn03, const uint32_t sc47, const uint32_t mn47,
        v2h & sc2, v2h & nm2) {
    const int sh = (sb8 & 3) * 8;
    const uint32_t sc_u = ((sb8 < 4 ? sc03 : sc47) >> sh) & 0xFFu;
    const uint32_t mn_u = ((sb8 < 4 ? mn03 : mn47) >> sh) & 0xFFu;
    const _Float16 sc_h = (_Float16) (d * (float) sc_u);
    const _Float16 nm_h = (_Float16) (-dmin * (float) mn_u);
    sc2 = { sc_h, sc_h };
    nm2 = { nm_h, nm_h };
}

// Decode 8 interleaved 4-bit nibbles in w into 4 packed FP16 pairs:
// Subtract 1024.0h first (exact integer 0..15 in FP16), then FMA with (sc, -m) for full 11-bit precision & zero overflow.
static __device__ __forceinline__ void decode_8_nibbles(
        const uint32_t w, const v2h sc2, const v2h nm2, v2h out[4]) {
    const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
    const v2h u0 = __builtin_bit_cast(v2h, (w & 0x000F000Fu) | 0x64006400u);
    const v2h u1 = __builtin_bit_cast(v2h, ((w >> 4) & 0x000F000Fu) | 0x64006400u);
    const v2h u2 = __builtin_bit_cast(v2h, ((w >> 8) & 0x000F000Fu) | 0x64006400u);
    const v2h u3 = __builtin_bit_cast(v2h, ((w >> 12) & 0x000F000Fu) | 0x64006400u);
    out[0] = (u0 + bias) * sc2 + nm2;
    out[1] = (u1 + bias) * sc2 + nm2;
    out[2] = (u2 + bias) * sc2 + nm2;
    out[3] = (u3 + bias) * sc2 + nm2;
}

static __device__ __forceinline__ vfrag decode_b_frag(
        const uint32_t w_lo, const uint32_t w_hi, const v2h sc2, const v2h nm2, const int hi) {
#if defined(Q4K_PLANAR_GFX12)
    v2h h[4];
    decode_8_nibbles(hi ? w_hi : w_lo, sc2, nm2, h);
    return __builtin_bit_cast(v8h, h);
#else
    GGML_UNUSED(hi);
    v2h h[8];
    decode_8_nibbles(w_lo, sc2, nm2, h);
    decode_8_nibbles(w_hi, sc2, nm2, h + 4);
    return __builtin_bit_cast(v16h, h);
#endif
}

// One-time in-place repack kernel for a chunk of 32-row bands.
static __global__ void __launch_bounds__(256)
k_q4k_to_planar(const char * __restrict__ src, char * __restrict__ dst, const int64_t n_bands, const int64_t n_sb) {
    const int64_t total = n_bands * n_sb * 32;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     r    = (int) (idx & 31);
        const int64_t t    = idx >> 5;
        const int64_t sb   = t % n_sb;
        const int64_t band = t / n_sb;

        const block_q4_K * blk = (const block_q4_K *) (src + ((size_t) (band * 32 + r) * (size_t) n_sb + (size_t) sb) * sizeof(block_q4_K));
        char * tile = dst + ((size_t) band * (size_t) n_sb + (size_t) sb) * Q4K_TILE_BYTES;

        uint4 hdr;
        memcpy(&hdr, blk, sizeof(uint4));
        reinterpret_cast<uint4 *>(tile)[r] = hdr;

#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs_ptr = blk->qs + (sb8 >> 1) * 32;
            const int sh = (sb8 & 1) * 4;
            auto pack8 = [&](const int base) -> uint32_t {
                uint32_t w = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q0 = (uint32_t) ((qs_ptr[base + 2 * j + 0] >> sh) & 0xFu);
                    const uint32_t q1 = (uint32_t) ((qs_ptr[base + 2 * j + 1] >> sh) & 0xFu);
                    w |= (q0 << (4 * j)) | (q1 << (16 + 4 * j));
                }
                return w;
            };
            const uint4 qv = make_uint4(pack8(0), pack8(8), pack8(16), pack8(24));
            reinterpret_cast<uint4 *>(tile + 512 + sb8 * 512)[r] = qv;
        }
    }
}

// Universal safe fallback dequantizer (planar Q4_K -> dense FP16 [N][K]).
static __global__ void __launch_bounds__(256)
k_q4k_planar_dequant_f16(const char * __restrict__ src, half * __restrict__ dst, const int64_t n_bands, const int64_t n_sb) {
    const int64_t total = n_bands * n_sb * 32;
    const int64_t K = n_sb * 256;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     r    = (int) (idx & 31);
        const int64_t t    = idx >> 5;
        const int64_t sb   = t % n_sb;
        const int64_t band = t / n_sb;

        const char * tile = src + ((size_t) band * (size_t) n_sb + (size_t) sb) * Q4K_TILE_BYTES;
        const uint4 meta  = reinterpret_cast<const uint4 *>(tile)[r];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

        _Float16 * out_row = (_Float16 *) (dst + (size_t) (band * 32 + r) * (size_t) K + (size_t) sb * 256u);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint4 q = reinterpret_cast<const uint4 *>(tile + 512 + sb8 * 512)[r];
            v2h sc2, nm2;
            get_sb8_sc_nm(sb8, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            v2h h[4];
            decode_8_nibbles(q.x, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 +  0) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.y, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 +  8) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.z, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 + 16) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.w, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 + 24) = __builtin_bit_cast(u4, h);
        }
    }
}

// =========================================================================================================
// Decode Kernels (T = 1..16): 2 waves (64 threads) per 32-row band, 64-col double-buffered 4.6 KiB LDS sX
// =========================================================================================================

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
#if defined(Q4K_PLANAR_DEVICE)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float load_glc_f32(const float * p) {
#if defined(Q4K_PLANAR_DEVICE)
    return __hip_atomic_load(const_cast<float *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}

static __global__ void __launch_bounds__(64)
k_q4k_decode_wmma(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x; // 0..63
    const int wave = tid >> 5;    // 0..1
    const int lane = tid & 31;    // 0..31
    const int l16  = lane & 15;   // 0..15
    const int hi   = lane >> 4;   // 0..1
    const int r_in_band = wave * 16 + l16; // 0..31

    const int band = (int) blockIdx.x;
    const int sk   = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k;
    const int sb1  = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    const int x_tok = tid >> 2;        // 0..15
    const int x_q4  = (tid & 3) * 8;   // 0, 8, 16, 24

    // Prologue: load first 64 K-cols into sX[0]
    *(u4 *) &sX[0][x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 +  0);
    *(u4 *) &sX[0][x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 + 32);
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;

    for (int sb = sb0; sb < sb1; ++sb, tile += Q4K_TILE_BYTES) {
        const uint4 meta = reinterpret_cast<const uint4 *>(tile)[r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 q0 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_0 * 512)[r_in_band];
            const uint4 q1 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0, rx1;
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
                rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_k +  0);
                rx1 = fetch_x8_f16(X, nbx, x_tok, T, next_k + 32);
            }

            v2h sc2, nm2;
            get_sb8_sc_nm(sb8_0, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), decode_b_frag(q0.x, q0.y, sc2, nm2, hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), decode_b_frag(q0.z, q0.w, sc2, nm2, hi), acc);

            get_sb8_sc_nm(sb8_1, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), decode_b_frag(q1.x, q1.y, sc2, nm2, hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), decode_b_frag(q1.z, q1.w, sc2, nm2, hi), acc);

            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4 +  0] = rx0;
                *(u4 *) &sX[nbuf][x_tok][x_q4 + 32] = rx1;
                ggml_cuda_lds_barrier();
            }
        }
    }

    const int row = band * 32 + r_in_band;
    if (split_k <= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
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

    // Single-launch L2-coherent self-reducing split-K: each split stores its tile to L2 (glc),
    // and the last split reduces deterministically in order s = 0..split_k-1 into Y.
    const size_t band_stride = (size_t) T * 32u;
    float * p_band = partial + (size_t) band * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + (size_t) m * 32u + r_in_band, acc[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int m = idx >> 5;
            const int r = idx & 31;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) m * ldy + (band * 32 + r)] = sum;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// Fused gate + up + SwiGLU decode kernel (T = 1..16) with single-launch L2-coherent split-K.
static __global__ void __launch_bounds__(64)
k_q4k_glu_wmma(
        const char * __restrict__ W_gate,
        const char * __restrict__ W_up,
        const char * __restrict__ X,
        float * __restrict__ Y,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_in_band = wave * 16 + l16;

    const int band = (int) blockIdx.x;
    const int sk   = (int) blockIdx.y;
    const int sb0  = (sk * n_sb) / split_k;
    const int sb1  = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    const int x_tok = tid >> 2;
    const int x_q4  = (tid & 3) * 8;

    *(u4 *) &sX[0][x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 +  0);
    *(u4 *) &sX[0][x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 + 32);
    ggml_cuda_lds_barrier();

    v8f acc_g = (v8f) 0.0f;
    v8f acc_u = (v8f) 0.0f;
    const size_t band_off = ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;
    const char * tile_g = W_gate + band_off;
    const char * tile_u = W_up   + band_off;

    for (int sb = sb0; sb < sb1; ++sb, tile_g += Q4K_TILE_BYTES, tile_u += Q4K_TILE_BYTES) {
        const uint4 mg = reinterpret_cast<const uint4 *>(tile_g)[r_in_band];
        const uint4 mu = reinterpret_cast<const uint4 *>(tile_u)[r_in_band];
        float dg, dming, du, dminu;
        uint32_t scg03, mng03, scg47, mng47;
        uint32_t scu03, mnu03, scu47, mnu47;
        unpack_scales_q4k(mg, dg, dming, scg03, mng03, scg47, mng47);
        unpack_scales_q4k(mu, du, dminu, scu03, mnu03, scu47, mnu47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 qg0 = reinterpret_cast<const uint4 *>(tile_g + 512 + sb8_0 * 512)[r_in_band];
            const uint4 qu0 = reinterpret_cast<const uint4 *>(tile_u + 512 + sb8_0 * 512)[r_in_band];
            const uint4 qg1 = reinterpret_cast<const uint4 *>(tile_g + 512 + sb8_1 * 512)[r_in_band];
            const uint4 qu1 = reinterpret_cast<const uint4 *>(tile_u + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0, rx1;
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
                rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_k +  0);
                rx1 = fetch_x8_f16(X, nbx, x_tok, T, next_k + 32);
            }

            v2h scg2, nmg2, scu2, nmu2;
            get_sb8_sc_nm(sb8_0, dg, dming, scg03, mng03, scg47, mng47, scg2, nmg2);
            get_sb8_sc_nm(sb8_0, du, dminu, scu03, mnu03, scu47, mnu47, scu2, nmu2);
            {
                const vfrag a0 = load_a_frag(&sX[buf][l16][ 0], hi);
                const vfrag a1 = load_a_frag(&sX[buf][l16][16], hi);
                acc_g = wmma_f16(a0, decode_b_frag(qg0.x, qg0.y, scg2, nmg2, hi), acc_g);
                acc_u = wmma_f16(a0, decode_b_frag(qu0.x, qu0.y, scu2, nmu2, hi), acc_u);
                acc_g = wmma_f16(a1, decode_b_frag(qg0.z, qg0.w, scg2, nmg2, hi), acc_g);
                acc_u = wmma_f16(a1, decode_b_frag(qu0.z, qu0.w, scu2, nmu2, hi), acc_u);
            }

            get_sb8_sc_nm(sb8_1, dg, dming, scg03, mng03, scg47, mng47, scg2, nmg2);
            get_sb8_sc_nm(sb8_1, du, dminu, scu03, mnu03, scu47, mnu47, scu2, nmu2);
            {
                const vfrag a2 = load_a_frag(&sX[buf][l16][32], hi);
                const vfrag a3 = load_a_frag(&sX[buf][l16][48], hi);
                acc_g = wmma_f16(a2, decode_b_frag(qg1.x, qg1.y, scg2, nmg2, hi), acc_g);
                acc_u = wmma_f16(a2, decode_b_frag(qu1.x, qu1.y, scu2, nmu2, hi), acc_u);
                acc_g = wmma_f16(a3, decode_b_frag(qg1.z, qg1.w, scg2, nmg2, hi), acc_g);
                acc_u = wmma_f16(a3, decode_b_frag(qu1.z, qu1.w, scu2, nmu2, hi), acc_u);
            }

            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4 +  0] = rx0;
                *(u4 *) &sX[nbuf][x_tok][x_q4 + 32] = rx1;
                ggml_cuda_lds_barrier();
            }
        }
    }

    const int row = band * 32 + r_in_band;
    if (split_k <= 1) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
            const int m = 8 * hi + e;
#else
            const int m = 2 * e + hi;
#endif
            if (m < T) {
                const float g = acc_g[e];
                const float u = acc_u[e];
                Y[(size_t) m * ldy + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
        return;
    }

    const size_t band_stride = (size_t) T * 32u;
    float * pg_band = partial + (size_t) band * (size_t) (2 * split_k) * band_stride;
    float * pu_band = pg_band + (size_t) split_k * band_stride;
    float * pg_sk   = pg_band + (size_t) sk * band_stride;
    float * pu_sk   = pu_band + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(pg_sk + (size_t) m * 32u + r_in_band, acc_g[e]);
            store_glc_f32(pu_sk + (size_t) m * 32u + r_in_band, acc_u[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[band], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[band], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int m = idx >> 5;
            const int r = idx & 31;
            float g = load_glc_f32(pg_band + idx);
            float u = load_glc_f32(pu_band + idx);
            for (int s = 1; s < split_k; ++s) {
                g += load_glc_f32(pg_band + (size_t) s * band_stride + idx);
                u += load_glc_f32(pu_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) m * ldy + (band * 32 + r)] = (g / (1.0f + expf(-g))) * u;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[band], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[band] = 0u;
#endif
        }
    }
}

// Multi-matrix decode fusion (e.g. Q + K + V + gate in 1 launch for T = 1..16) with single-launch L2-coherent split-K.
struct q4k_multi_args {
    const char * w[8];
    float      * dst[8];
    size_t       ldy[8];
    int          band_end[8];
    int          n_mats;
    int          total_n;
};

static __global__ void __launch_bounds__(64)
k_q4k_multi_wmma(
        const q4k_multi_args args,
        const char * __restrict__ X,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int n_sb, const size_t nbx, const int split_k) {
    __shared__ __align__(16) _Float16 sX[2][16][72];
    __shared__ int s_is_last;

    const int gband = (int) blockIdx.x;
    const int sk    = (int) blockIdx.y;
    const int sb0   = (sk * n_sb) / split_k;
    const int sb1   = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1) {
        return;
    }

    int mat = 0;
    int band_off = 0;
    while (mat + 1 < args.n_mats && gband >= args.band_end[mat]) {
        band_off = args.band_end[mat];
        ++mat;
    }
    const int band = gband - band_off;
    const char * W = args.w[mat];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_in_band = wave * 16 + l16;

    const int x_tok = tid >> 2;
    const int x_q4  = (tid & 3) * 8;

    *(u4 *) &sX[0][x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 +  0);
    *(u4 *) &sX[0][x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, x_tok, T, sb0 * 256 + x_q4 + 32);
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;

    for (int sb = sb0; sb < sb1; ++sb, tile += Q4K_TILE_BYTES) {
        const uint4 meta = reinterpret_cast<const uint4 *>(tile)[r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 q0 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_0 * 512)[r_in_band];
            const uint4 q1 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0, rx1;
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
                rx0 = fetch_x8_f16(X, nbx, x_tok, T, next_k +  0);
                rx1 = fetch_x8_f16(X, nbx, x_tok, T, next_k + 32);
            }

            v2h sc2, nm2;
            get_sb8_sc_nm(sb8_0, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][ 0], hi), decode_b_frag(q0.x, q0.y, sc2, nm2, hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][16], hi), decode_b_frag(q0.z, q0.w, sc2, nm2, hi), acc);

            get_sb8_sc_nm(sb8_1, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][32], hi), decode_b_frag(q1.x, q1.y, sc2, nm2, hi), acc);
            acc = wmma_f16(load_a_frag(&sX[buf][l16][48], hi), decode_b_frag(q1.z, q1.w, sc2, nm2, hi), acc);

            if (has_next) {
                *(u4 *) &sX[nbuf][x_tok][x_q4 +  0] = rx0;
                *(u4 *) &sX[nbuf][x_tok][x_q4 + 32] = rx1;
                ggml_cuda_lds_barrier();
            }
        }
    }

    float      * Y   = args.dst[mat];
    const size_t ldy = args.ldy[mat];
    if (split_k <= 1) {
        const int row = band * 32 + r_in_band;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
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

    const size_t band_stride = (size_t) T * 32u;
    float * p_band = partial + (size_t) gband * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int m = 8 * hi + e;
#else
        const int m = 2 * e + hi;
#endif
        if (m < T) {
            store_glc_f32(p_sk + (size_t) m * 32u + r_in_band, acc[e]);
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[gband], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[gband], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int m = idx >> 5;
            const int r = idx & 31;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) m * ldy + (band * 32 + r)] = sum;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[gband], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[gband] = 0u;
#endif
        }
    }
}

// =========================================================================================================
// Prefill Kernel (T >= 17): On-the-fly planar Q4_K -> LDS FP16 WMMA (BM=128, BN=256, BK=64)
// =========================================================================================================

constexpr int PBM = 128, PBN = 256, PBK = 64, PLDK = PBK + 8, PGM = 8;

static __global__ void __launch_bounds__(256)
k_dense_f16_q4k_planar(
        const char * __restrict__ X,
        const char * __restrict__ W,
        float * __restrict__ Y,
        const int M, const int N, const int K,
        const size_t ldy, const size_t nbx) {
    __shared__ __align__(16) _Float16 sA[PBM][PLDK];
    __shared__ __align__(16) _Float16 sB[PBN][PLDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
#if defined(Q4K_PLANAR_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16   = lane & 15, hi = lane >> 4;
    const int wm    = wave & 1,  wn = wave >> 1;
    const int num_m = (M + PBM - 1) / PBM, num_n = (N + PBN - 1) / PBN, b = blockIdx.x;
    const int group = b / (PGM * num_n), first_m = group * PGM, gsize = min(PGM, num_m - first_m);
    const int m0    = (first_m + (b % (PGM * num_n)) % gsize) * PBM;
    const int n0    = ((b % (PGM * num_n)) / gsize) * PBN;

    // A loader: 32 rows/pass x 8 values/thread (4 passes = 128 rows)
    const int sr = tid >> 3, sq = tid & 7;
    // B loader: 1 thread per row (256 threads = 256 rows = 8 bands x 32 rows!)
    const int row_b    = min(n0 + tid, N - 1);
    const int band_b   = row_b >> 5;
    const int r_band_b = row_b & 31;
    const int n_sb     = K >> 8;
    const char * W_band_base = W + (size_t) band_b * (size_t) n_sb * Q4K_TILE_BYTES;

    const auto ldA = [&](const int k0, const int r) -> u4 {
        const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
    };

    u4 ra0, ra1, ra2, ra3;
    uint4 rmeta, rq0, rq1;
    int   rsb8_even = 0;

    const auto load = [&](const int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const int sb = k0 >> 8;
        rsb8_even    = (k0 >> 5) & 7; // 0, 2, 4, 6
        const char * tile = W_band_base + (size_t) sb * Q4K_TILE_BYTES;
        rmeta = reinterpret_cast<const uint4 *>(tile)[r_band_b];
        rq0   = reinterpret_cast<const uint4 *>(tile + 512 + (rsb8_even + 0) * 512)[r_band_b];
        rq1   = reinterpret_cast<const uint4 *>(tile + 512 + (rsb8_even + 1) * 512)[r_band_b];
    };

    const auto store = [&]() {
        *(u4 *) &sA[sr +  0][8 * sq] = ra0;
        *(u4 *) &sA[sr + 32][8 * sq] = ra1;
        *(u4 *) &sA[sr + 64][8 * sq] = ra2;
        *(u4 *) &sA[sr + 96][8 * sq] = ra3;

        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(rmeta, d, dmin, sc03, mn03, sc47, mn47);
        v2h sc2, nm2;
        v2h h[4];

        get_sb8_sc_nm(rsb8_even + 0, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
        decode_8_nibbles(rq0.x, sc2, nm2, h); *(u4 *) &sB[tid][ 0] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.y, sc2, nm2, h); *(u4 *) &sB[tid][ 8] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.z, sc2, nm2, h); *(u4 *) &sB[tid][16] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.w, sc2, nm2, h); *(u4 *) &sB[tid][24] = __builtin_bit_cast(u4, h);

        get_sb8_sc_nm(rsb8_even + 1, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
        decode_8_nibbles(rq1.x, sc2, nm2, h); *(u4 *) &sB[tid][32] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.y, sc2, nm2, h); *(u4 *) &sB[tid][40] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.z, sc2, nm2, h); *(u4 *) &sB[tid][48] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.w, sc2, nm2, h); *(u4 *) &sB[tid][56] = __builtin_bit_cast(u4, h);
    };

    v8f acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (v8f) 0.0f;
        }
    }

    load(0);
    store();
    ggml_cuda_lds_barrier();

    const int ar = 64 * wm + l16, br = 64 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += PBK) {
        const bool more = k0 + PBK < K;
        if (more) {
            load(k0 + PBK);
        }
#pragma unroll
        for (int ks = 0; ks < PBK; ks += 16) {
            const vfrag a0 = load_a_frag(&sA[ar +  0][ks], hi);
            const vfrag a1 = load_a_frag(&sA[ar + 16][ks], hi);
            const vfrag a2 = load_a_frag(&sA[ar + 32][ks], hi);
            const vfrag a3 = load_a_frag(&sA[ar + 48][ks], hi);
            const vfrag b0 = load_a_frag(&sB[br +  0][ks], hi);
            const vfrag b1 = load_a_frag(&sB[br + 16][ks], hi);
            const vfrag b2 = load_a_frag(&sB[br + 32][ks], hi);
            const vfrag b3 = load_a_frag(&sB[br + 48][ks], hi);
#define Q4KP_ROW(i, a)                      \
    acc[i][0] = wmma_f16(a, b0, acc[i][0]); \
    acc[i][1] = wmma_f16(a, b1, acc[i][1]); \
    acc[i][2] = wmma_f16(a, b2, acc[i][2]); \
    acc[i][3] = wmma_f16(a, b3, acc[i][3]);
            Q4KP_ROW(0, a0) Q4KP_ROW(1, a1) Q4KP_ROW(2, a2) Q4KP_ROW(3, a3)
#undef Q4KP_ROW
#if defined(Q4K_PLANAR_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(Q4K_PLANAR_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();
            store();
            ggml_cuda_lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + 64 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int m = m0 + 64 * wm + 16 * i + 8 * hi + e;
#else
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
#endif
                if (m < M) {
                    Y[(size_t) m * ldy + n] = acc[i][j][e];
                }
            }
        }
    }
}

struct q4k_planar_dev_cache {
    std::mutex mu;
    std::unordered_map<const void *, ggml_cuda_q4k_planar_info> map;
    std::unordered_set<const void *> rejected;
    uint32_t * d_done_cnt = nullptr;
    size_t     done_cap   = 0;
};

static q4k_planar_dev_cache g_q4k_planar_cache[GGML_CUDA_MAX_DEVICES];

static uint32_t * q4k_planar_get_done_cnt(const int device, const size_t n_bands) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_bands == 0) {
        return nullptr;
    }
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.d_done_cnt && cache.done_cap >= n_bands) {
        return cache.d_done_cnt;
    }
    return nullptr;
}

static void q4k_planar_ensure_done_cnt(const int device, const size_t min_bands) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const size_t want = std::max<size_t>(min_bands, 8192u);
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.d_done_cnt && cache.done_cap >= want) {
        return;
    }
    uint32_t * p = nullptr;
    if (cudaMalloc(&p, want * sizeof(uint32_t)) == cudaSuccess) {
        if (cudaMemset(p, 0, want * sizeof(uint32_t)) == cudaSuccess) {
            if (cache.d_done_cnt) {
                (void) cudaFree(cache.d_done_cnt);
            }
            cache.d_done_cnt = p;
            cache.done_cap   = want;
        } else {
            (void) cudaFree(p);
            (void) cudaGetLastError();
        }
    } else {
        (void) cudaGetLastError();
    }
}

static int q4k_planar_choose_splitk(const int device, const int64_t n_bands, const int64_t n_sb, const bool is_glu = false) {
    static const int sk_env = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_SPLITK");
        return (e && *e) ? atoi(e) : -1; // -1 = auto, 0/1 = off, 2..16 = force
    }();
    static const int twg_env = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_TWG");
        return (e && *e) ? atoi(e) : 24; // target WGs per WGP (12 per CU on RDNA3/4 -> ~1008 WGs on 7900 XT)
    }();
    if (sk_env == 0 || sk_env == 1) {
        return 1;
    }
    const int max_by_sb = std::max<int>(1, (int) (n_sb / 2));
    if (sk_env >= 2) {
        return std::min<int>(sk_env, max_by_sb);
    }
    const int n_sm = std::max(1, ggml_cuda_info().devices[device].nsm);
    // On RDNA3/4, HIP multiProcessorCount reports WGP count (42 on 7900 XT = 84 CUs = 168 SIMDs).
    // Fused GLU reads 2x weight tensors per WG (gate+up), so 624 bands on 1x GPU already saturates HBM at sk=1,
    // while 312 bands on 2x TP benefits from sk=2.
    const int64_t target_wgs = is_glu ? (int64_t) n_sm * 14
                                      : (int64_t) n_sm * std::max(8, twg_env);
    if (n_bands >= target_wgs || n_sb < 4) {
        return 1;
    }
    int sk = (int) ((target_wgs + n_bands - 1) / n_bands);
    sk = std::min<int>(sk, 8);
    sk = std::min<int>(sk, max_by_sb);
    return std::max(1, sk);
}

} // namespace
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_q4k_planar_enabled() {
#if defined(Q4K_PLANAR_HIP)
    static const bool on = getenv("GGML_CUDA_Q4K_PLANAR") && atoi(getenv("GGML_CUDA_Q4K_PLANAR")) != 0;
    return on;
#else
    return false;
#endif
}

bool ggml_cuda_q4k_planar_lookup(int device, const void * ptr, ggml_cuda_q4k_planar_info * out) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || !ptr || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    const auto it = cache.map.find(ptr);
    if (it == cache.map.end()) {
        return false;
    }
    if (out) {
        *out = it->second;
    }
    return true;
#else
    GGML_UNUSED_VARS(device, ptr, out);
    return false;
#endif
}

void ggml_cuda_q4k_planar_release(int device, const void * base, size_t size) {
#if defined(Q4K_PLANAR_HIP)
    if (!base || size == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    for (auto it = cache.map.begin(); it != cache.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= lo && p < hi) {
            it = cache.map.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = cache.rejected.begin(); it != cache.rejected.end(); ) {
        const uintptr_t p = (uintptr_t) *it;
        if (p >= lo && p < hi) {
            it = cache.rejected.erase(it);
        } else {
            ++it;
        }
    }
#else
    GGML_UNUSED_VARS(device, base, size);
#endif
}

void ggml_cuda_q4k_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || !cgraph || ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void) cudaGetLastError();

    static const bool allow_head = !getenv("GGML_CUDA_Q4K_PLANAR_HEAD") || atoi(getenv("GGML_CUDA_Q4K_PLANAR_HEAD")) != 0;

    std::unordered_set<const void *> forbidden;
    std::vector<const ggml_tensor *> candidates;
    std::unordered_set<const void *> cand_seen;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) {
            continue;
        }
        if (n->view_src && n->view_src->type == GGML_TYPE_Q4_K && n->view_src->data) {
            forbidden.insert(n->view_src->data);
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) {
                continue;
            }
            if (src->view_src && src->view_src->type == GGML_TYPE_Q4_K && src->view_src->data) {
                forbidden.insert(src->view_src->data);
            }
            if (src->type == GGML_TYPE_Q4_K && src->data) {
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
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[0]->type == GGML_TYPE_Q4_K) {
            const ggml_tensor * w = n->src[0];
            const bool is_head = (std::strcmp(w->name, "output.weight") == 0 || std::strstr(w->name, "output_head") != nullptr);
            if (w->op == GGML_OP_NONE && w->view_src == nullptr && w->data &&
                    w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                    ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    w->ne[2] == 1 && w->ne[3] == 1 &&
                    w->ne[0] >= 256 && (w->ne[0] % 256) == 0 &&
                    w->ne[1] >= 32  && (w->ne[1] % 32)  == 0 &&
                    w->nb[0] == sizeof(block_q4_K) && w->nb[1] == ggml_row_size(GGML_TYPE_Q4_K, w->ne[0]) &&
                    ((uintptr_t) w->data % 16) == 0 &&
                    std::strstr(w->name, "embd") == nullptr &&
                    (!is_head || allow_head)) {
                if (cand_seen.insert(w->data).second) {
                    candidates.push_back(w);
                }
            }
        }
    }

    if (candidates.empty()) {
        return;
    }

    auto & cache = g_q4k_planar_cache[ctx.device];
    std::vector<const ggml_tensor *> to_convert;
    size_t max_chunk_bytes = 0;
    constexpr size_t kCapChunkBytes = 32u * 1024u * 1024u;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const void * fp : forbidden) {
            if (cache.map.find(fp) == cache.map.end()) {
                cache.rejected.insert(fp);
            }
        }
        for (const ggml_tensor * w : candidates) {
            if (cache.map.find(w->data) != cache.map.end() || cache.rejected.find(w->data) != cache.rejected.end()) {
                continue;
            }
            if (forbidden.find(w->data) != forbidden.end()) {
                cache.rejected.insert(w->data);
                continue;
            }
            const size_t band_bytes = (size_t) (w->ne[0] / 256) * Q4K_TILE_BYTES;
            const size_t n_bands    = (size_t) (w->ne[1] / 32);
            const size_t c_bands    = std::min<size_t>(n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));
            max_chunk_bytes = std::max(max_chunk_bytes, c_bands * band_bytes);
            to_convert.push_back(w);
        }
    }

    if (to_convert.empty()) {
        return;
    }

    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), max_chunk_bytes);
    size_t total_bytes = 0;
    for (const ggml_tensor * w : to_convert) {
        const int64_t K          = w->ne[0];
        const int64_t N          = w->ne[1];
        const int64_t n_sb       = K / 256;
        const int64_t n_bands    = N / 32;
        const size_t  band_bytes = (size_t) n_sb * Q4K_TILE_BYTES;
        const int64_t c_bands    = (int64_t) std::min<size_t>((size_t) n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));

        for (int64_t b0 = 0; b0 < n_bands; b0 += c_bands) {
            const int64_t nb = std::min<int64_t>(c_bands, n_bands - b0);
            const size_t  chunk_bytes = (size_t) nb * band_bytes;
            char * w_chunk = (char *) w->data + (size_t) b0 * band_bytes;
            const unsigned grid = (unsigned) std::min<int64_t>((nb * n_sb * 32 + 255) / 256, 8192);
            k_q4k_to_planar<<<grid, 256, 0, stream>>>(w_chunk, tmp.get(), nb, n_sb);
            CUDA_CHECK(cudaMemcpyAsync(w_chunk, tmp.get(), chunk_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        total_bytes += ggml_nbytes(w);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const ggml_tensor * w : to_convert) {
            cache.map[w->data] = ggml_cuda_q4k_planar_info{ w->ne[0], w->ne[1] };
        }
    }
    q4k_planar_ensure_done_cnt(ctx.device, 8192u);
    GGML_LOG_INFO("[q4k-planar] dev=%d converted %zu Q4_K weight tensors in-place (%.1f MiB, 0 extra VRAM)\n",
            ctx.device, to_convert.size(), (double) total_bytes / (1024.0 * 1024.0));
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

bool ggml_cuda_q4k_planar_decode_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    if (!dst) {
        return false;
    }
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) {
        return false;
    }
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0 && src1 && dst &&
        src0->ne[0] == info.K && src0->ne[1] == info.N &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] >= 1 && src1->ne[1] <= 16 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q4k_planar_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    const int    T       = (int) src1->ne[1];
    const int    N       = (int) info.N;
    const int    n_sb    = (int) (info.K / 256);
    const int    n_bands = N / 32;
    const size_t ldy     = dst->nb[1] / sizeof(float);
    uint32_t *   d_cnt   = q4k_planar_get_done_cnt(ctx.device, (size_t) n_bands);
    const int    split_k = d_cnt ? q4k_planar_choose_splitk(ctx.device, n_bands, n_sb, false) : 1;
    cudaStream_t stream  = ctx.stream();

    if (split_k <= 1) {
        k_q4k_decode_wmma<<<dim3((unsigned) n_bands, 1u), 64, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
            nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1);
    } else {
        const size_t p_elems = (size_t) n_bands * (size_t) split_k * (size_t) T * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        k_q4k_decode_wmma<<<dim3((unsigned) n_bands, (unsigned) split_k), 64, 0, stream>>>(
            (const char *) src0->data, (const char *) src1->data, (float *) dst->data,
            partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, info);
#endif
}

bool ggml_cuda_q4k_planar_glu_applies(
        int cc, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * src1,
        const ggml_tensor * glu) {
#if defined(Q4K_PLANAR_HIP)
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    if (!w_gate || !w_up || !src1 || !glu || w_gate->type != GGML_TYPE_Q4_K || w_up->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    ggml_cuda_q4k_planar_info ig, iu;
    if (!ggml_cuda_q4k_planar_lookup(dev, w_gate->data, &ig) || !ggml_cuda_q4k_planar_lookup(dev, w_up->data, &iu)) {
        return false;
    }
    return ig.K == iu.K && ig.N == iu.N &&
        w_gate->ne[0] == ig.K && w_gate->ne[1] == ig.N && w_gate->ne[2] == 1 && w_gate->ne[3] == 1 &&
        w_up->ne[0]   == iu.K && w_up->ne[1]   == iu.N && w_up->ne[2]   == 1 && w_up->ne[3]   == 1 &&
        src1->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
        src1->ne[0] == ig.K && src1->ne[1] >= 1 && src1->ne[1] <= 16 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        glu->ne[0] == ig.N && glu->ne[1] == src1->ne[1] && glu->ne[2] == 1 && glu->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        glu->nb[0] == sizeof(float) && (glu->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, w_gate, w_up, src1, glu);
    return false;
#endif
}

void ggml_cuda_q4k_planar_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu) {
#if defined(Q4K_PLANAR_HIP)
    const int    T       = (int) src1->ne[1];
    const int    N       = (int) w_gate->ne[1];
    const int    n_sb    = (int) (w_gate->ne[0] / 256);
    const int    n_bands = N / 32;
    const size_t ldy     = glu->nb[1] / sizeof(float);
    uint32_t *   d_cnt   = q4k_planar_get_done_cnt(ctx.device, (size_t) n_bands);
    const int    split_k = d_cnt ? q4k_planar_choose_splitk(ctx.device, n_bands, n_sb, true) : 1;
    cudaStream_t stream  = ctx.stream();

    if (split_k <= 1) {
        k_q4k_glu_wmma<<<dim3((unsigned) n_bands, 1u), 64, 0, stream>>>(
            (const char *) w_gate->data, (const char *) w_up->data,
            (const char *) src1->data, (float *) glu->data,
            nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1);
    } else {
        const size_t p_elems = (size_t) n_bands * (size_t) (2 * split_k) * (size_t) T * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        k_q4k_glu_wmma<<<dim3((unsigned) n_bands, (unsigned) split_k), 64, 0, stream>>>(
            (const char *) w_gate->data, (const char *) w_up->data,
            (const char *) src1->data, (float *) glu->data,
            partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w_gate, w_up, src1, glu);
#endif
}

void ggml_cuda_q4k_planar_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        int n, const ggml_tensor * src1) {
#if defined(Q4K_PLANAR_HIP)
    GGML_ASSERT(n >= 1 && n <= 8);
    q4k_multi_args args{};
    args.n_mats = n;
    int total_bands = 0;
    for (int i = 0; i < n; ++i) {
        args.w[i]   = (const char *) w[i]->data;
        args.dst[i] = (float *) d[i]->data;
        args.ldy[i] = d[i]->nb[1] / sizeof(float);
        total_bands += (int) (w[i]->ne[1] / 32);
        args.band_end[i] = total_bands;
    }
    args.total_n = total_bands * 32;
    const int    T       = (int) src1->ne[1];
    const int    n_sb    = (int) (w[0]->ne[0] / 256);
    uint32_t *   d_cnt   = q4k_planar_get_done_cnt(ctx.device, (size_t) total_bands);
    const int    split_k = d_cnt ? q4k_planar_choose_splitk(ctx.device, total_bands, n_sb, false) : 1;
    cudaStream_t stream  = ctx.stream();

    if (split_k <= 1) {
        k_q4k_multi_wmma<<<dim3((unsigned) total_bands, 1u), 64, 0, stream>>>(
            args, (const char *) src1->data, nullptr, nullptr, T, n_sb, src1->nb[1], 1);
    } else {
        const size_t p_elems = (size_t) total_bands * (size_t) split_k * (size_t) T * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        k_q4k_multi_wmma<<<dim3((unsigned) total_bands, (unsigned) split_k), 64, 0, stream>>>(
            args, (const char *) src1->data, partial.get(), d_cnt, T, n_sb, src1->nb[1], split_k);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w, d, n, src1);
#endif
}

bool ggml_cuda_q4k_planar_prefill_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    if (!dst) {
        return false;
    }
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) {
        return false;
    }
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0 && src1 && dst &&
        src0->ne[0] == info.K && src0->ne[1] == info.N &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] >= 17 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q4k_planar_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    const int    M   = (int) src1->ne[1];
    const int    N   = (int) info.N;
    const int    K   = (int) info.K;
    const size_t ldy = dst->nb[1] / sizeof(float);
    const unsigned grid = (unsigned) (((M + PBM - 1) / PBM) * ((N + PBN - 1) / PBN));
    k_dense_f16_q4k_planar<<<grid, 256, 0, stream>>>(
        (const char *) src1->data, (const char *) src0->data, (float *) dst->data,
        M, N, K, ldy, src1->nb[1]);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src0, src1, dst, info);
#endif
}

void ggml_cuda_q4k_planar_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_q4k_planar_info & info, half * dst) {
#if defined(Q4K_PLANAR_HIP)
    const int64_t n_sb    = info.K / 256;
    const int64_t n_bands = info.N / 32;
    const unsigned grid   = (unsigned) std::min<int64_t>((n_bands * n_sb * 32 + 255) / 256, 8192);
    k_q4k_planar_dequant_f16<<<grid, 256, 0, stream>>>((const char *) src, dst, n_bands, n_sb);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src, info, dst);
#endif
}
