// dflash2-kernels.cu - the small kernels of the DFlash2 drafter, ported from Strata (MIT License, Copyright (c) 2026
// Niko1221 and the Strata contributors, https://github.com/Niko1221/Strata, engine/src/kernels/cuda/dflash2.cu at be0c00879):
// unchanged but for the includes (dflash2-strata.cuh).
#include "dflash2-strata.cuh"
#include "ggml-dev-config.h"
// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.


#if !defined(__HIPCC__)
#endif

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
inline constexpr bool kDf2PdlPrefetch = true;
#define DF2_PDL_RESTRICT
#else
inline constexpr bool kDf2PdlPrefetch = false;
#define DF2_PDL_RESTRICT __restrict__
#endif
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_variant = 0;   // bench only (df2_attention_variant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

// Bit-exact Wave32 register-only butterfly reductions via s26ts::xmov (v_permlanex16_b32 + DPP row_xmask on gfx10+,
// __shfl_xor_sync on CUDA / gfx906), eliminating ds_bpermute LDS round-trips across all DFlash2 drafter kernels.
__device__ __forceinline__ float df2_wave_sum(float v) { return s26ts::tplain<16>(v); }

__device__ __forceinline__ float df2_wave_max(float v) {
    v = fmaxf(v, s26ts::xmov<16>(v));
    v = fmaxf(v, s26ts::xmov<8>(v));
    v = fmaxf(v, s26ts::xmov<4>(v));
    v = fmaxf(v, s26ts::xmov<2>(v));
    v = fmaxf(v, s26ts::xmov<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_update_dpp(0, v, 0x160 + O, 0xf, 0xf, false);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = s26ts::xmov<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, int MAX_COLS = 8, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][MAX_COLS], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < MAX_COLS; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = s26ts::tsum<R>(vr, lane);
        const int r_out = s26ts::tsum_token<R>(lane);
        if (lane == s26ts::tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || defined(__GFX12__))
#define STRATA_DF2_WMMA_GFX12 1
#define STRATA_DF2_WMMA_GFX11 1
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx11_generic__) || defined(__GFX11__))
#define STRATA_DF2_WMMA_GFX12 0
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX12 0
#define STRATA_DF2_WMMA_GFX11 0
#endif

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H, c = i % H;
    const int groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    out[i] = resid ? resid[i] + acc : acc;
}

__global__ void rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = pow((double) theta, -(double) (2 * i) / (double) HD);
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

__global__ void rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads
    inv[i] = pow((double) theta, -(double) (2 * i) / (double) HD);
}

__global__ void iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void rope_table_inv_kernel(const int32_t* pos_, int rows, const double* inv_tab, float* table_) {
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    float* DF2_PDL_RESTRICT table = table_;
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const double inv = inv_tab[i];
    pdl_wait();
    double ang = (double) pos[r] * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);   // [-pi, pi]
    float s, c;
    sincosf((float) ang, &s, &c);
    pdl_trigger();
    table[(r * 2 + 0) * 64 + i] = c;
    table[(r * 2 + 1) * 64 + i] = s;
}

// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)
__global__ void norm_rope_kernel(const float* __restrict__ in, int in_stride, const float* __restrict__ gamma, const int32_t* __restrict__ pos,
                                 const float* __restrict__ table, float* __restrict__ out, int slot_mod, int heads, float eps) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float x = in[(size_t) r * in_stride + h * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_lds_barrier();
    const float tot = red[0] + red[1] + red[2] + red[3];
    const float v = x * rsqrtf(tot / (float) HD + eps) * gamma[d];
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        ggml_lds_barrier();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], s = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * s : v * c + y[d - 64] * s;
    }
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    // a ring (slot_mod > 0) is head-major [head][slot][128], the block's own keys row-major [row][head][128]
    out[slot_mod > 0 ? ((size_t) h * slot_mod + slot) * HD + d : ((size_t) slot * heads + h) * HD + d] = res;
}

__global__ void copy_rows_kernel(const float* __restrict__ in, float* __restrict__ out, const int32_t* __restrict__ pos, int slot_mod, int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    const int slot = slot_mod > 0 ? (int) (pos[r] % slot_mod) : r;
    out[slot_mod > 0 ? ((size_t) (c / HD) * slot_mod + slot) * HD + c % HD : (size_t) slot * cols + c] = in[i];
}

// ---- attention.  grid (query_heads / 4, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a query group share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]
__global__ void __launch_bounds__(128) attn_part_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                       const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, int q_per_kv, int groups_per_kv, int groups, int block_rows, float* __restrict__ part, int variant,
                                                       const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
    __shared__ __align__(16) float Qs[32 * AS];
    __shared__ __align__(16) float Ks[32 * AS];   // the K tile, then the V tile
    __shared__ __align__(16) float Ps[32 * PS];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];   // key t of the tile holds the context row it should (ring tags, serve: a ring left by another conversation)
    const int tile = blockIdx.x / groups, qgroup = blockIdx.x % groups, row_off = tile * 8;
    const int chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + block_rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + blockIdx.x) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = row_off + (a >> 2), g = a & 3;
        const int local_qh = (qgroup % groups_per_kv) * 4 + g;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (local_qh < q_per_kv) {
            v = *reinterpret_cast<const float4*>(q + ((size_t) row * q_heads + (kvh * q_per_kv + local_qh)) * HD + d4 * 4);
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        }
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    // a tile is 32 keys x 128 dims = 1024 float4: eight per thread, loaded into registers ahead of their use
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = *reinterpret_cast<const float4*>(ring + ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4);
            else if (k < nkeys) v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
            reg[u] = v;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        ggml_lds_barrier();   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);   // this tile's V, hidden behind the S stage and the softmax
        ggml_lds_barrier();
        if (tid < 64) {   // S tile: 4 queries x 4 keys per thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = row_off + (qi >> 2);
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];   // s + row - j < window, and the slot holds that row
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        ggml_lds_barrier();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        ggml_lds_barrier();   // Ps, corr_s complete; every read of Ks (the S tile) done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);   // the next tile's K, hidden behind the PV stage
        ggml_lds_barrier();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    ggml_lds_barrier();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Wave32 FP16 WMMA DFlash2 attention (gfx1100..gfx1151, STRATA_DFLASH_WMMA=1):
// Stages Q[32][136] and K[32][136] / V^T[128][36] in _Float16 (~24.4 KiB LDS vs ~42 KiB FP32 -> 2x CTA occupancy).
// All 4 Wave32s stay 100% active on S = Q * K^T (2x2 tiles of 16x16x16) and O += P * V (2x8 tiles of 16x16x16)
// via direct __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (zero rocWMMA dependency).
typedef _Float16 df2_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 df2_h8  __attribute__((ext_vector_type(8)));
typedef float df2_f8 __attribute__((ext_vector_type(8)));
#if STRATA_DF2_WMMA_GFX12
typedef df2_h8  df2_hfrag;
#else
typedef df2_h16 df2_hfrag;
#endif
__device__ __forceinline__ int df2_wmma_row(int i, int hi) {
#if STRATA_DF2_WMMA_GFX12
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
__device__ __forceinline__ df2_f8 df2_wmma_f16(df2_hfrag a, df2_hfrag b, df2_f8 c) {
#if STRATA_DF2_WMMA_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif STRATA_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ df2_hfrag df2_ld_h16(const _Float16* p) {
#if STRATA_DF2_WMMA_GFX12
    const int hi = (threadIdx.x & 31) >> 4;
    const uint4 a = *reinterpret_cast<const uint4*>(p + 8 * hi);
    return __builtin_bit_cast(df2_h8, a);
#else
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(df2_h16, t);
#endif
}

constexpr int AS_H = 136;   // 16-byte aligned FP16 Q/K stride (272 B)
constexpr int VS_H = 40;    // 16-byte aligned FP16 transposed V[d][t] stride (80 B = 32 keys + 8 pad)
constexpr int PS_H = 40;    // 16-byte aligned FP16 P[q][t] stride (80 B = 32 keys + 8 pad)

template <bool F16_RING, bool DYN_CHUNK>
__global__ void __launch_bounds__(128) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const void* __restrict__ kring_v, const void* __restrict__ vring_v,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int q_heads, int kv_heads, int q_per_kv, int groups_per_kv, int groups, int block_rows, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX11
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile = blockIdx.x / groups, qgroup = blockIdx.x % groups, row_off = tile * 8;
    const int chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + block_rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk) : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + blockIdx.x) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = row_off + (a >> 2), g = a & 3;
        const int local_qh = (qgroup % groups_per_kv) * 4 + g;
        _Float16 h4[4] = {(_Float16) 0.0f, (_Float16) 0.0f, (_Float16) 0.0f, (_Float16) 0.0f};
        if (local_qh < q_per_kv) {
            const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * q_heads + (kvh * q_per_kv + local_qh)) * HD + d4 * 4);
            h4[0] = (_Float16) (v.x * scale); h4[1] = (_Float16) (v.y * scale);
            h4[2] = (_Float16) (v.z * scale); h4[3] = (_Float16) (v.w * scale);
        }
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    // Each wave covers 16 queries (q_tile = (wave >> 1) * 16) and 64 output dims (d_base = (wave & 1) * 64, 4 tiles of 16)
    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4), k = k0 + t;
            uint2 r = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                if constexpr (F16_RING) {
                    r = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(ring_v) + off);
                } else {
                    const float4 v = *reinterpret_cast<const float4*>(static_cast<const float*>(ring_v) + off);
                    _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
                    memcpy(&r, h4, 8);
                }
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
                memcpy(&r, h4, 8);
            }
            reg[u] = r;
        }
    };
    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring_v, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        ggml_cuda_lds_barrier();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring_v, vblk);
        ggml_cuda_lds_barrier();

        // S = Q * K^T: all 4 Wave32s active on 2x2 grid of 16x16 tiles, 8 K-steps of 16
        df2_f8 sc_acc = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_hfrag qa = df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
            const df2_hfrag kb = df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
            sc_acc = df2_wmma_f16(qa, kb, sc_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + df2_wmma_row(i, hi);
            const int t = k_tile + l16;
            const int k = k0 + t;
            const int row = row_off + (qi >> 2);
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
        }
        ggml_cuda_lds_barrier();

        // Online softmax: 4 lanes per query, DPP register reduction, writes row-major FP16 Ps[qi][t]
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        ggml_cuda_lds_barrier();

        // Stage V transposed as Vt[d][t] so both P[q][0..15] and Vt[d][0..15] are contiguous 32B WMMA fragment loads
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i / (HD / 4), d4 = i % (HD / 4);
            _Float16 h4[4];
            memcpy(h4, &vreg[u], 8);
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = h4[0];
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = h4[1];
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = h4[2];
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = h4[3];
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring_v, kblk);
        ggml_cuda_lds_barrier();

        // Rescale O and accumulate O += P * V via 2 K-steps of 16 keys across 4 dim tiles (64 dims/wave)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_s[q_tile + df2_wmma_row(i, hi)];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
        }
        const df2_hfrag pa0 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
        const df2_hfrag pa1 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_hfrag vb0 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
            const df2_hfrag vb1 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
            O[dt] = df2_wmma_f16(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16(pa1, vb1, O[dt]);
        }
    }
    ggml_cuda_lds_barrier();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qi = q_tile + df2_wmma_row(i, hi);
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
        }
    }
#else
    (void) q; (void) kring_v; (void) vring_v; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) q_heads; (void) kv_heads; (void) q_per_kv; (void) groups_per_kv; (void) groups; (void) block_rows; (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    (void) causal;
    __builtin_trap();
#endif
}

static bool df2_attn_wmma_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool g11 = g11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName));
    });
    if (!g11) return false;
    if (env > 0) return true;
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return !(off11 != nullptr && off11[0] == '0') && !(woff11 != nullptr && woff11[0] == '0');
}
#endif  // __HIP_PLATFORM_AMD__

// Clean-room MIT sm_80+ BF16 Tensor Core DFlash2 attention (Ampere RTX 3090 + Blackwell RTX 5090).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both S = Q * K^T (all 128 threads active)
// and O = O * corr + P * V, keeping exact FP32 online softmax and full FP32 dynamic range via BF16 operands.
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_DF2_TC_SM80 1
#else
#define STRATA_DF2_TC_SM80 0
#endif

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if STRATA_DF2_TC_SM80
constexpr int AS16 = 136;   // 128 bf16 + 8 pad (16-byte aligned, bank-conflict-free)
constexpr int VS16 = 36;    // 32 bf16 + 4 pad (8-byte aligned)
#endif
template <bool RING_BF16>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* q_, const void* kring_v, const void* vring_v,
    const float* kblk_, const float* vblk_,
    const int32_t* anchor_pos_, int ring_slots, int window, int q_heads, int kv_heads, int q_per_kv, int groups_per_kv, int groups, int block_rows, float* part_, int variant,
    const int64_t* tag_, const int32_t* epoch_ptr_, bool causal) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT q = q_;
    const float* DF2_PDL_RESTRICT kblk = kblk_;
    const float* DF2_PDL_RESTRICT vblk = vblk_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    float* DF2_PDL_RESTRICT part = part_;
    const int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;

    __shared__ __align__(16) uint16_t Qs[32 * AS16];        // 8,704 B
    __shared__ __align__(16) union {
        uint16_t K[32 * AS16];                              // 8,704 B: [t][d]
        uint16_t VT[HD * VS16];                             // 9,216 B: [d][t]
    } kv_s;
    __shared__ __align__(16) uint16_t Ps16[32 * VS16];      // 2,304 B: [qi][t]
    __shared__ float Sc[32 * 33];                           // 4,224 B
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int tile = blockIdx.x / groups, qgroup = blockIdx.x % groups, row_off = tile * 8;
    const int chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = qgroup / groups_per_kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;      // 0..1: 16 queries each
    const int wk = warp & 1;       // 0..1: 16 keys (S) or 64 dims (PV)
    const int g = lane >> 2;       // 0..7
    const int tig = lane & 3;      // 0..3

    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + block_rows;
    const int eff_chunk = (nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk;
    const int k_begin = chunk * eff_chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + blockIdx.x) * 32) * 130;
    if (k_begin >= nkeys) return;

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    // Load-before-store Q staging: issue all 8 float4 global loads before dependent scale/convert/store.
    const float scale = rsqrtf((float) HD);
    float4 qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const int row = row_off + (a >> 2), gq = a & 3;
        const int local_qh = (qgroup % groups_per_kv) * 4 + gq;
        qreg[u] = (local_qh < q_per_kv)
            ? *reinterpret_cast<const float4*>(q + ((size_t) row * q_heads + (kvh * q_per_kv + local_qh)) * HD + d4 * 4)
            : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int i = tid + u * 128;
        const int a = i >> 5, d4 = i & 31;
        const uint32_t p0 = f2bf16x2(qreg[u].x * scale, qreg[u].y * scale);
        const uint32_t p1 = f2bf16x2(qreg[u].z * scale, qreg[u].w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { O[nd][0] = 0.0f; O[nd][1] = 0.0f; O[nd][2] = 0.0f; O[nd][3] = 0.0f; }

    const int k_end = min(k_begin + eff_chunk, nkeys);
    auto fetch = [&](int k0, uint2 (&reg)[8], const void* ring_v, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31, k = k0 + t;
            uint2 v2 = make_uint2(0u, 0u);
            if (k < nctx) {
                const size_t off = ((size_t) kvh * ring_slots + (lo + k) % ring_slots) * HD + d4 * 4;
                if constexpr (RING_BF16) {
                    const uint16_t* DF2_PDL_RESTRICT r16 = static_cast<const uint16_t*>(ring_v);
                    v2 = *reinterpret_cast<const uint2*>(r16 + off);
                } else {
                    const float* DF2_PDL_RESTRICT r32 = static_cast<const float*>(ring_v);
                    const float4 v = *reinterpret_cast<const float4*>(r32 + off);
                    v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
                }
            } else if (k < nkeys) {
                const float4 v = *reinterpret_cast<const float4*>(blk + ((size_t) (k - nctx) * kv_heads + kvh) * HD + d4 * 4);
                v2 = make_uint2(f2bf16x2(v.x, v.y), f2bf16x2(v.z, v.w));
            }
            reg[u] = v2;
        }
    };
    auto put_k = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = reg[u];
        }
    };
    auto put_vt = [&](const uint2 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const int d0 = d4 * 4;
            kv_s.VT[(d0 + 0) * VS16 + t] = (uint16_t) (reg[u].x & 0xffffu);
            kv_s.VT[(d0 + 1) * VS16 + t] = (uint16_t) (reg[u].x >> 16);
            kv_s.VT[(d0 + 2) * VS16 + t] = (uint16_t) (reg[u].y & 0xffffu);
            kv_s.VT[(d0 + 3) * VS16 + t] = (uint16_t) (reg[u].y >> 16);
        }
    };

    uint2 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring_v, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        ggml_lds_barrier();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring_v, vblk);
        ggml_lds_barrier();

        // Stage 1: S = Q * K^T (32 x 32 over HD=128) via BF16 Tensor Cores (all 4 warps active!).
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
        if (!(variant & 1)) {
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
            }
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = row_off + (qi >> 2);
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        ggml_lds_barrier();

        // Stage 2: Exact FP32 online softmax -> write Ps16[qi][t] as BF16.
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        ggml_lds_barrier();

        // Stage 3: Transpose-store V into kv_s.VT, prefetch next K, run O = O*corr + P * V via BF16 TC!
        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring_v, kblk);
        ggml_lds_barrier();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        if (!(variant & 2)) {
            const int d_base = wk * 64;
#pragma unroll
            for (int t = 0; t < 32; t += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    const int d_row = d_base + nd * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                    df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }

    ggml_lds_barrier();
    pdl_trigger();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q_; (void) kring_v; (void) vring_v; (void) kblk_; (void) vblk_; (void) anchor_pos_;
    (void) q_heads; (void) kv_heads; (void) q_per_kv; (void) groups_per_kv; (void) groups; (void) block_rows; (void) ring_slots; (void) window; (void) part_; (void) variant; (void) tag_; (void) epoch_ptr_;
    (void) causal;
#endif
}
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd);

template <bool DYN_CHUNK = false>
__global__ void attn_merge_kernel(const float* part_, const int32_t* anchor_pos_, int window, int q_heads, int q_per_kv, int groups_per_kv, int groups, int max_chunks, int block_rows, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    const int a = blockIdx.x;                      // (tile * groups + qgroup) * 32 + qi
    const int bx = a >> 5, qi = a & 31, d = threadIdx.x;
    const int tile = bx / groups, qgroup = bx % groups;
    const int row = tile * 8 + (qi >> 2), g = qi & 3;
    const int kvh = qgroup / groups_per_kv;
    const int local_qh = (qgroup % groups_per_kv) * 4 + g;
    if (local_qh >= q_per_kv) return;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + block_rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk) : kDf2Chunk;
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > max_chunks) nchunks = max_chunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (kvh * q_per_kv + local_qh) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).
__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int WARPS, bool COMPUTE, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm8_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;   // first row of this warp's group, over all the launch's matrices
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            w[r] = wq[(size_t) st * 256 + r * 32];
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        if constexpr (!COMPUTE) {
            for (int r = 0; r < R; ++r) acc[r][0] += (float) (w[r].x ^ w[r].y ^ w[r].z ^ w[r].w) * dw[r];
        } else {
            float xs[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The same GEMM with R rows a warp instead of 8 (R = 4, 2, 1): a group of 8 rows is shared by 8 / R warps, each reading only its rows' weights.  Every output keeps
// the arithmetic of gemm8_kernel (lane l's partial sums run over the same steps in the same order, the same shuffle tree), so the result is bitwise the same;
// what changes is the number of warps in flight: the small matrices (fc 2560 rows = 320 groups, the 640-row convolution kernels) fill only a third of the
// card with one warp per group, and a warp that waits for its 4 KB step per row stalls the group.
template <int WARPS, int R, int UNR, bool HIP_NT = false, int MAX_COLS = 8>
__global__ void __launch_bounds__(WARPS * 32) gemm_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const int4* __restrict__ wq = reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][MAX_COLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) acc[r][c] = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1200
    constexpr int kEffUnr = (WARPS == 1 && R == 1 && UNR > 2) ? 2 : UNR;
#else
    constexpr int kEffUnr = UNR;
#endif
#pragma unroll kEffUnr
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
#if defined(__HIPCC__)
            if constexpr (HIP_NT) {
                using df2_v4i = int __attribute__((ext_vector_type(4)));
                const df2_v4i v = __builtin_nontemporal_load(reinterpret_cast<const df2_v4i*>(wq + (size_t) st * 256 + r * 32));
                w[r] = make_int4(v[0], v[1], v[2], v[3]);
            } else {
                w[r] = wq[(size_t) st * 256 + r * 32];
            }
#else
            w[r] = wq[(size_t) st * 256 + r * 32];
#endif
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        if constexpr (MAX_COLS <= 8) {
            float xs[MAX_COLS];
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs[c], (float) isum, acc[r][c]);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) {
                const float xsc = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xsc, (float) isum, acc[r][c]);
                }
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R, MAX_COLS>(acc, lane, ncols, sg, row0 + sub * R);
}

// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8)
//
// Same tiling as the Q8 plane: a group of 8 rows is a unit and a step is 512 values of the reduction axis.  A row's 512 values are 256 bytes in the
// step (2 KB for the group), lane = block * 2 + half takes 8 bytes = 16 values as two words.  Word 0 holds values 0-3 in its four low nibbles and
// 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) are the int8 words dp4a wants, as
// unsigned q = 0..15 (value = (q - 8) * d, ggml Q4_0).  sum((q - 8) x) = sum(q x) - 8 sum(x): the sum of the lane's 16 activations is one more dp4a
// per word and column, shared by the 8 rows.  The fp16 block scales follow the nibble plane (n_out * n_in / 2 bytes) in the Q8 plane's order.
template <int WARPS, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm4_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int R = 8;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) * R;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1);
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];   // 8 rows x 32 lanes x 8 bytes = 2 KB a step
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int xsum = STRATA_DP4A(0x01010101, x.x, 0);
            xsum = STRATA_DP4A(0x01010101, x.y, xsum);
            xsum = STRATA_DP4A(0x01010101, x.z, xsum);
            xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0);
}

// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, as gemm_rows_kernel is to gemm8_kernel: a group of 8 rows is shared by 8 / R warps, each reading only its
// rows' nibbles and scales; every output keeps the arithmetic of gemm4_kernel (same steps in the same order per lane, the same xsum and shuffle tree), so the result is bitwise
// the same.  The activations' per-column sum is recomputed by each of the group's warps (4 dp4a a column and step).
template <int WARPS, int R, int UNR, int MAX_COLS = 8>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    constexpr int SUBS = 8 / R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi / SUBS) * 8, sub = wi % SUBS;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in / 32, steps = nb / 16;
    const uint2* __restrict__ wq = reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * R * 32;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * R * 16;
    const int4* DF2_PDL_RESTRICT xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[R][MAX_COLS];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < MAX_COLS; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 raw = wq[(size_t) st * 256 + r * 32];
            w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            dw[r] = __half2float(wd[(size_t) st * 128 + r * 16]);
        }
        if constexpr (kDf2PdlPrefetch) { if (st == 0) pdl_wait(); }
        if constexpr (MAX_COLS <= 8) {
            float xs[MAX_COLS];
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) {
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
                int xsum = STRATA_DP4A(0x01010101, x.x, 0);
                xsum = STRATA_DP4A(0x01010101, x.y, xsum);
                xsum = STRATA_DP4A(0x01010101, x.z, xsum);
                xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xs[c], (float) (isum - 8 * xsum), acc[r][c]);
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < MAX_COLS; ++c) {
                const float xsc = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
                const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
                int xsum = STRATA_DP4A(0x01010101, x.x, 0);
                xsum = STRATA_DP4A(0x01010101, x.y, xsum);
                xsum = STRATA_DP4A(0x01010101, x.z, xsum);
                xsum = STRATA_DP4A(0x01010101, x.w, xsum);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w[r].x, x.x, 0);
                    isum = STRATA_DP4A(w[r].y, x.y, isum);
                    isum = STRATA_DP4A(w[r].z, x.z, isum);
                    isum = STRATA_DP4A(w[r].w, x.w, isum);
                    acc[r][c] = fmaf(dw[r] * xsc, (float) (isum - 8 * xsum), acc[r][c]);
                }
            }
        }
    }
    pdl_trigger();
    df2_reduce_store_cols<R, MAX_COLS>(acc, lane, ncols, sg, row0 + sub * R);
}

// Clean-room MIT sm_80+ INT8 Tensor Core DFlash2 GEMM (Ampere RTX 3090 + Blackwell RTX 5090 / PRO 5000).
// Uses PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 matching DFlash2's exact ncols <= 8 shape:
// each 128-thread CTA owns 16 output rows (two 8-row tiled groups), stages the 512-K activation step in smem (4.5 KB),
// and splits the 16 K-blocks across 4 warps with 16-byte coalesced uint4 loads on Q4_0 weights (exact signed q - 8,
// zero xsum overhead, zero weight smem, zero spills).
// Exact bit-parallel conversion of four 4-bit unsigned nibbles q in [0..15] (in bytes 0..3) to signed int8 (q - 8) in [-8..7].
__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* xq_,
                                                      const float* xd_, int n_in, int ncols) {
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];   // 4,096 B
    __shared__ float s_xd[8][16];                 //   512 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 6,656 B -> max occupancy)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* DF2_PDL_RESTRICT xq4 = reinterpret_cast<const int4*>(xq);

    pdl_wait();
    for (int st = 0; st < steps; ++st) {
        // Cooperatively stage 512 int8 activations + 16 scales for all ncols <= 8 columns (16-byte coalesced).
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4;
            const int bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
        }
        ggml_lds_barrier();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint4 r1 = *reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = *reinterpret_cast<const uint32_t*>(p0 + tig * 4);
                a2 = *reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4);
                a1 = *reinterpret_cast<const uint32_t*>(p1 + tig * 4);
                a3 = *reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4);
            }
            const float dw0 = __half2float(base_d0[(size_t) st * 128 + g * 16 + bi]);
            const float dw1 = __half2float(base_d1[(size_t) st * 128 + g * 16 + bi]);
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        ggml_lds_barrier();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    ggml_lds_barrier();

    pdl_trigger();
    const int r = tid >> 3;
    const int c = tid & 7;
    if (c < ncols) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        sg.y[(size_t) c * sg.n_out + row0 + r] = sum;
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// Clean-room MIT sm_80+ batched INT8 Tensor Core DFlash2 GEMM for arbitrary ncols (prefill context updates):
// each 128-thread CTA owns 16 output rows x up to 64 columns, reading weights ONCE per 64 tokens (8x fewer weight loads!).
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];  // 8,192 B (64 cols x 4 blocks of 32)
    __shared__ float s_xd[64][4];                 // 1,024 B
    __shared__ float s_out[4][16][8];             // 2,048 B (total 11.2 KB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int row_g = blockIdx.x * 16;
    const int c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8;
    const int tot_d = nc * 4;
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3;
                const int k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    __ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2;
                const int bi4 = i & 3;
                s_xd[c][bi4] = __ldg(xd + (size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4);
            }
            ggml_lds_barrier();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
                a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
            }
            const float dw0 = __half2float(__ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(__ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            ggml_lds_barrier();
        }
    }

    const int r = tid >> 3;
    const int c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        ggml_lds_barrier();
        if (c0 + c < nc) {
            const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] = sum;
        }
        ggml_lds_barrier();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// Zero output segments prior to Split-K atomicAdd accumulation (one coalesced launch across all fused matrices).
__global__ void df2_zero_segs_kernel(Df2Segs segs, int total_rows, int ncols) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_rows * ncols) return;
    const int c  = idx / total_rows;
    const int rg = idx % total_rows;
    const Df2Seg sg = df2_pick(segs, rg);
    sg.y[(size_t) c * sg.n_out + (rg - sg.row0)] = 0.0f;
}

// RDNA3 (gfx11 Wave32) INT8 WMMA DFlash2 GEMM for ncols <= 16 (Q4_0 and Q8_0), 16 rows/CTA with optional Split-K.
// - Unsigned Q4 WMMA (A_signed=false, B_signed=true) initialized with -8 * xsum eliminates per-block nibble sign-extension.
// - Wave-uniform 32-byte scalar loads for the 16 row scales eliminate all 8 cross-lane ds_bpermute shuffles per block.
// - Optional Split-K (gridDim.y > 1) saturates all 84 CUs on small-M matrices (conv_proj, ckv, o_proj, down_proj, fc).
template <bool Q4, bool SPLIT_K = false>
__global__ void __launch_bounds__(128) gemm_wmma_gfx11_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                              const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_WMMA_GFX11
    using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    __shared__ union {
        int4  x[16][33];        // 16 cols x 33 int4 (32 used + 1 pad for bank-conflict-free ds_read_b128) = 8,448 B
        float out[4][16][17];   // 4 warps x 16 rows x 17 cols (1 pad) = 4,352 B (disjoint lifetime)
    } smem;
    __shared__ float s_xd[16][16];    // 1,024 B
    __shared__ int   s_xsum[16][16];  // 1,024 B (used only when Q4==true; total 10.25 KB LDS -> 6 CTAs/CU)

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int r16    = lane & 15;
    const int half_l = lane >> 4;
    const int d_sh   = half_l << 4;

    const int row_g = blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0  = row_g - sg.row0;
    const int nb    = n_in >> 5;
    const int steps = nb >> 4;
    const int st_begin = SPLIT_K ? (steps * (int) blockIdx.y) / (int) gridDim.y : 0;
    const int st_end   = SPLIT_K ? (steps * ((int) blockIdx.y + 1)) / (int) gridDim.y : steps;
    if constexpr (SPLIT_K) {
        if (st_begin >= st_end) return;
    }

    const int n_in_i4 = n_in >> 4;
    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* __restrict__ base_q =
        reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const __half* __restrict__ base_d = sg.d + (size_t) row0 * nb;

    // Zero unused activation columns once before the step loop (never overwritten inside the loop).
    if (ncols < 16) {
        const int z_i4 = (16 - ncols) * 32;
        for (int i = tid; i < z_i4; i += 128) {
            const int c  = ncols + (i >> 5);
            const int k4 = i & 31;
            smem.x[c][k4] = make_int4(0, 0, 0, 0);
        }
        const int z_d = (16 - ncols) * 16;
        for (int i = tid; i < z_d; i += 128) {
            const int c  = ncols + (i >> 4);
            const int bi = i & 15;
            s_xd[c][bi] = 0.0f;
            if constexpr (Q4) {
                s_xsum[c][bi] = 0;
            }
        }
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const int tot_i4 = ncols * 32;
    const int tot_d  = ncols * 16;

    for (int st = st_begin; st < st_end; ++st) {
        if constexpr (Q4) {
            for (int i = tid; i < tot_d; i += 128) {
                const int c  = i >> 4;
                const int bi = i & 15;
                s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
                const int4 x0 = xq4[(size_t) c * n_in_i4 + st * 32 + bi * 2];
                const int4 x1 = xq4[(size_t) c * n_in_i4 + st * 32 + bi * 2 + 1];
                smem.x[c][bi * 2]     = x0;
                smem.x[c][bi * 2 + 1] = x1;
                int xs = STRATA_DP4A(x0.x, 0x01010101, 0);
                xs     = STRATA_DP4A(x0.y, 0x01010101, xs);
                xs     = STRATA_DP4A(x0.z, 0x01010101, xs);
                xs     = STRATA_DP4A(x0.w, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.x, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.y, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.z, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.w, 0x01010101, xs);
                s_xsum[c][bi] = -8 * xs;
            }
        } else {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c  = i >> 5;
                const int k4 = i & 31;
                smem.x[c][k4] = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c  = i >> 4;
                const int bi = i & 15;
                s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
            }
        }
        ggml_cuda_lds_barrier();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            v8i ci;
#if STRATA_DF2_WMMA_GFX12
            using v2i = __attribute__((__vector_size__(2 * sizeof(int)))) int;
            v2i a0, a1;
            if constexpr (Q4) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base_q + (size_t) st * 4096 + bi * 256 + r16 * 16);
                const uint32_t rw0 = p32[half_l];
                const uint32_t rw1 = p32[2 + half_l];
                a0 = { (int) (rw0 & 0x0F0F0F0Fu), (int) ((rw0 >> 4) & 0x0F0F0F0Fu) };
                a1 = { (int) (rw1 & 0x0F0F0F0Fu), (int) ((rw1 >> 4) & 0x0F0F0F0Fu) };
                const int x8 = s_xsum[r16][bi];
                ci = { x8, x8, x8, x8, x8, x8, x8, x8 };
            } else {
                const uint8_t* p = base_q + (size_t) st * 8192 + bi * 512 + r16 * 32 + half_l * 8;
                const int2 raw0 = *reinterpret_cast<const int2*>(p);
                const int2 raw1 = *reinterpret_cast<const int2*>(p + 16);
                a0 = { raw0.x, raw0.y };
                a1 = { raw1.x, raw1.y };
                ci = { 0, 0, 0, 0, 0, 0, 0, 0 };
            }
            const int4 xb0 = smem.x[r16][bi * 2];
            const int4 xb1 = smem.x[r16][bi * 2 + 1];
            const v2i b0 = half_l ? v2i{ xb0.z, xb0.w } : v2i{ xb0.x, xb0.y };
            const v2i b1 = half_l ? v2i{ xb1.z, xb1.w } : v2i{ xb1.x, xb1.y };

            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(!Q4, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(!Q4, a1, true, b1, ci, false);

            // Half-wave uniform 16-byte load of the 8 contiguous row scales (8*half_l .. +7)
            const uint4 dp_v = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16 + half_l * 8);
            const uint32_t dp_w[4] = { dp_v.x, dp_v.y, dp_v.z, dp_v.w };
            const float xd_c = s_xd[r16][bi];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = __half2float(__ushort_as_half((uint16_t) (dp_w[k] & 0xFFFFu)));
                const float w1 = __half2float(__ushort_as_half((uint16_t) (dp_w[k] >> 16)));
                acc[2 * k]     = fmaf(w0 * xd_c, (float) ci[2 * k],     acc[2 * k]);
                acc[2 * k + 1] = fmaf(w1 * xd_c, (float) ci[2 * k + 1], acc[2 * k + 1]);
            }
#else
            v4i a0, a1;
            if constexpr (Q4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(base_q + (size_t) st * 4096 + bi * 256 + r16 * 16);
                a0 = {
                    (int) ( raw.x       & 0x0F0F0F0Fu),
                    (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                    (int) ( raw.y       & 0x0F0F0F0Fu),
                    (int) ((raw.y >> 4) & 0x0F0F0F0Fu)
                };
                a1 = {
                    (int) ( raw.z       & 0x0F0F0F0Fu),
                    (int) ((raw.z >> 4) & 0x0F0F0F0Fu),
                    (int) ( raw.w       & 0x0F0F0F0Fu),
                    (int) ((raw.w >> 4) & 0x0F0F0F0Fu)
                };
                const int x8 = s_xsum[r16][bi];
                ci = { x8, x8, x8, x8, x8, x8, x8, x8 };
            } else {
                const uint8_t* p = base_q + (size_t) st * 8192 + bi * 512 + r16 * 32;
                const int4 raw0 = *reinterpret_cast<const int4*>(p);
                const int4 raw1 = *reinterpret_cast<const int4*>(p + 16);
                a0 = { raw0.x, raw0.y, raw0.z, raw0.w };
                a1 = { raw1.x, raw1.y, raw1.z, raw1.w };
                ci = { 0, 0, 0, 0, 0, 0, 0, 0 };
            }
            const int4 xb0 = smem.x[r16][bi * 2];
            const int4 xb1 = smem.x[r16][bi * 2 + 1];
            const v4i b0 = { xb0.x, xb0.y, xb0.z, xb0.w };
            const v4i b1 = { xb1.x, xb1.y, xb1.z, xb1.w };

            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(!Q4, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(!Q4, a1, true, b1, ci, false);

            // Wave-uniform 32-byte load of all 16 row scales (scalar cache, zero ds_bpermute).
            const uint4 dp0 = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16);
            const uint4 dp1 = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16 + 8);
            const uint32_t dp[8] = { dp0.x, dp0.y, dp0.z, dp0.w, dp1.x, dp1.y, dp1.z, dp1.w };
            const float xd_c = s_xd[r16][bi];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float wdk = __half2float(__ushort_as_half((uint16_t) (dp[k] >> d_sh)));
                acc[k] = fmaf(wdk * xd_c, (float) ci[k], acc[k]);
            }
#endif
        }
        ggml_cuda_lds_barrier();
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem.out[warp][df2_wmma_row(k, half_l)][r16] = acc[k];
    }
    ggml_cuda_lds_barrier();

    const int tot_out = ncols * 16;
    for (int idx = tid; idx < tot_out; idx += 128) {
        const int c = idx >> 4;
        const int r = idx & 15;
        const float sum = (smem.out[0][r][c] + smem.out[1][r][c]) + (smem.out[2][r][c] + smem.out[3][r][c]);
        if constexpr (SPLIT_K) {
            atomicAdd(&sg.y[(size_t) c * sg.n_out + row0 + r], sum);
        } else {
            sg.y[(size_t) c * sg.n_out + row0 + r] = sum;
        }
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

// 32 rows/CTA RDNA3 WMMA GEMM (2 row-tiles x 2 K-split warps): halves activation staging & barrier overhead
// on large-M matrices (gate+up 16384 -> 512 CTAs, lm_head 65536 -> 2048 CTAs) while keeping 24 waves/CU.
template <bool Q4>
__global__ void __launch_bounds__(128) gemm_wmma_gfx11_32r_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                                  const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_WMMA_GFX11
    using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
    using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

    __shared__ union {
        int4  x[16][33];        // 8,448 B
        float out[4][16][17];   // 4,352 B (warps 0,1 -> tile 0; warps 2,3 -> tile 1)
    } smem;
    __shared__ float s_xd[16][16];    // 1,024 B
    __shared__ int   s_xsum[16][16];  // 1,024 B

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int rt     = warp >> 1;   // 0 or 1: 16-row tile within this 32-row CTA
    const int kw     = warp & 1;    // 0 or 1: K-block half
    const int lane   = tid & 31;
    const int r16    = lane & 15;
    const int half_l = lane >> 4;
    const int d_sh   = half_l << 4;

    const int row_base = blockIdx.x * 32;
    const int row_g    = row_base + rt * 16;
    const Df2Seg sg    = df2_pick(segs, row_g);
    const int row0     = row_g - sg.row0;
    const int nb       = n_in >> 5;
    const int steps    = nb >> 4;
    const int n_in_i4  = n_in >> 4;
    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* __restrict__ base_q =
        reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const __half* __restrict__ base_d = sg.d + (size_t) row0 * nb;

    if (ncols < 16) {
        const int z_i4 = (16 - ncols) * 32;
        for (int i = tid; i < z_i4; i += 128) {
            smem.x[ncols + (i >> 5)][i & 31] = make_int4(0, 0, 0, 0);
        }
        const int z_d = (16 - ncols) * 16;
        for (int i = tid; i < z_d; i += 128) {
            const int c = ncols + (i >> 4), bi = i & 15;
            s_xd[c][bi] = 0.0f;
            if constexpr (Q4) { s_xsum[c][bi] = 0; }
        }
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const int tot_i4 = ncols * 32;
    const int tot_d  = ncols * 16;

    for (int st = 0; st < steps; ++st) {
        if constexpr (Q4) {
            for (int i = tid; i < tot_d; i += 128) {
                const int c  = i >> 4;
                const int bi = i & 15;
                s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
                const int4 x0 = xq4[(size_t) c * n_in_i4 + st * 32 + bi * 2];
                const int4 x1 = xq4[(size_t) c * n_in_i4 + st * 32 + bi * 2 + 1];
                smem.x[c][bi * 2]     = x0;
                smem.x[c][bi * 2 + 1] = x1;
                int xs = STRATA_DP4A(x0.x, 0x01010101, 0);
                xs     = STRATA_DP4A(x0.y, 0x01010101, xs);
                xs     = STRATA_DP4A(x0.z, 0x01010101, xs);
                xs     = STRATA_DP4A(x0.w, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.x, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.y, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.z, 0x01010101, xs);
                xs     = STRATA_DP4A(x1.w, 0x01010101, xs);
                s_xsum[c][bi] = -8 * xs;
            }
        } else {
            for (int i = tid; i < tot_i4; i += 128) {
                smem.x[i >> 5][i & 31] = xq4[(size_t) (i >> 5) * n_in_i4 + st * 32 + (i & 31)];
            }
            for (int i = tid; i < tot_d; i += 128) {
                s_xd[i >> 4][i & 15] = xd[(size_t) (i >> 4) * nb + st * 16 + (i & 15)];
            }
        }
        ggml_cuda_lds_barrier();

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int bi = kw + s * 2;
            v8i ci;
#if STRATA_DF2_WMMA_GFX12
            using v2i = __attribute__((__vector_size__(2 * sizeof(int)))) int;
            v2i a0, a1;
            if constexpr (Q4) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(base_q + (size_t) st * 4096 + bi * 256 + r16 * 16);
                const uint32_t rw0 = p32[half_l];
                const uint32_t rw1 = p32[2 + half_l];
                a0 = { (int) (rw0 & 0x0F0F0F0Fu), (int) ((rw0 >> 4) & 0x0F0F0F0Fu) };
                a1 = { (int) (rw1 & 0x0F0F0F0Fu), (int) ((rw1 >> 4) & 0x0F0F0F0Fu) };
                const int x8 = s_xsum[r16][bi];
                ci = { x8, x8, x8, x8, x8, x8, x8, x8 };
            } else {
                const uint8_t* p = base_q + (size_t) st * 8192 + bi * 512 + r16 * 32 + half_l * 8;
                const int2 raw0 = *reinterpret_cast<const int2*>(p);
                const int2 raw1 = *reinterpret_cast<const int2*>(p + 16);
                a0 = { raw0.x, raw0.y };
                a1 = { raw1.x, raw1.y };
                ci = { 0, 0, 0, 0, 0, 0, 0, 0 };
            }
            const int4 xb0 = smem.x[r16][bi * 2];
            const int4 xb1 = smem.x[r16][bi * 2 + 1];
            const v2i b0 = half_l ? v2i{ xb0.z, xb0.w } : v2i{ xb0.x, xb0.y };
            const v2i b1 = half_l ? v2i{ xb1.z, xb1.w } : v2i{ xb1.x, xb1.y };

            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(!Q4, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(!Q4, a1, true, b1, ci, false);

            const uint4 dp_v = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16 + half_l * 8);
            const uint32_t dp_w[4] = { dp_v.x, dp_v.y, dp_v.z, dp_v.w };
            const float xd_c = s_xd[r16][bi];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = __half2float(__ushort_as_half((uint16_t) (dp_w[k] & 0xFFFFu)));
                const float w1 = __half2float(__ushort_as_half((uint16_t) (dp_w[k] >> 16)));
                acc[2 * k]     = fmaf(w0 * xd_c, (float) ci[2 * k],     acc[2 * k]);
                acc[2 * k + 1] = fmaf(w1 * xd_c, (float) ci[2 * k + 1], acc[2 * k + 1]);
            }
#else
            v4i a0, a1;
            if constexpr (Q4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(base_q + (size_t) st * 4096 + bi * 256 + r16 * 16);
                a0 = {
                    (int) ( raw.x       & 0x0F0F0F0Fu),
                    (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                    (int) ( raw.y       & 0x0F0F0F0Fu),
                    (int) ((raw.y >> 4) & 0x0F0F0F0Fu)
                };
                a1 = {
                    (int) ( raw.z       & 0x0F0F0F0Fu),
                    (int) ((raw.z >> 4) & 0x0F0F0F0Fu),
                    (int) ( raw.w       & 0x0F0F0F0Fu),
                    (int) ((raw.w >> 4) & 0x0F0F0F0Fu)
                };
                const int x8 = s_xsum[r16][bi];
                ci = { x8, x8, x8, x8, x8, x8, x8, x8 };
            } else {
                const uint8_t* p = base_q + (size_t) st * 8192 + bi * 512 + r16 * 32;
                const int4 raw0 = *reinterpret_cast<const int4*>(p);
                const int4 raw1 = *reinterpret_cast<const int4*>(p + 16);
                a0 = { raw0.x, raw0.y, raw0.z, raw0.w };
                a1 = { raw1.x, raw1.y, raw1.z, raw1.w };
                ci = { 0, 0, 0, 0, 0, 0, 0, 0 };
            }
            const int4 xb0 = smem.x[r16][bi * 2];
            const int4 xb1 = smem.x[r16][bi * 2 + 1];
            const v4i b0 = { xb0.x, xb0.y, xb0.z, xb0.w };
            const v4i b1 = { xb1.x, xb1.y, xb1.z, xb1.w };

            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(!Q4, a0, true, b0, ci, false);
            ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(!Q4, a1, true, b1, ci, false);

            const uint4 dp0 = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16);
            const uint4 dp1 = *reinterpret_cast<const uint4*>(base_d + (size_t) st * 256 + bi * 16 + 8);
            const uint32_t dp[8] = { dp0.x, dp0.y, dp0.z, dp0.w, dp1.x, dp1.y, dp1.z, dp1.w };
            const float xd_c = s_xd[r16][bi];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float wdk = __half2float(__ushort_as_half((uint16_t) (dp[k] >> d_sh)));
                acc[k] = fmaf(wdk * xd_c, (float) ci[k], acc[k]);
            }
#endif
        }
        ggml_cuda_lds_barrier();
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem.out[warp][df2_wmma_row(k, half_l)][r16] = acc[k];
    }
    ggml_cuda_lds_barrier();

    const Df2Seg sg0 = df2_pick(segs, row_base);
    const Df2Seg sg1 = df2_pick(segs, row_base + 16);
    const int tot_out = ncols * 32;
    for (int idx = tid; idx < tot_out; idx += 128) {
        const int c     = idx >> 5;
        const int r32   = idx & 31;
        const int rt_o  = r32 >> 4;
        const int r16_o = r32 & 15;
        const Df2Seg sgo = (rt_o == 0) ? sg0 : sg1;
        const int r0_o   = (row_base + rt_o * 16) - sgo.row0;
        const float sum  = smem.out[rt_o * 2][r16_o][c] + smem.out[rt_o * 2 + 1][r16_o][c];
        sgo.y[(size_t) c * sgo.n_out + r0_o + r16_o] = sum;
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
static bool df2_wmma_gemm_enabled() {
    static const int env = [] {
        const char* v = std::getenv("LLAMA_DFLASH_WMMA_GEMM");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const bool g11 = g11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName));
    });
    if (!g11) return false;
    if (env > 0) return true;
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return !(off11 != nullptr && off11[0] == '0') && !(woff11 != nullptr && woff11[0] == '0');
}
#endif

// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* xq, float* xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int q = __float2int_rn(v * inv);
    xq[(size_t) col * K + blk * 32 + lane] = (int8_t) q;
    if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
}

// rows [ncols][K] -> planar [ncols][K_pad]; grid (ceil(K_pad / 32 / 8), ncols), 256 threads (a warp per block)
__global__ void quant_rows_kernel(const float* x_, int K, int K_pad, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K_pad) return;
    if (blk * 32 >= K) {
        xq_[(size_t) col * K_pad + blk * 32 + lane] = 0;
        if (lane == 0) xd_[(size_t) col * (K_pad / 32) + blk] = 0.0f;
        return;
    }
    pdl_wait();
    const float v = x[(size_t) col * K + blk * 32 + lane];
    pdl_trigger();
    quant_block(v, blk, col, K_pad, xq_, xd_);
}

// RMS norm of row `col` (N values) then the planar quantization of the normalized values (stride N_pad); also writes them when xn != null.  One block of 256 per row.
__global__ void rms_quant_kernel(const float* h_, const float* gamma, float* xn_, int N, int N_pad, float eps,
                                 int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    pdl_wait();
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    pdl_trigger();
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N_pad, xq_, xd_);
    }
    for (int blk = (N / 32) + warp; blk * 32 < N_pad; blk += 8) {
        xq_[(size_t) col * N_pad + blk * 32 + lane] = 0;
        if (lane == 0) xd_[(size_t) col * (N_pad / 32) + blk] = 0.0f;
    }
}

// conv (as conv_kernel, no residual) then the planar quantization (stride H_pad): grid (ceil(H_pad / 32 / 8), rows), 256 threads
template <int K_CONV>
__global__ void conv_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base, int H, int H_pad, int group,
                                  int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H_pad) return;
    if (blk * 32 >= H) {
        xq_[(size_t) b * H_pad + blk * 32 + lane] = 0;
        if (lane == 0) xd_[(size_t) b * (H_pad / 32) + blk] = 0.0f;
        return;
    }
    const int c = blk * 32 + lane, groups = H / group, g = c / group;
    pdl_wait();
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < K_CONV; ++o) {
        if (b - o >= 0) {
            const float k = base[(size_t) o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + g];
            acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
        }
    }
    pdl_trigger();
    quant_block(acc, blk, b, H_pad, xq_, xd_);
}

// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization (stride H_pad).
// One block of 1024 threads per row: a warp owns whole 32-blocks (96 of them for 3072, 208 for 6656), so the quantization needs no exchange.
template <int K_CONV, int MAX_J>
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* x_, const float* dyn_, int dyn_stride, const float* base,
                                                              float* h_, const float* gamma, float* xn_, int H, int H_pad, int group,
                                                              float eps, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT x = x_;
    const float* DF2_PDL_RESTRICT dyn = dyn_;
    float* DF2_PDL_RESTRICT h = h_;
    float* DF2_PDL_RESTRICT xn = xn_;
    const int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nb = H / 32, nb_pad = H_pad / 32;
    __shared__ float red[32];
    pdl_wait();
    float v[MAX_J];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int blk = warp + j * 32;
        v[j] = 0.0f;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            float acc = 0.0f;
#pragma unroll
            for (int o = 0; o < K_CONV; ++o) {
                if (b - o < 0) continue;
                const float k = base[(size_t) o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
            }
            v[j] = h[(size_t) b * H + c] + acc;
            h[(size_t) b * H + c] = v[j];
            ss += v[j] * v[j];
        }
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) H + eps);
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int blk = warp + j * 32;
        if (blk < nb) {
            const int c = blk * 32 + lane;
            const float y = v[j] * scale * gamma[c];
            if (xn) xn[(size_t) b * H + c] = y;
            quant_block(y, blk, b, H_pad, xq_, xd_);
        }
    }
    for (int blk = nb + warp; blk < nb_pad; blk += 32) {
        xq_[(size_t) b * H_pad + blk * 32 + lane] = 0;
        if (lane == 0) xd_[(size_t) b * nb_pad + blk] = 0.0f;
    }
}

// q and k of the block: per (row, head) RMS norm and optional rope (table == nullptr => NoPE)
__global__ void norm_rope_qk_kernel(const float* q_, const float* k_, const float* gq, const float* gk,
                                    const float* table_, float* qo_, float* ko_, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* DF2_PDL_RESTRICT in = isq ? q_ : k_;
    const float* __restrict__ gamma = isq ? gq : gk;
    const float* DF2_PDL_RESTRICT table = table_;
    float* DF2_PDL_RESTRICT out = isq ? qo_ : ko_;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gamma[d];
    pdl_wait();
    const float x = in[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    float res = v;
    if (table != nullptr) {
        y[d] = v;
        ggml_lds_barrier();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        res = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
    pdl_trigger();
    out[((size_t) r * heads + h) * HD + d] = res;
}

// the context update's ring write: K norm + optional rope (table == nullptr => NoPE) and V copy into head-major ring slot pos % slots
__global__ void kv_ring_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                               const float* table_, float* kring_, float* vring_, int slots, int heads, float eps,
                               int64_t* tag_, const int32_t* epoch_ptr_) {
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    float* DF2_PDL_RESTRICT kring = kring_;
    float* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_cuda_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    float kval = v;
    if (table != nullptr) {
        y[d] = v;
        ggml_cuda_lds_barrier();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    pdl_trigger();
    kring[at] = kval;
    vring[at] = vin[((size_t) r * heads + h) * HD + d];
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

// BF16 KV ring write: bit-exact round-to-nearest-even bf16 matching attn_part_tc_kernel's conversion, halving KV ring traffic.
__global__ void kv_ring_bf16_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                                    const float* table_, uint16_t* kring_, uint16_t* vring_, int slots, int heads, float eps,
                                    int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    uint16_t* DF2_PDL_RESTRICT kring = kring_;
    uint16_t* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_cuda_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    float kval = v;
    if (table != nullptr) {
        y[d] = v;
        ggml_cuda_lds_barrier();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
    pdl_trigger();
    kring[at] = ku;
    vring[at] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) kin_; (void) vin_; (void) gk; (void) pos_; (void) table_; (void) kring_; (void) vring_;
    (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}

// FP16 KV ring write: round-to-nearest-even fp16 matching attn_part_wmma_gfx11_kernel bit-for-bit, halving KV ring VRAM and read traffic.
__global__ void kv_ring_f16_kernel(const float* kin_, const float* vin_, const float* gk, const int32_t* pos_,
                                   const float* table_, uint16_t* kring_, uint16_t* vring_, int slots, int heads, float eps,
                                   int64_t* tag_, const int32_t* epoch_ptr_) {
    const float* DF2_PDL_RESTRICT kin = kin_;
    const float* DF2_PDL_RESTRICT vin = vin_;
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    uint16_t* DF2_PDL_RESTRICT kring = kring_;
    uint16_t* DF2_PDL_RESTRICT vring = vring_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    pdl_wait();
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_cuda_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    float kval = v;
    if (table != nullptr) {
        y[d] = v;
        ggml_cuda_lds_barrier();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
        kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
    pdl_trigger();
    kring[at] = __half_as_ushort(__float2half(kval));
    vring[at] = __half_as_ushort(__float2half(vval));
    if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
}

__global__ void logit_post_kernel(float* __restrict__ logits, int n, int row_stride, int rows, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (r >= rows || i >= n) return;
    float v = logits[(size_t) r * row_stride + i];
    if (scale != 0.0f) v *= scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[(size_t) r * row_stride + i] = v;
}

// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 threads
__global__ void swiglu_quant_kernel(const float* gate_, const float* up_, int I, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT gate = gate_;
    const float* DF2_PDL_RESTRICT up = up_;
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    pdl_wait();
    const float g = gate[i];
    const float v = g * ggml_cuda_fast_sigmoid_f32(g) * up[i];
    pdl_trigger();
    quant_block(v, blk, b, I, xq_, xd_);
}

// GGUF Q8_0 blocks (34 bytes: fp16 d, 32 int8) of a [n_out][n_in] matrix -> the tiled qs plane (n_out * n_in bytes) and the tiled d plane; one thread per block
__global__ void q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

// ggml Q4_0 blocks (18 bytes: fp16 d, 16 bytes with value i in the low nibble of byte i and value i + 16 in the high nibble) of a [n_out][n_in] matrix -> the
// nibble plane (n_out * n_in / 2 bytes, the layout above) and the tiled d plane; one thread per block
__global__ void q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g = row / 8;
    const int r = (int) (row % 8), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    for (int half = 0; half < 2; ++half) {   // values half * 16 .. +15 of the block
        uint32_t wd[2];
        for (int w = 0; w < 2; ++w) {   // word w holds values w * 8 .. w * 8 + 7 of the half: byte p = (value w*8+p, value w*8+4+p) as (low, high) nibble
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in / 2) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

// Coalesced 16-row WMMA tiling for RDNA3 (bi outer, r16 inner):
// A 16-row x 512-col tile stores all 16 rows contiguously per block bi so Wave32 lanes r16=0..15 coalesce cleanly.
__global__ void q8_tile_wmma_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g16 = row / 16;
    const int r16 = (int) (row % 16), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g16 * 16 * nb) + (int64_t) st * 256 + bi * 16 + r16] = __ushort_as_half(dh);
    int8_t* o = qs + g16 * 16 * n_in + (int64_t) st * 8192 + bi * 512 + r16 * 32;
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

__global__ void q4_tile_wmma_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in / 32;
    const int64_t row = b / nb;
    const int blk = (int) (b % nb);
    const int64_t g16 = row / 16;
    const int r16 = (int) (row % 16), st = blk / 16, bi = blk % 16;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g16 * 16 * nb) + (int64_t) st * 256 + bi * 16 + r16] = __ushort_as_half(dh);
    uint32_t w4[4];
    for (int half = 0; half < 2; ++half) {
        for (int w = 0; w < 2; ++w) {
            uint32_t v = 0;
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            w4[half * 2 + w] = v;
        }
    }
    uint8_t* o = qs + g16 * 16 * (n_in / 2) + (int64_t) st * 4096 + bi * 256 + r16 * 16;
    *reinterpret_cast<uint4*>(o) = make_uint4(w4[0], w4[1], w4[2], w4[3]);
}

// ---- top-k (16 or 32)
constexpr int TK_CHUNK_MAX = 4096;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

template <int TOP_K>
__global__ void topk_part_kernel(const float* logits_, int n, int row_stride, float* cval_, int32_t* cidx_) {
    const float* DF2_PDL_RESTRICT logits = logits_;
    float* DF2_PDL_RESTRICT cval = cval_;
    int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    __shared__ float vals[TK_CHUNK_MAX];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    pdl_wait();
    float my_v = -INFINITY;
    int my_i = 0x7fffffff;
    for (int i = tid; i < cs; i += 256) {
        const float lv = (c0 + i < c1) ? logits[(size_t) row * row_stride + c0 + i] : -INFINITY;
        vals[i] = lv;
        if (better(lv, i, my_v, my_i)) { my_v = lv; my_i = i; }
    }
    ggml_cuda_lds_barrier();
    for (int k = 0; k < TOP_K; ++k) {
        if (k > 0 && win >= 0 && (win & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            for (int i = tid; i < cs; i += 256)
                if (better(vals[i], i, my_v, my_i)) { my_v = vals[i]; my_i = i; }
        }
        float bv = my_v;
        int bi = my_i;
        df2_topk_step<16>(bv, bi);
        df2_topk_step<8>(bv, bi);
        df2_topk_step<4>(bv, bi);
        df2_topk_step<2>(bv, bi);
        df2_topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        ggml_cuda_lds_barrier();
        if (k == TOP_K - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t) row * kDf2TopBlocks + blk) * TOP_K + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = (v != -INFINITY) ? ix : -1;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        ggml_cuda_lds_barrier();
    }
}

template <int TOP_K>
__global__ void topk_merge_kernel(const float* cval_, const int32_t* cidx_, const int32_t* idx_map,
                                  float* val_, int32_t* tok_, int32_t* raw_idx_ = nullptr) {
    const float* DF2_PDL_RESTRICT cval = cval_;
    const int32_t* DF2_PDL_RESTRICT cidx = cidx_;
    float* DF2_PDL_RESTRICT val = val_;
    int32_t* DF2_PDL_RESTRICT tok = tok_;
    constexpr int NC = kDf2TopBlocks * TOP_K;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win_p;
    const int row = blockIdx.x, tid = threadIdx.x;
    pdl_wait();
    float my_v = -INFINITY;
    int my_i = 0x7fffffff, my_p = -1;
    for (int i = tid; i < NC; i += 256) {
        const float lv = cval[(size_t) row * NC + i];
        const int li = cidx[(size_t) row * NC + i];
        sv[i] = lv;
        si[i] = li;
        if (li >= 0 && better(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = i; }
    }
    ggml_cuda_lds_barrier();
    for (int k = 0; k < TOP_K; ++k) {
        if (k > 0 && win_p >= 0 && (win_p & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_p = -1;
            for (int i = tid; i < NC; i += 256)
                if (si[i] >= 0 && better(sv[i], si[i], my_v, my_i)) { my_v = sv[i]; my_i = si[i]; my_p = i; }
        }
        float bv = my_v;
        int bi = my_i, bp = my_p;
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        ggml_cuda_lds_barrier();
        if (k == TOP_K - 1) pdl_trigger();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            win_p = p;
            if (p >= 0) { si[p] = -1; }
            val[row * TOP_K + k] = v;
            if (raw_idx_) raw_idx_[row * TOP_K + k] = p >= 0 ? ix : 0;
            tok[row * TOP_K + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
        }
        ggml_cuda_lds_barrier();
    }
}

// one value of a ggml Q4_0 row of 256 (8 blocks of 18 bytes: fp16 d, then 16 bytes with value i in the low nibble of byte i and value i + 16 in the high one)
__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

// one value of a ggml Q8_0 row of 256 (8 blocks of 34 bytes: fp16 d, then 32 signed int8)
__device__ __forceinline__ float q8row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 34;
    const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const float d = __half2float(__ushort_as_half(dh));
    return (float) ((int8_t) blk[2 + (i & 31)]) * d;
}

// Per-row selector pick: bitwise-identical greedy argmax when !do_sample; exact temperature-scaled softmax
// sampling + top-K distribution export for lossless speculative rejection sampling when do_sample.
template <int TOP_K>
__device__ __forceinline__ int df2_select_step(
    const float* sc, const int32_t* row_tok, int row_idx,
    bool do_sample, float inv_t, uint32_t& rng_state,
    int32_t* out_tok, float* out_prob, int32_t* out_q_tok, float* out_q_prob) {
    int bj = 0;
    float bv = sc[0];
    for (int j = 1; j < TOP_K; ++j)
        if (sc[j] > bv) { bv = sc[j]; bj = j; }
    float z = 0.0f;
    for (int j = 0; j < TOP_K; ++j) z += __expf(sc[j] - bv);
    int sj = bj;
    if (do_sample) {
        float w[TOP_K];
        float z_t = 0.0f;
        if (isfinite(bv)) {
            for (int j = 0; j < TOP_K; ++j) {
                w[j] = __expf((sc[j] - bv) * inv_t);
                z_t += w[j];
            }
        } else {
            for (int j = 0; j < TOP_K; ++j) w[j] = (j == bj) ? 1.0f : 0.0f;
            z_t = 1.0f;
        }
        const float inv_zt = 1.0f / z_t;
        rng_state += 0x9e3779b9u;
        uint32_t r = rng_state;
        r = (r ^ (r >> 16)) * 0x85ebca6bu;
        r = (r ^ (r >> 13)) * 0xc2b2ae35u;
        r = r ^ (r >> 16);
        const float u = (float) (r >> 8) * (1.0f / 16777216.0f);
        bool picked = false;
        float cdf = 0.0f;
        const int base = row_idx * TOP_K;
        for (int j = 0; j < TOP_K; ++j) {
            const float qj = w[j] * inv_zt;
            out_q_tok[base + j]  = row_tok[j];
            out_q_prob[base + j] = qj;
            if (!picked && qj > 0.0f) {
                cdf += qj;
                if (u < cdf) {
                    sj = j;
                    picked = true;
                }
            }
        }
    }
    out_tok[row_idx]  = row_tok[sj];
    out_prob[row_idx] = 1.0f / z;
    return sj;
}

// ---- the selector's walk: one block of 256 threads (fallback when rows <= 1 or no pair scratch)
template <int CB_FMT, int TOP_K>
__global__ void select_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                              const void* pred_cb, const void* succ_cb, int rank, int rows,
                              const int32_t* anchor_tok_, int32_t* out_tok_, float* out_prob_,
                              const int32_t* temp_bits_ = nullptr, const uint32_t* seed_ = nullptr, const int32_t* want_q_ = nullptr,
                              int32_t* out_q_tok_ = nullptr, float* out_q_prob_ = nullptr) {
    constexpr int J_PER_W = TOP_K / 8;
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    __shared__ float vp[256];
    __shared__ float sc[TOP_K];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    bool do_sample = false;
    float inv_t = 1.0f;
    uint32_t rng_state = 0u;
    if (tid == 0) {
        prev = *anchor_tok;
        if (want_q_ != nullptr && *want_q_ != 0 && temp_bits_ != nullptr && out_q_tok_ != nullptr && out_q_prob_ != nullptr) {
            const float temp = __int_as_float(*temp_bits_);
            if (temp > 0.0f) {
                do_sample = true;
                inv_t = 1.0f / fmaxf(temp, 1e-5f);
                rng_state = seed_ ? *seed_ : 0u;
            }
        }
    }
    ggml_lds_barrier();
    for (int i = 0; i < rows; ++i) {
        if constexpr (CB_FMT == DF2_CB_Q4_0) {
            vp[tid] = q4row_at(static_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        } else if constexpr (CB_FMT == DF2_CB_Q8_0) {
            vp[tid] = q8row_at(static_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 34), tid) * hp[(size_t) i * rank + tid];
        } else {
            vp[tid] = bf16f(static_cast<const uint16_t*>(pred_cb)[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        }
        ggml_lds_barrier();
        for (int j = w * J_PER_W; j < w * J_PER_W + J_PER_W; ++j) {
            const int t = tok[i * TOP_K + j];
            float acc = 0.0f;
            if constexpr (CB_FMT == DF2_CB_Q4_0) {
                const uint8_t* row = static_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else if constexpr (CB_FMT == DF2_CB_Q8_0) {
                const uint8_t* row = static_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 34);
                const uint8_t* blk = row + (size_t) (lane >> 2) * 34;
                const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const float d = __half2float(__ushort_as_half(dh));
                const int off = (lane & 3) * 8;
                float bacc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) bacc = fmaf((float) ((int8_t) blk[2 + off + e]), vp[lane * 8 + e], bacc);
                acc = d * bacc;
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(succ_cb) + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * TOP_K + j] + acc;
        }
        ggml_lds_barrier();
        if (i == rows - 1) pdl_trigger();
        if (tid == 0) {
            df2_select_step<TOP_K>(sc, tok + i * TOP_K, i, do_sample, inv_t, rng_state,
                                   out_tok, out_prob, out_q_tok_, out_q_prob_);
            prev = out_tok[i];
        }
        ggml_lds_barrier();
    }
}

// Parallel pair-score precomputation: 1 + (rows - 1) * TOP_K blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of serial codebook gather chains. Bitwise identical to select_kernel.
template <int CB_FMT, int TOP_K>
__global__ void select_pair_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                                   const void* pred_cb, const void* succ_cb, int rank,
                                   const int32_t* anchor_tok_, float* pair_sc_) {
    constexpr int J_PER_W = TOP_K / 8;
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int i = (b == 0) ? 0 : (1 + (b - 1) / TOP_K);
    const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * TOP_K + ((b - 1) % TOP_K)];
    if constexpr (CB_FMT == DF2_CB_Q4_0) {
        vp[tid] = q4row_at(static_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
    } else if constexpr (CB_FMT == DF2_CB_Q8_0) {
        vp[tid] = q8row_at(static_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 34), tid) * hp[(size_t) i * rank + tid];
    } else {
        vp[tid] = bf16f(static_cast<const uint16_t*>(pred_cb)[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
    }
    ggml_lds_barrier();
    float out_s[J_PER_W];
    for (int jj = 0; jj < J_PER_W; ++jj) {
        const int j = w * J_PER_W + jj;
        const int t = tok[i * TOP_K + j];
        float acc = 0.0f;
        if constexpr (CB_FMT == DF2_CB_Q4_0) {
            const uint8_t* row = static_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else if constexpr (CB_FMT == DF2_CB_Q8_0) {
            const uint8_t* row = static_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 34);
            const uint8_t* blk = row + (size_t) (lane >> 2) * 34;
            const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(dh));
            const int off = (lane & 3) * 8;
            float bacc = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) bacc = fmaf((float) ((int8_t) blk[2 + off + e]), vp[lane * 8 + e], bacc);
            acc = d * bacc;
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(succ_cb) + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = df2_wave_sum(acc);
        out_s[jj] = unary[i * TOP_K + j] + acc;
    }
    pdl_trigger();
    if (lane == 0) {
#pragma unroll
        for (int jj = 0; jj < J_PER_W; ++jj) {
            pair_sc[b * TOP_K + w * J_PER_W + jj] = out_s[jj];
        }
    }
}

template <int TOP_K>
__global__ void select_walk_kernel(const float* pair_sc_, const int32_t* tok_, int rows, int32_t* out_tok_, float* out_prob_,
                                   const int32_t* temp_bits_ = nullptr, const uint32_t* seed_ = nullptr, const int32_t* want_q_ = nullptr,
                                   int32_t* out_q_tok_ = nullptr, float* out_q_prob_ = nullptr) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    pdl_wait();
    if (threadIdx.x == 0) {
        bool do_sample = false;
        float inv_t = 1.0f;
        uint32_t rng_state = 0u;
        if (want_q_ != nullptr && *want_q_ != 0 && temp_bits_ != nullptr && out_q_tok_ != nullptr && out_q_prob_ != nullptr) {
            const float temp = __int_as_float(*temp_bits_);
            if (temp > 0.0f) {
                do_sample = true;
                inv_t = 1.0f / fmaxf(temp, 1e-5f);
                rng_state = seed_ ? *seed_ : 0u;
            }
        }
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * TOP_K;
            const int sj = df2_select_step<TOP_K>(sc, tok + i * TOP_K, i, do_sample, inv_t, rng_state,
                                                  out_tok, out_prob, out_q_tok_, out_q_prob_);
            b = 1 + i * TOP_K + sj;
        }
    }
    __syncwarp();
    pdl_trigger();
}

__global__ void tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] / (float) hc;
        wsum += 2.0f / (1.0f + expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) / (float) hc;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool df2_current_dev(int& dev) {
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool df2_dev_is_sm80_plus(int dev) {
    static strata::core::PerDeviceFlag<> sm80_dev;
    return sm80_dev.get(dev, [](int d) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (major < 8) return false;
        cudaFuncAttributes fa{};
        // REVIEW-NV S3: ptxVersion too - a compute_75 PTX JIT-compiled for an sm_80 card reports binaryVersion 80 but holds the (void) stubs
        if (cudaFuncGetAttributes(&fa, attn_part_tc_kernel<false>) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

bool df2_attn_tc_env_ok() {
    static const bool ok = [] {
        if (const char* e = std::getenv("STRATA_DF2_ATTN_TC"); e && e[0] == '0') return false;
        return true;
    }();
    return ok;
}

bool df2_dev_is_sm120(int dev) {
    if (strata::qwen_defaults_026() || !strata::sm120_series()) return false;
    static strata::core::PerDeviceFlag<> sm120_dev;
    return sm120_dev.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr) && strata::nv8211_device(d);   // a #8211 part: opt-in, strata/core/nv8211.hpp
    });
}
#endif

}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

bool df2_bf16_ring_supported() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
    int dev = 0;
    return df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#else
    return false;
#endif
}

bool df2_f16_ring_supported() {
#if defined(__HIP_PLATFORM_AMD__)
    if (const char* e = std::getenv("LLAMA_DFLASH_FP16_RING"); e && e[0] == '0') return false;
    return g_attn_variant == 0 && df2_attn_wmma_enabled();
#else
    return false;
#endif
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal,
                   int max_chunks, int block_rows) {
    if (kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads || max_chunks < 1 || max_chunks > kDf2PartChunks || (block_rows != 8 && block_rows != 16))
        throw std::invalid_argument("df2_attention: invalid head geometry, max_chunks, or block_rows");
    const int q_per_kv = q_heads / kv_heads;
    const int groups_per_kv = (q_per_kv + 3) / 4;
    const int groups = kv_heads * groups_per_kv;
    const int row_tiles = block_rows / 8;
    const dim3 grid(groups * row_tiles, max_chunks);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    if (g_attn_variant == 0 && df2_attn_wmma_enabled()) {
        attn_part_wmma_gfx11_kernel<false, true><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, q_per_kv, groups_per_kv, groups, block_rows, part, tag, epoch, causal);
        check("attn_part_wmma_gfx11");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * row_tiles * 32), dim3(HD), 0, st, part, anchor_pos, window, q_heads, q_per_kv, groups_per_kv, groups, max_chunks, block_rows, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
    } else
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        launch_pdl(attn_part_tc_kernel<false>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, q_per_kv, groups_per_kv, groups, block_rows, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_tc");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * row_tiles * 32), dim3(HD), 0, st, part, anchor_pos, window, q_heads, q_per_kv, groups_per_kv, groups, max_chunks, block_rows, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
    } else
#endif
    {
        attn_part_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, q_per_kv, groups_per_kv, groups, block_rows, part, g_attn_variant, tag, epoch, causal);
        check("attn_part");
    }
    launch_pdl(attn_merge_kernel<false>, dim3(groups * row_tiles * 32), dim3(HD), 0, st, part, anchor_pos, window, q_heads, q_per_kv, groups_per_kv, groups, max_chunks, block_rows, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

void df2_attention_f16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                       int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                       const int64_t* tag, const int32_t* epoch, bool causal, int max_chunks, int block_rows) {
#if defined(__HIP_PLATFORM_AMD__)
    if (kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads || max_chunks < 1 || max_chunks > kDf2PartChunks || (block_rows != 8 && block_rows != 16))
        throw std::invalid_argument("df2_attention_f16: invalid head geometry, max_chunks, or block_rows");
    const int q_per_kv = q_heads / kv_heads;
    const int groups_per_kv = (q_per_kv + 3) / 4;
    const int groups = kv_heads * groups_per_kv;
    const int row_tiles = block_rows / 8;
    const dim3 grid(groups * row_tiles, max_chunks);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx11_kernel<true, true><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, q_per_kv, groups_per_kv, groups, block_rows, part, tag, epoch, causal);
    check("attn_part_wmma_gfx11_f16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * row_tiles * 32), dim3(HD), 0, st, part, anchor_pos, window, q_heads, q_per_kv, groups_per_kv, groups, max_chunks, block_rows, static_cast<int8_t*>(xq), xd);
    check("attn_merge_f16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal; (void) max_chunks; (void) block_rows;
    throw std::runtime_error("df2_attention_f16: unsupported outside HIP");
#endif
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int max_chunks, int block_rows) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (kv_heads < 1 || q_heads < kv_heads || q_heads % kv_heads || max_chunks < 1 || max_chunks > kDf2PartChunks || (block_rows != 8 && block_rows != 16))
        throw std::invalid_argument("df2_attention_bf16: invalid head geometry, max_chunks, or block_rows");
    const int q_per_kv = q_heads / kv_heads;
    const int groups_per_kv = (q_per_kv + 3) / 4;
    const int groups = kv_heads * groups_per_kv;
    const int row_tiles = block_rows / 8;
    const dim3 grid(groups * row_tiles, max_chunks);
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(attn_part_tc_kernel<true>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, q_per_kv, groups_per_kv, groups, block_rows, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_tc_bf16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * row_tiles * 32), dim3(HD), 0, st, part, anchor_pos, window, q_heads, q_per_kv, groups_per_kv, groups, max_chunks, block_rows, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal; (void) max_chunks; (void) block_rows;
    throw std::runtime_error("df2_attention_bf16: unsupported on HIP");
#endif
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int k_conv, int H_pad) {
    if (H > 8 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    const int hp = (H_pad > H) ? H_pad : H;
    if (k_conv == 2) {
        if (H <= 3 * 1024) {
            launch_pdl((conv_rms_quant_kernel<2, 3>), dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, hp, group, eps, static_cast<int8_t*>(xq), xd);
        } else {
            launch_pdl((conv_rms_quant_kernel<2, 8>), dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, hp, group, eps, static_cast<int8_t*>(xq), xd);
        }
    } else if (k_conv == 4) {
        if (H <= 3 * 1024) {
            launch_pdl((conv_rms_quant_kernel<4, 3>), dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, hp, group, eps, static_cast<int8_t*>(xq), xd);
        } else {
            launch_pdl((conv_rms_quant_kernel<4, 8>), dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, hp, group, eps, static_cast<int8_t*>(xq), xd);
        }
    } else {
        throw std::invalid_argument("df2_conv_rms_quant: unsupported k_conv");
    }
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    launch_pdl(norm_rope_qk_kernel, dim3(rows, q_heads + k_heads), dim3(HD), 0, (cudaStream_t) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    launch_pdl(kv_ring_bf16_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_bf16");
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring;
    (void) slots; (void) rows; (void) heads; (void) eps; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_kv_ring_bf16: unsupported on HIP");
#endif
}

void df2_kv_ring_f16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                     int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_f16_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_f16");
}

void df2_logit_post(float* logits, int n, int row_stride, int rows, float scale, float softcap, void* stream) {
    if ((scale == 0.0f || scale == 1.0f) && softcap <= 0.0f) return;
    logit_post_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, row_stride, rows, scale, softcap);
    check("logit_post");
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    launch_pdl(rope_table_inv_kernel, dim3(rows), dim3(64), 0, (cudaStream_t) stream, pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static int df2_q4_auto(int rows) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;   // per card (#4431): RDNA3 (gfx1100..gfx1151) + RDNA4 (gfx12) Wave32 tuning
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool rdna34 = rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
    if (rdna34) return rows <= 640 ? 31 : 26;
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
        // <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r).
        return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
    }
#endif
    (void) rows;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows)
#endif

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r (v24/v26) across all
// shapes (0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> gfx11_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool g11 = gfx11_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName));
    });
    if (g11) return 20;   // W=4, R=1, U=8: RDNA3 (gfx11) winner across all shapes (Carnelian rx7900xtx), bitwise identical
#elif !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev) && df2_dev_is_sm120(dev)) {
        // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
        // <=3072: v24 (1w x 1r u2, 0 spill), >3072: v26 (1w x 1r u8, 0 spill; eliminates 12288-row cliff).
        return rows <= 3072 ? 24 : 26;
    }
#endif
    return rows <= 1024  ? 20
         : rows <= 3072  ? 13
         : rows >= 15000 ? 10
                         : (rows % 32 == 0 ? 1 : 2);
}
void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc, bool pre_zeroed) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIPCC__)
    if (ncols > 16) {
        const int step_c = (g_gemm_variant == 0) ? 16 : 8;
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += step_c) {
            const int nc = (ncols - c0 < step_c) ? (ncols - c0) : step_c;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc, pre_zeroed);
        }
        return;
    }
    if (g_gemm_variant == 0 && (rows & 15) == 0 && df2_wmma_gemm_enabled()) {
        static const int splitk_target = [] {
            const char* e = std::getenv("LLAMA_DFLASH_SPLITK_TARGET");
            return e ? std::atoi(e) : 1024;
        }();
        static const bool use_32r = [] {
            const char* e = std::getenv("LLAMA_DFLASH_WMMA_32R");
            return !(e && e[0] == '0');
        }();
        const int steps = n_in / 512;
        const int m16   = rows / 16;
        if (use_32r && rows >= 8192 && (rows & 31) == 0) {
            if (mats[0].q4) {
                launch_pdl(gemm_wmma_gfx11_32r_kernel<true>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_wmma_32r");
            } else {
                launch_pdl(gemm_wmma_gfx11_32r_kernel<false>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_wmma_32r");
            }
            return;
        }
        int sk = 1;
        if (splitk_target > 0 && m16 < splitk_target && steps >= 2) {
            sk = (splitk_target + m16 - 1) / m16;
            if (sk > steps) sk = steps;
            if (sk > 8) sk = 8;
        }
        if (sk > 1) {
            if (!pre_zeroed) {
                const int tot_y = rows * ncols;
                df2_zero_segs_kernel<<<(unsigned) ((tot_y + 255) / 256), 256, 0, st>>>(segs, rows, ncols);
                check("df2_zero_segs");
            }
            if (mats[0].q4) {
                launch_pdl(gemm_wmma_gfx11_kernel<true, true>, dim3(m16, sk), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_wmma_sk");
            } else {
                launch_pdl(gemm_wmma_gfx11_kernel<false, true>, dim3(m16, sk), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_wmma_sk");
            }
            return;
        }
        if (mats[0].q4) {
            launch_pdl(gemm_wmma_gfx11_kernel<true, false>, dim3(m16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
            check("gemm4_wmma_gfx11");
        } else {
            launch_pdl(gemm_wmma_gfx11_kernel<false, false>, dim3(m16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
            check("gemm8_wmma_gfx11");
        }
        return;
    }
    if (ncols > 8) {
        if (g_gemm_variant == 0) {
            if (mats[0].q4) {
                launch_pdl(gemm4_rows_kernel<4, 1, 2, 16>, dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_c16");
            } else {
                static const bool df2_nt16 = [] {
                    const char* e = std::getenv("LLAMA_DFLASH_NT");
                    if (!e) e = std::getenv("STRATA_DF2_NT");
                    return e && e[0] == '1';
                }();
                if (df2_nt16) launch_pdl(gemm_rows_kernel<4, 1, 4, true, 16>,  dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                else          launch_pdl(gemm_rows_kernel<4, 1, 4, false, 16>, dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_c16");
            }
            return;
        }
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc, pre_zeroed);
        }
        return;
    }
#else
    if (ncols > 8) {
#if !defined(STRATA_USE_HIP)
        int dev = 0;
        if (g_gemm_variant == 0 && (rows & 15) == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 63) / 64));
            if (mats[0].q4) {
                gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_batch_tc");
            } else {
                gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_batch_tc");
            }
            return;
        }
#endif
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc, pre_zeroed);
        }
        return;
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    static const bool tc_gemm_env = [] {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (g_gemm_variant == 0 && (rows & 15) == 0 && (prefer_tc || (tc_gemm_env && ncols >= 2 && rows >= 1024))) {
        int dev = 0;
        if (df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
            if (mats[0].q4) {
                launch_pdl(gemm_tc_kernel<true>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm4_tc");
            } else {
                launch_pdl(gemm_tc_kernel<false>, dim3(rows / 16), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                check("gemm8_tc");
            }
            return;
        }
    }
#else
    (void) prefer_tc;
#endif
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        GGML_DEV_ENV_INT(tune4, "STRATA_DF2_GEMM4", 0);   // 0: the table; 1: 8 rows a warp as before; 10 and up: that variant for every matrix (bench / A/B)
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
#define DF2_ROWS4_CASE(V, W, R, U) case V: launch_pdl(gemm4_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
        switch (v4) {
            DF2_ROWS4_CASE(10, 4, 4, 2)
            DF2_ROWS4_CASE(11, 4, 2, 2)
            DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2)
            DF2_ROWS4_CASE(14, 8, 1, 2)
            DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4)
            DF2_ROWS4_CASE(17, 2, 2, 2)
            DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4)
            DF2_ROWS4_CASE(20, 4, 1, 8)
            DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4)
            DF2_ROWS4_CASE(23, 2, 1, 4)
            DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2)
            DF2_ROWS4_CASE(26, 2, 2, 1)
            DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2)
            DF2_ROWS4_CASE(29, 1, 2, 4)
            DF2_ROWS4_CASE(30, 2, 2, 4)
            DF2_ROWS4_CASE(31, 1, 1, 1)
            DF2_ROWS4_CASE(32, 1, 1, 4)
            DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2)
            DF2_ROWS4_CASE(35, 4, 1, 2)
            DF2_ROWS4_CASE(36, 4, 2, 1)
            DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1)
            DF2_ROWS4_CASE(39, 4, 1, 1)
            DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1)
            DF2_ROWS4_CASE(42, 2, 4, 1)
            DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1)
            DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
            default: if (rows % 32 == 0) launch_pdl(gemm4_kernel<4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                     else launch_pdl(gemm4_kernel<2>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols);
                     break;
        }
        check("gemm4");
        return;
    }
    GGML_DEV_ENV_INT(tune, "STRATA_DF2_GEMM", 1);   // 1 (default): auto table by matrix size, bitwise the same results; 0: legacy 8 rows a warp (gemm8_kernel); 2..26: force that variant for every matrix
    const int variant = g_gemm_variant != 0       ? g_gemm_variant
                        : tune == 0               ? (rows % 32 == 0 ? 1 : 2)
                        : tune >= 2 && tune <= 26 ? tune
                                                  : df2_q8_auto(rows);
#if defined(__HIPCC__)
    static const bool df2_nt8 = [] {
        const char* e = std::getenv("LLAMA_DFLASH_NT");
        if (!e) e = std::getenv("STRATA_DF2_NT");
        return e && e[0] == '1';
    }();
    if (variant == 20) {
        if (ncols <= 4) {
            if (df2_nt8) launch_pdl(gemm_rows_kernel<4, 1, 8, true, 4>,  dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
            else         launch_pdl(gemm_rows_kernel<4, 1, 8, false, 4>, dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
        } else {
            if (df2_nt8) launch_pdl(gemm_rows_kernel<4, 1, 8, true, 8>,  dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
            else         launch_pdl(gemm_rows_kernel<4, 1, 8, false, 8>, dim3(rows / 4), dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
        }
        check("gemm8_v20");
        return;
    }
#endif
#define DF2_ROWS_CASE(V, W, R, U) case V: launch_pdl(gemm_rows_kernel<W, R, U>, dim3((rows / 8) * (8 / R) / W), dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        DF2_ROWS_CASE(10, 4, 4, 2)
        DF2_ROWS_CASE(11, 4, 2, 2)
        DF2_ROWS_CASE(12, 4, 1, 2)
        DF2_ROWS_CASE(13, 8, 2, 2)
        DF2_ROWS_CASE(14, 8, 1, 2)
        DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4)
        DF2_ROWS_CASE(17, 2, 2, 2)
        DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4)
        DF2_ROWS_CASE(20, 4, 1, 8)
        DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4)
        DF2_ROWS_CASE(23, 2, 1, 4)
        DF2_ROWS_CASE(24, 1, 1, 2)
        DF2_ROWS_CASE(25, 1, 1, 4)
        DF2_ROWS_CASE(26, 1, 1, 8)
        case 3: launch_pdl(gemm8_kernel<2, false>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 4: launch_pdl(gemm8_kernel<1, true, 2>, dim3(rows / 8), dim3(32), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 5: launch_pdl(gemm8_kernel<2, true, 1>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 6: launch_pdl(gemm8_kernel<2, true, 4>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 7: launch_pdl(gemm8_kernel<4, true, 4>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 8: launch_pdl(gemm8_kernel<8, true, 2>, dim3(rows / 64), dim3(256), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 9: launch_pdl(gemm8_kernel<4, false>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 2: launch_pdl(gemm8_kernel<2, true>, dim3(rows / 16), dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: launch_pdl(gemm8_kernel<4, true>, dim3(rows / 32), dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
    }
    check("gemm8");
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (g_gemm_variant == 0 && df2_wmma_gemm_enabled() && (count % (16ll * (n_in / 32))) == 0) {
        q4_tile_wmma_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                                  static_cast<__half*>(dpl), n_in, count);
        check("q4_tile_wmma");
        return;
    }
#endif
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream, int K_pad) {
    const int kp = (K_pad > K) ? K_pad : K;
    launch_pdl(quant_rows_kernel, dim3((kp / 32 + 7) / 8, ncols), dim3(256), 0, (cudaStream_t) stream, x, K, kp, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream, int N_pad) {
    const int np = (N_pad > N) ? N_pad : N;
    launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, h, gamma, xn, N, np, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int k_conv, int H_pad) {
    const int hp = (H_pad > H) ? H_pad : H;
    if (k_conv == 2) {
        launch_pdl(conv_quant_kernel<2>, dim3((hp / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, hp, group, static_cast<int8_t*>(xq), xd);
    } else if (k_conv == 4) {
        launch_pdl(conv_quant_kernel<4>, dim3((hp / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, hp, group, static_cast<int8_t*>(xq), xd);
    } else {
        throw std::invalid_argument("df2_conv_quant: unsupported k_conv");
    }
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    launch_pdl(swiglu_quant_kernel, dim3((I / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    if (g_gemm_variant == 0 && df2_wmma_gemm_enabled() && (count % (16ll * (n_in / 32))) == 0) {
        q8_tile_wmma_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                                  static_cast<__half*>(dpl), n_in, count);
        check("q8_tile_wmma");
        return;
    }
#endif
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

void df2_topk_strided(const float* logits, int n, int row_stride, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream, int top_k) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * top_k);
    if (top_k == 16) {
        launch_pdl(topk_part_kernel<16>, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, row_stride, cval, cidx);
        check("topk_part");
        launch_pdl(topk_merge_kernel<16>, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok, (int32_t*) nullptr);
        check("topk_merge");
    } else if (top_k == 32) {
        launch_pdl(topk_part_kernel<32>, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, row_stride, cval, cidx);
        check("topk_part");
        launch_pdl(topk_merge_kernel<32>, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok, (int32_t*) nullptr);
        check("topk_merge");
    } else {
        throw std::invalid_argument("df2_topk: top_k must be 16 or 32");
    }
}

void df2_topk_strided_idx(const float* logits, int n, int row_stride, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, int32_t* raw_idx, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel<16>, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, row_stride, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel<16>, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok, raw_idx);
    check("topk_merge");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    df2_topk_strided(logits, n, n, idx_map, rows, scratch, val, tok, stream, kDf2TopK);
}

void df2_select_fmt(const float* hp, const float* unary, const int32_t* tok, const void* pred_cb, const void* succ_cb, int rank, int rows,
                    const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, Df2CbFmt cb_fmt, float* pair_scratch, int top_k,
                    const int32_t* temp_bits, const uint32_t* seed, const int32_t* want_q, int32_t* out_q_tok, float* out_q_prob) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    if (top_k != 16 && top_k != 32) throw std::invalid_argument("df2_select: top_k must be 16 or 32");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * top_k;
        if (top_k == 32) {
            switch (cb_fmt) {
                case DF2_CB_Q4_0: launch_pdl(select_pair_kernel<DF2_CB_Q4_0, 32>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
                case DF2_CB_Q8_0: launch_pdl(select_pair_kernel<DF2_CB_Q8_0, 32>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
                default:          launch_pdl(select_pair_kernel<DF2_CB_BF16, 32>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
            }
            check("select_pair");
            launch_pdl(select_walk_kernel<32>, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob);
            check("select_walk");
        } else {
            switch (cb_fmt) {
                case DF2_CB_Q4_0: launch_pdl(select_pair_kernel<DF2_CB_Q4_0, 16>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
                case DF2_CB_Q8_0: launch_pdl(select_pair_kernel<DF2_CB_Q8_0, 16>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
                default:          launch_pdl(select_pair_kernel<DF2_CB_BF16, 16>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch); break;
            }
            check("select_pair");
            launch_pdl(select_walk_kernel<16>, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob);
            check("select_walk");
        }
        return;
    }
    if (top_k == 32) {
        switch (cb_fmt) {
            case DF2_CB_Q4_0: launch_pdl(select_kernel<DF2_CB_Q4_0, 32>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
            case DF2_CB_Q8_0: launch_pdl(select_kernel<DF2_CB_Q8_0, 32>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
            default:          launch_pdl(select_kernel<DF2_CB_BF16, 32>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
        }
    } else {
        switch (cb_fmt) {
            case DF2_CB_Q4_0: launch_pdl(select_kernel<DF2_CB_Q4_0, 16>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
            case DF2_CB_Q8_0: launch_pdl(select_kernel<DF2_CB_Q8_0, 16>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
            default:          launch_pdl(select_kernel<DF2_CB_BF16, 16>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, temp_bits, seed, want_q, out_q_tok, out_q_prob); break;
        }
    }
    check("select");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    df2_select_fmt(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4 ? DF2_CB_Q4_0 : DF2_CB_BF16, nullptr);
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    df2_select_fmt(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4 ? DF2_CB_Q4_0 : DF2_CB_BF16, pair_scratch);
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}


// The drafter's GEMMs with the elementwise step that follows them, in one launch: after Strata-rdna3's q4dfuse (nicejunjie,
// 25c78ed, MIT), on this tree's GEMM rows (Q4_0 or Q8_0, one row a warp: gemm4_rows_kernel / gemm_rows_kernel with R = 1,
// bitwise the R and unroll variants the table picks) and its epilogue kernels (conv_quant_kernel, norm_rope_qk_kernel,
// kv_ring_kernel: the same code on the same values). The epilogue of a unit (a quant block, a head) needs rows of other
// blocks: each block counts itself on the unit's counter after its stores, the block that completes the unit runs its
// epilogue (no block waits for another) and zeroes the counter for the next launch. The GEMM's input xq_in and the
// epilogue's quantized output must not overlap (other blocks still read xq_in).
namespace {

// row `row` (in the 8-row tile group at row & ~7) of segment sg, its 8 column sums: stored to sg.y (columns < ncols) and,
// when vout != null, to vout[c] (lane 0)
template <bool Q4>
__device__ __forceinline__ void df2_fuse_row(const Df2Seg& sg, int row, int lane, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in,
                                             int ncols, float* vout) {
    const int row0 = row & ~7, sub = row & 7;
    const int nb = n_in / 32, steps = nb / 16;
    const __half* __restrict__ wd = sg.d + (size_t) row0 * nb + (lane >> 1) + sub * 16;
    const int4* __restrict__ xv = reinterpret_cast<const int4*>(xq) + lane;
    float acc[1][8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[0][c] = 0.0f;
    for (int st = 0; st < steps; ++st) {
        int4 w;
        if constexpr (Q4) {
            const uint2 raw = (reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in / 2)) + lane + sub * 32)[(size_t) st * 256];
            w = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu), (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
        } else {
            w = (reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * 32)[(size_t) st * 256];
        }
        const float dw = __half2float(wd[(size_t) st * 128]);
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) xs[c] = xd[(size_t) c * nb + st * 16 + (lane >> 1)];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int4 x = xv[(size_t) c * (n_in / 16) + st * 32];
            int isum = STRATA_DP4A(w.x, x.x, 0);
            isum = STRATA_DP4A(w.y, x.y, isum);
            isum = STRATA_DP4A(w.z, x.z, isum);
            isum = STRATA_DP4A(w.w, x.w, isum);
            if constexpr (Q4) {
                int xsum = STRATA_DP4A(0x01010101, x.x, 0);
                xsum = STRATA_DP4A(0x01010101, x.y, xsum);
                xsum = STRATA_DP4A(0x01010101, x.z, xsum);
                xsum = STRATA_DP4A(0x01010101, x.w, xsum);
                acc[0][c] = fmaf(dw * xs[c], (float) (isum - 8 * xsum), acc[0][c]);
            } else {
                acc[0][c] = fmaf(dw * xs[c], (float) isum, acc[0][c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        float vr[1] = { acc[0][c] };
        const float sum = s26ts::tsum<1>(vr, lane);   // every lane holds it
        if (lane == 0 && c < ncols) sg.y[(size_t) c * sg.n_out + row] = sum;
        if (vout != nullptr && lane == 0) vout[c] = sum;
    }
}

// the block's arrival on the unit counter cnt: true in every thread of the block that completed the unit (count reached
// `need`), which also resets it for the next launch (stream-ordered after this one)
__device__ __forceinline__ bool df2_fuse_last(uint32_t* cnt, uint32_t need) {
    __shared__ uint32_t s_last;
    __threadfence();   // this block's stores before the count
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t done = atomicAdd(cnt, 1u) + 1u;
        s_last = done == need ? 1u : 0u;
        if (done == need) *cnt = 0u;
    }
    __syncthreads();
    const bool last = s_last != 0u;
    if (last) __threadfence();   // acquire: the other blocks' stores
    return last;
}

// norm_rope_qk_kernel / kv_ring_kernel's (row r, head h) with the block's 128 threads (d = threadIdx.x): the same code
__device__ __forceinline__ float df2_fuse_norm_rope(const float* __restrict__ in, float gval, const float* __restrict__ table, int r, float eps,
                                                    float* red, float* y) {
    const int d = threadIdx.x;
    const float x = in[d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    ggml_cuda_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    ggml_cuda_lds_barrier();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const float out = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    ggml_cuda_lds_barrier();   // red and y are reused by the next row
    return out;
}

// akp / mkp (rows [2 taps][groups] of the prepare convolution, then [2][groups] of the finish one) + conv_quant_kernel
// (group 16: a quant block of 32 channels is groups 2j, 2j + 1). Blocks [0, H / 32): the 4 prepare rows of quant block j,
// then the convolution of its 32 channels for the 8 rows; the others: 4 finish rows each (read later by conv_rms_quant)
template <bool Q4>
__global__ void __launch_bounds__(128) df2_gemm_conv_quant_kernel(Df2Seg sg, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in,
                                                                  const float* __restrict__ x, const float* __restrict__ base, int H, int group,
                                                                  int8_t* __restrict__ xq, float* __restrict__ xd) {
    __shared__ float sdyn[4][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int groups = H / group, nq = H / 32, j = blockIdx.x;
    const int row = j < nq ? (warp >> 1) * groups + 2 * j + (warp & 1) : 2 * groups + (j - nq) * 4 + warp;
    df2_fuse_row<Q4>(sg, row, lane, xq_in, xd_in, n_in, 8, j < nq ? sdyn[warp] : nullptr);
    if (j >= nq) return;
    ggml_cuda_lds_barrier();
    const int c = j * 32 + lane, gs = lane >> 4;   // the channel's group, 2j + gs
#pragma unroll
    for (int bb = 0; bb < 2; ++bb) {
        const int b = warp + bb * 4;
        const float b0 = base[c];
        const float b1 = (b > 0) ? base[H + c] : 0.0f;
        float acc = (b0 + sdyn[gs][b]) * x[(size_t) b * H + c];
        if (b > 0) {
            const float k1 = b1 + sdyn[2 + gs][b];
            acc = fmaf(k1, x[(size_t) (b - 1) * H + c], acc);
        }
        quant_block(acc, j, b, H, xq, xd);
    }
}

// q / k / v + norm_rope_qk_kernel: unit = a q or k head (HD / 4 blocks of 4 rows); the v rows have no epilogue
template <bool Q4>
__global__ void __launch_bounds__(128) df2_gemm_qkv_norm_rope_kernel(Df2Segs segs, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in,
                                                                     const float* __restrict__ gq, const float* __restrict__ gk, const float* __restrict__ table,
                                                                     float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps,
                                                                     uint32_t* __restrict__ cnt) {
    __shared__ float red[4];
    __shared__ float y[HD];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_b = blockIdx.x * 4;
    const int si = row_b >= segs.s[2].row0 ? 2 : row_b >= segs.s[1].row0 ? 1 : 0;
    const Df2Seg sg = si == 2 ? segs.s[2] : si == 1 ? segs.s[1] : segs.s[0];
    df2_fuse_row<Q4>(sg, row_b - sg.row0 + warp, lane, xq_in, xd_in, n_in, 8, nullptr);
    if (si == 2) return;
    const int h = (row_b - sg.row0) / HD, hh = si == 0 ? h : q_heads + h;
    if (!df2_fuse_last(cnt + hh, (uint32_t) (HD / 4))) return;
    const bool isq = si == 0;
    const int heads = isq ? q_heads : k_heads;
    const float gval = (isq ? gq : gk)[threadIdx.x];
    float* out = isq ? qo : ko;
    for (int r = 0; r < 8; ++r) {
        const size_t at = ((size_t) r * heads + h) * HD;
        const float v = df2_fuse_norm_rope(sg.y + at, gval, table, r, eps, red, y);
        out[at + threadIdx.x] = v;
    }
}

// the context's k / v + kv_ring_kernel: unit = a K/V head (its HD / 4 k blocks and HD / 4 v blocks); rows r < ncols
template <bool Q4>
__global__ void __launch_bounds__(128) df2_gemm_kv_ring_kernel(Df2Segs segs, const int8_t* __restrict__ xq_in, const float* __restrict__ xd_in, int n_in, int ncols,
                                                               const float* __restrict__ gk, const int32_t* __restrict__ pos, const float* __restrict__ table,
                                                               float* __restrict__ kring, float* __restrict__ vring, int slots, int heads, float eps,
                                                               int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, uint32_t* __restrict__ cnt) {
    __shared__ float red[4];
    __shared__ float y[HD];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, d = threadIdx.x;
    const int row_b = blockIdx.x * 4;
    const int si = row_b >= segs.s[1].row0 ? 1 : 0;
    const Df2Seg sg = si == 1 ? segs.s[1] : segs.s[0];
    df2_fuse_row<Q4>(sg, row_b - sg.row0 + warp, lane, xq_in, xd_in, n_in, ncols, nullptr);
    const int h = (row_b - sg.row0) / HD;
    if (!df2_fuse_last(cnt + h, (uint32_t) (2 * HD / 4))) return;
    const float* kin = segs.s[0].y;
    const float* vin = segs.s[1].y;
    const float gval = gk[d];
    for (int r = 0; r < ncols; ++r) {
        const size_t src = ((size_t) r * heads + h) * HD;
        const float kv = df2_fuse_norm_rope(kin + src, gval, table, r, eps, red, y);
        const int slot = (int) (pos[r] % slots);
        const size_t at = ((size_t) h * slots + slot) * HD + d;
        kring[at] = kv;
        vring[at] = vin[src + d];
        if (tag != nullptr && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
    }
}

Df2Seg df2_fuse_seg(const Df2Mat& m, int n_in, int row0) {
    const int8_t* q = static_cast<const int8_t*>(m.w);
    return Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) m.n_out * n_in / (m.q4 ? 2 : 1)), m.y, m.n_out, row0};
}

}  // namespace

bool df2_fused_supported(int n_in, int H, int group) {
    return n_in % 512 == 0 && group == 16 && H % 32 == 0;
}

void df2_gemm_conv_quant(const Df2Mat& m, const void* xq_in, const float* xd_in, int n_in, const float* x, const float* base, int H, int group, void* xq,
                         float* xd, void* stream) {
    if (group != 16 || m.n_out != 4 * (H / group) || H % 32 != 0 || n_in % 512 != 0) throw std::invalid_argument("df2_gemm_conv_quant: shape");
    const int nq = H / 32, nfin = 2 * (H / group) / 4;
    const auto k = m.q4 ? df2_gemm_conv_quant_kernel<true> : df2_gemm_conv_quant_kernel<false>;
    k<<<nq + nfin, 128, 0, (cudaStream_t) stream>>>(df2_fuse_seg(m, n_in, 0), static_cast<const int8_t*>(xq_in), xd_in, n_in, x, base, H, group,
                                                    static_cast<int8_t*>(xq), xd);
    check("gemm_conv_quant");
}

void df2_gemm_qkv_norm_rope(const Df2Mat& q, const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, const float* gq, const float* gk,
                            const float* table, float* qo, float* ko, float eps, uint32_t* cnt, void* stream) {
    const int q_heads = q.n_out / HD, k_heads = k.n_out / HD;
    if (q.n_out % HD != 0 || k.n_out % HD != 0 || v.n_out != k.n_out || n_in % 512 != 0 || q.q4 != k.q4 || q.q4 != v.q4) {
        throw std::invalid_argument("df2_gemm_qkv_norm_rope: shape");
    }
    Df2Segs segs;
    segs.n = 3;
    segs.s[0] = df2_fuse_seg(q, n_in, 0);
    segs.s[1] = df2_fuse_seg(k, n_in, q.n_out);
    segs.s[2] = df2_fuse_seg(v, n_in, q.n_out + k.n_out);
    const int rows = q.n_out + k.n_out + v.n_out;
    const auto kern = q.q4 ? df2_gemm_qkv_norm_rope_kernel<true> : df2_gemm_qkv_norm_rope_kernel<false>;
    kern<<<rows / 4, 128, 0, (cudaStream_t) stream>>>(segs, static_cast<const int8_t*>(xq_in), xd_in, n_in, gq, gk, table, qo, ko, q_heads, k_heads, eps, cnt);
    check("gemm_qkv_norm_rope");
}

void df2_gemm_kv_ring(const Df2Mat& k, const Df2Mat& v, const void* xq_in, const float* xd_in, int n_in, int ncols, const float* gk, const int32_t* pos,
                      const float* table, float* kring, float* vring, int slots, float eps, int64_t* tag, const int32_t* epoch, uint32_t* cnt, void* stream) {
    const int heads = k.n_out / HD;
    if (k.n_out % HD != 0 || v.n_out != k.n_out || n_in % 512 != 0 || ncols < 1 || ncols > 8 || k.q4 != v.q4) throw std::invalid_argument("df2_gemm_kv_ring: shape");
    Df2Segs segs;
    segs.n = 2;
    segs.s[0] = df2_fuse_seg(k, n_in, 0);
    segs.s[1] = df2_fuse_seg(v, n_in, k.n_out);
    const auto kern = k.q4 ? df2_gemm_kv_ring_kernel<true> : df2_gemm_kv_ring_kernel<false>;
    kern<<<2 * k.n_out / 4, 128, 0, (cudaStream_t) stream>>>(segs, static_cast<const int8_t*>(xq_in), xd_in, n_in, ncols, gk, pos, table, kring, vring, slots, heads,
                                                             eps, tag, epoch, cnt);
    check("gemm_kv_ring");
}

// ============================================================================
// DSpine code bridge & serial 7-step lattice refinement kernels (HIP/CUDA)
// ============================================================================

namespace {

__global__ void add_rms_quant_kernel(const float* __restrict__ x, float* __restrict__ h,
                                     const float* __restrict__ gamma, int N, float eps,
                                     int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    const size_t base = (size_t) col * N;
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[base + i] + x[base + i];
        h[base + i] = v;
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[base + i] * scale * gamma[i];
        quant_block(v, blk, col, N, xq, xd);
    }
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void dspine_rms_norm_kernel(const float* __restrict__ h, float* __restrict__ h_norm,
                                       float* __restrict__ rms_out, float* __restrict__ raw_out,
                                       int N, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    const size_t base = (size_t) b * N;
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = h[base + i];
        if (raw_out && b > 0) raw_out[(size_t) (b - 1) * N + i] = v;
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float ms = tot / (float) N;
    if (tid == 0) rms_out[b] = sqrtf(ms); // matches dspine.cpp:105 (no eps)
    const float inv = rsqrtf(ms + eps);
    for (int i = tid; i < N; i += 256) {
        h_norm[base + i] = h[base + i] * inv;
    }
}

__device__ __forceinline__ float dspine_load_w(const void* W, bool w_bf16, size_t idx) {
    return w_bf16 ? bf16f(static_cast<const uint16_t*>(W)[idx]) : static_cast<const float*>(W)[idx];
}

__device__ __forceinline__ void dspine_unpack_bf16_u4(uint4 v, float (&out)[8]) {
    out[0] = bf16f((uint16_t) (v.x & 0xffffu));
    out[1] = bf16f((uint16_t) (v.x >> 16));
    out[2] = bf16f((uint16_t) (v.y & 0xffffu));
    out[3] = bf16f((uint16_t) (v.y >> 16));
    out[4] = bf16f((uint16_t) (v.z & 0xffffu));
    out[5] = bf16f((uint16_t) (v.z >> 16));
    out[6] = bf16f((uint16_t) (v.w & 0xffffu));
    out[7] = bf16f((uint16_t) (v.w >> 16));
}

template <bool W_BF16, int B_STATIC>
__global__ void dspine_mat_mul_kernel(const void* __restrict__ W, const float* __restrict__ X,
                                      float* __restrict__ Y, int M, int K, int B_dyn) {
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= M) return;
    const int B = (B_STATIC > 0) ? B_STATIC : B_dyn;
    const size_t wbase = (size_t) m * K;
    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float wv = dspine_load_w(W, W_BF16, wbase + k);
        if constexpr (B_STATIC > 0) {
#pragma unroll
            for (int b = 0; b < B_STATIC; ++b) acc[b] = fmaf(wv, X[(size_t) b * K + k], acc[b]);
        } else {
            for (int b = 0; b < B; ++b) acc[b] = fmaf(wv, X[(size_t) b * K + k], acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < (B_STATIC > 0 ? B_STATIC : 8); ++b) {
        if (B_STATIC > 0 || b < B) {
            const float s = df2_wave_sum(acc[b]);
            if (lane == 0) Y[(size_t) b * M + m] = s;
        }
    }
}

// Vectorized BF16 x FP32 matmul (uint4 = 8xBF16 weights, two float4 = 8xFP32 inputs per lane).
// Caller guarantees K % 8 == 0 and 16-byte alignment for W and X.
template <int B_STATIC>
__global__ void dspine_mat_mul_bf16_vec8_kernel(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                float* __restrict__ Y, int M, int K, int B_dyn) {
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= M) return;
    const int B = (B_STATIC > 0) ? B_STATIC : B_dyn;
    const int K8 = K >> 3;
    const uint4* wv4 = reinterpret_cast<const uint4*>(W + (size_t) m * K);
    const float4* xf4 = reinterpret_cast<const float4*>(X);
    const int X4_stride = K >> 2;
    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        float w[8];
        dspine_unpack_bf16_u4(wv4[k8], w);
        const int xoff = k8 << 1;
        if constexpr (B_STATIC > 0) {
#pragma unroll
            for (int b = 0; b < B_STATIC; ++b) {
                const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
                const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
                float a = acc[b];
                a = fmaf(w[0], x0.x, a); a = fmaf(w[1], x0.y, a);
                a = fmaf(w[2], x0.z, a); a = fmaf(w[3], x0.w, a);
                a = fmaf(w[4], x1.x, a); a = fmaf(w[5], x1.y, a);
                a = fmaf(w[6], x1.z, a); a = fmaf(w[7], x1.w, a);
                acc[b] = a;
            }
        } else {
            for (int b = 0; b < B; ++b) {
                const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
                const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
                float a = acc[b];
                a = fmaf(w[0], x0.x, a); a = fmaf(w[1], x0.y, a);
                a = fmaf(w[2], x0.z, a); a = fmaf(w[3], x0.w, a);
                a = fmaf(w[4], x1.x, a); a = fmaf(w[5], x1.y, a);
                a = fmaf(w[6], x1.z, a); a = fmaf(w[7], x1.w, a);
                acc[b] = a;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < (B_STATIC > 0 ? B_STATIC : 8); ++b) {
        if (B_STATIC > 0 || b < B) {
            const float s = df2_wave_sum(acc[b]);
            if (lane == 0) Y[(size_t) b * M + m] = s;
        }
    }
}

// Fused DSpine bridge write + scaled residual add: h_dst[b,m] += dot(W[m], msg[b]) * rms_dst[b]
// Caller guarantees K % 8 == 0 and 16-byte alignment for W and msg.
template <int ROWS_STATIC>
__global__ void dspine_write_add_b_bf16_vec8_kernel(const uint16_t* __restrict__ W, const float* __restrict__ msg,
                                                    float* __restrict__ h_dst, const float* __restrict__ rms_dst,
                                                    int M, int K, int rows_dyn) {
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= M) return;
    const int rows = (ROWS_STATIC > 0) ? ROWS_STATIC : rows_dyn;
    const int K8 = K >> 3;
    const uint4* wv4 = reinterpret_cast<const uint4*>(W + (size_t) m * K);
    const float4* xf4 = reinterpret_cast<const float4*>(msg);
    const int X4_stride = K >> 2;
    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        float w[8];
        dspine_unpack_bf16_u4(wv4[k8], w);
        const int xoff = k8 << 1;
        if constexpr (ROWS_STATIC > 0) {
#pragma unroll
            for (int b = 0; b < ROWS_STATIC; ++b) {
                const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
                const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
                float a = acc[b];
                a = fmaf(w[0], x0.x, a); a = fmaf(w[1], x0.y, a);
                a = fmaf(w[2], x0.z, a); a = fmaf(w[3], x0.w, a);
                a = fmaf(w[4], x1.x, a); a = fmaf(w[5], x1.y, a);
                a = fmaf(w[6], x1.z, a); a = fmaf(w[7], x1.w, a);
                acc[b] = a;
            }
        } else {
            for (int b = 0; b < rows; ++b) {
                const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
                const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
                float a = acc[b];
                a = fmaf(w[0], x0.x, a); a = fmaf(w[1], x0.y, a);
                a = fmaf(w[2], x0.z, a); a = fmaf(w[3], x0.w, a);
                a = fmaf(w[4], x1.x, a); a = fmaf(w[5], x1.y, a);
                a = fmaf(w[6], x1.z, a); a = fmaf(w[7], x1.w, a);
                acc[b] = a;
            }
        }
    }
#pragma unroll
    for (int b = 0; b < (ROWS_STATIC > 0 ? ROWS_STATIC : 8); ++b) {
        if (ROWS_STATIC > 0 || b < rows) {
            const float s = df2_wave_sum(acc[b]);
            if (lane == 0) h_dst[(size_t) b * M + m] += s * rms_dst[b];
        }
    }
}

// Fused DSpine gate projection: computes q = wg*codes (rows 0..B-1), s = wpg*codes (0..B-2), v = wpv*codes (0..B-2),
// and msg[b,m] = sigmoid(q[b+1,m] + s[b,m] + bias[m]) * v[b,m] in a single kernel launch reading codes once.
// Caller guarantees code % 8 == 0, B == 8, and 16-byte alignment for wg, wpg, wpv, codes.
__global__ void dspine_gate_qsv_msg_bf16_vec8_b8_kernel(
    const uint16_t* __restrict__ wg,
    const uint16_t* __restrict__ wpg,
    const uint16_t* __restrict__ wpv,
    const float* __restrict__ bias,
    const float* __restrict__ codes,
    float* __restrict__ q_out,
    float* __restrict__ msg_out,
    int rank, int code) {
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= rank) return;
    const int K8 = code >> 3;
    const int X4_stride = code >> 2;
    const uint4* wgv = reinterpret_cast<const uint4*>(wg + (size_t) m * code);
    const uint4* wsv = reinterpret_cast<const uint4*>(wpg + (size_t) m * code);
    const uint4* wvv = reinterpret_cast<const uint4*>(wpv + (size_t) m * code);
    const float4* xf4 = reinterpret_cast<const float4*>(codes);

    float aq[8], as[7], av[7];
#pragma unroll
    for (int b = 0; b < 8; ++b) aq[b] = 0.0f;
#pragma unroll
    for (int b = 0; b < 7; ++b) { as[b] = 0.0f; av[b] = 0.0f; }

    for (int k8 = lane; k8 < K8; k8 += 32) {
        const uint4 g4 = wgv[k8];
        const uint4 s4 = wsv[k8];
        const uint4 v4 = wvv[k8];
        float wf[8];
        const int xoff = k8 << 1;
        dspine_unpack_bf16_u4(g4, wf);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
            const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
            float q = aq[b];
            q = fmaf(wf[0], x0.x, q); q = fmaf(wf[1], x0.y, q);
            q = fmaf(wf[2], x0.z, q); q = fmaf(wf[3], x0.w, q);
            q = fmaf(wf[4], x1.x, q); q = fmaf(wf[5], x1.y, q);
            q = fmaf(wf[6], x1.z, q); q = fmaf(wf[7], x1.w, q);
            aq[b] = q;
        }
        dspine_unpack_bf16_u4(s4, wf);
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
            const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
            float s = as[b];
            s = fmaf(wf[0], x0.x, s); s = fmaf(wf[1], x0.y, s);
            s = fmaf(wf[2], x0.z, s); s = fmaf(wf[3], x0.w, s);
            s = fmaf(wf[4], x1.x, s); s = fmaf(wf[5], x1.y, s);
            s = fmaf(wf[6], x1.z, s); s = fmaf(wf[7], x1.w, s);
            as[b] = s;
        }
        dspine_unpack_bf16_u4(v4, wf);
#pragma unroll
        for (int b = 0; b < 7; ++b) {
            const float4 x0 = xf4[(size_t) b * X4_stride + xoff];
            const float4 x1 = xf4[(size_t) b * X4_stride + xoff + 1];
            float v = av[b];
            v = fmaf(wf[0], x0.x, v); v = fmaf(wf[1], x0.y, v);
            v = fmaf(wf[2], x0.z, v); v = fmaf(wf[3], x0.w, v);
            v = fmaf(wf[4], x1.x, v); v = fmaf(wf[5], x1.y, v);
            v = fmaf(wf[6], x1.z, v); v = fmaf(wf[7], x1.w, v);
            av[b] = v;
        }
    }
    float qr[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        qr[b] = df2_wave_sum(aq[b]);
        if (lane == 0) q_out[(size_t) b * rank + m] = qr[b];
    }
    const float bm = bias[m];
#pragma unroll
    for (int b = 0; b < 7; ++b) {
        const float sr = df2_wave_sum(as[b]);
        const float vr = df2_wave_sum(av[b]);
        if (lane == 0) {
            const float g = 1.0f / (1.0f + __expf(-(qr[b + 1] + sr + bm)));
            msg_out[(size_t) b * rank + m] = g * vr;
        }
    }
}

__device__ __forceinline__ float dspine_cb_at(const void* codebook, int cb_fmt, int64_t tok, int i, int code) {
    if (cb_fmt == 2) { // Q8_0: 34 bytes per 32 values
        const size_t rb = (size_t) (code / 32) * 34;
        return q8row_at(static_cast<const uint8_t*>(codebook) + tok * rb, i);
    }
    if (cb_fmt == 3) { // Q4_0: 18 bytes per 32 values
        const size_t rb = (size_t) (code / 32) * 18;
        return q4row_at(static_cast<const uint8_t*>(codebook) + tok * rb, i);
    }
    if (cb_fmt == 1) { // BF16
        return bf16f(static_cast<const uint16_t*>(codebook)[tok * code + i]);
    }
    return static_cast<const float*>(codebook)[tok * code + i];
}

__global__ void dspine_l2norm_anchor_kernel(float* __restrict__ codes, const void* __restrict__ codebook,
                                            int cb_fmt, const int32_t* __restrict__ anchor_tok,
                                            int code, float eps) {
    const int b = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float sc = sqrtf((float) code);
    if (b == 0) {
        const int64_t tok = (int64_t) (*anchor_tok);
        for (int i = tid; i < code; i += 256) {
            codes[i] = sc * dspine_cb_at(codebook, cb_fmt, tok, i, code);
        }
        return;
    }
    __shared__ float red[8];
    const size_t base = (size_t) b * code;
    float ss = 0.0f;
    for (int i = tid; i < code; i += 256) {
        const float v = codes[base + i];
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float inv = sc * rsqrtf(fmaxf(tot, eps * eps));
    for (int i = tid; i < code; i += 256) {
        codes[base + i] *= inv;
    }
}

__global__ void dspine_gate_msg_kernel(const float* __restrict__ q, const float* __restrict__ s,
                                       const float* __restrict__ v, const float* __restrict__ bias,
                                       float* __restrict__ msg, int rows, int rank) {
    const int r = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || j >= rank) return;
    const size_t idx = (size_t) r * rank + j;
    const float g = 1.0f / (1.0f + __expf(-(q[idx] + s[idx] + bias[j])));
    msg[idx] = g * v[idx];
}

__global__ void dspine_add_scaled_kernel(float* __restrict__ h, const float* __restrict__ delta,
                                         const float* __restrict__ rms, int rows, int N) {
    const int r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= N) return;
    h[(size_t) r * N + i] += delta[(size_t) r * N + i] * rms[r];
}

__global__ void dspine_code_lookup_kernel(const void* __restrict__ codebook, int cb_fmt,
                                          const int32_t* __restrict__ tok_ptr, int code,
                                          float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= code) return;
    const int64_t tok = (int64_t) (*tok_ptr);
    out[i] = sqrtf((float) code) * dspine_cb_at(codebook, cb_fmt, tok, i, code);
}

__global__ void dspine_refine_msg_kernel(const void* __restrict__ w_pred_gate, bool wpg_bf16,
                                         const void* __restrict__ w_prev, bool wpv_bf16,
                                         const float* __restrict__ q_row, const float* __restrict__ bias,
                                         const float* __restrict__ pred_code, int code, int rank,
                                         float* __restrict__ out_msg) {
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= rank) return;
    const size_t wbase = (size_t) m * code;
    float gp = 0.0f, pv = 0.0f;
    for (int k = lane; k < code; k += 32) {
        const float c = pred_code[k];
        gp = fmaf(dspine_load_w(w_pred_gate, wpg_bf16, wbase + k), c, gp);
        pv = fmaf(dspine_load_w(w_prev,      wpv_bf16, wbase + k), c, pv);
    }
    gp = df2_wave_sum(gp);
    pv = df2_wave_sum(pv);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-(gp + q_row[m] + bias[m])));
        out_msg[m] = g * pv;
    }
}

__global__ void dspine_write_add_kernel(const void* __restrict__ w_write, bool ww_bf16,
                                        const float* __restrict__ msg, const float* __restrict__ raw_row,
                                        const float* __restrict__ rms_ptr, int N, int rank,
                                        float* __restrict__ ref_h) {
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (d >= N) return;
    const size_t wbase = (size_t) d * rank;
    float acc = 0.0f;
    for (int r = lane; r < rank; r += 32) {
        acc = fmaf(dspine_load_w(w_write, ww_bf16, wbase + r), msg[r], acc);
    }
    acc = df2_wave_sum(acc);
    if (lane == 0) {
        ref_h[d] = raw_row[d] + acc * (*rms_ptr);
    }
}

__global__ void dspine_rmsnorm_vec_kernel(float* __restrict__ x, const float* __restrict__ gamma,
                                          int N, float eps) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        ss += v * v;
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) N + eps);
    for (int i = tid; i < N; i += 256) {
        x[i] = x[i] * inv * gamma[i];
    }
}

// 1 block x 512 threads (16 warps, 1 warp per candidate k = 0..15).
// Dots tiled Q8_0 or Q4_0 dhead row `topidx[k]` directly against `ref_h` (matching q8_tile_kernel / q4_tile_kernel).
__global__ void __launch_bounds__(512) dspine_score16_pick_kernel(
    const uint8_t* __restrict__ dhead, bool dhead_q4, bool wmma_tile, int64_t n_dvocab_pad,
    const float* __restrict__ ref_h,
    const int32_t* __restrict__ toptok, const int32_t* __restrict__ topidx,
    int N, float logit_scale, float logit_softcap,
    int32_t* __restrict__ out_tok, float* __restrict__ out_prob, int32_t* __restrict__ prev_tok_out) {
    __shared__ float scores[kDf2TopK];
    const int k = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = topidx[k];
    const int nb = N / 32;
    const int g = row / 8;
    const int r = row % 8;
    const int g16 = row / 16;
    const int r16 = row % 16;

    float acc = 0.0f;
    if (dhead_q4) {
        const uint8_t* qs = dhead;
        const __half* dpl = reinterpret_cast<const __half*>(dhead + (size_t) n_dvocab_pad * (size_t) (N / 2));
        // Matches q4_tile_kernel / q4_tile_wmma_kernel packing exactly:
        const int half   = lane >> 4;
        const int in_h   = lane & 15;
        const int w      = in_h >> 3;
        const int in_w   = in_h & 7;
        const int hi_nib = in_w >> 2;
        const int p_byte = in_w & 3;
        const int b_off  = (half * 8) + (w * 4) + p_byte;
        for (int blk = 0; blk < nb; ++blk) {
            const int st = blk / 16, bi = blk % 16;
            const float d = wmma_tile
                ? __half2float(dpl[(size_t) g16 * 16 * nb + (size_t) st * 256 + bi * 16 + r16])
                : __half2float(dpl[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi]);
            const uint8_t byte = wmma_tile
                ? qs[(size_t) g16 * 16 * (N / 2) + (size_t) st * 4096 + bi * 256 + r16 * 16 + b_off]
                : qs[(size_t) g * 8 * (N / 2) + (size_t) st * 2048 + r * 256 + bi * 16 + b_off];
            const int q = hi_nib ? (byte >> 4) : (byte & 15);
            acc = fmaf(((float) (q - 8)) * d, ref_h[blk * 32 + lane], acc);
        }
    } else {
        const int8_t* qs = reinterpret_cast<const int8_t*>(dhead);
        const __half* dpl = reinterpret_cast<const __half*>(dhead + (size_t) n_dvocab_pad * (size_t) N);
        for (int blk = 0; blk < nb; ++blk) {
            const int st = blk / 16, bi = blk % 16;
            const float d = wmma_tile
                ? __half2float(dpl[(size_t) g16 * 16 * nb + (size_t) st * 256 + bi * 16 + r16])
                : __half2float(dpl[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi]);
            const int8_t q = wmma_tile
                ? qs[(size_t) g16 * 16 * N + (size_t) st * 8192 + bi * 512 + r16 * 32 + lane]
                : qs[(size_t) g * 8 * N + (size_t) st * 4096 + r * 512 + bi * 32 + lane];
            acc = fmaf(((float) q) * d, ref_h[blk * 32 + lane], acc);
        }
    }
    acc = df2_wave_sum(acc);
    if (lane == 0) {
        if (logit_scale != 0.0f) acc *= logit_scale;
        if (logit_softcap > 0.0f) acc = logit_softcap * tanhf(acc / logit_softcap);
        scores[k] = acc;
    }
    ggml_lds_barrier();
    if (threadIdx.x == 0) {
        int best = 0;
        float best_v = scores[0];
        for (int i = 1; i < kDf2TopK; ++i) {
            if (scores[i] > best_v) { // strict > ties to lower index (matches std::max_element)
                best_v = scores[i];
                best = i;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < kDf2TopK; ++i) {
            sum += expf(scores[i] - best_v);
        }
        const int32_t best_tok = toptok[best];
        *out_tok = best_tok;
        *out_prob = 1.0f / sum;
        *prev_tok_out = best_tok;
    }
}

}  // namespace

void df2_add_rms_quant(const float* x, float* h, const float* gamma, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    add_rms_quant_kernel<<<dim3(rows), dim3(256), 0, (cudaStream_t) stream>>>(x, h, gamma, N, eps, static_cast<int8_t*>(xq), xd);
    check("add_rms_quant");
}

void df2_add_inplace(float* dst, const float* src, int n, void* stream) {
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("add_inplace");
}

void df2_dspine_rms_norm(const float* h, float* h_norm, float* rms_out, float* raw_out, int rows, int N, float eps, void* stream) {
    dspine_rms_norm_kernel<<<dim3(rows), dim3(256), 0, (cudaStream_t) stream>>>(h, h_norm, rms_out, raw_out, N, eps);
    check("dspine_rms_norm");
}

// Fused code_lookup + refine_msg: loads pred_code into LDS once per block, vectorized uint4 BF16 dot products.
// Caller guarantees code % 8 == 0, code <= 4096, and 16-byte alignment for w_pred_gate and w_prev.
__global__ void dspine_refine_msg_fused_bf16_vec8_kernel(
    const void* __restrict__ codebook, int cb_fmt,
    const int32_t* __restrict__ tok_ptr,
    const uint16_t* __restrict__ w_pred_gate,
    const uint16_t* __restrict__ w_prev,
    const float* __restrict__ q_row, const float* __restrict__ bias,
    int code, int rank, float* __restrict__ out_msg) {
    extern __shared__ float s_code[];
    const int64_t tok = (int64_t) (*tok_ptr);
    const float sc = sqrtf((float) code);
    for (int i = threadIdx.x; i < code; i += blockDim.x) {
        s_code[i] = sc * dspine_cb_at(codebook, cb_fmt, tok, i, code);
    }
    ggml_lds_barrier();
    const int m = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= rank) return;
    const int K8 = code >> 3;
    const uint4* wgv = reinterpret_cast<const uint4*>(w_pred_gate + (size_t) m * code);
    const uint4* wpv = reinterpret_cast<const uint4*>(w_prev      + (size_t) m * code);
    float gp = 0.0f, pv = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        float wf[8];
        const int base = k8 << 3;
        const float4 c0 = *reinterpret_cast<const float4*>(&s_code[base]);
        const float4 c1 = *reinterpret_cast<const float4*>(&s_code[base + 4]);
        dspine_unpack_bf16_u4(wgv[k8], wf);
        gp = fmaf(wf[0], c0.x, gp); gp = fmaf(wf[1], c0.y, gp);
        gp = fmaf(wf[2], c0.z, gp); gp = fmaf(wf[3], c0.w, gp);
        gp = fmaf(wf[4], c1.x, gp); gp = fmaf(wf[5], c1.y, gp);
        gp = fmaf(wf[6], c1.z, gp); gp = fmaf(wf[7], c1.w, gp);
        dspine_unpack_bf16_u4(wpv[k8], wf);
        pv = fmaf(wf[0], c0.x, pv); pv = fmaf(wf[1], c0.y, pv);
        pv = fmaf(wf[2], c0.z, pv); pv = fmaf(wf[3], c0.w, pv);
        pv = fmaf(wf[4], c1.x, pv); pv = fmaf(wf[5], c1.y, pv);
        pv = fmaf(wf[6], c1.z, pv); pv = fmaf(wf[7], c1.w, pv);
    }
    gp = df2_wave_sum(gp);
    pv = df2_wave_sum(pv);
    if (lane == 0) {
        const float g = 1.0f / (1.0f + __expf(-(gp + q_row[m] + bias[m])));
        out_msg[m] = g * pv;
    }
}

// Vectorized write_add: preloads msg into LDS once per block, vectorized uint4 BF16 dot product.
// Caller guarantees rank % 8 == 0, rank <= 2048, and 16-byte alignment for w_write.
__global__ void dspine_write_add_bf16_vec8_kernel(
    const uint16_t* __restrict__ w_write,
    const float* __restrict__ msg, const float* __restrict__ raw_row,
    const float* __restrict__ rms_ptr, int N, int rank,
    float* __restrict__ ref_h) {
    extern __shared__ float s_msg[];
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        s_msg[i] = msg[i];
    }
    ggml_lds_barrier();
    const int d = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (d >= N) return;
    const int K8 = rank >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w_write + (size_t) d * rank);
    float acc = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        float wf[8];
        const int base = k8 << 3;
        const float4 m0 = *reinterpret_cast<const float4*>(&s_msg[base]);
        const float4 m1 = *reinterpret_cast<const float4*>(&s_msg[base + 4]);
        dspine_unpack_bf16_u4(wv[k8], wf);
        acc = fmaf(wf[0], m0.x, acc); acc = fmaf(wf[1], m0.y, acc);
        acc = fmaf(wf[2], m0.z, acc); acc = fmaf(wf[3], m0.w, acc);
        acc = fmaf(wf[4], m1.x, acc); acc = fmaf(wf[5], m1.y, acc);
        acc = fmaf(wf[6], m1.z, acc); acc = fmaf(wf[7], m1.w, acc);
    }
    acc = df2_wave_sum(acc);
    if (lane == 0) {
        ref_h[d] = raw_row[d] + acc * (*rms_ptr);
    }
}

// Fused rmsnorm_vec + score16_pick: keeps normalized ref_h in LDS (eliminates 16x global re-reads + 1 kernel launch).
__global__ void __launch_bounds__(512) dspine_rmsnorm_score16_pick_kernel(
    const uint8_t* __restrict__ dhead, bool dhead_q4, bool wmma_tile, int64_t n_dvocab_pad,
    const float* __restrict__ ref_h, const float* __restrict__ gamma,
    const int32_t* __restrict__ toptok, const int32_t* __restrict__ topidx,
    int N, float eps, float logit_scale, float logit_softcap,
    int32_t* __restrict__ out_tok, float* __restrict__ out_prob, int32_t* __restrict__ prev_tok_out) {
    extern __shared__ float s_h[];
    __shared__ float red[16];
    __shared__ float scores[kDf2TopK];
    const int tid = threadIdx.x;
    const int k = tid >> 5;
    const int lane = tid & 31;

    float ss = 0.0f;
    for (int i = tid; i < N; i += 512) {
        const float v = ref_h[i];
        s_h[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[k] = ss;
    ggml_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += red[w];
    const float inv = rsqrtf(tot / (float) N + eps);
    for (int i = tid; i < N; i += 512) {
        s_h[i] = s_h[i] * inv * gamma[i];
    }
    ggml_lds_barrier();

    const int row = topidx[k];
    const int nb = N / 32;
    const int g = row / 8;
    const int r = row % 8;
    const int g16 = row / 16;
    const int r16 = row % 16;

    float acc = 0.0f;
    if (dhead_q4) {
        const uint8_t* qs = dhead;
        const __half* dpl = reinterpret_cast<const __half*>(dhead + (size_t) n_dvocab_pad * (size_t) (N / 2));
        const int half   = lane >> 4;
        const int in_h   = lane & 15;
        const int w      = in_h >> 3;
        const int in_w   = in_h & 7;
        const int hi_nib = in_w >> 2;
        const int p_byte = in_w & 3;
        const int b_off  = (half * 8) + (w * 4) + p_byte;
#pragma unroll 4
        for (int blk = 0; blk < nb; ++blk) {
            const int st = blk / 16, bi = blk % 16;
            const float d = wmma_tile
                ? __half2float(dpl[(size_t) g16 * 16 * nb + (size_t) st * 256 + bi * 16 + r16])
                : __half2float(dpl[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi]);
            const uint8_t byte = wmma_tile
                ? qs[(size_t) g16 * 16 * (N / 2) + (size_t) st * 4096 + bi * 256 + r16 * 16 + b_off]
                : qs[(size_t) g * 8 * (N / 2) + (size_t) st * 2048 + r * 256 + bi * 16 + b_off];
            const int q = hi_nib ? (byte >> 4) : (byte & 15);
            acc = fmaf(((float) (q - 8)) * d, s_h[blk * 32 + lane], acc);
        }
    } else {
        const int8_t* qs = reinterpret_cast<const int8_t*>(dhead);
        const __half* dpl = reinterpret_cast<const __half*>(dhead + (size_t) n_dvocab_pad * (size_t) N);
#pragma unroll 4
        for (int blk = 0; blk < nb; ++blk) {
            const int st = blk / 16, bi = blk % 16;
            const float d = wmma_tile
                ? __half2float(dpl[(size_t) g16 * 16 * nb + (size_t) st * 256 + bi * 16 + r16])
                : __half2float(dpl[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi]);
            const int8_t q = wmma_tile
                ? qs[(size_t) g16 * 16 * N + (size_t) st * 8192 + bi * 512 + r16 * 32 + lane]
                : qs[(size_t) g * 8 * N + (size_t) st * 4096 + r * 512 + bi * 32 + lane];
            acc = fmaf(((float) q) * d, s_h[blk * 32 + lane], acc);
        }
    }
    acc = df2_wave_sum(acc);
    if (lane == 0) {
        if (logit_scale != 0.0f) acc *= logit_scale;
        if (logit_softcap > 0.0f) acc = logit_softcap * tanhf(acc / logit_softcap);
        scores[k] = acc;
    }
    ggml_lds_barrier();
    if (tid == 0) {
        int best = 0;
        float best_v = scores[0];
        for (int i = 1; i < kDf2TopK; ++i) {
            if (scores[i] > best_v) {
                best_v = scores[i];
                best = i;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < kDf2TopK; ++i) {
            sum += expf(scores[i] - best_v);
        }
        const int32_t best_tok = toptok[best];
        *out_tok = best_tok;
        *out_prob = 1.0f / sum;
        *prev_tok_out = best_tok;
    }
}

void df2_dspine_mat_mul(const void* W, bool w_bf16, const float* X, float* Y, int M, int K, int B, void* stream) {
    if (B < 1 || B > 8) throw std::invalid_argument("df2_dspine_mat_mul: B must be in 1..8");
    const dim3 grid((M + 3) / 4);
    cudaStream_t st = (cudaStream_t) stream;
    const bool vec8 = w_bf16 && (K % 8 == 0) && (((uintptr_t) W & 15) == 0) && (((uintptr_t) X & 15) == 0);
    if (vec8) {
        const uint16_t* wb = static_cast<const uint16_t*>(W);
        if (B == 8)      dspine_mat_mul_bf16_vec8_kernel<8><<<grid, 128, 0, st>>>(wb, X, Y, M, K, 8);
        else if (B == 7) dspine_mat_mul_bf16_vec8_kernel<7><<<grid, 128, 0, st>>>(wb, X, Y, M, K, 7);
        else             dspine_mat_mul_bf16_vec8_kernel<0><<<grid, 128, 0, st>>>(wb, X, Y, M, K, B);
    } else if (w_bf16) {
        if (B == 8)      dspine_mat_mul_kernel<true, 8><<<grid, 128, 0, st>>>(W, X, Y, M, K, 8);
        else if (B == 7) dspine_mat_mul_kernel<true, 7><<<grid, 128, 0, st>>>(W, X, Y, M, K, 7);
        else             dspine_mat_mul_kernel<true, 0><<<grid, 128, 0, st>>>(W, X, Y, M, K, B);
    } else {
        if (B == 8)      dspine_mat_mul_kernel<false, 8><<<grid, 128, 0, st>>>(W, X, Y, M, K, 8);
        else if (B == 7) dspine_mat_mul_kernel<false, 7><<<grid, 128, 0, st>>>(W, X, Y, M, K, 7);
        else             dspine_mat_mul_kernel<false, 0><<<grid, 128, 0, st>>>(W, X, Y, M, K, B);
    }
    check("dspine_mat_mul");
}

void df2_dspine_gate_qsv_msg(const void* wg, bool wg_bf16, const void* wpg, bool wpg_bf16, const void* wpv, bool wpv_bf16,
                             const float* bias, const float* codes, float* q_out, float* msg_out,
                             int rank, int code, int B, void* stream) {
    const bool fast = wg_bf16 && wpg_bf16 && wpv_bf16 && B == 8 && (code % 8 == 0) &&
                      (((uintptr_t) wg & 15) == 0) && (((uintptr_t) wpg & 15) == 0) &&
                      (((uintptr_t) wpv & 15) == 0) && (((uintptr_t) codes & 15) == 0);
    if (!fast) {
        throw std::invalid_argument("df2_dspine_gate_qsv_msg: unsupported geometry/alignment");
    }
    const dim3 grid((rank + 3) / 4);
    dspine_gate_qsv_msg_bf16_vec8_b8_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(wg),
        static_cast<const uint16_t*>(wpg),
        static_cast<const uint16_t*>(wpv),
        bias, codes, q_out, msg_out, rank, code);
    check("dspine_gate_qsv_msg");
}

void df2_dspine_write_add(const void* W, bool w_bf16, const float* msg, float* h_dst, const float* rms_dst,
                          int N, int rank, int rows, void* stream) {
    const bool fast = w_bf16 && (rank % 8 == 0) && (((uintptr_t) W & 15) == 0) && (((uintptr_t) msg & 15) == 0);
    if (!fast) {
        throw std::invalid_argument("df2_dspine_write_add: unsupported geometry/alignment");
    }
    const dim3 grid((N + 3) / 4);
    cudaStream_t st = (cudaStream_t) stream;
    const uint16_t* wb = static_cast<const uint16_t*>(W);
    if (rows == 7) dspine_write_add_b_bf16_vec8_kernel<7><<<grid, 128, 0, st>>>(wb, msg, h_dst, rms_dst, N, rank, 7);
    else           dspine_write_add_b_bf16_vec8_kernel<0><<<grid, 128, 0, st>>>(wb, msg, h_dst, rms_dst, N, rank, rows);
    check("dspine_write_add");
}

void df2_dspine_l2norm_anchor(float* codes, const void* codebook, int cb_fmt, const int32_t* anchor_tok, int B, int code, float eps, void* stream) {
    dspine_l2norm_anchor_kernel<<<dim3(B), dim3(256), 0, (cudaStream_t) stream>>>(codes, codebook, cb_fmt, anchor_tok, code, eps);
    check("dspine_l2norm_anchor");
}

void df2_dspine_gate_msg(const float* q, const float* s, const float* v, const float* bias, float* msg, int rows, int rank, void* stream) {
    const dim3 grid((rank + 255) / 256, rows);
    dspine_gate_msg_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, s, v, bias, msg, rows, rank);
    check("dspine_gate_msg");
}

void df2_dspine_add_scaled(float* h, const float* delta, const float* rms, int rows, int N, void* stream) {
    const dim3 grid((N + 255) / 256, rows);
    dspine_add_scaled_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(h, delta, rms, rows, N);
    check("dspine_add_scaled");
}

void df2_dspine_refine_walk(
    const float* ds_raw, const float* ds_rms, const float* ds_q,
    const void* codebook, int cb_fmt,
    const void* w_pred_gate, bool wpg_bf16,
    const void* w_prev, bool wpv_bf16,
    const float* gate_b,
    const void* w_write_last, bool ww_bf16,
    const float* norm_w,
    const uint8_t* dhead, bool dhead_q4, int64_t n_dvocab_pad,
    const int32_t* toptok, const int32_t* topidx,
    const int32_t* anchor_tok,
    int N, int code, int rank, int ndraft, float eps,
    float logit_scale, float logit_softcap,
    float* pred_code_buf, float* ref_msg_buf, float* ref_h_buf, int32_t* prev_tok_buf,
    int32_t* out_tok, float* out_prob, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    const bool wmma_tile = (g_gemm_variant == 0 && df2_wmma_gemm_enabled() && (n_dvocab_pad % 16) == 0);
#else
    const bool wmma_tile = false;
#endif
    const bool fused_ref_msg = wpg_bf16 && wpv_bf16 && (code % 8 == 0) && (code <= 4096) &&
                               (((uintptr_t) w_pred_gate & 15) == 0) && (((uintptr_t) w_prev & 15) == 0);
    const bool fast_write = ww_bf16 && (rank % 8 == 0) && (rank <= 2048) && (((uintptr_t) w_write_last & 15) == 0);
    const bool fused_pick = (N <= 8192);
    for (int p = 0; p < ndraft; ++p) {
        const int32_t* prev_ptr = (p == 0) ? anchor_tok : prev_tok_buf;
        if (fused_ref_msg) {
            dspine_refine_msg_fused_bf16_vec8_kernel<<<(rank + 3) / 4, 128, (size_t) code * sizeof(float), st>>>(
                codebook, cb_fmt, prev_ptr,
                static_cast<const uint16_t*>(w_pred_gate), static_cast<const uint16_t*>(w_prev),
                ds_q + (size_t) (p + 1) * rank, gate_b, code, rank, ref_msg_buf);
        } else {
            dspine_code_lookup_kernel<<<(code + 255) / 256, 256, 0, st>>>(codebook, cb_fmt, prev_ptr, code, pred_code_buf);
            dspine_refine_msg_kernel<<<(rank + 3) / 4, 128, 0, st>>>(
                w_pred_gate, wpg_bf16, w_prev, wpv_bf16,
                ds_q + (size_t) (p + 1) * rank, gate_b, pred_code_buf, code, rank, ref_msg_buf);
        }
        if (fast_write) {
            dspine_write_add_bf16_vec8_kernel<<<(N + 3) / 4, 128, (size_t) rank * sizeof(float), st>>>(
                static_cast<const uint16_t*>(w_write_last), ref_msg_buf, ds_raw + (size_t) p * N,
                ds_rms + (p + 1), N, rank, ref_h_buf);
        } else {
            dspine_write_add_kernel<<<(N + 3) / 4, 128, 0, st>>>(
                w_write_last, ww_bf16, ref_msg_buf, ds_raw + (size_t) p * N, ds_rms + (p + 1), N, rank, ref_h_buf);
        }
        if (fused_pick) {
            dspine_rmsnorm_score16_pick_kernel<<<1, 512, (size_t) N * sizeof(float), st>>>(
                dhead, dhead_q4, wmma_tile, n_dvocab_pad, ref_h_buf, norm_w,
                toptok + (size_t) p * kDf2TopK, topidx + (size_t) p * kDf2TopK,
                N, eps, logit_scale, logit_softcap, out_tok + p, out_prob + p, prev_tok_buf);
        } else {
            dspine_rmsnorm_vec_kernel<<<1, 256, 0, st>>>(ref_h_buf, norm_w, N, eps);
            dspine_score16_pick_kernel<<<1, 512, 0, st>>>(
                dhead, dhead_q4, wmma_tile, n_dvocab_pad, ref_h_buf,
                toptok + (size_t) p * kDf2TopK, topidx + (size_t) p * kDf2TopK,
                N, logit_scale, logit_softcap, out_tok + p, out_prob + p, prev_tok_buf);
        }
    }
    check("dspine_refine_walk");
}

}  // namespace strata::kernels
