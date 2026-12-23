// The dense Q8_0 products of a prompt on the RDNA3 matrix cores, in FP16 accumulated in FP32 (GGML_CUDA_DENSE_F16=0: MMQ):
// dst[t][n] = sum_k W[n][k] x[t][k] for a 2D Q8_0 weight and an F32 activation of many tokens (the GDN's qkv, gate and out
// projections, the attention's, the hyper-connections').
//
// The weight is decoded to FP16 with its scales once per product, into the scratch MMQ would have filled with the
// quantized activation (smaller: 2 bytes a weight against 9/8 byte a value of every token), by slices of rows when it
// does not fit. The activation is read in F32 and converted while it is staged, so it needs no copy. A block is 128
// tokens x 256 weight rows, 8 waves of 64 x 64, 64 values of K a stage: the 256 threads stage both operands in shared
// memory as FP16, the next stage read into registers meanwhile (two barriers a stage); the blocks walk the weight rows
// for 8 token tiles at a time, so a group's tokens stay in the caches.
//
// The kernel is Strata-rdna3's prompt GEMM (src/prefill/wmma_gemm.cu, pfg::kernel_bk64, MIT, nicejunjie and the Strata
// contributors) with the activation read in F32. RX 7900 XT, 32768 tokens (standalone bench): 81 - 86 TFLOPS, 21.3 ms for
// 10240 x 2560, 12.2 ms for 6144 x 2560, 12.0 ms for 2560 x 6144, where MMQ's int8 products take 30.8, 18.4 and 18.2 ms
// (~56 TFLOPS) and the quantization of the activation. From 512 weight rows (GGML_CUDA_DENSE_F16_MIN_ROWS; 1024 before
// 6 Dec.: a single run at 32768 tokens had found 11.38 s against 11.25 s): Qwen3.8's 19k prompt 5582 -> 5551 ms (4 runs
// each, alternated; KLD 0.00313 against a floor of 0.00322 between two runs), Qwen4's -0.6 / -0.7 % (two alternated pairs).

#include "common.cuh"
#include "mmvq.cuh"
#include "q8-planar.cuh"
#include "qwen4-hc.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(GGML_USE_HIP)
#define DENSE_F16_HIP 1
#if defined(RDNA3)
#define DENSE_F16_DEVICE 1
#elif defined(RDNA4)
#define DENSE_F16_DEVICE 1
#define DENSE_F16_GFX12 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 v2h  __attribute__((ext_vector_type(2)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
#if defined(DENSE_F16_GFX12)
using vfrag = v8h;
#else
using vfrag = v16h;
#endif
struct u4 { uint32_t x, y, z, w; };

constexpr int BM = 128, BN = 256, BK = 64, LDK = BK + 8, GM = 8;
// a weight times the norm's weights (WN) is decoded times this power of two, taken back as the product is written: the
// small products (a weight of 0.01 times a norm weight of 0.01) stay above FP16's subnormals (6.1e-5)
constexpr float WN_GAIN = 256.0f;

static __device__ __forceinline__ v8f wmma(const vfrag a, const vfrag b, const v8f c) {
#if defined(DENSE_F16_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(DENSE_F16_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif // defined(DENSE_F16_GFX12)
}

static __device__ __forceinline__ vfrag frag(const _Float16 * p, const int hi) {
#if defined(DENSE_F16_GFX12)
    return __builtin_bit_cast(v8h, *(const u4 *) (p + 8*hi));
#else
    GGML_UNUSED(hi);
    struct { u4 a, b; } t{*(const u4 *) p, *(const u4 *) (p + 8)};
    return __builtin_bit_cast(v16h, t);
#endif
}

static __device__ __forceinline__ uint32_t pack(const float a, const float b) {
#if defined(DENSE_F16_GFX12)
    return ggml_cuda_pack_f16x2_rtz(a, b);
#else
    const v2h v = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, v);
#endif
}

// rows [0, n_rows) of a Q8_0 weight (rows of K/32 blocks: a half scale then 32 int8) as FP16 [n_rows][K], a block a thread
// WN: times wn, a factor per column (the norm's weights of a hyper-connection read, ggml_cuda_dense_f16_res)
template <bool WN>
static __global__ void k_dense_f16_weight(const char * __restrict__ W, const size_t nbw, const int nblk, const int64_t n_rows,
        _Float16 * __restrict__ out, const float * __restrict__ wn) {
    const int64_t n = n_rows*nblk;
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const int64_t row = i/nblk;
        const int     b   = (int) (i - row*nblk);
        const char * blk = W + row*nbw + (size_t) b*sizeof(block_q8_0);
        const float  d   = (float) *(const _Float16 *) blk;
        u4 * o = (u4 *) (out + i*32);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t w[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if constexpr (WN) {
                    const float2 f = *(const float2 *) (wn + b*32 + 8*q + 2*j);
                    w[j] = pack(d*(float) (int8_t) blk[2 + 8*q + 2*j]*(f.x*WN_GAIN), d*(float) (int8_t) blk[2 + 8*q + 2*j + 1]*(f.y*WN_GAIN));
                } else {
                    w[j] = pack(d*(float) (int8_t) blk[2 + 8*q + 2*j], d*(float) (int8_t) blk[2 + 8*q + 2*j + 1]);
                }
            }
            o[q] = u4{w[0], w[1], w[2], w[3]};
        }
    }
}

// BF16 weights [n][K] as FP16 (exact but for the values FP16 cannot hold)
template <bool WN>
static __global__ void k_dense_f16_weight_bf16(const uint16_t * __restrict__ W, const int64_t n, _Float16 * __restrict__ out,
        const float * __restrict__ wn, const int K) {
    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x*blockDim.x) {
        const float v = __uint_as_float((uint32_t) W[i] << 16);
        if constexpr (WN) {
            out[i] = (_Float16) (v*(wn[(uint32_t) (i % K)]*WN_GAIN));
        } else {
            out[i] = (_Float16) v;
        }
    }
}

// Y[m][n] = sum_k W[n][k] X[m][k]: X F32 (X16: FP16) [M] rows of nbx bytes, W FP16 [N][K], Y F32 rows of ldy floats.
// K % 64 == 0
// SC: X are the streams a hyper-connection's norm read ([M][NS][NE], K = NS NE), each to be scaled by the norm's scale
// of its (token, stream), scales[m NS + c] (the norm's weights are in W: k_dense_f16_weight's WN). The streams are staged
// as they are (FP16 ones copied) and the scales applied to the accumulators, in FP32: at the end of stream c they are
// multiplied by scales[c] / scales[c + 1], at the end of the last one by its scale
// (s3 (S3 + s2/s3 (S2 + s1/s2 (S1 + s0/s1 S0)))): 4 products a value of the output, none a value staged
template <bool X16, bool SC>
static __device__ __forceinline__ void dense_f16_body(const char * __restrict__ X, const _Float16 * __restrict__ W,
        float * __restrict__ Y, const int M, const int N, const int K, const size_t ldy, const size_t nbx,
        const float * __restrict__ scales, const int NS, const int NE) {
    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];
    const int tid = threadIdx.x, lane = tid & 31;
#if defined(DENSE_F16_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int num_m = (M + BM - 1)/BM, num_n = (N + BN - 1)/BN, b = blockIdx.x;
    const int group = b/(GM*num_n), first_m = group*GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM*num_n)) % gsize)*BM, n0 = ((b % (GM*num_n))/gsize)*BN;
    const int sr = tid >> 3, sq = tid & 7;   // 32 rows a pass, 8 values a thread
    const auto ldA = [&](const int k0, const int r) -> u4 {
        if constexpr (SC && !X16) {
            // streams not normalized yet: saturated
            const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1)*nbx + (size_t) (k0 + 8*sq)*sizeof(float));
            const float4 a = p[0], c = p[1];
            const auto cl = [](const float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); };
            return u4{pack(cl(a.x), cl(a.y)), pack(cl(a.z), cl(a.w)), pack(cl(c.x), cl(c.y)), pack(cl(c.z), cl(c.w))};
        } else if constexpr (X16) {
            return *(const u4 *) (X + (size_t) min(m0 + r, M - 1)*nbx + (size_t) (k0 + 8*sq)*sizeof(_Float16));
        } else {
            const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1)*nbx + (size_t) (k0 + 8*sq)*sizeof(float));
            const float4 a = p[0], c = p[1];
            return u4{pack(a.x, a.y), pack(a.z, a.w), pack(c.x, c.y), pack(c.z, c.w)};
        }
    };
    const auto ldB = [&](const int k0, const int r) -> u4 {
        return *(const u4 *) (W + (size_t) min(n0 + r, N - 1)*K + k0 + 8*sq);
    };
    u4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    const auto load = [&](const int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    const auto store = [&]() {
        *(u4 *) &sA[sr][8*sq] = ra0; *(u4 *) &sA[sr + 32][8*sq] = ra1;
        *(u4 *) &sA[sr + 64][8*sq] = ra2; *(u4 *) &sA[sr + 96][8*sq] = ra3;
        *(u4 *) &sB[sr][8*sq] = rb0; *(u4 *) &sB[sr + 32][8*sq] = rb1;
        *(u4 *) &sB[sr + 64][8*sq] = rb2; *(u4 *) &sB[sr + 96][8*sq] = rb3;
        *(u4 *) &sB[sr + 128][8*sq] = rb4; *(u4 *) &sB[sr + 160][8*sq] = rb5;
        *(u4 *) &sB[sr + 192][8*sq] = rb6; *(u4 *) &sB[sr + 224][8*sq] = rb7;
    };
    v8f acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[i][j] = (v8f) 0.0f;
        }
    }
    load(0);
    store();
    ggml_cuda_lds_barrier();
    const int ar = 64*wm + l16, br = 64*wn + l16;
    const bool ne_pow2 = (NE & (NE - 1)) == 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            load(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const vfrag a0 = frag(&sA[ar][ks], hi), a1 = frag(&sA[ar + 16][ks], hi), a2 = frag(&sA[ar + 32][ks], hi), a3 = frag(&sA[ar + 48][ks], hi);
            const vfrag b0 = frag(&sB[br][ks], hi), b1 = frag(&sB[br + 16][ks], hi), b2 = frag(&sB[br + 32][ks], hi), b3 = frag(&sB[br + 48][ks], hi);
#define DENSE_F16_ROW(i, a)             \
    acc[i][0] = wmma(a, b0, acc[i][0]); \
    acc[i][1] = wmma(a, b1, acc[i][1]); \
    acc[i][2] = wmma(a, b2, acc[i][2]); \
    acc[i][3] = wmma(a, b3, acc[i][3]);
            DENSE_F16_ROW(0, a0) DENSE_F16_ROW(1, a1) DENSE_F16_ROW(2, a2) DENSE_F16_ROW(3, a3)
#undef DENSE_F16_ROW
#if defined(DENSE_F16_GFX12)
            // Keep all 8 ds_load_b128 grouped before the 16 WMMAs so LLVM doesn't single-buffer a0..a3 with s_wait_dscnt 0 stalls.
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(DENSE_F16_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();   // every wave is done reading the stage
            store();
            ggml_cuda_lds_barrier();
        }
        if constexpr (SC) {
            // the end of a stream (NE a power of two: no division), after the next stage left the registers; the last
            // stream's: its scale itself (and the weight's gain taken back), so the values are written as they are
            if (ne_pow2 ? ((k0 + BK) & (NE - 1)) == 0 : (k0 + BK) % NE == 0) {
                const int c = k0/NE;
                // the lane's first token, opaque to the compiler, and the last stream's scale applied here, not as the
                // values are written: else the tokens' addresses and scales were kept across the loop over the stages,
                // 64 registers spilled (a private segment: scratch memory for the queue, +43 MiB of VRAM at the peak)
#if defined(DENSE_F16_GFX12)
                int mt = m0 + 64*wm + 8*hi;
#else
                int mt = m0 + 64*wm + hi;
#endif
                __asm__ volatile("" : "+v"(mt));
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    v8f f;
#pragma unroll
                    for (int e = 0; e < 8; e++) {
#if defined(DENSE_F16_GFX12)
                        const float * sm = scales + (size_t) min(mt + 16*i + e, M - 1)*NS + c;
#else
                        const float * sm = scales + (size_t) min(mt + 16*i + 2*e, M - 1)*NS + c;
#endif
                        f[e] = more ? sm[0]/sm[1] : sm[0]*(1.0f/WN_GAIN);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[i][j] *= f;
                    }
                    __asm__ volatile("" : "+v"(mt) : : "memory");   // 16 tokens' scales at a time
                }
            }
        }
    }
    // element e of a lane: token 2 e + hi of the tile, the lane's weight row
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = n0 + 64*wn + 16*j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; e++) {
#if defined(DENSE_F16_GFX12)
                const int m = m0 + 64*wm + 16*i + 8*hi + e;
#else
                const int m = m0 + 64*wm + 16*i + 2*e + hi;
#endif
                if (m < M) {
                    Y[(size_t) m*ldy + n] = acc[i][j][e];
                }
            }
        }
    }
}

template <bool X16>
static __global__ void __launch_bounds__(256) k_dense_f16(const char * __restrict__ X, const _Float16 * __restrict__ W,
        float * __restrict__ Y, const int M, const int N, const int K, const size_t ldy, const size_t nbx) {
    dense_f16_body<X16, false>(X, W, Y, M, N, K, ldy, nbx, nullptr, 1, 1);
}

template <bool X16>
static __global__ void __launch_bounds__(256) k_dense_f16_sc(const char * __restrict__ X, const _Float16 * __restrict__ W,
        float * __restrict__ Y, const int M, const int N, const int K, const size_t ldy, const size_t nbx,
        const float * __restrict__ scales, const int NS, const int NE) {
    dense_f16_body<X16, true>(X, W, Y, M, N, K, ldy, nbx, scales, NS, NE);
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 5.2 (GGML_CUDA_ROUTER_F16_PAIR=1): FP16-Pair Split Router Gate (W_hi + W_lo * 2^-12) on RDNA3/4 WMMA
// Half-width wave tile (BM=128, BN_PAIR=128, BK=64) keeps acc_hi[4][2] + acc_lo[4][2] = 128 VGPRs (0 spills)
// while reusing X_f16 in LDS across both W_hi and W_lo in a single fused kernel.
// ---------------------------------------------------------------------------------------------------------------------

constexpr int BN_PAIR = 128;
constexpr float PAIR_SCALE     = 4096.0f;
constexpr float PAIR_INV_SCALE = 1.0f / 4096.0f;

static __global__ void k_dense_f16_split_f32_pair(
        const float * __restrict__ W,
        const int64_t n_elems,
        _Float16 * __restrict__ W_hi,
        _Float16 * __restrict__ W_lo) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_elems; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = W[i];
        const _Float16 hi = (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f);
        const float rem = (v - (float) hi) * PAIR_SCALE;
        const _Float16 lo = (_Float16) fminf(fmaxf(rem, -65504.0f), 65504.0f);
        W_hi[i] = hi;
        W_lo[i] = lo;
    }
}

static __global__ void __launch_bounds__(256) k_dense_f16_pair_router(
        const char * __restrict__ X,
        const _Float16 * __restrict__ W_hi,
        const _Float16 * __restrict__ W_lo,
        float * __restrict__ Y,
        const int M, const int N, const int K,
        const size_t ldy, const size_t nbx) {
    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sBh[BN_PAIR][LDK];
    __shared__ __align__(16) _Float16 sBl[BN_PAIR][LDK];

    const int tid = threadIdx.x, lane = tid & 31;
#if defined(DENSE_F16_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1; // 2 waves along M (64 each), 4 waves along N (32 each)
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN_PAIR - 1) / BN_PAIR, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0 = (first_m + (b % (GM * num_n)) % gsize) * BM;
    const int n0 = ((b % (GM * num_n)) / gsize) * BN_PAIR;
    const int sr = tid >> 3, sq = tid & 7; // 32 rows per pass, 8 values per thread

    const auto ldA = [&](const int k0, const int r) -> u4 {
        const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{pack(a.x, a.y), pack(a.z, a.w), pack(c.x, c.y), pack(c.z, c.w)};
    };
    const auto ldBh = [&](const int k0, const int r) -> u4 {
        return *(const u4 *) (W_hi + (size_t) min(n0 + r, N - 1) * K + k0 + 8 * sq);
    };
    const auto ldBl = [&](const int k0, const int r) -> u4 {
        return *(const u4 *) (W_lo + (size_t) min(n0 + r, N - 1) * K + k0 + 8 * sq);
    };

    u4 ra0, ra1, ra2, ra3, rbh0, rbh1, rbh2, rbh3, rbl0, rbl1, rbl2, rbl3;
    const auto load = [&](const int k0) {
        ra0  = ldA(k0, sr);  ra1  = ldA(k0, sr + 32);  ra2  = ldA(k0, sr + 64);  ra3  = ldA(k0, sr + 96);
        rbh0 = ldBh(k0, sr); rbh1 = ldBh(k0, sr + 32); rbh2 = ldBh(k0, sr + 64); rbh3 = ldBh(k0, sr + 96);
        rbl0 = ldBl(k0, sr); rbl1 = ldBl(k0, sr + 32); rbl2 = ldBl(k0, sr + 64); rbl3 = ldBl(k0, sr + 96);
    };
    const auto store = [&]() {
        *(u4 *) &sA[sr][8 * sq]       = ra0;  *(u4 *) &sA[sr + 32][8 * sq]  = ra1;
        *(u4 *) &sA[sr + 64][8 * sq]  = ra2;  *(u4 *) &sA[sr + 96][8 * sq]  = ra3;
        *(u4 *) &sBh[sr][8 * sq]      = rbh0; *(u4 *) &sBh[sr + 32][8 * sq] = rbh1;
        *(u4 *) &sBh[sr + 64][8 * sq] = rbh2; *(u4 *) &sBh[sr + 96][8 * sq] = rbh3;
        *(u4 *) &sBl[sr][8 * sq]      = rbl0; *(u4 *) &sBl[sr + 32][8 * sq] = rbl1;
        *(u4 *) &sBl[sr + 64][8 * sq] = rbl2; *(u4 *) &sBl[sr + 96][8 * sq] = rbl3;
    };

    v8f acc_hi[4][2];
    v8f acc_lo[4][2];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            acc_hi[i][j] = (v8f) 0.0f;
            acc_lo[i][j] = (v8f) 0.0f;
        }
    }

    load(0);
    store();
    ggml_cuda_lds_barrier();

    const int ar = 64 * wm + l16, br = 32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            load(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const vfrag a0  = frag(&sA[ar][ks], hi),  a1  = frag(&sA[ar + 16][ks], hi);
            const vfrag a2  = frag(&sA[ar + 32][ks], hi), a3 = frag(&sA[ar + 48][ks], hi);
            const vfrag bh0 = frag(&sBh[br][ks], hi), bh1 = frag(&sBh[br + 16][ks], hi);
            const vfrag bl0 = frag(&sBl[br][ks], hi), bl1 = frag(&sBl[br + 16][ks], hi);
#define PAIR_ROW(i, a) \
    acc_hi[i][0] = wmma(a, bh0, acc_hi[i][0]); \
    acc_hi[i][1] = wmma(a, bh1, acc_hi[i][1]); \
    acc_lo[i][0] = wmma(a, bl0, acc_lo[i][0]); \
    acc_lo[i][1] = wmma(a, bl1, acc_lo[i][1]);
            PAIR_ROW(0, a0) PAIR_ROW(1, a1) PAIR_ROW(2, a2) PAIR_ROW(3, a3)
#undef PAIR_ROW
#if defined(DENSE_F16_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(DENSE_F16_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();
            store();
            ggml_cuda_lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; e++) {
#if defined(DENSE_F16_GFX12)
                const int m = m0 + 64 * wm + 16 * i + 8 * hi + e;
#else
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
#endif
                if (m < M) {
                    Y[(size_t) m * ldy + n] = fmaf(acc_lo[i][j][e], PAIR_INV_SCALE, acc_hi[i][j][e]);
                }
            }
        }
    }
}

struct router_f16_pair_entry {
    _Float16 * d_pair = nullptr; // [W_hi (N*K), W_lo (N*K)]
    int64_t    N      = 0;
    int64_t    K      = 0;
};

struct router_f16_pair_dev_cache {
    std::mutex mu;
    std::unordered_map<const void *, router_f16_pair_entry> map;
};

static router_f16_pair_dev_cache g_router_pair_cache[GGML_CUDA_MAX_DEVICES];

// ---------------------------------------------------------------------------------------------------------------------
// Tier 2A (GGML_CUDA_Q8_PLANAR=1): Zero-VRAM In-Place Planar Q8_0 Decode (F32 direct) + On-the-Fly LDS WMMA Prefill
// Layout in-place inside the original Q8_0 weight allocation (exact same byte count = N * (K + 2 * K/32)):
//   W_qs: int8_t[N][K]        at byte offset 0       (16-byte aligned uint4 loads, K % 64 == 0)
//   W_sc: _Float16[N][K/32]   at byte offset N * K   (64-byte aligned, 2 halves per 64-col tile)
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256)
k_q8_0_to_planar(
        const char * __restrict__ src_interleaved,
        int8_t * __restrict__ dst_qs,
        _Float16 * __restrict__ dst_sc,
        const int64_t N,
        const int64_t n_blks) {
    const int64_t total_blks = N * n_blks;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_blks;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const char * blk = src_interleaved + idx * (int64_t) sizeof(block_q8_0);
        dst_sc[idx] = *(const _Float16 *) blk;
        // 32 int8 weights at blk + 2 (2-byte aligned in block_q8_0) -> 16-byte aligned dst_qs + idx * 32
        uint32_t w[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint16_t lo = *(const uint16_t *) (blk + 2 + q * 4);
            const uint16_t hi = *(const uint16_t *) (blk + 4 + q * 4);
            w[q] = (uint32_t) lo | ((uint32_t) hi << 16);
        }
        u4 * out4 = (u4 *) (dst_qs + idx * 32);
        out4[0] = u4{w[0], w[1], w[2], w[3]};
        out4[1] = u4{w[4], w[5], w[6], w[7]};
    }
}

static __global__ void __launch_bounds__(256)
k_q8_planar_dequant_f16(
        const uint4 * __restrict__ W_qs,
        const _Float16 * __restrict__ W_sc,
        _Float16 * __restrict__ out_f16,
        const int64_t total_blks) {
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_blks;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const _Float16 sc = W_sc[idx];
        const v2h sc2     = { sc, sc };
        const v2h bias2   = { (_Float16) -1152.0f, (_Float16) -1152.0f };
        const uint4 q0    = W_qs[idx * 2 + 0];
        const uint4 q1    = W_qs[idx * 2 + 1];
        u4 * dst4         = (u4 *) (out_f16 + idx * 32);
        auto dec_u4 = [&](const uint4 q, u4 & o0, u4 & o1) {
#if defined(DENSE_F16_DEVICE)
            auto dec4 = [&](const uint32_t w, uint32_t & r0, uint32_t & r1) {
                const uint32_t u = w ^ 0x80808080u;
                const v2h h0 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + bias2) * sc2;
                const v2h h1 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + bias2) * sc2;
                r0 = __builtin_bit_cast(uint32_t, h0);
                r1 = __builtin_bit_cast(uint32_t, h1);
            };
#else
            const float d = (float) sc;
            auto dec4 = [&](const uint32_t w, uint32_t & r0, uint32_t & r1) {
                r0 = pack(d * (float) (int8_t) (w & 0xFFu),         d * (float) (int8_t) ((w >> 8) & 0xFFu));
                r1 = pack(d * (float) (int8_t) ((w >> 16) & 0xFFu), d * (float) (int8_t) ((w >> 24) & 0xFFu));
            };
#endif
            dec4(q.x, o0.x, o0.y);
            dec4(q.y, o0.z, o0.w);
            dec4(q.z, o1.x, o1.y);
            dec4(q.w, o1.z, o1.w);
        };
        dec_u4(q0, dst4[0], dst4[1]);
        dec_u4(q1, dst4[2], dst4[3]);
    }
}

// Decode (1 <= T <= 8): 1 Wave32 per output row, 4 rows per 128-thread CTA.
// Pure 16-byte uint4 coalesced loads of planar int8 weights + FP32 activations (zero Q8_1 quantization).
// For T >= 2, unpacks and pre-scales the 16 weights ONCE outside the token loop (2.7x fewer VALU ops at T=8).
template <int T>
static __device__ __forceinline__ void q8_planar_row_f32(
        const uint4 * __restrict__ wq_row,
        const _Float16 * __restrict__ ws_row,
        const float4 * __restrict__ X,
        float * __restrict__ Y,
        const int row,
        const int n_blks,
        const size_t x_stride4,
        const size_t y_stride) {
    const int lane     = (int) threadIdx.x & 31;
    const int half_blk = lane & 1;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

#pragma unroll 1
    for (int kb = lane >> 1; kb < n_blks; kb += 16) {
        const uint4 w4 = wq_row[kb * 2 + half_blk];
        const float dw = (float) ws_row[kb];
        const size_t base_x4 = (size_t) (kb * 8 + half_blk * 4);
        if constexpr (T == 1) {
            const float4 x0 = X[base_x4 + 0];
            const float4 x1 = X[base_x4 + 1];
            const float4 x2 = X[base_x4 + 2];
            const float4 x3 = X[base_x4 + 3];
            float bsum = 0.0f;
            bsum = fmaf((float) (int8_t) (w4.x & 0xFFu),         x0.x, bsum);
            bsum = fmaf((float) (int8_t) ((w4.x >> 8) & 0xFFu),  x0.y, bsum);
            bsum = fmaf((float) (int8_t) ((w4.x >> 16) & 0xFFu), x0.z, bsum);
            bsum = fmaf((float) (int8_t) ((w4.x >> 24) & 0xFFu), x0.w, bsum);
            bsum = fmaf((float) (int8_t) (w4.y & 0xFFu),         x1.x, bsum);
            bsum = fmaf((float) (int8_t) ((w4.y >> 8) & 0xFFu),  x1.y, bsum);
            bsum = fmaf((float) (int8_t) ((w4.y >> 16) & 0xFFu), x1.z, bsum);
            bsum = fmaf((float) (int8_t) ((w4.y >> 24) & 0xFFu), x1.w, bsum);
            bsum = fmaf((float) (int8_t) (w4.z & 0xFFu),         x2.x, bsum);
            bsum = fmaf((float) (int8_t) ((w4.z >> 8) & 0xFFu),  x2.y, bsum);
            bsum = fmaf((float) (int8_t) ((w4.z >> 16) & 0xFFu), x2.z, bsum);
            bsum = fmaf((float) (int8_t) ((w4.z >> 24) & 0xFFu), x2.w, bsum);
            bsum = fmaf((float) (int8_t) (w4.w & 0xFFu),         x3.x, bsum);
            bsum = fmaf((float) (int8_t) ((w4.w >> 8) & 0xFFu),  x3.y, bsum);
            bsum = fmaf((float) (int8_t) ((w4.w >> 16) & 0xFFu), x3.z, bsum);
            bsum = fmaf((float) (int8_t) ((w4.w >> 24) & 0xFFu), x3.w, bsum);
            acc[0] = fmaf(bsum, dw, acc[0]);
        } else {
            const float w00 = (float) (int8_t) (w4.x & 0xFFu)         * dw;
            const float w01 = (float) (int8_t) ((w4.x >> 8) & 0xFFu)  * dw;
            const float w02 = (float) (int8_t) ((w4.x >> 16) & 0xFFu) * dw;
            const float w03 = (float) (int8_t) ((w4.x >> 24) & 0xFFu) * dw;
            const float w10 = (float) (int8_t) (w4.y & 0xFFu)         * dw;
            const float w11 = (float) (int8_t) ((w4.y >> 8) & 0xFFu)  * dw;
            const float w12 = (float) (int8_t) ((w4.y >> 16) & 0xFFu) * dw;
            const float w13 = (float) (int8_t) ((w4.y >> 24) & 0xFFu) * dw;
            const float w20 = (float) (int8_t) (w4.z & 0xFFu)         * dw;
            const float w21 = (float) (int8_t) ((w4.z >> 8) & 0xFFu)  * dw;
            const float w22 = (float) (int8_t) ((w4.z >> 16) & 0xFFu) * dw;
            const float w23 = (float) (int8_t) ((w4.z >> 24) & 0xFFu) * dw;
            const float w30 = (float) (int8_t) (w4.w & 0xFFu)         * dw;
            const float w31 = (float) (int8_t) ((w4.w >> 8) & 0xFFu)  * dw;
            const float w32 = (float) (int8_t) ((w4.w >> 16) & 0xFFu) * dw;
            const float w33 = (float) (int8_t) ((w4.w >> 24) & 0xFFu) * dw;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 * xt = X + (size_t) t * x_stride4 + base_x4;
                const float4 x0 = xt[0];
                const float4 x1 = xt[1];
                const float4 x2 = xt[2];
                const float4 x3 = xt[3];
                float a = acc[t];
                a = fmaf(w00, x0.x, a); a = fmaf(w01, x0.y, a); a = fmaf(w02, x0.z, a); a = fmaf(w03, x0.w, a);
                a = fmaf(w10, x1.x, a); a = fmaf(w11, x1.y, a); a = fmaf(w12, x1.z, a); a = fmaf(w13, x1.w, a);
                a = fmaf(w20, x2.x, a); a = fmaf(w21, x2.y, a); a = fmaf(w22, x2.z, a); a = fmaf(w23, x2.w, a);
                a = fmaf(w30, x3.x, a); a = fmaf(w31, x3.y, a); a = fmaf(w32, x3.z, a); a = fmaf(w33, x3.w, a);
                acc[t] = a;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_xor_sync(0xFFFFFFFFu, s, off, 32);
        }
        if (lane == 0) {
            Y[(size_t) t * y_stride + (size_t) row] = s;
        }
    }
}

template <int T>
static __global__ void __launch_bounds__(128, 2)
k_q8_planar_f32(
        const uint4 * __restrict__ W_qs,
        const _Float16 * __restrict__ W_sc,
        const float4 * __restrict__ X,
        float * __restrict__ Y,
        const int N,
        const int n_blks,
        const size_t x_stride4,
        const size_t y_stride) {
    const int wave = (int) threadIdx.x >> 5;
    const int row  = (int) blockIdx.x * 4 + wave;
    if (row >= N) {
        return;
    }
    q8_planar_row_f32<T>(
            W_qs + (size_t) row * (size_t) n_blks * 2,
            W_sc + (size_t) row * (size_t) n_blks,
            X, Y, row, n_blks, x_stride4, y_stride);
}

struct q8_planar_multi_args {
    int            n = 0;
    uint32_t       blk_end[GGML_CUDA_MMVQ_MULTI_MAX] = {};
    const uint4 *  w_qs[GGML_CUDA_MMVQ_MULTI_MAX]    = {};
    const _Float16 * w_sc[GGML_CUDA_MMVQ_MULTI_MAX]  = {};
    float *        dst[GGML_CUDA_MMVQ_MULTI_MAX]     = {};
    int            N[GGML_CUDA_MMVQ_MULTI_MAX]       = {};
    size_t         y_stride[GGML_CUDA_MMVQ_MULTI_MAX]= {};
};

template <int T>
static __global__ void __launch_bounds__(128, 2)
k_q8_planar_multi_f32(
        const q8_planar_multi_args args,
        const float4 * __restrict__ X,
        const int n_blks,
        const size_t x_stride4) {
    const uint32_t bid = (uint32_t) blockIdx.x;
    int m = 0;
    uint32_t base = 0;
    while (m + 1 < args.n && bid >= args.blk_end[m]) {
        base = args.blk_end[m];
        ++m;
    }
    const int wave = (int) threadIdx.x >> 5;
    const int row  = (int) (bid - base) * 4 + wave;
    if (row >= args.N[m]) {
        return;
    }
    q8_planar_row_f32<T>(
            args.w_qs[m] + (size_t) row * (size_t) n_blks * 2,
            args.w_sc[m] + (size_t) row * (size_t) n_blks,
            X, args.dst[m], row, n_blks, x_stride4, args.y_stride[m]);
}

// Prefill (T >= 9 on RDNA3/4): On-the-fly planar Q8_0 -> LDS FP16 WMMA GEMM (BM=128, BN=256, BK=64).
// Eliminates k_dense_f16_weight pre-dequantization pass and requires ZERO weight scratch memory.
static __global__ void __launch_bounds__(256)
k_dense_f16_q8_planar(
        const char * __restrict__ X,
        const uint4 * __restrict__ W_qs,
        const _Float16 * __restrict__ W_sc,
        float * __restrict__ Y,
        const int M, const int N, const int K,
        const size_t ldy, const size_t nbx) {
    __shared__ __align__(16) _Float16 sA[BM][LDK];
    __shared__ __align__(16) _Float16 sB[BN][LDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
#if defined(DENSE_F16_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16   = lane & 15, hi = lane >> 4;
    const int wm    = wave & 1,  wn = wave >> 1;
    const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN, b = blockIdx.x;
    const int group = b / (GM * num_n), first_m = group * GM, gsize = min(GM, num_m - first_m);
    const int m0    = (first_m + (b % (GM * num_n)) % gsize) * BM;
    const int n0    = ((b % (GM * num_n)) / gsize) * BN;

    // A loader: 32 rows/pass x 8 values/thread (4 passes = 128 rows)
    const int sr = tid >> 3, sq = tid & 7;
    // B loader: 64 rows/pass x 16 int8 values/thread via 16B uint4 (4 passes = 256 rows)
    const int br_ld = tid >> 2, bq = tid & 3;
    const size_t K16 = (size_t) (K >> 4);
    const size_t K32 = (size_t) (K >> 5);

    const auto ldA = [&](const int k0, const int r) -> u4 {
        const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{pack(a.x, a.y), pack(a.z, a.w), pack(c.x, c.y), pack(c.z, c.w)};
    };

    const int row_b0 = min(n0 + br_ld +   0, N - 1);
    const int row_b1 = min(n0 + br_ld +  64, N - 1);
    const int row_b2 = min(n0 + br_ld + 128, N - 1);
    const int row_b3 = min(n0 + br_ld + 192, N - 1);

    u4 ra0, ra1, ra2, ra3;
    uint4 qb0, qb1, qb2, qb3;
    _Float16 sb0, sb1, sb2, sb3;

    const auto load = [&](const int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const size_t k16 = (size_t) (k0 >> 4) + (size_t) bq;
        const size_t k32 = (size_t) (k0 >> 5) + (size_t) (bq >> 1);
        qb0 = W_qs[(size_t) row_b0 * K16 + k16]; sb0 = W_sc[(size_t) row_b0 * K32 + k32];
        qb1 = W_qs[(size_t) row_b1 * K16 + k16]; sb1 = W_sc[(size_t) row_b1 * K32 + k32];
        qb2 = W_qs[(size_t) row_b2 * K16 + k16]; sb2 = W_sc[(size_t) row_b2 * K32 + k32];
        qb3 = W_qs[(size_t) row_b3 * K16 + k16]; sb3 = W_sc[(size_t) row_b3 * K32 + k32];
    };

    const auto store_b_row = [&](const int srow, const uint4 q, const _Float16 sc) {
        const v2h sc2   = { sc, sc };
        const v2h bias2 = { (_Float16) -1152.0f, (_Float16) -1152.0f };
        u4 o0, o1;
#if defined(DENSE_F16_DEVICE)
        auto dec4 = [&](const uint32_t w, uint32_t & r0, uint32_t & r1) {
            const uint32_t u = w ^ 0x80808080u;
            const v2h h0 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u)) + bias2) * sc2;
            const v2h h1 = (__builtin_bit_cast(v2h, __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u)) + bias2) * sc2;
            r0 = __builtin_bit_cast(uint32_t, h0);
            r1 = __builtin_bit_cast(uint32_t, h1);
        };
#else
        const float d = (float) sc;
        auto dec4 = [&](const uint32_t w, uint32_t & r0, uint32_t & r1) {
            r0 = pack(d * (float) (int8_t) (w & 0xFFu),         d * (float) (int8_t) ((w >> 8) & 0xFFu));
            r1 = pack(d * (float) (int8_t) ((w >> 16) & 0xFFu), d * (float) (int8_t) ((w >> 24) & 0xFFu));
        };
#endif
        dec4(q.x, o0.x, o0.y);
        dec4(q.y, o0.z, o0.w);
        dec4(q.z, o1.x, o1.y);
        dec4(q.w, o1.z, o1.w);
        *(u4 *) &sB[srow][16 * bq + 0] = o0;
        *(u4 *) &sB[srow][16 * bq + 8] = o1;
    };

    const auto store = [&]() {
        *(u4 *) &sA[sr +  0][8 * sq] = ra0;
        *(u4 *) &sA[sr + 32][8 * sq] = ra1;
        *(u4 *) &sA[sr + 64][8 * sq] = ra2;
        *(u4 *) &sA[sr + 96][8 * sq] = ra3;
        store_b_row(br_ld +   0, qb0, sb0);
        store_b_row(br_ld +  64, qb1, sb1);
        store_b_row(br_ld + 128, qb2, sb2);
        store_b_row(br_ld + 192, qb3, sb3);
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
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            load(k0 + BK);
        }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const vfrag a0 = frag(&sA[ar][ks], hi),      a1 = frag(&sA[ar + 16][ks], hi);
            const vfrag a2 = frag(&sA[ar + 32][ks], hi), a3 = frag(&sA[ar + 48][ks], hi);
            const vfrag b0 = frag(&sB[br][ks], hi),      b1 = frag(&sB[br + 16][ks], hi);
            const vfrag b2 = frag(&sB[br + 32][ks], hi), b3 = frag(&sB[br + 48][ks], hi);
#define Q8P_ROW(i, a)                 \
    acc[i][0] = wmma(a, b0, acc[i][0]); \
    acc[i][1] = wmma(a, b1, acc[i][1]); \
    acc[i][2] = wmma(a, b2, acc[i][2]); \
    acc[i][3] = wmma(a, b3, acc[i][3]);
            Q8P_ROW(0, a0) Q8P_ROW(1, a1) Q8P_ROW(2, a2) Q8P_ROW(3, a3)
#undef Q8P_ROW
#if defined(DENSE_F16_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(DENSE_F16_GFX12)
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
#if defined(DENSE_F16_GFX12)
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

struct q8_planar_dev_cache {
    std::mutex mu;
    std::unordered_map<const void *, ggml_cuda_q8_planar_info> map;
    std::unordered_set<const void *> rejected;
};

static q8_planar_dev_cache g_q8_planar_cache[GGML_CUDA_MAX_DEVICES];

} // namespace
#endif // defined(GGML_USE_HIP)

// the bytes of scratch a product needs at least: 256 weight rows in FP16
size_t ggml_cuda_dense_f16_min_bytes(const ggml_tensor * src0) {
    return (size_t) std::min<int64_t>(src0->ne[1], 256)*src0->ne[0]*sizeof(half);
}

#if defined(DENSE_F16_HIP)
// FP16-activation WMMA kernels cannot represent values outside ±65,504 or honor F32-only src1 constraints.
// Respect ggml_prec_set_acc (op_params[0]: e.g. Pixtral / Muse-Glimmer ViT GGML_PREC_BF16, GGML_PREC_F32)
// and ggml_prec_set_src (op_params[3]: GGML_PREC_F32 / GGML_PREC_BF16).
static inline bool dense_f16_prec_ok(const ggml_tensor * dst) {
    const ggml_prec acc = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    return (acc == GGML_PREC_DEFAULT || acc == GGML_PREC_F16) &&
           (src == GGML_PREC_DEFAULT || src == GGML_PREC_F16);
}
#endif

// a 2D Q8_0 weight against the F32 rows of a prompt batch, on RDNA3
bool ggml_cuda_dense_f16_applies(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
#if defined(DENSE_F16_HIP)
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_DENSE_F16", true);
    if (!on || !dst || !dense_f16_prec_ok(dst)) {
        return false;
    }
    GGML_DEV_ENV_INT64(min_rows, "GGML_CUDA_DENSE_F16_MIN_ROWS", 512);
    // BF16 weights (the MoE router, the indexer's projections): any width, in place of hipBLAS, whose calls each wait
    // ~1.6 ms on the host after converting the activation to BF16 (72 a ubatch); GGML_CUDA_DENSE_F16_BF16=0: hipBLAS
    GGML_DEV_ENV_BOOL(bf16, "GGML_CUDA_DENSE_F16_BF16", true);
    // Q8_0 rows at a stride above their size too (a view of some of each row's blocks: the halves of the MTP draft's
    // eh_proj, LLAMA_MTP_PF & 2), which the weight's conversion reads row by row
    const bool w_ok = src0->type == GGML_TYPE_Q8_0 ? src0->ne[1] >= min_rows && src0->nb[0] == ggml_type_size(GGML_TYPE_Q8_0) &&
                                                     src0->nb[1] >= ggml_row_size(GGML_TYPE_Q8_0, src0->ne[0]) &&
                                                     src0->nb[1] % 2 == 0 && (uintptr_t) src0->data % 2 == 0 :
                      src0->type == GGML_TYPE_BF16 ? bf16 && src0->ne[1] >= 64 && src0->nb[1] == (size_t) src0->ne[0]*sizeof(uint16_t) &&
                                                     src0->nb[0] == sizeof(uint16_t) : false;
    GGML_DEV_ENV_INT64(min_tok, "GGML_CUDA_DENSE_F16_MIN_TOKENS", 512);
    return on && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && w_ok && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % BK == 0 && src1->ne[1] >= min_tok && src1->ne[0] == src0->ne[0] &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        src0->ne[1] < (1 << 30) && src1->ne[1] < (1 << 30);
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst);
    return false;
#endif // defined(DENSE_F16_HIP)
}

// a 2D Q8_0 (or BF16) weight of any number of rows against the FP16 image of a prompt batch's activation (the hyper-connections'
// down, 320 rows x 10240: 4.05 ms at 32768 tokens on the standalone bench, where MMQ on the q8_1 image takes 4.8 - 5.0)
bool ggml_cuda_dense_f16_image_applies(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
#if defined(DENSE_F16_HIP)
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_DENSE_F16", true);
    if (!on || !dst || !dense_f16_prec_ok(dst)) {
        return false;
    }
    // or a BF16 one, contiguous (Qwen4-35B-A3B's hc_ffn_down, 256 rows x 8192)
    const bool w_ok = src0->type == GGML_TYPE_Q8_0 ? src0->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, src0->ne[0]) :
                      src0->type == GGML_TYPE_BF16 && src0->nb[0] == sizeof(uint16_t) && src0->nb[1] == (size_t) src0->ne[0]*sizeof(uint16_t);
    return on && (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) && w_ok &&
        dst->type == GGML_TYPE_F32 && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % BK == 0 && src1->ne[1] >= 512 && src1->ne[0] == src0->ne[0] &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 && src0->ne[1] < (1 << 30) && src1->ne[1] < (1 << 30);
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst);
    return false;
#endif // defined(DENSE_F16_HIP)
}

// whether the product that reads a hyper-connection's streams with their scales (k_dense_f16_sc, the res of
// ggml_cuda_dense_f16) keeps its accumulators in registers with the compiler that built it: ROCm 7.2.4's (Clang 22)
// spills them, 984 / 1 228 bytes of scratch a lane, the kernel 3.7x slower than its ROCm 10.2 build and the down of the
// normalized streams' FP16 image faster (#163: a 52k-token prompt 2 704 -> 3 158 t/s). Read once from the code object
bool ggml_cuda_dense_f16_res_ok() {
#if defined(DENSE_F16_HIP)
    static const bool ok = [] {
        cudaFuncAttributes a, b;
        if (cudaFuncGetAttributes(&a, (const void *) k_dense_f16_sc<false>) != cudaSuccess ||
                cudaFuncGetAttributes(&b, (const void *) k_dense_f16_sc<true>) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (a.localSizeBytes > 0 || b.localSizeBytes > 0) {
            GGML_LOG_INFO("%s: the hyper-connections' stream read spills with this compiler (%zu / %zu bytes of scratch a lane): "
                    "their FP16 image instead (GGML_CUDA_HC_DOWN_RES=1 forces it)\n", "ggml_cuda_dense_f16_res_ok", (size_t) a.localSizeBytes,
                    (size_t) b.localSizeBytes);
            return false;
        }
        return true;
    }();
    return ok;
#else
    return true;   // the read is never taken there (ggml_cuda_dense_f16_image_applies)
#endif // defined(DENSE_F16_HIP)
}

// the product; w16: scratch of w16_bytes >= ggml_cuda_dense_f16_min_bytes, aligned to 16 bytes, free until the kernels ran
// x16: the activation as FP16 rows of K values, contiguous and 16-byte aligned (an image its producer wrote), else nullptr
// res: the activation is not in memory: the streams a hyper-connection's norm read, its scales and its weights
// (ggml_cuda_dense_f16_res), the product of the normalized streams computed from them
void ggml_cuda_dense_f16(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, char * w16, const size_t w16_bytes,
        cudaStream_t stream, const void * x16, const ggml_cuda_dense_f16_res * res) {
#if defined(DENSE_F16_HIP)
    const int64_t K = src0->ne[0], N = src0->ne[1], T = src1->ne[1];
    int64_t rows = (int64_t) (w16_bytes/((size_t) K*sizeof(half)));
    rows = rows >= N ? N : rows/BN*BN;
    GGML_ASSERT(rows > 0);
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min(rows, N - r0);
        ggml_cuda_hc_repack_info hc_ri;
        if (src0->type == GGML_TYPE_Q8_0 && ggml_cuda_hc_repack_lookup(ggml_cuda_get_device(), src0->data, &hc_ri)) {
            ggml_cuda_hc_dequant_rows_f16(src0->data, hc_ri, r0, n, w16, stream, res ? res->wn : nullptr, WN_GAIN);
        } else if (src0->type == GGML_TYPE_BF16) {
            const unsigned wgrid = (unsigned) std::min<int64_t>((n*K + 255)/256, 8192);
            const uint16_t * wsrc = (const uint16_t *) ((const char *) src0->data + r0*src0->nb[1]);
            if (res) {
                k_dense_f16_weight_bf16<true><<<wgrid, 256, 0, stream>>>(wsrc, n*K, (_Float16 *) w16, res->wn, (int) K);
            } else {
                k_dense_f16_weight_bf16<false><<<wgrid, 256, 0, stream>>>(wsrc, n*K, (_Float16 *) w16, nullptr, (int) K);
            }
        } else {
            const int64_t nblk = n*(K/32);
            const unsigned wgrid = (unsigned) std::min<int64_t>((nblk + 255)/256, 8192);
            if (res) {
                k_dense_f16_weight<true><<<wgrid, 256, 0, stream>>>((const char *) src0->data + r0*src0->nb[1], src0->nb[1], (int) (K/32), n,
                    (_Float16 *) w16, res->wn);
            } else {
                k_dense_f16_weight<false><<<wgrid, 256, 0, stream>>>((const char *) src0->data + r0*src0->nb[1], src0->nb[1], (int) (K/32), n,
                    (_Float16 *) w16, nullptr);
            }
        }
        const unsigned grid = (unsigned) (((T + BM - 1)/BM)*((n + BN - 1)/BN));
        if (res) {
            if (res->x16) {
                k_dense_f16_sc<true><<<grid, 256, 0, stream>>>((const char *) res->x, (const _Float16 *) w16, (float *) dst->data + r0,
                    (int) T, (int) n, (int) K, dst->nb[1]/sizeof(float), res->tok_bytes, res->scales, res->ns, (int) (K/res->ns));
            } else {
                k_dense_f16_sc<false><<<grid, 256, 0, stream>>>((const char *) res->x, (const _Float16 *) w16, (float *) dst->data + r0,
                    (int) T, (int) n, (int) K, dst->nb[1]/sizeof(float), res->tok_bytes, res->scales, res->ns, (int) (K/res->ns));
            }
        } else if (x16) {
            k_dense_f16<true><<<grid, 256, 0, stream>>>((const char *) x16, (const _Float16 *) w16, (float *) dst->data + r0,
                (int) T, (int) n, (int) K, dst->nb[1]/sizeof(float), (size_t) K*sizeof(_Float16));
        } else {
            k_dense_f16<false><<<grid, 256, 0, stream>>>((const char *) src1->data, (const _Float16 *) w16, (float *) dst->data + r0,
                (int) T, (int) n, (int) K, dst->nb[1]/sizeof(float), src1->nb[1]);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(src0, src1, dst, w16, w16_bytes, stream, x16, res);
#endif // defined(DENSE_F16_HIP)
}

// WP 5.2 (GGML_CUDA_ROUTER_F16_PAIR=1): FP16-pair split WMMA for FP32 MoE router gates during prefill.
size_t ggml_cuda_router_f16_pair_min_bytes(const ggml_tensor * src0) {
    return (size_t) std::min<int64_t>(src0->ne[1], 128) * (size_t) src0->ne[0] * 2 * sizeof(half);
}

bool ggml_cuda_router_f16_pair_applies(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
#if defined(DENSE_F16_HIP)
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_ROUTER_F16_PAIR", false);
    if (!on || !dst || !dense_f16_prec_ok(dst)) {
        return false;
    }
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src0->ne[0] % BK == 0 && src0->ne[1] >= 16 && src0->ne[1] <= 1024 &&
        src1->ne[1] >= 32 && src1->ne[0] == src0->ne[0] &&
        src0->nb[0] == sizeof(float) && src0->nb[1] == (size_t) src0->ne[0] * sizeof(float) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        dst->nb[0] == sizeof(float) && dst->nb[1] % sizeof(float) == 0 &&
        src1->ne[1] < (1 << 30);
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst);
    return false;
#endif
}

void ggml_cuda_router_f16_pair_release(const int device, const void * base, const size_t size) {
#if defined(DENSE_F16_HIP)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !base || size == 0) {
        return;
    }
    auto & cache = g_router_pair_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    const uintptr_t b0 = (uintptr_t) base;
    const uintptr_t b1 = b0 + size;
    for (auto it = cache.map.begin(); it != cache.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= b0 && p < b1) {
            if (it->second.d_pair) {
                (void) cudaFree(it->second.d_pair);
            }
            it = cache.map.erase(it);
        } else {
            ++it;
        }
    }
#else
    GGML_UNUSED_VARS(device, base, size);
#endif
}

void ggml_cuda_router_f16_pair(const int device, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        char * scratch, const size_t scratch_bytes, cudaStream_t stream) {
#if defined(DENSE_F16_HIP)
    const int64_t K = src0->ne[0], N = src0->ne[1], T = src1->ne[1];
    static const bool use_cache = getenv("GGML_CUDA_ROUTER_F16_PAIR_CACHE") && atoi(getenv("GGML_CUDA_ROUTER_F16_PAIR_CACHE")) != 0;

    // Optional lazy per-device cached split when explicitly enabled and not capturing a stream graph.
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
    if (use_cache && !is_capturing && device >= 0 && device < GGML_CUDA_MAX_DEVICES &&
            src0->buffer && !ggml_backend_buffer_is_host(src0->buffer)) {
        auto & cache = g_router_pair_cache[device];
        _Float16 * d_pair = nullptr;
        bool need_fill = false;
        {
            std::lock_guard<std::mutex> lk(cache.mu);
            auto it = cache.map.find(src0->data);
            if (it != cache.map.end() && it->second.N == N && it->second.K == K) {
                d_pair = it->second.d_pair;
            } else {
                const size_t bytes = (size_t) N * (size_t) K * 2 * sizeof(_Float16);
                void * ptr = nullptr;
                if (cudaMalloc(&ptr, bytes) == cudaSuccess) {
                    if (it != cache.map.end() && it->second.d_pair) {
                        (void) cudaFree(it->second.d_pair);
                    }
                    d_pair = (_Float16 *) ptr;
                    cache.map[src0->data] = router_f16_pair_entry{d_pair, N, K};
                    need_fill = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        if (d_pair) {
            _Float16 * w_hi = d_pair;
            _Float16 * w_lo = d_pair + (size_t) N * K;
            if (need_fill) {
                const int64_t n_elems = N * K;
                const unsigned sgrid = (unsigned) std::min<int64_t>((n_elems + 255) / 256, 8192);
                k_dense_f16_split_f32_pair<<<sgrid, 256, 0, stream>>>((const float *) src0->data, n_elems, w_hi, w_lo);
            }
            const unsigned grid = (unsigned) (((T + BM - 1) / BM) * ((N + BN_PAIR - 1) / BN_PAIR));
            k_dense_f16_pair_router<<<grid, 256, 0, stream>>>(
                    (const char *) src1->data, w_hi, w_lo, (float *) dst->data,
                    (int) T, (int) N, (int) K, dst->nb[1] / sizeof(float), src1->nb[1]);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    // Default zero-VRAM sliced scratch path (~9 us split for 512x3072, 100% HIP-graph safe).
    int64_t rows = (int64_t) (scratch_bytes / ((size_t) K * 2 * sizeof(_Float16)));
    rows = rows >= N ? N : (rows / BN_PAIR) * BN_PAIR;
    GGML_ASSERT(rows > 0);
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min(rows, N - r0);
        _Float16 * w_hi = (_Float16 *) scratch;
        _Float16 * w_lo = w_hi + (size_t) n * K;
        const int64_t n_elems = n * K;
        const unsigned sgrid = (unsigned) std::min<int64_t>((n_elems + 255) / 256, 8192);
        k_dense_f16_split_f32_pair<<<sgrid, 256, 0, stream>>>((const float *) src0->data + r0 * K, n_elems, w_hi, w_lo);
        const unsigned grid = (unsigned) (((T + BM - 1) / BM) * ((n + BN_PAIR - 1) / BN_PAIR));
        k_dense_f16_pair_router<<<grid, 256, 0, stream>>>(
                (const char *) src1->data, w_hi, w_lo, (float *) dst->data + r0,
                (int) T, (int) n, (int) K, dst->nb[1] / sizeof(float), src1->nb[1]);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(device, src0, src1, dst, scratch, scratch_bytes, stream);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Tier 2A Host Dispatch & Lifecycle (GGML_CUDA_Q8_PLANAR=1)
// ---------------------------------------------------------------------------------------------------------------------

bool ggml_cuda_q8_planar_enabled() {
#if defined(DENSE_F16_HIP)
    static const bool on = getenv("GGML_CUDA_Q8_PLANAR") && atoi(getenv("GGML_CUDA_Q8_PLANAR")) != 0;
    return on;
#else
    return false;
#endif
}

bool ggml_cuda_q8_planar_lookup(const int device, const void * data, ggml_cuda_q8_planar_info * out) {
#if defined(DENSE_F16_HIP)
    if (!ggml_cuda_q8_planar_enabled() || device < 0 || device >= GGML_CUDA_MAX_DEVICES || !data) {
        return false;
    }
    auto & cache = g_q8_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    auto it = cache.map.find(data);
    if (it == cache.map.end()) {
        return false;
    }
    if (out) {
        *out = it->second;
    }
    return true;
#else
    GGML_UNUSED_VARS(device, data, out);
    return false;
#endif
}

void ggml_cuda_q8_planar_release(const int device, const void * base, const size_t size) {
#if defined(DENSE_F16_HIP)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !base || size == 0) {
        return;
    }
    auto & cache = g_q8_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    const uintptr_t b0 = (uintptr_t) base;
    const uintptr_t b1 = b0 + size;
    for (auto it = cache.map.begin(); it != cache.map.end(); ) {
        const uintptr_t p = (uintptr_t) it->first;
        if (p >= b0 && p < b1) {
            it = cache.map.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = cache.rejected.begin(); it != cache.rejected.end(); ) {
        const uintptr_t p = (uintptr_t) *it;
        if (p >= b0 && p < b1) {
            it = cache.rejected.erase(it);
        } else {
            ++it;
        }
    }
#else
    GGML_UNUSED_VARS(device, base, size);
#endif
}

void ggml_cuda_q8_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if defined(DENSE_F16_HIP)
    if (!ggml_cuda_q8_planar_enabled() || !cgraph || ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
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

    static const size_t max_bytes = []() -> size_t {
        const char * e = getenv("GGML_CUDA_Q8_PLANAR_MAX_MB");
        const long long mb = (e && *e) ? atoll(e) : 128;
        return mb > 0 ? (size_t) mb * 1024u * 1024u : (size_t) 128u * 1024u * 1024u;
    }();

    // First pass: collect any Q8_0 weights that are viewed, consumed by Qwen4 HC (DSV4_HC_PRE / PREC_F16),
    // or consumed by non-MUL_MAT / non-default-prec ops.
    std::unordered_set<const void *> forbidden;
    std::vector<const ggml_tensor *> candidates;
    std::unordered_set<const void *> cand_seen;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) {
            continue;
        }
        if (n->op == GGML_OP_DSV4_HC_PRE) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = n->src[s];
                if (src && src->op == GGML_OP_MUL_MAT && src->src[0] && src->src[0]->type == GGML_TYPE_Q8_0 && src->src[0]->data) {
                    forbidden.insert(src->src[0]->data);
                }
            }
        }
        if (n->view_src && n->view_src->type == GGML_TYPE_Q8_0 && n->view_src->data) {
            forbidden.insert(n->view_src->data);
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) {
                continue;
            }
            if (src->view_src && src->view_src->type == GGML_TYPE_Q8_0 && src->view_src->data) {
                forbidden.insert(src->view_src->data);
            }
            if (src->type == GGML_TYPE_Q8_0 && src->data) {
                const bool is_standard_mm_w = (n->op == GGML_OP_MUL_MAT && s == 0 &&
                        n->src[1] && n->src[1]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 &&
                        dense_f16_prec_ok(n) &&
                        src->ne[2] == 1 && src->ne[3] == 1 &&
                        n->src[1]->ne[2] == 1 && n->src[1]->ne[3] == 1);
                if (!is_standard_mm_w) {
                    forbidden.insert(src->data);
                }
            }
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[0]->type == GGML_TYPE_Q8_0) {
            const ggml_tensor * w = n->src[0];
            if (w->op == GGML_OP_NONE && w->view_src == nullptr && w->data &&
                    w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                    ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    w->ne[2] == 1 && w->ne[3] == 1 &&
                    w->ne[0] >= 64 && (w->ne[0] % 64) == 0 && w->ne[1] >= 64 &&
                    w->nb[0] == sizeof(block_q8_0) && w->nb[1] == ggml_row_size(GGML_TYPE_Q8_0, w->ne[0]) &&
                    ((uintptr_t) w->data % 16) == 0 &&
                    ggml_nbytes(w) <= max_bytes &&
                    !ggml_cuda_hc_repack_lookup(ctx.device, w->data, nullptr) &&
                    !ggml_cuda_head_prune_planar(w) &&
                    std::strstr(w->name, "embd") == nullptr &&
                    std::strcmp(w->name, "output.weight") != 0 &&
                    std::strstr(w->name, "output_head") == nullptr &&
                    std::strstr(w->name, "eh_proj") == nullptr &&
                    std::strstr(w->name, "hc_") == nullptr) {
                if (cand_seen.insert(w->data).second) {
                    candidates.push_back(w);
                }
            }
        }
    }

    if (candidates.empty()) {
        return;
    }

    auto & cache = g_q8_planar_cache[ctx.device];
    std::vector<const ggml_tensor *> to_convert;
    size_t max_tmp_bytes = 0;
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
            to_convert.push_back(w);
            max_tmp_bytes = std::max(max_tmp_bytes, ggml_nbytes(w));
        }
    }

    if (to_convert.empty()) {
        return;
    }

    ggml_cuda_pool_alloc<char> tmp(ctx.pool(), max_tmp_bytes);
    size_t total_bytes = 0;
    for (const ggml_tensor * w : to_convert) {
        const int64_t K      = w->ne[0];
        const int64_t N      = w->ne[1];
        const int64_t n_blks = K / QK8_0;
        const size_t  bytes  = ggml_nbytes(w);
        int8_t *   dst_qs = (int8_t *) tmp.get();
        _Float16 * dst_sc = (_Float16 *) (tmp.get() + (size_t) N * (size_t) K);
        const unsigned grid = (unsigned) std::min<int64_t>((N * n_blks + 255) / 256, 8192);
        k_q8_0_to_planar<<<grid, 256, 0, stream>>>((const char *) w->data, dst_qs, dst_sc, N, n_blks);
        CUDA_CHECK(cudaMemcpyAsync(w->data, tmp.get(), bytes, cudaMemcpyDeviceToDevice, stream));
        total_bytes += bytes;
    }
    CUDA_CHECK(cudaGetLastError());
    // One-time sync ensures converted weights are visible to every stream/context on this device.
    CUDA_CHECK(cudaStreamSynchronize(stream));

    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const ggml_tensor * w : to_convert) {
            cache.map[w->data] = ggml_cuda_q8_planar_info{ w->ne[0], w->ne[1] };
        }
    }
    GGML_LOG_INFO("[q8-planar] dev=%d converted %zu Q8_0 weight tensors in-place (%.1f MiB, 0 extra VRAM)\n",
            ctx.device, to_convert.size(), (double) total_bytes / (1024.0 * 1024.0));
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

bool ggml_cuda_q8_planar_decode_applies(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q8_planar_info & info) {
#if defined(DENSE_F16_HIP)
    return src0 && src1 && dst &&
        src0->ne[0] == info.K && src0->ne[1] == info.N &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] >= 1 && src1->ne[1] <= 8 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1;
#else
    GGML_UNUSED_VARS(src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q8_planar_decode_f32(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q8_planar_info & info) {
#if defined(DENSE_F16_HIP)
    const int N      = (int) info.N;
    const int n_blks = (int) (info.K / QK8_0);
    const int T      = (int) src1->ne[1];
    const uint4 *    W_qs = (const uint4 *) src0->data;
    const _Float16 * W_sc = (const _Float16 *) ((const char *) src0->data + (size_t) info.N * (size_t) info.K);
    const float4 *   X    = (const float4 *) src1->data;
    float *          Y    = (float *) dst->data;
    const size_t x_stride4 = src1->nb[1] / sizeof(float4);
    const size_t y_stride  = dst->nb[1] / sizeof(float);
    const unsigned grid    = (unsigned) ((N + 3) / 4);
    switch (T) {
        case 1: k_q8_planar_f32<1><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 2: k_q8_planar_f32<2><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 3: k_q8_planar_f32<3><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 4: k_q8_planar_f32<4><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 5: k_q8_planar_f32<5><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 6: k_q8_planar_f32<6><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 7: k_q8_planar_f32<7><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        case 8: k_q8_planar_f32<8><<<grid, 128, 0, stream>>>(W_qs, W_sc, X, Y, N, n_blks, x_stride4, y_stride); break;
        default: GGML_ABORT("unsupported T in ggml_cuda_q8_planar_decode_f32");
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src0, src1, dst, info);
#endif
}

void ggml_cuda_q8_planar_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0,
        ggml_tensor * const * dst, const int n, const ggml_tensor * src1) {
#if defined(DENSE_F16_HIP)
    GGML_ASSERT(n >= 2 && n <= GGML_CUDA_MMVQ_MULTI_MAX);
    const int64_t K      = src0[0]->ne[0];
    const int     n_blks = (int) (K / QK8_0);
    const int     T      = (int) src1->ne[1];
    q8_planar_multi_args args{};
    args.n = n;
    uint32_t total_blocks = 0;
    for (int m = 0; m < n; ++m) {
        const int64_t N = src0[m]->ne[1];
        total_blocks += (uint32_t) ((N + 3) / 4);
        args.blk_end[m]  = total_blocks;
        args.w_qs[m]     = (const uint4 *) src0[m]->data;
        args.w_sc[m]     = (const _Float16 *) ((const char *) src0[m]->data + (size_t) N * (size_t) K);
        args.dst[m]      = (float *) dst[m]->data;
        args.N[m]        = (int) N;
        args.y_stride[m] = dst[m]->nb[1] / sizeof(float);
    }
    const float4 * X       = (const float4 *) src1->data;
    const size_t x_stride4 = src1->nb[1] / sizeof(float4);
    cudaStream_t stream    = ctx.stream();
    switch (T) {
        case 1: k_q8_planar_multi_f32<1><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 2: k_q8_planar_multi_f32<2><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 3: k_q8_planar_multi_f32<3><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 4: k_q8_planar_multi_f32<4><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 5: k_q8_planar_multi_f32<5><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 6: k_q8_planar_multi_f32<6><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 7: k_q8_planar_multi_f32<7><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        case 8: k_q8_planar_multi_f32<8><<<total_blocks, 128, 0, stream>>>(args, X, n_blks, x_stride4); break;
        default: GGML_ABORT("unsupported T in ggml_cuda_q8_planar_multi_f32");
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, dst, n, src1);
#endif
}

bool ggml_cuda_q8_planar_prefill_applies(
        const int cc, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * dst, const ggml_cuda_q8_planar_info & info) {
#if defined(DENSE_F16_HIP)
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0 && src1 && dst && dense_f16_prec_ok(dst) &&
        src0->ne[0] == info.K && src0->ne[1] == info.N && (info.K % BK) == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] >= 9 && src1->ne[1] < (1 << 30) &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] && dst->ne[2] == 1 && dst->ne[3] == 1;
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q8_planar_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q8_planar_info & info) {
#if defined(DENSE_F16_HIP)
    const int M = (int) src1->ne[1];
    const int N = (int) info.N;
    const int K = (int) info.K;
    const uint4 *    W_qs = (const uint4 *) src0->data;
    const _Float16 * W_sc = (const _Float16 *) ((const char *) src0->data + (size_t) info.N * (size_t) info.K);
    const unsigned grid   = (unsigned) (((M + BM - 1) / BM) * ((N + BN - 1) / BN));
    k_dense_f16_q8_planar<<<grid, 256, 0, stream>>>(
            (const char *) src1->data, W_qs, W_sc, (float *) dst->data,
            M, N, K, dst->nb[1] / sizeof(float), src1->nb[1]);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src0, src1, dst, info);
#endif
}

void ggml_cuda_q8_planar_dequant_f16(
        cudaStream_t stream, const void * data, const ggml_cuda_q8_planar_info & info, void * out_f16) {
#if defined(DENSE_F16_HIP)
    const int64_t total_blks = info.N * (info.K / QK8_0);
    const uint4 *    W_qs = (const uint4 *) data;
    const _Float16 * W_sc = (const _Float16 *) ((const char *) data + (size_t) info.N * (size_t) info.K);
    const unsigned grid   = (unsigned) std::min<int64_t>((total_blks + 255) / 256, 8192);
    k_q8_planar_dequant_f16<<<grid, 256, 0, stream>>>(W_qs, W_sc, (_Float16 *) out_f16, total_blks);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, data, info, out_f16);
#endif
}
