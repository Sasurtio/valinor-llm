// The gated delta net's gate products of a prompt batch (Qwen4-35B-A3B's ssm_beta and ssm_alpha, BF16 [K][32] each) in one
// kernel on RDNA3: the kernel and the measurements in gdn-ab-kernel.cuh.

#include "gdn-ab.cuh"

#if defined(GGML_USE_HIP)
#include "gdn-ab-kernel.cuh"
#endif

#if defined(GGML_USE_HIP)
// Decode/short-batch fused ssm_beta + ssm_alpha for 1 <= T < 512 (zero LDS, 1 Wave32 per row, FP32 accumulate).
// Grid ((2 * nrows + 7) / 8, T), 256 threads: rows 0..nrows-1 -> Wb, nrows..2*nrows-1 -> Wa.
static __global__ void __launch_bounds__(256) k_gdn_ab_decode(
        const char * __restrict__ X, const size_t nbx,
        const uint16_t * __restrict__ Wb, const uint16_t * __restrict__ Wa,
        float * __restrict__ Yb, float * __restrict__ Ya,
        const size_t ldb, const size_t lda, const int T, const int K, const int nrows) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wave;
    const int t    = blockIdx.y;
    if (t >= T || row >= 2 * nrows) {
        return;
    }
    const bool is_a = row >= nrows;
    const uint16_t * wr = (is_a ? Wa + (size_t) (row - nrows) * K : Wb + (size_t) row * K);
    const float    * xr = (const float *) (X + (size_t) t * nbx);
    float acc = 0.0f;
    // Coalesced 4x BF16 / float4 loads per lane (K is a multiple of 4)
    const uint2  * wr2 = (const uint2 *)  wr;
    const float4 * xr4 = (const float4 *) xr;
    const int n4 = K >> 2;
    for (int i = lane; i < n4; i += 32) {
        const uint2  u = wr2[i];
        const float4 x = xr4[i];
        acc = fmaf(__uint_as_float(u.x << 16),          x.x, acc);
        acc = fmaf(__uint_as_float(u.x & 0xFFFF0000u),  x.y, acc);
        acc = fmaf(__uint_as_float(u.y << 16),          x.z, acc);
        acc = fmaf(__uint_as_float(u.y & 0xFFFF0000u),  x.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 32);
    }
    if (lane == 0) {
        if (is_a) {
            Ya[(size_t) t * lda + (row - nrows)] = acc;
        } else {
            Yb[(size_t) t * ldb + row] = acc;
        }
    }
}
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_gdn_ab_applies(const int cc, const ggml_tensor * mm) {
#if defined(GGML_USE_HIP)
    // GGML_CUDA_GDN_AB=0: the two products as before (hipBLASLt)
    static const bool on = !getenv("GGML_CUDA_GDN_AB") || atoi(getenv("GGML_CUDA_GDN_AB")) != 0;
    static const bool dec_on = !getenv("GGML_CUDA_GDN_AB_DECODE") || atoi(getenv("GGML_CUDA_GDN_AB_DECODE")) != 0;
    if (!on || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) || mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const int64_t K = w->ne[0];
    const int64_t T = x->ne[1];
    const bool shape_ok = T >= 512
        ? (w->ne[1] == gdn_ab::ROWS && K % (gdn_ab::KC*gdn_ab::PD) == 0)
        : (dec_on && T >= 1 && w->ne[1] >= 1 && w->ne[1] <= 64 && K % 4 == 0);
    return w->type == GGML_TYPE_BF16 && shape_ok && w->ne[2] == 1 && w->ne[3] == 1 &&
        w->nb[0] == sizeof(uint16_t) && w->nb[1] == (size_t) K*sizeof(uint16_t) && (uintptr_t) w->data % 16 == 0 &&
        x->type == GGML_TYPE_F32 && x->ne[0] == K && T < (1 << 30) && x->ne[2] == 1 && x->ne[3] == 1 &&
        x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (uintptr_t) x->data % 16 == 0 &&
        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm);
#else
    GGML_UNUSED_VARS(cc, mm);
    return false;
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_gdn_ab(ggml_backend_cuda_context & ctx, ggml_tensor * beta, ggml_tensor * alpha) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * x = beta->src[1];
    GGML_ASSERT(alpha->src[1] == x);
    GGML_ASSERT(alpha->src[0]->ne[1] == beta->src[0]->ne[1]);
    const int64_t K = x->ne[0], T = x->ne[1];
    if (T < 512) {
        const int nrows = (int) beta->src[0]->ne[1];
        const dim3 grid((unsigned) ((2 * nrows + 7) / 8), (unsigned) T);
        k_gdn_ab_decode<<<grid, 256, 0, ctx.stream()>>>((const char *) x->data, x->nb[1],
            (const uint16_t *) beta->src[0]->data, (const uint16_t *) alpha->src[0]->data, (float *) beta->data, (float *) alpha->data,
            beta->nb[1]/sizeof(float), alpha->nb[1]/sizeof(float), (int) T, (int) K, nrows);
    } else {
        const unsigned grid = (unsigned) ((T + gdn_ab::BT - 1)/gdn_ab::BT);
        gdn_ab::k_gdn_ab<<<grid, gdn_ab::NT, 0, ctx.stream()>>>((const char *) x->data, x->nb[1],
            (const uint16_t *) beta->src[0]->data, (const uint16_t *) alpha->src[0]->data, (float *) beta->data, (float *) alpha->data,
            beta->nb[1]/sizeof(float), alpha->nb[1]/sizeof(float), (int) T, (int) K);
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, beta, alpha);
    GGML_ABORT("gdn_ab: HIP only");
#endif // defined(GGML_USE_HIP)
}
