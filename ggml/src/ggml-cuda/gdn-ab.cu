// The gated delta net's gate products of a prompt batch (Qwen4-35B-A3B's ssm_beta and ssm_alpha, BF16 [K][32] each) in one
// kernel on RDNA3: the kernel and the measurements in gdn-ab-kernel.cuh.

#include "gdn-ab.cuh"

#if defined(GGML_USE_HIP)
#include "gdn-ab-kernel.cuh"
#endif

#if defined(GGML_USE_HIP)
// Decode/short-batch fused ssm_beta + ssm_alpha for 1 <= T < 512 (zero LDS, 1 Wave32 per row, FP32 accumulate).
// Grid ((nrows_b + nrows_a + 7) / 8, T), 256 threads: rows 0..nrows_b-1 -> Wb, nrows_b..nrows_b+nrows_a-1 -> Wa.
// When APPLY_GATES is true, fuses sigmoid(beta) and optional clamp(softplus(alpha + dt_b) * ssm_a) in epilogue.
template <bool APPLY_GATES>
static __global__ void __launch_bounds__(256) k_gdn_ab_decode(
        const char * __restrict__ X, const size_t nbx,
        const uint16_t * __restrict__ Wb, const uint16_t * __restrict__ Wa,
        float * __restrict__ Yb, float * __restrict__ Ya,
        const size_t ldb, const size_t lda, const int T, const int K,
        const int nrows_b, const int nrows_a,
        const float * __restrict__ dt_b, const float * __restrict__ ssm_a,
        const float clamp_min, const float clamp_max, const bool apply_clamp) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wave;
    const int t    = blockIdx.y;
    if (t >= T || row >= nrows_b + nrows_a) {
        return;
    }
    const bool is_a = row >= nrows_b;
    const int  lrow = is_a ? (row - nrows_b) : row;
    const uint16_t * wr = (is_a ? Wa : Wb) + (size_t) lrow * K;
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
            if constexpr (APPLY_GATES) {
                float v = acc + dt_b[lrow];
                v = (v > 20.0f) ? v : logf(1.0f + expf(v));
                v *= ssm_a[lrow];
                if (apply_clamp) {
                    v = fminf(fmaxf(v, clamp_min), clamp_max);
                }
                acc = v;
            }
            Ya[(size_t) t * lda + lrow] = acc;
        } else {
            if constexpr (APPLY_GATES) {
                acc = 1.0f / (1.0f + expf(-acc));
            }
            Yb[(size_t) t * ldb + lrow] = acc;
        }
    }
}
#endif // defined(GGML_USE_HIP)

static __global__ void k_gdn_gates_general(
        const float * __restrict__ beta_in, const float * __restrict__ alpha_in,
        const float * __restrict__ dt_b, const float * __restrict__ ssm_a,
        float * __restrict__ beta_out, float * __restrict__ g_out,
        const int64_t nb, const int64_t na, const int64_t ha,
        const float clamp_min, const float clamp_max, const bool apply_clamp) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nb) {
        beta_out[i] = 1.0f / (1.0f + expf(-beta_in[i]));
    }
    if (i < na) {
        const int64_t h = i % ha;
        float v = alpha_in[i] + dt_b[h];
        v = (v > 20.0f) ? v : logf(1.0f + expf(v));
        v *= ssm_a[h];
        if (apply_clamp) {
            v = fminf(fmaxf(v, clamp_min), clamp_max);
        }
        g_out[i] = v;
    }
}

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
    const int64_t K = x->ne[0], T = x->ne[1];
    if (T < 512) {
        const int nrows_b = (int) beta->src[0]->ne[1];
        const int nrows_a = (int) alpha->src[0]->ne[1];
        const dim3 grid((unsigned) ((nrows_b + nrows_a + 7) / 8), (unsigned) T);
        k_gdn_ab_decode<false><<<grid, 256, 0, ctx.stream()>>>((const char *) x->data, x->nb[1],
            (const uint16_t *) beta->src[0]->data, (const uint16_t *) alpha->src[0]->data,
            (float *) beta->data, (float *) alpha->data,
            beta->nb[1]/sizeof(float), alpha->nb[1]/sizeof(float), (int) T, (int) K, nrows_b, nrows_a,
            nullptr, nullptr, 0.0f, 0.0f, false);
    } else {
        GGML_ASSERT(alpha->src[0]->ne[1] == beta->src[0]->ne[1]);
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

void ggml_cuda_gdn_ab_gated(ggml_backend_cuda_context & ctx,
        const ggml_tensor * beta_mm, const ggml_tensor * alpha_mm,
        ggml_tensor * beta_out, ggml_tensor * g_out,
        const ggml_tensor * dt_b, const ggml_tensor * ssm_a,
        float clamp_min, float clamp_max, bool apply_clamp) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * x = beta_mm->src[1];
    GGML_ASSERT(alpha_mm->src[1] == x);
    const int64_t K = x->ne[0], T = x->ne[1];
    GGML_ASSERT(T < 512);
    const int nrows_b = (int) beta_mm->src[0]->ne[1];
    const int nrows_a = (int) alpha_mm->src[0]->ne[1];
    const dim3 grid((unsigned) ((nrows_b + nrows_a + 7) / 8), (unsigned) T);
    k_gdn_ab_decode<true><<<grid, 256, 0, ctx.stream()>>>((const char *) x->data, x->nb[1],
        (const uint16_t *) beta_mm->src[0]->data, (const uint16_t *) alpha_mm->src[0]->data,
        (float *) beta_out->data, (float *) g_out->data,
        beta_out->nb[1]/sizeof(float), g_out->nb[1]/sizeof(float), (int) T, (int) K, nrows_b, nrows_a,
        (const float *) dt_b->data, (const float *) ssm_a->data, clamp_min, clamp_max, apply_clamp);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, beta_mm, alpha_mm, beta_out, g_out, dt_b, ssm_a, clamp_min, clamp_max, apply_clamp);
    GGML_ABORT("gdn_ab_gated: HIP only");
#endif // defined(GGML_USE_HIP)
}

void ggml_cuda_gdn_gates_general(ggml_backend_cuda_context & ctx,
        const ggml_tensor * beta_in, const ggml_tensor * alpha_in,
        const ggml_tensor * dt_b, const ggml_tensor * ssm_a,
        ggml_tensor * beta_out, ggml_tensor * g_out,
        float clamp_min, float clamp_max, bool apply_clamp) {
    const int64_t nb = ggml_nelements(beta_out);
    const int64_t na = ggml_nelements(g_out);
    const int64_t n  = nb > na ? nb : na;
    const int threads = 256;
    k_gdn_gates_general<<<(unsigned) ((n + threads - 1) / threads), threads, 0, ctx.stream()>>>(
        (const float *) beta_in->data, (const float *) alpha_in->data,
        (const float *) dt_b->data, (const float *) ssm_a->data,
        (float *) beta_out->data, (float *) g_out->data,
        nb, na, alpha_in->ne[0], clamp_min, clamp_max, apply_clamp);
    CUDA_CHECK(cudaGetLastError());
}
