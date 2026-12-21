#include "common.cuh"
#include "dsv4-hc.cuh"
#include "convert.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// a thread per (column, token): grid x the column blocks, grid y the tokens (looped past the grid's limit)
template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int n_embd,
        int hc,
        int n_tokens,
        int sx0,
        int sx1,
        int64_t sx2,
        int sw0,
        int sw1,
        int64_t sw2,
        int sd0,
        int64_t sd1,
        float   scale,
        const ggml_cuda_img img) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        float sum = 0.0f;
        for (int ih = 0; ih < hc; ++ih) {
            const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
            float wv;
            if constexpr (gated) {
                wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
            } else {
                wv = weights[ih*sw0 + it*sw1];
            }
            sum += xv * wv;
        }

        dst[i0*sd0 + it*sd1] = scale * sum;
        if (img.p) {
            // the image of a contiguous dst (ggml_cuda_f16_image_target)
            img.store1((int64_t) it*n_embd + i0, scale * sum);   // q8_1: whole warps (n_embd % 32 == 0)
        }
    }
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
// a thread per (column, token) computes the column's hc streams, reading the residual's hc values once; the same
// arithmetic, in the same order, as one thread per output
constexpr int DSV4_HC_POST_MAX = 8;
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int n_embd,
        int hc,
        int n_tokens,
        int sx0,
        int64_t sx1,
        int sr0,
        int sr1,
        int64_t sr2,
        int sp0,
        int64_t sp1,
        int sc0,
        int sc1,
        int64_t sc2,
        int sd0,
        int sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i0 >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    for (int it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float xv = x[i0*sx0 + it*sx1];
        float r[DSV4_HC_POST_MAX];
        for (int isrc = 0; isrc < hc; ++isrc) {
            r[isrc] = residual[i0*sr0 + isrc*sr1 + it*sr2];
        }
        for (int idst = 0; idst < hc; ++idst) {
            float p = post[idst*sp0 + it*sp1];
            if constexpr (gated) {
                p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
            }

            float sum = xv * p;
            if constexpr (has_comb) {
                for (int isrc = 0; isrc < hc; ++isrc) {
                    sum += r[isrc] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += r[idst];
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        }
    }
}

// the gated hc_post (no comb) and the next half's rms_norm * w_norm in one pass (qwen4exp's prompt: hc_combine, then
// build_hc_pre's grouped norm of its result). A block per (stream, token) row with the vectorized rms_norm kernel's
// mapping (block_size threads, a float4 each) and reduction, and hc_post's arithmetic in its order: the two outputs are
// the bits of the two kernels, and the norm does not read the combined streams back. A thread reads its float4 of the
// residual before the block's barrier and writes its float4 of xn after it: xn may be the residual itself
template <int block_size>
static __global__ void dsv4_hc_post_norm_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * w_norm,
        float * dst,
        float * xn,
        int n_embd4,
        int n_tokens,
        int64_t sx1,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sw1,
        float gate_scale_in,
        float gate_scale_out,
        float eps,
        const ggml_cuda_img img) {
    ggml_cuda_pdl_lc();
    const int hc  = gridDim.x;
    const int c   = blockIdx.x;
    const int tid = threadIdx.x;
    const int ncols = 4*n_embd4;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        float p = post[c*sp0 + it*sp1];
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

        const int64_t row = (int64_t) it*hc + c;
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float tmp = 0.0f;
        if (tid < n_embd4) {
            const float4 xv = ((const float4 *) (x + it*sx1))[tid];
            const float4 rv = ((const float4 *) (residual + c*sr1 + it*sr2))[tid];
            float sum;
            sum = xv.x * p; sum += rv.x; y.x = sum;
            sum = xv.y * p; sum += rv.y; y.y = sum;
            sum = xv.z * p; sum += rv.z; y.z = sum;
            sum = xv.w * p; sum += rv.w; y.w = sum;
            ((float4 *) (dst + row*ncols))[tid] = y;
            tmp += y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / ncols + eps);

        if (tid < n_embd4) {
            float4 r = make_float4(scale*y.x, scale*y.y, scale*y.z, scale*y.w);
            const float4 m = ((const float4 *) (w_norm + c*sw1))[tid];
            r.x *= m.x;
            r.y *= m.y;
            r.z *= m.z;
            r.w *= m.w;
            ((float4 *) (xn + row*ncols))[tid] = r;
            if (img.p) {
                img.store4(row*ncols + 4*tid, r);   // q8_1: whole warps (ncols % 128 == 0, the caller's check)
            }
        }

        if constexpr (block_size > WARP_SIZE) {
            // s_sum is reused by the next token's reduction
            ggml_lds_barrier();
        }
    }
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_img img) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale, img);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(hc <= DSV4_HC_POST_MAX);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, (unsigned) std::min<int64_t>(n_tokens, 65535), 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

bool ggml_cuda_dsv4_hc_post_norm_supported(const ggml_tensor * post_node, const ggml_tensor * mul) {
    const ggml_tensor * x        = post_node->src[0];
    const ggml_tensor * residual = post_node->src[1];
    const ggml_tensor * w_norm   = mul->src[1];
    const int64_t n_embd = x->ne[0];
    if (n_embd % 4 != 0 || n_embd/4 > 1024 || post_node->src[3] != nullptr) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || w_norm->type != GGML_TYPE_F32 ||
            post_node->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    // the shapes of qwen4exp's hc tensors: block output [n_embd, nt], residual and both outputs [n_embd, hc, nt],
    // the norm weights [n_embd, hc]; rows contiguous and 16-byte aligned (the rms_norm kernel's vectorized path)
    const int64_t hc = residual->ne[1];
    const int64_t nt = residual->ne[2];
    if (x->ne[1] != nt || x->ne[2] != 1 || x->ne[3] != 1 || residual->ne[0] != n_embd || residual->ne[3] != 1 ||
            !ggml_are_same_shape(post_node, residual) || !ggml_are_same_shape(mul, residual) ||
            w_norm->ne[0] != n_embd || w_norm->ne[1] != hc || w_norm->ne[2] != 1 || w_norm->ne[3] != 1 || hc > 65535) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float) || w_norm->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(post_node) || !ggml_is_contiguous(mul)) {
        return false;
    }
    const auto aligned = [](const ggml_tensor * t, int dim) {
        return ((uintptr_t) t->data % 16) == 0 && (dim < 1 || t->nb[1] % 16 == 0) && (dim < 2 || t->nb[2] % 16 == 0);
    };
    return aligned(x, 1) && aligned(residual, 2) && aligned(w_norm, 1) && aligned(post_node, 0) && aligned(mul, 0);
}

void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post_node,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, const ggml_tensor * rms_norm,
        ggml_tensor * mul, const ggml_cuda_img img) {
    const ggml_tensor * x        = post_node->src[0];
    const ggml_tensor * residual = post_node->src[1];
    const ggml_tensor * post     = gate_scale_in->src[0];
    const ggml_tensor * w_norm   = mul->src[1];

    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int64_t n_embd4  = x->ne[0] / 4;
    const int64_t hc       = residual->ne[1];
    const int64_t n_tokens = residual->ne[2];

    const dim3 grid_dims((unsigned) hc, (unsigned) std::min<int64_t>(n_tokens, UINT16_MAX), 1);
    const float gate_in  = ggml_get_op_params_f32(gate_scale_in,  0);
    const float gate_out = ggml_get_op_params_f32(gate_scale_out, 0);

#define HC_POST_NORM_LAUNCH(BLOCK_SIZE) \
    do { \
        const ggml_cuda_kernel_launch_params launch_params(grid_dims, dim3(BLOCK_SIZE, 1, 1), \
                (BLOCK_SIZE) > WARP_SIZE ? 32 * sizeof(float) : 0, ctx.stream()); \
        ggml_cuda_kernel_launch(dsv4_hc_post_norm_f32<BLOCK_SIZE>, launch_params, \
            (const float *) x->data, (const float *) residual->data, (const float *) post->data, \
            (const float *) w_norm->data, (float *) post_node->data, (float *) mul->data, \
            (int) n_embd4, (int) n_tokens, \
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (residual->nb[1] / sizeof(float)), \
            (int64_t) (residual->nb[2] / sizeof(float)), \
            (int64_t) (post->nb[0] / sizeof(float)), (int64_t) (post->nb[1] / sizeof(float)), \
            (int64_t) (w_norm->nb[1] / sizeof(float)), gate_in, gate_out, eps, img); \
    } while (0)

    // the rms_norm dispatcher's block sizes for a row of n_embd4 float4 (rms_norm_f32_dispatch)
    if (n_embd4 <= 32) {
        HC_POST_NORM_LAUNCH(32);
    } else if (n_embd4 <= 128) {
        HC_POST_NORM_LAUNCH(128);
    } else if (n_embd4 <= 256) {
        HC_POST_NORM_LAUNCH(256);
    } else if (n_embd4 <= 512) {
        HC_POST_NORM_LAUNCH(512);
    } else {
        HC_POST_NORM_LAUNCH(1024);
    }
#undef HC_POST_NORM_LAUNCH
}

// ---------------------------------------------------------------------------------------------------------------------
// Static wide-residual hyper-connection read+rms_norm and write kernels (NemoChonk, S <= 8, fast path for S == 3)
// ---------------------------------------------------------------------------------------------------------------------

template <int S, int BLOCK_SIZE>
static __global__ void wres_read_rms_norm_f32(
        const float * __restrict__ weights,
        const float * __restrict__ streams,
        const float * __restrict__ norm_w,
        float * __restrict__ dst,
        const int D,
        const int64_t T,
        const float eps) {
    ggml_cuda_pdl_lc();
    extern __shared__ float s_sum[];
    const int tid = threadIdx.x;

    ggml_cuda_pdl_sync();

    float w[S];
#pragma unroll
    for (int k = 0; k < S; ++k) {
        w[k] = weights[k];
    }

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float * st = streams + t * (int64_t) D * S;
        float * out = dst + t * (int64_t) D;

        float sum_sq = 0.0f;
        if (D <= BLOCK_SIZE * 16) {
            float vals[16];
            int j = 0;
            for (int col = tid; col < D; col += BLOCK_SIZE, ++j) {
                const float * sp = st + (int64_t) col * S;
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < S; ++k) {
                    v = fmaf(w[k], sp[k], v);
                }
                vals[j] = v;
                sum_sq = fmaf(v, v, sum_sq);
            }
            sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq, s_sum);
            const float inv = rsqrtf(sum_sq / (float) D + eps);
            j = 0;
            for (int col = tid; col < D; col += BLOCK_SIZE, ++j) {
                out[col] = vals[j] * inv * norm_w[col];
            }
        } else {
            for (int col = tid; col < D; col += BLOCK_SIZE) {
                const float * sp = st + (int64_t) col * S;
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < S; ++k) {
                    v = fmaf(w[k], sp[k], v);
                }
                sum_sq = fmaf(v, v, sum_sq);
            }
            sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq, s_sum);
            const float inv = rsqrtf(sum_sq / (float) D + eps);
            for (int col = tid; col < D; col += BLOCK_SIZE) {
                const float * sp = st + (int64_t) col * S;
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < S; ++k) {
                    v = fmaf(w[k], sp[k], v);
                }
                out[col] = v * inv * norm_w[col];
            }
        }
        if constexpr (BLOCK_SIZE > WARP_SIZE) {
            ggml_lds_barrier();
        }
    }
}

// Vectorized S == 3 fast path: 4 columns = 3 coalesced float4 loads from streams + 1 float4 load from norm_w + 1 float4 store
template <int BLOCK_SIZE>
static __global__ void wres_read_rms_norm_s3_vec4_f32(
        const float * __restrict__ weights,
        const float * __restrict__ streams,
        const float * __restrict__ norm_w,
        float * __restrict__ dst,
        const int D4,
        const int64_t T,
        const float eps) {
    ggml_cuda_pdl_lc();
    extern __shared__ float s_sum[];
    const int tid = threadIdx.x;

    ggml_cuda_pdl_sync();

    const float w0 = weights[0];
    const float w1 = weights[1];
    const float w2 = weights[2];
    const int D = D4 * 4;
    const float4 * nw4 = (const float4 *) norm_w;

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float4 * st4 = (const float4 *) (streams + t * (int64_t) D * 3);
        float4 * out4 = (float4 *) (dst + t * (int64_t) D);

        float sum_sq = 0.0f;
        if (D4 <= BLOCK_SIZE * 4) {
            float4 vals[4];
            int j = 0;
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE, ++j) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                float4 v;
                v.x = fmaf(w0, a0.x, fmaf(w1, a0.y, w2 * a0.z));
                v.y = fmaf(w0, a0.w, fmaf(w1, a1.x, w2 * a1.y));
                v.z = fmaf(w0, a1.z, fmaf(w1, a1.w, w2 * a2.x));
                v.w = fmaf(w0, a2.y, fmaf(w1, a2.z, w2 * a2.w));
                vals[j] = v;
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
            sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq, s_sum);
            const float inv = rsqrtf(sum_sq / (float) D + eps);
            j = 0;
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE, ++j) {
                const float4 nw = nw4[c4];
                float4 r;
                r.x = vals[j].x * inv * nw.x;
                r.y = vals[j].y * inv * nw.y;
                r.z = vals[j].z * inv * nw.z;
                r.w = vals[j].w * inv * nw.w;
                out4[c4] = r;
            }
        } else {
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                const float vx = fmaf(w0, a0.x, fmaf(w1, a0.y, w2 * a0.z));
                const float vy = fmaf(w0, a0.w, fmaf(w1, a1.x, w2 * a1.y));
                const float vz = fmaf(w0, a1.z, fmaf(w1, a1.w, w2 * a2.x));
                const float vw = fmaf(w0, a2.y, fmaf(w1, a2.z, w2 * a2.w));
                sum_sq = fmaf(vx, vx, fmaf(vy, vy, fmaf(vz, vz, fmaf(vw, vw, sum_sq))));
            }
            sum_sq = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq, s_sum);
            const float inv = rsqrtf(sum_sq / (float) D + eps);
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                const float4 nw = nw4[c4];
                float4 r;
                r.x = fmaf(w0, a0.x, fmaf(w1, a0.y, w2 * a0.z)) * inv * nw.x;
                r.y = fmaf(w0, a0.w, fmaf(w1, a1.x, w2 * a1.y)) * inv * nw.y;
                r.z = fmaf(w0, a1.z, fmaf(w1, a1.w, w2 * a2.x)) * inv * nw.z;
                r.w = fmaf(w0, a2.y, fmaf(w1, a2.z, w2 * a2.w)) * inv * nw.w;
                out4[c4] = r;
            }
        }
        if constexpr (BLOCK_SIZE > WARP_SIZE) {
            ggml_lds_barrier();
        }
    }
}

void ggml_cuda_op_wres_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * rms, ggml_tensor * mul) {
    const ggml_tensor * weights = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    const ggml_tensor * norm_w  = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    const int S = (int) weights->ne[0];
    const int D = (int) mul->ne[0];
    const int64_t T = mul->ne[1];

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    const dim3 grid_dims((unsigned) std::min<int64_t>(T, 65535), 1, 1);

    if (S == 3 && (D & 3) == 0 &&
            ((uintptr_t) streams->data & 15) == 0 &&
            ((uintptr_t) norm_w->data  & 15) == 0 &&
            ((uintptr_t) mul->data     & 15) == 0) {
        const int D4 = D >> 2;
        if (D4 <= 512) {
            const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(256, 1, 1), 32 * sizeof(float), ctx.stream());
            ggml_cuda_kernel_launch(wres_read_rms_norm_s3_vec4_f32<256>, lp,
                    (const float *) weights->data, (const float *) streams->data,
                    (const float *) norm_w->data, (float *) mul->data, D4, T, eps);
        } else {
            const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(512, 1, 1), 32 * sizeof(float), ctx.stream());
            ggml_cuda_kernel_launch(wres_read_rms_norm_s3_vec4_f32<512>, lp,
                    (const float *) weights->data, (const float *) streams->data,
                    (const float *) norm_w->data, (float *) mul->data, D4, T, eps);
        }
        return;
    }

    constexpr int BLOCK_SIZE = 256;
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, dim3(BLOCK_SIZE, 1, 1),
            32 * sizeof(float), ctx.stream());

#define WRES_READ_CASE(SN) \
    case SN: \
        ggml_cuda_kernel_launch(wres_read_rms_norm_f32<SN, BLOCK_SIZE>, launch_params, \
                (const float *) weights->data, (const float *) streams->data, \
                (const float *) norm_w->data, (float *) mul->data, D, T, eps); \
        break;

    switch (S) {
        WRES_READ_CASE(2)
        WRES_READ_CASE(3)
        WRES_READ_CASE(4)
        WRES_READ_CASE(5)
        WRES_READ_CASE(6)
        WRES_READ_CASE(7)
        WRES_READ_CASE(8)
        default: GGML_ABORT("wres_read_rms_norm: unsupported S=%d", S);
    }
#undef WRES_READ_CASE
}

// Fused dual 3-stream read + RMSNorm on the same streams buffer: reads streams once and produces both cur & shortcut.
template <int BLOCK_SIZE>
static __global__ void wres_read2_rms_norm_s3_vec4_f32(
        const float * __restrict__ weights0,
        const float * __restrict__ weights1,
        const float * __restrict__ streams,
        const float * __restrict__ norm_w0,
        const float * __restrict__ norm_w1,
        float * __restrict__ dst0,
        float * __restrict__ dst1,
        const int D4,
        const int64_t T,
        const float eps0,
        const float eps1) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const float w00 = weights0[0], w01 = weights0[1], w02 = weights0[2];
    const float w10 = weights1[0], w11 = weights1[1], w12 = weights1[2];
    const int tid = threadIdx.x;
    const int D = D4 * 4;
    const float4 * nw0_4 = (const float4 *) norm_w0;
    const float4 * nw1_4 = (const float4 *) norm_w1;

    extern __shared__ float s_sum[];
    float * s_sum0 = s_sum;
    float * s_sum1 = s_sum + 32;

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float4 * st4 = (const float4 *) (streams + t * (int64_t) D * 3);
        float4 * out0_4 = (float4 *) (dst0 + t * (int64_t) D);
        float4 * out1_4 = (float4 *) (dst1 + t * (int64_t) D);

        float sum_sq0 = 0.0f;
        float sum_sq1 = 0.0f;
        if (D4 <= 2 * BLOCK_SIZE) {
            float4 v0[2];
            float4 v1[2];
            int j = 0;
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE, ++j) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                float4 r0, r1;
                r0.x = fmaf(w00, a0.x, fmaf(w01, a0.y, w02 * a0.z));
                r0.y = fmaf(w00, a0.w, fmaf(w01, a1.x, w02 * a1.y));
                r0.z = fmaf(w00, a1.z, fmaf(w01, a1.w, w02 * a2.x));
                r0.w = fmaf(w00, a2.y, fmaf(w01, a2.z, w02 * a2.w));
                v0[j] = r0;
                sum_sq0 = fmaf(r0.x, r0.x, fmaf(r0.y, r0.y, fmaf(r0.z, r0.z, fmaf(r0.w, r0.w, sum_sq0))));

                r1.x = fmaf(w10, a0.x, fmaf(w11, a0.y, w12 * a0.z));
                r1.y = fmaf(w10, a0.w, fmaf(w11, a1.x, w12 * a1.y));
                r1.z = fmaf(w10, a1.z, fmaf(w11, a1.w, w12 * a2.x));
                r1.w = fmaf(w10, a2.y, fmaf(w11, a2.z, w12 * a2.w));
                v1[j] = r1;
                sum_sq1 = fmaf(r1.x, r1.x, fmaf(r1.y, r1.y, fmaf(r1.z, r1.z, fmaf(r1.w, r1.w, sum_sq1))));
            }
            sum_sq0 = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq0, s_sum0);
            sum_sq1 = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq1, s_sum1);
            const float inv0 = rsqrtf(sum_sq0 / (float) D + eps0);
            const float inv1 = rsqrtf(sum_sq1 / (float) D + eps1);
            j = 0;
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE, ++j) {
                const float4 n0 = nw0_4[c4];
                const float4 n1 = nw1_4[c4];
                float4 o0, o1;
                o0.x = v0[j].x * inv0 * n0.x; o0.y = v0[j].y * inv0 * n0.y;
                o0.z = v0[j].z * inv0 * n0.z; o0.w = v0[j].w * inv0 * n0.w;
                o1.x = v1[j].x * inv1 * n1.x; o1.y = v1[j].y * inv1 * n1.y;
                o1.z = v1[j].z * inv1 * n1.z; o1.w = v1[j].w * inv1 * n1.w;
                out0_4[c4] = o0;
                out1_4[c4] = o1;
            }
        } else {
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                const float x0 = fmaf(w00, a0.x, fmaf(w01, a0.y, w02 * a0.z));
                const float y0 = fmaf(w00, a0.w, fmaf(w01, a1.x, w02 * a1.y));
                const float z0 = fmaf(w00, a1.z, fmaf(w01, a1.w, w02 * a2.x));
                const float w0 = fmaf(w00, a2.y, fmaf(w01, a2.z, w02 * a2.w));
                sum_sq0 = fmaf(x0, x0, fmaf(y0, y0, fmaf(z0, z0, fmaf(w0, w0, sum_sq0))));

                const float x1 = fmaf(w10, a0.x, fmaf(w11, a0.y, w12 * a0.z));
                const float y1 = fmaf(w10, a0.w, fmaf(w11, a1.x, w12 * a1.y));
                const float z1 = fmaf(w10, a1.z, fmaf(w11, a1.w, w12 * a2.x));
                const float w1 = fmaf(w10, a2.y, fmaf(w11, a2.z, w12 * a2.w));
                sum_sq1 = fmaf(x1, x1, fmaf(y1, y1, fmaf(z1, z1, fmaf(w1, w1, sum_sq1))));
            }
            sum_sq0 = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq0, s_sum0);
            sum_sq1 = block_reduce<block_reduce_method::SUM, BLOCK_SIZE>(sum_sq1, s_sum1);
            const float inv0 = rsqrtf(sum_sq0 / (float) D + eps0);
            const float inv1 = rsqrtf(sum_sq1 / (float) D + eps1);
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 a0 = st4[3 * c4 + 0];
                const float4 a1 = st4[3 * c4 + 1];
                const float4 a2 = st4[3 * c4 + 2];
                const float4 n0 = nw0_4[c4];
                const float4 n1 = nw1_4[c4];
                float4 o0, o1;
                o0.x = fmaf(w00, a0.x, fmaf(w01, a0.y, w02 * a0.z)) * inv0 * n0.x;
                o0.y = fmaf(w00, a0.w, fmaf(w01, a1.x, w02 * a1.y)) * inv0 * n0.y;
                o0.z = fmaf(w00, a1.z, fmaf(w01, a1.w, w02 * a2.x)) * inv0 * n0.z;
                o0.w = fmaf(w00, a2.y, fmaf(w01, a2.z, w02 * a2.w)) * inv0 * n0.w;
                o1.x = fmaf(w10, a0.x, fmaf(w11, a0.y, w12 * a0.z)) * inv1 * n1.x;
                o1.y = fmaf(w10, a0.w, fmaf(w11, a1.x, w12 * a1.y)) * inv1 * n1.y;
                o1.z = fmaf(w10, a1.z, fmaf(w11, a1.w, w12 * a2.x)) * inv1 * n1.z;
                o1.w = fmaf(w10, a2.y, fmaf(w11, a2.z, w12 * a2.w)) * inv1 * n1.w;
                out0_4[c4] = o0;
                out1_4[c4] = o1;
            }
        }
        if constexpr (BLOCK_SIZE > WARP_SIZE) {
            ggml_lds_barrier();
        }
    }
}

void ggml_cuda_op_wres_read2_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1, const ggml_tensor * rms1, ggml_tensor * mul1) {
    const ggml_tensor * w0      = mm0->src[0];
    const ggml_tensor * w1      = mm1->src[0];
    const ggml_tensor * streams = mm0->src[1];
    const ggml_tensor * nw0     = mul0->src[0] == rms0 ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * nw1     = mul1->src[0] == rms1 ? mul1->src[1] : mul1->src[0];

    const int D = (int) mul0->ne[0];
    const int64_t T = mul0->ne[1];
    float eps0 = 0.0f, eps1 = 0.0f;
    memcpy(&eps0, rms0->op_params, sizeof(float));
    memcpy(&eps1, rms1->op_params, sizeof(float));

    const int D4 = D >> 2;
    const dim3 grid_dims((unsigned) std::min<int64_t>(T, 65535), 1, 1);
    if (D4 <= 512) {
        const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(256, 1, 1), 64 * sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(wres_read2_rms_norm_s3_vec4_f32<256>, lp,
                (const float *) w0->data, (const float *) w1->data, (const float *) streams->data,
                (const float *) nw0->data, (const float *) nw1->data,
                (float *) mul0->data, (float *) mul1->data, D4, T, eps0, eps1);
    } else {
        const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(512, 1, 1), 64 * sizeof(float), ctx.stream());
        ggml_cuda_kernel_launch(wres_read2_rms_norm_s3_vec4_f32<512>, lp,
                (const float *) w0->data, (const float *) w1->data, (const float *) streams->data,
                (const float *) nw0->data, (const float *) nw1->data,
                (float *) mul0->data, (float *) mul1->data, D4, T, eps0, eps1);
    }
}

static __device__ __forceinline__ float wres_load_mix_val(const void * mix, const int mix_type, const int idx) {
    if (mix_type == 1) {
        return __half2float(((const half *) mix)[idx]);
    }
    if (mix_type == 2) {
        return ggml_cuda_cast<float>(((const nv_bfloat16 *) mix)[idx]);
    }
    return ((const float *) mix)[idx];
}

static int wres_mix_type_code(const ggml_tensor * mix) {
    if (mix->type == GGML_TYPE_F16)  return 1;
    if (mix->type == GGML_TYPE_BF16) return 2;
    return 0;
}

static __global__ void wres_write_s3_vec4_f32(
        const void * __restrict__ mix,
        const int mix_type,
        const float * __restrict__ weights,
        const float * __restrict__ streams,
        const float * __restrict__ update,
        float * __restrict__ dst,
        const int64_t n4) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const float m00 = wres_load_mix_val(mix, mix_type, 0), m01 = wres_load_mix_val(mix, mix_type, 1), m02 = wres_load_mix_val(mix, mix_type, 2);
    const float m10 = wres_load_mix_val(mix, mix_type, 3), m11 = wres_load_mix_val(mix, mix_type, 4), m12 = wres_load_mix_val(mix, mix_type, 5);
    const float m20 = wres_load_mix_val(mix, mix_type, 6), m21 = wres_load_mix_val(mix, mix_type, 7), m22 = wres_load_mix_val(mix, mix_type, 8);
    const float w0 = weights[0], w1 = weights[1], w2 = weights[2];

    const float4 * st4 = (const float4 *) streams;
    const float4 * up4 = (const float4 *) update;
    float4 * ds4 = (float4 *) dst;

    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 a0 = st4[3 * i + 0];
        const float4 a1 = st4[3 * i + 1];
        const float4 a2 = st4[3 * i + 2];
        const float4 u  = up4[i];

        float4 d0, d1, d2;
        // col 0: (a0.x, a0.y, a0.z), u.x
        d0.x = fmaf(m00, a0.x, fmaf(m01, a0.y, fmaf(m02, a0.z, w0 * u.x)));
        d0.y = fmaf(m10, a0.x, fmaf(m11, a0.y, fmaf(m12, a0.z, w1 * u.x)));
        d0.z = fmaf(m20, a0.x, fmaf(m21, a0.y, fmaf(m22, a0.z, w2 * u.x)));
        // col 1: (a0.w, a1.x, a1.y), u.y
        d0.w = fmaf(m00, a0.w, fmaf(m01, a1.x, fmaf(m02, a1.y, w0 * u.y)));
        d1.x = fmaf(m10, a0.w, fmaf(m11, a1.x, fmaf(m12, a1.y, w1 * u.y)));
        d1.y = fmaf(m20, a0.w, fmaf(m21, a1.x, fmaf(m22, a1.y, w2 * u.y)));
        // col 2: (a1.z, a1.w, a2.x), u.z
        d1.z = fmaf(m00, a1.z, fmaf(m01, a1.w, fmaf(m02, a2.x, w0 * u.z)));
        d1.w = fmaf(m10, a1.z, fmaf(m11, a1.w, fmaf(m12, a2.x, w1 * u.z)));
        d2.x = fmaf(m20, a1.z, fmaf(m21, a1.w, fmaf(m22, a2.x, w2 * u.z)));
        // col 3: (a2.y, a2.z, a2.w), u.w
        d2.y = fmaf(m00, a2.y, fmaf(m01, a2.z, fmaf(m02, a2.w, w0 * u.w)));
        d2.z = fmaf(m10, a2.y, fmaf(m11, a2.z, fmaf(m12, a2.w, w1 * u.w)));
        d2.w = fmaf(m20, a2.y, fmaf(m21, a2.z, fmaf(m22, a2.w, w2 * u.w)));

        ds4[3 * i + 0] = d0;
        ds4[3 * i + 1] = d1;
        ds4[3 * i + 2] = d2;
    }
}

template <int S>
static __global__ void wres_write_scalar_f32(
        const void * __restrict__ mix,
        const int mix_type,
        const float * __restrict__ weights,
        const float * __restrict__ streams,
        const float * __restrict__ update,
        float * __restrict__ dst,
        const int64_t N) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float m[S * S];
    float w[S];
#pragma unroll
    for (int i = 0; i < S * S; ++i) m[i] = wres_load_mix_val(mix, mix_type, i);
#pragma unroll
    for (int i = 0; i < S; ++i) w[i] = weights[i];

    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < N; c += stride) {
        float s[S];
        const float * sp = streams + c * S;
#pragma unroll
        for (int k = 0; k < S; ++k) s[k] = sp[k];
        const float u = update[c];
        float * dp = dst + c * S;
#pragma unroll
        for (int r = 0; r < S; ++r) {
            float acc = w[r] * u;
#pragma unroll
            for (int k = 0; k < S; ++k) {
                acc = fmaf(m[r * S + k], s[k], acc);
            }
            dp[r] = acc;
        }
    }
}

void ggml_cuda_op_wres_write(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add) {
    const ggml_tensor * weights = mm_wu->src[0];
    const ggml_tensor * update  = mm_wu->src[1];
    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * streams = mm_mix->src[1];

    const int S = (int) mix->ne[0];
    const int mix_type = wres_mix_type_code(mix);
    const int64_t N = streams->ne[1];

    constexpr int BLOCK_SIZE = 256;
    if (S == 3 && (N & 3) == 0 &&
            ((uintptr_t) streams->data & 15) == 0 &&
            ((uintptr_t) update->data  & 15) == 0 &&
            ((uintptr_t) add->data     & 15) == 0) {
        const int64_t n4 = N >> 2;
        const int64_t nb = std::min<int64_t>((n4 + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535);
        const ggml_cuda_kernel_launch_params launch_params(dim3((unsigned) nb, 1, 1), dim3(BLOCK_SIZE, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(wres_write_s3_vec4_f32, launch_params,
                (const void *) mix->data, mix_type, (const float *) weights->data,
                (const float *) streams->data, (const float *) update->data,
                (float *) add->data, n4);
        return;
    }

    const int64_t nb = std::min<int64_t>((N + BLOCK_SIZE - 1) / BLOCK_SIZE, 65535);
    const ggml_cuda_kernel_launch_params launch_params(dim3((unsigned) nb, 1, 1), dim3(BLOCK_SIZE, 1, 1), 0, ctx.stream());
#define WRES_WRITE_CASE(SN) \
    case SN: \
        ggml_cuda_kernel_launch(wres_write_scalar_f32<SN>, launch_params, \
                (const void *) mix->data, mix_type, (const float *) weights->data, \
                (const float *) streams->data, (const float *) update->data, \
                (float *) add->data, N); \
        break;

    switch (S) {
        WRES_WRITE_CASE(2)
        WRES_WRITE_CASE(3)
        WRES_WRITE_CASE(4)
        WRES_WRITE_CASE(5)
        WRES_WRITE_CASE(6)
        WRES_WRITE_CASE(7)
        WRES_WRITE_CASE(8)
        default: GGML_ABORT("wres_write: unsupported S=%d", S);
    }
#undef WRES_WRITE_CASE
}

// ---------------------------------------------------------------------------------------------------------------------
// WP 5.1 (GGML_CUDA_WRES_FUSE_WRITE_READ=1): Fused Wide-Residual Write (+ optional add(u1, u2)) + Dual Normalized Read
// ---------------------------------------------------------------------------------------------------------------------

static __device__ __forceinline__ void wres_store_q8_1_vec4(
        block_q8_1 * __restrict__ dst_q8, const int blk_idx, const int sub, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum  = (v.x + v.y) + (v.z + v.w);
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
    }
    const float d = amax / 127.0f;
    int8_t * qs = dst_q8[blk_idx].qs + sub * 4;
    qs[0] = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
    qs[1] = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
    qs[2] = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
    qs[3] = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);
    if (sub == 0) {
        dst_q8[blk_idx].ds = make_half2(d, sum);
    }
}

template <int BLOCK_SIZE, bool DUAL, bool ADD_U2, bool HAS_Q8 = false>
static __global__ void __launch_bounds__(BLOCK_SIZE)
wres_write_read_rms_norm_s3_vec4_f32(
        const void * __restrict__ mix,
        const int mix_type,
        const float * __restrict__ w_write,
        const float * __restrict__ streams_in,
        const float * __restrict__ u1_ptr,
        const float * __restrict__ u2_ptr,
        float * __restrict__ streams_out,
        const float * __restrict__ rw0,
        const float * __restrict__ nw0,
        float * __restrict__ dst0,
        const float * __restrict__ rw1,
        const float * __restrict__ nw1,
        float * __restrict__ dst1,
        const int D4,
        const int64_t T,
        const float eps0,
        const float eps1,
        block_q8_1 * __restrict__ dst0_q8_1 = nullptr,
        block_q8_1 * __restrict__ dst1_q8_1 = nullptr) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const float m00 = wres_load_mix_val(mix, mix_type, 0), m01 = wres_load_mix_val(mix, mix_type, 1), m02 = wres_load_mix_val(mix, mix_type, 2);
    const float m10 = wres_load_mix_val(mix, mix_type, 3), m11 = wres_load_mix_val(mix, mix_type, 4), m12 = wres_load_mix_val(mix, mix_type, 5);
    const float m20 = wres_load_mix_val(mix, mix_type, 6), m21 = wres_load_mix_val(mix, mix_type, 7), m22 = wres_load_mix_val(mix, mix_type, 8);
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float r00 = rw0[0], r01 = rw0[1], r02 = rw0[2];
    const float r10 = DUAL ? rw1[0] : 0.0f;
    const float r11 = DUAL ? rw1[1] : 0.0f;
    const float r12 = DUAL ? rw1[2] : 0.0f;

    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;
    constexpr int N_WAVES = BLOCK_SIZE / WARP_SIZE;
    const int D = D4 * 4;

    const float4 * nw0_4 = (const float4 *) nw0;
    const float4 * nw1_4 = DUAL ? (const float4 *) nw1 : nullptr;

    __shared__ float s_sum[2 * 32];

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float4 * st_in4  = (const float4 *) (streams_in  + t * (int64_t) D * 3);
        float4 *       st_out4 = (float4 *)       (streams_out + t * (int64_t) D * 3);
        const float4 * up1_4   = (const float4 *) (u1_ptr      + t * (int64_t) D);
        const float4 * up2_4   = ADD_U2 ? (const float4 *) (u2_ptr + t * (int64_t) D) : nullptr;
        float4 *       out0_4  = (float4 *)       (dst0        + t * (int64_t) D);
        float4 *       out1_4  = DUAL ? (float4 *) (dst1       + t * (int64_t) D) : nullptr;

        float sum_sq0 = 0.0f;
        float sum_sq1 = 0.0f;

        // Up to 3 float4s per thread (D <= 3072 for BLOCK_SIZE=256): compile-time unrolled so v0/v1 stay in VGPRs (0B scratch).
        if (D4 <= 3 * BLOCK_SIZE) {
            float4 v0[3];
            float4 v1[3];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int c4 = tid + j * BLOCK_SIZE;
                if (c4 < D4) {
                    // Strict load-before-store ordering: load all inputs for c4 into registers before storing st_out4.
                    const float4 a0 = st_in4[3 * c4 + 0];
                    const float4 a1 = st_in4[3 * c4 + 1];
                    const float4 a2 = st_in4[3 * c4 + 2];
                    float4 u = up1_4[c4];
                    if constexpr (ADD_U2) {
                        const float4 u2 = up2_4[c4];
                        u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                    }

                    float4 d0, d1, d2;
                    d0.x = fmaf(m00, a0.x, fmaf(m01, a0.y, fmaf(m02, a0.z, ww0 * u.x)));
                    d0.y = fmaf(m10, a0.x, fmaf(m11, a0.y, fmaf(m12, a0.z, ww1 * u.x)));
                    d0.z = fmaf(m20, a0.x, fmaf(m21, a0.y, fmaf(m22, a0.z, ww2 * u.x)));

                    d0.w = fmaf(m00, a0.w, fmaf(m01, a1.x, fmaf(m02, a1.y, ww0 * u.y)));
                    d1.x = fmaf(m10, a0.w, fmaf(m11, a1.x, fmaf(m12, a1.y, ww1 * u.y)));
                    d1.y = fmaf(m20, a0.w, fmaf(m21, a1.x, fmaf(m22, a1.y, ww2 * u.y)));

                    d1.z = fmaf(m00, a1.z, fmaf(m01, a1.w, fmaf(m02, a2.x, ww0 * u.z)));
                    d1.w = fmaf(m10, a1.z, fmaf(m11, a1.w, fmaf(m12, a2.x, ww1 * u.z)));
                    d2.x = fmaf(m20, a1.z, fmaf(m21, a1.w, fmaf(m22, a2.x, ww2 * u.z)));

                    d2.y = fmaf(m00, a2.y, fmaf(m01, a2.z, fmaf(m02, a2.w, ww0 * u.w)));
                    d2.z = fmaf(m10, a2.y, fmaf(m11, a2.z, fmaf(m12, a2.w, ww1 * u.w)));
                    d2.w = fmaf(m20, a2.y, fmaf(m21, a2.z, fmaf(m22, a2.w, ww2 * u.w)));

                    st_out4[3 * c4 + 0] = d0;
                    st_out4[3 * c4 + 1] = d1;
                    st_out4[3 * c4 + 2] = d2;

                    float4 o0;
                    o0.x = fmaf(r00, d0.x, fmaf(r01, d0.y, r02 * d0.z));
                    o0.y = fmaf(r00, d0.w, fmaf(r01, d1.x, r02 * d1.y));
                    o0.z = fmaf(r00, d1.z, fmaf(r01, d1.w, r02 * d2.x));
                    o0.w = fmaf(r00, d2.y, fmaf(r01, d2.z, r02 * d2.w));
                    v0[j] = o0;
                    sum_sq0 = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w, sum_sq0))));

                    if constexpr (DUAL) {
                        float4 o1;
                        o1.x = fmaf(r10, d0.x, fmaf(r11, d0.y, r12 * d0.z));
                        o1.y = fmaf(r10, d0.w, fmaf(r11, d1.x, r12 * d1.y));
                        o1.z = fmaf(r10, d1.z, fmaf(r11, d1.w, r12 * d2.x));
                        o1.w = fmaf(r10, d2.y, fmaf(r11, d2.z, r12 * d2.w));
                        v1[j] = o1;
                        sum_sq1 = fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, fmaf(o1.w, o1.w, sum_sq1))));
                    }
                }
            }

            // Single fused LDS barrier reduction for both norm0 and norm1.
            sum_sq0 = warp_reduce_sum(sum_sq0);
            if constexpr (DUAL) {
                sum_sq1 = warp_reduce_sum(sum_sq1);
            }
            if (lane == 0) {
                s_sum[wave] = sum_sq0;
                if constexpr (DUAL) {
                    s_sum[32 + wave] = sum_sq1;
                }
            }
            ggml_lds_barrier();
            float red0 = lane < N_WAVES ? s_sum[lane] : 0.0f;
            sum_sq0 = warp_reduce_sum(red0);
            float inv0 = rsqrtf(sum_sq0 / (float) D + eps0);
            float inv1 = 0.0f;
            if constexpr (DUAL) {
                float red1 = lane < N_WAVES ? s_sum[32 + lane] : 0.0f;
                sum_sq1 = warp_reduce_sum(red1);
                inv1 = rsqrtf(sum_sq1 / (float) D + eps1);
            }

            block_q8_1 * q8_0_row = HAS_Q8 && dst0_q8_1 ? (dst0_q8_1 + t * (int64_t) (D >> 5)) : nullptr;
            block_q8_1 * q8_1_row = (HAS_Q8 && DUAL && dst1_q8_1) ? (dst1_q8_1 + t * (int64_t) (D >> 5)) : nullptr;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int c4 = tid + j * BLOCK_SIZE;
                if (c4 < D4) {
                    const float4 n0 = nw0_4[c4];
                    float4 o0;
                    o0.x = v0[j].x * inv0 * n0.x;
                    o0.y = v0[j].y * inv0 * n0.y;
                    o0.z = v0[j].z * inv0 * n0.z;
                    o0.w = v0[j].w * inv0 * n0.w;
                    out0_4[c4] = o0;
                    if constexpr (HAS_Q8) {
                        if (q8_0_row) {
                            wres_store_q8_1_vec4(q8_0_row, c4 >> 3, c4 & 7, o0);
                        }
                    }
                    if constexpr (DUAL) {
                        const float4 n1 = nw1_4[c4];
                        float4 o1;
                        o1.x = v1[j].x * inv1 * n1.x;
                        o1.y = v1[j].y * inv1 * n1.y;
                        o1.z = v1[j].z * inv1 * n1.z;
                        o1.w = v1[j].w * inv1 * n1.w;
                        out1_4[c4] = o1;
                        if constexpr (HAS_Q8) {
                            if (q8_1_row) {
                                wres_store_q8_1_vec4(q8_1_row, c4 >> 3, c4 & 7, o1);
                            }
                        }
                    }
                }
            }
        } else {
            // General fallback for D > 3 * 4 * BLOCK_SIZE: pass 1 writes st_out4 + sums, pass 2 reads updated st_out4.
            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 a0 = st_in4[3 * c4 + 0];
                const float4 a1 = st_in4[3 * c4 + 1];
                const float4 a2 = st_in4[3 * c4 + 2];
                float4 u = up1_4[c4];
                if constexpr (ADD_U2) {
                    const float4 u2 = up2_4[c4];
                    u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
                }

                float4 d0, d1, d2;
                d0.x = fmaf(m00, a0.x, fmaf(m01, a0.y, fmaf(m02, a0.z, ww0 * u.x)));
                d0.y = fmaf(m10, a0.x, fmaf(m11, a0.y, fmaf(m12, a0.z, ww1 * u.x)));
                d0.z = fmaf(m20, a0.x, fmaf(m21, a0.y, fmaf(m22, a0.z, ww2 * u.x)));

                d0.w = fmaf(m00, a0.w, fmaf(m01, a1.x, fmaf(m02, a1.y, ww0 * u.y)));
                d1.x = fmaf(m10, a0.w, fmaf(m11, a1.x, fmaf(m12, a1.y, ww1 * u.y)));
                d1.y = fmaf(m20, a0.w, fmaf(m21, a1.x, fmaf(m22, a1.y, ww2 * u.y)));

                d1.z = fmaf(m00, a1.z, fmaf(m01, a1.w, fmaf(m02, a2.x, ww0 * u.z)));
                d1.w = fmaf(m10, a1.z, fmaf(m11, a1.w, fmaf(m12, a2.x, ww1 * u.z)));
                d2.x = fmaf(m20, a1.z, fmaf(m21, a1.w, fmaf(m22, a2.x, ww2 * u.z)));

                d2.y = fmaf(m00, a2.y, fmaf(m01, a2.z, fmaf(m02, a2.w, ww0 * u.w)));
                d2.z = fmaf(m10, a2.y, fmaf(m11, a2.z, fmaf(m12, a2.w, ww1 * u.w)));
                d2.w = fmaf(m20, a2.y, fmaf(m21, a2.z, fmaf(m22, a2.w, ww2 * u.w)));

                st_out4[3 * c4 + 0] = d0;
                st_out4[3 * c4 + 1] = d1;
                st_out4[3 * c4 + 2] = d2;

                const float x0 = fmaf(r00, d0.x, fmaf(r01, d0.y, r02 * d0.z));
                const float y0 = fmaf(r00, d0.w, fmaf(r01, d1.x, r02 * d1.y));
                const float z0 = fmaf(r00, d1.z, fmaf(r01, d1.w, r02 * d2.x));
                const float w0 = fmaf(r00, d2.y, fmaf(r01, d2.z, r02 * d2.w));
                sum_sq0 = fmaf(x0, x0, fmaf(y0, y0, fmaf(z0, z0, fmaf(w0, w0, sum_sq0))));

                if constexpr (DUAL) {
                    const float x1 = fmaf(r10, d0.x, fmaf(r11, d0.y, r12 * d0.z));
                    const float y1 = fmaf(r10, d0.w, fmaf(r11, d1.x, r12 * d1.y));
                    const float z1 = fmaf(r10, d1.z, fmaf(r11, d1.w, r12 * d2.x));
                    const float w1 = fmaf(r10, d2.y, fmaf(r11, d2.z, r12 * d2.w));
                    sum_sq1 = fmaf(x1, x1, fmaf(y1, y1, fmaf(z1, z1, fmaf(w1, w1, sum_sq1))));
                }
            }

            sum_sq0 = warp_reduce_sum(sum_sq0);
            if constexpr (DUAL) {
                sum_sq1 = warp_reduce_sum(sum_sq1);
            }
            if (lane == 0) {
                s_sum[wave] = sum_sq0;
                if constexpr (DUAL) {
                    s_sum[32 + wave] = sum_sq1;
                }
            }
            ggml_lds_barrier();
            float red0 = lane < N_WAVES ? s_sum[lane] : 0.0f;
            sum_sq0 = warp_reduce_sum(red0);
            float inv0 = rsqrtf(sum_sq0 / (float) D + eps0);
            float inv1 = 0.0f;
            if constexpr (DUAL) {
                float red1 = lane < N_WAVES ? s_sum[32 + lane] : 0.0f;
                sum_sq1 = warp_reduce_sum(red1);
                inv1 = rsqrtf(sum_sq1 / (float) D + eps1);
            }

            for (int c4 = tid; c4 < D4; c4 += BLOCK_SIZE) {
                const float4 d0 = st_out4[3 * c4 + 0];
                const float4 d1 = st_out4[3 * c4 + 1];
                const float4 d2 = st_out4[3 * c4 + 2];
                const float4 n0 = nw0_4[c4];
                float4 o0;
                o0.x = fmaf(r00, d0.x, fmaf(r01, d0.y, r02 * d0.z)) * inv0 * n0.x;
                o0.y = fmaf(r00, d0.w, fmaf(r01, d1.x, r02 * d1.y)) * inv0 * n0.y;
                o0.z = fmaf(r00, d1.z, fmaf(r01, d1.w, r02 * d2.x)) * inv0 * n0.z;
                o0.w = fmaf(r00, d2.y, fmaf(r01, d2.z, r02 * d2.w)) * inv0 * n0.w;
                out0_4[c4] = o0;
                if constexpr (DUAL) {
                    const float4 n1 = nw1_4[c4];
                    float4 o1;
                    o1.x = fmaf(r10, d0.x, fmaf(r11, d0.y, r12 * d0.z)) * inv1 * n1.x;
                    o1.y = fmaf(r10, d0.w, fmaf(r11, d1.x, r12 * d1.y)) * inv1 * n1.y;
                    o1.z = fmaf(r10, d1.z, fmaf(r11, d1.w, r12 * d2.x)) * inv1 * n1.z;
                    o1.w = fmaf(r10, d2.y, fmaf(r11, d2.z, r12 * d2.w)) * inv1 * n1.w;
                    out1_4[c4] = o1;
                }
            }
        }
        if (t + gridDim.x < T) {
            ggml_lds_barrier();
        }
    }
}

template <int S, int BLOCK_SIZE, bool DUAL, bool ADD_U2>
static __global__ void __launch_bounds__(BLOCK_SIZE)
wres_write_read_rms_norm_scalar_f32(
        const void * __restrict__ mix,
        const int mix_type,
        const float * __restrict__ w_write,
        const float * __restrict__ streams_in,
        const float * __restrict__ u1_ptr,
        const float * __restrict__ u2_ptr,
        float * __restrict__ streams_out,
        const float * __restrict__ rw0,
        const float * __restrict__ nw0,
        float * __restrict__ dst0,
        const float * __restrict__ rw1,
        const float * __restrict__ nw1,
        float * __restrict__ dst1,
        const int D,
        const int64_t T,
        const float eps0,
        const float eps1) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    float m[S * S];
    float ww[S];
    float r0[S];
    float r1[S];
#pragma unroll
    for (int i = 0; i < S * S; ++i) m[i] = wres_load_mix_val(mix, mix_type, i);
#pragma unroll
    for (int i = 0; i < S; ++i) {
        ww[i] = w_write[i];
        r0[i] = rw0[i];
        r1[i] = DUAL ? rw1[i] : 0.0f;
    }

    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;
    constexpr int N_WAVES = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_sum[2 * 32];

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float * st_in  = streams_in  + t * (int64_t) D * S;
        float *       st_out = streams_out + t * (int64_t) D * S;
        const float * up1    = u1_ptr      + t * (int64_t) D;
        const float * up2    = ADD_U2 ? (u2_ptr + t * (int64_t) D) : nullptr;
        float *       o0_p   = dst0        + t * (int64_t) D;
        float *       o1_p   = DUAL ? (dst1 + t * (int64_t) D) : nullptr;

        float sum_sq0 = 0.0f;
        float sum_sq1 = 0.0f;
        for (int c = tid; c < D; c += BLOCK_SIZE) {
            float s[S];
            const float * sp = st_in + (int64_t) c * S;
#pragma unroll
            for (int k = 0; k < S; ++k) s[k] = sp[k];
            const float u = ADD_U2 ? (up1[c] + up2[c]) : up1[c];

            float d[S];
            float * dp = st_out + (int64_t) c * S;
#pragma unroll
            for (int row = 0; row < S; ++row) {
                float acc = ww[row] * u;
#pragma unroll
                for (int k = 0; k < S; ++k) acc = fmaf(m[row * S + k], s[k], acc);
                d[row] = acc;
                dp[row] = acc;
            }
            float v0 = 0.0f;
#pragma unroll
            for (int k = 0; k < S; ++k) v0 = fmaf(r0[k], d[k], v0);
            sum_sq0 = fmaf(v0, v0, sum_sq0);
            if constexpr (DUAL) {
                float v1 = 0.0f;
#pragma unroll
                for (int k = 0; k < S; ++k) v1 = fmaf(r1[k], d[k], v1);
                sum_sq1 = fmaf(v1, v1, sum_sq1);
            }
        }

        sum_sq0 = warp_reduce_sum(sum_sq0);
        if constexpr (DUAL) {
            sum_sq1 = warp_reduce_sum(sum_sq1);
        }
        if (lane == 0) {
            s_sum[wave] = sum_sq0;
            if constexpr (DUAL) {
                s_sum[32 + wave] = sum_sq1;
            }
        }
        ggml_lds_barrier();
        float inv0 = rsqrtf(warp_reduce_sum(lane < N_WAVES ? s_sum[lane] : 0.0f) / (float) D + eps0);
        float inv1 = DUAL ? rsqrtf(warp_reduce_sum(lane < N_WAVES ? s_sum[32 + lane] : 0.0f) / (float) D + eps1) : 0.0f;

        for (int c = tid; c < D; c += BLOCK_SIZE) {
            const float * dp = st_out + (int64_t) c * S;
            float v0 = 0.0f;
#pragma unroll
            for (int k = 0; k < S; ++k) v0 = fmaf(r0[k], dp[k], v0);
            o0_p[c] = v0 * inv0 * nw0[c];
            if constexpr (DUAL) {
                float v1 = 0.0f;
#pragma unroll
                for (int k = 0; k < S; ++k) v1 = fmaf(r1[k], dp[k], v1);
                o1_p[c] = v1 * inv1 * nw1[c];
            }
        }
        if (t + gridDim.x < T) {
            ggml_lds_barrier();
        }
    }
}

void ggml_cuda_op_wres_write_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add_streams,
        const ggml_tensor * u1_opt, const ggml_tensor * u2_opt,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1_opt, const ggml_tensor * rms1_opt, ggml_tensor * mul1_opt,
        void * dst0_q8_1, void * dst1_q8_1) {
    const ggml_tensor * w_write = mm_wu->src[0];
    const ggml_tensor * u1      = u1_opt ? u1_opt : mm_wu->src[1];
    const ggml_tensor * u2      = u2_opt;
    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * st_in   = mm_mix->src[1];

    const ggml_tensor * rw0     = mm0->src[0];
    const ggml_tensor * nw0     = mul0->src[0] == rms0 ? mul0->src[1] : mul0->src[0];
    const bool dual             = (mm1_opt != nullptr && rms1_opt != nullptr && mul1_opt != nullptr);
    const ggml_tensor * rw1     = dual ? mm1_opt->src[0] : nullptr;
    const ggml_tensor * nw1     = dual ? (mul1_opt->src[0] == rms1_opt ? mul1_opt->src[1] : mul1_opt->src[0]) : nullptr;

    const int S        = (int) mix->ne[0];
    const int mix_type = wres_mix_type_code(mix);
    const int D        = (int) mul0->ne[0];
    const int64_t T    = mul0->ne[1];
    float eps0 = 0.0f, eps1 = 0.0f;
    memcpy(&eps0, rms0->op_params, sizeof(float));
    if (dual) {
        memcpy(&eps1, rms1_opt->op_params, sizeof(float));
    }

    const dim3 grid_dims((unsigned) std::min<int64_t>(T, 65535), 1, 1);
    const bool add_u2 = (u2 != nullptr);

    const bool vec4_ok = (S == 3 && (D & 3) == 0 &&
            ((uintptr_t) st_in->data       & 15) == 0 &&
            ((uintptr_t) add_streams->data & 15) == 0 &&
            ((uintptr_t) u1->data          & 15) == 0 &&
            (!add_u2 || ((uintptr_t) u2->data & 15) == 0) &&
            ((uintptr_t) nw0->data         & 15) == 0 &&
            ((uintptr_t) mul0->data        & 15) == 0 &&
            (!dual || (((uintptr_t) nw1->data & 15) == 0 && ((uintptr_t) mul1_opt->data & 15) == 0)));

    constexpr int BLOCK_SIZE = 256;
    const ggml_cuda_kernel_launch_params lp(grid_dims, dim3(BLOCK_SIZE, 1, 1), 0, ctx.stream());

    if (vec4_ok) {
        const int D4 = D >> 2;
        const bool has_q8 = (dst0_q8_1 != nullptr || (dual && dst1_q8_1 != nullptr)) &&
                            D4 <= 3 * BLOCK_SIZE && (D % QK8_1) == 0;
        block_q8_1 * q8_0 = has_q8 ? (block_q8_1 *) dst0_q8_1 : nullptr;
        block_q8_1 * q8_1 = (has_q8 && dual) ? (block_q8_1 *) dst1_q8_1 : nullptr;
        if (has_q8) {
            if (dual && add_u2) {
                ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, true, true, true>, lp,
                        (const void *) mix->data, mix_type, (const float *) w_write->data,
                        (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data,
                        (float *) add_streams->data,
                        (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                        (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data,
                        D4, T, eps0, eps1, q8_0, q8_1);
            } else if (dual && !add_u2) {
                ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, true, false, true>, lp,
                        (const void *) mix->data, mix_type, (const float *) w_write->data,
                        (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr,
                        (float *) add_streams->data,
                        (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                        (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data,
                        D4, T, eps0, eps1, q8_0, q8_1);
            } else if (!dual && add_u2) {
                ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, false, true, true>, lp,
                        (const void *) mix->data, mix_type, (const float *) w_write->data,
                        (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data,
                        (float *) add_streams->data,
                        (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                        (const float *) nullptr, (const float *) nullptr, (float *) nullptr,
                        D4, T, eps0, eps1, q8_0, (block_q8_1 *) nullptr);
            } else {
                ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, false, false, true>, lp,
                        (const void *) mix->data, mix_type, (const float *) w_write->data,
                        (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr,
                        (float *) add_streams->data,
                        (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                        (const float *) nullptr, (const float *) nullptr, (float *) nullptr,
                        D4, T, eps0, eps1, q8_0, (block_q8_1 *) nullptr);
            }
            return;
        }
        if (dual && add_u2) {
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, true, true, false>, lp,
                    (const void *) mix->data, mix_type, (const float *) w_write->data,
                    (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data,
                    (float *) add_streams->data,
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                    (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data,
                    D4, T, eps0, eps1, (block_q8_1 *) nullptr, (block_q8_1 *) nullptr);
        } else if (dual && !add_u2) {
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, true, false, false>, lp,
                    (const void *) mix->data, mix_type, (const float *) w_write->data,
                    (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr,
                    (float *) add_streams->data,
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                    (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data,
                    D4, T, eps0, eps1, (block_q8_1 *) nullptr, (block_q8_1 *) nullptr);
        } else if (!dual && add_u2) {
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, false, true, false>, lp,
                    (const void *) mix->data, mix_type, (const float *) w_write->data,
                    (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data,
                    (float *) add_streams->data,
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr,
                    D4, T, eps0, eps1, (block_q8_1 *) nullptr, (block_q8_1 *) nullptr);
        } else {
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_s3_vec4_f32<BLOCK_SIZE, false, false, false>, lp,
                    (const void *) mix->data, mix_type, (const float *) w_write->data,
                    (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr,
                    (float *) add_streams->data,
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr,
                    D4, T, eps0, eps1, (block_q8_1 *) nullptr, (block_q8_1 *) nullptr);
        }
        return;
    }
    GGML_ASSERT(dst0_q8_1 == nullptr && dst1_q8_1 == nullptr);

#define WRES_WR_CASE(SN) \
    case SN: \
        if (dual && add_u2) { \
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_scalar_f32<SN, BLOCK_SIZE, true, true>, lp, \
                    (const void *) mix->data, mix_type, (const float *) w_write->data, \
                    (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data, \
                    (float *) add_streams->data, \
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data, \
                    (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data, \
                    D, T, eps0, eps1); \
        } else if (dual) { \
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_scalar_f32<SN, BLOCK_SIZE, true, false>, lp, \
                    (const void *) mix->data, mix_type, (const float *) w_write->data, \
                    (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr, \
                    (float *) add_streams->data, \
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data, \
                    (const float *) rw1->data, (const float *) nw1->data, (float *) mul1_opt->data, \
                    D, T, eps0, eps1); \
        } else if (add_u2) { \
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_scalar_f32<SN, BLOCK_SIZE, false, true>, lp, \
                    (const void *) mix->data, mix_type, (const float *) w_write->data, \
                    (const float *) st_in->data, (const float *) u1->data, (const float *) u2->data, \
                    (float *) add_streams->data, \
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data, \
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr, \
                    D, T, eps0, eps1); \
        } else { \
            ggml_cuda_kernel_launch(wres_write_read_rms_norm_scalar_f32<SN, BLOCK_SIZE, false, false>, lp, \
                    (const void *) mix->data, mix_type, (const float *) w_write->data, \
                    (const float *) st_in->data, (const float *) u1->data, (const float *) nullptr, \
                    (float *) add_streams->data, \
                    (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data, \
                    (const float *) nullptr, (const float *) nullptr, (float *) nullptr, \
                    D, T, eps0, eps1); \
        } \
        break;

    switch (S) {
        WRES_WR_CASE(2)
        WRES_WR_CASE(3)
        WRES_WR_CASE(4)
        WRES_WR_CASE(5)
        WRES_WR_CASE(6)
        WRES_WR_CASE(7)
        WRES_WR_CASE(8)
        default: GGML_ABORT("wres_write_read_rms_norm: unsupported S=%d", S);
    }
#undef WRES_WR_CASE
}
