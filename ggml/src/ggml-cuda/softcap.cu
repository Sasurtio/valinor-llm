#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

static __device__ __forceinline__ float softcap_relu_sqr_val(const float v, const float s1, const float s2) {
    if (s1 > 0.0f && s2 > 0.0f) {
        // Match op_relu (fmaxf(x, 0.0f)): clamp NaN as well as v <= 0.0f to 0.0f.
        if (!(v > 0.0f)) {
            return 0.0f;
        }
        const float t = tanhf(s1 * v) * s2;
        return t * t;
    }
    const float t = tanhf(s1 * v) * s2;
    return t > 0.0f ? t * t : 0.0f;
}

static __global__ void softcap_relu_sqr_f32(const float * x, float * dst,
        const float s1, const float s2, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = softcap_relu_sqr_val(x[i], s1, s2);
}

template <bool HAS_Q8>
static __global__ void softcap_relu_sqr_f32_vec4(const float4 * x, float4 * dst,
        block_q8_1 * __restrict__ dst_q8_1, const float s1, const float s2, const int64_t k4) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k4) {
        return;
    }
    ggml_cuda_pdl_sync();
    const float4 v = x[i];
    float4 o;
    o.x = softcap_relu_sqr_val(v.x, s1, s2);
    o.y = softcap_relu_sqr_val(v.y, s1, s2);
    o.z = softcap_relu_sqr_val(v.z, s1, s2);
    o.w = softcap_relu_sqr_val(v.w, s1, s2);
    dst[i] = o;
    if constexpr (HAS_Q8) {
        // 8 consecutive lanes = 8 float4s = 32 floats = 1 exact block_q8_1 (k4 is multiple of 8).
        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        float sum  = (o.x + o.y) + (o.z + o.w);
#pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
        }
        const float d   = amax / 127.0f;
        const int64_t b = i >> 3;
        const int   sub = (int) (i & 7);
        int8_t * qs = dst_q8_1[b].qs + sub * 4;
        qs[0] = amax == 0.0f ? 0 : (int8_t) roundf(o.x / d);
        qs[1] = amax == 0.0f ? 0 : (int8_t) roundf(o.y / d);
        qs[2] = amax == 0.0f ? 0 : (int8_t) roundf(o.z / d);
        qs[3] = amax == 0.0f ? 0 : (int8_t) roundf(o.w / d);
        if (sub == 0) {
            dst_q8_1[b].ds = make_half2(d, sum);
        }
    }
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * scale1, const ggml_tensor * scale2, void * dst_q8_1) {
    const ggml_tensor * src0 = scale1->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float s1 = 0.0f, s2 = 0.0f;
    memcpy(&s1, (const float *) scale1->op_params + 0, sizeof(float));
    memcpy(&s2, (const float *) scale2->op_params + 0, sizeof(float));

    const int64_t k = ggml_nelements(src0);
    if ((k & 3) == 0 && ((uintptr_t) src0_d & 15) == 0 && ((uintptr_t) dst_d & 15) == 0) {
        const int64_t k4 = k >> 2;
        const int num_blocks = (int) ((k4 + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE);
        const ggml_cuda_kernel_launch_params launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        if (dst_q8_1 && (k4 & 7) == 0) {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4<true>, launch_params,
                    (const float4 *) src0_d, (float4 *) dst_d, (block_q8_1 *) dst_q8_1, s1, s2, k4);
        } else {
            ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4<false>, launch_params,
                    (const float4 *) src0_d, (float4 *) dst_d, (block_q8_1 *) nullptr, s1, s2, k4);
        }
    } else {
        GGML_ASSERT(dst_q8_1 == nullptr);
        const int num_blocks = (int) ((k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE);
        const ggml_cuda_kernel_launch_params launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32, launch_params, src0_d, dst_d, s1, s2, k);
    }
}
