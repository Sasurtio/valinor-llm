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
        if (v <= 0.0f) {
            return 0.0f;
        }
        const float t = tanhf(s1 * v) * s2;
        return t * t;
    }
    const float t = tanhf(s1 * v) * s2;
    return t > 0.0f ? t * t : 0.0f;
}

static __global__ void softcap_relu_sqr_f32(const float * __restrict__ x, float * __restrict__ dst,
        const float s1, const float s2, const int64_t k) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    ggml_cuda_pdl_sync();
    dst[i] = softcap_relu_sqr_val(x[i], s1, s2);
}

static __global__ void softcap_relu_sqr_f32_vec4(const float4 * __restrict__ x, float4 * __restrict__ dst,
        const float s1, const float s2, const int64_t k4) {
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
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * scale1, const ggml_tensor * scale2) {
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
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32_vec4, launch_params,
                (const float4 *) src0_d, (float4 *) dst_d, s1, s2, k4);
    } else {
        const int num_blocks = (int) ((k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE);
        const ggml_cuda_kernel_launch_params launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(softcap_relu_sqr_f32, launch_params, src0_d, dst_d, s1, s2, k);
    }
}
