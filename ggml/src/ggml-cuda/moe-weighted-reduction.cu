#include "moe-weighted-reduction.cuh"

static __device__ __forceinline__ uint32_t moe_wr_load_host_u32(const volatile uint32_t * p) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t *>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

static __device__ __forceinline__ int8_t moe_wr_load_host_i8(const volatile int8_t * p) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(const_cast<int8_t *>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float moe_wr_load_host_f32(const volatile float * p) {
#if defined(GGML_USE_HIP)
    const uint32_t bits = __hip_atomic_load(reinterpret_cast<uint32_t *>(const_cast<float *>(p)),
                                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return __uint_as_float(bits);
#else
    return *p;
#endif
}

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used,
                                                  const float * __restrict__ sh,
                                                  const float * __restrict__ sh_logit,
                                                  const uint64_t * __restrict__ row_mask) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    float sum = 0.0f;
    if (row_mask == nullptr) {
        const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        // weights null: one expert's row as it is (ggml_mul_mat_id_sum's output, its weighting done)
        sum = (experts[first_row * n_embd + col] * first_scale) * (weights ? weights[first_row] : 1.0f);
        for (int expert = 1; expert < n_expert_used; ++expert) {
            const uint64_t row   = first_row + expert;
            const float    scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (experts[row * n_embd + col] * scale) * weights[row];
        }
    } else {
        for (int expert = 0; expert < n_expert_used; ++expert) {
            const uint64_t row = first_row + expert;
            if (row_mask[row] == 0ULL) {
                continue;
            }
            const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            const float w     = weights ? weights[row] : 1.0f;
            sum += (experts[row * n_embd + col] * scale) * w;
        }
    }
    if (sh != nullptr) {
        // the shared expert, gated by sigmoid of its gate's logit
        sum += sh[token * n_embd + col] / (1.0f + expf(-sh_logit[token]));
    }
    dst[token * n_embd + col] = sum;
}

// Fused hosted merge + weighted reduction for GPU-fast MoE layers (both all-resident and partial-hit/slow-fallback).
// Eliminates k_moe_hosted_merge completely: GPU hits read `experts`, CPU misses spin once per token CTA on m_flag
// and read `m_res` directly, and non-owned TP / tail-skipped rows are skipped without zeroing or reading HBM.
static __global__ void __launch_bounds__(256)
moe_weighted_reduction_hosted_f32(const float * __restrict__ experts,
                                  const float * __restrict__ expert_scale,
                                  const float * __restrict__ weights,
                                  float * __restrict__ dst,
                                  const int64_t n_embd,
                                  const int     n_expert_used,
                                  const float * __restrict__ sh,
                                  const float * __restrict__ sh_logit,
                                  const ggml_cuda_moe_hosted_merge_args hm) {
    const int64_t  token     = blockIdx.x;
    const int64_t  col       = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    const uint64_t first_row = (uint64_t) token * (uint64_t) n_expert_used;

    __shared__ uint32_t s_cpu_mask;
    if (!hm.all_resident) {
        if (threadIdx.x == 0) {
            const uint32_t mode = hm.d_expect[3];
            uint32_t cmask = 0u;
            if (mode == 2u) {
                for (int k = 0; k < n_expert_used; ++k) {
                    const uint32_t row = (uint32_t) (first_row + (uint64_t) k);
                    if (hm.d_down_ids[row] != 0ULL) {
                        continue;
                    }
                    if ((hm.d_expect[4 + (row >> 5)] >> (row & 31u)) & 1u) {
                        cmask |= (1u << k);
                    }
                }
                if (cmask != 0u) {
                    const uint32_t expect = *hm.d_expect;
                    while ((int32_t) (moe_wr_load_host_u32(hm.m_flag) - expect) < 0) {
#if defined(GGML_USE_HIP)
                        __builtin_amdgcn_s_sleep(1);
#else
                        __nanosleep(64);
#endif
                    }
                    __threadfence_system();
                }
            } else if (mode == 0u) {
                bool any_miss = false;
                for (int k = 0; k < n_expert_used; ++k) {
                    const uint32_t row = (uint32_t) (first_row + (uint64_t) k);
                    if (hm.d_down_ids[row] == 0ULL) {
                        any_miss = true;
                        break;
                    }
                }
                if (any_miss) {
                    const uint32_t expect = *hm.d_expect;
                    while ((int32_t) (moe_wr_load_host_u32(hm.m_flag) - expect) < 0) {
#if defined(GGML_USE_HIP)
                        __builtin_amdgcn_s_sleep(1);
#else
                        __nanosleep(64);
#endif
                    }
                    __threadfence_system();
                    for (int k = 0; k < n_expert_used; ++k) {
                        const uint32_t row = (uint32_t) (first_row + (uint64_t) k);
                        if (hm.d_down_ids[row] != 0ULL) {
                            continue;
                        }
                        const int8_t src_val = hm.m_src ? moe_wr_load_host_i8(hm.m_src + row) : (int8_t) 0;
                        if (src_val != (int8_t) -1) {
                            cmask |= (1u << k);
                        }
                    }
                }
            }
            s_cpu_mask = cmask;
        }
        __syncthreads();
    }

    if (col >= n_embd) {
        return;
    }

    const uint32_t cmask = hm.all_resident ? 0u : s_cpu_mask;
    float sum = 0.0f;
    for (int k = 0; k < n_expert_used; ++k) {
        const uint64_t row = first_row + (uint64_t) k;
        float val;
        if (hm.d_down_ids[row] != 0ULL) {
            val = experts[row * (uint64_t) n_embd + (uint64_t) col];
        } else if ((cmask >> k) & 1u) {
            val = moe_wr_load_host_f32(hm.m_res + row * (uint64_t) n_embd + (uint64_t) col);
        } else {
            continue;
        }
        const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        const float w     = weights ? weights[row] : 1.0f;
        sum += (val * scale) * w;
    }
    if (sh != nullptr) {
        sum += sh[token * n_embd + col] / (1.0f + expf(-sh_logit[token]));
    }
    dst[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          const float * sh,
                                          const float * sh_logit,
                                          const uint64_t * row_mask,
                                          const ggml_cuda_moe_hosted_merge_args * hosted_merge,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    if (hosted_merge != nullptr) {
        moe_weighted_reduction_hosted_f32
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, sh, sh_logit, *hosted_merge);
    } else {
        moe_weighted_reduction_f32
            <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, sh, sh_logit, row_mask);
    }
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         sh,
                                         const ggml_tensor *         sh_logit,
                                         const uint64_t *            row_mask,
                                         const ggml_cuda_moe_hosted_merge_args * hosted_merge) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights == nullptr || weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(weights == nullptr || ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  weights ? (const float *) weights->data : nullptr,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used,
                                  sh ? (const float *) sh->data : nullptr, sh_logit ? (const float *) sh_logit->data : nullptr,
                                  row_mask, hosted_merge, stream);
    CUDA_CHECK(cudaGetLastError());
}
