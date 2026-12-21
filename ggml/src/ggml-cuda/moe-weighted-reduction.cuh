#pragma once
#include "common.cuh"

struct ggml_cuda_moe_hosted_merge_args {
    const uint32_t *          d_expect     = nullptr;
    const volatile uint32_t * m_flag       = nullptr;
    const uint64_t *          d_down_ids   = nullptr;
    const volatile float *    m_res        = nullptr;
    const volatile int8_t *   m_src        = nullptr;
    bool                      all_resident = false;
};

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         sh          = nullptr,  // shared expert's output, added
                                         const ggml_tensor *         sh_logit    = nullptr,  // gated by sigmoid of this (one per token)
                                         const uint64_t *            row_mask    = nullptr,  // optional d_down_ids mask (0ULL = skip row)
                                         const ggml_cuda_moe_hosted_merge_args * hosted_merge = nullptr);
