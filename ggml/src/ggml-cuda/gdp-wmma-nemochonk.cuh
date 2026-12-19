#pragma once

#include "common.cuh"

// Chunked RDNA3 FP16 WMMA prefill for NemoChonk's rectangular rank-3 Householder Gated Delta Product
// (S_k = 128, S_v = 64, R = 3 Householder updates per token, 16 tokens / 48 Householder steps per chunk).
struct ggml_cuda_gdp_wmma_args {
    const float *   q;
    const float *   k;
    const float *   v;
    const float *   g;
    const float *   beta;
    const float *   curr_state;
    float *         dst;
    float *         state;
    void *          scratch;
    int64_t         H;
    int64_t         n_tokens;
    int64_t         sq1, sq2;
    int64_t         sk1, sk2;
    int64_t         sv1, sv2;
    int64_t         sg1, sg2;
    int64_t         sb1, sb2;
    float           scale;
    const int32_t * state_ids;
    int64_t         state_row_stride;
};

bool   ggml_cuda_gdp_wmma_usable(const ggml_tensor * dst);
size_t ggml_cuda_gdp_wmma_scratch_size(int64_t n_tokens, int64_t H);
void   ggml_cuda_gdp_wmma_launch(const ggml_cuda_gdp_wmma_args & args, cudaStream_t stream);
