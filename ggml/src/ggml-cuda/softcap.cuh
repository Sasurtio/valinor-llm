#include "common.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE + GGML_UNARY_OP_RELU + GGML_OP_SQR (+ optional q8_1 emit)
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * scale1, const ggml_tensor * scale2, void * dst_q8_1 = nullptr);
