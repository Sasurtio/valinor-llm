#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

struct ggml_cuda_quant_wmma_planar_info {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t   K    = 0;
    int64_t   N    = 0;
};

bool ggml_cuda_quant_wmma_enabled();
bool ggml_cuda_quant_wmma_type_supported(ggml_type type);
bool ggml_cuda_quant_wmma_planar_type_supported(ggml_type type);

void ggml_cuda_quant_wmma_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
bool ggml_cuda_quant_wmma_planar_lookup(int device, const void * ptr, ggml_cuda_quant_wmma_planar_info * out = nullptr);
void ggml_cuda_quant_wmma_release(int device, const void * base, size_t size);
void ggml_cuda_quant_wmma_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_quant_wmma_planar_info & info, half * dst);

bool ggml_cuda_quant_wmma_decode_applies(
        int cc, int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_quant_wmma_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * x_scale = nullptr);

bool ggml_cuda_quant_wmma_glu_applies(
        int cc, int device, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, const ggml_tensor * glu);
void ggml_cuda_quant_wmma_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu,
        const ggml_tensor * gate_scale = nullptr, const ggml_tensor * up_scale = nullptr);

void ggml_cuda_quant_wmma_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        int n, const ggml_tensor * src1);

bool ggml_cuda_quant_wmma_prefill_applies(
        int cc, int device, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);
void ggml_cuda_quant_wmma_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_tensor * x_scale = nullptr);
