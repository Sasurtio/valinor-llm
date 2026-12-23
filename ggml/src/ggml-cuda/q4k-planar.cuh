#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

struct ggml_cuda_q4k_planar_info {
    int64_t K = 0;
    int64_t N = 0;
};

bool ggml_cuda_q4k_planar_enabled();
void ggml_cuda_q4k_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
bool ggml_cuda_q4k_planar_lookup(int device, const void * ptr, ggml_cuda_q4k_planar_info * out);
void ggml_cuda_q4k_planar_release(int device, const void * base, size_t size);

bool ggml_cuda_q4k_planar_decode_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info);
void ggml_cuda_q4k_planar_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info);

bool ggml_cuda_q4k_planar_glu_applies(
        int cc, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * src1,
        const ggml_tensor * glu);
void ggml_cuda_q4k_planar_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu);

void ggml_cuda_q4k_planar_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        int n, const ggml_tensor * src1);

bool ggml_cuda_q4k_planar_prefill_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info);
void ggml_cuda_q4k_planar_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info);

void ggml_cuda_q4k_planar_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_q4k_planar_info & info, half * dst);
