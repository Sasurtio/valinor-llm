#pragma once

#include "common.cuh"

// Tier 2A (GGML_CUDA_Q8_PLANAR=1): Zero-VRAM in-place pre-split planar Q8_0 weight layout
//   - Layout in existing Q8_0 weight buffer (exact same byte count = N * (K + 2 * K/32)):
//       [0, N*K)                   : int8_t qs[N][K]       (16-byte aligned rows, K % 64 == 0)
//       [N*K, N*K + 2*N*(K/32))    : half   scales[N][K/32]
//   - Decode (1 <= T <= 8): direct FP32-activation coalesced 16B uint4 GEMV (single + multi-matrix),
//     eliminating quantize_row_q8_1 and unaligned 34B block_q8_0 loads.
//   - Prefill (T >= 9 on RDNA3/4): on-the-fly planar Q8_0 -> LDS FP16 WMMA GEMM,
//     eliminating k_dense_f16_weight pre-dequantization pass and weight scratch memory.

struct ggml_cuda_q8_planar_info {
    int64_t K = 0;
    int64_t N = 0;
};

bool ggml_cuda_q8_planar_enabled();

// Scan cgraph outside stream capture and perform one-time in-place planar Q8_0 conversion on eligible
// GPU-resident 2D dense Q8_0 weights (zero permanent VRAM overhead; <= GGML_CUDA_Q8_PLANAR_MAX_MB per weight).
void ggml_cuda_q8_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);

// Lookup whether a weight pointer on `device` is currently stored in planar Q8_0 format.
bool ggml_cuda_q8_planar_lookup(int device, const void * data, ggml_cuda_q8_planar_info * out = nullptr);

// Erase registry entries when a CUDA/HIP device buffer is freed.
void ggml_cuda_q8_planar_release(int device, const void * base, size_t size);

// Decode (1 <= T <= 8): direct planar Q8_0 x F32 single-matrix and multi-matrix GEMV.
bool ggml_cuda_q8_planar_decode_applies(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                        const ggml_cuda_q8_planar_info & info);
void ggml_cuda_q8_planar_decode_f32(cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
                                    ggml_tensor * dst, const ggml_cuda_q8_planar_info & info);
void ggml_cuda_q8_planar_multi_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * const * src0,
                                   ggml_tensor * const * dst, int n, const ggml_tensor * src1);

// Prefill (T >= 9 on RDNA3/4): on-the-fly planar Q8_0 -> LDS FP16 WMMA GEMM (zero weight scratch).
bool ggml_cuda_q8_planar_prefill_applies(int cc, const ggml_tensor * src0, const ggml_tensor * src1,
                                         const ggml_tensor * dst, const ggml_cuda_q8_planar_info & info);
void ggml_cuda_q8_planar_prefill_f16(cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
                                     ggml_tensor * dst, const ggml_cuda_q8_planar_info & info);

// Universal safe fallback: decode full planar Q8_0 weight into an FP16 temporary buffer.
void ggml_cuda_q8_planar_dequant_f16(cudaStream_t stream, const void * data, const ggml_cuda_q8_planar_info & info,
                                     void * out_f16);
