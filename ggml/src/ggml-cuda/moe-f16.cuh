#pragma once

#include "common.cuh"

// The summed down's separate rows of a prompt's MoE block held as FP16, half the memory (GGML_CUDA_MOE_DOWN_ROWS16=0: F32):
// each value rounded once before the weighted sum of its token's rows. Against the F32 rows, 8 chunks of 4096 tokens,
// the mean KLD is that of a second F32 run (EN 0.0169 against 0.0175, FR 0.0244 / 0.0241, code 0.0037 / 0.0038), and a
// 66 782-token prompt reads at 3371 t/s against 3330 (RX 7900 XT, half the bytes written then read back)
bool ggml_cuda_moe_f16_rows16();

// Ungated ReLU^2-clamped MoE prefill on RDNA3 FP16 WMMA (NemoChonk: up_exps -> softcap_relu_sqr -> down_exps)
// Returns number of extra nodes skipped (6) when matched and executed, or 0 otherwise.
struct ggml_backend_cuda_context;
struct ggml_cgraph;
struct ggml_tensor;

struct ggml_cuda_moe_f16_tile { int e, row0, n; };

bool ggml_cuda_moe_ungated_f16_types_ok(int cc, const ggml_tensor * wu, const ggml_tensor * wd);
bool ggml_cuda_moe_ungated_f16_match(const ggml_cgraph * cgraph, int i, int cc);
bool ggml_cuda_moe_ungated_f16_host_match(const ggml_cgraph * cgraph, int i, int cc);
int  ggml_cuda_moe_ungated_f16(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);

// Factored RDNA3 FP16 WMMA launch primitives shared by direct-VRAM and moe-cache streaming ungated prefill.
void ggml_cuda_moe_ungated_f16_act(
        const float * x, int64_t x_stride, void * x16_d, int64_t n_tok, int64_t E, cudaStream_t stream);
void ggml_cuda_moe_ungated_f16_run_tiles(
        ggml_type up_type, ggml_type dn_type,
        int64_t E, int64_t F,
        const void * x16_d, void * h_base,
        const ggml_cuda_moe_f16_tile * tiles_d, int n_tiles,
        const int32_t * ids_d, int n_used,
        const uint64_t * xe_d, int64_t n_expert,
        int up_row_bytes, int dn_row_bytes,
        float s1, float s2,
        float * down_d, int64_t down_stride,
        cudaStream_t stream,
        bool dn_is_col = false);
