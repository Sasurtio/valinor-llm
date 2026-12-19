#pragma once

// NemoChonk-specific 2-matrix ungated clamped-ReLU^2 MoE helpers for moe-cache.cu.
// Kept isolated from gated (SwiGLU / Agnes) paths.

#include "common.cuh"

// Matches NemoChonk's 7-node ungated MoE chain starting at cgraph->nodes[i]:
//   i+0: up   = MUL_MAT_ID(up_exps, x, ids)
//   i+1: s1   = SCALE(up, 1/clamp)
//   i+2: th   = UNARY(TANH, s1)
//   i+3: s2   = SCALE(th, clamp)
//   i+4: rl   = UNARY(RELU, s2)
//   i+5: sq   = SQR(rl)
//   i+6: down = MUL_MAT_ID(down_exps, sq, ids)
// Returns true and populates up_out, down_out, clamp_out (16.0f for NemoChonk) on match.
bool ggml_cuda_nemochonk_match_ungated_moe(
        const struct ggml_cgraph * cgraph, int i,
        struct ggml_tensor ** up_out,
        struct ggml_tensor ** down_out,
        float * clamp_out);

// Fused clamped-ReLU^2 + Q8_1 quantization directly from up's F32 output [n_ff, rows]
// into q8_mid [padded_ff / QK8_1, rows]. Rows with plan_up && plan_up[row] == 0ULL are skipped.
void ggml_cuda_nemochonk_relu2_q8_1(
        const float * up_f32,
        const uint64_t * plan_up,
        void * q8_mid,
        int64_t n_ff,
        int64_t padded_ff,
        int rows,
        float clamp_limit,
        cudaStream_t stream);

// Stage 4: Fused RDNA3 FP16 WMMA streaming prefill for host-backed ungated MoE (NemoChonk).
// Kill switch: GGML_CUDA_NEMOCHONK_PREFILL_F16=0
// Chunk size override: GGML_CUDA_NEMOCHONK_PREFILL_CHUNK=N (default 16 experts per half-buffer)
bool   ggml_cuda_nemochonk_prefill_f16_enabled();
int    ggml_cuda_nemochonk_prefill_chunk_experts();
size_t ggml_cuda_nemochonk_prefill_zone_bytes(int cc, const struct ggml_tensor * up_w, const struct ggml_tensor * down_w);

// Executes the 7-node ungated NemoChonk prefill block at cgraph->nodes[i] using RDNA3 FP16 WMMA:
// - All resident owned experts (res_up[e] != 0 && res_dn[e] != 0) execute immediately in-place from moe-cache VRAM.
// - Missed owned experts stream over PCIe via copy_stream into double-buffered staging_base overlapped with WMMA compute.
// Returns 6 (extra nodes skipped) on execution, or 0 if declined.
int ggml_cuda_nemochonk_prefill_exec(
        ggml_backend_cuda_context & ctx,
        const struct ggml_cgraph * cgraph,
        int i,
        const uint64_t * res_up,
        const uint64_t * res_dn,
        const uint8_t * owned,
        bool up_pinned,
        bool dn_pinned,
        void * staging_base,
        size_t staging_bytes,
        cudaStream_t copy_stream,
        int64_t * out_resident,
        int64_t * out_copied);

// Synchronizes any in-flight Stage 4 compute/copy work on `device` before unpinning resident cache slots
// or returning the lent staging zone to moe-cache.
void ggml_cuda_nemochonk_prefill_drain(int device, bool log_stats);

// Stream-1 ungated shared-expert overlap (GGML_CUDA_MOE_SHEXP_STREAM=5) for NemoChonk:
// Matches the 7-node ungated shared expert right after the hosted MoE block at cgraph->nodes[start]:
//   start+0: up_shexp = MUL_MAT(ffn_up_shexp, x)
//   start+1..5: scale(1/clamp) -> tanh -> scale(clamp) -> relu -> sqr
//   start+6: down_shexp = MUL_MAT(ffn_down_shexp, sq)
struct ggml_cuda_nemochonk_shexp_match {
    struct ggml_tensor * up   = nullptr;
    struct ggml_tensor * sq   = nullptr;
    struct ggml_tensor * down = nullptr;
    float clamp_limit = 0.0f;
};

bool ggml_cuda_nemochonk_match_ungated_shexp(
        const struct ggml_cgraph * cgraph, int start, int n_tokens,
        const struct ggml_tensor * routed_down,
        ggml_cuda_nemochonk_shexp_match * out);

// Launches NemoChonk's ungated shared expert on `stream1` using caller-owned persistent Q8_1 scratch
// buffers (zero ctx.pool() allocations, safe for concurrent HIP graph stream-1 overlap with u_down).
void ggml_cuda_nemochonk_shexp_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nemochonk_shexp_match & m,
        char * q8_x_buf,
        char * q8_mid_buf,
        int n_tokens,
        cudaStream_t stream1);
