#pragma once
#include "common.cuh"

// the gated delta net's gate products of a prompt batch, ssm_beta and ssm_alpha, in one kernel (gdn-ab-kernel.cuh)
bool ggml_cuda_gdn_ab_applies(int cc, const ggml_tensor * mm);
// beta, alpha: two MUL_MAT nodes of the same activation, both ggml_cuda_gdn_ab_applies
void ggml_cuda_gdn_ab(ggml_backend_cuda_context & ctx, ggml_tensor * beta, ggml_tensor * alpha);
// decode/short-batch (T < 512) fused ssm_beta + ssm_alpha projections + sigmoid(beta) +
// clamp(softplus(alpha + dt_b) * ssm_a, clamp_min, clamp_max) in one zero-LDS Wave32 kernel.
// Supports nrows_b != nrows_a (e.g. NemoChonk beta=36, alpha=12).
void ggml_cuda_gdn_ab_gated(ggml_backend_cuda_context & ctx,
        const ggml_tensor * beta_mm, const ggml_tensor * alpha_mm,
        ggml_tensor * beta_out, ggml_tensor * g_out,
        const ggml_tensor * dt_b, const ggml_tensor * ssm_a,
        float clamp_min, float clamp_max, bool apply_clamp);
// prefill/general fused gate epilogue supporting nrows_b != nrows_a and optional clamp:
// beta_out = sigmoid(beta_in), g_out = clamp(softplus(alpha_in + dt_b) * ssm_a, clamp_min, clamp_max).
void ggml_cuda_gdn_gates_general(ggml_backend_cuda_context & ctx,
        const ggml_tensor * beta_in, const ggml_tensor * alpha_in,
        const ggml_tensor * dt_b, const ggml_tensor * ssm_a,
        ggml_tensor * beta_out, ggml_tensor * g_out,
        float clamp_min, float clamp_max, bool apply_clamp);
