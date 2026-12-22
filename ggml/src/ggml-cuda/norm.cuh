#include "common.cuh"
#include "convert.cuh"

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// img: also the image of the result (ggml_cuda_f16_image_target); dst_q8_1: optional q8_1 output (padded to MATRIX_ROW_PADDING)
void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
        ggml_cuda_img img = ggml_cuda_img(), void * dst_q8_1 = nullptr);

// rms_norm(x) * w (mul) and mm = W x reshape(mul), W Q8_0 of 4 or 8 rows (qwen4exp's hyper-connection inject), one kernel
bool ggml_cuda_rms_norm_mul_inject_supported(const ggml_tensor * rms_norm, const ggml_tensor * mul, const ggml_tensor * mm);
// gate_scale_in / gate_scale_out (prompt batches): rms_norm's source is a gated hc_post (DSV4_HC_POST after SCALE ->
// SIGMOID -> SCALE, no comb), computed by the same kernel; 4 outputs
void ggml_cuda_op_rms_norm_mul_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, ggml_tensor * mul,
        ggml_tensor * mm, ggml_cuda_img img = ggml_cuda_img(), const ggml_tensor * gate_scale_in = nullptr,
        const ggml_tensor * gate_scale_out = nullptr, bool lazy = false, bool x16 = false, bool dst16 = false);

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor);

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor);

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// rms_norm(x) * w * sigmoid(gate) in one kernel (gated norm)
// x: a GDN's output in FP16 (ggml_cuda_gdn_out16_plan), dst in FP16 too (compact), for the FP16 product after it
void ggml_cuda_op_rms_norm_mul_sigmoid_gate_h16(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm,
        const ggml_tensor * w, const ggml_tensor * gate, ggml_tensor * dst);
void ggml_cuda_op_rms_norm_mul_sigmoid_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm,
        const ggml_tensor * w, const ggml_tensor * gate, ggml_tensor * dst,
        void * dst_q8_1 = nullptr, ggml_cuda_img img = ggml_cuda_img(), bool dst_unused = false);

// NemoChonk GDP output fusion: rms_norm(x * silu(g), v=64, eps) * w (+ optional q8_1_out / f16 img) in one zero-LDS Wave32 kernel.
void ggml_cuda_op_gdp_silu_rms_norm_mul(ggml_backend_cuda_context & ctx,
        const ggml_tensor * x, const ggml_tensor * g, const ggml_tensor * w, ggml_tensor * dst,
        float eps, int64_t v_dim, int64_t n_heads,
        void * dst_q8_1 = nullptr, ggml_cuda_img img = ggml_cuda_img());

// Mamba-2 post-SSM fusion (Nemotron-H / Cascade-3):
//   rms_norm(silu(z) * (y + x * ssm_d), group_size, eps) * ssm_norm (+ optional q8_1_out / f16 img)
// Reads strided z (from zxBCdt) and x (from xBC) directly, eliminating mul(x,d), add, cont(z), swiglu_split, rms_norm+mul, and q8_1 quant.
void ggml_cuda_op_mamba2_post_ssm_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * y, const ggml_tensor * x, const ggml_tensor * ssm_d,
        const ggml_tensor * z, const ggml_tensor * ssm_norm, ggml_tensor * dst,
        float eps, int64_t head_dim, int64_t n_head, int64_t n_group,
        int64_t n_seq_tokens, int64_t n_seqs,
        void * dst_q8_1 = nullptr, ggml_cuda_img img = ggml_cuda_img());
