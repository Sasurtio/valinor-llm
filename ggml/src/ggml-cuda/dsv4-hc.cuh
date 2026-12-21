#include "common.cuh"
#include "convert.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// img: also the image of a contiguous dst (ggml_cuda_f16_image_target)
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_img img = ggml_cuda_img());
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// the gated, comb-less hc_post (gate chain gate_scale_in -> SIGMOID -> gate_scale_out) followed by rms_norm of its
// result and the MUL by [n_embd, hc] weights, in one kernel; the outputs are post_node's and mul's
bool ggml_cuda_dsv4_hc_post_norm_supported(const ggml_tensor * post_node, const ggml_tensor * mul);
void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post_node,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out, const ggml_tensor * rms_norm,
        ggml_tensor * mul, const ggml_cuda_img img = ggml_cuda_img());

// static wide-residual hyper-connection read + rms_norm + mul (NemoChonk):
// mul_mat(weights [S,1], streams [S, D*T]) -> reshape [D, T] -> rms_norm -> mul(norm_w [D])
void ggml_cuda_op_wres_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm, const ggml_tensor * rms, ggml_tensor * mul);

// fused dual static wide-residual read + rms_norm + mul on the same 3-stream buffer (NemoChonk MoE layers):
// computes both (hc_attn_read + attn_norm) and (hc_moe_read + ffn_pre_exp_norm) in a single pass over streams.
void ggml_cuda_op_wres_read2_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1, const ggml_tensor * rms1, ggml_tensor * mul1);

// static wide-residual hyper-connection write (NemoChonk):
// add(mul_mat(w [1,S], u [1,N]), mul_mat(mix [S,S], streams [S,N]))
void ggml_cuda_op_wres_write(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add);

// WP 5.1 (GGML_CUDA_WRES_FUSE_WRITE_READ=1): fused wide-residual write (+ optional add(u1, u2))
// followed immediately by 1 or 2 normalized stream reads on the freshly updated streams.
// Strict load-before-store register ordering allows safe in-place streams aliasing and eliminates
// round-trip DRAM reads with a single LDS barrier across both norms.
// Optional dst0_q8_1 / dst1_q8_1 emit quantized Q8_1 activations for immediately following MMVQ nodes.
void ggml_cuda_op_wres_write_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add_streams,
        const ggml_tensor * u1_opt, const ggml_tensor * u2_opt,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1_opt, const ggml_tensor * rms1_opt, ggml_tensor * mul1_opt,
        void * dst0_q8_1 = nullptr, void * dst1_q8_1 = nullptr);
