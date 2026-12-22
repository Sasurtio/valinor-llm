// ggml_tp_add_peer: the tensor-parallel exchange over mapped coherent host memory owned by the backend.
// dst[token, :] = self[token, :] + peer[token, :]; each rank writes its partial, publishes a per-row seq, spins on the
// peer's seq, then reads and adds. Seq parity holds because the engine runs the ranks' ubatches in lockstep.
#pragma once

#include "common.cuh"
#include "ggml-cuda.h"

// Max token rows supported by the direct HIP BAR1 P2P decode exchange & captured TP HIP graphs.
static constexpr int GGML_CUDA_TP_P2P_DEC_MAX_TOK = 64;

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Pass 3C: fused P2P decode AllReduce + RMS_NORM + MUL(norm_w) (+ optional q8_1_out) for small hidden widths (e.g., 768)
bool ggml_cuda_tp_p2p_rms_norm_mul_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node);
void ggml_cuda_op_tp_add_peer_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * mul_dst, void * q8_out);

// Pass 3D: fused P2P decode AllReduce + optional ADD(other_u) + wide-residual write (S=3) + 1 or 2 normalized reads (+ optional q8_1)
bool ggml_cuda_tp_p2p_wres_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node);
void ggml_cuda_op_tp_add_peer_wres_write_read(ggml_backend_cuda_context & ctx,
        const ggml_tensor * tp_node, const ggml_tensor * other_u_opt,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add_streams,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1_opt, const ggml_tensor * rms1_opt, ggml_tensor * mul1_opt,
        void * dst0_q8_1, void * dst1_q8_1);

// Pass 3F: fused multi-block P2P decode AllReduce + Post-RMSNorm*w1 + Residual Add + Pre-RMSNorm*w2 (+ optional q8_1)
// Targets wide dense residual blocks like Muse-Glimmer (n_embd=6656, 104 sites/pass, T=1..32).
bool ggml_cuda_tp_p2p_post_add_pre_norm_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node);
void ggml_cuda_op_tp_add_peer_post_add_pre_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * tp_node,
        const ggml_tensor * post_rms, const ggml_tensor * post_w,
        const ggml_tensor * res_in, ggml_tensor * res_add_dst,
        const ggml_tensor * pre_rms, const ggml_tensor * pre_w, ggml_tensor * pre_mul_dst,
        void * pre_q8_1_out);

// Tier 3.1 (GGML_TP_FUSE_K1=1): what a kernel needs to run a decode exchange itself. The fused form keeps the
// per-row protocol and the FP16 payload of the captured single-block exchange, so a rank that fuses and a rank
// that does not stay compatible.
struct ggml_cuda_tp_xargs {
    const float * self;   // the rank's partial [n_embd, n_tokens]
    float       * dst;    // the sum, written by the fused kernel
    uint32_t    * seq;
    void        * pay;
    uint32_t    * hdr;    // err, rank, row, mine, peer (the head of the exchange header)
    int           n_max;
    int           self_idx;
    unsigned long long wait_ticks;
    // Direct HIP BAR1 P2P decode exchange (when use_p2p != 0; wire-compatible with tp_exchange_spin_1blk_p2p_kernel)
    uint32_t    * p2p_my_mine;
    uint32_t    * p2p_my_seq;
    uint32_t    * p2p_peer_seq;
    const void  * p2p_my_pay;
    void        * p2p_peer_pay;
    int           use_p2p;
};
// true (and the arguments) when this exchange would run as the captured FP16 single-block kernel, the only form
// that may be fused
bool ggml_cuda_tp_fusable(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node, ggml_cuda_tp_xargs * out);

// Exclusive turn lock for LLAMA_TP_SAME_GPU=1 (2 virtual ranks sharing 1 physical GPU):
// serializes GPU kernel submission between TP exchanges and releases around peer host-waits.
void ggml_cuda_tp_same_gpu_lock();
void ggml_cuda_tp_same_gpu_unlock();
