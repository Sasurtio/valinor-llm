#pragma once
// Internal declarations shared between dspine2.cu and dspine2-kernels.cu.

#include "common.cuh"
#include "dspine2.cuh"

#include <cstdint>
#include <cstddef>

struct ds2_weight {
    void *   data = nullptr;
    int32_t  fmt  = GGML_CUDA_DS2_F32; // ggml_cuda_ds2_fmt
    int64_t  rows = 0;                 // ne[1] (output features)
    int64_t  cols = 0;                 // ne[0] (input features)
    int64_t  extra = 1;                // ne[2] (for slot_init.up: 6)
    size_t   row_bytes = 0;
    size_t   bytes = 0;
    bool     owned = false;
};

struct ds2_layer_ptrs {
    ds2_weight attn_norm, ffn_norm;
    ds2_weight ctx_inject_proj, ctx_inject_gate;
    ds2_weight attn_conv_base, attn_conv_proj;
    ds2_weight ffn_conv_base, ffn_conv_proj;
    ds2_weight attn_q, attn_k, attn_v, attn_output;
    ds2_weight attn_q_norm, attn_k_norm, attn_q_scale, attn_sink_logits;
    ds2_weight attn_o_adapt_down, attn_o_adapt_up;
    ds2_weight ffn_gate, ffn_up, ffn_down;
    // CLSM GDN (L2 readonly, L3/L4 inblock_wy)
    ds2_weight gdn_q, gdn_kv, gdn_z, gdn_a, gdn_b, gdn_out;
    ds2_weight gdn_conv_q, gdn_conv_kv, gdn_dt_bias, gdn_a_log, gdn_norm;
    ds2_weight clsm_gate_base_scale, clsm_gate_h_down, clsm_gate_s_down_w, clsm_gate_s_down_b, clsm_gate_up;
};

struct ds2_hop_ptrs {
    ds2_weight read_norm, read_gate, read_down, read_up;
    ds2_weight cluster_router;
    ds2_weight emb_norm, state_norm;
    ds2_weight ctx_mod, steer_e, steer_out, write_proj;
};

struct alignas(16) ds2_q8_1_blk {
    float   d;
    float   s;
    int32_t q[8];
};

// Host-callable launchers implemented in dspine2-kernels.cu
void ds2_launch_linear(
        const float * x, const ds2_weight & w, const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream);

void ds2_launch_linear_raw(
        const float * x, const void * w_data, int32_t w_fmt, size_t w_row_bytes, int K, int N,
        const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream);

void ds2_launch_linear_raw_q8buf(
        const float * x, ds2_q8_1_blk * x_q8_scratch,
        const void * w_data, int32_t w_fmt, size_t w_row_bytes, int K, int N,
        const float * bias, const float * row_scale, float out_scale,
        float * y, int M, bool silu_out, bool add_to_y, cudaStream_t stream);

void ds2_launch_quantize_rows_q4_0(
        const void * src, int32_t src_fmt, size_t src_row_bytes,
        void * dst_q4_0, int rows, int K, cudaStream_t stream);

void ds2_launch_gather_rows_f32(
        const void * table, int32_t fmt, size_t row_bytes, int H,
        const int32_t * ids, int n_ids, float * dst, cudaStream_t stream);

void ds2_launch_gather_rows_same_fmt(
        const void * table, int32_t fmt, size_t row_bytes,
        const int32_t * ids, int n_ids, void * dst, cudaStream_t stream);

void ds2_launch_rmsnorm(
        const float * x, const float * w, float * y, int M, int H, float eps,
        bool one_plus_w, const int32_t * valid_flag, bool mask_by_valid, cudaStream_t stream);

void ds2_launch_rmsnorm_groups(
        const float * x, const float * w, float * y, int M, int G, int D, float eps,
        bool one_plus_w, cudaStream_t stream);

void ds2_launch_rmsnorm_mul_sigmoid(
        const float * x, const float * w, const float * z, float * y,
        int M, int G, int D, float eps, cudaStream_t stream);

void ds2_launch_aux_concat_norm(
        const float * aux_prev,
        const float * n0, const float * n1, const float * n2, const float * n3, const float * n4,
        float * out_cat, int H, float eps, int32_t valid_prev, cudaStream_t stream);

void ds2_launch_taps6_build(
        const float * aux_prev, const float * h_prev, float * taps6, int H, int32_t valid_prev, cudaStream_t stream);

void ds2_launch_ctx5_combine_norm(
        const float * base_ctx, const float * taps6, const float * fusion_w, const float * ctx_norm_w,
        float * ctx5_n, int n_layers, int H, float eps, cudaStream_t stream);

void ds2_launch_concat2(
        const float * a, const float * b, float * out, int M, int Da, int Db, cudaStream_t stream);

void ds2_launch_concat3(
        const float * a, const float * b, const float * c, float * out, int M, int Da, int Db, int Dc, cudaStream_t stream);

void ds2_launch_add(
        const float * a, const float * b, float * out, int N, cudaStream_t stream);

void ds2_launch_silu_mul(
        const float * gate, const float * up, float * out, int N, cudaStream_t stream);

void ds2_launch_slot_init_up(
        const float * si_lat, const ds2_weight & si_up, float * tail_delta,
        int n_snd, int rank, int H, cudaStream_t stream);

void ds2_launch_entry_assemble(
        const float * raw_ea, const float * mtp_delta, const float * slot_embed, int32_t se_fmt, size_t se_row_bytes,
        const float * tail_delta, const float * ctx0, float * h_out,
        int B, int H, int32_t valid_prev, cudaStream_t stream);

void ds2_launch_dflash_conv2_prep(
        const float * hn, const float * base_k, const float * dyn_c, const float * q_steer,
        float * hn_conv, float * h_q_in, float * h_kv_in,
        int B, int H, int group_size, cudaStream_t stream);

void ds2_launch_dflash_conv2_finish(
        const float * sub, const float * dyn_c, const float * base_k, const float * resid,
        float * out, int B, int H, int group_size, cudaStream_t stream);

void ds2_launch_qsa_qkv_prep(
        const float * q_raw, const float * k_pre,
        const float * q_norm_w, const float * k_norm_w, const float * q_scale_w,
        float * q_fin, float * q_gate_sig, float * k_blk,
        int B, int n_qh, int n_kvh, int hd, int rot_dim, int64_t anc_pos,
        float rope_theta, float eps, int n_rot_k, cudaStream_t stream);

void ds2_launch_qsa_attn(
        const float * q_fin, const float * q_gate_sig,
        const float * k_blk, const float * v_blk,
        const float * sink_logits,
        const ggml_cuda_dspine2_kv_desc & kv,
        const int32_t * sel_slots, const int32_t * sel_cnt, int k_sel_cap,
        float * ao_heads, float * qsa_stats,
        int B, int n_qh, int n_kvh, int hd, float scale, cudaStream_t stream,
        float * split_buf = nullptr, int n_splits = 1);

void ds2_launch_gdn_conv4_prep(
        const float * q_d, const float * k_d, const float * v_d,
        const float * qkv_bnd, const uint8_t * bnd_valid,
        const float * conv_q_w, const float * conv_kv_w,
        float * q_hv, float * k_hv, float * v_hv,
        int B, int n_hk, int n_hv, int hd, bool has_kv, cudaStream_t stream);

void ds2_launch_gdn_readonly(
        const float * q_hv, const ggml_cuda_dspine2_gdn_desc & ssm, int32_t cell, int32_t valid_prev,
        float * o_gdn, int B, int n_hv, int hd, float scale, cudaStream_t stream);

void ds2_launch_gdn_wy7(
        const float * q_hv, const float * k_hv, const float * v_hv,
        const float * a_d, const float * b_d, const float * a_log, const float * dt_bias,
        const ggml_cuda_dspine2_gdn_desc & ssm, int32_t cell, int32_t valid_prev,
        float * o_gdn, int B, int n_hv, int hd, float scale, cudaStream_t stream);

void ds2_launch_clsm_gate_apply(
        const float * h_lat, const float * s_lat, const float * base_scale,
        const ds2_weight & gate_up, const float * go, float * ao,
        int B, int rank, int H, cudaStream_t stream);

void ds2_launch_clsm_gate_lat(
        const float * h_lat, const float * s_lat, float * lat_g, int B, int rank, cudaStream_t stream);

void ds2_launch_add_residual_scale(
        const float * x, const float * delta, float scale, float * out, int N, cudaStream_t stream);

void ds2_launch_qsp_top_clusters(
        const float * c_logits, const int32_t * cluster_tok_ids, const int8_t * cluster_is_novel,
        int32_t * dyn_ids, int8_t * dyn_nov,
        int M, int num_clusters, int cluster_cap, int top_k_c, cudaStream_t stream);

void ds2_launch_qsp_dyn_logits(
        const float * h_q, const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const int32_t * dyn_ids, const int8_t * dyn_nov, float * l_dyn,
        int M, int H, int K_dyn, cudaStream_t stream);

void ds2_launch_qsp_softmax(
        const float * l_core, const float * l_dyn, float * p_core, float * p_dyn,
        int M, int K_core, int K_dyn, float raw_inv_temp, cudaStream_t stream);

void ds2_launch_qsp_dyn_embed(
        const float * p_dyn, const int32_t * dyn_ids,
        const void * embed, int32_t emb_fmt, size_t emb_row_bytes,
        float * e_pred, int M, int H, int K_dyn, cudaStream_t stream);

void ds2_launch_qsp_spine(
        const float * q_p, const float * k_p, const float * v_p,
        const float * adj_p, const float * gq_p, const float * ge_p, const float * cx_p,
        const float * g_bias, const float * rec_g_bias, const float * u_prev,
        float * u_next, float * u_mod,
        int B, int n_heads, int hd, bool has_prev, cudaStream_t stream);

void ds2_launch_qsp_writeback(
        float * h, const float * wproj_out, const float * ctx_delta_next,
        float w_scale, int B, int H, int32_t valid_prev, cudaStream_t stream);

void ds2_launch_add_ctx_delta(
        float * h, const float * ctx_delta, int B, int H, int32_t valid_prev, cudaStream_t stream);

// Uses n_splits = 64: tmp_vals/tmp_ids must be sized for B * 64 * k_cand_cap.
void ds2_launch_pass1_topk(
        const float * p1_logits, int32_t * cand_ids, float * tmp_vals, int32_t * tmp_ids,
        int B, int V, int k_cand, cudaStream_t stream);

void ds2_launch_tail_prepare_step(
        const int32_t * cur_tok, const float * e_in_last, const float * u_spine,
        const void * embed, int32_t emb_fmt, size_t emb_row_bytes,
        const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        const float * innov_norm_w, const float * spine_norm_w,
        float * e_t, float * w_t, float * in_cat,
        int s, int H, int spine_dim, float eps, cudaStream_t stream);

void ds2_launch_tail_attn_step(
        const float * q_t, const float * k_t, const float * v_t,
        float * k_cache, float * v_cache, float * ao_t,
        int s, int B, int n_heads, int hd, cudaStream_t stream);

void ds2_launch_tail_rescore_argmax(
        const float * h_fin, const int32_t * cand_ids_s,
        const void * lm_head, int32_t lm_fmt, size_t lm_row_bytes,
        float * cand_logits_s, int32_t * cur_tok, int32_t * out_tok_s, float * out_prob_s,
        int H, int k_cand, cudaStream_t stream, ds2_q8_1_blk * x_q8_scratch = nullptr);

void ds2_launch_broadcast_i32(int32_t * dst, int32_t val, cudaStream_t stream);
void ds2_launch_diff_i32_sub(const float * a, const float * b, float * out, int N, cudaStream_t stream);

void ds2_launch_commit_bnd(
        const float * gdn_src, int32_t gdn_rows,
        float * bnd_ring, uint8_t * bnd_valid,
        bool is_extend, int32_t commit_len, int32_t seq_len,
        int32_t H, bool update_valid, cudaStream_t stream);

void ds2_launch_commit_qsa(
        const int32_t * sink_slots, const int32_t * sink_cnts, int32_t * sink_step_tag,
        int32_t * dst_slots, int32_t * dst_cnt,
        bool is_extend, int32_t commit_len, int32_t n_kv_used,
        int32_t max_rows, int32_t k_sel_cap, cudaStream_t stream);

void ds2_launch_gather_peer_kv(
        const void * src_k, const void * src_v,
        size_t k_row_bytes, size_t v_row_bytes,
        const int32_t * slots, const int32_t * cnt_ptr,
        int32_t n_cells, int32_t k_sel_cap,
        void * dst_k, void * dst_v, cudaStream_t stream);
