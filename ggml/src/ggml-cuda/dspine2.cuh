// dspine2.cuh - Native RDNA3/CUDA GPU engine for Qwen4-35B-A3B DSpine2-b8 drafter.
// Exposed via ggml_backend_reg_get_proc_address("ggml_backend_cuda_dspine2_*").
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_cuda_dspine2;

enum ggml_cuda_ds2_fmt : int32_t {
    GGML_CUDA_DS2_F32  = 0,
    GGML_CUDA_DS2_F16  = 1,
    GGML_CUDA_DS2_BF16 = 2,
    GGML_CUDA_DS2_Q8_0 = 3,
    GGML_CUDA_DS2_Q4_0 = 4,
};

struct ggml_cuda_dspine2_kv_desc {
    const void * k_data;
    const void * v_data;
    int32_t      k_type;       // ggml_type (F32/F16/BF16/Q8_0/Q4_0)
    int32_t      v_type;       // ggml_type (F32/F16/BF16/Q8_0/Q4_0)
    size_t       k_row_bytes;  // bytes per cell (all local KV heads contiguous)
    size_t       v_row_bytes;  // bytes per cell (all local KV heads contiguous)
    int32_t      n_kvh;        // local KV heads on primary device
    int32_t      head_dim;     // 256
    int32_t      n_cells;      // total cells in pool
    int32_t      n_rot_k;      // 0 or power of 2 (64/128/256)
    int32_t      n_rot_v;      // 0 or power of 2 (64/128/256)
    const void * peer_k_data;  // optional TP peer KV pool (device-accessible or null)
    const void * peer_v_data;
    int32_t      peer_dev;     // -1 if no peer
};

struct ggml_cuda_dspine2_gdn_desc {
    const void * s_data;          // float32 [n_cells, n_hv, hd, hd] (K_LAST: [v, k] per head -> hd*hd contiguous)
    int32_t      n_hv;            // local V heads on primary device (32 for 1G, 16 for 2G TP)
    int32_t      head_dim;        // 128
    int64_t      cell_stride_f32; // floats between cell c and cell c+1
    const void * peer_s_data;     // optional TP peer GDN pool (null for 1G)
    int32_t      peer_dev;        // -1 if no peer
};

struct ggml_cuda_dspine2_step_in {
    int32_t anc_tok;
    int64_t anc_pos;
    int32_t valid_prev;
    const float * d_h_prev;                        // [H] on device (or host-staged if not dev)
    const float * d_aux_prev;                      // [5, H] on device
    const int32_t * d_qsa_sel_slots[5];            // [K_sel] int32 on device per QSA layer
    const int32_t * d_qsa_sel_cnts[5];             // [1] int32 on device per QSA layer
    const ggml_cuda_dspine2_kv_desc * qsa_kv[5];   // QSA target layers [23,27,31,35,39]
    const ggml_cuda_dspine2_gdn_desc * gdn_ssm[2]; // GDN target layers [34,38]
    int32_t gdn_cell[2];                           // cell index into gdn_ssm pool (or < 0 if invalid)
    const float * d_gdn_bnd_x[2];                  // [3, H] float32 on device per GDN layer
    const uint8_t * d_gdn_bnd_valid;               // [3] uint8 on device (0 or 1)
};

// Initialize native DSpine2 GPU drafter from a converted Valinor DSpine2 GGUF.
// embd / lm_head can be either host or device pointers (if is_dev=true, zero-copy borrow unless head_q4 repacks).
ggml_cuda_dspine2 * ggml_backend_cuda_dspine2_init_gguf(
        int device,
        const char * gguf_path,
        const void * embd_ptr, int32_t embd_type, size_t embd_row_bytes, bool embd_is_dev,
        const void * lm_head_ptr, int32_t lm_head_type, size_t lm_head_row_bytes, bool lm_head_is_dev,
        int32_t head_q4,
        char * err, size_t err_len);

void    ggml_backend_cuda_dspine2_free(ggml_cuda_dspine2 * d);
int     ggml_backend_cuda_dspine2_taps(const ggml_cuda_dspine2 * d,
                                       int32_t * aux_layers, int max_aux,
                                       int32_t * qsa_layers, int max_qsa,
                                       int32_t * gdn_layers, int max_gdn);
int32_t ggml_backend_cuda_dspine2_mask_token(const ggml_cuda_dspine2 * d);
void    ggml_backend_cuda_dspine2_set_topk_cand(ggml_cuda_dspine2 * d, int32_t k_cand);
bool    ggml_backend_cuda_dspine2_draft(ggml_cuda_dspine2 * d,
                                        const ggml_cuda_dspine2_step_in * in,
                                        int32_t * out_toks,
                                        float * out_probs);
bool    ggml_backend_cuda_dspine2_debug_dump(ggml_cuda_dspine2 * d,
                                             const char * name,
                                             float * dst_f32,
                                             int32_t * dst_i32,
                                             size_t max_elems);
float   ggml_backend_cuda_dspine2_last_timing_ms(const ggml_cuda_dspine2 * d);

// Internal GPU state buffers & zero-copy commit/draft helpers for speculative.cpp
void    ggml_backend_cuda_dspine2_state_buffers(ggml_cuda_dspine2 * d,
                                                int32_t ** sink_slots_5,
                                                int32_t ** sink_cnts_5,
                                                int32_t ** sink_step_tag_5);
void    ggml_backend_cuda_dspine2_reset_state(ggml_cuda_dspine2 * d);
void    ggml_backend_cuda_dspine2_commit_step(ggml_cuda_dspine2 * d,
                                              bool is_extend,
                                              int32_t commit_len,
                                              int32_t seq_len,
                                              const float * d_embd_dev, int32_t embd_rows,
                                              const float * const d_aux_dev[5], int32_t aux_rows,
                                              const float * const d_gdn_dev[2], int32_t gdn_rows,
                                              const int32_t n_kv_used[5]);
bool    ggml_backend_cuda_dspine2_draft_state(ggml_cuda_dspine2 * d,
                                              int32_t anc_tok,
                                              int64_t anc_pos,
                                              int32_t valid_prev,
                                              const ggml_cuda_dspine2_kv_desc * const qsa_kv[5],
                                              const ggml_cuda_dspine2_gdn_desc * const gdn_ssm[2],
                                              const int32_t gdn_cell[2],
                                              int32_t * out_toks,
                                              float * out_probs);
