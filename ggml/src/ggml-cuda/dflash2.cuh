// dflash2.cuh - the DFlash2 drafter on the GPU (dflash2.cu), its C API; found by common through
// ggml_backend_reg_get_proc_address("ggml_backend_cuda_dflash2_<name>")
#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_cuda_dflash2;

// Tensor data format for ggml_backend_cuda_dflash2_init_tensors
enum ggml_cuda_dflash2_fmt : int32_t {
    GGML_CUDA_DF2_FMT_F32  = 0,
    GGML_CUDA_DF2_FMT_BF16 = 1,
    GGML_CUDA_DF2_FMT_Q8_0 = 2,
    GGML_CUDA_DF2_FMT_Q4_0 = 3,
};

// Device token embedding format for ggml_backend_cuda_dflash2_bind_tok_embd
enum ggml_cuda_dflash2_embd_fmt : int32_t {
    GGML_CUDA_DF2_EMBD_NONE = -1,
    GGML_CUDA_DF2_EMBD_F32  = 0,
    GGML_CUDA_DF2_EMBD_F16  = 1,
    GGML_CUDA_DF2_EMBD_BF16 = 2,
    GGML_CUDA_DF2_EMBD_Q8_0 = 3,
};

struct ggml_cuda_dflash2_cfg {
    int32_t device;
    int32_t n_embd;
    int32_t n_layer;
    int32_t n_head;
    int32_t n_head_kv;
    int32_t head_dim;
    int32_t n_ff;
    int32_t window;
    int32_t conv_group;
    int32_t rank;
    int32_t mask_token;
    int32_t causal;
    int32_t n_taps;
    int32_t taps[8];
    float   rope_theta;
    float   rms_eps;
    float   logit_scale;
    float   logit_softcap;
    // Extended geometry (0 = legacy defaults: block_size=8, conv_kernel=2, top_k=16, all-RoPE, all-SWA window)
    int32_t  block_size;
    int32_t  conv_kernel;
    int32_t  top_k;
    uint32_t no_rope_mask;   // bit l = 1 => skip RoPE on layer l
    uint32_t full_attn_mask; // bit l = 1 => layer l uses window_full instead of window
    int32_t  window_full;    // context ring window for full-attention layers (0 => window)
    int32_t  is_dspine;      // 1 => DSpine code bridge + serial lattice refinement (no conv, causal)
    int32_t  dspine_code;    // code bridge dimension (e.g. 768)
    int32_t  n_slots;        // number of independent KV ring slots (<= 1 => legacy single-slot)
};

struct ggml_cuda_dflash2_draft_req {
    int32_t       slot;          // [0, n_slots)
    int32_t       n_new;         // [0, B] newly committed rows for this slot
    int64_t       row0;          // starting row offset inside dev_layers (when use_dev_taps != 0)
    const float * taps_host;     // host taps [n_new][n_taps * N] (when use_dev_taps == 0 && n_new > 0)
    int32_t       use_dev_taps;  // 1 => gather from dev_layers[t] + row0
    int64_t       pos0;          // position of first new row (anchor position = pos0 + n_new)
    int32_t       anchor;        // anchor token id
    const float * anchor_embd;   // fallback host anchor embedding [N] if tok_embd not on GPU
    int32_t       max_drafts;    // per-request draft cap (<= 0 => d->ndraft)
    int32_t     * drafts;        // output [max_drafts]
    float       * probs;         // output [max_drafts]
    // Optional lossless speculative rejection sampling (temp > 0 && q_tok && q_prob && q_stride >= top_k):
    float         temp;          // > 0: sample from softmax(sc / temp) & export top_k q; <= 0: greedy
    uint32_t      seed;          // per-round PRNG seed for GPU selector sampling
    int32_t       q_stride;      // caller buffer stride per draft position (>= top_k, e.g. 32)
    int32_t     * q_tok;         // optional output [max_drafts * q_stride]
    float       * q_prob;        // optional output [max_drafts * q_stride]
    int32_t     * out_top_k;     // optional: receives selector top_k (16 or 32) when q is exported
    // Optional branching-tree speculation support (indirect accepted tap rows + selector lattice export):
    const int32_t * dev_row_idxs;  // optional [n_new]: indirect accepted row indices in dev_layers (nullptr => row0 + i)
    int32_t         want_tree;     // 1 => export toptok [ndraft*top_k] & pair_sc [(1+(ndraft-1)*top_k)*top_k]
    int32_t       * tree_tok;      // optional output [max_drafts * top_k]
    float         * tree_pair;     // optional output [(1 + (max_drafts - 1) * top_k) * top_k]
    int32_t       * out_tree_rows; // optional: receives ndraft
    int32_t       * out_tree_k;    // optional: receives top_k
};

struct ggml_cuda_dflash2_tensor_desc {
    const char * name;
    const void * data;
    int32_t      fmt;   // ggml_cuda_dflash2_fmt
    int64_t      rows;
    int64_t      cols;
    size_t       bytes;
};

ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init(int device, const char * pack, const void * head_w, int64_t head_row_bytes,
                                                   const int32_t * vocab, int64_t n_vocab, const float * mask_embd, int causal, char * err, size_t err_len);
ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init_tensors(const ggml_cuda_dflash2_cfg * cfg,
                                                           const ggml_cuda_dflash2_tensor_desc * tensors, int n_tensors,
                                                           const void * head_host_rows, int32_t head_fmt,
                                                           const int32_t * vocab, int64_t n_vocab,
                                                           const float * mask_embd, char * err, size_t err_len);
void    ggml_backend_cuda_dflash2_bind_tok_embd(ggml_cuda_dflash2 * d, const void * dev_ptr, int64_t row_bytes, int32_t embd_fmt, float embd_scale);
void    ggml_backend_cuda_dflash2_free(ggml_cuda_dflash2 * d);
int     ggml_backend_cuda_dflash2_taps(const ggml_cuda_dflash2 * d, int32_t * layers, int max);
int32_t ggml_backend_cuda_dflash2_mask_token(const ggml_cuda_dflash2 * d);
void    ggml_backend_cuda_dflash2_reset(ggml_cuda_dflash2 * d);
void    ggml_backend_cuda_dflash2_reset_slot(ggml_cuda_dflash2 * d, int slot);
void    ggml_backend_cuda_dflash2_truncate(ggml_cuda_dflash2 * d, int64_t pos_from);
void    ggml_backend_cuda_dflash2_truncate_slot(ggml_cuda_dflash2 * d, int slot, int64_t pos_from);
void    ggml_backend_cuda_dflash2_set_max_drafts(ggml_cuda_dflash2 * d, int n);
bool    ggml_backend_cuda_dflash2_context_host(ggml_cuda_dflash2 * d, const float * taps_host, int64_t n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_context_host_slot(ggml_cuda_dflash2 * d, int slot, const float * taps_host, int64_t n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_ptrs_local(const ggml_cuda_dflash2 * d, const float * const * layers, int n_layers);
bool    ggml_backend_cuda_dflash2_context_dev(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, int64_t n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_context_dev_slot(ggml_cuda_dflash2 * d, int slot, const float * const * layers, int n_layers, int64_t row0, int64_t n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_context_dev_rows_slot(ggml_cuda_dflash2 * d, int slot, const float * const * layers, int n_layers, const int32_t * row_idxs, int n, int64_t pos0);
bool    ggml_backend_cuda_dflash2_draft(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                        int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs);
bool    ggml_backend_cuda_dflash2_draft_batch(ggml_cuda_dflash2 * d, const ggml_cuda_dflash2_draft_req * reqs, int n_reqs,
                                              const float * const * dev_layers, int n_layers);
bool    ggml_backend_cuda_dflash2_read_dev_taps(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, int n_rows, float * out_host);
size_t  ggml_backend_cuda_dflash2_state_size(const ggml_cuda_dflash2 * d, int64_t ring_hi);
size_t  ggml_backend_cuda_dflash2_get_state(ggml_cuda_dflash2 * d, int64_t ring_hi, void * dst, size_t dst_cap);
size_t  ggml_backend_cuda_dflash2_get_state_slot(ggml_cuda_dflash2 * d, int slot, int64_t ring_hi, void * dst, size_t dst_cap);
bool    ggml_backend_cuda_dflash2_set_state(ggml_cuda_dflash2 * d, const void * src, size_t src_len, int64_t * out_ring_hi);
bool    ggml_backend_cuda_dflash2_set_state_slot(ggml_cuda_dflash2 * d, int slot, const void * src, size_t src_len, int64_t * out_ring_hi);
// Dynamic prefill VRAM reclamation (Phase 2B): shadow tiled weights in host RAM, release initial cudaMalloc so
// moe-cache sizes its slab with full VRAM, then borrow/give_back [blob | dhead | rings] on demand.
void    ggml_backend_cuda_dflash2_set_init_moe_session(void * moe_session);
bool    ggml_backend_cuda_dflash2_prepare_evict(ggml_cuda_dflash2 * d);
bool    ggml_backend_cuda_dflash2_bind_moe_cache(ggml_cuda_dflash2 * d, void * moe_session);
bool    ggml_backend_cuda_dflash2_evict_vram(ggml_cuda_dflash2 * d);
bool    ggml_backend_cuda_dflash2_restore_vram(ggml_cuda_dflash2 * d);
bool    ggml_backend_cuda_dflash2_is_evicted(const ggml_cuda_dflash2 * d);
size_t  ggml_backend_cuda_dflash2_evictable_bytes(const ggml_cuda_dflash2 * d);
int     ggml_backend_cuda_dflash2_debug_top(ggml_cuda_dflash2 * d, int32_t * tok, float * val);
bool    ggml_backend_cuda_dflash2_debug_rows(ggml_cuda_dflash2 * d, int stage, float * out);
