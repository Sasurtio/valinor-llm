#include "common.cuh"
#include "ssm-conv.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)
};

// Tier 2B (GGML_CUDA_GDP_FUSED_DECODE=1): single-kernel fused NemoChonk decode GDP
// (conv+silu + qk_l2_norm + 3x Householder recurrence + replay/rollback + silu(g)*out -> RMSNorm(64) * ssm_norm).
struct ggml_cuda_gdp_fused_decode_args {
    const float * q_proj = nullptr;
    const float * k_proj = nullptr;
    const float * v_proj = nullptr;
    const float * g_proj = nullptr;
    const float * conv_state = nullptr;
    const int32_t * conv_ids = nullptr;
    int64_t conv_row_stride = 0;
    const float * conv_w = nullptr;
    int64_t conv_w_stride = 0;
    ggml_cuda_ssm_conv_slots conv_slots;
    float qk_eps   = 1e-6f;
    float qk_scale = 1.0f;
    const float * g_d    = nullptr;
    const float * beta_d = nullptr;
    int64_t sg1 = 0, sg2 = 0, sb1 = 0, sb2 = 0;
    // Optional inline gdn_gates: when gate_dt != nullptr, g_d is raw alpha_proj and beta_d is raw beta_proj
    const float * gate_dt = nullptr;
    const float * gate_sa = nullptr;
    float gate_cmin = 0.0f;
    float gate_cmax = 0.0f;
    int   gate_has_clamp = 0;
    const float * ssm_state_in  = nullptr;
    const int32_t * ssm_state_ids = nullptr;
    int64_t ssm_state_row_stride = 0;
    float * ssm_state_out = nullptr;
    int64_t ssm_state_slot_stride = 0;
    int K = 1;
    float * stash = nullptr;
    const int * ctl = nullptr;
    int64_t stash_row = 0;
    int64_t stash_w   = 0;
    int replay_mode   = 0;
    const float * ssm_norm = nullptr;
    float norm_eps = 1e-5f;
    float * dst = nullptr;
    void * dst_q8_1 = nullptr;
    int64_t q_stride = 0, k_stride = 0, v_stride = 0, g_proj_stride = 0, dst_stride = 0;
    int64_t H = 0;
    int64_t n_tokens = 0;
};

bool ggml_cuda_gdp_fused_decode_enabled();
void ggml_cuda_op_gdp_fused_decode(ggml_backend_cuda_context & ctx, const ggml_cuda_gdp_fused_decode_args & args);

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// the deferred commit of a replayed node alone (its prefix), made at the start of the graph (ggml_cuda_gdn_precommit)
void ggml_cuda_op_gated_delta_net_commit(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        struct ggml_cuda_gated_delta_net_fused_cache cache);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the GET_ROWS node behind a gated delta net's state (through reshapes) when the graph evaluation
// left that gather to the kernel, nullptr otherwise
const ggml_tensor * ggml_cuda_gdn_state_gather_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * state);

// whether the multi-task kernel takes this gated delta net (mk.cuh)
bool ggml_cuda_gdn_mk_recordable(const ggml_tensor * dst);

// the deferred commits of a speculative decoder's gated delta nets made apart, as soon as the host knows the accepted
// tokens (llama_memory_recurrent::gdn_commit_now): one kernel for all layers on a stream of its own, of normal priority
// (under HRX the primary queue, idle while serving), overlapping the draft; the next graph with a gated delta net waits
// for it (ggml_cuda_gdn_commit_join). states[l]: the sequence's state row of layer l (in place), stashes[l]: its stash.
// false when GGML_CUDA_GDN_COMMIT_ASYNC=0 or the layout does not qualify (the next graph then replays in its kernels)
bool ggml_cuda_gdn_commit_async(int device, float * const * states, float * const * stashes, int n_layers,
        int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half);
// the stream waits for a pending commit of its device if the graph has a gated delta net
void ggml_cuda_gdn_commit_join(int device, cudaStream_t stream, const ggml_cgraph * cgraph);
// the host waits for a pending commit (before reading or writing the states from the host)
void ggml_cuda_gdn_commit_wait(int device);
