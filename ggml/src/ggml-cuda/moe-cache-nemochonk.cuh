#pragma once

// NemoChonk-specific 2-matrix ungated clamped-ReLU^2 MoE helpers for moe-cache.cu.
// Kept isolated from gated (SwiGLU / Agnes) paths.

#include "common.cuh"

// Matches ungated ReLU^2 MoE chains starting at cgraph->nodes[i]:
//   Clamped (NemoChonk, 7 nodes, skip=6):
//     i+0: up = MUL_MAT_ID -> scale(1/clamp) -> tanh -> scale(clamp) -> relu -> sqr -> down = MUL_MAT_ID
//   Unclamped (Nemotron-H MoE / Cascade-3, 4 nodes, skip=3):
//     i+0: up = MUL_MAT_ID -> relu -> sqr -> down = MUL_MAT_ID
// Returns true and populates up_out, down_out, clamp_out (16.0f or 0.0f), and skip_out (6 or 3) on match.
bool ggml_cuda_nemochonk_match_ungated_moe(
        const struct ggml_cgraph * cgraph, int i,
        struct ggml_tensor ** up_out,
        struct ggml_tensor ** down_out,
        float * clamp_out,
        int * skip_out = nullptr);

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

// WP 3.1/3.3: On-GPU transposer from row-major MXFP4 [I_cols, L_rows] to column-major striped MXFP4
// (identical byte layout to ggml_repack_mxfp4_row_to_col). Enables GGML_MOE_SPARSE_W2=1 on VRAM cache
// slots even when host RAM is read-only (valinor-memd / Windows mmap / Linux mmap).
void ggml_cuda_nemochonk_repack_mxfp4_row_to_col(
        const void * d_src_row_major,
        void * d_dst_col_major,
        int64_t I_cols,
        int64_t L_rows,
        cudaStream_t stream);

// WP 3.3 (GGML_MOE_SPARSE_W2=1): GPU decode sparse-column W2 kernel for column-major striped MXFP4.
// Fuses clamped-ReLU^2 + wave-ballot exact-zero compaction + burst-fetched sparse column GEMV
// directly from raw FP32 `up_f32` [n_ff, rows] into `dst` [n_embd, rows], bypassing Q8_1 quantization.
// Optional `groups` (groups_of(plan)) deduplicates shared-expert weight reads across up to MOE_GROUP_COLS tokens.
void ggml_cuda_nemochonk_sparse_w2_col_mxfp4(
        const float * up_f32,
        const uint64_t * plan_down,
        float * dst,
        int64_t n_ff,
        int64_t n_embd,
        int rows,
        float clamp_limit,
        cudaStream_t stream,
        const int32_t * groups = nullptr);

// Stage 4: Fused RDNA3 FP16 WMMA streaming prefill for host-backed ungated MoE (NemoChonk).
// Kill switch: GGML_CUDA_NEMOCHONK_PREFILL_F16=0
// Chunk size override: GGML_CUDA_NEMOCHONK_PREFILL_CHUNK=N (default 16 experts per half-buffer)
// WP 4.1: GGML_CUDA_NEMOCHONK_PREFILL_RING=1 (dynamic multi-slot ring, up to 12 parts),
//         GGML_CUDA_MOE_RING_PROMOTE=1 (zero-copy / priority promotion of hottest intact streamed experts)
// WP 4.2: GGML_CUDA_MOE_PREFILL_CPU_SPLIT=1 (hybrid CPU + PCIe cold-expert prefill split)
// WP 4.3: LLAMA_NEMOCHONK_PREFILL_HOIST=1 (pre-mixer routing hoist + async D2H of ids)
bool   ggml_cuda_nemochonk_prefill_f16_enabled();
bool   ggml_cuda_nemochonk_prefill_ring_enabled();
bool   ggml_cuda_nemochonk_prefill_nvme_overlap_enabled();
int    ggml_cuda_nemochonk_prefill_chunk_experts();
size_t ggml_cuda_nemochonk_prefill_zone_bytes(int cc, const struct ggml_tensor * up_w, const struct ggml_tensor * down_w);

// WP 4.1: candidate hot streamed expert still intact in staging memory at layer end
struct ggml_cuda_nemochonk_staged_expert {
    int32_t expert     = -1;
    int32_t token_rows = 0;
    void *  up_ptr     = nullptr;
    void *  dn_ptr     = nullptr;
};

// WP 4.3: called right after hoisted topk_moe completes (before GDP/MQA mixer) to start non-blocking
// async D2H of routing ids (+ optional latent) and record a lightweight completion event.
void ggml_cuda_nemochonk_prefill_hoist_notify(
        ggml_backend_cuda_context & ctx,
        const struct ggml_tensor * ids,
        const struct ggml_tensor * latent_opt);

// Called after routing, before any H2D copies. Only nonresident experts with rows need I/O.
// When begin/wait_range/finish are non-null and GGML_CUDA_NEMOCHONK_PREFILL_NVME_OVERLAP!=0,
// prefill_exec submits O_DIRECT reads asynchronously while immediately running resident and
// already-in-RAM-arena experts.
struct ggml_cuda_nc_arena_sources {
    void * context;
    void (*acquire)(void *, const std::vector<int32_t> &, const void **, const void **);
    int  (*begin)(void *,
                  const std::vector<int32_t> &,
                  const void **,
                  const void **,
                  std::vector<int32_t> * ready_out,
                  std::vector<int32_t> * pending_out,
                  std::vector<int32_t> * mapping_out);
    void (*wait_range)(void *,
                       const int32_t * experts,
                       int count,
                       const void **,
                       const void **);
    void (*finish)(void *,
                   const std::vector<int32_t> &,
                   const void **,
                   const void **);
};

// Executes the 7-node ungated NemoChonk prefill block at cgraph->nodes[i] using RDNA3 FP16 WMMA:
// - All resident owned experts (res_up[e] != 0 && res_dn[e] != 0) execute immediately in-place from moe-cache VRAM.
// - Missed owned experts stream over PCIe via copy_stream into multi-slot ring overlapped with WMMA compute,
//   optionally splitting lowest-token-count cold experts onto CPU concurrently (WP 4.2).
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
        int64_t * out_copied,
        bool tp_split = false,
        std::vector<ggml_cuda_nemochonk_staged_expert> * out_intact_staged = nullptr,
        const ggml_cuda_nc_arena_sources * arena = nullptr);

// Synchronizes any in-flight Stage 4 compute/copy work on `device` before unpinning resident cache slots
// or returning the lent staging zone to moe-cache.
void ggml_cuda_nemochonk_prefill_drain(int device, bool log_stats);

// Synchronizes only the latest async H2D copy event on `device` (not compute_stream), so host arena
// slots read by the previous layer's H2D copies can be released without stalling GPU compute.
void ggml_cuda_nemochonk_prefill_wait_copy(int device);

// Returns true when `device` has an active partial host expert arena in the current moe-cache session.
bool ggml_cuda_moe_device_has_arena(int device);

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
    int   start_idx   = -1;
    int   n_nodes     = 0;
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

// WP 5.3 (GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH=1): Single-stream fused shared-expert + resident-routed-expert
// launches (0 extra HW queues, HIP-graph safe) and single-launch fused router + latent_down decode kernel.
bool ggml_cuda_nemochonk_fuse_shexp_enabled();

bool ggml_cuda_nemochonk_fused_ffn1_ffn2_supported(
        ggml_type routed_up_type,
        ggml_type routed_dn_type,
        bool down_is_col_mxfp4,
        const ggml_cuda_nemochonk_shexp_match & m,
        int64_t n_embd_routed,
        int64_t n_ff_routed);

void ggml_cuda_nemochonk_fused_ffn1_ffn2(
        ggml_backend_cuda_context & ctx,
        ggml_type routed_up_type,
        ggml_type routed_dn_type,
        bool down_is_col_mxfp4,
        const char * q8_act_routed,
        const uint64_t * plan,
        const int32_t * act_ids_dev,
        float * glu_routed,
        char * q8_mid_routed,
        float * down_routed,
        int64_t n_embd_routed,
        int64_t n_ff_routed,
        int64_t padded_ff_routed,
        int rows_routed,
        int n_tokens,
        float clamp_routed,
        const ggml_cuda_nemochonk_shexp_match & sx,
        char * q8_sx_x_buf,
        char * q8_sx_mid_buf,
        cudaStream_t stream);

bool ggml_cuda_nemochonk_fused_router_latent_supported(
        const ggml_tensor * w0, const ggml_tensor * d0,
        const ggml_tensor * w1, const ggml_tensor * d1,
        const ggml_tensor * x);

void ggml_cuda_nemochonk_fused_router_latent(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w0, ggml_tensor * d0,
        const ggml_tensor * w1, ggml_tensor * d1,
        const ggml_tensor * x);
