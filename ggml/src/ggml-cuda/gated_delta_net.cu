#include "gated_delta_net.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"
#include "ggml-cuda/common.cuh"

#include "gdn-body.cuh"
#include "mk.cuh"
#include "gdn-wmma.cuh"
#include "gdp-wmma-nemochonk.cuh"
#include "ggml-backend-impl.h"

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp, bool replay = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const gated_delta_net_args a) {
    gated_delta_net_body<S_v, KDA, keep_rs_t, cols_per_warp, replay>(a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.y,
                                                                      blockDim.y, threadIdx.x);
}

template <bool KDA, bool keep_rs_t, bool replay>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * state_ids, int64_t state_row_stride,
        const gdn_replay_args & rp, cudaStream_t stream, ggml_cuda_mk * mk = nullptr, int snap_stride = 1) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled. A single token keeps one column per warp:
    // its pass is mostly the read of the state, probably better spread over four times more CTAs (replay, RDNA3:
    // one-token passes -0.4 %; from 3 tokens on, four columns are as fast or faster)
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = n_tokens == 1 ? 1 : gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    gated_delta_net_args a;
    a.q = q_d; a.k = k_d; a.v = v_d; a.g = g_d; a.beta = b_d; a.curr_state = s_d; a.dst = dst_d; a.state = state_d;
    static const int st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    static const int vec4_env = [] { const char * e = getenv("GGML_CUDA_GDN_VEC4"); return e == nullptr ? 1 : atoi(e); }();
    a.st_slc = st_slc;
    const bool align_ok = S_v == 128 && cols_per_warp == 1 && !KDA &&
        ((uintptr_t) q_d & 15u) == 0 && ((uintptr_t) k_d & 15u) == 0 &&
        ((uintptr_t) s_d & 15u) == 0 && ((uintptr_t) state_d & 15u) == 0 &&
        (sq1 % 4 == 0) && (sq2 % 4 == 0) && (sq3 % 4 == 0) &&
        (state_row_stride % 4 == 0) && (state_slot_stride % 4 == 0) &&
        (!replay || (rp.stash != nullptr && ((uintptr_t) rp.stash & 15u) == 0 && (rp.row % 4 == 0)));
    a.vec4 = (vec4_env != 0 && align_ok) ? 1 : 0;
    a.H = H; a.n_tokens = n_tokens; a.n_seqs = n_seqs; a.sq1 = sq1; a.sq2 = sq2; a.sq3 = sq3; a.sv1 = sv1; a.sv2 = sv2; a.sv3 = sv3;
    a.sb1 = sb1; a.sb2 = sb2; a.sb3 = sb3;
    a.neqk1_magic = init_fastdiv_values(neqk1); a.rq3_magic = init_fastdiv_values(rq3);
    a.scale = scale; a.state_slot_stride = state_slot_stride; a.K = K; a.state_ids = state_ids; a.state_row_stride = state_row_stride;
    a.rp = rp; a.gz = (int) grid_dims.z; a.nwarps = num_warps; a.snap_stride = snap_stride;
    // the multi-task kernel takes it (mk.cuh): S_v 128, four columns and four warps, no KDA or kept states;
    // replay allowed under GGML_CUDA_MK_GDN_REPLAY (default 1; 0 disables) using dedicated k_mk_chain128<true>
    static const bool mk_gdn_replay = !getenv("GGML_CUDA_MK_GDN_REPLAY") || atoi(getenv("GGML_CUDA_MK_GDN_REPLAY")) != 0;
    if (mk && S_v == 128 && !KDA && !keep_rs_t && (!replay || (mk_gdn_replay && rp.mode == 0)) &&
            cols_per_warp == gdn_cols_per_warp && num_warps == 4 &&
            warp_size == 32 && ggml_cuda_mk_add_gdn(mk, a)) {
        return;
    }
    ggml_cuda_mk_direct(mk, stream);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<16, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<16, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        case 32:
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<32, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<32, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        case 64: {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<64, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<64, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<128, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<128, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

// Rectangular Householder Gated Delta Product (NemoChonk): S_k=128, S_v=64, R=3 Householder updates per token
// Decay expf(g) applied once at step u=0; query readout q . S computed once at step u=R-1.
// State layout: [S_k, S_v, H, n_seqs] (column col in 0..S_v-1 holds S_k contiguous floats).
struct gdp_hh_args {
    const float * q; const float * k; const float * v; const float * g; const float * beta; const float * curr_state;
    float * dst; float * state;
    int64_t H, n_tokens, n_seqs;
    int64_t sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sg1, sg2, sg3, sb1, sb2, sb3;
    float scale;
    int64_t state_slot_stride;
    int K;
    const int32_t * state_ids;
    int64_t state_row_stride;
    gdn_replay_args rp;
    int st_slc;
};

template <int S_k, int S_v, int R, bool keep_rs_t, int cols_per_warp, bool replay = false>
static __device__ __forceinline__ void gated_delta_net_householder_body(
        const gdp_hh_args & a, const uint32_t h_idx, const uint32_t sequence, const uint32_t bz,
        const int ty, const int nwarps, const int lane) {
    constexpr int warp_size     = 32;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_k / lanes_per_col;
    static_assert(S_k % lanes_per_col == 0, "S_k must be a multiple of lanes_per_col");

    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col         = (bz * nwarps + ty) * cols_per_warp + col_in_warp;
    if (col >= S_v) {
        return;
    }

    const int64_t H        = a.H;
    const int64_t n_tokens = a.n_tokens;
    const int64_t state_in_offset  = (a.state_ids != nullptr ? (int64_t) a.state_ids[sequence] * a.state_row_stride
                                                             : (int64_t) sequence * H * S_k * S_v) + h_idx * S_k * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_k * S_v;
    const float * curr_state = a.curr_state + state_in_offset + col * S_k;
    float *       state      = a.state + state_out_offset;
    float *       attn_data  = a.dst + (sequence * n_tokens * H + h_idx) * S_v;

    float s_shard[rows_per_lane];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = curr_state[r * lanes_per_col + lane_in_col];
    }

    // WP 2.3 (LLAMA_NEMOCHONK_GDP_REPLAY=1): deferred-commit replay for Householder GDP
    // Stash row layout: k [S_k * H * R], v [S_v * H * R], g [H], beta [H * R]
    bool          defer = false;
    float *       st_wr = nullptr;
    const int64_t off_v = (int64_t) S_k * H * R;
    const int64_t off_g = off_v + (int64_t) S_v * H * R;
    const int64_t off_b = off_g + H;
    if constexpr (replay) {
        const auto & rp         = a.rp;
        const int *  ctl_s      = rp.ctl ? (rp.ctl + 4 * sequence) : nullptr;
        const int    n_prefix   = rp.mode == 2 ? 0 : (ctl_s ? ctl_s[0] : rp.imm[0]);
        const int    read_half  = ctl_s ? ctl_s[1] : rp.imm[1];
        defer                   = ctl_s ? (ctl_s[2] != 0) : true;
        const int    stash_slot = ctl_s ? ctl_s[3] : 0;
        if (rp.mode == 1 && n_prefix == 0 && curr_state - col * S_k == state) {
            return;
        }
        float *       st_base = rp.stash + (int64_t) stash_slot * (2 * rp.w * rp.row);
        const float * st_rd   = st_base + (int64_t) read_half * rp.w * rp.row;
        st_wr                 = st_base + (int64_t) (1 - read_half) * rp.w * rp.row;
        for (int t = 0; t < n_prefix; ++t) {
            const float * row   = st_rd + t * rp.row;
            const float   g_val = expf(row[off_g + h_idx]);
#pragma unroll
            for (int u = 0; u < R; ++u) {
                const int64_t uh     = u * H + h_idx;
                const float * k_tu   = row + uh * S_k;
                const float   v_col  = row[off_v + uh * S_v + col];
                const float   beta_u = row[off_b + uh];
                float k_reg[rows_per_lane];
                float kv_shard = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int i = r * lanes_per_col + lane_in_col;
                    k_reg[r] = k_tu[i];
                    kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
                }
                const float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);
                if (u == 0) {
                    const float delta_col = (v_col - g_val * kv_col) * beta_u;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; ++r) {
                        s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
                    }
                } else {
                    const float delta_col = (v_col - kv_col) * beta_u;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; ++r) {
                        s_shard[r] = fmaf(k_reg[r], delta_col, s_shard[r]);
                    }
                }
            }
        }
        if (defer && rp.mode != 2 && !(n_prefix == 0 && curr_state - col * S_k == state)) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                gdn_store_state(&state[col * S_k + r * lanes_per_col + lane_in_col], s_shard[r], a.st_slc);
            }
        }
        if (rp.mode == 1) {
            return;
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float g_raw = a.g[sequence * a.sg3 + t * a.sg2 + h_idx * a.sg1];
        const float g_val = expf(g_raw);
        float * wr_row = nullptr;
        const bool first_col = (bz == 0 && ty == 0 && col_in_warp == 0);
        if constexpr (replay) {
            if (defer) {
                wr_row = st_wr + t * a.rp.row;
                if (first_col && lane == 0) {
                    wr_row[off_g + h_idx] = g_raw;
                }
            }
        }

#pragma unroll
        for (int u = 0; u < R; ++u) {
            const int64_t uh = u * H + h_idx;
            const float * k_tu   = a.k + sequence * a.sk3 + t * a.sk2 + uh * a.sk1;
            const float * v_tu   = a.v + sequence * a.sv3 + t * a.sv2 + uh * a.sv1;
            const float   beta_u = a.beta[sequence * a.sb3 + t * a.sb2 + uh * a.sb1];

            float k_reg[rows_per_lane];
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = k_tu[i];
                kv_shard = fmaf(s_shard[r], k_reg[r], kv_shard);
            }
            if constexpr (replay) {
                if (defer) {
                    if (first_col) {
#pragma unroll
                        for (int r = 0; r < rows_per_lane; ++r) {
                            wr_row[uh * S_k + r * lanes_per_col + lane_in_col] = k_reg[r];
                        }
                    }
                    if (lane_in_col == 0) {
                        wr_row[off_v + uh * S_v + col] = v_tu[col];
                    }
                    if (first_col && lane == 0) {
                        wr_row[off_b + uh] = beta_u;
                    }
                }
            }
            const float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            if (u == 0) {
                const float delta_col = (v_tu[col] - g_val * kv_col) * beta_u;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    s_shard[r] = fmaf(g_val, s_shard[r], k_reg[r] * delta_col);
                }
            } else if (u < R - 1) {
                const float delta_col = (v_tu[col] - kv_col) * beta_u;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    s_shard[r] = fmaf(k_reg[r], delta_col, s_shard[r]);
                }
            } else {
                const float delta_col = (v_tu[col] - kv_col) * beta_u;
                const float * q_t = a.q + sequence * a.sq3 + t * a.sq2 + h_idx * a.sq1;
                float attn_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int i = r * lanes_per_col + lane_in_col;
                    s_shard[r]   = fmaf(k_reg[r], delta_col, s_shard[r]);
                    attn_partial = fmaf(s_shard[r], q_t[i], attn_partial);
                }
                const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);
                if (lane_in_col == 0) {
                    attn_data[col] = attn_col * a.scale;
                }
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot < a.K) {
                float * dst_state = state + target_slot * a.state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    dst_state[col * S_k + r * lanes_per_col + lane_in_col] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (!defer) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                gdn_store_state(&state[col * S_k + r * lanes_per_col + lane_in_col], s_shard[r], a.st_slc);
            }
        }
    }
}

template <int S_k, int S_v, int R, bool keep_rs_t, int cols_per_warp, bool replay = false>
__global__ void __launch_bounds__(32 * 4, 2)
gated_delta_net_householder_cuda(const gdp_hh_args a) {
    gated_delta_net_householder_body<S_k, S_v, R, keep_rs_t, cols_per_warp, replay>(
        a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.y, blockDim.y, threadIdx.x);
}

bool ggml_cuda_elided_rescued(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node);   // ggml-cuda.cu

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache, int mode = 0) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = neq0;
    const int64_t S_v      = nev0;
    const int64_t H        = src_state->ne[2];
    const int64_t r_hh     = ggml_get_op_params_i32(dst, 2) > 1 ? ggml_get_op_params_i32(dst, 2) : 1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    if (r_hh > 1 || S_k != S_v) {
        GGML_ASSERT(r_hh == 3 && S_k == 128 && S_v == 64 && neq1 == H && neq3 == n_seqs);
        const float * q_d = (const float *) src_q->data;
        const float * k_d = (const float *) src_k->data;
        const float * v_d = (const float *) src_v->data;
        const float * g_d = (const float *) src_g->data;
        const float * b_d = (const float *) src_beta->data;
        const float * s_d = (const float *) src_state->data;
        float *       dst_d = (float *) dst->data;

        const int32_t * state_ids = nullptr;
        int64_t state_row_stride  = 0;
        if (const ggml_tensor * gather = ggml_cuda_gdn_state_gather_of(ctx, src_state)) {
            s_d              = (const float *) gather->src[0]->data;
            state_ids        = (const int32_t *) gather->src[1]->data;
            state_row_stride = (int64_t) (gather->src[0]->nb[1] / sizeof(float));
        }

        const int K = ggml_get_op_params_i32(dst, 0);
        const bool keep_rs = K > 1;
        float * state_d = dst_d + S_v * H * n_tokens * n_seqs;
        int64_t state_slot_stride = S_k * S_v * H * n_seqs;
        if (cache != nullptr) {
            state_d           = cache->data;
            state_slot_stride = cache->slot_stride;
        }

        static const int hh_st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
        const ggml_tensor * stash = dst->src[6];
        gdn_replay_args hh_rp = { nullptr, nullptr, 0, 0, H * r_hh, 0, { 0, 0 } };
        if (stash != nullptr) {
            GGML_ASSERT(!keep_rs);
            hh_rp.stash = (float *) stash->data;
            hh_rp.ctl   = (const int *) dst->src[7]->data;
            hh_rp.row   = stash->ne[0];
            hh_rp.w     = stash->ne[1] / 2;
            hh_rp.mode  = mode;
            if (mode == 1) {
                gdp_hh_args ca = {};
                ca.curr_state = s_d; ca.state = state_d;
                ca.H = H; ca.n_tokens = 0; ca.n_seqs = n_seqs;
                ca.scale = 1.0f / sqrtf((float) S_k);
                ca.state_slot_stride = state_slot_stride; ca.K = 1;
                ca.state_ids = state_ids; ca.state_row_stride = state_row_stride;
                ca.rp = hh_rp; ca.st_slc = hh_st_slc;
                const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                int num_warps = 4;
                while (num_warps > 1 && H * n_seqs * (S_v / (gdn_cols_per_warp * num_warps)) < nsm) { num_warps /= 2; }
                dim3 grid_dims(H, n_seqs, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
                dim3 block_dims(32, num_warps, 1);
                const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
                ggml_cuda_mk_direct(ctx.mk, ctx.stream());
                ggml_cuda_kernel_launch(gated_delta_net_householder_cuda<128, 64, 3, false, gdn_cols_per_warp, true>, lp, ca);
                return;
            }
            if (mode == 2) {
                s_d              = state_d;
                state_ids        = nullptr;
                state_row_stride = 0;
            }
        }

        if (ggml_cuda_gdp_wmma_usable(dst)) {
            if (stash != nullptr) {
                // Replay any deferred prefix onto state_d before running the chunked WMMA kernel
                gdp_hh_args ca = {};
                ca.curr_state = s_d; ca.state = state_d;
                ca.H = H; ca.n_tokens = 0; ca.n_seqs = 1;
                ca.scale = 1.0f / sqrtf((float) S_k);
                ca.state_slot_stride = state_slot_stride; ca.K = 1;
                ca.state_ids = state_ids; ca.state_row_stride = state_row_stride;
                ca.rp = hh_rp; ca.st_slc = hh_st_slc;
                const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
                int num_warps = 4;
                while (num_warps > 1 && H * (S_v / (gdn_cols_per_warp * num_warps)) < nsm) { num_warps /= 2; }
                dim3 grid_dims(H, 1, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
                dim3 block_dims(32, num_warps, 1);
                const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
                ggml_cuda_mk_direct(ctx.mk, ctx.stream());
                ggml_cuda_kernel_launch(gated_delta_net_householder_cuda<128, 64, 3, false, gdn_cols_per_warp, true>, lp, ca);
                s_d              = state_d;
                state_ids        = nullptr;
                state_row_stride = 0;
            }
            const int64_t wmma_tokens   = keep_rs ? (n_tokens - K) : n_tokens;
            const size_t  tp_bytes      = ggml_cuda_gdp_wmma_scratch_size(wmma_tokens, H);
            const size_t  mid_state_off = (tp_bytes + 255u) & ~size_t(255);
            const size_t  mid_bytes     = keep_rs ? (size_t) H * (size_t) S_k * (size_t) S_v * sizeof(float) : 0;
            ggml_cuda_pool_alloc<char> pool_scratch(ctx.pool(), mid_state_off + mid_bytes);
            float * mid_state = keep_rs ? reinterpret_cast<float *>(pool_scratch.get() + mid_state_off) : state_d;

            ggml_cuda_gdp_wmma_args wa;
            wa.q = q_d; wa.k = k_d; wa.v = v_d; wa.g = g_d; wa.beta = b_d; wa.curr_state = s_d;
            wa.dst = dst_d; wa.state = mid_state;
            wa.scratch = pool_scratch.get();
            wa.H = H; wa.n_tokens = wmma_tokens;
            wa.sq1 = nbq1 / sizeof(float); wa.sq2 = nbq2 / sizeof(float);
            wa.sk1 = nbk1 / sizeof(float); wa.sk2 = nbk2 / sizeof(float);
            wa.sv1 = nbv1 / sizeof(float); wa.sv2 = nbv2 / sizeof(float);
            wa.sg1 = src_g->nb[1] / sizeof(float); wa.sg2 = src_g->nb[2] / sizeof(float);
            wa.sb1 = nbb1 / sizeof(float); wa.sb2 = nbb2 / sizeof(float);
            wa.scale = 1.0f / sqrtf((float) S_k);
            wa.state_ids = state_ids;
            wa.state_row_stride = state_row_stride;
            ggml_cuda_mk_direct(ctx.mk, ctx.stream());
            ggml_cuda_gdp_wmma_launch(wa, ctx.stream());

            if (!keep_rs) {
                return;
            }
            // Finish the final K tokens on the scalar Householder kernel to populate all K rollback snapshots.
            gdp_hh_args tail_a;
            tail_a.q = q_d + wmma_tokens * wa.sq2;
            tail_a.k = k_d + wmma_tokens * wa.sk2;
            tail_a.v = v_d + wmma_tokens * wa.sv2;
            tail_a.g = g_d + wmma_tokens * wa.sg2;
            tail_a.beta = b_d + wmma_tokens * wa.sb2;
            tail_a.curr_state = mid_state;
            tail_a.dst = dst_d + (int64_t) S_v * H * wmma_tokens;
            tail_a.state = state_d;
            tail_a.H = H; tail_a.n_tokens = K; tail_a.n_seqs = 1;
            tail_a.sq1 = wa.sq1; tail_a.sq2 = wa.sq2; tail_a.sq3 = nbq3 / sizeof(float);
            tail_a.sk1 = wa.sk1; tail_a.sk2 = wa.sk2; tail_a.sk3 = nbk3 / sizeof(float);
            tail_a.sv1 = wa.sv1; tail_a.sv2 = wa.sv2; tail_a.sv3 = nbv3 / sizeof(float);
            tail_a.sg1 = wa.sg1; tail_a.sg2 = wa.sg2; tail_a.sg3 = src_g->nb[3] / sizeof(float);
            tail_a.sb1 = wa.sb1; tail_a.sb2 = wa.sb2; tail_a.sb3 = nbb3 / sizeof(float);
            tail_a.scale = wa.scale;
            tail_a.state_slot_stride = state_slot_stride;
            tail_a.K = K;
            tail_a.state_ids = nullptr;
            tail_a.state_row_stride = 0;
            tail_a.rp = {};
            tail_a.st_slc = hh_st_slc;
            const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
            int num_warps = 4;
            while (num_warps > 1 && H * (S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
                num_warps /= 2;
            }
            dim3 grid_dims(H, 1, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
            dim3 block_dims(32, num_warps, 1);
            const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
            ggml_cuda_kernel_launch(gated_delta_net_householder_cuda<128, 64, 3, true, gdn_cols_per_warp>, lp, tail_a);
            return;
        }

        gdp_hh_args a;
        a.q = q_d; a.k = k_d; a.v = v_d; a.g = g_d; a.beta = b_d; a.curr_state = s_d;
        a.dst = dst_d; a.state = state_d;
        a.H = H; a.n_tokens = n_tokens; a.n_seqs = n_seqs;
        a.sq1 = nbq1 / sizeof(float); a.sq2 = nbq2 / sizeof(float); a.sq3 = nbq3 / sizeof(float);
        a.sk1 = nbk1 / sizeof(float); a.sk2 = nbk2 / sizeof(float); a.sk3 = nbk3 / sizeof(float);
        a.sv1 = nbv1 / sizeof(float); a.sv2 = nbv2 / sizeof(float); a.sv3 = nbv3 / sizeof(float);
        a.sg1 = src_g->nb[1] / sizeof(float); a.sg2 = src_g->nb[2] / sizeof(float); a.sg3 = src_g->nb[3] / sizeof(float);
        a.sb1 = nbb1 / sizeof(float); a.sb2 = nbb2 / sizeof(float); a.sb3 = nbb3 / sizeof(float);
        a.scale = 1.0f / sqrtf((float) S_k);
        a.state_slot_stride = state_slot_stride;
        a.K = K;
        a.state_ids = state_ids;
        a.state_row_stride = state_row_stride;
        a.rp = hh_rp;
        a.st_slc = hh_st_slc;

        const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
        const int cols_per_warp = n_tokens == 1 ? 1 : gdn_cols_per_warp;
        int num_warps = 4;
        while (num_warps > 1 && H * n_seqs * (S_v / (cols_per_warp * num_warps)) < nsm) {
            num_warps /= 2;
        }
        dim3 grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
        dim3 block_dims(32, num_warps, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
        ggml_cuda_mk_direct(ctx.mk, ctx.stream());
        if (stash != nullptr) {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_householder_cuda<128, 64, 3, false, 1, true>
                                                       : gated_delta_net_householder_cuda<128, 64, 3, false, gdn_cols_per_warp, true>, lp, a);
        } else if (keep_rs) {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_householder_cuda<128, 64, 3, true, 1>
                                                       : gated_delta_net_householder_cuda<128, 64, 3, true, gdn_cols_per_warp>, lp, a);
        } else {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_householder_cuda<128, 64, 3, false, 1>
                                                       : gated_delta_net_householder_cuda<128, 64, 3, false, gdn_cols_per_warp>, lp, a);
        }
        return;
    }

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    // q and k left by the convolution in the first channels of its output (ggml_cuda_op_ssm_conv_cached, qk_inplace):
    // a row of the output per token, the heads where the norm's own tensor would have them
    const ggml_tensor * qk_in = nullptr;
    if (src_q->view_src != nullptr && src_q->view_src == src_k->view_src) {
        const auto it = ctx.conv_qk_inplace.find(src_q->view_src);
        if (it != ctx.conv_qk_inplace.end()) {
            qk_in = it->second;
            q_d = (const float *) qk_in->data + src_q->view_offs / sizeof(float);
            k_d = (const float *) qk_in->data + src_k->view_offs / sizeof(float);
        }
    }
    GGML_ASSERT((qk_in != nullptr || src_q->view_src == nullptr || !(src_q->view_src->flags & GGML_TENSOR_FLAG_ELIDED) ||
                 ggml_cuda_elided_rescued(&ctx, src_q->view_src)) && "q and k not written: the convolution did not leave them in its output");
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // the state's GET_ROWS left to this kernel (ggml_cuda_gdn_state_gather): read the cache rows
    const int32_t * state_ids        = nullptr;
    int64_t         state_row_stride = 0;
    if (const ggml_tensor * gather = ggml_cuda_gdn_state_gather_of(ctx, src_state)) {
        s_d              = (const float *) gather->src[0]->data;
        state_ids        = (const int32_t *) gather->src[1]->data;
        state_row_stride = (int64_t) (gather->src[0]->nb[1] / sizeof(float));
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state) || state_ids != nullptr);

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = qk_in != nullptr ? qk_in->ne[0] : nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;
    // a token of several recurrence steps: a snapshot every snap_stride steps (ggml_gated_delta_net_set_snap_stride)
    const int snap_stride = ggml_get_op_params_i32(dst, 1) > 1 ? ggml_get_op_params_i32(dst, 1) : 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const bool wmma = ggml_cuda_gdn_wmma_usable(dst);
    // v as a conv output with a row tail (graph_optimize gives one only to a batch the chunked kernels take)
    const bool v_tail = dst->src[2]->view_src != nullptr && (dst->src[2]->view_src->flags & GGML_TENSOR_FLAG_ROW_TAIL) != 0;
    GGML_ASSERT((!v_tail || wmma) && "a conv output with a row tail read by a kernel that does not know it");

    gdn_replay_args rp = { nullptr, nullptr, 0, 0, neqk1 };
    if (const ggml_tensor * stash = dst->src[6]) {
        GGML_ASSERT(!keep_rs);
        rp.stash = (float *) stash->data;
        rp.ctl   = (const int *) dst->src[7]->data;
        rp.row   = stash->ne[0];
        rp.w     = stash->ne[1] / 2;
        // the commits made at the start of the graph (ggml_cuda_gdn_precommit): the prefix alone, then the window
        // on the committed state, read where the commit wrote it
        rp.mode  = mode;
        if (mode != 0) {
            GGML_ASSERT(cache != nullptr && !wmma && !kda);
        }
        if (mode == 1) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, /*n_tokens=*/0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
            return;
        }
        if (mode == 2) {
            s_d              = state_d;
            state_ids        = nullptr;
            state_row_stride = 0;
        }
        // the replayed k rows are read by key head with the q/k head size
        GGML_ASSERT(src_k->ne[0] == S_v);
        if (wmma) {
            // a batch longer than a window is never deferred (llama_memory_recurrent::gdn_ctl_take): the kept tokens
            // of the previous window replayed on the input state alone (no token of the batch), the state after them
            // written where the batch's state goes; then the chunked kernels from there
            GGML_ASSERT(!kda && n_tokens > rp.w);
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, /*n_tokens=*/0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
            s_d              = state_d;
            state_ids        = nullptr;
            state_row_stride = 0;
        } else if (kda) {
            launch_gated_delta_net<true, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        } else {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream,
                mode == 0 ? ctx.mk : nullptr);
        }
        if (!wmma) {
            return;
        }
    }

    if (wmma) {
        // a long batch of one sequence: the chunked recurrence on the matrix cores (gdn-wmma.cu), its T and P in the
        // scheduler's scratch (GGML_SCHED_SCRATCH_SRC) when it gave one, else pool memory
        ggml_cuda_gdn_wmma_args wa = { q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, nullptr, n_tokens,
                                       sq1, sq2, sv1, sv2, sb1, sb2, state_ids, state_row_stride };
        // q, k and v written in FP16 by the conv (its output, their one source)
        wa.f16 = qk_in != nullptr && ctx.conv_out_f16.count(qk_in) > 0;
        // its output in FP16 for the gated norm after it (planned at its node: ggml_cuda_gdn_out16_plan)
        wa.o16 = wa.f16 && ctx.gdn_o16 == dst;
        ctx.gdn_o16      = nullptr;
        ctx.gdn_o16_done = wa.o16 ? dst : nullptr;
        GGML_ASSERT(!wa.f16 || (dst->src[2]->view_src == qk_in && v_tail));
        static bool said = false;
        if (wa.f16 && !said) {
            said = true;
            GGML_LOG_INFO("%s: q, k and v in FP16 from the convolution%s\n", __func__, wa.o16 ? ", output in FP16 for the gated norm" : "");
        }
        const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
        wa.hv = (int) dst->src[2]->ne[1];
        const size_t        need      = ggml_cuda_gdn_wmma_scratch_size(n_tokens, wa.hv);
        ggml_cuda_pool_alloc<char> pool_scratch(ctx.pool());
        wa.scratch = scratch_t && ggml_nbytes(scratch_t) >= need ? scratch_t->data : (void *) pool_scratch.alloc(need);
#ifdef GGML_USE_HIP
        wa.v_tail_T  = v_tail ? n_tokens : 0;
        wa.v_tail_ck = ggml_cuda_ssm_conv_long_t();
        wa.v_tail    = nullptr;
        if (v_tail) {   // the rows past the batch's: the scratch of the conv's window (graph_optimize), at v's channels
            const ggml_tensor * out  = dst->src[2]->view_src;
            const ggml_tensor * ssm  = out->op == GGML_OP_SSM_CONV ? out : out->src[0];
            GGML_ASSERT(ssm != nullptr && ssm->op == GGML_OP_SSM_CONV && ssm->src[0] != nullptr);
            const ggml_tensor * tail = ssm->src[0]->src[GGML_SCHED_SCRATCH_SRC];
            GGML_ASSERT(tail != nullptr && tail->data != nullptr && sv2 == out->ne[0]);
            wa.v_tail = (const float *) tail->data + (v_d - (const float *) out->data);
            if (wa.f16) {   // q and k left in the tail rows too (no k_conv_qk_untail)
                const int ck = (int) wa.v_tail_ck;
                GGML_ASSERT(ck >= 4 && (ck & (ck - 1)) == 0);
                wa.tail_sh  = __builtin_ctz((unsigned) ck);
                wa.tail_l16 = (int) (3 * ((n_tokens + ck - 1) / ck) + 16);
                wa.q_tail = (const float *) tail->data + (q_d - (const float *) out->data);
                wa.k_tail = (const float *) tail->data + (k_d - (const float *) out->data);
            }
        }
#else
        GGML_ASSERT(!v_tail);
#endif
        ggml_cuda_gdn_wmma_launch(wa, stream);
        return;
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream, nullptr, snap_stride);
        } else {
            launch_gated_delta_net<true, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream, nullptr, snap_stride);
        } else {
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream, ctx.mk);
        }
    }
}

// the commits of all layers in one launch (ggml_cuda_gdn_commit_async): the replay of a layer kernel without its
// window (mode 1), the layer from blockIdx.y
constexpr int gdn_commit_max_layers = 96;
struct gdn_commit_layers {
    float * state[gdn_commit_max_layers];
    float * stash[gdn_commit_max_layers];
};

template <int S_v>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_commit_cuda(const gated_delta_net_args a0, const gdn_commit_layers L, const int n_layers, const int lpb) {
    // lpb layers per block, one after the other: few blocks, all resident at once, so that the draft's small kernels
    // on another queue still find room on the CUs
    for (int l = blockIdx.y * lpb; l < (int) (blockIdx.y + 1) * lpb && l < n_layers; l++) {
        gated_delta_net_args a = a0;
        a.curr_state = L.state[l];
        a.state      = L.state[l];
        a.rp.stash   = L.stash[l];
        gated_delta_net_body<S_v, false, false, gdn_cols_per_warp, true>(a, blockIdx.x, 0, blockIdx.z, threadIdx.y,
                                                                         blockDim.y, threadIdx.x);
    }
}

template <int S_k, int S_v, int R>
__global__ void __launch_bounds__(32 * 4, 2)
gated_delta_net_householder_commit_cuda(const gdp_hh_args a0, const gdn_commit_layers L, const int n_layers, const int lpb) {
    for (int l = blockIdx.y * lpb; l < (int) (blockIdx.y + 1) * lpb && l < n_layers; l++) {
        gdp_hh_args a = a0;
        a.curr_state = L.state[l];
        a.state      = L.state[l];
        a.rp.stash   = L.stash[l];
        gated_delta_net_householder_body<S_k, S_v, R, false, gdn_cols_per_warp, true>(
            a, blockIdx.x, 0, blockIdx.z, threadIdx.y, blockDim.y, threadIdx.x);
    }
}

static struct {
    cudaStream_t stream  = nullptr;
    cudaEvent_t  done    = nullptr;
    bool         pending = false;
} g_gdn_commit[GGML_CUDA_MAX_DEVICES];

bool ggml_cuda_gdn_commit_async(int device, float * const * states, float * const * stashes, int n_layers,
        int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half) {
    // under HRX only by default (a stream of its own is a hardware queue more under ROCm, untried on RDNA2):
    // GGML_CUDA_GDN_COMMIT_ASYNC=0 off, 2 under any runtime
    static const int  mode_env = getenv("GGML_CUDA_GDN_COMMIT_ASYNC") ? atoi(getenv("GGML_CUDA_GDN_COMMIT_ASYNC")) : 1;
    static const bool on       = mode_env >= 2 || (mode_env == 1 && ggml_cuda_runtime_is_hrx());
    const bool is_nc_gdp       = (S_v == 64 && n_k_heads == H * 3);
    if (!on || n_layers <= 0 || n_layers > gdn_commit_max_layers || (!is_nc_gdp && S_v != 128) || n_prefix <= 0 ||
            device < 0 || device >= GGML_CUDA_MAX_DEVICES || (!is_nc_gdp && H % n_k_heads != 0)) {
        return false;
    }
    auto & c = g_gdn_commit[device];
    ggml_cuda_set_device(device);
    if (c.stream == nullptr) {
        // normal priority, no queue of its own asked (ggml_cuda_stream_create): under HRX the primary queue
        if (ggml_cuda_stream_create(&c.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            c.stream = nullptr;
            return false;
        }
        GGML_LOG_INFO("%s: the gated delta nets' deferred commits on a stream of their own, as soon as the tokens are accepted\n", __func__);
    }
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int nsm       = ggml_cuda_info().devices[device].nsm;
    // as launch_gated_delta_net for a window of several tokens (the same arithmetic as the replay inside the layer kernel)
    int num_warps = 4;
    while (num_warps > 1 && H * (S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    static const int st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    // GGML_CUDA_GDN_COMMIT_LPB: layers per block (1: a block per layer and column block)
    static const int lpb_env = getenv("GGML_CUDA_GDN_COMMIT_LPB") ? atoi(getenv("GGML_CUDA_GDN_COMMIT_LPB")) : 0;
    const int lpb = lpb_env > 0 ? std::min(lpb_env, n_layers) : n_layers;
    dim3 grid(H, (n_layers + lpb - 1) / lpb, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
    dim3 block(warp_size <= S_v ? warp_size : S_v, num_warps, 1);
    gdn_commit_layers L;
    for (int l = 0; l < n_layers; l++) {
        L.state[l] = states[l];
        L.stash[l] = stashes[l];
    }
    if (is_nc_gdp) {
        gdp_hh_args ha = {};
        ha.H = H; ha.n_tokens = 0; ha.n_seqs = 1;
        ha.scale = 1.0f / sqrtf(128.0f); ha.K = 1;
        ha.st_slc = st_slc;
        ha.rp.ctl = nullptr; ha.rp.row = row; ha.rp.w = w; ha.rp.n_k_heads = n_k_heads; ha.rp.mode = 1;
        ha.rp.imm[0] = n_prefix; ha.rp.imm[1] = half;
        dim3 hh_block(32, num_warps, 1);
        gated_delta_net_householder_commit_cuda<128, 64, 3><<<grid, hh_block, 0, c.stream>>>(ha, L, n_layers, lpb);
    } else {
        gated_delta_net_args a = {};
        a.H = H; a.n_tokens = 0; a.n_seqs = 1;
        a.neqk1_magic = init_fastdiv_values(n_k_heads); a.rq3_magic = init_fastdiv_values(1);
        a.scale = 1.0f / sqrtf((float) S_v); a.K = 1;
        a.st_slc = st_slc;
        a.vec4 = 0;
        a.rp.ctl = nullptr; a.rp.row = row; a.rp.w = w; a.rp.n_k_heads = n_k_heads; a.rp.mode = 1;
        a.rp.imm[0] = n_prefix; a.rp.imm[1] = half;
        a.gz = (int) grid.z; a.nwarps = num_warps;
        gated_delta_net_commit_cuda<128><<<grid, block, 0, c.stream>>>(a, L, n_layers, lpb);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(c.done, c.stream));
    c.pending = true;
    return true;
}

void ggml_cuda_gdn_commit_join(int device, cudaStream_t stream, const ggml_cgraph * cgraph) {
    auto & c = g_gdn_commit[device];
    if (!c.pending) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, c.done, 0));
            c.pending = false;
            return;
        }
    }
}

void ggml_cuda_gdn_commit_wait(int device) {
    auto & c = g_gdn_commit[device];
    if (c.stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaEventSynchronize(c.done));
    }
}

// whether launch_gated_delta_net records this node's kernel in the multi-task kernel (its conditions, mk.cuh)
bool ggml_cuda_gdn_mk_recordable(const ggml_tensor * dst) {
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * g = dst->src[3];
    const int64_t S_v = v->ne[0], H = v->ne[1], n_tokens = v->ne[2], n_seqs = v->ne[3];
    if (ggml_cuda_gdn_wmma_usable(dst)) {
        return false; // the chunked kernels run alone
    }
    if (S_v != 128 || g->ne[0] == S_v || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[6] != nullptr || n_tokens == 1 ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    return num_warps == 4;
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, ctx.gdn_precommit && dst->src[6] != nullptr ? 2 : 0);
}

void ggml_cuda_op_gated_delta_net_commit(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, 1);
}

// ---------------------------------------------------------------------------------------------------------------------
// Tier 2B (GGML_CUDA_GDP_FUSED_DECODE=1): Single-Kernel Fused NemoChonk Decode GDP (T = 1..8, S_k=128, S_v=64, R=3)
// 1 CTA per head (H=24 on 1x GPU, H=12 on 2x TP), 256 threads (8 Wave32s), 3.1 KiB LDS, float4 s[8] in registers.
// Fuses: zero-concat 3-source ssm_conv + SiLU + qk_l2_norm + 3x Householder recurrence (+ deferred replay/rollback)
//        + silu(g_proj) * out -> per-head RMSNorm(v=64) * ssm_norm (+ optional q8_1_out for non-planar wo).
// ---------------------------------------------------------------------------------------------------------------------

struct gdp_fused_dev_args {
    const float * q_proj;
    const float * k_proj;
    const float * v_proj;
    const float * g_proj;
    const float * conv_state;
    const int32_t * conv_ids;
    const float * conv_w;
    ggml_cuda_ssm_conv_slots conv_slots;
    const float * g_d;
    const float * beta_d;
    const float * gate_dt;
    const float * gate_sa;
    const float * ssm_state_in;
    const int32_t * ssm_state_ids;
    float * ssm_state_out;
    float * stash;
    const int * ctl;
    const float * ssm_norm;
    float * dst;
    block_q8_1 * dst_q8_1;
    int64_t conv_row_stride;
    int64_t ssm_state_row_stride;
    int64_t ssm_state_slot_stride;
    int64_t stash_row;
    int64_t stash_w;
    float qk_eps;
    float qk_scale;
    float norm_eps;
    float gdn_scale;
    float gate_cmin;
    float gate_cmax;
    int gate_has_clamp;
    int conv_w_stride;
    int sg1, sg2, sb1, sb2;
    int q_stride, k_stride, v_stride, g_proj_stride, dst_stride;
    int K;
    int replay_mode;
    int H;
    int n_tokens;
    int d_blks;
    int pad_blks;
    int st_slc;
};

static __device__ __forceinline__ float gdp_fused_eval_conv(
        const float * __restrict__ conv_st_base,
        const float * __restrict__ conv_w,
        const int64_t conv_w_stride,
        const float * __restrict__ proj,
        const int64_t proj_stride,
        const int64_t c,
        const int64_t local_c,
        const int t) {
    const float * st = conv_st_base + c * 3;
    const float * wc = conv_w + c * conv_w_stride;
    const float x0 = (t + 0 < 3) ? st[t + 0] : proj[(size_t) (t - 3) * (size_t) proj_stride + (size_t) local_c];
    const float x1 = (t + 1 < 3) ? st[t + 1] : proj[(size_t) (t - 2) * (size_t) proj_stride + (size_t) local_c];
    const float x2 = (t + 2 < 3) ? st[t + 2] : proj[(size_t) (t - 1) * (size_t) proj_stride + (size_t) local_c];
    const float x3 = proj[(size_t) t * (size_t) proj_stride + (size_t) local_c];
    float sumf = 0.0f;
    sumf += x0 * wc[0];
    sumf += x1 * wc[1];
    sumf += x2 * wc[2];
    sumf += x3 * wc[3];
    return ggml_cuda_op_silu_single(sumf);
}

static __device__ __forceinline__ void gdp_fused_write_conv_slots(
        const float * __restrict__ conv_st_base,
        const ggml_cuda_ssm_conv_slots & slots,
        const float * __restrict__ proj,
        const int64_t proj_stride,
        const int64_t c,
        const int64_t local_c) {
    // Buffer the 3 prior history floats in registers BEFORE writing any slot so in-place
    // aliasing (slots.dst[0] == conv_st_base) never creates a read-after-write hazard.
    const float * st = conv_st_base + c * 3;
    const float h0 = st[0];
    const float h1 = st[1];
    const float h2 = st[2];
    for (int k = 0; k < slots.n; ++k) {
        const int tc = slots.tail_col[k];
        float * row  = (float *) slots.dst[k] + c * 3;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = tc + j;
            row[j] = (idx == 0) ? h0 : (idx == 1) ? h1 : (idx == 2) ? h2
                   : proj[(size_t) (idx - 3) * (size_t) proj_stride + (size_t) local_c];
        }
    }
}

template <bool KEEP_RS_T, bool REPLAY, bool HAS_Q8>
static __global__ void __launch_bounds__(256, 2)
k_gdp_fused_decode_f32(const gdp_fused_dev_args a) {
    constexpr int DK = 128;
    constexpr int DV = 64;
    constexpr int R  = 3;

    const int h        = (int) blockIdx.x;
    const int tid      = (int) threadIdx.x;
    const int wave     = tid >> 5;
    const int lane     = tid & 31;
    const int half_cta = tid >> 7;   // 0 (threads 0..127) or 1 (threads 128..255)
    const int ch128    = tid & 127;
    const int col      = tid >> 2;   // 0..63 (4 consecutive lanes per state column!)
    const int sub      = tid & 3;    // 0..3 within each state column
    const int H        = a.H;
    const int D_out    = H * DV;

    __shared__ __align__(16) float s_q[DK];
    __shared__ __align__(16) float s_k[R][DK];
    __shared__ __align__(16) float s_v[R][DV];
    __shared__ float s_out[DV];
    __shared__ float s_wsq[8];

    // Step 0: Load head h's 128x64 state into float4 s[8] (coalesced 128-bit loads across sub=0..3).
    const int64_t state_in_off  = (a.ssm_state_ids != nullptr ? (int64_t) a.ssm_state_ids[0] * a.ssm_state_row_stride : 0)
                                + (int64_t) h * (DK * DV);
    const int64_t state_out_off = (int64_t) h * (DK * DV);
    const float4 * curr_s4 = (const float4 *) (a.ssm_state_in  + state_in_off  + (int64_t) col * DK);
    float4 *       out_s4  = (float4 *)       (a.ssm_state_out + state_out_off + (int64_t) col * DK);

    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = curr_s4[r * 4 + sub];
    }

    // Optional WP 2.3 deferred-commit prefix replay (bit-identical to gated_delta_net_householder_body).
    bool defer = false;
    float * st_wr = nullptr;
    const int64_t off_v = (int64_t) DK * H * R;
    const int64_t off_g = off_v + (int64_t) DV * H * R;
    const int64_t off_b = off_g + H;
    if constexpr (REPLAY) {
        const int n_prefix   = a.replay_mode == 2 ? 0 : (a.ctl ? a.ctl[0] : 0);
        const int read_half  = a.ctl ? a.ctl[1] : 0;
        defer                = a.ctl ? (a.ctl[2] != 0) : true;
        const int stash_slot = a.ctl ? a.ctl[3] : 0;
        float *       st_base = a.stash + (int64_t) stash_slot * (2 * a.stash_w * a.stash_row);
        const float * st_rd   = st_base + (int64_t) read_half * a.stash_w * a.stash_row;
        st_wr                 = st_base + (int64_t) (1 - read_half) * a.stash_w * a.stash_row;

        for (int pt = 0; pt < n_prefix; ++pt) {
            const float * row   = st_rd + (int64_t) pt * a.stash_row;
            const float   g_val = expf(row[off_g + h]);
#pragma unroll
            for (int u = 0; u < R; ++u) {
                const int64_t uh = (int64_t) u * H + h;
                if (tid < DK) {
                    s_k[u][tid] = row[uh * DK + tid];
                }
                if (tid < DV) {
                    s_v[u][tid] = row[off_v + uh * DV + tid];
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int u = 0; u < R; ++u) {
                const int64_t uh     = (int64_t) u * H + h;
                const float   beta_u = row[off_b + uh];
                const float   v_col  = s_v[u][col];
                const float4 * ks4   = (const float4 *) s_k[u];
                float kv_part = 0.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 kv = ks4[r * 4 + sub];
                    kv_part = fmaf(s[r].x, kv.x, kv_part);
                    kv_part = fmaf(s[r].y, kv.y, kv_part);
                    kv_part = fmaf(s[r].z, kv.z, kv_part);
                    kv_part = fmaf(s[r].w, kv.w, kv_part);
                }
                kv_part += __shfl_xor_sync(0xFFFFFFFFu, kv_part, 1, 32);
                kv_part += __shfl_xor_sync(0xFFFFFFFFu, kv_part, 2, 32);
                const float delta = (u == 0 ? (v_col - g_val * kv_part) : (v_col - kv_part)) * beta_u;
                if (u == 0) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float4 kv = ks4[r * 4 + sub];
                        s[r].x = fmaf(g_val, s[r].x, kv.x * delta);
                        s[r].y = fmaf(g_val, s[r].y, kv.y * delta);
                        s[r].z = fmaf(g_val, s[r].z, kv.z * delta);
                        s[r].w = fmaf(g_val, s[r].w, kv.w * delta);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float4 kv = ks4[r * 4 + sub];
                        s[r].x = fmaf(kv.x, delta, s[r].x);
                        s[r].y = fmaf(kv.y, delta, s[r].y);
                        s[r].z = fmaf(kv.z, delta, s[r].z);
                        s[r].w = fmaf(kv.w, delta, s[r].w);
                    }
                }
            }
            if (pt + 1 < n_prefix) {
                __syncthreads();
            }
        }
        const bool in_place = (a.ssm_state_in + state_in_off) == (a.ssm_state_out + state_out_off);
        if (defer && a.replay_mode != 2 && !(n_prefix == 0 && in_place)) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                gdn_store_state4(&out_s4[r * 4 + sub], s[r], a.st_slc);
            }
        }
        if (n_prefix > 0) {
            __syncthreads();
        }
    }

    const float * conv_st_base = a.conv_state + (a.conv_ids != nullptr ? (int64_t) a.conv_ids[0] * a.conv_row_stride : 0);
    const int64_t q_ch_base  = (int64_t) h * DK;
    const int64_t k0_local   = (int64_t) (0 * H + h) * DK;
    const int64_t k1_local   = (int64_t) (1 * H + h) * DK;
    const int64_t k2_local   = (int64_t) (2 * H + h) * DK;
    const int64_t k_conv_off = (int64_t) H * DK;
    const int64_t v_conv_off = (int64_t) H * DK * (1 + R);

    // Step 1: Per-token fused loop (conv + silu + qk_l2_norm -> 3x Householder -> silu(g)*out -> RMSNorm * w)
    for (int t = 0; t < a.n_tokens; ++t) {
        // Phase 1A Pass 0: q (threads 0..127) and k0 (threads 128..255)
        {
            const float y = (half_cta == 0)
                ? gdp_fused_eval_conv(conv_st_base, a.conv_w, a.conv_w_stride, a.q_proj, a.q_stride,
                                      q_ch_base + ch128, q_ch_base + ch128, t)
                : gdp_fused_eval_conv(conv_st_base, a.conv_w, a.conv_w_stride, a.k_proj, a.k_stride,
                                      k_conv_off + k0_local + ch128, k0_local + ch128, t);
            const float wsq = warp_reduce_sum<32>(y * y);
            if (lane == 0) {
                s_wsq[wave] = wsq;
            }
            __syncthreads();
            const int wb = half_cta * 4;
            const float sq = s_wsq[wb + 0] + s_wsq[wb + 1] + s_wsq[wb + 2] + s_wsq[wb + 3];
            const float yn = a.qk_scale * (rsqrtf(sq * (1.0f / 128.0f) + a.qk_eps) * y);
            if (half_cta == 0) {
                s_q[ch128] = yn;
            } else {
                s_k[0][ch128] = yn;
            }
            __syncthreads();
        }

        // Phase 1A Pass 1: k1 (threads 0..127) and k2 (threads 128..255)
        {
            const int64_t kloc = (half_cta == 0) ? k1_local : k2_local;
            const float y = gdp_fused_eval_conv(conv_st_base, a.conv_w, a.conv_w_stride, a.k_proj, a.k_stride,
                                                k_conv_off + kloc + ch128, kloc + ch128, t);
            const float wsq = warp_reduce_sum<32>(y * y);
            if (lane == 0) {
                s_wsq[wave] = wsq;
            }
            __syncthreads();
            const int wb = half_cta * 4;
            const float sq = s_wsq[wb + 0] + s_wsq[wb + 1] + s_wsq[wb + 2] + s_wsq[wb + 3];
            const float yn = a.qk_scale * (rsqrtf(sq * (1.0f / 128.0f) + a.qk_eps) * y);
            s_k[1 + half_cta][ch128] = yn;
        }

        // Phase 1A Pass 2: v0, v1, v2 (threads 0..191)
        if (tid < R * DV) {
            const int vu = tid >> 6;
            const int vj = tid & 63;
            const int64_t vloc = (int64_t) (vu * H + h) * DV + vj;
            s_v[vu][vj] = gdp_fused_eval_conv(conv_st_base, a.conv_w, a.conv_w_stride, a.v_proj, a.v_stride,
                                              v_conv_off + vloc, vloc, t);
        }
        __syncthreads();

        // Phase 1B: 3x Householder recurrence in registers (s[0..7]) + optional deferred replay stash write
        float g_raw = a.g_d[(size_t) t * (size_t) a.sg2 + (size_t) h * (size_t) a.sg1];
        if (a.gate_dt != nullptr) {
            const float x_g = g_raw + a.gate_dt[h];
            const float sp  = x_g > 20.0f ? x_g : log1pf(expf(x_g));
            g_raw = sp * a.gate_sa[h];
            if (a.gate_has_clamp) {
                g_raw = fminf(fmaxf(g_raw, a.gate_cmin), a.gate_cmax);
            }
        }
        const float g_val = expf(g_raw);
        if constexpr (REPLAY) {
            if (defer) {
                float * wr_row = st_wr + (int64_t) t * a.stash_row;
                if (tid == 0) {
                    wr_row[off_g + h] = g_raw;
                }
#pragma unroll
                for (int u = 0; u < R; ++u) {
                    const int64_t uh = (int64_t) u * H + h;
                    if (tid < DK) {
                        wr_row[uh * DK + tid] = s_k[u][tid];
                    }
                    if (tid < DV) {
                        wr_row[off_v + uh * DV + tid] = s_v[u][tid];
                    }
                    if (tid == 0) {
                        float bu = a.beta_d[(size_t) t * (size_t) a.sb2 + (size_t) uh * (size_t) a.sb1];
                        if (a.gate_dt != nullptr) {
                            bu = 1.0f / (1.0f + expf(-bu));
                        }
                        wr_row[off_b + uh] = bu;
                    }
                }
            }
        }

#pragma unroll 1
        for (int u = 0; u < R; ++u) {
            const int64_t uh     = (int64_t) u * H + h;
            float         beta_u = a.beta_d[(size_t) t * (size_t) a.sb2 + (size_t) uh * (size_t) a.sb1];
            if (a.gate_dt != nullptr) {
                beta_u = 1.0f / (1.0f + expf(-beta_u));
            }
            const float   v_col  = s_v[u][col];
            const float4 * ks4   = (const float4 *) s_k[u];
            float kv_part = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float4 kv = ks4[r * 4 + sub];
                kv_part = fmaf(s[r].x, kv.x, kv_part);
                kv_part = fmaf(s[r].y, kv.y, kv_part);
                kv_part = fmaf(s[r].z, kv.z, kv_part);
                kv_part = fmaf(s[r].w, kv.w, kv_part);
            }
            kv_part += __shfl_xor_sync(0xFFFFFFFFu, kv_part, 1, 32);
            kv_part += __shfl_xor_sync(0xFFFFFFFFu, kv_part, 2, 32);
            const float delta = (u == 0 ? (v_col - g_val * kv_part) : (v_col - kv_part)) * beta_u;

            if (u == 0) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 kv = ks4[r * 4 + sub];
                    s[r].x = fmaf(g_val, s[r].x, kv.x * delta);
                    s[r].y = fmaf(g_val, s[r].y, kv.y * delta);
                    s[r].z = fmaf(g_val, s[r].z, kv.z * delta);
                    s[r].w = fmaf(g_val, s[r].w, kv.w * delta);
                }
            } else if (u < R - 1) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 kv = ks4[r * 4 + sub];
                    s[r].x = fmaf(kv.x, delta, s[r].x);
                    s[r].y = fmaf(kv.y, delta, s[r].y);
                    s[r].z = fmaf(kv.z, delta, s[r].z);
                    s[r].w = fmaf(kv.w, delta, s[r].w);
                }
            } else {
                const float4 * qs4 = (const float4 *) s_q;
                float attn_part = 0.0f;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float4 kv = ks4[r * 4 + sub];
                    s[r].x = fmaf(kv.x, delta, s[r].x);
                    s[r].y = fmaf(kv.y, delta, s[r].y);
                    s[r].z = fmaf(kv.z, delta, s[r].z);
                    s[r].w = fmaf(kv.w, delta, s[r].w);
                    const float4 qv = qs4[r * 4 + sub];
                    attn_part = fmaf(s[r].x, qv.x, attn_part);
                    attn_part = fmaf(s[r].y, qv.y, attn_part);
                    attn_part = fmaf(s[r].z, qv.z, attn_part);
                    attn_part = fmaf(s[r].w, qv.w, attn_part);
                }
                attn_part += __shfl_xor_sync(0xFFFFFFFFu, attn_part, 1, 32);
                attn_part += __shfl_xor_sync(0xFFFFFFFFu, attn_part, 2, 32);
                if (sub == 0) {
                    s_out[col] = attn_part * a.gdn_scale;
                }
            }
        }

        if constexpr (KEEP_RS_T) {
            const int target_slot = a.n_tokens - 1 - t;
            if (target_slot < a.K) {
                float4 * snap_s4 = (float4 *) (a.ssm_state_out + state_out_off
                                             + (int64_t) target_slot * a.ssm_state_slot_stride + (int64_t) col * DK);
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    snap_s4[r * 4 + sub] = s[r];
                }
            }
        }

        __syncthreads();

        // Phase 1C: Wave 0 runs fused silu(g_proj) * out -> per-head RMSNorm(v=64) * ssm_norm -> dst (+ optional q8_1)
        if (wave == 0) {
            const int64_t g_base = (int64_t) t * a.g_proj_stride + (int64_t) h * DV;
            const int64_t d_base = (int64_t) t * a.dst_stride    + (int64_t) h * DV;
            const int     w_off  = h * DV;
            const float x0 = s_out[lane];
            const float x1 = s_out[32 + lane];
            const float g0 = a.g_proj[g_base + lane];
            const float g1 = a.g_proj[g_base + 32 + lane];
            const float w0 = a.ssm_norm[w_off + lane];
            const float w1 = a.ssm_norm[w_off + 32 + lane];
            const float y0 = x0 * (g0 / (1.0f + expf(-g0)));
            const float y1 = x1 * (g1 / (1.0f + expf(-g1)));
            const float sq = warp_reduce_sum<32>(y0 * y0 + y1 * y1);
            const float sc = rsqrtf(sq * (1.0f / 64.0f) + a.norm_eps);
            const float r0 = (sc * y0) * w0;
            const float r1 = (sc * y1) * w1;
            a.dst[d_base + lane]      = r0;
            a.dst[d_base + 32 + lane] = r1;

            if constexpr (HAS_Q8) {
                block_q8_1 * q8_tok = a.dst_q8_1 + (int64_t) t * a.pad_blks;
                const int b0 = h * 2;
                {
                    const float amax = warp_reduce_max<32>(fabsf(r0));
                    const float sum  = warp_reduce_sum<32>(r0);
                    const float d    = amax / 127.0f;
                    q8_tok[b0].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(r0 / d);
                    if (lane == 0) {
                        q8_tok[b0].ds = make_half2(d, sum);
                    }
                }
                {
                    const float amax = warp_reduce_max<32>(fabsf(r1));
                    const float sum  = warp_reduce_sum<32>(r1);
                    const float d    = amax / 127.0f;
                    q8_tok[b0 + 1].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(r1 / d);
                    if (lane == 0) {
                        q8_tok[b0 + 1].ds = make_half2(d, sum);
                    }
                }
                if (h == H - 1) {
                    for (int pb = a.d_blks; pb < a.pad_blks; ++pb) {
                        q8_tok[pb].qs[lane] = 0;
                        if (lane == 0) {
                            q8_tok[pb].ds = make_half2(0.0f, 0.0f);
                        }
                    }
                }
            }
        }
        if (t + 1 < a.n_tokens) {
            __syncthreads();
        }
    }

    // Step 2: Persist final SSM state (when !KEEP_RS_T && !defer) and conv rollback slots (aliasing-safe).
    if constexpr (!KEEP_RS_T) {
        if (!defer) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                gdn_store_state4(&out_s4[r * 4 + sub], s[r], a.st_slc);
            }
        }
    }

    // Write conv state rollback slots for all 704 channels of head h (after token loop finished reading conv_st_base).
    if (half_cta == 0) {
        gdp_fused_write_conv_slots(conv_st_base, a.conv_slots, a.q_proj, a.q_stride, q_ch_base + ch128, q_ch_base + ch128);
    } else {
        gdp_fused_write_conv_slots(conv_st_base, a.conv_slots, a.k_proj, a.k_stride, k_conv_off + k0_local + ch128, k0_local + ch128);
    }
    {
        const int64_t kloc = (half_cta == 0) ? k1_local : k2_local;
        gdp_fused_write_conv_slots(conv_st_base, a.conv_slots, a.k_proj, a.k_stride, k_conv_off + kloc + ch128, kloc + ch128);
    }
    if (tid < R * DV) {
        const int vu = tid >> 6;
        const int vj = tid & 63;
        const int64_t vloc = (int64_t) (vu * H + h) * DV + vj;
        gdp_fused_write_conv_slots(conv_st_base, a.conv_slots, a.v_proj, a.v_stride, v_conv_off + vloc, vloc);
    }
}

bool ggml_cuda_gdp_fused_decode_enabled() {
    GGML_DEV_ENV_BOOL(on, "GGML_CUDA_GDP_FUSED_DECODE", false);
    return on;
}

void ggml_cuda_op_gdp_fused_decode(ggml_backend_cuda_context & ctx, const ggml_cuda_gdp_fused_decode_args & args) {
    static const int hh_st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    const int64_t D      = args.H * 64;
    const int64_t padded = GGML_PAD(D, MATRIX_ROW_PADDING);
    gdp_fused_dev_args dev{};
    dev.q_proj                = args.q_proj;
    dev.k_proj                = args.k_proj;
    dev.v_proj                = args.v_proj;
    dev.g_proj                = args.g_proj;
    dev.conv_state            = args.conv_state;
    dev.conv_ids              = args.conv_ids;
    dev.conv_row_stride       = args.conv_row_stride;
    dev.conv_w                = args.conv_w;
    dev.conv_w_stride         = (int) args.conv_w_stride;
    dev.conv_slots            = args.conv_slots;
    dev.qk_eps                = args.qk_eps;
    dev.qk_scale              = args.qk_scale;
    dev.g_d                   = args.g_d;
    dev.beta_d                = args.beta_d;
    dev.gate_dt               = args.gate_dt;
    dev.gate_sa               = args.gate_sa;
    dev.gate_cmin             = args.gate_cmin;
    dev.gate_cmax             = args.gate_cmax;
    dev.gate_has_clamp        = args.gate_has_clamp;
    dev.sg1                   = (int) args.sg1;
    dev.sg2                   = (int) args.sg2;
    dev.sb1                   = (int) args.sb1;
    dev.sb2                   = (int) args.sb2;
    dev.ssm_state_in          = args.ssm_state_in;
    dev.ssm_state_ids         = args.ssm_state_ids;
    dev.ssm_state_row_stride  = args.ssm_state_row_stride;
    dev.ssm_state_out         = args.ssm_state_out;
    dev.ssm_state_slot_stride = args.ssm_state_slot_stride;
    dev.K                     = args.K;
    dev.stash                 = args.stash;
    dev.ctl                   = args.ctl;
    dev.stash_row             = args.stash_row;
    dev.stash_w               = args.stash_w;
    dev.replay_mode           = args.replay_mode;
    dev.ssm_norm              = args.ssm_norm;
    dev.norm_eps              = args.norm_eps;
    dev.gdn_scale             = 1.0f / sqrtf(128.0f);
    dev.dst                   = args.dst;
    dev.dst_q8_1              = (block_q8_1 *) args.dst_q8_1;
    dev.q_stride              = (int) args.q_stride;
    dev.k_stride              = (int) args.k_stride;
    dev.v_stride              = (int) args.v_stride;
    dev.g_proj_stride         = (int) args.g_proj_stride;
    dev.dst_stride            = (int) args.dst_stride;
    dev.H                     = (int) args.H;
    dev.n_tokens              = (int) args.n_tokens;
    dev.d_blks                = (int) (D / QK8_1);
    dev.pad_blks              = (int) (padded / QK8_1);
    dev.st_slc                = hh_st_slc;

    const bool keep_rs = args.K > 1;
    const bool replay  = args.stash != nullptr;
    const bool has_q8  = args.dst_q8_1 != nullptr;
    const dim3 grid((unsigned) args.H, 1, 1);
    const dim3 block(256, 1, 1);
    ggml_cuda_mk_direct(ctx.mk, ctx.stream());
    if (replay) {
        if (has_q8) {
            k_gdp_fused_decode_f32<false, true, true><<<grid, block, 0, ctx.stream()>>>(dev);
        } else {
            k_gdp_fused_decode_f32<false, true, false><<<grid, block, 0, ctx.stream()>>>(dev);
        }
    } else if (keep_rs) {
        if (has_q8) {
            k_gdp_fused_decode_f32<true, false, true><<<grid, block, 0, ctx.stream()>>>(dev);
        } else {
            k_gdp_fused_decode_f32<true, false, false><<<grid, block, 0, ctx.stream()>>>(dev);
        }
    } else {
        if (has_q8) {
            k_gdp_fused_decode_f32<false, false, true><<<grid, block, 0, ctx.stream()>>>(dev);
        } else {
            k_gdp_fused_decode_f32<false, false, false><<<grid, block, 0, ctx.stream()>>>(dev);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

const ggml_tensor * ggml_cuda_gdn_state_gather_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * state) {
    return ggml_cuda_gathered_rows_of(ctx, state);
}
