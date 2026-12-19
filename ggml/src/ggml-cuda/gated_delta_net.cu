#include "gated_delta_net.cuh"
#include "ssm-conv.cuh"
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
};

template <int S_k, int S_v, int R, bool keep_rs_t, int cols_per_warp>
__global__ void __launch_bounds__(32 * 4, 2)
gated_delta_net_householder_cuda(const gdp_hh_args a) {
    constexpr int warp_size     = 32;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_k / lanes_per_col;
    static_assert(S_k % lanes_per_col == 0, "S_k must be a multiple of lanes_per_col");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t bz       = blockIdx.z;
    const int      ty       = threadIdx.y;
    const int      nwarps   = blockDim.y;
    const int      lane     = threadIdx.x;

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

    for (int t = 0; t < n_tokens; ++t) {
        const float g_val = expf(a.g[sequence * a.sg3 + t * a.sg2 + h_idx * a.sg1]);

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
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            state[col * S_k + r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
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

        if (ggml_cuda_gdp_wmma_usable(dst)) {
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
        if (keep_rs) {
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
        GGML_ASSERT(!keep_rs && n_seqs == 1);
        rp.stash = (float *) stash->data;
        rp.ctl   = (const int *) dst->src[7]->data;
        rp.row   = stash->ne[0];
        rp.w     = stash->ne[1] / 2;
        // the commits made at the start of the graph (ggml_cuda_gdn_precommit): the prefix alone, then the window
        // on the committed state, read where the commit wrote it
        rp.mode  = mode;
        if (mode != 0) {
            GGML_ASSERT(cache != nullptr && !wmma && !kda && n_seqs == 1);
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
    if (!on || n_layers <= 0 || n_layers > gdn_commit_max_layers || S_v != 128 || n_prefix <= 0 ||
            device < 0 || device >= GGML_CUDA_MAX_DEVICES || H % n_k_heads != 0) {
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
    gated_delta_net_args a = {};
    a.H = H; a.n_tokens = 0; a.n_seqs = 1;
    a.neqk1_magic = init_fastdiv_values(n_k_heads); a.rq3_magic = init_fastdiv_values(1);
    a.scale = 1.0f / sqrtf((float) S_v); a.K = 1;
    static const int st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    a.st_slc = st_slc;
    a.vec4 = 0;
    a.rp.ctl = nullptr; a.rp.row = row; a.rp.w = w; a.rp.n_k_heads = n_k_heads; a.rp.mode = 1;
    a.rp.imm[0] = n_prefix; a.rp.imm[1] = half;
    // GGML_CUDA_GDN_COMMIT_LPB: layers per block (1: a block per layer and column block)
    static const int lpb_env = getenv("GGML_CUDA_GDN_COMMIT_LPB") ? atoi(getenv("GGML_CUDA_GDN_COMMIT_LPB")) : 0;
    const int lpb = lpb_env > 0 ? std::min(lpb_env, n_layers) : n_layers;
    dim3 grid(H, (n_layers + lpb - 1) / lpb, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
    dim3 block(warp_size <= S_v ? warp_size : S_v, num_warps, 1);
    a.gz = (int) grid.z; a.nwarps = num_warps;
    gdn_commit_layers L;
    for (int l = 0; l < n_layers; l++) {
        L.state[l] = states[l];
        L.stash[l] = stashes[l];
    }
    gated_delta_net_commit_cuda<128><<<grid, block, 0, c.stream>>>(a, L, n_layers, lpb);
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

const ggml_tensor * ggml_cuda_gdn_state_gather_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * state) {
    return ggml_cuda_gathered_rows_of(ctx, state);
}
