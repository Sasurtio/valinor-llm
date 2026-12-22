#pragma once

// ssm_conv with its state in the recurrent cache (ssm-conv.cu), its body shared with the multi-task kernel (mk.cu):
// blocks of 128 threads, a thread per channel

#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

struct ssm_conv_cached_args {
    const float * state; const int32_t * ids; int64_t state_row;
    const char * x; int64_t x_nb0, x_nb1, x_nb2;
    const float * w; int64_t w_nb1; float * dst;
    int64_t n_ch, n_t; bool apply_silu;
    ggml_cuda_ssm_conv_slots slots;
    float * qk_out; int64_t n_qk; float qk_eps, qk_scale;
    bool qk_dst_unused;   // with qk_out: nothing reads dst's first n_qk channels, they are not written (long kernel)
    bool qk_inplace;      // long kernel, row_tail: the norm goes to dst's first n_qk channels, at the token's output row
    int n_s;   // sequences (the grid's y)
    // long kernel: token t's row is ggml_cuda_ssm_conv_out_row(t, n_t), in dst when it is one of the batch's n_t rows
    // (dst may then be x), else in row_tail (row n_t at its start); null: row t of dst
    float * row_tail;
    // long kernel, qk_inplace (GGML_CUDA_GDN_F16): the output in FP16, a head's 128 values in the first 256 bytes of its
    // 512 (FP32) in the row, for the chunked gated delta rule, the one reader of q, k and v
    bool out_f16;
    // optional 3-source split input (q_proj, k_proj, v_proj): elides concat(concat(q, k, 0), v, 0)
    // when x1 != nullptr: c < ch0 -> x (local c), ch0 <= c < ch1 -> x1 (c - ch0), c >= ch1 -> x2 (c - ch1).
    const char * x1 = nullptr; int64_t x1_nb0 = 0, x1_nb2 = 0;
    const char * x2 = nullptr; int64_t x2_nb0 = 0, x2_nb2 = 0;
    int64_t ch0 = 0, ch1 = 0;
    // optional per-channel bias (Mamba-2 ssm_conv1d_b): nullptr on Qwen4/NemoChonk (0 overhead)
    const float * bias = nullptr;
};

// block (bx, s) of 128 threads, tid < 128
template <int d_conv, int max_t>
static __device__ __forceinline__ void ssm_conv_cached_body(const ssm_conv_cached_args & a, const int64_t bx, const int64_t s,
        const int tid) {
    const float * state = a.state; const int32_t * ids = a.ids; const int64_t state_row = a.state_row;
    const char * x = a.x; const int64_t x_nb0 = a.x_nb0, x_nb1 = a.x_nb1, x_nb2 = a.x_nb2;
    const float * w = a.w; const int64_t w_nb1 = a.w_nb1; float * dst = a.dst;
    const int64_t n_ch = a.n_ch, n_t = a.n_t; const bool apply_silu = a.apply_silu;
    const ggml_cuda_ssm_conv_slots & slots = a.slots;
    float * qk_out = a.qk_out; const int64_t n_qk = a.n_qk; const float qk_eps = a.qk_eps, qk_scale = a.qk_scale;
    const int64_t c = (int64_t) bx * 128 + tid;
    // a block of the l2-normed channels is one head (128 threads): every thread of it is a channel
    const bool qk = qk_out != nullptr && (int64_t) bx * 128 < n_qk;
    if (c >= n_ch) {
        return;
    }
    __shared__ float qk_sum[32];
    float win[d_conv - 1 + max_t];
    const float * st = state + (ids != nullptr ? (int64_t) ids[s] : s) * state_row + c * (d_conv - 1);
#pragma unroll
    for (int k = 0; k < d_conv - 1; k++) {
        win[k] = st[k];
    }
    const char * xp = x;
    int64_t xs0 = x_nb0, xs1 = x_nb1, xs2 = x_nb2, lc = c;
    if (a.x1 != nullptr && c >= a.ch0) {
        if (a.x2 != nullptr && c >= a.ch1) {
            xp = a.x2; xs0 = a.x2_nb0; xs1 = (int64_t) sizeof(float); xs2 = a.x2_nb2; lc = c - a.ch1;
        } else {
            xp = a.x1; xs0 = a.x1_nb0; xs1 = (int64_t) sizeof(float); xs2 = a.x1_nb2; lc = c - a.ch0;
        }
    }
    for (int64_t t = 0; t < n_t; t++) {
        win[d_conv - 1 + t] = *(const float *) (xp + t * xs0 + lc * xs1 + s * xs2);
    }
    float wc[d_conv];
#pragma unroll
    for (int k = 0; k < d_conv; k++) {
        wc[k] = w[c * (w_nb1 / sizeof(float)) + k];
    }
    const float bc = a.bias != nullptr ? a.bias[c] : 0.0f;
    for (int64_t t = 0; t < n_t; t++) {
        float sumf = 0.0f;
#pragma unroll
        for (int k = 0; k < d_conv; k++) {
            sumf += win[t + k] * wc[k];
        }
        sumf += bc;   // bias term (0.0f when absent: same rounding as ssm_conv_f32)
        const float y = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
        dst[(s * n_t + t) * n_ch + c] = y;
        if (qk) {
            // rms_norm_f32 with 256 threads per row of 128: these 4 warps' sums at the same lanes, the other 4 zero
            float sq = block_reduce<block_reduce_method::SUM, 128>(y * y, qk_sum);
            const float scale = rsqrtf(sq / 128 + qk_eps);
            qk_out[(s * n_t + t) * n_qk + c] = qk_scale * (scale * y);
            __syncthreads();   // qk_sum is reused by the next token
        }
    }
    for (int k = 0; k < slots.n; k++) {
        float * row = (float *) (slots.dst[k] + s * slots.nb1[k]) + c * (d_conv - 1);
        for (int j = 0; j < d_conv - 1; j++) {
            row[j] = win[slots.tail_col[k] + j];
        }
    }
}
