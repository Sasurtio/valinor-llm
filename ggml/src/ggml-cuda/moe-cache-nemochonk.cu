#include "moe-cache-nemochonk.cuh"
#include "moe-cache.cuh"
#include "moe-f16.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <vector>

bool ggml_cuda_nemochonk_match_ungated_moe(
        const ggml_cgraph * cgraph, int i,
        ggml_tensor ** up_out,
        ggml_tensor ** down_out,
        float * clamp_out) {
    if (!cgraph || i < 0 || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * up   = cgraph->nodes[i + 0];
    ggml_tensor * s1_n = cgraph->nodes[i + 1];
    ggml_tensor * th_n = cgraph->nodes[i + 2];
    ggml_tensor * s2_n = cgraph->nodes[i + 3];
    ggml_tensor * rl_n = cgraph->nodes[i + 4];
    ggml_tensor * sq_n = cgraph->nodes[i + 5];
    ggml_tensor * down = cgraph->nodes[i + 6];

    if (up->op != GGML_OP_MUL_MAT_ID || s1_n->op != GGML_OP_SCALE || th_n->op != GGML_OP_UNARY ||
            s2_n->op != GGML_OP_SCALE || rl_n->op != GGML_OP_UNARY || sq_n->op != GGML_OP_SQR ||
            down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (ggml_get_unary_op(th_n) != GGML_UNARY_OP_TANH || ggml_get_unary_op(rl_n) != GGML_UNARY_OP_RELU) {
        return false;
    }
    if (s1_n->src[0] != up || th_n->src[0] != s1_n || s2_n->src[0] != th_n ||
            rl_n->src[0] != s2_n || sq_n->src[0] != rl_n || down->src[1] != sq_n) {
        return false;
    }
    if (up->src[2] != down->src[2]) {
        return false;
    }
    if (ggml_get_op_params_f32(s1_n, 1) != 0.0f || ggml_get_op_params_f32(s2_n, 1) != 0.0f) {
        return false;
    }
    const float s1 = ggml_get_op_params_f32(s1_n, 0);
    const float s2 = ggml_get_op_params_f32(s2_n, 0);
    if (s1 <= 0.0f || s2 <= 0.0f || fabsf(s1 * s2 - 1.0f) > 1e-3f) {
        return false;
    }
    if (up_out)    *up_out    = up;
    if (down_out)  *down_out  = down;
    if (clamp_out) *clamp_out = s2;
    return true;
}

static __global__ void k_nemochonk_relu2_q8_1(
        const float * __restrict__ up_f32,
        const uint64_t * __restrict__ plan_up,
        block_q8_1 * __restrict__ q8_mid,
        const int64_t n_ff,
        const int64_t padded_ff,
        const float clamp_limit,
        const float inv_clamp) {
    const int row = (int) blockIdx.y;
    if (plan_up && plan_up[row] == 0ULL) {
        return;
    }
    const int64_t i0 = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i0 >= padded_ff) {
        return;
    }
    float xi = 0.0f;
    if (i0 < n_ff) {
        const float raw = up_f32[(int64_t) row * n_ff + i0];
        const float t = clamp_limit > 0.0f ? clamp_limit * tanhf(raw * inv_clamp) : raw;
        xi = t > 0.0f ? t * t : 0.0f;
    }
    float amax = fabsf(xi);
    float sum  = xi;

    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);

    const int64_t ib  = ((int64_t) row * padded_ff + i0) / QK8_1;
    const int64_t iqs = i0 & (QK8_1 - 1);

    q8_mid[ib].qs[iqs] = q;
    if (iqs == 0) {
        q8_mid[ib].ds = make_half2(d, sum);
    }
}

void ggml_cuda_nemochonk_relu2_q8_1(
        const float * up_f32,
        const uint64_t * plan_up,
        void * q8_mid,
        int64_t n_ff,
        int64_t padded_ff,
        int rows,
        float clamp_limit,
        cudaStream_t stream) {
    if (rows <= 0 || padded_ff <= 0) {
        return;
    }
    const int block_sz = 256;
    const dim3 grid((unsigned) ((padded_ff + block_sz - 1) / block_sz), (unsigned) rows);
    const dim3 block(block_sz, 1, 1);
    const float inv_clamp = clamp_limit > 0.0f ? 1.0f / clamp_limit : 0.0f;
    k_nemochonk_relu2_q8_1<<<grid, block, 0, stream>>>(
        up_f32, plan_up, (block_q8_1 *) q8_mid, n_ff, padded_ff, clamp_limit, inv_clamp);
}

// ---------------------------------------------------------------------------------------------------------------------
// Stage 4: Fused RDNA3 FP16 WMMA moe-cache streaming prefill for NemoChonk
// ---------------------------------------------------------------------------------------------------------------------

bool ggml_cuda_nemochonk_prefill_f16_enabled() {
    static const bool on = (!getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16") || atoi(getenv("GGML_CUDA_NEMOCHONK_PREFILL_F16")) != 0) &&
                           (!getenv("GGML_CUDA_MOE_UNGATED_F16") || atoi(getenv("GGML_CUDA_MOE_UNGATED_F16")) != 0);
    return on;
}

int ggml_cuda_nemochonk_prefill_chunk_experts() {
    static const int chunk = [] {
        const char * e = getenv("GGML_CUDA_NEMOCHONK_PREFILL_CHUNK");
        const int v = e ? atoi(e) : 16;
        return std::min(std::max(v, 4), 64);
    }();
    return chunk;
}

size_t ggml_cuda_nemochonk_prefill_zone_bytes(int cc, const ggml_tensor * up_w, const ggml_tensor * down_w) {
    if (!ggml_cuda_nemochonk_prefill_f16_enabled() || !ggml_cuda_moe_ungated_f16_types_ok(cc, up_w, down_w)) {
        return 0;
    }
    const size_t up_stride = GGML_PAD((size_t) up_w->nb[2], 256);
    const size_t dn_stride = GGML_PAD((size_t) down_w->nb[2], 256);
    const size_t per_zone  = (size_t) ggml_cuda_nemochonk_prefill_chunk_experts() * (up_stride + dn_stride);
    return GGML_PAD(per_zone, 4096);
}

namespace {

struct nemochonk_prefill_dev {
    std::mutex   mu;
    bool         init             = false;
    cudaStream_t fb_copy_stream   = nullptr;
    cudaStream_t last_copy_stream = nullptr;
    cudaEvent_t  buf_ready[2]     = { nullptr, nullptr };
    cudaEvent_t  buf_free[2]      = { nullptr, nullptr };
    bool         buf_used[2]      = { false, false };
    cudaEvent_t  fb_ready[2]      = { nullptr, nullptr };
    cudaEvent_t  fb_free[2]       = { nullptr, nullptr };
    cudaEvent_t  last_compute     = nullptr;
    bool         compute_used     = false;
    bool         copy_used        = false;
    void *       last_stage_base  = nullptr;

    // Persistent pinned host staging for routing ids (never freed during inference to avoid ROCm hipHostFree syncs)
    int32_t *    h_ids_pinned     = nullptr;
    int64_t      h_ids_cap        = 0;

    // Diagnostics / telemetry
    uint64_t     layers_run       = 0;
    uint64_t     exp_resident     = 0;
    uint64_t     exp_copied       = 0;
    uint64_t     dma_calls        = 0;
    uint64_t     dma_bytes        = 0;
};

nemochonk_prefill_dev g_nc_dev[GGML_CUDA_MAX_DEVICES];

void nc_ensure_init(nemochonk_prefill_dev & st, int device) {
    if (st.init) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.init) {
        return;
    }
    ggml_cuda_set_device(device);
    for (int b = 0; b < 2; b++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.buf_ready[b], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.buf_free[b],  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.fb_ready[b],  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&st.fb_free[b],   cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&st.last_compute, cudaEventDisableTiming));
    constexpr int64_t init_cap = 65536; // 256 KiB: covers up to 10,922 tokens x 6 experts
    void * p = nullptr;
    if (cudaHostAlloc(&p, (size_t) init_cap * sizeof(int32_t), cudaHostAllocPortable) == cudaSuccess) {
        st.h_ids_pinned = (int32_t *) p;
        st.h_ids_cap    = init_cap;
    } else {
        (void) cudaGetLastError();
    }
    st.init = true;
}

cudaStream_t nc_fallback_copy_stream(nemochonk_prefill_dev & st, int device) {
    if (!st.fb_copy_stream) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (!st.fb_copy_stream) {
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&st.fb_copy_stream, cudaStreamNonBlocking));
        }
    }
    return st.fb_copy_stream;
}

void nc_h2d_copy(char * dst, const char * src, size_t nbytes, bool pinned, cudaStream_t stream) {
    if (nbytes == 0) {
        return;
    }
#if defined(GGML_USE_HIP)
    if (!pinned && ggml_cuda_host_copy_bounce(dst, 0, src, 0, nbytes, 1, stream)) {
        return;
    }
#else
    GGML_UNUSED(pinned);
#endif
    CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
}

} // namespace

void ggml_cuda_nemochonk_prefill_drain(int device, bool log_stats) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    nemochonk_prefill_dev & st = g_nc_dev[device];
    if (!st.init) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    ggml_cuda_set_device(device);
    if (st.copy_used && st.last_copy_stream) {
        CUDA_CHECK(cudaStreamSynchronize(st.last_copy_stream));
        st.copy_used = false;
    }
    if (st.compute_used && st.last_compute) {
        CUDA_CHECK(cudaEventSynchronize(st.last_compute));
        st.compute_used = false;
    }
    st.buf_used[0]     = false;
    st.buf_used[1]     = false;
    st.last_stage_base = nullptr;

    if (log_stats && st.layers_run > 0) {
        const uint64_t tot = st.exp_resident + st.exp_copied;
        fprintf(stderr, "[moe-cache] CUDA%d nemochonk-f16 prefill: %llu layers, %llu resident + %llu copied (%.1f%% in-place), "
                "%llu DMA calls (%.1f MiB)\n",
                device, (unsigned long long) st.layers_run, (unsigned long long) st.exp_resident,
                (unsigned long long) st.exp_copied, tot ? 100.0 * (double) st.exp_resident / (double) tot : 100.0,
                (unsigned long long) st.dma_calls, (double) st.dma_bytes / 1048576.0);
        st.layers_run   = 0;
        st.exp_resident = 0;
        st.exp_copied   = 0;
        st.dma_calls    = 0;
        st.dma_bytes    = 0;
    }
}

int ggml_cuda_nemochonk_prefill_exec(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph * cgraph,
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
        int64_t * out_copied) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_moe_ungated_f16_host_match(cgraph, i, cc)) {
        return 0;
    }

    const ggml_tensor * up   = cgraph->nodes[i + 0];
    const ggml_tensor * s1_n = cgraph->nodes[i + 1];
    const ggml_tensor * s2_n = cgraph->nodes[i + 3];
    const ggml_tensor * down = cgraph->nodes[i + 6];
    const float s1 = ggml_get_op_params_f32(s1_n, 0);
    const float s2 = ggml_get_op_params_f32(s2_n, 0);

    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * x   = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * wd  = down->src[0];
    const int64_t E = wu->ne[0], F = wu->ne[1], n_expert = wu->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];

    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data, * a1 = a0 + ggml_nbytes(a);
        const size_t b_span = b->ne[1] > 1 ? (size_t) b->nb[1] * (size_t) b->ne[1] : ggml_nbytes(b);
        const char * b0 = (const char *) b->data, * b1 = b0 + std::max(ggml_nbytes(b), b_span);
        return a0 < b1 && b0 < a1;
    };
    if (overlaps(down, x) || overlaps(down, ids)) {
        return 0;
    }

    nemochonk_prefill_dev & st = g_nc_dev[ctx.device];
    nc_ensure_init(st, ctx.device);

    cudaStream_t compute_stream = ctx.stream();
    const int64_t total_slots = n_used * n_tok;

    static thread_local std::vector<int32_t>                h_ids_vec;
    static thread_local std::vector<int32_t>                counts;
    static thread_local std::vector<int32_t>                res_experts;
    static thread_local std::vector<int32_t>                miss_experts;
    static thread_local std::vector<int32_t>                ord_experts;
    static thread_local std::vector<int32_t>                exp_row0;
    static thread_local std::vector<int32_t>                exp_cur;
    static thread_local std::vector<int32_t>                exp_row0_ord;
    static thread_local std::vector<int32_t>                exp_rows_ord;
    static thread_local std::vector<int32_t>                exp_tile_start;
    static thread_local std::vector<int32_t>                exp_tile_end;
    static thread_local std::vector<int32_t>                sorted_ids;
    static thread_local std::vector<ggml_cuda_moe_f16_tile> tiles;
    static thread_local std::vector<uint64_t>               xe_host;

    int32_t * h_ids = nullptr;
    if (st.h_ids_pinned && total_slots <= st.h_ids_cap) {
        h_ids = st.h_ids_pinned;
    } else {
        h_ids_vec.resize((size_t) total_slots);
        h_ids = h_ids_vec.data();
    }

    // Read routing ids to host (handles both contiguous TP-mapped ids and strided argsort views on 1-GPU).
    if (ids->nb[1] == (size_t) n_used * sizeof(int32_t)) {
        CUDA_CHECK(cudaMemcpyAsync(h_ids, ids->data, (size_t) total_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(h_ids, (size_t) n_used * sizeof(int32_t),
                ids->data, ids->nb[1], (size_t) n_used * sizeof(int32_t), (size_t) n_tok,
                cudaMemcpyDeviceToHost, compute_stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(compute_stream));

    counts.assign((size_t) n_expert, 0);
    int64_t owned_rows = 0;
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert && (!owned || owned[e])) {
            counts[e]++;
            owned_rows++;
        }
    }

    if (owned_rows < total_slots) {
        CUDA_CHECK(cudaMemsetAsync(down->data, 0, ggml_nbytes(down), compute_stream));
    }
    if (owned_rows == 0) {
        if (out_resident) *out_resident = 0;
        if (out_copied)   *out_copied   = 0;
        return 6;
    }

    res_experts.clear();
    miss_experts.clear();
    int64_t max_exp_rows = 0;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (counts[e] <= 0) {
            continue;
        }
        if (counts[e] > max_exp_rows) {
            max_exp_rows = counts[e];
        }
        if (res_up && res_dn && res_up[e] != 0ULL && res_dn[e] != 0ULL) {
            res_experts.push_back((int32_t) e);
        } else {
            miss_experts.push_back((int32_t) e);
        }
    }

    const int res_count  = (int) res_experts.size();
    const int miss_count = (int) miss_experts.size();
    const int ord_count  = res_count + miss_count;

    ord_experts.resize((size_t) ord_count);
    for (int j = 0; j < res_count; ++j)  ord_experts[j] = res_experts[j];
    for (int j = 0; j < miss_count; ++j) ord_experts[res_count + j] = miss_experts[j];

    // Pack rows contiguously in [res_experts..., miss_experts...] order.
    exp_row0.assign((size_t) n_expert, 0);
    exp_row0_ord.resize((size_t) ord_count);
    exp_rows_ord.resize((size_t) ord_count);
    int32_t row_off = 0;
    for (int o = 0; o < ord_count; ++o) {
        const int32_t e = ord_experts[o];
        exp_row0[e]     = row_off;
        exp_row0_ord[o] = row_off;
        exp_rows_ord[o] = counts[e];
        row_off        += counts[e];
    }

    exp_cur = exp_row0;
    sorted_ids.resize((size_t) owned_rows);
    for (int64_t k = 0; k < total_slots; ++k) {
        const int32_t e = h_ids[k];
        if (e >= 0 && e < n_expert && (!owned || owned[e])) {
            sorted_ids[exp_cur[e]++] = (int32_t) k;
        }
    }

    tiles.clear();
    tiles.reserve((size_t) (owned_rows / 128 + ord_count + 1));
    exp_tile_start.resize((size_t) ord_count);
    exp_tile_end.resize((size_t) ord_count);
    for (int o = 0; o < ord_count; ++o) {
        const int32_t e = ord_experts[o];
        exp_tile_start[o] = (int32_t) tiles.size();
        const int32_t r0 = exp_row0_ord[o];
        const int32_t r1 = r0 + exp_rows_ord[o];
        for (int32_t r = r0; r < r1; r += 128) {
            tiles.push_back({ (int) e, r, std::min(128, r1 - r) });
        }
        exp_tile_end[o] = (int32_t) tiles.size();
    }

    // Configure double-buffered miss staging if any active owned expert missed the cache.
    const size_t up_raw = (size_t) wu->nb[1] * (size_t) wu->ne[1];
    const size_t dn_raw = (size_t) wd->nb[1] * (size_t) wd->ne[1];
    const size_t up_host_stride = (size_t) wu->nb[2];
    const size_t dn_host_stride = (size_t) wd->nb[2];
    const size_t dn_off_packed = ((uintptr_t) wd->data > (uintptr_t) wu->data)
            ? (size_t) ((const char *) wd->data - (const char *) wu->data) : 0;
    const bool is_packed = (up_host_stride == dn_host_stride && dn_off_packed > 0 &&
                            dn_off_packed + dn_raw <= up_host_stride);
    const size_t up_bytes  = up_raw;
    const size_t dn_bytes  = dn_raw;
    const size_t up_stride = GGML_PAD(up_bytes, 256);
    const size_t dn_stride = GGML_PAD(dn_bytes, 256);
    const size_t packed_stage_stride = GGML_PAD(up_host_stride, 256);
    const size_t exp_stage_bytes = is_packed ? packed_stage_stride : (up_stride + dn_stride);

    int  C = 0;
    int  n_chunks = 0;
    bool use_fallback_stage = false;
    char * buf_ptr[2] = { nullptr, nullptr };
    ggml_cuda_pool_alloc<char> fallback_stage(ctx.pool());
    cudaStream_t active_copy = copy_stream;
    cudaEvent_t * ev_ready = st.buf_ready;
    cudaEvent_t * ev_free  = st.buf_free;
    bool fb_used[2] = { false, false };
    bool * buf_used = st.buf_used;

    if (miss_count > 0) {
        const int chunk_max = ggml_cuda_nemochonk_prefill_chunk_experts();
        const int c_stage = (staging_base && staging_bytes >= 2 * exp_stage_bytes)
            ? (int) (staging_bytes / (2 * exp_stage_bytes)) : 0;
        if (c_stage > 0 && active_copy != nullptr) {
            C = std::min(c_stage, chunk_max);
            if (staging_base != st.last_stage_base) {
                st.buf_used[0]     = false;
                st.buf_used[1]     = false;
                st.last_stage_base = staging_base;
            }
            buf_ptr[0] = (char *) staging_base;
            buf_ptr[1] = (char *) staging_base + (size_t) C * exp_stage_bytes;
        } else {
            use_fallback_stage = true;
            C = std::min(miss_count, 4);
            fallback_stage.alloc(2 * (size_t) C * exp_stage_bytes);
            buf_ptr[0]  = fallback_stage.get();
            buf_ptr[1]  = buf_ptr[0] + (size_t) C * exp_stage_bytes;
            active_copy = nc_fallback_copy_stream(st, ctx.device);
            ev_ready    = st.fb_ready;
            ev_free     = st.fb_free;
            buf_used    = fb_used;
        }
        n_chunks = (miss_count + C - 1) / C;
    }

    // Build static expert address table for the entire layer (resident -> moe-cache VRAM, misses -> staging slot).
    xe_host.assign((size_t) (2 * n_expert), 0ULL);
    for (int j = 0; j < res_count; ++j) {
        const int32_t e = res_experts[j];
        xe_host[e]            = res_up[e];
        xe_host[n_expert + e] = res_dn[e];
    }
    for (int g = 0; g < n_chunks; ++g) {
        const int b = g & 1;
        const int k0 = g * C;
        const int k1 = std::min(k0 + C, miss_count);
        for (int k = k0; k < k1; ++k) {
            const int32_t e = miss_experts[k];
            const int slot  = k - k0;
            if (is_packed) {
                char * entry_dst = buf_ptr[b] + (size_t) slot * packed_stage_stride;
                xe_host[e]            = (uint64_t) (uintptr_t) entry_dst;
                xe_host[n_expert + e] = (uint64_t) (uintptr_t) (entry_dst + dn_off_packed);
            } else {
                xe_host[e]            = (uint64_t) (uintptr_t) (buf_ptr[b] + (size_t) slot * up_stride);
                xe_host[n_expert + e] = (uint64_t) (uintptr_t) (buf_ptr[b] + (size_t) C * up_stride + (size_t) slot * dn_stride);
            }
        }
    }

    // Compact FP16 WMMA workspace (~22 MiB even at -ub 4096).
    const int64_t h_cap   = std::max<int64_t>(max_exp_rows, std::min<int64_t>(owned_rows, 2048));
    const size_t x_bytes   = (size_t) n_tok * (size_t) E * 2;
    const size_t h_bytes   = (size_t) h_cap * (size_t) F * 2;
    const size_t t_bytes   = tiles.size() * sizeof(ggml_cuda_moe_f16_tile);
    const size_t ids_bytes = sorted_ids.size() * sizeof(int32_t);
    const size_t xe_bytes  = xe_host.size() * sizeof(uint64_t);
    const auto align64 = [](size_t v) { return (v + 63u) & ~size_t(63); };
    const size_t off_h   = align64(x_bytes);
    const size_t off_t   = align64(off_h + h_bytes);
    const size_t off_ids = align64(off_t + t_bytes);
    const size_t off_xe  = align64(off_ids + ids_bytes);
    const size_t total_b = align64(off_xe + xe_bytes);

    ggml_cuda_pool_alloc<char> pool_buf(ctx.pool(), total_b);
    char * base = pool_buf.get();
    void *                  x16_d   = base;
    void *                  h16_d   = base + off_h;
    ggml_cuda_moe_f16_tile * tiles_d = (ggml_cuda_moe_f16_tile *) (base + off_t);
    int32_t *               ids_d   = (int32_t *) (base + off_ids);
    uint64_t *              xe_d    = (uint64_t *) (base + off_xe);

    CUDA_CHECK(cudaMemcpyAsync(tiles_d, tiles.data(), t_bytes, cudaMemcpyHostToDevice, compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(ids_d, sorted_ids.data(), ids_bytes, cudaMemcpyHostToDevice, compute_stream));
    CUDA_CHECK(cudaMemcpyAsync(xe_d, xe_host.data(), xe_bytes, cudaMemcpyHostToDevice, compute_stream));
    ggml_cuda_moe_ungated_f16_act((const float *) x->data, (int64_t) (x->nb[2] / sizeof(float)), x16_d, n_tok, E, compute_stream);

    uint64_t layer_dma_calls = 0;
    uint64_t layer_dma_bytes = 0;

    auto issue_miss_chunk = [&](int g) {
        const int b  = g & 1;
        const int k0 = g * C;
        const int k1 = std::min(k0 + C, miss_count);
        if (buf_used[b]) {
            CUDA_CHECK(cudaStreamWaitEvent(active_copy, ev_free[b], 0));
        }
        const char * up_host = (const char *) wu->data;
        const char * dn_host = (const char *) wd->data;
        char * up_dst_base = buf_ptr[b];
        char * dn_dst_base = buf_ptr[b] + (size_t) C * up_stride;

        // Coalesce consecutive missed expert runs into single H2D DMA transfers.
        if (is_packed) {
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (packed_stage_stride == up_host_stride) {
                    while (k + r < k1 && miss_experts[k + r] == miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0 = miss_experts[k];
                const size_t  nb = (size_t) r * up_host_stride;
                nc_h2d_copy(up_dst_base + (size_t) (k - k0) * packed_stage_stride,
                            up_host + (size_t) e0 * up_host_stride, nb, up_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
        } else {
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (up_stride == up_bytes && up_host_stride == up_bytes) {
                    while (k + r < k1 && miss_experts[k + r] == miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0  = miss_experts[k];
                const size_t  nb  = (size_t) r * up_bytes;
                nc_h2d_copy(up_dst_base + (size_t) (k - k0) * up_stride, up_host + (size_t) e0 * up_host_stride, nb, up_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
            for (int k = k0; k < k1; ) {
                int r = 1;
                if (dn_stride == dn_bytes && dn_host_stride == dn_bytes) {
                    while (k + r < k1 && miss_experts[k + r] == miss_experts[k + r - 1] + 1) {
                        r++;
                    }
                }
                const int32_t e0  = miss_experts[k];
                const size_t  nb  = (size_t) r * dn_bytes;
                nc_h2d_copy(dn_dst_base + (size_t) (k - k0) * dn_stride, dn_host + (size_t) e0 * dn_host_stride, nb, dn_pinned, active_copy);
                layer_dma_calls++;
                layer_dma_bytes += nb;
                k += r;
            }
        }
        CUDA_CHECK(cudaEventRecord(ev_ready[b], active_copy));
        if (!use_fallback_stage) {
            st.last_copy_stream = active_copy;
            st.copy_used = true;
        }
    };

    auto run_expert_range = [&](int o_begin, int o_end) {
        for (int o0 = o_begin; o0 < o_end; ) {
            int64_t batch_rows = exp_rows_ord[o0];
            int o1 = o0 + 1;
            while (o1 < o_end && batch_rows + exp_rows_ord[o1] <= h_cap) {
                batch_rows += exp_rows_ord[o1];
                o1++;
            }
            const int t0      = exp_tile_start[o0];
            const int n_tiles = exp_tile_end[o1 - 1] - t0;
            if (n_tiles > 0) {
                const int64_t h_row0 = exp_row0_ord[o0];
                void * h_base = (void *) ((uintptr_t) h16_d - (uintptr_t) h_row0 * (size_t) F * 2);
                ggml_cuda_moe_ungated_f16_run_tiles(
                    wu->type, wd->type, x16_d, h_base,
                    tiles_d + t0, n_tiles, ids_d, (int) n_used,
                    xe_d, n_expert, (int) wu->nb[1], (int) wd->nb[1],
                    s1, s2, (float *) down->data, (int64_t) (down->nb[1] / sizeof(float)),
                    compute_stream);
            }
            o0 = o1;
        }
    };

    // Start DMA of initial miss chunks immediately so PCIe overlaps with resident FP16 WMMA compute.
    if (n_chunks > 0) issue_miss_chunk(0);
    if (n_chunks > 1) issue_miss_chunk(1);

    // 1) Compute all resident experts directly from moe-cache VRAM.
    if (res_count > 0) {
        run_expert_range(0, res_count);
    }

    // 2) Compute missed experts chunk-by-chunk with double-buffered ping-pong overlap.
    for (int g = 0; g < n_chunks; ++g) {
        const int b = g & 1;
        CUDA_CHECK(cudaStreamWaitEvent(compute_stream, ev_ready[b], 0));
        run_expert_range(res_count + g * C, res_count + std::min((g + 1) * C, miss_count));
        CUDA_CHECK(cudaEventRecord(ev_free[b], compute_stream));
        buf_used[b] = true;
        if (g + 2 < n_chunks) {
            issue_miss_chunk(g + 2);
        }
    }

    if (use_fallback_stage) {
        // fallback_stage came from ctx.pool() and was written by active_copy (different stream): sync before releasing!
        CUDA_CHECK(cudaStreamSynchronize(active_copy));
        CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    } else {
        CUDA_CHECK(cudaEventRecord(st.last_compute, compute_stream));
        st.compute_used = true;
    }

    st.layers_run++;
    st.exp_resident += (uint64_t) res_count;
    st.exp_copied   += (uint64_t) miss_count;
    st.dma_calls    += layer_dma_calls;
    st.dma_bytes    += layer_dma_bytes;

    if (out_resident) *out_resident = res_count;
    if (out_copied)   *out_copied   = miss_count;
    CUDA_CHECK(cudaGetLastError());
    return 6;
}

bool ggml_cuda_nemochonk_match_ungated_shexp(
        const ggml_cgraph * cgraph, int start, int n_tokens,
        const ggml_tensor * routed_down,
        ggml_cuda_nemochonk_shexp_match * out) {
    if (!cgraph || start < 0 || start + 6 >= cgraph->n_nodes ||
            n_tokens < 1 || n_tokens > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }
    ggml_tensor * up   = cgraph->nodes[start + 0];
    ggml_tensor * s1_n = cgraph->nodes[start + 1];
    ggml_tensor * th_n = cgraph->nodes[start + 2];
    ggml_tensor * s2_n = cgraph->nodes[start + 3];
    ggml_tensor * rl_n = cgraph->nodes[start + 4];
    ggml_tensor * sq_n = cgraph->nodes[start + 5];
    ggml_tensor * down = cgraph->nodes[start + 6];

    if (up->op != GGML_OP_MUL_MAT || s1_n->op != GGML_OP_SCALE || th_n->op != GGML_OP_UNARY ||
            s2_n->op != GGML_OP_SCALE || rl_n->op != GGML_OP_UNARY || sq_n->op != GGML_OP_SQR ||
            down->op != GGML_OP_MUL_MAT) {
        return false;
    }
    if (ggml_get_unary_op(th_n) != GGML_UNARY_OP_TANH || ggml_get_unary_op(rl_n) != GGML_UNARY_OP_RELU) {
        return false;
    }
    if (s1_n->src[0] != up || th_n->src[0] != s1_n || s2_n->src[0] != th_n ||
            rl_n->src[0] != s2_n || sq_n->src[0] != rl_n || down->src[1] != sq_n) {
        return false;
    }
    if (ggml_get_op_params_f32(s1_n, 1) != 0.0f || ggml_get_op_params_f32(s2_n, 1) != 0.0f) {
        return false;
    }
    const float s1 = ggml_get_op_params_f32(s1_n, 0);
    const float s2 = ggml_get_op_params_f32(s2_n, 0);
    if (s1 <= 0.0f || s2 <= 0.0f || fabsf(s1 * s2 - 1.0f) > 1e-3f) {
        return false;
    }
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * x  = up->src[1];
    const ggml_tensor * wd = down->src[0];
    if (!wu || !x || !wd || x == routed_down || x->view_src == routed_down) {
        return false;
    }
    const auto on_device_q = [](const ggml_tensor * w) {
        return w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
               ggml_is_contiguous(w) && ggml_is_quantized(w->type) &&
               w->ne[2] == 1 && w->ne[3] == 1 && (w->ne[0] % QK8_1) == 0;
    };
    if (!on_device_q(wu) || !on_device_q(wd)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
            x->ne[0] != wu->ne[0] || x->ne[1] != n_tokens || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (up->type != GGML_TYPE_F32 || !ggml_is_contiguous(up) ||
            down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
            wd->ne[0] != wu->ne[1] || (wu->ne[1] % QK8_1) != 0) {
        return false;
    }
    // Ensure none of the 6 intermediate tensors are consumed outside this 7-node chain.
    for (int k = start + 7; k < std::min(start + 64, cgraph->n_nodes); ++k) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = cgraph->nodes[k]->src[j];
            const ggml_tensor * r = (s && s->view_src) ? s->view_src : s;
            if (r && (r == up || r == s1_n || r == th_n || r == s2_n || r == rl_n || r == sq_n)) {
                return false;
            }
        }
    }
    if (out) {
        out->up          = up;
        out->sq          = sq_n;
        out->down        = down;
        out->clamp_limit = s2;
    }
    return true;
}

void ggml_cuda_nemochonk_shexp_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nemochonk_shexp_match & m,
        char * q8_x_buf,
        char * q8_mid_buf,
        int n_tokens,
        cudaStream_t stream1) {
    const ggml_tensor * wu = m.up->src[0];
    const ggml_tensor * x  = m.up->src[1];
    const ggml_tensor * wd = m.down->src[0];
    const int64_t n_embd   = wu->ne[0];
    const int64_t n_ff     = wu->ne[1];
    const int64_t pad_embd = GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const int64_t pad_ff   = GGML_PAD(n_ff,   MATRIX_ROW_PADDING);

    quantize_row_q8_1_cuda(
            (const float *) x->data, nullptr, q8_x_buf, wu->type,
            n_embd, n_embd, (int64_t) n_tokens * n_embd, (int64_t) n_tokens * n_embd,
            pad_embd, n_tokens, 1, 1, stream1);

    ggml_cuda_op_mul_mat_vec_q(
            ctx, wu, x, m.up,
            (const char *) wu->data, nullptr, q8_x_buf, (float *) m.up->data,
            0, n_ff, n_tokens, pad_embd, stream1);

    ggml_cuda_nemochonk_relu2_q8_1(
            (const float *) m.up->data, nullptr, q8_mid_buf,
            n_ff, pad_ff, n_tokens, m.clamp_limit, stream1);

    ggml_cuda_op_mul_mat_vec_q(
            ctx, wd, m.sq, m.down,
            (const char *) wd->data, nullptr, q8_mid_buf, (float *) m.down->data,
            0, wd->ne[1], n_tokens, pad_ff, stream1);
}
