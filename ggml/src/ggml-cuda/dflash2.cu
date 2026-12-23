// dflash2.cu - the DFlash2 drafter on the GPU (Qwen3.8-Flash-Next, Qwen4-35B-A3B, and compatible GGUF / DF2P drafters),
// one HIP / CUDA graph a round. Ported from Strata (MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors,
// https://github.com/Niko1221/Strata, engine/src/core/dflash2.cpp and engine/include/strata/core/dflash2.hpp at d46f5f2),
// extended with native GGUF tensor loading, FP16/BF16 KV rings, in-graph GPU tap/anchor gathers, fused head+selector GEMM,
// parallel pair selection, padded draft vocabularies, and compact KV-ring state serialization for prompt caching.
//
//   context  taps (n_taps x N a committed row) -> fc (n_taps*N -> N) -> hidden_norm -> per layer K (norm + rope) and V ->
//            ring slot pos % kRing (window + slack), tagged (epoch << 32 | pos)
//   block    8 rows: anchor embedding + 7x mask embedding; per layer rms -> dynamic 2-tap conv -> q, k, v ->
//            q/k norm + rope -> attention over ring + block keys -> o -> conv + residual -> rms -> conv -> gate/up ->
//            swiglu -> down -> conv + residual
//   selector final norm -> fused head + selector_hidden (rows 1..ndraft) -> strided top-16 -> parallel pair selector ->
//            ndraft tokens and their probabilities
#include "dflash2-strata.cuh"

#include <chrono>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-value"   // (the copies and frees whose status, as in Strata, is not checked)
#endif
#include "dflash2.cuh"
#include "../ggml-backend-moe-cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

__global__ void df2_copy_i32_kernel(const int32_t * __restrict__ src, int32_t * __restrict__ dst, int n) {
    const int i = threadIdx.x;
    if (i < n) {
        dst[i] = ((const volatile int32_t *) src)[i];
    }
}

__global__ void df2_zero_f32x4_kernel(float4 * __restrict__ dst, size_t n4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        dst[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

__global__ void df2_gather_rows_kernel(const uint8_t * __restrict__ src, int64_t src_row_bytes, int64_t dst_row_bytes,
                                       const int32_t * __restrict__ ids, int64_t n, uint8_t * __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n) {
        return;
    }
    const uint8_t * s = src + (int64_t) ids[r] * src_row_bytes;
    uint8_t * d = dst + r * dst_row_bytes;
    for (int64_t i = threadIdx.x; i < src_row_bytes; i += blockDim.x) {
        d[i] = s[i];
    }
}

// In-graph compute gather of n_new tap rows from target device pointers (replaces 5x SDMA cudaMemcpy2DAsync).
// d_meta[35] = row0, d_meta[36] = use_dev_taps (0 => host taps already in landing; 1 => contiguous row0+row; 2 => indirect d_meta[42+row]).
__global__ void df2_gather_taps_indirect_kernel(const uint64_t * __restrict__ m_ptrs, const int32_t * __restrict__ d_meta,
                                                int n_taps, int N, int n_new, float * __restrict__ landing) {
    const int mode = d_meta[36];
    if (mode == 0) {
        return;
    }
    const int row  = blockIdx.y;
    const int tap  = blockIdx.z;
    if (row >= n_new || tap >= n_taps) {
        return;
    }
    __shared__ const float * s_src;
    if (threadIdx.x == 0) {
        s_src = reinterpret_cast<const float *>(((const volatile uint64_t *) m_ptrs)[tap]);
    }
    __syncthreads();
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int N4   = N >> 2;
    if (col4 >= N4) {
        return;
    }
    const int src_row = (mode == 2) ? d_meta[42 + row] : (d_meta[35] + row);
    const float4 v = reinterpret_cast<const float4 *>(s_src + (size_t) src_row * N)[col4];
    float4 * dst = reinterpret_cast<float4 *>(landing + ((size_t) row * n_taps + tap) * N);
    dst[col4] = v;
}

// Conditional in-graph export of selector top-K tokens & pairwise bigram scores for branching tree construction.
// d_meta[41] = want_tree (0 => no-op).
__global__ void df2_export_tree_kernel(const int32_t * __restrict__ d_meta,
                                       const int32_t * __restrict__ toptok,
                                       const float   * __restrict__ pair_sc,
                                       int32_t       * __restrict__ m_tree_tok,
                                       float         * __restrict__ m_tree_pair,
                                       int n_tok, int n_pair) {
    if (d_meta[41] == 0) {
        return;
    }
    for (int i = threadIdx.x; i < n_tok; i += blockDim.x) {
        m_tree_tok[i] = toptok[i];
    }
    for (int i = threadIdx.x; i < n_pair; i += blockDim.x) {
        m_tree_pair[i] = pair_sc[i];
    }
}

// Direct compute gather for prompt context_dev chunks (up to 64 rows per launch, zero host round-trip / zero SDMA).
__global__ void df2_gather_taps_direct_kernel(const uint64_t * __restrict__ m_ptrs, int n_taps, int N, int row0, int n_rows,
                                              float * __restrict__ dst_buf) {
    const int row  = blockIdx.y;
    const int tap  = blockIdx.z;
    if (row >= n_rows || tap >= n_taps) {
        return;
    }
    __shared__ const float * s_src;
    if (threadIdx.x == 0) {
        s_src = reinterpret_cast<const float *>(((const volatile uint64_t *) m_ptrs)[tap]);
    }
    __syncthreads();
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int N4   = N >> 2;
    if (col4 >= N4) {
        return;
    }
    const float4 v = reinterpret_cast<const float4 *>(s_src + (size_t) (row0 + row) * N)[col4];
    float4 * dst = reinterpret_cast<float4 *>(dst_buf + ((size_t) row * n_taps + tap) * N);
    dst[col4] = v;
}

// Populate block input h[B][N]: rows 1..B-1 from GPU VRAM d_mask_embd (zero PCIe traffic);
// row 0 from GPU tok_embd_dev when d_meta[37] != 0, otherwise from mapped host m_embd[0..N-1].
__global__ void df2_fill_block_embd_kernel(const void * __restrict__ tok_embd_dev, int64_t tok_row_bytes, int32_t embd_fmt,
                                           float embd_scale, const float * __restrict__ m_embd, const float * __restrict__ d_mask_embd,
                                           const int32_t * __restrict__ d_meta, int N, float * __restrict__ h) {
    const int row = blockIdx.y;
    const int c   = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) {
        return;
    }
    if (row > 0) {
        h[(size_t) row * N + c] = d_mask_embd[c];
        return;
    }
    if (d_meta[37] != 0 && tok_embd_dev != nullptr) {
        const int64_t tok = (int64_t) d_meta[32];
        float v = 0.0f;
        if (embd_fmt == GGML_CUDA_DF2_EMBD_F32) {
            v = static_cast<const float *>(tok_embd_dev)[tok * N + c];
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_F16) {
            v = __half2float(static_cast<const __half *>(tok_embd_dev)[tok * N + c]);
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_BF16) {
            const uint16_t u = static_cast<const uint16_t *>(tok_embd_dev)[tok * N + c];
            v = __uint_as_float((uint32_t) u << 16);
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_Q8_0) {
            const uint8_t * blk = static_cast<const uint8_t *>(tok_embd_dev) + (size_t) tok * tok_row_bytes + (size_t) (c >> 5) * 34;
            const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(dh));
            v = (float) ((int8_t) blk[2 + (c & 31)]) * d;
        }
        if (embd_scale != 0.0f) {
            v *= embd_scale;
        }
        h[c] = v;
    } else {
        h[c] = ((const volatile float *) m_embd)[c];
    }
}

// Batched multi-slot block input populate: h[S * B][N] where slot s occupies rows [s*B .. s*B + B - 1].
__global__ void df2_fill_block_embd_batch_kernel(const void * __restrict__ tok_embd_dev, int64_t tok_row_bytes, int32_t embd_fmt,
                                                 float embd_scale, const float * __restrict__ m_embd_batch, const float * __restrict__ d_mask_embd,
                                                 const int32_t * __restrict__ d_anchors, int use_dev_embd, int B, int N, float * __restrict__ h) {
    const int s   = blockIdx.z;
    const int row = blockIdx.y;
    const int c   = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) {
        return;
    }
    const size_t dst_off = ((size_t) s * (size_t) B + (size_t) row) * (size_t) N + (size_t) c;
    if (row > 0) {
        h[dst_off] = d_mask_embd[c];
        return;
    }
    if (use_dev_embd != 0 && tok_embd_dev != nullptr) {
        const int64_t tok = (int64_t) d_anchors[s];
        float v = 0.0f;
        if (embd_fmt == GGML_CUDA_DF2_EMBD_F32) {
            v = static_cast<const float *>(tok_embd_dev)[tok * N + c];
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_F16) {
            v = __half2float(static_cast<const __half *>(tok_embd_dev)[tok * N + c]);
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_BF16) {
            const uint16_t u = static_cast<const uint16_t *>(tok_embd_dev)[tok * N + c];
            v = __uint_as_float((uint32_t) u << 16);
        } else if (embd_fmt == GGML_CUDA_DF2_EMBD_Q8_0) {
            const uint8_t * blk = static_cast<const uint8_t *>(tok_embd_dev) + (size_t) tok * tok_row_bytes + (size_t) (c >> 5) * 34;
            const uint16_t dh = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
            const float d = __half2float(__ushort_as_half(dh));
            v = (float) ((int8_t) blk[2 + (c & 31)]) * d;
        }
        if (embd_scale != 0.0f) {
            v *= embd_scale;
        }
        h[dst_off] = v;
    } else {
        h[dst_off] = ((const volatile float *) m_embd_batch)[(size_t) s * (size_t) N + (size_t) c];
    }
}

// Pack rows 1..ndraft_eff of each slot s in [0, S) from xqp/xdp (stride B rows per slot) into contiguous xqp_head/xdp_head.
__global__ void df2_pack_head_rows_kernel(const uint8_t * __restrict__ xqp, const float * __restrict__ xdp,
                                          uint8_t * __restrict__ xqp_head, float * __restrict__ xdp_head,
                                          int B, int ndraft_eff, int N) {
    const int s   = blockIdx.z;
    const int j   = blockIdx.y;
    const int c4  = blockIdx.x * blockDim.x + threadIdx.x;
    const int N4  = N >> 2;
    const int nb  = N >> 5;
    if (j >= ndraft_eff) {
        return;
    }
    const size_t src_row = (size_t) s * (size_t) B + 1u + (size_t) j;
    const size_t dst_row = (size_t) s * (size_t) ndraft_eff + (size_t) j;
    if (c4 < N4) {
        reinterpret_cast<uint32_t *>(xqp_head + dst_row * (size_t) N)[c4] =
            reinterpret_cast<const uint32_t *>(xqp + src_row * (size_t) N)[c4];
    }
    if (c4 < nb) {
        xdp_head[dst_row * (size_t) nb + (size_t) c4] = xdp[src_row * (size_t) nb + (size_t) c4];
    }
}

__global__ void df2_truncate_tags_kernel(int64_t * __restrict__ tag, int ring_slots, int32_t epoch, int64_t pos_from) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ring_slots) {
        return;
    }
    const int64_t t = tag[s];
    if (t >= 0 && (int32_t) (t >> 32) == epoch && (int64_t) (t & 0xffffffffll) >= pos_from) {
        tag[s] = -1ll;
    }
}

bool mapped(size_t bytes, void ** h, void ** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        return false;
    }
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

static size_t align64(size_t v) {
    return (v + 63u) & ~(size_t) 63u;
}

struct Df2RingStateHdr {
    uint32_t magic;
    uint32_t version;
    int32_t  L;
    int32_t  NKV;
    int32_t  HD;
    int32_t  elem_bytes;
    int32_t  ring_fmt;    // 0 = f32, 1 = f16, 2 = bf16
    int32_t  reserved;
    int64_t  ring_hi;
    int32_t  layer_span[8];
    int64_t  layer_pos_lo[8];
};

static constexpr uint32_t kDf2RingStateMagic   = 0x52324644u; // "DF2R"
static constexpr uint32_t kDf2RingStateVersion = 2u;

static thread_local void * g_df2_init_moe_session = nullptr;

static inline size_t df2_align256(size_t v) {
    return (v + 255u) & ~(size_t) 255u;
}

static inline int df2_pad512(int v) {
    return (v + 511) & ~511;
}

} // namespace

void ggml_backend_cuda_dflash2_set_init_moe_session(void * moe_session) {
    g_df2_init_moe_session = moe_session;
}

struct ggml_cuda_dflash2 {
    static constexpr int kMaxRows     = 16;
    static constexpr int kMaxDrafts   = kMaxRows - 1;
    static constexpr int kMetaCtxPos  = 0;   // [0..15] context positions
    static constexpr int kMetaBlkPos  = 16;  // [16..31] block positions
    static constexpr int kMetaAnchor  = 32;  // anchor token id
    static constexpr int kMetaAncPos  = 33;  // anchor position s
    static constexpr int kMetaEpoch   = 34;  // ring epoch
    static constexpr int kMetaRow0    = 35;  // tap row0
    static constexpr int kMetaDevTaps  = 36;  // use_dev_taps
    static constexpr int kMetaDevEmbd  = 37;  // use_dev_embd
    static constexpr int kMetaTempBits = 38;  // float bits of draft temperature (0 = greedy)
    static constexpr int kMetaSeed     = 39;  // uint32_t per-round PRNG seed
    static constexpr int kMetaWantQ    = 40;  // 1 = sample from softmax(sc / temp) & export top_k q
    static constexpr int kMetaWantTree = 41;  // 1 = export toptok + pair_scratch for host tree construction
    static constexpr int kMetaCtxRows  = 42;  // [42..57] indirect target layer_inp row indices when dev_taps == 2
    static constexpr int kMetaSize     = 64;

    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0, cols_pad = 0; uint64_t off = 0, bytes = 0, bytes_tiled = 0; };

    int device = -1;
    cudaStream_t cs = nullptr;
    std::vector<Tensor> tensors;
    uint8_t * blob = nullptr;
    size_t    blob_bytes = 0;
    uint64_t vram = 0;
    bool q4 = false;
    bool f16_ring = false;
    bool bf16_ring = false;
    int N = 2560, L = 5, NH = 32, NKV = 8, HD = 128, I = 7680, window = 2048, window_full = 2048, group = 16, rank = 256, mask_token = 0;
    int B = 8, max_drafts = 7, k_conv = 2, top_k = 16;
    bool is_dspine = false;
    int code = 0;
    uint32_t no_rope_mask = 0, full_attn_mask = 0;
    int  layer_window[8]     = {};
    int  layer_ring[8]       = {};
    int  layer_max_chunks[8] = {};
    bool layer_no_rope[8]    = {};
    float theta = 10000.0f, eps = 1e-6f;
    float logit_scale = 0.0f, logit_softcap = 0.0f;
    std::vector<int> taps;
    bool causal = false;   // the block's rows see the block's earlier keys only (Qwen4's drafter: is_causal)
    int conv_stride() const { return is_dspine ? 0 : 2 * k_conv * (N / group); }   // two convolutions of k_conv taps each
    int n_pad() const { return df2_pad512(N); }
    int tap_n_pad() const { return df2_pad512((int) std::max<size_t>(taps.size(), 1) * N); }

    // the head: the draft vocabulary's rows of the LM head, padded to a multiple of 16 and tiled for df2_gemm
    uint8_t * dhead = nullptr;
    size_t    dhead_bytes = 0;
    bool      dhead_q4 = false;

    // Dynamic prefill VRAM reclamation (Phase 2B): single borrowed slab [blob | dhead | KV rings] + host shadow
    bool      evict_mode          = false;
    bool      evicted             = false;
    bool      evict_slab_borrowed = false;
    bool      blob_transient      = false;
    bool      dhead_transient     = false;
    void    * moe_session         = nullptr;
    uint8_t * evict_slab          = nullptr;
    uint8_t * last_evict_slab     = nullptr;
    size_t    evict_off_dhead     = 0;
    size_t    evict_off_rings     = 0;
    size_t    evict_slab_bytes    = 0;
    uint8_t * host_shadow         = nullptr;
    size_t    host_shadow_bytes   = 0;
    bool      host_shadow_pinned  = false;
    int64_t   n_dvocab = 0;
    int64_t   n_dvocab_pad = 0;
    int32_t * dvocab = nullptr; // null => identity 0..n_dvocab-1
    bool      bound = false;

    // optional GPU-resident target token embeddings for in-graph anchor lookup
    const void * tok_embd_dev  = nullptr;
    int64_t      tok_row_bytes = 0;
    int32_t      tok_embd_fmt  = GGML_CUDA_DF2_EMBD_NONE;
    float        tok_embd_scale = 0.0f;
    float      * d_mask_embd   = nullptr;   // [N] in VRAM (rows 1..B-1 copied locally, zero PCIe)

    int32_t  * d_meta = nullptr;
    int32_t  * h_meta = nullptr, * m_meta = nullptr;
    uint64_t * h_tap_ptrs = nullptr, * m_tap_ptrs = nullptr; // mapped [8]: device pointers to target layer taps
    float    * h_embd = nullptr, * m_embd = nullptr;         // mapped [N]: fallback anchor embedding when tok_embd not on GPU
    int32_t  * h_out = nullptr;
    int32_t  * out_tok = nullptr;
    float    * out_prob = nullptr;
    int32_t  * h_out_q_tok = nullptr, * out_q_tok = nullptr;
    float    * h_out_q_prob = nullptr, * out_q_prob = nullptr;
    int32_t  * h_tree_tok = nullptr, * m_tree_tok = nullptr;
    float    * h_tree_pair = nullptr, * m_tree_pair = nullptr;

    float    * kring[8]   = {}, * vring[8]   = {};
    uint16_t * kring16[8] = {}, * vring16[8] = {};
    int64_t  * tag[8]     = {};
    float    * rt_ctx = nullptr, * rt_blk = nullptr;
    double   * rope_inv = nullptr;
    uint8_t  * xqp = nullptr; float * xdp = nullptr;
    uint8_t  * xqc = nullptr; float * xdc = nullptr;
    float    * fcy = nullptr, * kc = nullptr, * vc = nullptr;
    float    * h = nullptr, * xn = nullptr, * dyn = nullptr, * q = nullptr, * qn = nullptr, * k = nullptr, * v = nullptr, * kblk = nullptr;
    float    * o = nullptr, * gate = nullptr, * up = nullptr, * mlp = nullptr, * part = nullptr, * fn = nullptr;
    // Batched split-k zero slabs: 1 coalesced zero launch per record_context / record_block instead of ~30 df2_zero_segs launches.
    float    * sk_blk_slab = nullptr;
    size_t     sk_blk_slab_f = 0;
    size_t     sk_blk_layer_f = 0;
    size_t     sk_off_dyn_a = 0, sk_off_dyn_m = 0, sk_off_q = 0, sk_off_k = 0, sk_off_v = 0, sk_off_o = 0, sk_off_mlp = 0;
    float    * sk_ctx_slab = nullptr;
    size_t     sk_ctx_slab_f = 0;
    size_t     sk_ctx_kv_off = 0, sk_ctx_kv_layer_f = 0, sk_ctx_vc_off = 0;
    float    * logits = nullptr, * topval = nullptr, * hsel = nullptr, * pair_scratch = nullptr;
    int32_t  * toptok = nullptr;
    // DSpine scratch (allocated only when is_dspine == true)
    int32_t  * topidx = nullptr;
    float    * ds_hnorm = nullptr, * ds_rms = nullptr, * ds_raw = nullptr;
    float    * ds_codes = nullptr, * ds_q = nullptr, * ds_s = nullptr, * ds_v = nullptr, * ds_msg = nullptr, * ds_delta = nullptr;
    float    * ds_pred_code = nullptr, * ds_ref_msg = nullptr, * ds_ref_h = nullptr;
    int32_t  * ds_prev_tok = nullptr;
    // upstream fused GEMM + elementwise launches (LLAMA_DFLASH_FUSE bits: 1 akp/mkp+conv, 2 qkv+norm/rope, 8 ctx kv+ring)
    int fmask = 0;
    uint8_t * xqp2 = nullptr; float * xdp2 = nullptr;
    uint32_t * fcnt = nullptr;
    uint32_t * topscratch = nullptr;
    float    * landing = nullptr;    // [B][taps x N]: the round's context rows (the graphs are captured on it)
    float    * ctx_taps = nullptr;   // [64][taps x N]: a prompt's rows, a chunk at a time
    int32_t  * ctx_pos = nullptr;    // [64]: their positions
    int32_t    epoch = 0;
    int        n_slots = 1;
    int        max_batch = 1;
    std::vector<int32_t> slot_epoch;
    cudaGraphExec_t exec[kMaxRows + 1] = {}; // [0] = block-only, [1..B] = context(n) + block (single-slot fast path)
    std::vector<std::array<cudaGraphExec_t, kMaxRows + 1>> slot_exec; // per-slot graphs when n_slots > 1
    // Multi-slot batched forward staging (allocated only when max_batch > 1)
    uint8_t * xqp_head = nullptr; float * xdp_head = nullptr;
    int32_t * d_batch_meta = nullptr;
    int32_t * h_batch_meta = nullptr, * m_batch_meta = nullptr;
    float   * h_embd_batch = nullptr, * m_embd_batch = nullptr;
    int32_t * h_out_batch        = nullptr, * out_tok_batch    = nullptr;
    int32_t * h_out_q_tok_batch  = nullptr, * out_q_tok_batch  = nullptr;
    float   * h_out_q_prob_batch = nullptr, * out_q_prob_batch = nullptr;
    int       batch_meta_ints = 0;
    int ndraft = 7;
    int64_t rounds = 0;

    float    * slot_kring  (int l, int slot) const { return kring[l]   ? kring[l]   + (size_t) slot * (size_t) layer_ring[l] * (size_t) NKV * (size_t) HD : nullptr; }
    float    * slot_vring  (int l, int slot) const { return vring[l]   ? vring[l]   + (size_t) slot * (size_t) layer_ring[l] * (size_t) NKV * (size_t) HD : nullptr; }
    uint16_t * slot_kring16(int l, int slot) const { return kring16[l] ? kring16[l] + (size_t) slot * (size_t) layer_ring[l] * (size_t) NKV * (size_t) HD : nullptr; }
    uint16_t * slot_vring16(int l, int slot) const { return vring16[l] ? vring16[l] + (size_t) slot * (size_t) layer_ring[l] * (size_t) NKV * (size_t) HD : nullptr; }
    int64_t  * slot_tag    (int l, int slot) const { return tag[l]     ? tag[l]     + (size_t) slot * (size_t) layer_ring[l] : nullptr; }

    // DIAGNOSTIC (ggml_backend_cuda_dflash2_debug_rows): an eager round's residual stream [stage][B][N]
    float * dbg = nullptr;
    bool    dbg_on = false;
    void dbg_save(int stage, const float * src) {
        if (dbg_on && dbg) {
            cudaMemcpyAsync(dbg + (size_t) stage * B * N, src, (size_t) B * N * 4, cudaMemcpyDeviceToDevice, cs);
        }
    }

    const Tensor & find(const std::string & name) const {
        for (const auto & t : tensors) {
            if (t.name == name) {
                return t;
            }
        }
        throw std::runtime_error("dflash2: missing tensor " + name);
    }
    const float * f32(const std::string & name) const { return reinterpret_cast<const float *>(blob + find(name).off); }

    void invalidate_graphs() {
        if (device < 0) {
            return;
        }
        cudaSetDevice(device);
        if (cs) {
            cudaStreamSynchronize(cs);
        }
        for (auto & e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
        }
        for (auto & arr : slot_exec) {
            for (auto & e : arr) {
                if (e) {
                    cudaGraphExecDestroy(e);
                    e = nullptr;
                }
            }
        }
    }

    void gemm(std::initializer_list<const char *> names, std::initializer_list<float *> outs, int ncols, const uint8_t * xq, const float * xd, bool pre_zeroed = false) {
        Df2Mat mats[3];
        int n = 0, n_in = 0;
        auto it = outs.begin();
        for (const char * name : names) {
            const Tensor & t = find(name);
            mats[n] = Df2Mat{ blob + t.off, *it++, (int) t.rows, t.dtype == "q4_0" };
            if (n == 0) {
                n_in = (int) (t.cols_pad > 0 ? t.cols_pad : t.cols);
            }
            ++n;
        }
        df2_gemm(mats, n, xq, xd, n_in, ncols, cs, false, pre_zeroed);
    }

    ~ggml_cuda_dflash2() {
        if (device < 0) {
            return;
        }
        cudaSetDevice(device);
        if (cs) {
            cudaStreamSynchronize(cs);
        }
        for (auto & e : exec) {
            if (e) {
                cudaGraphExecDestroy(e);
            }
        }
        for (auto & arr : slot_exec) {
            for (auto & e : arr) {
                if (e) {
                    cudaGraphExecDestroy(e);
                }
            }
        }
        auto fr = [](void * p) { if (p) { cudaFree(p); } };
        if (evict_mode) {
            if (blob && blob_transient && moe_session && ggml_moe_cache.give_back_transient) {
                ggml_moe_cache.give_back_transient(moe_session, device, blob);
                blob = nullptr;
                blob_transient = false;
            }
            if (dhead && dhead_transient && moe_session && ggml_moe_cache.give_back_transient) {
                ggml_moe_cache.give_back_transient(moe_session, device, dhead);
                dhead = nullptr;
                dhead_transient = false;
            }
            if (evict_slab) {
                if (evict_slab_borrowed && moe_session && ggml_moe_cache.give_back_transient) {
                    ggml_moe_cache.give_back_transient(moe_session, device, evict_slab);
                } else {
                    cudaFree(evict_slab);
                }
                evict_slab = nullptr;
            }
            if (host_shadow) {
                if (host_shadow_pinned) {
                    cudaFreeHost(host_shadow);
                } else {
                    std::free(host_shadow);
                }
                host_shadow = nullptr;
            }
            for (int l = 0; l < 8; ++l) {
                fr(tag[l]);
            }
        } else {
            fr(blob); fr(dhead);
            for (int l = 0; l < 8; ++l) {
                fr(kring[l]);   fr(vring[l]);
                fr(kring16[l]); fr(vring16[l]);
                fr(tag[l]);
            }
        }
        fr(dvocab); fr(d_mask_embd); fr(d_meta); fr(rt_ctx); fr(rope_inv); fr(xqp); fr(xdp); fr(xqc); fr(xdc); fr(xqp2); fr(xdp2); fr(fcnt);
        fr(fcy); fr(kc); fr(vc); fr(h); fr(xn); fr(dyn); fr(q); fr(qn); fr(k); fr(v); fr(kblk); fr(o); fr(gate); fr(up); fr(mlp);
        fr(sk_blk_slab); fr(sk_ctx_slab);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel); fr(pair_scratch); fr(toptok); fr(topscratch); fr(landing); fr(ctx_taps); fr(ctx_pos); fr(dbg);
        fr(topidx); fr(ds_hnorm); fr(ds_rms); fr(ds_raw); fr(ds_codes); fr(ds_q); fr(ds_s); fr(ds_v); fr(ds_msg); fr(ds_delta);
        fr(ds_pred_code); fr(ds_ref_msg); fr(ds_ref_h); fr(ds_prev_tok);
        fr(xqp_head); fr(xdp_head); fr(d_batch_meta);
        if (h_meta)       { cudaFreeHost(h_meta); }
        if (h_tap_ptrs)   { cudaFreeHost(h_tap_ptrs); }
        if (h_embd)       { cudaFreeHost(h_embd); }
        if (h_out)              { cudaFreeHost(h_out); }
        if (h_out_q_tok)        { cudaFreeHost(h_out_q_tok); }
        if (h_out_q_prob)       { cudaFreeHost(h_out_q_prob); }
        if (h_tree_tok)         { cudaFreeHost(h_tree_tok); }
        if (h_tree_pair)        { cudaFreeHost(h_tree_pair); }
        if (h_batch_meta)       { cudaFreeHost(h_batch_meta); }
        if (h_embd_batch)       { cudaFreeHost(h_embd_batch); }
        if (h_out_batch)        { cudaFreeHost(h_out_batch); }
        if (h_out_q_tok_batch)  { cudaFreeHost(h_out_q_tok_batch); }
        if (h_out_q_prob_batch) { cudaFreeHost(h_out_q_prob_batch); }
        if (cs) { cudaStreamDestroy(cs); }
    }

    bool check_geometry(std::string & err) const {
        if (is_dspine) {
            if (tensors.empty() || taps.empty() || taps.size() > 8 || L < 1 || L > 8 || HD != kDf2Hd ||
                    NKV < 1 || NH < NKV || NH % NKV != 0 || B != 8 || top_k != 16 || !causal ||
                    N < 512 || N > 8192 || N % 512 || I % 512 || code <= 0 || code % 32 ||
                    rank <= 0 || rank % 32 || window <= 0 || window > 16384 || window_full <= 0 || window_full > 16384) {
                err = "dflash2: unsupported DSpine geometry (heads, 512-wide tiles, code/rank multiple of 32, B=8, top_k=16, causal, window <= 16384)";
                return false;
            }
            return true;
        }
        if (tensors.empty() || taps.empty() || taps.size() > 8 || L < 1 || L > 8 || HD != kDf2Hd ||
                NKV < 1 || NH < NKV || NH % NKV != 0 || (NH * HD) % 512 != 0 ||
                (B != 8 && B != 16) || (k_conv != 2 && k_conv != 4) || (top_k != 16 && top_k != 32) ||
                N < 512 || N > 8192 || N % 128 || I % 512 || group <= 0 || N % group || conv_stride() % 16 || rank != 256 ||
                window <= 0 || window > 16384 || window_full <= 0 || window_full > 16384) {
            err = "dflash2: unsupported geometry (attention heads, GEMM tiles, convolution, window or selector)";
            return false;
        }
        return true;
    }

    bool load(const std::string & path, int dev, std::string & err) {
        device = dev;
        cudaSetDevice(device);
        std::FILE * f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "dflash2: cannot open " + path; return false; }
        struct Closer { std::FILE * f; ~Closer() { std::fclose(f); } } closer{ f };
        uint32_t hdr[3];
        if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
        std::string index(hdr[2], ' ');
        if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
        const long data_off = 12 + (long) hdr[2];
        uint64_t total = 0;
        for (size_t i = 0; i < index.size();) {
            const size_t j = index.find('\n', i);
            if (j == std::string::npos) {
                break;
            }
            const std::string line = index.substr(i, j - i);
            i = j + 1;
            char a[256], b[64], c[256];
            long long v1, v2, v3, v4;
            if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
                const std::string key = b;
                if (key == "hidden") N = std::atoi(c);
                else if (key == "layers") L = std::atoi(c);
                else if (key == "heads") NH = std::atoi(c);
                else if (key == "kv_heads") NKV = std::atoi(c);
                else if (key == "head_dim") HD = std::atoi(c);
                else if (key == "inter") I = std::atoi(c);
                else if (key == "window") window = std::atoi(c);
                else if (key == "rope_theta") theta = (float) std::atof(c);
                else if (key == "eps") eps = (float) std::atof(c);
                else if (key == "conv_group") group = std::atoi(c);
                else if (key == "rank") rank = std::atoi(c);
                else if (key == "mask_token") mask_token = std::atoi(c);
                else if (key == "taps") {
                    taps.clear();
                    for (const char * p = c; *p;) {
                        taps.push_back(std::atoi(p));
                        while (*p && *p != ',') ++p;
                        if (*p == ',') ++p;
                    }
                }
            } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
                Tensor t;
                t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.cols_pad = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4; t.bytes_tiled = (uint64_t) v4;
                tensors.push_back(t);
                total = std::max(total, t.off + t.bytes);
            }
        }
        window_full = window;
        B = 8; k_conv = 2; top_k = 16; no_rope_mask = 0; full_attn_mask = 0;
        if (!check_geometry(err)) {
            return false;
        }
        void * init_ms = g_df2_init_moe_session;
        const bool use_mc = init_ms != nullptr && ggml_moe_cache.borrow_transient && ggml_moe_cache.give_back_transient;
        if (use_mc) {
            blob = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(init_ms, device, (size_t) total));
            if (blob) {
                moe_session    = init_ms;
                blob_transient = true;
                evict_mode     = true;
            }
        }
        if (!blob) {
            if (cudaMalloc((void **) &blob, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM"; return false; }
        }
        blob_bytes = (size_t) total;
        vram += total;
        uint64_t max_bytes = 0;
        for (const auto & t : tensors) {
            max_bytes = std::max(max_bytes, t.bytes);
        }
        std::vector<uint8_t> stage(max_bytes);
        uint8_t * tmp = nullptr;
        bool tmp_transient = false;
        if (evict_mode && moe_session) {
            tmp = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, (size_t) max_bytes));
            tmp_transient = (tmp != nullptr);
        }
        if (!tmp && cudaMalloc((void **) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
        struct TmpFree {
            uint8_t * p; bool trans; void * ms; int dev;
            ~TmpFree() {
                if (!p) return;
                if (trans && ms && ggml_moe_cache.give_back_transient) { ggml_moe_cache.give_back_transient(ms, dev, p); }
                else { cudaFree(p); }
            }
        } tmp_free{ tmp, tmp_transient, moe_session, device };
        for (const auto & t : tensors) {
#ifdef _WIN32
            _fseeki64(f, (__int64) (data_off + t.off), SEEK_SET);
#else
            fseeko(f, data_off + (off_t) t.off, SEEK_SET);
#endif
            if (std::fread(stage.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: the pack is shorter than its index"; return false; }
            const bool is_cb = t.name.find("_codebook") != std::string::npos;
            if (t.dtype == "q8_0" && !is_cb) {
                cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice);
                df2_q8_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            } else if (t.dtype == "q4_0" && !is_cb) {
                cudaMemcpy(tmp, stage.data(), t.bytes, cudaMemcpyHostToDevice);
                df2_q4_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
                q4 = true;
            } else {
                cudaMemcpy(blob + t.off, stage.data(), t.bytes, cudaMemcpyHostToDevice);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
        }
        if (ggml_cuda_stream_create(&cs, cudaStreamNonBlocking) != cudaSuccess) { err = "dflash2: stream"; return false; }
        return alloc(err);
    }

    // Native GGUF tensor loader (zero DF2P file required)
    bool load_tensors(const ggml_cuda_dflash2_cfg & cfg, const ggml_cuda_dflash2_tensor_desc * descs, int n_descs, std::string & err) {
        device        = cfg.device;
        N             = cfg.n_embd;
        L             = cfg.n_layer;
        NH            = cfg.n_head;
        NKV           = cfg.n_head_kv;
        HD            = cfg.head_dim;
        I             = cfg.n_ff;
        window         = cfg.window;
        window_full    = cfg.window_full > 0 ? cfg.window_full : cfg.window;
        group          = cfg.conv_group;
        rank           = cfg.rank;
        mask_token     = cfg.mask_token;
        causal         = cfg.causal != 0;
        is_dspine      = cfg.is_dspine != 0;
        code           = cfg.dspine_code;
        B              = cfg.block_size > 0 ? cfg.block_size : 8;
        k_conv         = cfg.conv_kernel > 0 ? cfg.conv_kernel : 2;
        top_k          = cfg.top_k > 0 ? cfg.top_k : 16;
        no_rope_mask   = cfg.no_rope_mask;
        full_attn_mask = cfg.full_attn_mask;
        theta          = cfg.rope_theta;
        eps            = cfg.rms_eps;
        logit_scale    = cfg.logit_scale;
        logit_softcap  = cfg.logit_softcap;
        n_slots        = cfg.n_slots > 1 ? cfg.n_slots : 1;
        taps.assign(cfg.taps, cfg.taps + std::max(0, std::min(cfg.n_taps, 8)));

        cudaSetDevice(device);
        tensors.clear();
        tensors.reserve((size_t) n_descs);
        uint64_t total = 0;
        uint64_t max_bytes = 0;
        for (int i = 0; i < n_descs; ++i) {
            const auto & d = descs[i];
            if (!d.name || !d.data || d.bytes == 0) {
                err = "dflash2: invalid tensor descriptor";
                return false;
            }
            Tensor t;
            t.name  = d.name;
            t.rows  = d.rows;
            t.cols  = d.cols;
            t.bytes = (uint64_t) d.bytes;
            switch (d.fmt) {
                case GGML_CUDA_DF2_FMT_F32:  t.dtype = "f32";  break;
                case GGML_CUDA_DF2_FMT_BF16: t.dtype = "bf16"; break;
                case GGML_CUDA_DF2_FMT_Q8_0: t.dtype = "q8_0"; break;
                case GGML_CUDA_DF2_FMT_Q4_0: t.dtype = "q4_0"; break;
                default: err = "dflash2: unsupported tensor format for " + t.name; return false;
            }
            const bool is_cb = t.name.find("_codebook") != std::string::npos || t.name.find("dspine_") != std::string::npos;
            if ((t.dtype == "q8_0" || t.dtype == "q4_0") && !is_cb) {
                t.cols_pad    = (t.cols + 511ll) & ~511ll;
                const uint64_t bpb = (t.dtype == "q4_0") ? 18ull : 34ull;
                t.bytes_tiled = (uint64_t) t.rows * (uint64_t) (t.cols_pad / 32) * bpb;
            } else {
                t.cols_pad    = t.cols;
                t.bytes_tiled = t.bytes;
            }
            total = align64(total);
            t.off = total;
            total += t.bytes_tiled;
            max_bytes = std::max(max_bytes, t.bytes_tiled);
            tensors.push_back(t);
        }
        total = align64(total);
        if (!check_geometry(err)) {
            return false;
        }
        void * init_ms = g_df2_init_moe_session;
        const bool use_mc = init_ms != nullptr && ggml_moe_cache.borrow_transient && ggml_moe_cache.give_back_transient;
        if (use_mc) {
            blob = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(init_ms, device, (size_t) total));
            if (blob) {
                moe_session    = init_ms;
                blob_transient = true;
                evict_mode     = true;
            }
        }
        if (!blob) {
            if (cudaMalloc((void **) &blob, total) != cudaSuccess) {
                err = "dflash2: weights do not fit in VRAM";
                return false;
            }
        }
        blob_bytes = (size_t) total;
        vram += total;
        uint8_t * tmp = nullptr;
        bool tmp_transient = false;
        if (evict_mode && moe_session) {
            tmp = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, (size_t) max_bytes));
            tmp_transient = (tmp != nullptr);
        }
        if (!tmp && cudaMalloc((void **) &tmp, max_bytes) != cudaSuccess) {
            err = "dflash2: upload scratch";
            return false;
        }
        struct TmpFree {
            uint8_t * p; bool trans; void * ms; int dev;
            ~TmpFree() {
                if (!p) return;
                if (trans && ms && ggml_moe_cache.give_back_transient) { ggml_moe_cache.give_back_transient(ms, dev, p); }
                else { cudaFree(p); }
            }
        } tmp_free{ tmp, tmp_transient, moe_session, device };
        for (int i = 0; i < n_descs; ++i) {
            const Tensor & t = tensors[(size_t) i];
            const bool is_cb = t.name.find("_codebook") != std::string::npos || t.name.find("dspine_") != std::string::npos;
            if (t.dtype == "q8_0" && !is_cb) {
                if (t.cols_pad == t.cols) {
                    cudaMemcpy(tmp, descs[i].data, (size_t) t.bytes, cudaMemcpyHostToDevice);
                } else {
                    const size_t src_rb = (size_t) (t.cols / 32) * 34u;
                    const size_t dst_rb = (size_t) (t.cols_pad / 32) * 34u;
                    cudaMemset(tmp, 0, (size_t) t.bytes_tiled);
                    cudaMemcpy2D(tmp, dst_rb, descs[i].data, src_rb, src_rb, (size_t) t.rows, cudaMemcpyHostToDevice);
                }
                df2_q8_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols_pad, (int) t.cols_pad, t.rows * t.cols_pad / 32, nullptr);
            } else if (t.dtype == "q4_0" && !is_cb) {
                if (t.cols_pad == t.cols) {
                    cudaMemcpy(tmp, descs[i].data, (size_t) t.bytes, cudaMemcpyHostToDevice);
                } else {
                    const size_t src_rb = (size_t) (t.cols / 32) * 18u;
                    const size_t dst_rb = (size_t) (t.cols_pad / 32) * 18u;
                    cudaMemset(tmp, 0, (size_t) t.bytes_tiled);
                    cudaMemcpy2D(tmp, dst_rb, descs[i].data, src_rb, src_rb, (size_t) t.rows, cudaMemcpyHostToDevice);
                }
                df2_q4_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols_pad / 2, (int) t.cols_pad, t.rows * t.cols_pad / 32, nullptr);
                q4 = true;
            } else {
                cudaMemcpy(blob + t.off, descs[i].data, (size_t) t.bytes, cudaMemcpyHostToDevice);
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                err = "dflash2: weight upload failed for " + t.name;
                return false;
            }
        }
        if (ggml_cuda_stream_create(&cs, cudaStreamNonBlocking) != cudaSuccess) {
            err = "dflash2: stream";
            return false;
        }
        return alloc(err);
    }

    bool alloc(std::string & err) {
        auto dev = [&](auto ** p, size_t n) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            if (cudaMalloc((void **) p, n * sizeof(T)) != cudaSuccess) {
                return false;
            }
            vram += n * sizeof(T);
            return true;
        };
        max_drafts = B - 1;
        ndraft     = max_drafts;
        n_slots    = std::max(1, n_slots);
        max_batch  = (n_slots > 1 && !is_dspine) ? std::min(n_slots, 4) : 1;
        slot_epoch.assign((size_t) n_slots, 0);
        if (n_slots > 1) {
            slot_exec.assign((size_t) n_slots, {});
        }
        int max_chunks_all = kDf2MaxChunks;
        for (int l = 0; l < L; ++l) {
            const bool is_full  = (full_attn_mask & (1u << l)) != 0;
            layer_window[l]     = is_full ? window_full : window;
            layer_ring[l]       = (layer_window[l] == 2048 && B == 8) ? 2064 : ((layer_window[l] + B + 15) & ~15);
            layer_max_chunks[l] = std::max(kDf2MaxChunks, (layer_window[l] + B + kDf2Chunk - 1) / kDf2Chunk);
            layer_no_rope[l]    = (no_rope_mask & (1u << l)) != 0;
            max_chunks_all      = std::max(max_chunks_all, layer_max_chunks[l]);
        }
        const int q_per_kv      = NH / NKV;
        const int groups_per_kv = (q_per_kv + 3) / 4;
        const int attn_groups   = NKV * groups_per_kv;
        const int row_tiles     = B / 8;

        const size_t Bs = (size_t) B;
        const size_t Bs_b = (size_t) B * (size_t) max_batch;
        const size_t Ds_b = (size_t) max_drafts * (size_t) max_batch;
        const size_t tap_n = std::max<size_t>(taps.size(), 1) * (size_t) N;
        const size_t tap_n_p = (size_t) tap_n_pad();
        const size_t N_p     = (size_t) n_pad();
        const size_t pair_n = (size_t) (1 + (max_drafts - 1) * top_k) * (size_t) top_k;
        f16_ring  = df2_f16_ring_supported();
        bf16_ring = !f16_ring && df2_bf16_ring_supported();
        const size_t xq_stride = std::max<size_t>(tap_n_p, std::max<size_t>(N_p, std::max<size_t>((size_t) I, (size_t) NH * (size_t) HD)));
        const size_t rt_total_rows = (size_t) 64 + (size_t) kMaxRows + Bs_b;
        bool ok = dev(&d_meta, kMetaSize) && dev(&d_mask_embd, (size_t) N) &&
                  dev(&xqp, xq_stride * (Bs_b + 1) + 4096) && dev(&xdp, (xq_stride / 32) * (Bs_b + 1) + 64) &&
                  dev(&xqc, (size_t) 80 * tap_n_p + 4096) && dev(&xdc, (size_t) 80 * (tap_n_p / 32) + 64) &&
                  dev(&rt_ctx, rt_total_rows * 128) &&
                  dev(&rope_inv, 64) && dev(&fcy, 64 * (size_t) N) && dev(&kc, 64 * (size_t) NKV * HD) && dev(&vc, 64 * (size_t) NKV * HD) &&
                  dev(&h, Bs_b * N) && dev(&xn, Bs_b * N) && (is_dspine || dev(&dyn, Bs_b * (size_t) conv_stride())) && dev(&q, Bs_b * NH * HD) && dev(&qn, Bs_b * NH * HD) &&
                  dev(&k, Bs_b * NKV * HD) && dev(&v, Bs_b * NKV * HD) && dev(&kblk, Bs_b * NKV * HD) && dev(&o, Bs_b * N) && dev(&gate, Bs_b * I) &&
                  dev(&up, Bs_b * I) && dev(&mlp, Bs_b * N) && dev(&part, (size_t) max_chunks_all * (size_t) (attn_groups * row_tiles) * 32 * 130) && dev(&fn, Bs_b * N) &&
                  dev(&topval, Ds_b * (size_t) top_k) && dev(&toptok, Ds_b * (size_t) top_k) && dev(&hsel, Ds_b * (size_t) rank) &&
                  dev(&pair_scratch, pair_n) &&
                  dev(&topscratch, Ds_b * (size_t) kDf2TopBlocks * (size_t) top_k * 2) && dev(&landing, Bs_b * tap_n) && dev(&ctx_taps, 64 * tap_n) && dev(&ctx_pos, 64);
        if (ok && max_batch > 1) {
            batch_meta_ints = (int) (Bs_b + 64 + (size_t) max_batch * 8);
            ok = dev(&xqp_head, Ds_b * N_p + 4096) &&
                 dev(&xdp_head, Ds_b * (N_p / 32) + 64) &&
                 dev(&d_batch_meta, (size_t) batch_meta_ints);
        }
        if (ok && !is_dspine) {
            const size_t cs_f  = align64(Bs * (size_t) conv_stride());
            const size_t q_f   = align64(Bs * (size_t) NH * (size_t) HD);
            const size_t kv_f  = align64(Bs * (size_t) NKV * (size_t) HD);
            const size_t n_f   = align64(Bs * (size_t) N);
            sk_off_dyn_a   = 0;
            sk_off_dyn_m   = sk_off_dyn_a + cs_f;
            sk_off_q       = sk_off_dyn_m + cs_f;
            sk_off_k       = sk_off_q + q_f;
            sk_off_v       = sk_off_k + kv_f;
            sk_off_o       = sk_off_v + kv_f;
            sk_off_mlp     = sk_off_o + n_f;
            sk_blk_layer_f = sk_off_mlp + n_f;
            sk_blk_slab_f  = sk_blk_layer_f; // single L2-hot layer slab (~0.98 MiB), zeroed once per layer (5 launches vs 25)

            const size_t cfcy_f = align64(16u * (size_t) N);
            const size_t ckv_f  = align64(16u * (size_t) NKV * (size_t) HD);
            sk_ctx_kv_off     = cfcy_f;
            sk_ctx_vc_off     = ckv_f;
            sk_ctx_kv_layer_f = 2u * ckv_f;
            sk_ctx_slab_f     = cfcy_f + (size_t) L * sk_ctx_kv_layer_f;

            ok = dev(&sk_blk_slab, sk_blk_slab_f) && dev(&sk_ctx_slab, sk_ctx_slab_f);
        }
        if (ok && is_dspine) {
            ok = dev(&topidx, Ds_b * (size_t) top_k) &&
                 dev(&ds_hnorm, Bs * N) &&
                 dev(&ds_rms, Bs) &&
                 dev(&ds_raw, Ds_b * N) &&
                 dev(&ds_codes, Bs * (size_t) code) &&
                 dev(&ds_q, Bs * (size_t) rank) &&
                 dev(&ds_s, Bs * (size_t) rank) &&
                 dev(&ds_v, Bs * (size_t) rank) &&
                 dev(&ds_msg, Ds_b * (size_t) rank) &&
                 dev(&ds_delta, Ds_b * N) &&
                 dev(&ds_pred_code, (size_t) code) &&
                 dev(&ds_ref_msg, (size_t) rank) &&
                 dev(&ds_ref_h, (size_t) N) &&
                 dev(&ds_prev_tok, 1);
        }
        for (int l = 0; ok && l < L; ++l) {
            const size_t rl = (size_t) layer_ring[l] * (size_t) n_slots;
            if (!evict_mode) {
                if (f16_ring || bf16_ring) {
                    ok = dev(&kring16[l], rl * NKV * HD) && dev(&vring16[l], rl * NKV * HD);
                } else {
                    ok = dev(&kring[l], rl * NKV * HD) && dev(&vring[l], rl * NKV * HD);
                }
            }
            if (ok) {
                ok = dev(&tag[l], rl);
            }
        }
        {
            const char * fe = getenv("LLAMA_DFLASH_FUSE");
            fmask = fe && fe[0] ? atoi(fe) : 11;
            if (is_dspine || B != 8 || k_conv != 2 || f16_ring || bf16_ring || no_rope_mask != 0 || full_attn_mask != 0 || !df2_fused_supported(N, N, group) || (NH * HD) % 512 != 0 || NH + NKV > 256) {
                fmask = 0;
            }
            if (ok && fmask != 0) {
                ok = dev(&xqp2, (size_t) 5 * N * 8 + 4096) && dev(&xdp2, (size_t) 5 * N / 32 * 8 + 64) && dev(&fcnt, 512);
                if (ok) {
                    cudaMemset(xqp2, 0, (size_t) 5 * N * 8 + 4096);
                    cudaMemset(xdp2, 0, ((size_t) 5 * N / 32 * 8 + 64) * 4);
                    cudaMemset(fcnt, 0, 512 * 4);
                }
            }
        }
        if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
        void * hd = nullptr, * dd = nullptr;
        if (!mapped(kMetaSize * 4, &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
        h_meta = (int32_t *) hd; m_meta = (int32_t *) dd;
        if (!mapped(8 * sizeof(uint64_t), &hd, &dd)) { err = "dflash2: mapped tap ptrs"; return false; }
        h_tap_ptrs = (uint64_t *) hd; m_tap_ptrs = (uint64_t *) dd;
        if (!mapped((size_t) N * 4, &hd, &dd)) { err = "dflash2: mapped anchor embd"; return false; }
        h_embd = (float *) hd; m_embd = (float *) dd;
        if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
        h_out = (int32_t *) hd; out_tok = (int32_t *) dd; out_prob = (float *) dd + 16;
        if (!mapped((size_t) kMaxRows * 32 * 4, &hd, &dd)) { err = "dflash2: mapped q_tok"; return false; }
        h_out_q_tok = (int32_t *) hd; out_q_tok = (int32_t *) dd;
        if (!mapped((size_t) kMaxRows * 32 * 4, &hd, &dd)) { err = "dflash2: mapped q_prob"; return false; }
        h_out_q_prob = (float *) hd; out_q_prob = (float *) dd;
        if (!mapped((size_t) kMaxDrafts * 32 * 4, &hd, &dd)) { err = "dflash2: mapped tree_tok"; return false; }
        h_tree_tok = (int32_t *) hd; m_tree_tok = (int32_t *) dd;
        const size_t max_pair_n = (size_t) (1 + (kMaxDrafts - 1) * 32) * 32u;
        if (!mapped(max_pair_n * 4, &hd, &dd)) { err = "dflash2: mapped tree_pair"; return false; }
        h_tree_pair = (float *) hd; m_tree_pair = (float *) dd;
        if (max_batch > 1) {
            if (!mapped((size_t) batch_meta_ints * 4, &hd, &dd)) { err = "dflash2: mapped batch meta"; return false; }
            h_batch_meta = (int32_t *) hd; m_batch_meta = (int32_t *) dd;
            if (!mapped((size_t) max_batch * (size_t) N * 4, &hd, &dd)) { err = "dflash2: mapped batch embd"; return false; }
            h_embd_batch = (float *) hd; m_embd_batch = (float *) dd;
            if (!mapped((size_t) max_batch * 32 * 4, &hd, &dd)) { err = "dflash2: mapped batch output"; return false; }
            h_out_batch = (int32_t *) hd; out_tok_batch = (int32_t *) dd;
            if (!mapped((size_t) max_batch * (size_t) kMaxRows * 32 * 4, &hd, &dd)) { err = "dflash2: mapped batch q_tok"; return false; }
            h_out_q_tok_batch = (int32_t *) hd; out_q_tok_batch = (int32_t *) dd;
            if (!mapped((size_t) max_batch * (size_t) kMaxRows * 32 * 4, &hd, &dd)) { err = "dflash2: mapped batch q_prob"; return false; }
            h_out_q_prob_batch = (float *) hd; out_q_prob_batch = (float *) dd;
        }
        rt_blk = rt_ctx + (size_t) kMaxRows * 128;   // a round's table: rows 0..15 its context rows, 16..16+B-1 its block's (one launch)
        cudaMemset(rt_ctx, 0, rt_total_rows * 128 * 4);
        df2_rope_inv(theta, rope_inv, nullptr);
        cudaMemset(xqp, 0, xq_stride * (Bs_b + 1) + 4096);
        cudaMemset(xdp, 0, ((xq_stride / 32) * (Bs_b + 1) + 64) * 4);
        cudaMemset(xqc, 0, (size_t) 80 * tap_n_p + 4096);
        cudaMemset(xdc, 0, ((size_t) 80 * (tap_n_p / 32) + 64) * 4);
        for (int l = 0; l < L; ++l) {
            const size_t rl = (size_t) layer_ring[l] * (size_t) n_slots;
            cudaMemset(tag[l], 0xff, rl * 8);
            if (!evict_mode) {
                if (f16_ring || bf16_ring) {
                    cudaMemset(kring16[l], 0, rl * NKV * HD * 2);
                    cudaMemset(vring16[l], 0, rl * NKV * HD * 2);
                } else {
                    cudaMemset(kring[l], 0, rl * NKV * HD * 4);
                    cudaMemset(vring[l], 0, rl * NKV * HD * 4);
                }
            }
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // Shadow transiently-borrowed tiled [blob | dhead] to pinned host RAM and release them back to moe-cache
    bool finalize_transient_shadow(std::string & err) {
        const size_t off_dhead = df2_align256(blob_bytes);
        const size_t off_rings = off_dhead + df2_align256(dhead_bytes);
        const size_t elem_b = (f16_ring || bf16_ring) ? 2u : 4u;
        size_t rings_total = 0;
        for (int l = 0; l < L; ++l) {
            const size_t one = df2_align256((size_t) layer_ring[l] * (size_t) n_slots * (size_t) NKV * (size_t) HD * elem_b);
            rings_total += 2u * one;
        }
        const size_t shadow_bytes = off_rings;
        const size_t slab_bytes   = off_rings + rings_total;

        uint8_t * shadow = nullptr;
        bool pinned = false;
        if (cudaHostAlloc((void **) &shadow, shadow_bytes, cudaHostAllocPortable) == cudaSuccess) {
            pinned = true;
        } else {
            (void) cudaGetLastError();
            shadow = (uint8_t *) std::malloc(shadow_bytes);
            if (!shadow) {
                err = "dflash2: failed to allocate host shadow for transient weights";
                return false;
            }
        }
        if (cudaMemcpy(shadow, blob, blob_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(shadow + off_dhead, dhead, dhead_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            if (pinned) { cudaFreeHost(shadow); } else { std::free(shadow); }
            err = "dflash2: D2H shadow copy of tiled weights failed";
            return false;
        }
        if (dhead && dhead_transient) {
            ggml_moe_cache.give_back_transient(moe_session, device, dhead);
            dhead = nullptr;
            dhead_transient = false;
        }
        if (blob && blob_transient) {
            ggml_moe_cache.give_back_transient(moe_session, device, blob);
            blob = nullptr;
            blob_transient = false;
        }
        host_shadow         = shadow;
        host_shadow_bytes   = shadow_bytes;
        host_shadow_pinned  = pinned;
        evict_off_dhead     = off_dhead;
        evict_off_rings     = off_rings;
        evict_slab_bytes    = slab_bytes;
        evict_mode          = true;
        evicted             = true;
        evict_slab          = nullptr;
        evict_slab_borrowed = false;
        vram               += rings_total;
        std::fprintf(stderr, "dflash2: built %.1f MiB tiled shadow in %s host RAM via moe-cache (0 MiB static weight VRAM, %.1f MiB evictable slab)\n",
                shadow_bytes / 1048576.0, pinned ? "pinned" : "pageable", slab_bytes / 1048576.0);
        return true;
    }

    // Legacy bind: gather Q8_0 rows from device head_w using vocab ids, padding to multiple of 16
    bool bind(const void * head_w, int64_t row_bytes, const int32_t * ids, int64_t n, const float * mask_embd, std::string & err) {
        cudaSetDevice(device);
        if (row_bytes != (int64_t) N / 32 * 34) { err = "dflash2: the target's head is not Q8_0 rows of the drafter's width"; return false; }
        if (n <= 0 || (n + kDf2TopBlocks - 1) / kDf2TopBlocks > 4096) { err = "dflash2: the draft vocabulary's size does not suit the head"; return false; }
        n_dvocab     = n;
        n_dvocab_pad = (n + 15) & ~15ll;
        dhead_q4     = false;
        const int N_p = n_pad();
        const int64_t pad_row_bytes = (int64_t) (N_p / 32) * 34;
        const size_t head_bytes = (size_t) n_dvocab_pad * (size_t) pad_row_bytes;
        uint8_t * rows = nullptr;
        bool rows_transient = false;
        if (cudaMalloc((void **) &dvocab, (size_t) n * 4) != cudaSuccess) {
            err = "dflash2: the draft head does not fit";
            return false;
        }
        if (evict_mode && moe_session && ggml_moe_cache.borrow_transient && ggml_moe_cache.give_back_transient) {
            rows = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, head_bytes));
            rows_transient = (rows != nullptr);
            dhead = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, head_bytes));
            dhead_transient = (dhead != nullptr);
        }
        if (!rows && cudaMalloc((void **) &rows, head_bytes) != cudaSuccess) {
            err = "dflash2: the draft head does not fit";
            return false;
        }
        struct RowsFree {
            uint8_t * p; bool trans; void * ms; int dev;
            ~RowsFree() {
                if (!p) return;
                if (trans && ms && ggml_moe_cache.give_back_transient) { ggml_moe_cache.give_back_transient(ms, dev, p); }
                else { cudaFree(p); }
            }
        } rows_free{ rows, rows_transient, moe_session, device };
        if (!dhead && cudaMalloc((void **) &dhead, head_bytes) != cudaSuccess) {
            err = "dflash2: the draft head does not fit";
            return false;
        }
        if (N_p > N) {
            cudaMemset(rows, 0, head_bytes);
        } else if (n_dvocab_pad > n) {
            cudaMemset(rows + (size_t) n * (size_t) pad_row_bytes, 0, (size_t) (n_dvocab_pad - n) * (size_t) pad_row_bytes);
        }
        cudaMemcpy(dvocab, ids, (size_t) n * 4, cudaMemcpyHostToDevice);
        df2_gather_rows_kernel<<<(unsigned) n, 256>>>((const uint8_t *) head_w, row_bytes, pad_row_bytes, dvocab, n, rows);
        df2_q8_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) N_p, N_p, n_dvocab_pad * (int64_t) N_p / 32, nullptr);
        cudaMemcpy(d_mask_embd, mask_embd, (size_t) N * 4, cudaMemcpyHostToDevice);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) { err = "dflash2: the draft head's gather failed"; return false; }
        dhead_bytes = head_bytes;
        vram += (uint64_t) dhead_bytes + (uint64_t) n * 4;
        const size_t logits_bytes = (size_t) max_drafts * (size_t) max_batch * (size_t) n_dvocab_pad * 4;
        if (cudaMalloc((void **) &logits, logits_bytes) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram += (uint64_t) logits_bytes;
        if (evict_mode && blob_transient && dhead_transient) {
            if (!finalize_transient_shadow(err)) {
                return false;
            }
        }
        bound = true;
        return true;
    }

    // Native bind: upload pre-gathered Q8_0 or Q4_0 head rows from host (works with FR65k, --spec-draft-vocab, LLAMA_TP_VOCAB_SPLIT=1, and full vocab)
    bool bind_host(const void * head_host_rows, int32_t head_fmt, const int32_t * ids, int64_t n, const float * mask_embd, std::string & err) {
        cudaSetDevice(device);
        if (head_fmt != GGML_CUDA_DF2_FMT_Q8_0 && head_fmt != GGML_CUDA_DF2_FMT_Q4_0) {
            err = "dflash2: head format must be Q8_0 or Q4_0";
            return false;
        }
        if (n <= 0 || (n + kDf2TopBlocks - 1) / kDf2TopBlocks > 4096) {
            err = "dflash2: draft vocabulary size out of range for top-k";
            return false;
        }
        dhead_q4     = (head_fmt == GGML_CUDA_DF2_FMT_Q4_0);
        const int N_p = n_pad();
        const int64_t row_bytes     = (int64_t) (N / 32)   * (dhead_q4 ? 18 : 34);
        const int64_t pad_row_bytes = (int64_t) (N_p / 32) * (dhead_q4 ? 18 : 34);
        n_dvocab     = n;
        n_dvocab_pad = (n + 15) & ~15ll;

        const size_t head_bytes = (size_t) n_dvocab_pad * (size_t) pad_row_bytes;
        uint8_t * rows = nullptr;
        bool rows_transient = false;
        if (ids != nullptr) {
            if (cudaMalloc((void **) &dvocab, (size_t) n * 4) != cudaSuccess) {
                err = "dflash2: draft vocab map alloc failed";
                return false;
            }
            cudaMemcpy(dvocab, ids, (size_t) n * 4, cudaMemcpyHostToDevice);
            vram += (uint64_t) n * 4;
        }
        if (evict_mode && moe_session && ggml_moe_cache.borrow_transient && ggml_moe_cache.give_back_transient) {
            rows = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, head_bytes));
            rows_transient = (rows != nullptr);
            dhead = static_cast<uint8_t *>(ggml_moe_cache.borrow_transient(moe_session, device, head_bytes));
            dhead_transient = (dhead != nullptr);
        }
        if (!rows && cudaMalloc((void **) &rows, head_bytes) != cudaSuccess) {
            err = "dflash2: draft head does not fit in VRAM";
            return false;
        }
        struct RowsFree {
            uint8_t * p; bool trans; void * ms; int dev;
            ~RowsFree() {
                if (!p) return;
                if (trans && ms && ggml_moe_cache.give_back_transient) { ggml_moe_cache.give_back_transient(ms, dev, p); }
                else { cudaFree(p); }
            }
        } rows_free{ rows, rows_transient, moe_session, device };
        if (!dhead && cudaMalloc((void **) &dhead, head_bytes) != cudaSuccess) {
            err = "dflash2: draft head does not fit in VRAM";
            return false;
        }
        if (N_p == N) {
            cudaMemcpy(rows, head_host_rows, (size_t) n * (size_t) row_bytes, cudaMemcpyHostToDevice);
            if (n_dvocab_pad > n) {
                cudaMemset(rows + (size_t) n * (size_t) row_bytes, 0, (size_t) (n_dvocab_pad - n) * (size_t) row_bytes);
            }
        } else {
            cudaMemset(rows, 0, head_bytes);
            cudaMemcpy2D(rows, (size_t) pad_row_bytes, head_host_rows, (size_t) row_bytes, (size_t) row_bytes, (size_t) n, cudaMemcpyHostToDevice);
        }
        if (dhead_q4) {
            df2_q4_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) (N_p / 2), N_p, n_dvocab_pad * (int64_t) N_p / 32, nullptr);
        } else {
            df2_q8_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) N_p, N_p, n_dvocab_pad * (int64_t) N_p / 32, nullptr);
        }
        cudaMemcpy(d_mask_embd, mask_embd, (size_t) N * 4, cudaMemcpyHostToDevice);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) {
            err = "dflash2: draft head tiling failed";
            return false;
        }
        dhead_bytes = head_bytes;
        vram += (uint64_t) dhead_bytes;
        const size_t logits_bytes = (size_t) max_drafts * (size_t) max_batch * (size_t) n_dvocab_pad * 4;
        if (cudaMalloc((void **) &logits, logits_bytes) != cudaSuccess) {
            err = "dflash2: draft logits do not fit in VRAM";
            return false;
        }
        vram += (uint64_t) logits_bytes;
        if (evict_mode && blob_transient && dhead_transient) {
            if (!finalize_transient_shadow(err)) {
                return false;
            }
        }
        bound = true;
        return true;
    }

    Df2Mat mat(const std::string & name, float * out) const {
        const Tensor & t = find(name);
        return Df2Mat{ blob + t.off, out, (int) t.rows, t.dtype == "q4_0" };
    }

    void record_kv(int n, const uint8_t * xq, const float * xd, const int32_t * pos, const float * rt, int slot = 0) {
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            if ((fmask & 8) && n <= 8) {
                df2_gemm_kv_ring(mat(p + "self_attn.k_proj.weight", kc), mat(p + "self_attn.v_proj.weight", vc), xq, xd, N, n,
                                 f32(p + "self_attn.k_norm.weight"), pos, rt, slot_kring(l, slot), slot_vring(l, slot), layer_ring[l], eps, slot_tag(l, slot), d_meta + kMetaEpoch, fcnt + 256, cs);
                continue;
            }
            gemm({ (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() }, { kc, vc }, n, xq, xd);
            const float * gk = f32(p + "self_attn.k_norm.weight");
            const float * rt_l = layer_no_rope[l] ? nullptr : rt;
            if (f16_ring) {
                df2_kv_ring_f16(kc, vc, gk, pos, rt_l, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
            } else if (bf16_ring) {
                df2_kv_ring_bf16(kc, vc, gk, pos, rt_l, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
            } else {
                df2_kv_ring(kc, vc, gk, pos, rt_l, slot_kring(l, slot), slot_vring(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
            }
        }
    }

    // n rows of taps (device [n][taps x N]) at the positions d_meta[0..n) (rope table rt_ctx already made)
    void record_context(const float * t, int n, int slot = 0) {
        const int tap_n   = (int) taps.size() * N;
        const int tap_n_p = tap_n_pad();
        const int N_p     = n_pad();
        df2_quant_rows(t, tap_n, n, xqc, xdc, cs, tap_n_p);
        const bool batch_zero_ctx = !is_dspine && n <= 16 && sk_ctx_slab != nullptr && (fmask & 8) == 0;
        if (batch_zero_ctx) {
            const size_t n4 = sk_ctx_slab_f >> 2;
            df2_zero_f32x4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, cs>>>((float4 *) sk_ctx_slab, n4);
            gemm({ "fc.weight" }, { sk_ctx_slab }, n, xqc, xdc, /*pre_zeroed=*/ true);
            df2_rms_quant(sk_ctx_slab, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs, N_p);
            for (int l = 0; l < L; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                float * kc_l = sk_ctx_slab + sk_ctx_kv_off + (size_t) l * sk_ctx_kv_layer_f;
                float * vc_l = kc_l + sk_ctx_vc_off;
                gemm({ (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() }, { kc_l, vc_l }, n, xqc, xdc, /*pre_zeroed=*/ true);
                const float * gk = f32(p + "self_attn.k_norm.weight");
                const float * rt_l = layer_no_rope[l] ? nullptr : rt_ctx;
                if (f16_ring) {
                    df2_kv_ring_f16(kc_l, vc_l, gk, d_meta + kMetaCtxPos, rt_l, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
                } else if (bf16_ring) {
                    df2_kv_ring_bf16(kc_l, vc_l, gk, d_meta + kMetaCtxPos, rt_l, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
                } else {
                    df2_kv_ring(kc_l, vc_l, gk, d_meta + kMetaCtxPos, rt_l, slot_kring(l, slot), slot_vring(l, slot), layer_ring[l], n, NKV, eps, cs, slot_tag(l, slot), d_meta + kMetaEpoch);
                }
            }
            return;
        }
        gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
        df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs, N_p);
        record_kv(n, xqc, xdc, d_meta + kMetaCtxPos, rt_ctx, slot);
    }

    void record_block(int slot = 0) {
        const int N_p = n_pad();
        const bool batch_zero_blk = !is_dspine && fmask == 0 && sk_blk_slab != nullptr;
        df2_fill_block_embd_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B), 256, 0, cs>>>(
            tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd, d_mask_embd, d_meta, N, h);
        dbg_save(0, h);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, B, N, eps, xqp, xdp, cs, N_p);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float * base_a = f32(p + "attention_conv.base_kernel");
            const float * base_m = f32(p + "mlp_conv.base_kernel");
            if (batch_zero_blk) {
                const size_t n4 = sk_blk_layer_f >> 2;
                df2_zero_f32x4_kernel<<<(unsigned) ((n4 + 255) / 256), 256, 0, cs>>>((float4 *) sk_blk_slab, n4);
            }
            float * sl    = batch_zero_blk ? sk_blk_slab : nullptr;
            float * dyn_a = batch_zero_blk ? (sl + sk_off_dyn_a) : dyn;
            float * dyn_m = batch_zero_blk ? (sl + sk_off_dyn_m) : dyn;
            float * q_l   = batch_zero_blk ? (sl + sk_off_q)     : q;
            float * k_l   = batch_zero_blk ? (sl + sk_off_k)     : k;
            float * v_l   = batch_zero_blk ? (sl + sk_off_v)     : v;
            float * o_l   = batch_zero_blk ? (sl + sk_off_o)     : o;
            float * mlp_l = batch_zero_blk ? (sl + sk_off_mlp)   : mlp;
            // fused: the convolution's output to xqp2 (its GEMM reads xqp), read by the q / k / v GEMM
            uint8_t * cq = xqp; float * cd = xdp;
            if (fmask & 1) {
                df2_gemm_conv_quant(mat(p + "attention_conv.kernel_projection.weight", dyn_a), xqp, xdp, N, xn, base_a, N, group, xqp2, xdp2, cs);
                cq = xqp2; cd = xdp2;
            } else {
                gemm({ (p + "attention_conv.kernel_projection.weight").c_str() }, { dyn_a }, B, xqp, xdp, batch_zero_blk);
                df2_conv_quant(xn, dyn_a, conv_stride(), base_a, B, N, group, xqp, xdp, cs, k_conv, N_p);
            }
            if (fmask & 2) {
                df2_gemm_qkv_norm_rope(mat(p + "self_attn.q_proj.weight", q_l), mat(p + "self_attn.k_proj.weight", k_l), mat(p + "self_attn.v_proj.weight", v_l),
                                       cq, cd, N, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk, qn, kblk, eps, fcnt, cs);
            } else {
                gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                     { q_l, k_l, v_l }, B, cq, cd, batch_zero_blk);
                df2_norm_rope_qk(q_l, k_l, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                 layer_no_rope[l] ? nullptr : rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            }
            if (f16_ring) {
                df2_attention_f16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v_l, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else if (bf16_ring) {
                df2_attention_bf16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v_l, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else {
                df2_attention(qn, slot_kring(l, slot), slot_vring(l, slot), kblk, v_l, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            }
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o_l }, B, xqp, xdp, batch_zero_blk);
            df2_conv_rms_quant(o_l, dyn_a + conv_stride() / 2, conv_stride(), base_a + (size_t) k_conv * N, h, f32(p + "post_attention_layernorm.weight"), xn, B, N, group, eps, xqp, xdp, cs, k_conv, N_p);
            if (fmask & 1) {
                df2_gemm_conv_quant(mat(p + "mlp_conv.kernel_projection.weight", dyn_m), xqp, xdp, N, xn, base_m, N, group, xqp2, xdp2, cs);
                gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp2, xdp2);
            } else {
                gemm({ (p + "mlp_conv.kernel_projection.weight").c_str() }, { dyn_m }, B, xqp, xdp, batch_zero_blk);
                df2_conv_quant(xn, dyn_m, conv_stride(), base_m, B, N, group, xqp, xdp, cs, k_conv, N_p);
                gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
            }
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp_l }, B, xqp, xdp, batch_zero_blk);
            const std::string next_gamma = l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp_l, dyn_m + conv_stride() / 2, conv_stride(), base_m + (size_t) k_conv * N, h, f32(next_gamma), l + 1 < L ? xn : fn, B, N, group, eps, xqp, xdp, cs, k_conv, N_p);
            dbg_save(l + 1, h);
        }
        dbg_save(L + 1, fn);

        // Final conv_rms_quant already quantized all B rows into xqp[0..B-1], xdp[0..B-1]; rows 1..ndraft start at +N_p / +(N_p/32).
        const uint8_t * xq_d = xqp + (size_t) N_p;
        const float   * xd_d = xdp + (size_t) (N_p / 32);
        const Tensor  & tsel = find("candidate_selector.hidden_projection.weight");
        const bool      sel_q4 = (tsel.dtype == "q4_0");
        Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
        Df2Mat ms{ blob + tsel.off, hsel, (int) tsel.rows, sel_q4 };
        if (dhead_q4 == sel_q4) {
            Df2Mat both[2] = { mh, ms };
            df2_gemm(both, 2, xq_d, xd_d, N_p, ndraft, cs);
        } else {
            df2_gemm(&mh, 1, xq_d, xd_d, N_p, ndraft, cs);
            df2_gemm(&ms, 1, xq_d, xd_d, N_p, ndraft, cs);
        }
        if (logit_scale != 0.0f || logit_softcap > 0.0f) {
            df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, ndraft, logit_scale, logit_softcap, cs);
        }
        df2_topk_strided(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, ndraft, topscratch, topval, toptok, cs, top_k);
        const Tensor & pc = find("candidate_selector.predecessor_codebook");
        const Tensor & sc = find("candidate_selector.successor_codebook");
        const Df2CbFmt cb_fmt = pc.dtype == "q4_0" ? DF2_CB_Q4_0 : (pc.dtype == "q8_0" ? DF2_CB_Q8_0 : DF2_CB_BF16);
        df2_select_fmt(hsel, topval, toptok, blob + pc.off, blob + sc.off, rank, ndraft, d_meta + kMetaAnchor,
                       out_tok, out_prob, cs, cb_fmt, pair_scratch, top_k,
                       d_meta + kMetaTempBits, reinterpret_cast<const uint32_t *>(d_meta + kMetaSeed),
                       d_meta + kMetaWantQ, out_q_tok, out_q_prob);
        const int tree_n_tok  = ndraft * top_k;
        const int tree_n_pair = (1 + (ndraft - 1) * top_k) * top_k;
        df2_export_tree_kernel<<<1, 256, 0, cs>>>(d_meta, toptok, pair_scratch, m_tree_tok, m_tree_pair, tree_n_tok, tree_n_pair);
    }

    void profile_round(int n_new, int slot = 0) {
#if defined(GGML_USE_HIP)
        using ev_t = hipEvent_t;
        auto mk = []() { ev_t e = nullptr; hipEventCreate(&e); return e; };
        auto rec = [&](ev_t e) { hipEventRecord(e, cs); };
        auto del = [](ev_t e) { hipEventDestroy(e); };
        auto elapsed_us = [](ev_t a, ev_t b) -> float { float ms = 0.0f; hipEventElapsedTime(&ms, a, b); return ms * 1000.0f; };
#else
        using ev_t = cudaEvent_t;
        auto mk = []() { ev_t e = nullptr; cudaEventCreate(&e); return e; };
        auto rec = [&](ev_t e) { cudaEventRecord(e, cs); };
        auto del = [](ev_t e) { cudaEventDestroy(e); };
        auto elapsed_us = [](ev_t a, ev_t b) -> float { float ms = 0.0f; cudaEventElapsedTime(&ms, a, b); return ms * 1000.0f; };
#endif
        ev_t ev_start = mk(), ev_meta = mk(), ev_fc = mk(), ev_ckv = mk(), ev_embd = mk();
        ev_t ev_head = mk(), ev_topk = mk(), ev_sel = mk();
        ev_t le[8][8] = {};
        for (int l = 0; l < L; ++l) {
            for (int s = 0; s < 8; ++s) { le[l][s] = mk(); }
        }
        rec(ev_start);
        df2_copy_i32_kernel<<<1, kMetaSize, 0, cs>>>(m_meta, d_meta, kMetaSize);
        if (n_new > 0) {
            const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) n_new, (unsigned) taps.size());
            df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, cs>>>(m_tap_ptrs, d_meta, (int) taps.size(), N, n_new, landing);
            df2_rope_table_inv(d_meta, kMaxRows + B, rope_inv, rt_ctx, cs);
        } else {
            df2_rope_table_inv(d_meta + kMetaBlkPos, B, rope_inv, rt_blk, cs);
        }
        rec(ev_meta);
        if (n_new > 0) {
            const int tap_n = (int) taps.size() * N;
            df2_quant_rows(landing, tap_n, n_new, xqc, xdc, cs, tap_n_pad());
            gemm({ "fc.weight" }, { fcy }, n_new, xqc, xdc);
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n_new, N, eps, xqc, xdc, cs, n_pad());
        }
        rec(ev_fc);
        if (n_new > 0) {
            record_kv(n_new, xqc, xdc, d_meta + kMetaCtxPos, rt_ctx, slot);
        }
        rec(ev_ckv);

        if (is_dspine) {
            df2_fill_block_embd_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B), 256, 0, cs>>>(
                tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd, d_mask_embd, d_meta, N, h);
            rec(ev_embd);
            const Tensor & t_cb  = find("dspine_codebook.weight");
            const Tensor & t_wg  = find("dspine_gate.weight");
            const Tensor & t_wpg = find("dspine_pred_gate.weight");
            const Tensor & t_wpv = find("dspine_prev.weight");
            const float  * bg    = f32("dspine_gate.bias");
            const int      cb_fmt = dspine_fmt_id(t_cb.dtype);
            const bool     wg_bf16  = (t_wg.dtype == "bf16");
            const bool     wpg_bf16 = (t_wpg.dtype == "bf16");
            const bool     wpv_bf16 = (t_wpv.dtype == "bf16");
            const bool     use_fused_gate = wg_bf16 && wpg_bf16 && wpv_bf16 && B == 8 && (code % 8 == 0) &&
                (((uintptr_t)(blob + t_wg.off) & 15) == 0) && (((uintptr_t)(blob + t_wpg.off) & 15) == 0) &&
                (((uintptr_t)(blob + t_wpv.off) & 15) == 0) && (((uintptr_t)ds_codes & 15) == 0);
            for (int l = 0; l < L; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                rec(le[l][0]);
                df2_rms_quant(h, f32(p + "input_layernorm.weight"), nullptr, B, N, eps, xqp, xdp, cs);
                gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                     { q, k, v }, B, xqp, xdp);
                df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                                 layer_no_rope[l] ? nullptr : rt_blk, qn, kblk, B, NH, NKV, eps, cs);
                if (f16_ring) {
                    df2_attention_f16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
                } else if (bf16_ring) {
                    df2_attention_bf16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
                } else {
                    df2_attention(qn, slot_kring(l, slot), slot_vring(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
                }
                gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, B, xqp, xdp);
                df2_add_rms_quant(o, h, f32(p + "post_attention_layernorm.weight"), B, N, eps, xqp, xdp, cs);
                rec(le[l][1]);
                gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
                df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
                gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, B, xqp, xdp);
                df2_add_inplace(h, mlp, B * N, cs);
                rec(le[l][2]);
                const Tensor & t_wr = find(p + "dspine_read.weight");
                const Tensor & t_ww = find(p + "dspine_write.weight");
                const bool ww_bf16 = (t_ww.dtype == "bf16");
                df2_dspine_rms_norm(h, ds_hnorm, ds_rms, (l == L - 1) ? ds_raw : nullptr, B, N, eps, cs);
                df2_dspine_mat_mul(blob + t_wr.off, t_wr.dtype == "bf16", ds_hnorm, ds_codes, code, N, B, cs);
                df2_dspine_l2norm_anchor(ds_codes, blob + t_cb.off, cb_fmt, d_meta + kMetaAnchor, B, code, eps, cs);
                rec(le[l][3]);
                if (use_fused_gate) {
                    df2_dspine_gate_qsv_msg(blob + t_wg.off, true, blob + t_wpg.off, true, blob + t_wpv.off, true,
                                            bg, ds_codes, ds_q, ds_msg, rank, code, B, cs);
                } else {
                    df2_dspine_mat_mul(blob + t_wg.off,  wg_bf16,  ds_codes, ds_q, rank, code, B, cs);
                    df2_dspine_mat_mul(blob + t_wpg.off, wpg_bf16, ds_codes, ds_s, rank, code, B, cs);
                    df2_dspine_mat_mul(blob + t_wpv.off, wpv_bf16, ds_codes, ds_v, rank, code, B, cs);
                    df2_dspine_gate_msg(ds_q + (size_t) rank, ds_s, ds_v, bg, ds_msg, B - 1, rank, cs);
                }
                rec(le[l][4]);
                if (ww_bf16 && (rank % 8 == 0) && (((uintptr_t)(blob + t_ww.off) & 15) == 0) && (((uintptr_t)ds_msg & 15) == 0)) {
                    df2_dspine_write_add(blob + t_ww.off, true, ds_msg, h + (size_t) N, ds_rms + 1, N, rank, B - 1, cs);
                } else {
                    df2_dspine_mat_mul(blob + t_ww.off, ww_bf16, ds_msg, ds_delta, N, rank, B - 1, cs);
                    df2_dspine_add_scaled(h + (size_t) N, ds_delta, ds_rms + 1, B - 1, N, cs);
                }
                rec(le[l][5]);
            }
            const float * norm_w = f32("norm.weight");
            df2_rms_quant(h, norm_w, fn, B, N, eps, xqp, xdp, cs);
            const uint8_t * xq_d = xqp + (size_t) N;
            const float   * xd_d = xdp + (size_t) (N / 32);
            Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
            df2_gemm(&mh, 1, xq_d, xd_d, N, ndraft, cs);
            if (logit_scale != 0.0f || logit_softcap > 0.0f) {
                df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, ndraft, logit_scale, logit_softcap, cs);
            }
            rec(ev_head);
            df2_topk_strided_idx(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, ndraft, topscratch, topval, toptok, topidx, cs);
            rec(ev_topk);
            const Tensor & t_ww_last = find("layers." + std::to_string(L - 1) + ".dspine_write.weight");
            df2_dspine_refine_walk(
                ds_raw, ds_rms, ds_q,
                blob + t_cb.off, cb_fmt,
                blob + t_wpg.off, wpg_bf16,
                blob + t_wpv.off, wpv_bf16,
                bg,
                blob + t_ww_last.off, t_ww_last.dtype == "bf16",
                norm_w,
                dhead, dhead_q4, n_dvocab_pad,
                toptok, topidx,
                d_meta + kMetaAnchor,
                N, code, rank, ndraft, eps, logit_scale, logit_softcap,
                ds_pred_code, ds_ref_msg, ds_ref_h, ds_prev_tok,
                out_tok, out_prob, cs);
            rec(ev_sel);
            cudaStreamSynchronize(cs);

            float s_attn = 0, s_mlp = 0, s_read = 0, s_gate = 0, s_write = 0;
            for (int l = 0; l < L; ++l) {
                s_attn  += elapsed_us(le[l][0], le[l][1]);
                s_mlp   += elapsed_us(le[l][1], le[l][2]);
                s_read  += elapsed_us(le[l][2], le[l][3]);
                s_gate  += elapsed_us(le[l][3], le[l][4]);
                s_write += elapsed_us(le[l][4], le[l][5]);
            }
            std::fprintf(stderr,
                "dspine prof (rd=%lld pos=%d n_new=%d ndraft=%d %s/%s): total=%.0f us | meta=%.0f fc=%.0f ckv=%.0f embd=%.0f | "
                "L*(attn=%.0f mlp=%.0f ds_read=%.0f ds_gate=%.0f ds_write=%.0f) | head=%.0f topk=%.0f refine=%.0f\n",
                (long long) rounds, h_meta[kMetaAncPos], n_new, ndraft, q4 ? "Q4" : "Q8", dhead_q4 ? "hQ4" : "hQ8",
                elapsed_us(ev_start, ev_sel),
                elapsed_us(ev_start, ev_meta), elapsed_us(ev_meta, ev_fc), elapsed_us(ev_fc, ev_ckv), elapsed_us(ev_ckv, ev_embd),
                s_attn, s_mlp, s_read, s_gate, s_write,
                elapsed_us(le[L - 1][5], ev_head), elapsed_us(ev_head, ev_topk), elapsed_us(ev_topk, ev_sel));

            del(ev_start); del(ev_meta); del(ev_fc); del(ev_ckv);
            del(ev_embd); del(ev_head); del(ev_topk); del(ev_sel);
            for (int l = 0; l < L; ++l) {
                for (int s = 0; s < 8; ++s) { del(le[l][s]); }
            }
            return;
        }

        const int N_p = n_pad();
        df2_fill_block_embd_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B), 256, 0, cs>>>(
            tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd, d_mask_embd, d_meta, N, h);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, B, N, eps, xqp, xdp, cs, N_p);
        rec(ev_embd);

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float * base_a = f32(p + "attention_conv.base_kernel");
            const float * base_m = f32(p + "mlp_conv.base_kernel");
            rec(le[l][0]);
            gemm({ (p + "attention_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
            df2_conv_quant(xn, dyn, conv_stride(), base_a, B, N, group, xqp, xdp, cs, k_conv, N_p);
            rec(le[l][1]);
            gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                 { q, k, v }, B, xqp, xdp);
            df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                             layer_no_rope[l] ? nullptr : rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            rec(le[l][2]);
            if (f16_ring) {
                df2_attention_f16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else if (bf16_ring) {
                df2_attention_bf16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else {
                df2_attention(qn, slot_kring(l, slot), slot_vring(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            }
            rec(le[l][3]);
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, B, xqp, xdp);
            df2_conv_rms_quant(o, dyn + conv_stride() / 2, conv_stride(), base_a + (size_t) k_conv * N, h, f32(p + "post_attention_layernorm.weight"), xn, B, N, group, eps, xqp, xdp, cs, k_conv, N_p);
            rec(le[l][4]);
            gemm({ (p + "mlp_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
            df2_conv_quant(xn, dyn, conv_stride(), base_m, B, N, group, xqp, xdp, cs, k_conv, N_p);
            rec(le[l][5]);
            gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            rec(le[l][6]);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, B, xqp, xdp);
            const std::string next_gamma = l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp, dyn + conv_stride() / 2, conv_stride(), base_m + (size_t) k_conv * N, h, f32(next_gamma), l + 1 < L ? xn : fn, B, N, group, eps, xqp, xdp, cs, k_conv, N_p);
            rec(le[l][7]);
        }

        const uint8_t * xq_d = xqp + (size_t) N_p;
        const float   * xd_d = xdp + (size_t) (N_p / 32);
        const Tensor  & tsel = find("candidate_selector.hidden_projection.weight");
        const bool      sel_q4 = (tsel.dtype == "q4_0");
        Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
        Df2Mat ms{ blob + tsel.off, hsel, (int) tsel.rows, sel_q4 };
        if (dhead_q4 == sel_q4) {
            Df2Mat both[2] = { mh, ms };
            df2_gemm(both, 2, xq_d, xd_d, N_p, ndraft, cs);
        } else {
            df2_gemm(&mh, 1, xq_d, xd_d, N_p, ndraft, cs);
            df2_gemm(&ms, 1, xq_d, xd_d, N_p, ndraft, cs);
        }
        if (logit_scale != 0.0f || logit_softcap > 0.0f) {
            df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, ndraft, logit_scale, logit_softcap, cs);
        }
        rec(ev_head);
        df2_topk_strided(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, ndraft, topscratch, topval, toptok, cs, top_k);
        rec(ev_topk);
        const Tensor & pc = find("candidate_selector.predecessor_codebook");
        const Tensor & sc = find("candidate_selector.successor_codebook");
        const Df2CbFmt cb_fmt = pc.dtype == "q4_0" ? DF2_CB_Q4_0 : (pc.dtype == "q8_0" ? DF2_CB_Q8_0 : DF2_CB_BF16);
        df2_select_fmt(hsel, topval, toptok, blob + pc.off, blob + sc.off, rank, ndraft, d_meta + kMetaAnchor,
                       out_tok, out_prob, cs, cb_fmt, pair_scratch, top_k,
                       d_meta + kMetaTempBits, reinterpret_cast<const uint32_t *>(d_meta + kMetaSeed),
                       d_meta + kMetaWantQ, out_q_tok, out_q_prob);
        const int tree_n_tok  = ndraft * top_k;
        const int tree_n_pair = (1 + (ndraft - 1) * top_k) * top_k;
        df2_export_tree_kernel<<<1, 256, 0, cs>>>(d_meta, toptok, pair_scratch, m_tree_tok, m_tree_pair, tree_n_tok, tree_n_pair);
        rec(ev_sel);
        cudaStreamSynchronize(cs);

        float s_ca = 0, s_qkv = 0, s_attn = 0, s_o = 0, s_cm = 0, s_gu = 0, s_dn = 0;
        for (int l = 0; l < L; ++l) {
            s_ca   += elapsed_us(le[l][0], le[l][1]);
            s_qkv  += elapsed_us(le[l][1], le[l][2]);
            s_attn += elapsed_us(le[l][2], le[l][3]);
            s_o    += elapsed_us(le[l][3], le[l][4]);
            s_cm   += elapsed_us(le[l][4], le[l][5]);
            s_gu   += elapsed_us(le[l][5], le[l][6]);
            s_dn   += elapsed_us(le[l][6], le[l][7]);
        }
        std::fprintf(stderr,
            "dflash2 prof (rd=%lld pos=%d n_new=%d ndraft=%d %s/%s): total=%.0f us | meta=%.0f fc=%.0f ckv=%.0f embd=%.0f | "
            "L*(ca=%.0f qkv=%.0f attn=%.0f o=%.0f cm=%.0f gu=%.0f dn=%.0f) | head=%.0f topk=%.0f sel=%.0f\n",
            (long long) rounds, h_meta[kMetaAncPos], n_new, ndraft, q4 ? "Q4" : "Q8", dhead_q4 ? "hQ4" : "hQ8",
            elapsed_us(ev_start, ev_sel),
            elapsed_us(ev_start, ev_meta), elapsed_us(ev_meta, ev_fc), elapsed_us(ev_fc, ev_ckv), elapsed_us(ev_ckv, ev_embd),
            s_ca, s_qkv, s_attn, s_o, s_cm, s_gu, s_dn,
            elapsed_us(le[L - 1][7], ev_head), elapsed_us(ev_head, ev_topk), elapsed_us(ev_topk, ev_sel));

        del(ev_start); del(ev_meta); del(ev_fc); del(ev_ckv);
        del(ev_embd); del(ev_head); del(ev_topk); del(ev_sel);
        for (int l = 0; l < L; ++l) {
            for (int s = 0; s < 8; ++s) { del(le[l][s]); }
        }
    }

    static int dspine_fmt_id(const std::string & dt) {
        if (dt == "bf16") return 1;
        if (dt == "q8_0") return 2;
        if (dt == "q4_0") return 3;
        return 0;
    }

    void record_block_dspine(int slot = 0) {
        df2_fill_block_embd_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B), 256, 0, cs>>>(
            tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd, d_mask_embd, d_meta, N, h);
        dbg_save(0, h);

        const Tensor & t_cb  = find("dspine_codebook.weight");
        const Tensor & t_wg  = find("dspine_gate.weight");
        const Tensor & t_wpg = find("dspine_pred_gate.weight");
        const Tensor & t_wpv = find("dspine_prev.weight");
        const float  * bg    = f32("dspine_gate.bias");
        const int      cb_fmt = dspine_fmt_id(t_cb.dtype);
        const bool     wg_bf16  = (t_wg.dtype == "bf16");
        const bool     wpg_bf16 = (t_wpg.dtype == "bf16");
        const bool     wpv_bf16 = (t_wpv.dtype == "bf16");

        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            // 1. Attention
            df2_rms_quant(h, f32(p + "input_layernorm.weight"), nullptr, B, N, eps, xqp, xdp, cs);
            gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                 { q, k, v }, B, xqp, xdp);
            df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                             layer_no_rope[l] ? nullptr : rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            if (f16_ring) {
                df2_attention_f16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else if (bf16_ring) {
                df2_attention_bf16(qn, slot_kring16(l, slot), slot_vring16(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            } else {
                df2_attention(qn, slot_kring(l, slot), slot_vring(l, slot), kblk, v, d_meta + kMetaAncPos, layer_ring[l], layer_window[l], NH, NKV, part, xqp, xdp, cs, slot_tag(l, slot), d_meta + kMetaEpoch, causal, layer_max_chunks[l], B);
            }
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, B, xqp, xdp);
            df2_add_rms_quant(o, h, f32(p + "post_attention_layernorm.weight"), B, N, eps, xqp, xdp, cs);
            // 2. MLP
            gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, B, xqp, xdp);
            df2_add_inplace(h, mlp, B * N, cs);
            // 3. DSpine code bridge write (stash raw/rms/q on final layer)
            const Tensor & t_wr = find(p + "dspine_read.weight");
            const Tensor & t_ww = find(p + "dspine_write.weight");
            df2_dspine_rms_norm(h, ds_hnorm, ds_rms, (l == L - 1) ? ds_raw : nullptr, B, N, eps, cs);
            df2_dspine_mat_mul(blob + t_wr.off, t_wr.dtype == "bf16", ds_hnorm, ds_codes, code, N, B, cs);
            df2_dspine_l2norm_anchor(ds_codes, blob + t_cb.off, cb_fmt, d_meta + kMetaAnchor, B, code, eps, cs);
            const bool use_fused_gate = wg_bf16 && wpg_bf16 && wpv_bf16 && B == 8 && (code % 8 == 0) &&
                (((uintptr_t)(blob + t_wg.off) & 15) == 0) && (((uintptr_t)(blob + t_wpg.off) & 15) == 0) &&
                (((uintptr_t)(blob + t_wpv.off) & 15) == 0) && (((uintptr_t)ds_codes & 15) == 0);
            if (use_fused_gate) {
                df2_dspine_gate_qsv_msg(blob + t_wg.off, true, blob + t_wpg.off, true, blob + t_wpv.off, true,
                                        bg, ds_codes, ds_q, ds_msg, rank, code, B, cs);
            } else {
                df2_dspine_mat_mul(blob + t_wg.off,  wg_bf16,  ds_codes, ds_q, rank, code, B, cs);
                df2_dspine_mat_mul(blob + t_wpg.off, wpg_bf16, ds_codes, ds_s, rank, code, B, cs);
                df2_dspine_mat_mul(blob + t_wpv.off, wpv_bf16, ds_codes, ds_v, rank, code, B, cs);
                df2_dspine_gate_msg(ds_q + (size_t) rank, ds_s, ds_v, bg, ds_msg, B - 1, rank, cs);
            }
            const bool ww_bf16 = (t_ww.dtype == "bf16");
            if (ww_bf16 && (rank % 8 == 0) && (((uintptr_t)(blob + t_ww.off) & 15) == 0) && (((uintptr_t)ds_msg & 15) == 0)) {
                df2_dspine_write_add(blob + t_ww.off, true, ds_msg, h + (size_t) N, ds_rms + 1, N, rank, B - 1, cs);
            } else {
                df2_dspine_mat_mul(blob + t_ww.off, ww_bf16, ds_msg, ds_delta, N, rank, B - 1, cs);
                df2_dspine_add_scaled(h + (size_t) N, ds_delta, ds_rms + 1, B - 1, N, cs);
            }
            dbg_save(l + 1, h);
        }

        // 4. Final norm + pass-1 LM head logits (rows 1..ndraft)
        const float * norm_w = f32("norm.weight");
        df2_rms_quant(h, norm_w, fn, B, N, eps, xqp, xdp, cs);
        dbg_save(L + 1, fn);
        const uint8_t * xq_d = xqp + (size_t) N;
        const float   * xd_d = xdp + (size_t) (N / 32);
        Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
        df2_gemm(&mh, 1, xq_d, xd_d, N, ndraft, cs);
        if (logit_scale != 0.0f || logit_softcap > 0.0f) {
            df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, ndraft, logit_scale, logit_softcap, cs);
        }
        // 5. Top-16 (both target token IDs in toptok and raw draft indices in topidx) + serial 7-step refine walk
        df2_topk_strided_idx(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, ndraft, topscratch, topval, toptok, topidx, cs);
        const Tensor & t_ww_last = find("layers." + std::to_string(L - 1) + ".dspine_write.weight");
        df2_dspine_refine_walk(
            ds_raw, ds_rms, ds_q,
            blob + t_cb.off, cb_fmt,
            blob + t_wpg.off, wpg_bf16,
            blob + t_wpv.off, wpv_bf16,
            bg,
            blob + t_ww_last.off, t_ww_last.dtype == "bf16",
            norm_w,
            dhead, dhead_q4, n_dvocab_pad,
            toptok, topidx,
            d_meta + kMetaAnchor,
            N, code, rank, ndraft, eps, logit_scale, logit_softcap,
            ds_pred_code, ds_ref_msg, ds_ref_h, ds_prev_tok,
            out_tok, out_prob, cs);
    }

    bool capture(int n, std::string & err, int slot = 0) {
        cudaGraphExec_t & target_exec = (n_slots > 1) ? slot_exec[(size_t) slot][(size_t) n] : exec[n];
        if (target_exec) {
            return true;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
        bool ok = true;
        try {
            df2_copy_i32_kernel<<<1, kMetaSize, 0, cs>>>(m_meta, d_meta, kMetaSize);
            if (n > 0) {
                const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) n, (unsigned) taps.size());
                df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, cs>>>(m_tap_ptrs, d_meta, (int) taps.size(), N, n, landing);
                df2_rope_table_inv(d_meta, kMaxRows + B, rope_inv, rt_ctx, cs);
                record_context(landing, n, slot);
            } else {
                df2_rope_table_inv(d_meta + kMetaBlkPos, B, rope_inv, rt_blk, cs);
            }
            if (is_dspine) {
                record_block_dspine(slot);
            } else {
                record_block(slot);
            }
        } catch (const std::exception & e) {
            err = e.what();
            ok = false;
        }
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (!ok) {
            if (graph) { cudaGraphDestroy(graph); }
            return false;
        }
#if defined(GGML_USE_HIP)
        const cudaError_t ie = cudaGraphInstantiate(&target_exec, graph, nullptr, nullptr, 0);
#else
        const cudaError_t ie = cudaGraphInstantiate(&target_exec, graph, 0);
#endif
        if (ce != cudaSuccess || ie != cudaSuccess) {
            if (graph) { cudaGraphDestroy(graph); }
            err = std::string("dflash2: capture: ") + cudaGetErrorString(ce != cudaSuccess ? ce : ie);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(target_exec, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    // Queue a chunk of up to 64 context rows asynchronously on cs (caller syncs once after all chunks)
    bool context_chunk_async(const float * t, int n, int64_t pos0, std::string & err, int slot = 0) {
        try {
            df2_iota_pos(ctx_pos, (int32_t) pos0, n, cs);
            df2_rope_table_inv(ctx_pos, n, rope_inv, rt_ctx, cs);
            const int tap_n = (int) taps.size() * N;
            df2_quant_rows(t, tap_n, n, xqc, xdc, cs, tap_n_pad());
            gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs, n_pad());
            record_kv(n, xqc, xdc, ctx_pos, rt_ctx, slot);
        } catch (const std::exception & e) {
            err = e.what();
            return false;
        }
        return true;
    }

    // Batched multi-slot DFlash2 forward over S in [2, max_batch]: shares ALL weight reads (fc, k/v, conv_proj, qkv,
    // o, gate/up, down, 202K dhead, sel_proj) across S slots while isolating each slot's conv, KV ring attention, and selector.
    bool draft_batch_micro(const ggml_cuda_dflash2_draft_req * reqs, int S, const float * const * dev_layers, int n_layers) {
        const size_t tap_n = taps.size() * (size_t) N;
        const int M_blk    = S * B;
        int ndraft_eff     = 1;
        int total_new      = 0;
        int ctx_off[8]     = {};
        bool any_dev_taps  = false;
        for (int i = 0; i < S; ++i) {
            const int cap_i = reqs[i].max_drafts > 0 ? std::min(reqs[i].max_drafts, max_drafts) : ndraft;
            ndraft_eff = std::max(ndraft_eff, std::max(1, cap_i));
            ctx_off[i] = total_new;
            total_new += reqs[i].n_new;
            if (reqs[i].n_new > 0 && reqs[i].use_dev_taps) {
                any_dev_taps = true;
            }
        }
        if (any_dev_taps) {
            if (!dev_layers || n_layers != (int) taps.size()) {
                return false;
            }
            for (int t = 0; t < n_layers; ++t) {
                h_tap_ptrs[t] = (uint64_t) (uintptr_t) dev_layers[t];
            }
        }
        const bool use_dev_embd = (tok_embd_dev != nullptr && tok_embd_fmt != GGML_CUDA_DF2_EMBD_NONE);

        // Layout inside h_batch_meta / d_batch_meta:
        //   [0 .. M_blk)                   : block positions (S * B)
        //   [off_ctx .. off_ctx + 64)      : context positions (total_new <= max_batch * B <= 64)
        //   [off_anc .. off_anc + S)       : anchor token IDs
        //   [off_apos .. off_apos + S)     : anchor positions
        //   [off_ep .. off_ep + S)         : per-slot ring epochs
        //   [off_temp .. off_temp + S)     : per-slot float temperature bits
        //   [off_seed .. off_seed + S)     : per-slot uint32 PRNG seeds
        //   [off_wantq .. off_wantq + S)   : per-slot want_q flag (1 = sample & export top_k q)
        const int off_ctx   = M_blk;
        const int off_anc   = off_ctx + 64;
        const int off_apos  = off_anc + max_batch;
        const int off_ep    = off_apos + max_batch;
        const int off_temp  = off_ep + max_batch;
        const int off_seed  = off_temp + max_batch;
        const int off_wantq = off_seed + max_batch;

        for (int i = 0; i < S; ++i) {
            const auto & r = reqs[i];
            const int64_t s_pos = r.pos0 + r.n_new;
            for (int b = 0; b < B; ++b) {
                h_batch_meta[i * B + b] = (int32_t) (s_pos + b);
            }
            for (int k = 0; k < r.n_new; ++k) {
                h_batch_meta[off_ctx + ctx_off[i] + k] = (int32_t) (r.pos0 + k);
            }
            h_batch_meta[off_anc  + i] = r.anchor;
            h_batch_meta[off_apos + i] = (int32_t) s_pos;
            h_batch_meta[off_ep   + i] = slot_epoch[(size_t) r.slot];
            const bool want_q_i = (r.temp > 0.0f && r.q_tok != nullptr && r.q_prob != nullptr && r.q_stride >= top_k);
            int32_t tbits = 0;
            if (want_q_i) {
                std::memcpy(&tbits, &r.temp, sizeof(int32_t));
            }
            h_batch_meta[off_temp  + i] = tbits;
            h_batch_meta[off_seed  + i] = (int32_t) r.seed;
            h_batch_meta[off_wantq + i] = want_q_i ? 1 : 0;
            if (!use_dev_embd) {
                if (!r.anchor_embd) { return false; }
                std::memcpy(h_embd_batch + (size_t) i * (size_t) N, r.anchor_embd, (size_t) N * sizeof(float));
            }
            for (int j = 0; j < max_drafts; ++j) {
                ((volatile int32_t *) h_out_batch)[i * 32 + j] = -1;
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        const int meta_copy_n = off_wantq + S;
        df2_copy_i32_kernel<<<(unsigned) ((meta_copy_n + 255) / 256), 256, 0, cs>>>(m_batch_meta, d_batch_meta, meta_copy_n);

        // 1. Batched context update across all slots with n_new > 0 (reads fc, k_proj, v_proj weights ONCE!)
        if (total_new > 0) {
            for (int i = 0; i < S; ++i) {
                const auto & r = reqs[i];
                if (r.n_new <= 0) { continue; }
                float * dst_taps = landing + (size_t) ctx_off[i] * tap_n;
                if (r.use_dev_taps) {
                    const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) r.n_new, (unsigned) taps.size());
                    df2_gather_taps_direct_kernel<<<ggrid, 256, 0, cs>>>(m_tap_ptrs, (int) taps.size(), N, (int) r.row0, r.n_new, dst_taps);
                } else {
                    if (!r.taps_host) { return false; }
                    cudaMemcpyAsync(dst_taps, r.taps_host, (size_t) r.n_new * tap_n * sizeof(float), cudaMemcpyHostToDevice, cs);
                }
            }
            df2_rope_table_inv(d_batch_meta + off_ctx, total_new, rope_inv, rt_ctx, cs);
            df2_quant_rows(landing, (int) tap_n, total_new, xqc, xdc, cs, tap_n_pad());
            gemm({ "fc.weight" }, { fcy }, total_new, xqc, xdc);
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, total_new, N, eps, xqc, xdc, cs, n_pad());
            for (int l = 0; l < L; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                gemm({ (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() }, { kc, vc }, total_new, xqc, xdc);
                const float * gk = f32(p + "self_attn.k_norm.weight");
                for (int i = 0; i < S; ++i) {
                    const int n_i = reqs[i].n_new;
                    if (n_i <= 0) { continue; }
                    const int slot = reqs[i].slot;
                    const int c0   = ctx_off[i];
                    const float * kc_i = kc + (size_t) c0 * (size_t) NKV * (size_t) HD;
                    const float * vc_i = vc + (size_t) c0 * (size_t) NKV * (size_t) HD;
                    const float * rt_i = layer_no_rope[l] ? nullptr : (rt_ctx + (size_t) c0 * 128);
                    const int32_t * pos_i = d_batch_meta + off_ctx + c0;
                    const int32_t * ep_i  = d_batch_meta + off_ep + i;
                    if (f16_ring) {
                        df2_kv_ring_f16(kc_i, vc_i, gk, pos_i, rt_i, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n_i, NKV, eps, cs, slot_tag(l, slot), ep_i);
                    } else if (bf16_ring) {
                        df2_kv_ring_bf16(kc_i, vc_i, gk, pos_i, rt_i, slot_kring16(l, slot), slot_vring16(l, slot), layer_ring[l], n_i, NKV, eps, cs, slot_tag(l, slot), ep_i);
                    } else {
                        df2_kv_ring(kc_i, vc_i, gk, pos_i, rt_i, slot_kring(l, slot), slot_vring(l, slot), layer_ring[l], n_i, NKV, eps, cs, slot_tag(l, slot), ep_i);
                    }
                }
            }
        }

        // 2. Batched block forward across all M_blk = S * B rows (reads ALL layer weights ONCE!)
        const int N_p = n_pad();
        float * rt_blk_b = rt_ctx + (size_t) 64 * 128;
        df2_rope_table_inv(d_batch_meta, M_blk, rope_inv, rt_blk_b, cs);
        df2_fill_block_embd_batch_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B, (unsigned) S), 256, 0, cs>>>(
            tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd_batch, d_mask_embd,
            d_batch_meta + off_anc, use_dev_embd ? 1 : 0, B, N, h);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, M_blk, N, eps, xqp, xdp, cs, N_p);

        const int cs_dim = conv_stride();
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float * base_a = f32(p + "attention_conv.base_kernel");
            const float * base_m = f32(p + "mlp_conv.base_kernel");

            gemm({ (p + "attention_conv.kernel_projection.weight").c_str() }, { dyn }, M_blk, xqp, xdp);
            for (int i = 0; i < S; ++i) {
                df2_conv_quant(xn + (size_t) i * B * N, dyn + (size_t) i * B * cs_dim, cs_dim, base_a, B, N, group,
                               xqp + (size_t) i * B * N_p, xdp + (size_t) i * B * (N_p / 32), cs, k_conv, N_p);
            }
            gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                 { q, k, v }, M_blk, xqp, xdp);
            df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"),
                             layer_no_rope[l] ? nullptr : rt_blk_b, qn, kblk, M_blk, NH, NKV, eps, cs);
            for (int i = 0; i < S; ++i) {
                const int slot = reqs[i].slot;
                const float * qn_i   = qn   + (size_t) i * B * NH  * HD;
                const float * kblk_i = kblk + (size_t) i * B * NKV * HD;
                const float * v_i    = v    + (size_t) i * B * NKV * HD;
                uint8_t * xqp_i = xqp + (size_t) i * B * NH * HD;
                float   * xdp_i = xdp + (size_t) i * B * ((NH * HD) / 32);
                const int32_t * ap_i = d_batch_meta + off_apos + i;
                const int32_t * ep_i = d_batch_meta + off_ep   + i;
                if (f16_ring) {
                    df2_attention_f16(qn_i, slot_kring16(l, slot), slot_vring16(l, slot), kblk_i, v_i, ap_i, layer_ring[l], layer_window[l], NH, NKV, part, xqp_i, xdp_i, cs, slot_tag(l, slot), ep_i, causal, layer_max_chunks[l], B);
                } else if (bf16_ring) {
                    df2_attention_bf16(qn_i, slot_kring16(l, slot), slot_vring16(l, slot), kblk_i, v_i, ap_i, layer_ring[l], layer_window[l], NH, NKV, part, xqp_i, xdp_i, cs, slot_tag(l, slot), ep_i, causal, layer_max_chunks[l], B);
                } else {
                    df2_attention(qn_i, slot_kring(l, slot), slot_vring(l, slot), kblk_i, v_i, ap_i, layer_ring[l], layer_window[l], NH, NKV, part, xqp_i, xdp_i, cs, slot_tag(l, slot), ep_i, causal, layer_max_chunks[l], B);
                }
            }
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, M_blk, xqp, xdp);
            for (int i = 0; i < S; ++i) {
                df2_conv_rms_quant(o + (size_t) i * B * N, dyn + (size_t) i * B * cs_dim + cs_dim / 2, cs_dim, base_a + (size_t) k_conv * N,
                                   h + (size_t) i * B * N, f32(p + "post_attention_layernorm.weight"), xn + (size_t) i * B * N,
                                   B, N, group, eps, xqp + (size_t) i * B * N_p, xdp + (size_t) i * B * (N_p / 32), cs, k_conv, N_p);
            }
            gemm({ (p + "mlp_conv.kernel_projection.weight").c_str() }, { dyn }, M_blk, xqp, xdp);
            for (int i = 0; i < S; ++i) {
                df2_conv_quant(xn + (size_t) i * B * N, dyn + (size_t) i * B * cs_dim, cs_dim, base_m, B, N, group,
                               xqp + (size_t) i * B * N_p, xdp + (size_t) i * B * (N_p / 32), cs, k_conv, N_p);
            }
            gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, M_blk, xqp, xdp);
            df2_swiglu_quant(gate, up, M_blk, I, xqp, xdp, cs);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, M_blk, xqp, xdp);
            const std::string next_gamma = l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            for (int i = 0; i < S; ++i) {
                df2_conv_rms_quant(mlp + (size_t) i * B * N, dyn + (size_t) i * B * cs_dim + cs_dim / 2, cs_dim, base_m + (size_t) k_conv * N,
                                   h + (size_t) i * B * N, f32(next_gamma), (l + 1 < L ? xn : fn) + (size_t) i * B * N,
                                   B, N, group, eps, xqp + (size_t) i * B * N_p, xdp + (size_t) i * B * (N_p / 32), cs, k_conv, N_p);
            }
        }

        // 3. Batched draft head + selector over ONLY S * ndraft_eff rows (reads 202K dhead ONCE!)
        const int M_head = S * ndraft_eff;
        df2_pack_head_rows_kernel<<<dim3((unsigned) (((N_p >> 2) + 255) / 256), (unsigned) ndraft_eff, (unsigned) S), 256, 0, cs>>>(
            xqp, xdp, xqp_head, xdp_head, B, ndraft_eff, N_p);
        const Tensor & tsel = find("candidate_selector.hidden_projection.weight");
        const bool sel_q4 = (tsel.dtype == "q4_0");
        Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
        Df2Mat ms{ blob + tsel.off, hsel, (int) tsel.rows, sel_q4 };
        if (dhead_q4 == sel_q4) {
            Df2Mat both[2] = { mh, ms };
            df2_gemm(both, 2, xqp_head, xdp_head, N_p, M_head, cs);
        } else {
            df2_gemm(&mh, 1, xqp_head, xdp_head, N_p, M_head, cs);
            df2_gemm(&ms, 1, xqp_head, xdp_head, N_p, M_head, cs);
        }
        if (logit_scale != 0.0f || logit_softcap > 0.0f) {
            df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, M_head, logit_scale, logit_softcap, cs);
        }
        df2_topk_strided(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, M_head, topscratch, topval, toptok, cs, top_k);
        const Tensor & pc = find("candidate_selector.predecessor_codebook");
        const Tensor & sc = find("candidate_selector.successor_codebook");
        const Df2CbFmt cb_fmt = pc.dtype == "q4_0" ? DF2_CB_Q4_0 : (pc.dtype == "q8_0" ? DF2_CB_Q8_0 : DF2_CB_BF16);
        for (int i = 0; i < S; ++i) {
            const int32_t * anc_i = d_batch_meta + off_anc + i;
            int32_t * ot_i = out_tok_batch + i * 32;
            float   * op_i = reinterpret_cast<float *>(out_tok_batch + i * 32 + 16);
            const size_t q_slot_off = (size_t) i * (size_t) kMaxRows * 32;
            df2_select_fmt(hsel + (size_t) i * ndraft_eff * rank,
                           topval + (size_t) i * ndraft_eff * top_k,
                           toptok + (size_t) i * ndraft_eff * top_k,
                           blob + pc.off, blob + sc.off, rank, ndraft_eff, anc_i,
                           ot_i, op_i, cs, cb_fmt, pair_scratch, top_k,
                           d_batch_meta + off_temp + i,
                           reinterpret_cast<const uint32_t *>(d_batch_meta + off_seed + i),
                           d_batch_meta + off_wantq + i,
                           out_q_tok_batch + q_slot_off,
                           out_q_prob_batch + q_slot_off);
        }
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            std::fprintf(stderr, "dflash2 draft_batch: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        for (int i = 0; i < S; ++i) {
            const int cap_i = reqs[i].max_drafts > 0 ? std::min(reqs[i].max_drafts, ndraft_eff) : ndraft_eff;
            for (int j = 0; j < cap_i; ++j) {
                reqs[i].drafts[j] = ((volatile int32_t *) h_out_batch)[i * 32 + j];
                reqs[i].probs[j]  = ((volatile float *) h_out_batch)[i * 32 + 16 + j];
            }
            const bool want_q_i = (reqs[i].temp > 0.0f && reqs[i].q_tok != nullptr && reqs[i].q_prob != nullptr && reqs[i].q_stride >= top_k);
            if (want_q_i) {
                if (reqs[i].out_top_k) { *reqs[i].out_top_k = top_k; }
                const size_t q_slot_off = (size_t) i * (size_t) kMaxRows * 32;
                for (int j = 0; j < cap_i; ++j) {
                    for (int k = 0; k < top_k; ++k) {
                        reqs[i].q_tok [(size_t) j * reqs[i].q_stride + k] = ((volatile int32_t *) h_out_q_tok_batch )[q_slot_off + (size_t) j * top_k + k];
                        reqs[i].q_prob[(size_t) j * reqs[i].q_stride + k] = ((volatile float   *) h_out_q_prob_batch)[q_slot_off + (size_t) j * top_k + k];
                    }
                }
            } else if (reqs[i].out_top_k) {
                *reqs[i].out_top_k = 0;
            }
        }
        rounds++;
        return true;
    }
};

struct df2_device_guard {
    int prev = -1;
    explicit df2_device_guard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            prev = -1;
        }
        if (prev != dev) {
            cudaSetDevice(dev);
        }
    }
    ~df2_device_guard() {
        if (prev >= 0) {
            int cur = -1;
            if (cudaGetDevice(&cur) == cudaSuccess && cur != prev) {
                cudaSetDevice(prev);
            }
        }
    }
};

// ---- C API (ggml_backend_reg_get_proc_address: "ggml_backend_cuda_dflash2_*")

ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init(int device, const char * pack, const void * head_w, int64_t head_row_bytes,
                                                   const int32_t * vocab, int64_t n_vocab, const float * mask_embd, int causal, char * err, size_t err_len) {
    df2_device_guard dg(device);
    auto * d = new ggml_cuda_dflash2();
    d->causal = causal != 0;
    std::string e;
    if (!d->load(pack, device, e) || !d->bind(head_w, head_row_bytes, vocab, n_vocab, mask_embd, e)) {
        if (err && err_len) {
            std::snprintf(err, err_len, "%s", e.c_str());
        }
        delete d;
        return nullptr;
    }
    std::fprintf(stderr, "dflash2: GPU drafter (DF2P, dev %d): %lld-token head, %.0f MiB VRAM, %s weights, %s KV ring, taps",
                 device, (long long) n_vocab, (double) d->vram / 1048576.0, d->q4 ? "Q4_0" : "Q8_0",
                 d->f16_ring ? "FP16" : (d->bf16_ring ? "BF16" : "FP32"));
    for (int t : d->taps) {
        std::fprintf(stderr, " %d", t);
    }
    std::fprintf(stderr, ", mask %d%s\n", d->mask_token, d->causal ? ", causal" : "");
    return d;
}

ggml_cuda_dflash2 * ggml_backend_cuda_dflash2_init_tensors(const ggml_cuda_dflash2_cfg * cfg,
                                                           const ggml_cuda_dflash2_tensor_desc * tensors, int n_tensors,
                                                           const void * head_host_rows, int32_t head_fmt,
                                                           const int32_t * vocab, int64_t n_vocab,
                                                           const float * mask_embd, char * err, size_t err_len) {
    if (!cfg || !tensors || n_tensors <= 0 || !head_host_rows || !mask_embd) {
        if (err && err_len) { std::snprintf(err, err_len, "dflash2: null argument to init_tensors"); }
        return nullptr;
    }
    df2_device_guard dg(cfg->device);
    auto * d = new ggml_cuda_dflash2();
    std::string e;
    if (!d->load_tensors(*cfg, tensors, n_tensors, e) || !d->bind_host(head_host_rows, head_fmt, vocab, n_vocab, mask_embd, e)) {
        if (err && err_len) {
            std::snprintf(err, err_len, "%s", e.c_str());
        }
        delete d;
        return nullptr;
    }
    const char * cb_str = "BF16";
    const char * cb_name = d->is_dspine ? "dspine_codebook.weight" : "candidate_selector.predecessor_codebook";
    for (const auto & t : d->tensors) {
        if (t.name == cb_name) {
            cb_str = t.dtype == "q8_0" ? "Q8_0" : (t.dtype == "q4_0" ? "Q4_0" : "BF16");
            break;
        }
    }
    if (d->is_dspine) {
        std::fprintf(stderr, "dspine: native GGUF GPU drafter (dev %d): %lld-token %s head, %.0f MiB VRAM, %s block, %s cb, code %d, rank %d, win %d, %s KV ring, slots=%d, taps",
                     cfg->device, (long long) n_vocab, d->dhead_q4 ? "Q4_0" : "Q8_0", (double) d->vram / 1048576.0,
                     d->q4 ? "Q4_0" : "Q8_0", cb_str, d->code, d->rank, d->window,
                     d->f16_ring ? "FP16" : (d->bf16_ring ? "BF16" : "FP32"), d->n_slots);
    } else {
        std::fprintf(stderr, "dflash2: native GGUF GPU drafter (dev %d): %lld-token %s head, %.0f MiB VRAM, %s block, %s cb, %s KV ring, B=%d k_conv=%d top_k=%d win=%d/%d slots=%d(batch=%d) no_rope=0x%x, taps",
                     cfg->device, (long long) n_vocab, d->dhead_q4 ? "Q4_0" : "Q8_0", (double) d->vram / 1048576.0,
                     d->q4 ? "Q4_0" : "Q8_0", cb_str, d->f16_ring ? "FP16" : (d->bf16_ring ? "BF16" : "FP32"),
                     d->B, d->k_conv, d->top_k, d->window, d->window_full, d->n_slots, d->max_batch, d->no_rope_mask);
    }
    for (int t : d->taps) {
        std::fprintf(stderr, " %d", t);
    }
    std::fprintf(stderr, ", mask %d%s\n", d->mask_token, d->causal ? ", causal" : "");
    return d;
}

void ggml_backend_cuda_dflash2_bind_tok_embd(ggml_cuda_dflash2 * d, const void * dev_ptr, int64_t row_bytes, int32_t embd_fmt, float embd_scale) {
    if (!d) {
        return;
    }
    d->invalidate_graphs();
    d->tok_embd_dev   = dev_ptr;
    d->tok_row_bytes  = row_bytes;
    d->tok_embd_fmt   = dev_ptr ? embd_fmt : GGML_CUDA_DF2_EMBD_NONE;
    d->tok_embd_scale = embd_scale;
}

void ggml_backend_cuda_dflash2_free(ggml_cuda_dflash2 * d) {
    if (!d) {
        return;
    }
    df2_device_guard dg(d->device);
    delete d;
}

int ggml_backend_cuda_dflash2_taps(const ggml_cuda_dflash2 * d, int32_t * layers, int max) {
    const int n = std::min<int>((int) d->taps.size(), max);
    for (int i = 0; i < n; ++i) {
        layers[i] = d->taps[i];
    }
    return n;
}

int32_t ggml_backend_cuda_dflash2_mask_token(const ggml_cuda_dflash2 * d) {
    return d->mask_token;
}

void ggml_backend_cuda_dflash2_reset_slot(ggml_cuda_dflash2 * d, int slot) {
    if (!d || slot < 0 || slot >= d->n_slots) {
        return;
    }
    ++d->slot_epoch[(size_t) slot];
    if (slot == 0) {
        d->epoch = d->slot_epoch[0];
    }
}

void ggml_backend_cuda_dflash2_reset(ggml_cuda_dflash2 * d) {
    ggml_backend_cuda_dflash2_reset_slot(d, 0);
}

void ggml_backend_cuda_dflash2_truncate_slot(ggml_cuda_dflash2 * d, int slot, int64_t pos_from) {
    if (!d || slot < 0 || slot >= d->n_slots) {
        return;
    }
    if (pos_from <= 0) {
        ggml_backend_cuda_dflash2_reset_slot(d, slot);
        return;
    }
    df2_device_guard dg(d->device);
    const int32_t ep = d->slot_epoch[(size_t) slot];
    for (int l = 0; l < d->L; ++l) {
        df2_truncate_tags_kernel<<<(d->layer_ring[l] + 255) / 256, 256, 0, d->cs>>>(
            d->slot_tag(l, slot), d->layer_ring[l], ep, pos_from);
    }
    cudaStreamSynchronize(d->cs);
}

void ggml_backend_cuda_dflash2_truncate(ggml_cuda_dflash2 * d, int64_t pos_from) {
    ggml_backend_cuda_dflash2_truncate_slot(d, 0, pos_from);
}

void ggml_backend_cuda_dflash2_set_max_drafts(ggml_cuda_dflash2 * d, int n) {
    n = std::max(1, std::min(n, d->max_drafts));
    if (n == d->ndraft) {
        return;
    }
    d->invalidate_graphs();
    d->ndraft = n;
}

bool ggml_backend_cuda_dflash2_context_host_slot(ggml_cuda_dflash2 * d, int slot, const float * taps_host, int64_t n, int64_t pos0) {
    if (n <= 0) {
        return true;
    }
    if (!d || slot < 0 || slot >= d->n_slots) {
        return false;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }
    df2_device_guard dg(d->device);
    const size_t tap_n = d->taps.size() * (size_t) d->N;
    std::string err;
    static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
    const auto t0 = std::chrono::steady_clock::now();

    d->h_meta[ggml_cuda_dflash2::kMetaEpoch] = d->slot_epoch[(size_t) slot];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    df2_copy_i32_kernel<<<1, ggml_cuda_dflash2::kMetaSize, 0, d->cs>>>(d->m_meta, d->d_meta, ggml_cuda_dflash2::kMetaSize);

    for (int64_t r0 = 0; r0 < n; r0 += 64) {
        const int m = (int) std::min<int64_t>(64, n - r0);
        cudaMemcpyAsync(d->ctx_taps, taps_host + (size_t) r0 * tap_n, (size_t) m * tap_n * 4, cudaMemcpyHostToDevice, d->cs);
        if (!d->context_chunk_async(d->ctx_taps, m, pos0 + r0, err, slot)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }
    const double t_launch = tm ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : 0.0;
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        std::fprintf(stderr, "dflash2 context_host: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    if (tm) {
        const double t_all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "dflash2 timing: context_host %lld rows (slot %d): launched %.1f ms, done %.1f ms\n", (long long) n, slot, t_launch, t_all);
    }
    return true;
}

bool ggml_backend_cuda_dflash2_context_host(ggml_cuda_dflash2 * d, const float * taps_host, int64_t n, int64_t pos0) {
    return ggml_backend_cuda_dflash2_context_host_slot(d, 0, taps_host, n, pos0);
}

static bool df2_ptr_on_device(const void * ptr, int device) {
    if (!ptr) {
        return false;
    }
#if defined(GGML_USE_HIP)
    hipPointerAttribute_t attr = {};
    if (hipPointerGetAttributes(&attr, ptr) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return attr.type == hipMemoryTypeDevice && attr.device == device;
#else
    cudaPointerAttributes attr = {};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice && attr.device == device;
#endif
}

bool ggml_backend_cuda_dflash2_ptrs_local(const ggml_cuda_dflash2 * d, const float * const * layers, int n_layers) {
    if (!d || !layers || n_layers <= 0) {
        return false;
    }
    for (int t = 0; t < n_layers; ++t) {
        if (!df2_ptr_on_device(layers[t], d->device)) {
            return false;
        }
    }
    return true;
}

bool ggml_backend_cuda_dflash2_context_dev_slot(ggml_cuda_dflash2 * d, int slot, const float * const * layers, int n_layers, int64_t row0, int64_t n, int64_t pos0) {
    if (n <= 0) {
        return true;
    }
    if (!d || slot < 0 || slot >= d->n_slots) {
        return false;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }
    if (!layers || n_layers != (int) d->taps.size() || !ggml_backend_cuda_dflash2_ptrs_local(d, layers, n_layers)) {
        return false;
    }
    df2_device_guard dg(d->device);
    std::string err;
    static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int t = 0; t < n_layers; ++t) {
        d->h_tap_ptrs[t] = (uint64_t) (uintptr_t) layers[t];
    }
    d->h_meta[ggml_cuda_dflash2::kMetaEpoch] = d->slot_epoch[(size_t) slot];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    df2_copy_i32_kernel<<<1, ggml_cuda_dflash2::kMetaSize, 0, d->cs>>>(d->m_meta, d->d_meta, ggml_cuda_dflash2::kMetaSize);

    for (int64_t r0 = 0; r0 < n; r0 += 64) {
        const int m = (int) std::min<int64_t>(64, n - r0);
        const dim3 ggrid((unsigned) (((d->N >> 2) + 255) / 256), (unsigned) m, (unsigned) n_layers);
        df2_gather_taps_direct_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, n_layers, d->N, (int) (row0 + r0), m, d->ctx_taps);
        if (!d->context_chunk_async(d->ctx_taps, m, pos0 + r0, err, slot)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }
    const double t_launch = tm ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : 0.0;
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        std::fprintf(stderr, "dflash2 context_dev: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    if (tm) {
        const double t_all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "dflash2 timing: context_dev %lld rows (slot %d): launched %.1f ms, done %.1f ms\n", (long long) n, slot, t_launch, t_all);
    }
    return true;
}

bool ggml_backend_cuda_dflash2_context_dev(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, int64_t n, int64_t pos0) {
    return ggml_backend_cuda_dflash2_context_dev_slot(d, 0, layers, n_layers, row0, n, pos0);
}

bool ggml_backend_cuda_dflash2_context_dev_rows_slot(ggml_cuda_dflash2 * d, int slot, const float * const * layers, int n_layers, const int32_t * row_idxs, int n, int64_t pos0) {
    if (n <= 0) {
        return true;
    }
    if (!d || !row_idxs || n > ggml_cuda_dflash2::kMaxRows || slot < 0 || slot >= d->n_slots) {
        return false;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }
    if (!layers || n_layers != (int) d->taps.size() || !ggml_backend_cuda_dflash2_ptrs_local(d, layers, n_layers)) {
        return false;
    }
    df2_device_guard dg(d->device);
    std::string err;
    for (int t = 0; t < n_layers; ++t) {
        d->h_tap_ptrs[t] = (uint64_t) (uintptr_t) layers[t];
    }
    d->h_meta[ggml_cuda_dflash2::kMetaEpoch]   = d->slot_epoch[(size_t) slot];
    d->h_meta[ggml_cuda_dflash2::kMetaDevTaps] = 2;
    for (int i = 0; i < n; ++i) {
        d->h_meta[ggml_cuda_dflash2::kMetaCtxRows + i] = row_idxs[i];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    df2_copy_i32_kernel<<<1, ggml_cuda_dflash2::kMetaSize, 0, d->cs>>>(d->m_meta, d->d_meta, ggml_cuda_dflash2::kMetaSize);
    const dim3 ggrid((unsigned) (((d->N >> 2) + 255) / 256), (unsigned) n, (unsigned) n_layers);
    df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, d->d_meta, n_layers, d->N, n, d->ctx_taps);
    if (!d->context_chunk_async(d->ctx_taps, n, pos0, err, slot)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return false;
    }
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        std::fprintf(stderr, "dflash2 context_dev_rows: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    return true;
}

bool ggml_backend_cuda_dflash2_read_dev_taps(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, int n_rows, float * out_host) {
    if (!d || !layers || !out_host || n_layers != (int) d->taps.size() || n_rows <= 0 || n_rows > 64 ||
            !ggml_backend_cuda_dflash2_ptrs_local(d, layers, n_layers)) {
        return false;
    }
    df2_device_guard dg(d->device);
    for (int t = 0; t < n_layers; ++t) {
        d->h_tap_ptrs[t] = (uint64_t) (uintptr_t) layers[t];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const dim3 ggrid((unsigned) (((d->N >> 2) + 255) / 256), (unsigned) n_rows, (unsigned) n_layers);
    df2_gather_taps_direct_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, n_layers, d->N, (int) row0, n_rows, d->ctx_taps);
    const size_t bytes = (size_t) n_rows * (size_t) n_layers * (size_t) d->N * sizeof(float);
    cudaMemcpyAsync(out_host, d->ctx_taps, bytes, cudaMemcpyDeviceToHost, d->cs);
    return cudaStreamSynchronize(d->cs) == cudaSuccess;
}

static bool df2_draft_single_slot(ggml_cuda_dflash2 * d, int slot, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                  int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs, int max_out,
                                  float temp = 0.0f, uint32_t seed = 0, int32_t q_stride = 0,
                                  int32_t * q_tok = nullptr, float * q_prob = nullptr, int32_t * out_top_k = nullptr,
                                  const int32_t * dev_row_idxs = nullptr, bool want_tree = false,
                                  int32_t * tree_tok = nullptr, float * tree_pair = nullptr,
                                  int32_t * out_tree_rows = nullptr, int32_t * out_tree_k = nullptr) {
    if (!d || !d->bound || slot < 0 || slot >= d->n_slots || n_new < 0 || n_new > d->B) {
        return false;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }
    df2_device_guard dg(d->device);
    const int N = d->N;
    const size_t tap_n = d->taps.size() * (size_t) N;
    const bool use_dev_taps = (n_new > 0 && layers != nullptr);
    if (use_dev_taps) {
        if (n_layers != (int) d->taps.size() || !ggml_backend_cuda_dflash2_ptrs_local(d, layers, n_layers)) {
            return false;
        }
        for (int t = 0; t < n_layers; ++t) {
            d->h_tap_ptrs[t] = (uint64_t) (uintptr_t) layers[t];
        }
    } else if (n_new > 0) {
        if (!taps_host) {
            return false;
        }
        cudaMemcpyAsync(d->landing, taps_host, (size_t) n_new * tap_n * 4, cudaMemcpyHostToDevice, d->cs);
    }

    const bool use_dev_embd = (d->tok_embd_dev != nullptr && d->tok_embd_fmt != GGML_CUDA_DF2_EMBD_NONE);
    if (!use_dev_embd && !anchor_embd) {
        return false;
    }

    const int64_t s = pos0 + n_new;
    for (int i = 0; i < ggml_cuda_dflash2::kMaxRows; ++i) {
        d->h_meta[ggml_cuda_dflash2::kMetaCtxPos + i] = (int32_t) (n_new > 0 ? (pos0 + std::min(i, n_new - 1)) : 0);
        d->h_meta[ggml_cuda_dflash2::kMetaBlkPos + i] = (int32_t) (s + i);
    }
    d->h_meta[ggml_cuda_dflash2::kMetaAnchor]  = anchor;
    d->h_meta[ggml_cuda_dflash2::kMetaAncPos]  = (int32_t) s;
    d->h_meta[ggml_cuda_dflash2::kMetaEpoch]   = d->slot_epoch[(size_t) slot];
    d->h_meta[ggml_cuda_dflash2::kMetaRow0]    = (int32_t) row0;
    const bool use_indirect_rows = use_dev_taps && dev_row_idxs != nullptr;
    d->h_meta[ggml_cuda_dflash2::kMetaDevTaps] = use_indirect_rows ? 2 : (use_dev_taps ? 1 : 0);
    if (use_indirect_rows) {
        for (int i = 0; i < n_new && i < ggml_cuda_dflash2::kMaxRows; ++i) {
            d->h_meta[ggml_cuda_dflash2::kMetaCtxRows + i] = dev_row_idxs[i];
        }
    }
    d->h_meta[ggml_cuda_dflash2::kMetaDevEmbd] = use_dev_embd ? 1 : 0;
    const bool want_q = (!d->is_dspine && temp > 0.0f && q_tok != nullptr && q_prob != nullptr && q_stride >= d->top_k);
    const bool do_tree = (!d->is_dspine && want_tree && tree_tok != nullptr && tree_pair != nullptr && d->ndraft >= 1);
    int32_t tbits = 0;
    if (want_q) {
        std::memcpy(&tbits, &temp, sizeof(int32_t));
    }
    d->h_meta[ggml_cuda_dflash2::kMetaTempBits] = tbits;
    d->h_meta[ggml_cuda_dflash2::kMetaSeed]     = (int32_t) seed;
    d->h_meta[ggml_cuda_dflash2::kMetaWantQ]    = want_q ? 1 : 0;
    d->h_meta[ggml_cuda_dflash2::kMetaWantTree] = do_tree ? 1 : 0;
    if (!use_dev_embd) {
        std::memcpy(d->h_embd, anchor_embd, (size_t) N * 4);
    }

    std::string err;
    static const bool dbg_env  = getenv("LLAMA_DFLASH_NAT_DBG") && atoi(getenv("LLAMA_DFLASH_NAT_DBG")) != 0;
    static const bool prof_env = getenv("LLAMA_DFLASH_PROF") && atoi(getenv("LLAMA_DFLASH_PROF")) != 0;
    const bool do_prof = prof_env && !dbg_env && (d->rounds == 50 || d->rounds == 250 || d->rounds == 500);
    cudaGraphExec_t & graph_exec = (d->n_slots > 1) ? d->slot_exec[(size_t) slot][(size_t) n_new] : d->exec[n_new];
    if (!dbg_env && !do_prof && !graph_exec) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!d->capture(n_new, err, slot)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }

    for (int i = 0; i < d->max_drafts; ++i) {
        ((volatile int32_t *) d->h_out)[i] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    static const bool tm_round = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
    const auto t_rd0 = tm_round ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (do_prof) {
        d->profile_round(n_new, slot);
    } else if (dbg_env) {
        if (!d->dbg) {
            cudaMalloc((void **) &d->dbg, (size_t) (d->L + 2) * (size_t) d->B * N * 4);
        }
        d->dbg_on = true;
        df2_copy_i32_kernel<<<1, ggml_cuda_dflash2::kMetaSize, 0, d->cs>>>(d->m_meta, d->d_meta, ggml_cuda_dflash2::kMetaSize);
        if (n_new > 0) {
            const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) n_new, (unsigned) d->taps.size());
            df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, d->d_meta, (int) d->taps.size(), N, n_new, d->landing);
            df2_rope_table_inv(d->d_meta, ggml_cuda_dflash2::kMaxRows + d->B, d->rope_inv, d->rt_ctx, d->cs);
            d->record_context(d->landing, n_new, slot);
        } else {
            df2_rope_table_inv(d->d_meta + ggml_cuda_dflash2::kMetaBlkPos, d->B, d->rope_inv, d->rt_blk, d->cs);
        }
        if (d->is_dspine) {
            d->record_block_dspine(slot);
        } else {
            d->record_block(slot);
        }
        d->dbg_on = false;
        if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
            return false;
        }
    } else {
        // DIAGNOSTIC LLAMA_DFLASH_ROUND_TIMING=1: the round's graph on the GPU (events around its launch), mean every 200 rounds
        static const bool rt = getenv("LLAMA_DFLASH_ROUND_TIMING") && atoi(getenv("LLAMA_DFLASH_ROUND_TIMING")) != 0;
        static cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (rt && !ev0) {
            cudaEventCreateWithFlags(&ev0, 0);
            cudaEventCreateWithFlags(&ev1, 0);
        }
        if (rt) {
            cudaEventRecord(ev0, d->cs);
        }
        if (cudaGraphLaunch(graph_exec, d->cs) != cudaSuccess) {
            std::fprintf(stderr, "dflash2 draft: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (rt) {
            cudaEventRecord(ev1, d->cs);
        }
        if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
            std::fprintf(stderr, "dflash2 draft: %s\n", cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (rt) {
            static double sum = 0.0;
            static int64_t cnt = 0;
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            sum += ms;
            if (++cnt % 200 == 0) {
                std::fprintf(stderr, "dflash2 round timing: %lld rounds, %.4f ms a round on the GPU (fuse %d)\n", (long long) cnt, sum / cnt, d->fmask);
            }
        }
    }
    // DIAGNOSTIC LLAMA_DFLASH_FUSE_CHECK=1: the round again without its graph, unfused then fused
    static const bool fchk = getenv("LLAMA_DFLASH_FUSE_CHECK") && atoi(getenv("LLAMA_DFLASH_FUSE_CHECK")) != 0;
    if (fchk && d->fmask != 0) {
        const size_t nf = (size_t) d->B * N, nt = (size_t) d->ndraft * 16;
        std::vector<float> fn[2], tv[2];
        std::vector<int32_t> tt[2];
        const int keep = d->fmask;
        for (int pass = 0; pass < 2; ++pass) {
            d->fmask = pass == 0 ? 0 : keep;
            df2_copy_i32_kernel<<<1, ggml_cuda_dflash2::kMetaSize, 0, d->cs>>>(d->m_meta, d->d_meta, ggml_cuda_dflash2::kMetaSize);
            df2_rope_table_inv(d->d_meta, 16, d->rope_inv, d->rt_ctx, d->cs);
            d->record_context(d->landing, n_new, slot);
            if (d->is_dspine) {
                d->record_block_dspine(slot);
            } else {
                d->record_block(slot);
            }
            fn[pass].resize(nf); tv[pass].resize(nt); tt[pass].resize(nt);
            cudaMemcpyAsync(fn[pass].data(), d->fn, nf * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaMemcpyAsync(tv[pass].data(), d->topval, nt * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaMemcpyAsync(tt[pass].data(), d->toptok, nt * 4, cudaMemcpyDeviceToHost, d->cs);
            cudaStreamSynchronize(d->cs);
        }
        d->fmask = keep;
        static int64_t n_chk = 0, n_fn_diff = 0, n_top_diff = 0;
        double maxrel = 0.0;
        size_t nd = 0;
        for (size_t i = 0; i < nf; ++i) {
            if (memcmp(&fn[0][i], &fn[1][i], 4) != 0) {
                nd++;
                maxrel = std::max(maxrel, (double) fabsf(fn[0][i] - fn[1][i]) / std::max(1e-6, (double) fabsf(fn[0][i])));
            }
        }
        n_chk++;
        n_fn_diff += nd != 0;
        n_top_diff += memcmp(tt[0].data(), tt[1].data(), nt * 4) != 0 || memcmp(tv[0].data(), tv[1].data(), nt * 4) != 0;
        if (nd != 0 || n_chk % 50 == 0) {
            std::fprintf(stderr, "dflash2 fuse check: round %lld, %zu of %zu final-norm values differ (max rel %.3g); rounds with a "
                         "difference: final norm %lld, top-16 %lld of %lld\n", (long long) n_chk, nd, nf, maxrel, (long long) n_fn_diff,
                         (long long) n_top_diff, (long long) n_chk);
        }
    }
    if (tm_round) {
        static double sum_ms = 0.0;
        static int64_t n_tm = 0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rd0).count();
        sum_ms += ms;
        n_tm++;
        if (n_tm % 50 == 0 || n_tm <= 5) {
            std::fprintf(stderr, "dflash2 timing: draft round %lld (slot=%d, n_new=%d, ndraft=%d): %.2f ms (avg %.2f ms)\n",
                         (long long) n_tm, slot, n_new, d->ndraft, ms, sum_ms / (double) n_tm);
        }
    }
    const int n_out = max_out > 0 ? std::min(max_out, d->max_drafts) : d->max_drafts;
    for (int i = 0; i < n_out; ++i) {
        const bool made = i < d->ndraft;
        drafts[i] = made ? ((volatile int32_t *) d->h_out)[i] : 0;
        probs[i]  = made ? ((volatile float *) d->h_out)[16 + i] : 0.0f;
    }
    if (want_q) {
        if (out_top_k) { *out_top_k = d->top_k; }
        for (int i = 0; i < n_out; ++i) {
            const bool made = i < d->ndraft;
            for (int k = 0; k < d->top_k; ++k) {
                q_tok [(size_t) i * q_stride + k] = made ? ((volatile int32_t *) d->h_out_q_tok )[(size_t) i * d->top_k + k] : 0;
                q_prob[(size_t) i * q_stride + k] = made ? ((volatile float   *) d->h_out_q_prob)[(size_t) i * d->top_k + k] : 0.0f;
            }
        }
    } else if (out_top_k) {
        *out_top_k = 0;
    }
    if (do_tree) {
        const int n_tok  = d->ndraft * d->top_k;
        const int n_pair = (1 + (d->ndraft - 1) * d->top_k) * d->top_k;
        if (out_tree_rows) { *out_tree_rows = d->ndraft; }
        if (out_tree_k)    { *out_tree_k    = d->top_k; }
        std::memcpy(tree_tok,  d->h_tree_tok,  (size_t) n_tok  * sizeof(int32_t));
        std::memcpy(tree_pair, d->h_tree_pair, (size_t) n_pair * sizeof(float));
    } else {
        if (out_tree_rows) { *out_tree_rows = 0; }
        if (out_tree_k)    { *out_tree_k    = 0; }
    }
    d->rounds++;
    return true;
}

bool ggml_backend_cuda_dflash2_draft(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                     int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs) {
    return df2_draft_single_slot(d, 0, layers, n_layers, row0, taps_host, n_new, pos0, anchor, anchor_embd, drafts, probs, 0);
}

bool ggml_backend_cuda_dflash2_draft_batch(ggml_cuda_dflash2 * d, const ggml_cuda_dflash2_draft_req * reqs, int n_reqs,
                                           const float * const * dev_layers, int n_layers) {
    if (!d || !d->bound || !reqs || n_reqs <= 0) {
        return false;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }
    for (int i = 0; i < n_reqs; ++i) {
        if (reqs[i].slot < 0 || reqs[i].slot >= d->n_slots || reqs[i].n_new < 0 || reqs[i].n_new > d->B ||
            !reqs[i].drafts || !reqs[i].probs) {
            return false;
        }
    }
    // Single active slot -> use the captured HIP graph for that slot (zero launch overhead, zero regression!)
    if (n_reqs == 1 || d->max_batch <= 1 || d->is_dspine) {
        for (int i = 0; i < n_reqs; ++i) {
            const auto & r = reqs[i];
            if (!df2_draft_single_slot(d, r.slot, r.use_dev_taps ? dev_layers : nullptr, r.use_dev_taps ? n_layers : 0,
                                       r.row0, r.taps_host, r.n_new, r.pos0, r.anchor, r.anchor_embd, r.drafts, r.probs, r.max_drafts,
                                       r.temp, r.seed, r.q_stride, r.q_tok, r.q_prob, r.out_top_k,
                                       r.dev_row_idxs, r.want_tree != 0, r.tree_tok, r.tree_pair, r.out_tree_rows, r.out_tree_k)) {
                return false;
            }
        }
        return true;
    }
    df2_device_guard dg(d->device);
    bool any_dev_taps = false;
    for (int i = 0; i < n_reqs; ++i) {
        if (reqs[i].n_new > 0 && reqs[i].use_dev_taps) {
            any_dev_taps = true;
            break;
        }
    }
    if (any_dev_taps && (!dev_layers || n_layers != (int) d->taps.size() ||
                         !ggml_backend_cuda_dflash2_ptrs_local(d, dev_layers, n_layers))) {
        return false;
    }
    for (int i0 = 0; i0 < n_reqs; i0 += d->max_batch) {
        const int S = std::min(d->max_batch, n_reqs - i0);
        if (S == 1) {
            const auto & r = reqs[i0];
            if (!df2_draft_single_slot(d, r.slot, r.use_dev_taps ? dev_layers : nullptr, r.use_dev_taps ? n_layers : 0,
                                       r.row0, r.taps_host, r.n_new, r.pos0, r.anchor, r.anchor_embd, r.drafts, r.probs, r.max_drafts,
                                       r.temp, r.seed, r.q_stride, r.q_tok, r.q_prob, r.out_top_k,
                                       r.dev_row_idxs, r.want_tree != 0, r.tree_tok, r.tree_pair, r.out_tree_rows, r.out_tree_k)) {
                return false;
            }
        } else {
            if (!d->draft_batch_micro(reqs + i0, S, dev_layers, n_layers)) {
                return false;
            }
        }
    }
    return true;
}

// Compact KV-ring state serialization for --cache-ram and context checkpoints (supports per-layer SWA/full windows)
size_t ggml_backend_cuda_dflash2_state_size(const ggml_cuda_dflash2 * d, int64_t ring_hi) {
    if (!d) {
        return 0;
    }
    if (d->evicted) {
        // Mid-prompt while evicted: ring holds no tail positions yet; serialize an empty header without waking VRAM.
        return sizeof(Df2RingStateHdr);
    }
    const size_t elem_b = (d->f16_ring || d->bf16_ring) ? 2u : 4u;
    const size_t row_kv = (size_t) d->NKV * (size_t) d->HD * elem_b * 2u;
    size_t total = sizeof(Df2RingStateHdr);
    for (int l = 0; l < d->L; ++l) {
        const int64_t lo = std::max<int64_t>(0, ring_hi - d->layer_window[l]);
        const size_t n_span = (size_t) std::max<int64_t>(0, ring_hi - lo);
        total += n_span + n_span * row_kv;
    }
    return total;
}

size_t ggml_backend_cuda_dflash2_get_state_slot(ggml_cuda_dflash2 * d, int slot, int64_t ring_hi, void * dst, size_t dst_cap) {
    const size_t need = ggml_backend_cuda_dflash2_state_size(d, ring_hi);
    if (!d || slot < 0 || slot >= d->n_slots || !dst || dst_cap < need) {
        return 0;
    }
    const int32_t elem_b = (d->f16_ring || d->bf16_ring) ? 2 : 4;
    const int32_t rfmt   = d->f16_ring ? 1 : (d->bf16_ring ? 2 : 0);
    if (d->evicted) {
        Df2RingStateHdr hdr = {};
        hdr.magic      = kDf2RingStateMagic;
        hdr.version    = kDf2RingStateVersion;
        hdr.L          = d->L;
        hdr.NKV        = d->NKV;
        hdr.HD         = d->HD;
        hdr.elem_bytes = elem_b;
        hdr.ring_fmt   = rfmt;
        hdr.ring_hi    = 0;
        std::memcpy(dst, &hdr, sizeof(hdr));
        return sizeof(hdr);
    }
    df2_device_guard dg(d->device);
    cudaStreamSynchronize(d->cs);

    Df2RingStateHdr hdr = {};
    hdr.magic      = kDf2RingStateMagic;
    hdr.version    = kDf2RingStateVersion;
    hdr.L          = d->L;
    hdr.NKV        = d->NKV;
    hdr.HD         = d->HD;
    hdr.elem_bytes = elem_b;
    hdr.ring_fmt   = rfmt;
    hdr.ring_hi    = ring_hi;
    for (int l = 0; l < d->L; ++l) {
        const int64_t lo = std::max<int64_t>(0, ring_hi - d->layer_window[l]);
        hdr.layer_pos_lo[l] = lo;
        hdr.layer_span[l]   = (int32_t) std::max<int64_t>(0, ring_hi - lo);
    }

    uint8_t * p = static_cast<uint8_t *>(dst);
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    const int64_t ep = (int64_t) d->slot_epoch[(size_t) slot] << 32;
    const size_t row_b = (size_t) d->HD * (size_t) elem_b;
    std::vector<int64_t> tags;

    for (int l = 0; l < d->L; ++l) {
        const int32_t n_span = hdr.layer_span[l];
        if (n_span == 0) {
            continue;
        }
        const int rl = d->layer_ring[l];
        tags.resize((size_t) rl);
        if (cudaMemcpy(tags.data(), d->slot_tag(l, slot), (size_t) rl * sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return 0;
        }
        const int64_t lo = hdr.layer_pos_lo[l];
        for (int32_t i = 0; i < n_span; ++i) {
            const int64_t pos = lo + i;
            p[i] = (tags[(size_t) (pos % rl)] == (ep | pos)) ? 1u : 0u;
        }
        p += (size_t) n_span;

        const int slot0 = (int) (lo % rl);
        const int n1    = std::min<int>(n_span, rl - slot0);
        const int n2    = n_span - n1;
        const uint8_t * kr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<const uint8_t *>(d->slot_kring16(l, slot))
                                                           : reinterpret_cast<const uint8_t *>(d->slot_kring(l, slot));
        const uint8_t * vr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<const uint8_t *>(d->slot_vring16(l, slot))
                                                           : reinterpret_cast<const uint8_t *>(d->slot_vring(l, slot));
        for (int h = 0; h < d->NKV; ++h) {
            const size_t h_off = (size_t) h * (size_t) rl * row_b;
            cudaMemcpy(p, kr + h_off + (size_t) slot0 * row_b, (size_t) n1 * row_b, cudaMemcpyDeviceToHost);
            p += (size_t) n1 * row_b;
            if (n2 > 0) {
                cudaMemcpy(p, kr + h_off, (size_t) n2 * row_b, cudaMemcpyDeviceToHost);
                p += (size_t) n2 * row_b;
            }
            cudaMemcpy(p, vr + h_off + (size_t) slot0 * row_b, (size_t) n1 * row_b, cudaMemcpyDeviceToHost);
            p += (size_t) n1 * row_b;
            if (n2 > 0) {
                cudaMemcpy(p, vr + h_off, (size_t) n2 * row_b, cudaMemcpyDeviceToHost);
                p += (size_t) n2 * row_b;
            }
        }
    }
    return need;
}

size_t ggml_backend_cuda_dflash2_get_state(ggml_cuda_dflash2 * d, int64_t ring_hi, void * dst, size_t dst_cap) {
    return ggml_backend_cuda_dflash2_get_state_slot(d, 0, ring_hi, dst, dst_cap);
}

bool ggml_backend_cuda_dflash2_set_state_slot(ggml_cuda_dflash2 * d, int slot, const void * src, size_t src_len, int64_t * out_ring_hi) {
    if (!d || slot < 0 || slot >= d->n_slots || !src || src_len < sizeof(Df2RingStateHdr)) {
        return false;
    }
    Df2RingStateHdr hdr;
    std::memcpy(&hdr, src, sizeof(hdr));
    const int32_t cur_elem_b = (d->f16_ring || d->bf16_ring) ? 2 : 4;
    const int32_t cur_rfmt   = d->f16_ring ? 1 : (d->bf16_ring ? 2 : 0);
    if (hdr.magic != kDf2RingStateMagic || hdr.version != kDf2RingStateVersion ||
            hdr.L != d->L || hdr.NKV != d->NKV || hdr.HD != d->HD ||
            hdr.elem_bytes != cur_elem_b || hdr.ring_fmt != cur_rfmt) {
        return false;
    }
    const size_t row_b  = (size_t) d->HD * (size_t) cur_elem_b;
    const size_t row_kv = (size_t) d->NKV * row_b * 2u;
    size_t expect = sizeof(hdr);
    bool all_empty = true;
    for (int l = 0; l < d->L; ++l) {
        if (hdr.layer_span[l] < 0 || hdr.layer_span[l] > d->layer_window[l] || hdr.layer_pos_lo[l] < 0) {
            return false;
        }
        if (hdr.layer_span[l] > 0) {
            all_empty = false;
        }
        expect += (size_t) hdr.layer_span[l] + (size_t) hdr.layer_span[l] * row_kv;
    }
    if (src_len != expect) {
        return false;
    }
    if (d->evicted && all_empty) {
        ggml_backend_cuda_dflash2_reset_slot(d, slot);
        if (out_ring_hi) {
            *out_ring_hi = 0;
        }
        return true;
    }
    if (d->evicted && !ggml_backend_cuda_dflash2_restore_vram(d)) {
        return false;
    }

    df2_device_guard dg(d->device);
    cudaStreamSynchronize(d->cs);
    ggml_backend_cuda_dflash2_reset_slot(d, slot);

    const uint8_t * p = static_cast<const uint8_t *>(src) + sizeof(hdr);
    const int64_t ep = (int64_t) d->slot_epoch[(size_t) slot] << 32;
    std::vector<int64_t> tags;

    for (int l = 0; l < d->L; ++l) {
        const int rl = d->layer_ring[l];
        tags.assign((size_t) rl, -1ll);
        const int32_t n_span = hdr.layer_span[l];
        if (n_span > 0) {
            const int64_t lo = hdr.layer_pos_lo[l];
            for (int32_t i = 0; i < n_span; ++i) {
                if (p[i] != 0u) {
                    const int64_t pos = lo + i;
                    tags[(size_t) (pos % rl)] = ep | pos;
                }
            }
            p += (size_t) n_span;

            const int slot0 = (int) (lo % rl);
            const int n1    = std::min<int>(n_span, rl - slot0);
            const int n2    = n_span - n1;
            uint8_t * kr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<uint8_t *>(d->slot_kring16(l, slot))
                                                         : reinterpret_cast<uint8_t *>(d->slot_kring(l, slot));
            uint8_t * vr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<uint8_t *>(d->slot_vring16(l, slot))
                                                         : reinterpret_cast<uint8_t *>(d->slot_vring(l, slot));
            for (int h = 0; h < d->NKV; ++h) {
                const size_t h_off = (size_t) h * (size_t) rl * row_b;
                cudaMemcpyAsync(kr + h_off + (size_t) slot0 * row_b, p, (size_t) n1 * row_b, cudaMemcpyHostToDevice, d->cs);
                p += (size_t) n1 * row_b;
                if (n2 > 0) {
                    cudaMemcpyAsync(kr + h_off, p, (size_t) n2 * row_b, cudaMemcpyHostToDevice, d->cs);
                    p += (size_t) n2 * row_b;
                }
                cudaMemcpyAsync(vr + h_off + (size_t) slot0 * row_b, p, (size_t) n1 * row_b, cudaMemcpyHostToDevice, d->cs);
                p += (size_t) n1 * row_b;
                if (n2 > 0) {
                    cudaMemcpyAsync(vr + h_off, p, (size_t) n2 * row_b, cudaMemcpyHostToDevice, d->cs);
                    p += (size_t) n2 * row_b;
                }
            }
        }
        cudaMemcpyAsync(d->slot_tag(l, slot), tags.data(), (size_t) rl * sizeof(int64_t), cudaMemcpyHostToDevice, d->cs);
    }
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        return false;
    }
    if (out_ring_hi) {
        *out_ring_hi = hdr.ring_hi;
    }
    return true;
}

bool ggml_backend_cuda_dflash2_set_state(ggml_cuda_dflash2 * d, const void * src, size_t src_len, int64_t * out_ring_hi) {
    return ggml_backend_cuda_dflash2_set_state_slot(d, 0, src, src_len, out_ring_hi);
}

int ggml_backend_cuda_dflash2_debug_top(ggml_cuda_dflash2 * d, int32_t * tok, float * val) {
    cudaSetDevice(d->device);
    cudaStreamSynchronize(d->cs);
    cudaMemcpy(tok, d->toptok, (size_t) d->ndraft * (size_t) d->top_k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(val, d->topval, (size_t) d->ndraft * (size_t) d->top_k * 4, cudaMemcpyDeviceToHost);
    return d->ndraft;
}

bool ggml_backend_cuda_dflash2_debug_rows(ggml_cuda_dflash2 * d, int stage, float * out) {
    if (!d->dbg || stage < 0 || stage > d->L + 1) {
        return false;
    }
    cudaSetDevice(d->device);
    cudaMemcpy(out, d->dbg + (size_t) stage * (size_t) d->B * d->N, (size_t) d->B * d->N * 4, cudaMemcpyDeviceToHost);
    return true;
}

static void df2_assign_evict_slab_ptrs(ggml_cuda_dflash2 * d, uint8_t * base) {
    d->blob  = base;
    d->dhead = base + d->evict_off_dhead;
    size_t off = d->evict_off_rings;
    const size_t elem_b = (d->f16_ring || d->bf16_ring) ? 2u : 4u;
    for (int l = 0; l < d->L; ++l) {
        const size_t one = df2_align256((size_t) d->layer_ring[l] * (size_t) d->n_slots * (size_t) d->NKV * (size_t) d->HD * elem_b);
        if (d->f16_ring || d->bf16_ring) {
            d->kring16[l] = reinterpret_cast<uint16_t *>(base + off); off += one;
            d->vring16[l] = reinterpret_cast<uint16_t *>(base + off); off += one;
            d->kring[l] = nullptr;
            d->vring[l] = nullptr;
        } else {
            d->kring[l] = reinterpret_cast<float *>(base + off); off += one;
            d->vring[l] = reinterpret_cast<float *>(base + off); off += one;
            d->kring16[l] = nullptr;
            d->vring16[l] = nullptr;
        }
    }
}

bool ggml_backend_cuda_dflash2_prepare_evict(ggml_cuda_dflash2 * d) {
    if (!d || !d->bound || !d->blob || !d->dhead || d->blob_bytes == 0 || d->dhead_bytes == 0) {
        return false;
    }
    if (d->evict_mode) {
        return true;
    }
    df2_device_guard dg(d->device);
    if (d->cs) {
        cudaStreamSynchronize(d->cs);
    }
    const size_t off_dhead = df2_align256(d->blob_bytes);
    const size_t off_rings = off_dhead + df2_align256(d->dhead_bytes);
    const size_t elem_b = (d->f16_ring || d->bf16_ring) ? 2u : 4u;
    size_t rings_total = 0;
    for (int l = 0; l < d->L; ++l) {
        const size_t one = df2_align256((size_t) d->layer_ring[l] * (size_t) d->n_slots * (size_t) d->NKV * (size_t) d->HD * elem_b);
        rings_total += 2u * one;
    }
    const size_t shadow_bytes = off_rings;
    const size_t slab_bytes   = off_rings + rings_total;

    uint8_t * shadow = nullptr;
    bool pinned = false;
    if (cudaHostAlloc((void **) &shadow, shadow_bytes, cudaHostAllocPortable) == cudaSuccess) {
        pinned = true;
    } else {
        (void) cudaGetLastError();
        shadow = (uint8_t *) std::malloc(shadow_bytes);
        if (!shadow) {
            return false;
        }
    }
    if (cudaMemcpy(shadow, d->blob, d->blob_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(shadow + off_dhead, d->dhead, d->dhead_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        if (pinned) { cudaFreeHost(shadow); } else { std::free(shadow); }
        return false;
    }

    // Release initial cudaMalloc allocations BEFORE moe-cache sizes its slab so moe-cache gets the full VRAM.
    d->invalidate_graphs();
    cudaFree(d->blob);  d->blob  = nullptr;
    cudaFree(d->dhead); d->dhead = nullptr;
    for (int l = 0; l < d->L; ++l) {
        if (d->kring[l])   { cudaFree(d->kring[l]);   d->kring[l]   = nullptr; }
        if (d->vring[l])   { cudaFree(d->vring[l]);   d->vring[l]   = nullptr; }
        if (d->kring16[l]) { cudaFree(d->kring16[l]); d->kring16[l] = nullptr; }
        if (d->vring16[l]) { cudaFree(d->vring16[l]); d->vring16[l] = nullptr; }
    }
    d->host_shadow         = shadow;
    d->host_shadow_bytes   = shadow_bytes;
    d->host_shadow_pinned  = pinned;
    d->evict_off_dhead     = off_dhead;
    d->evict_off_rings     = off_rings;
    d->evict_slab_bytes    = slab_bytes;
    d->evict_mode          = true;
    d->evicted             = true;
    d->evict_slab          = nullptr;
    d->evict_slab_borrowed = false;
    std::fprintf(stderr, "dflash2: shadowed %.1f MiB tiled weights in %s host RAM (%.1f MiB VRAM released to moe-cache)\n",
            shadow_bytes / 1048576.0, pinned ? "pinned" : "pageable", slab_bytes / 1048576.0);
    return true;
}

bool ggml_backend_cuda_dflash2_bind_moe_cache(ggml_cuda_dflash2 * d, void * moe_session) {
    if (!d) {
        return false;
    }
    d->moe_session = moe_session;
    if (d->evict_mode && d->evicted) {
        return ggml_backend_cuda_dflash2_restore_vram(d);
    }
    return true;
}

bool ggml_backend_cuda_dflash2_evict_vram(ggml_cuda_dflash2 * d) {
    if (!d || !d->evict_mode || d->evicted || !d->evict_slab) {
        return false;
    }
    if (!d->evict_slab_borrowed || !d->moe_session || !ggml_moe_cache.give_back_transient) {
        return false;
    }
    df2_device_guard dg(d->device);
    if (d->cs) {
        cudaStreamSynchronize(d->cs);
    }
    ggml_moe_cache.give_back_transient(d->moe_session, d->device, d->evict_slab);
    d->evict_slab          = nullptr;
    d->evict_slab_borrowed = false;
    d->blob                = nullptr;
    d->dhead               = nullptr;
    for (int l = 0; l < d->L; ++l) {
        d->kring[l]   = nullptr; d->vring[l]   = nullptr;
        d->kring16[l] = nullptr; d->vring16[l] = nullptr;
    }
    d->evicted = true;
    return true;
}

bool ggml_backend_cuda_dflash2_restore_vram(ggml_cuda_dflash2 * d) {
    if (!d || !d->evict_mode) {
        return true;
    }
    if (!d->evicted && d->evict_slab) {
        return true;
    }
    if (!d->host_shadow || d->evict_slab_bytes == 0) {
        return false;
    }
    df2_device_guard dg(d->device);
    const auto t0 = std::chrono::steady_clock::now();
    void * ptr = nullptr;
    bool borrowed = false;
    if (d->moe_session && ggml_moe_cache.borrow_transient) {
        ptr = ggml_moe_cache.borrow_transient(d->moe_session, d->device, d->evict_slab_bytes);
        if (ptr) {
            borrowed = true;
        }
    }
    if (!ptr) {
        if (cudaMalloc(&ptr, d->evict_slab_bytes) != cudaSuccess) {
            std::fprintf(stderr, "dflash2: failed to restore %.1f MiB VRAM slab\n", d->evict_slab_bytes / 1048576.0);
            return false;
        }
    }
    d->evict_slab          = static_cast<uint8_t *>(ptr);
    d->evict_slab_borrowed = borrowed;
    df2_assign_evict_slab_ptrs(d, d->evict_slab);
    if (d->evict_slab != d->last_evict_slab) {
        d->invalidate_graphs();
        d->last_evict_slab = d->evict_slab;
    }
    if (cudaMemcpyAsync(d->evict_slab, d->host_shadow, d->host_shadow_bytes, cudaMemcpyHostToDevice, d->cs) != cudaSuccess) {
        return false;
    }
    for (int s = 0; s < d->n_slots; ++s) {
        ++d->slot_epoch[(size_t) s];
    }
    d->epoch = d->slot_epoch[0];
    for (int l = 0; l < d->L; ++l) {
        cudaMemsetAsync(d->tag[l], 0xff, (size_t) d->layer_ring[l] * (size_t) d->n_slots * sizeof(int64_t), d->cs);
    }
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        return false;
    }
    d->evicted = false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "dflash2: restored %.1f MiB VRAM (%s) in %.1f ms\n",
            d->evict_slab_bytes / 1048576.0, borrowed ? "moe-cache borrower" : "cudaMalloc fallback", ms);
    return true;
}

bool ggml_backend_cuda_dflash2_is_evicted(const ggml_cuda_dflash2 * d) {
    return d && d->evicted;
}

size_t ggml_backend_cuda_dflash2_evictable_bytes(const ggml_cuda_dflash2 * d) {
    return d ? d->evict_slab_bytes : 0;
}
