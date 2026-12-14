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

#include <algorithm>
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

__global__ void df2_gather_rows_kernel(const uint8_t * __restrict__ src, int64_t row_bytes, const int32_t * __restrict__ ids, int64_t n,
                                       uint8_t * __restrict__ dst) {
    const int64_t r = blockIdx.x;
    if (r >= n) {
        return;
    }
    const uint8_t * s = src + (int64_t) ids[r] * row_bytes;
    uint8_t * d = dst + r * row_bytes;
    for (int64_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
        d[i] = s[i];
    }
}

// In-graph compute gather of n_new tap rows from target device pointers (replaces 5x SDMA cudaMemcpy2DAsync).
// d_meta[19] = row0, d_meta[20] = use_dev_taps (0 => host taps already in landing).
__global__ void df2_gather_taps_indirect_kernel(const uint64_t * __restrict__ m_ptrs, const int32_t * __restrict__ d_meta,
                                                int n_taps, int N, int n_new, float * __restrict__ landing) {
    if (d_meta[20] == 0) {
        return;
    }
    const int row  = blockIdx.y;
    const int tap  = blockIdx.z;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int N4   = N >> 2;
    if (row >= n_new || tap >= n_taps || col4 >= N4) {
        return;
    }
    const int row0 = d_meta[19];
    const float * src = reinterpret_cast<const float *>(((const volatile uint64_t *) m_ptrs)[tap]);
    const float4 v = reinterpret_cast<const float4 *>(src + (size_t) (row0 + row) * N)[col4];
    float4 * dst = reinterpret_cast<float4 *>(landing + ((size_t) row * n_taps + tap) * N);
    dst[col4] = v;
}

// Direct compute gather for prompt context_dev chunks (up to 64 rows per launch, zero host round-trip / zero SDMA).
__global__ void df2_gather_taps_direct_kernel(const uint64_t * __restrict__ m_ptrs, int n_taps, int N, int row0, int n_rows,
                                              float * __restrict__ dst_buf) {
    const int row  = blockIdx.y;
    const int tap  = blockIdx.z;
    const int col4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int N4   = N >> 2;
    if (row >= n_rows || tap >= n_taps || col4 >= N4) {
        return;
    }
    const float * src = reinterpret_cast<const float *>(((const volatile uint64_t *) m_ptrs)[tap]);
    const float4 v = reinterpret_cast<const float4 *>(src + (size_t) (row0 + row) * N)[col4];
    float4 * dst = reinterpret_cast<float4 *>(dst_buf + ((size_t) row * n_taps + tap) * N);
    dst[col4] = v;
}

// Populate block input h[8][N]: rows 1..7 from GPU VRAM d_mask_embd (zero PCIe traffic);
// row 0 from GPU tok_embd_dev when d_meta[21] != 0, otherwise from mapped host m_embd[0..N-1].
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
    if (d_meta[21] != 0 && tok_embd_dev != nullptr) {
        const int64_t tok = (int64_t) d_meta[16];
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
    int32_t  n_span;
    int64_t  pos_lo;
    int64_t  ring_hi;
};

static constexpr uint32_t kDf2RingStateMagic   = 0x52324644u; // "DF2R"
static constexpr uint32_t kDf2RingStateVersion = 1u;

} // namespace

struct ggml_cuda_dflash2 {
    static constexpr int kRows   = 8;
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing   = 2064;

    struct Tensor { std::string name, dtype; int64_t rows = 0, cols = 0; uint64_t off = 0, bytes = 0; };

    int device = -1;
    cudaStream_t cs = nullptr;
    std::vector<Tensor> tensors;
    uint8_t * blob = nullptr;
    uint64_t vram = 0;
    bool q4 = false;
    bool f16_ring = false;
    bool bf16_ring = false;
    int N = 2560, L = 5, NH = 32, NKV = 8, HD = 128, I = 7680, window = 2048, group = 16, rank = 256, mask_token = 0;
    float theta = 10000.0f, eps = 1e-6f;
    float logit_scale = 0.0f, logit_softcap = 0.0f;
    std::vector<int> taps;
    bool causal = false;   // the block's rows see the block's earlier keys only (Qwen4's drafter: is_causal)
    int conv_stride() const { return 4 * (N / group); }   // two convolutions of two taps each (Flash-Next: 640, Qwen4: 512)

    // the head: the draft vocabulary's rows of the LM head, padded to a multiple of 16 and tiled for df2_gemm
    uint8_t * dhead = nullptr;
    bool      dhead_q4 = false;
    int64_t   n_dvocab = 0;
    int64_t   n_dvocab_pad = 0;
    int32_t * dvocab = nullptr; // null => identity 0..n_dvocab-1
    bool      bound = false;

    // optional GPU-resident target token embeddings for in-graph anchor lookup
    const void * tok_embd_dev  = nullptr;
    int64_t      tok_row_bytes = 0;
    int32_t      tok_embd_fmt  = GGML_CUDA_DF2_EMBD_NONE;
    float        tok_embd_scale = 0.0f;
    float      * d_mask_embd   = nullptr;   // [N] in VRAM (rows 1..7 copied locally, zero PCIe)

    // [0..7] context positions, [8..15] block positions, [16] anchor, [17] anchor pos, [18] epoch,
    // [19] tap row0, [20] use_dev_taps, [21] use_dev_embd
    int32_t  * d_meta = nullptr;
    int32_t  * h_meta = nullptr, * m_meta = nullptr;
    uint64_t * h_tap_ptrs = nullptr, * m_tap_ptrs = nullptr; // mapped [8]: device pointers to target layer taps
    float    * h_embd = nullptr, * m_embd = nullptr;         // mapped [N]: fallback anchor embedding when tok_embd not on GPU
    int32_t  * h_out = nullptr;
    int32_t  * out_tok = nullptr;
    float    * out_prob = nullptr;

    float    * kring[8]   = {}, * vring[8]   = {};
    uint16_t * kring16[8] = {}, * vring16[8] = {};
    float    * rt_ctx = nullptr, * rt_blk = nullptr;
    double   * rope_inv = nullptr;
    uint8_t  * xqp = nullptr; float * xdp = nullptr;
    uint8_t  * xqc = nullptr; float * xdc = nullptr;
    float    * fcy = nullptr, * kc = nullptr, * vc = nullptr;
    float    * h = nullptr, * xn = nullptr, * dyn = nullptr, * q = nullptr, * qn = nullptr, * k = nullptr, * v = nullptr, * kblk = nullptr;
    float    * o = nullptr, * gate = nullptr, * up = nullptr, * mlp = nullptr, * part = nullptr, * fn = nullptr;
    float    * logits = nullptr, * topval = nullptr, * hsel = nullptr, * pair_scratch = nullptr;
    int32_t  * toptok = nullptr;
    uint32_t * topscratch = nullptr;
    float    * landing = nullptr;    // [8][taps x N]: the round's context rows (the graphs are captured on it)
    float    * ctx_taps = nullptr;   // [64][taps x N]: a prompt's rows, a chunk at a time
    int32_t  * ctx_pos = nullptr;    // [64]: their positions
    int64_t  * tag = nullptr;
    int32_t    epoch = 0;
    cudaGraphExec_t exec[kRows + 1] = {}; // [0] = block-only, [1..8] = context(n) + block
    int ndraft = kDrafts;
    int64_t rounds = 0;

    // DIAGNOSTIC (ggml_backend_cuda_dflash2_debug_rows): an eager round's residual stream [stage][8][N]
    float * dbg = nullptr;
    bool    dbg_on = false;
    void dbg_save(int stage, const float * src) {
        if (dbg_on && dbg) {
            cudaMemcpyAsync(dbg + (size_t) stage * kRows * N, src, (size_t) kRows * N * 4, cudaMemcpyDeviceToDevice, cs);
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
    }

    void gemm(std::initializer_list<const char *> names, std::initializer_list<float *> outs, int ncols, const uint8_t * xq, const float * xd) {
        Df2Mat mats[3];
        int n = 0, n_in = 0;
        auto it = outs.begin();
        for (const char * name : names) {
            const Tensor & t = find(name);
            mats[n] = Df2Mat{ blob + t.off, *it++, (int) t.rows, t.dtype == "q4_0" };
            if (n == 0) {
                n_in = (int) t.cols;
            }
            ++n;
        }
        df2_gemm(mats, n, xq, xd, n_in, ncols, cs);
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
        auto fr = [](void * p) { if (p) { cudaFree(p); } };
        fr(blob); fr(dhead); fr(dvocab); fr(d_mask_embd); fr(d_meta); fr(rt_ctx); fr(rope_inv); fr(xqp); fr(xdp); fr(xqc); fr(xdc);
        for (int l = 0; l < 8; ++l) {
            fr(kring[l]);   fr(vring[l]);
            fr(kring16[l]); fr(vring16[l]);
        }
        fr(fcy); fr(kc); fr(vc); fr(h); fr(xn); fr(dyn); fr(q); fr(qn); fr(k); fr(v); fr(kblk); fr(o); fr(gate); fr(up); fr(mlp);
        fr(part); fr(fn); fr(logits); fr(topval); fr(hsel); fr(pair_scratch); fr(toptok); fr(topscratch); fr(landing); fr(ctx_taps); fr(ctx_pos); fr(tag); fr(dbg);
        if (h_meta)     { cudaFreeHost(h_meta); }
        if (h_tap_ptrs) { cudaFreeHost(h_tap_ptrs); }
        if (h_embd)     { cudaFreeHost(h_embd); }
        if (h_out)      { cudaFreeHost(h_out); }
        if (cs) { cudaStreamDestroy(cs); }
    }

    bool check_geometry(std::string & err) const {
        if (tensors.empty() || taps.empty() || taps.size() > 8 || L < 1 || L > 8 || HD != kDf2Hd || NH < 4 || NH % 4 || NKV < 1 || (NH / 4) % NKV ||
                N < 512 || N > 3072 || N % 512 || I % 512 || group <= 0 || N % group || conv_stride() % 16 || rank != 256 ||
                window + 16 > kRing) {
            err = "dflash2: unsupported geometry (attention heads, 512-wide GEMM tiles, convolution, window or selector)";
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
                t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
                tensors.push_back(t);
                total = std::max(total, t.off + t.bytes);
            }
        }
        if (!check_geometry(err)) {
            return false;
        }
        if (cudaMalloc((void **) &blob, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM"; return false; }
        vram += total;
        uint64_t max_bytes = 0;
        for (const auto & t : tensors) {
            max_bytes = std::max(max_bytes, t.bytes);
        }
        std::vector<uint8_t> stage(max_bytes);
        uint8_t * tmp = nullptr;
        if (cudaMalloc((void **) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
        struct TmpFree { uint8_t * p; ~TmpFree() { cudaFree(p); } } tmp_free{ tmp };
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
        window        = cfg.window;
        group         = cfg.conv_group;
        rank          = cfg.rank;
        mask_token    = cfg.mask_token;
        causal        = cfg.causal != 0;
        theta         = cfg.rope_theta;
        eps           = cfg.rms_eps;
        logit_scale   = cfg.logit_scale;
        logit_softcap = cfg.logit_softcap;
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
            total = align64(total);
            t.off = total;
            total += t.bytes;
            max_bytes = std::max(max_bytes, t.bytes);
            tensors.push_back(t);
        }
        total = align64(total);
        if (!check_geometry(err)) {
            return false;
        }
        if (cudaMalloc((void **) &blob, total) != cudaSuccess) {
            err = "dflash2: weights do not fit in VRAM";
            return false;
        }
        vram += total;
        uint8_t * tmp = nullptr;
        if (cudaMalloc((void **) &tmp, max_bytes) != cudaSuccess) {
            err = "dflash2: upload scratch";
            return false;
        }
        struct TmpFree { uint8_t * p; ~TmpFree() { cudaFree(p); } } tmp_free{ tmp };
        for (int i = 0; i < n_descs; ++i) {
            const Tensor & t = tensors[(size_t) i];
            const bool is_cb = t.name.find("_codebook") != std::string::npos;
            if (t.dtype == "q8_0" && !is_cb) {
                cudaMemcpy(tmp, descs[i].data, (size_t) t.bytes, cudaMemcpyHostToDevice);
                df2_q8_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
            } else if (t.dtype == "q4_0" && !is_cb) {
                cudaMemcpy(tmp, descs[i].data, (size_t) t.bytes, cudaMemcpyHostToDevice);
                df2_q4_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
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
        const size_t B = kRows;
        const size_t tap_n = std::max<size_t>(taps.size(), 1) * (size_t) N;
        const size_t pair_n = (size_t) (1 + (kDrafts - 1) * kDf2TopK) * kDf2TopK;
        f16_ring  = df2_f16_ring_supported();
        bf16_ring = !f16_ring && df2_bf16_ring_supported();
        const size_t xq_stride = std::max<size_t>((size_t) 5 * N, (size_t) I);
        bool ok = dev(&d_meta, 32) && dev(&d_mask_embd, (size_t) N) &&
                  dev(&xqp, xq_stride * 9 + 4096) && dev(&xdp, (xq_stride / 32) * 9 + 64) &&
                  dev(&xqc, (size_t) 64 * tap_n + 4096) && dev(&xdc, (size_t) 64 * (tap_n / 32) + 64) && dev(&rt_ctx, (size_t) 64 * 128 + B * 128) &&
                  dev(&rope_inv, 64) && dev(&fcy, 64 * (size_t) N) && dev(&kc, 64 * (size_t) NKV * HD) && dev(&vc, 64 * (size_t) NKV * HD) &&
                  dev(&h, B * N) && dev(&xn, B * N) && dev(&dyn, B * (size_t) conv_stride()) && dev(&q, B * NH * HD) && dev(&qn, B * NH * HD) &&
                  dev(&k, B * NKV * HD) && dev(&v, B * NKV * HD) && dev(&kblk, B * NKV * HD) && dev(&o, B * N) && dev(&gate, B * I) &&
                  dev(&up, B * I) && dev(&mlp, B * N) && dev(&part, (size_t) kDf2MaxChunks * (NH / 4) * 32 * 130) && dev(&fn, B * N) &&
                  dev(&topval, kDrafts * 16) && dev(&toptok, kDrafts * 16) && dev(&hsel, (size_t) kDrafts * rank) &&
                  dev(&pair_scratch, pair_n) &&
                  dev(&topscratch, (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2) && dev(&landing, B * tap_n) && dev(&ctx_taps, 64 * tap_n) && dev(&ctx_pos, 64);
        for (int l = 0; ok && l < L; ++l) {
            if (f16_ring || bf16_ring) {
                ok = dev(&kring16[l], (size_t) kRing * NKV * HD) && dev(&vring16[l], (size_t) kRing * NKV * HD);
            } else {
                ok = dev(&kring[l], (size_t) kRing * NKV * HD) && dev(&vring[l], (size_t) kRing * NKV * HD);
            }
        }
        if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
        void * hd = nullptr, * dd = nullptr;
        if (!mapped(32 * 4, &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
        h_meta = (int32_t *) hd; m_meta = (int32_t *) dd;
        if (!mapped(8 * sizeof(uint64_t), &hd, &dd)) { err = "dflash2: mapped tap ptrs"; return false; }
        h_tap_ptrs = (uint64_t *) hd; m_tap_ptrs = (uint64_t *) dd;
        if (!mapped((size_t) N * 4, &hd, &dd)) { err = "dflash2: mapped anchor embd"; return false; }
        h_embd = (float *) hd; m_embd = (float *) dd;
        if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
        h_out = (int32_t *) hd; out_tok = (int32_t *) dd; out_prob = (float *) dd + 16;
        rt_blk = rt_ctx + B * 128;   // a round's table: rows 0..7 its context rows, 8..15 its block's (one launch)
        cudaMemset(rt_ctx, 0, ((size_t) 64 * 128 + B * 128) * 4);
        df2_rope_inv(theta, rope_inv, nullptr);
        if (cudaMalloc((void **) &tag, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
        vram += (uint64_t) kRing * 8;
        cudaMemset(tag, 0xff, (size_t) kRing * 8);
        cudaMemset(xqp, 0, xq_stride * 9 + 4096);
        cudaMemset(xdp, 0, ((xq_stride / 32) * 9 + 64) * 4);
        for (int l = 0; l < L; ++l) {
            if (f16_ring || bf16_ring) {
                cudaMemset(kring16[l], 0, (size_t) kRing * NKV * HD * 2);
                cudaMemset(vring16[l], 0, (size_t) kRing * NKV * HD * 2);
            } else {
                cudaMemset(kring[l], 0, (size_t) kRing * NKV * HD * 4);
                cudaMemset(vring[l], 0, (size_t) kRing * NKV * HD * 4);
            }
        }
        return cudaDeviceSynchronize() == cudaSuccess;
    }

    // Legacy bind: gather Q8_0 rows from device head_w using vocab ids, padding to multiple of 16
    bool bind(const void * head_w, int64_t row_bytes, const int32_t * ids, int64_t n, const float * mask_embd, std::string & err) {
        cudaSetDevice(device);
        if (row_bytes != (int64_t) N / 32 * 34) { err = "dflash2: the target's head is not Q8_0 rows of the drafter's width"; return false; }
        if (n <= 0 || (n + kDf2TopBlocks - 1) / kDf2TopBlocks > 4096) { err = "dflash2: the draft vocabulary's size does not suit the head"; return false; }
        n_dvocab     = n;
        n_dvocab_pad = (n + 15) & ~15ll;
        dhead_q4     = false;
        uint8_t * rows = nullptr;
        if (cudaMalloc((void **) &dvocab, (size_t) n * 4) != cudaSuccess ||
            cudaMalloc((void **) &rows, (size_t) n_dvocab_pad * (size_t) row_bytes) != cudaSuccess ||
            cudaMalloc((void **) &dhead, (size_t) n_dvocab_pad * (size_t) row_bytes) != cudaSuccess) {
            if (rows) { cudaFree(rows); }
            err = "dflash2: the draft head does not fit";
            return false;
        }
        if (n_dvocab_pad > n) {
            cudaMemset(rows + (size_t) n * (size_t) row_bytes, 0, (size_t) (n_dvocab_pad - n) * (size_t) row_bytes);
        }
        cudaMemcpy(dvocab, ids, (size_t) n * 4, cudaMemcpyHostToDevice);
        df2_gather_rows_kernel<<<(unsigned) n, 256>>>((const uint8_t *) head_w, row_bytes, dvocab, n, rows);
        df2_q8_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) N, N, n_dvocab_pad * N / 32, nullptr);
        cudaMemcpy(d_mask_embd, mask_embd, (size_t) N * 4, cudaMemcpyHostToDevice);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(rows);
        if (!ok) { err = "dflash2: the draft head's gather failed"; return false; }
        vram += (uint64_t) n_dvocab_pad * (uint64_t) row_bytes + (uint64_t) n * 4;
        if (cudaMalloc((void **) &logits, (size_t) kDrafts * (size_t) n_dvocab_pad * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram += (uint64_t) kDrafts * (uint64_t) n_dvocab_pad * 4;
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
        const int64_t row_bytes = (int64_t) (N / 32) * (dhead_q4 ? 18 : 34);
        n_dvocab     = n;
        n_dvocab_pad = (n + 15) & ~15ll;

        uint8_t * rows = nullptr;
        if (ids != nullptr) {
            if (cudaMalloc((void **) &dvocab, (size_t) n * 4) != cudaSuccess) {
                err = "dflash2: draft vocab map alloc failed";
                return false;
            }
            cudaMemcpy(dvocab, ids, (size_t) n * 4, cudaMemcpyHostToDevice);
            vram += (uint64_t) n * 4;
        }
        if (cudaMalloc((void **) &rows, (size_t) n_dvocab_pad * (size_t) row_bytes) != cudaSuccess ||
            cudaMalloc((void **) &dhead, (size_t) n_dvocab_pad * (size_t) row_bytes) != cudaSuccess) {
            if (rows) { cudaFree(rows); }
            err = "dflash2: draft head does not fit in VRAM";
            return false;
        }
        cudaMemcpy(rows, head_host_rows, (size_t) n * (size_t) row_bytes, cudaMemcpyHostToDevice);
        if (n_dvocab_pad > n) {
            cudaMemset(rows + (size_t) n * (size_t) row_bytes, 0, (size_t) (n_dvocab_pad - n) * (size_t) row_bytes);
        }
        if (dhead_q4) {
            df2_q4_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) (N / 2), N, n_dvocab_pad * N / 32, nullptr);
        } else {
            df2_q8_tile(rows, dhead, dhead + (uint64_t) n_dvocab_pad * (uint64_t) N, N, n_dvocab_pad * N / 32, nullptr);
        }
        cudaMemcpy(d_mask_embd, mask_embd, (size_t) N * 4, cudaMemcpyHostToDevice);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(rows);
        if (!ok) {
            err = "dflash2: draft head tiling failed";
            return false;
        }
        vram += (uint64_t) n_dvocab_pad * (uint64_t) row_bytes;
        if (cudaMalloc((void **) &logits, (size_t) kDrafts * (size_t) n_dvocab_pad * 4) != cudaSuccess) {
            err = "dflash2: draft logits do not fit in VRAM";
            return false;
        }
        vram += (uint64_t) kDrafts * (uint64_t) n_dvocab_pad * 4;
        bound = true;
        return true;
    }

    void record_kv(int n, const uint8_t * xq, const float * xd, const int32_t * pos, const float * rt) {
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            gemm({ (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() }, { kc, vc }, n, xq, xd);
            const float * gk = f32(p + "self_attn.k_norm.weight");
            if (f16_ring) {
                df2_kv_ring_f16(kc, vc, gk, pos, rt, kring16[l], vring16[l], kRing, n, NKV, eps, cs, tag, d_meta + 18);
            } else if (bf16_ring) {
                df2_kv_ring_bf16(kc, vc, gk, pos, rt, kring16[l], vring16[l], kRing, n, NKV, eps, cs, tag, d_meta + 18);
            } else {
                df2_kv_ring(kc, vc, gk, pos, rt, kring[l], vring[l], kRing, n, NKV, eps, cs, tag, d_meta + 18);
            }
        }
    }

    // n rows of taps (device [n][taps x N]) at the positions d_meta[0..n) (rope table rt_ctx already made)
    void record_context(const float * t, int n) {
        const int tap_n = (int) taps.size() * N;
        df2_quant_rows(t, tap_n, n, xqc, xdc, cs);
        gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
        df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs);
        record_kv(n, xqc, xdc, d_meta + 0, rt_ctx);
    }

    void record_block() {
        const int B = kRows;
        df2_fill_block_embd_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) B), 256, 0, cs>>>(
            tok_embd_dev, tok_row_bytes, tok_embd_fmt, tok_embd_scale, m_embd, d_mask_embd, d_meta, N, h);
        dbg_save(0, h);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, B, N, eps, xqp, xdp, cs);
        for (int l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float * base_a = f32(p + "attention_conv.base_kernel");
            const float * base_m = f32(p + "mlp_conv.base_kernel");
            gemm({ (p + "attention_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
            df2_conv_quant(xn, dyn, conv_stride(), base_a, B, N, group, xqp, xdp, cs);
            gemm({ (p + "self_attn.q_proj.weight").c_str(), (p + "self_attn.k_proj.weight").c_str(), (p + "self_attn.v_proj.weight").c_str() },
                 { q, k, v }, B, xqp, xdp);
            df2_norm_rope_qk(q, k, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            if (f16_ring) {
                df2_attention_f16(qn, kring16[l], vring16[l], kblk, v, d_meta + 17, kRing, window, NH, NKV, part, xqp, xdp, cs, tag, d_meta + 18, causal);
            } else if (bf16_ring) {
                df2_attention_bf16(qn, kring16[l], vring16[l], kblk, v, d_meta + 17, kRing, window, NH, NKV, part, xqp, xdp, cs, tag, d_meta + 18, causal);
            } else {
                df2_attention(qn, kring[l], vring[l], kblk, v, d_meta + 17, kRing, window, NH, NKV, part, xqp, xdp, cs, tag, d_meta + 18, causal);
            }
            gemm({ (p + "self_attn.o_proj.weight").c_str() }, { o }, B, xqp, xdp);
            df2_conv_rms_quant(o, dyn + conv_stride() / 2, conv_stride(), base_a + 2 * N, h, f32(p + "post_attention_layernorm.weight"), xn, B, N, group, eps, xqp, xdp, cs);
            gemm({ (p + "mlp_conv.kernel_projection.weight").c_str() }, { dyn }, B, xqp, xdp);
            df2_conv_quant(xn, dyn, conv_stride(), base_m, B, N, group, xqp, xdp, cs);
            gemm({ (p + "mlp.gate_proj.weight").c_str(), (p + "mlp.up_proj.weight").c_str() }, { gate, up }, B, xqp, xdp);
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            gemm({ (p + "mlp.down_proj.weight").c_str() }, { mlp }, B, xqp, xdp);
            const std::string next_gamma = l + 1 < L ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            df2_conv_rms_quant(mlp, dyn + conv_stride() / 2, conv_stride(), base_m + 2 * N, h, f32(next_gamma), l + 1 < L ? xn : fn, B, N, group, eps, xqp, xdp, cs);
            dbg_save(l + 1, h);
        }
        dbg_save(L + 1, fn);

        // Final conv_rms_quant already quantized all 8 rows into xqp[0..7], xdp[0..7]; rows 1..ndraft start at +N / +(N/32).
        const uint8_t * xq_d = xqp + (size_t) N;
        const float   * xd_d = xdp + (size_t) (N / 32);
        const Tensor  & tsel = find("candidate_selector.hidden_projection.weight");
        const bool      sel_q4 = (tsel.dtype == "q4_0");
        Df2Mat mh{ dhead, logits, (int) n_dvocab_pad, dhead_q4 };
        Df2Mat ms{ blob + tsel.off, hsel, (int) tsel.rows, sel_q4 };
        if (dhead_q4 == sel_q4) {
            Df2Mat both[2] = { mh, ms };
            df2_gemm(both, 2, xq_d, xd_d, N, ndraft, cs);
        } else {
            df2_gemm(&mh, 1, xq_d, xd_d, N, ndraft, cs);
            df2_gemm(&ms, 1, xq_d, xd_d, N, ndraft, cs);
        }
        if (logit_scale != 0.0f || logit_softcap > 0.0f) {
            df2_logit_post(logits, (int) n_dvocab, (int) n_dvocab_pad, ndraft, logit_scale, logit_softcap, cs);
        }
        df2_topk_strided(logits, (int) n_dvocab, (int) n_dvocab_pad, dvocab, ndraft, topscratch, topval, toptok, cs);
        const Tensor & pc = find("candidate_selector.predecessor_codebook");
        const Tensor & sc = find("candidate_selector.successor_codebook");
        const Df2CbFmt cb_fmt = pc.dtype == "q4_0" ? DF2_CB_Q4_0 : (pc.dtype == "q8_0" ? DF2_CB_Q8_0 : DF2_CB_BF16);
        df2_select_fmt(hsel, topval, toptok, blob + pc.off, blob + sc.off, rank, ndraft, d_meta + 16,
                       out_tok, out_prob, cs, cb_fmt, pair_scratch);
    }

    bool capture(int n, std::string & err) {
        if (exec[n]) {
            return true;
        }
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
        bool ok = true;
        try {
            df2_copy_i32_kernel<<<1, 32, 0, cs>>>(m_meta, d_meta, 32);
            if (n > 0) {
                const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) n, (unsigned) taps.size());
                df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, cs>>>(m_tap_ptrs, d_meta, (int) taps.size(), N, n, landing);
                df2_rope_table_inv(d_meta, 16, rope_inv, rt_ctx, cs);
                record_context(landing, n);
            } else {
                df2_rope_table_inv(d_meta + 8, kRows, rope_inv, rt_blk, cs);
            }
            record_block();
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
        const cudaError_t ie = cudaGraphInstantiate(&exec[n], graph, nullptr, nullptr, 0);
#else
        const cudaError_t ie = cudaGraphInstantiate(&exec[n], graph, 0);
#endif
        if (ce != cudaSuccess || ie != cudaSuccess) {
            if (graph) { cudaGraphDestroy(graph); }
            err = std::string("dflash2: capture: ") + cudaGetErrorString(ce != cudaSuccess ? ce : ie);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    // Queue a chunk of up to 64 context rows asynchronously on cs (caller syncs once after all chunks)
    bool context_chunk_async(const float * t, int n, int64_t pos0, std::string & err) {
        try {
            df2_iota_pos(ctx_pos, (int32_t) pos0, n, cs);
            df2_rope_table_inv(ctx_pos, n, rope_inv, rt_ctx, cs);
            const int tap_n = (int) taps.size() * N;
            df2_quant_rows(t, tap_n, n, xqc, xdc, cs);
            gemm({ "fc.weight" }, { fcy }, n, xqc, xdc);
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, cs);
            record_kv(n, xqc, xdc, ctx_pos, rt_ctx);
        } catch (const std::exception & e) {
            err = e.what();
            return false;
        }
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
    for (const auto & t : d->tensors) {
        if (t.name == "candidate_selector.predecessor_codebook") {
            cb_str = t.dtype == "q8_0" ? "Q8_0" : (t.dtype == "q4_0" ? "Q4_0" : "BF16");
            break;
        }
    }
    std::fprintf(stderr, "dflash2: native GGUF GPU drafter (dev %d): %lld-token %s head, %.0f MiB VRAM, %s block, %s cb, %s KV ring, taps",
                 cfg->device, (long long) n_vocab, d->dhead_q4 ? "Q4_0" : "Q8_0", (double) d->vram / 1048576.0,
                 d->q4 ? "Q4_0" : "Q8_0", cb_str, d->f16_ring ? "FP16" : (d->bf16_ring ? "BF16" : "FP32"));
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

void ggml_backend_cuda_dflash2_reset(ggml_cuda_dflash2 * d) {
    ++d->epoch;
}

void ggml_backend_cuda_dflash2_truncate(ggml_cuda_dflash2 * d, int64_t pos_from) {
    if (!d) {
        return;
    }
    if (pos_from <= 0) {
        ++d->epoch;
        return;
    }
    df2_device_guard dg(d->device);
    df2_truncate_tags_kernel<<<(ggml_cuda_dflash2::kRing + 255) / 256, 256, 0, d->cs>>>(
        d->tag, ggml_cuda_dflash2::kRing, d->epoch, pos_from);
    cudaStreamSynchronize(d->cs);
}

void ggml_backend_cuda_dflash2_set_max_drafts(ggml_cuda_dflash2 * d, int n) {
    n = std::max(1, std::min(n, (int) ggml_cuda_dflash2::kDrafts));
    if (n == d->ndraft) {
        return;
    }
    d->invalidate_graphs();
    d->ndraft = n;
}

bool ggml_backend_cuda_dflash2_context_host(ggml_cuda_dflash2 * d, const float * taps_host, int64_t n, int64_t pos0) {
    if (n <= 0) {
        return true;
    }
    df2_device_guard dg(d->device);
    const size_t tap_n = d->taps.size() * (size_t) d->N;
    std::string err;
    static const bool tm = getenv("LLAMA_DFLASH_NAT_TIMING") && atoi(getenv("LLAMA_DFLASH_NAT_TIMING")) != 0;
    const auto t0 = std::chrono::steady_clock::now();

    d->h_meta[18] = d->epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    df2_copy_i32_kernel<<<1, 32, 0, d->cs>>>(d->m_meta, d->d_meta, 32);

    for (int64_t r0 = 0; r0 < n; r0 += 64) {
        const int m = (int) std::min<int64_t>(64, n - r0);
        cudaMemcpyAsync(d->ctx_taps, taps_host + (size_t) r0 * tap_n, (size_t) m * tap_n * 4, cudaMemcpyHostToDevice, d->cs);
        if (!d->context_chunk_async(d->ctx_taps, m, pos0 + r0, err)) {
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
        std::fprintf(stderr, "dflash2 timing: context_host %lld rows: launched %.1f ms, done %.1f ms\n", (long long) n, t_launch, t_all);
    }
    return true;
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

bool ggml_backend_cuda_dflash2_context_dev(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, int64_t n, int64_t pos0) {
    if (n <= 0) {
        return true;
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
    d->h_meta[18] = d->epoch;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    df2_copy_i32_kernel<<<1, 32, 0, d->cs>>>(d->m_meta, d->d_meta, 32);

    for (int64_t r0 = 0; r0 < n; r0 += 64) {
        const int m = (int) std::min<int64_t>(64, n - r0);
        const dim3 ggrid((unsigned) (((d->N >> 2) + 255) / 256), (unsigned) m, (unsigned) n_layers);
        df2_gather_taps_direct_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, n_layers, d->N, (int) (row0 + r0), m, d->ctx_taps);
        if (!d->context_chunk_async(d->ctx_taps, m, pos0 + r0, err)) {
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
        std::fprintf(stderr, "dflash2 timing: context_dev %lld rows: launched %.1f ms, done %.1f ms\n", (long long) n, t_launch, t_all);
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

// One round: n_new committed rows (0..8) at positions pos0 ..., then the block for `anchor` (at pos0 + n_new).
// When layers != nullptr and n_new > 0, gathers taps directly on GPU inside the captured graph (zero SDMA).
// When anchor_embd == nullptr and tok_embd_dev is bound, looks up the anchor embedding on GPU inside the graph.
bool ggml_backend_cuda_dflash2_draft(ggml_cuda_dflash2 * d, const float * const * layers, int n_layers, int64_t row0, const float * taps_host,
                                     int n_new, int64_t pos0, int32_t anchor, const float * anchor_embd, int32_t * drafts, float * probs) {
    if (!d->bound || n_new < 0 || n_new > ggml_cuda_dflash2::kRows) {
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
    for (int i = 0; i < 8; ++i) {
        d->h_meta[i]     = (int32_t) (n_new > 0 ? (pos0 + std::min(i, n_new - 1)) : 0);
        d->h_meta[8 + i] = (int32_t) (s + i);
    }
    d->h_meta[16] = anchor;
    d->h_meta[17] = (int32_t) s;
    d->h_meta[18] = d->epoch;
    d->h_meta[19] = (int32_t) row0;
    d->h_meta[20] = use_dev_taps ? 1 : 0;
    d->h_meta[21] = use_dev_embd ? 1 : 0;
    if (!use_dev_embd) {
        std::memcpy(d->h_embd, anchor_embd, (size_t) N * 4);
    }

    std::string err;
    static const bool dbg_env = getenv("LLAMA_DFLASH_NAT_DBG") && atoi(getenv("LLAMA_DFLASH_NAT_DBG")) != 0;
    if (!dbg_env && !d->exec[n_new]) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (!d->capture(n_new, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return false;
        }
    }

    for (int i = 0; i < ggml_cuda_dflash2::kDrafts; ++i) {
        ((volatile int32_t *) d->h_out)[i] = -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (dbg_env) {
        if (!d->dbg) {
            cudaMalloc((void **) &d->dbg, (size_t) (d->L + 2) * ggml_cuda_dflash2::kRows * N * 4);
        }
        d->dbg_on = true;
        df2_copy_i32_kernel<<<1, 32, 0, d->cs>>>(d->m_meta, d->d_meta, 32);
        if (n_new > 0) {
            const dim3 ggrid((unsigned) (((N >> 2) + 255) / 256), (unsigned) n_new, (unsigned) d->taps.size());
            df2_gather_taps_indirect_kernel<<<ggrid, 256, 0, d->cs>>>(d->m_tap_ptrs, d->d_meta, (int) d->taps.size(), N, n_new, d->landing);
            df2_rope_table_inv(d->d_meta, 16, d->rope_inv, d->rt_ctx, d->cs);
            d->record_context(d->landing, n_new);
        } else {
            df2_rope_table_inv(d->d_meta + 8, ggml_cuda_dflash2::kRows, d->rope_inv, d->rt_blk, d->cs);
        }
        d->record_block();
        d->dbg_on = false;
        if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
            return false;
        }
    } else if (cudaGraphLaunch(d->exec[n_new], d->cs) != cudaSuccess || cudaStreamSynchronize(d->cs) != cudaSuccess) {
        std::fprintf(stderr, "dflash2 draft: %s\n", cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    for (int i = 0; i < ggml_cuda_dflash2::kDrafts; ++i) {
        const bool made = i < d->ndraft;
        drafts[i] = made ? ((volatile int32_t *) d->h_out)[i] : 0;
        probs[i]  = made ? ((volatile float *) d->h_out)[16 + i] : 0.0f;
    }
    d->rounds++;
    return true;
}

// Compact KV-ring state serialization for --cache-ram and context checkpoints
size_t ggml_backend_cuda_dflash2_state_size(const ggml_cuda_dflash2 * d, int64_t ring_hi) {
    if (!d) {
        return 0;
    }
    const int64_t lo = std::max<int64_t>(0, ring_hi - d->window);
    const int64_t n_span = std::max<int64_t>(0, ring_hi - lo);
    const size_t elem_b = (d->f16_ring || d->bf16_ring) ? 2u : 4u;
    const size_t kv_bytes = (size_t) n_span * (size_t) d->L * (size_t) d->NKV * (size_t) d->HD * elem_b * 2u;
    return sizeof(Df2RingStateHdr) + (size_t) n_span + kv_bytes;
}

size_t ggml_backend_cuda_dflash2_get_state(ggml_cuda_dflash2 * d, int64_t ring_hi, void * dst, size_t dst_cap) {
    const size_t need = ggml_backend_cuda_dflash2_state_size(d, ring_hi);
    if (!d || !dst || dst_cap < need) {
        return 0;
    }
    df2_device_guard dg(d->device);
    cudaStreamSynchronize(d->cs);

    const int64_t lo = std::max<int64_t>(0, ring_hi - d->window);
    const int32_t n_span = (int32_t) std::max<int64_t>(0, ring_hi - lo);
    const int32_t elem_b = (d->f16_ring || d->bf16_ring) ? 2 : 4;
    const int32_t rfmt   = d->f16_ring ? 1 : (d->bf16_ring ? 2 : 0);

    Df2RingStateHdr hdr;
    hdr.magic      = kDf2RingStateMagic;
    hdr.version    = kDf2RingStateVersion;
    hdr.L          = d->L;
    hdr.NKV        = d->NKV;
    hdr.HD         = d->HD;
    hdr.elem_bytes = elem_b;
    hdr.ring_fmt   = rfmt;
    hdr.n_span     = n_span;
    hdr.pos_lo     = lo;
    hdr.ring_hi    = ring_hi;

    uint8_t * p = static_cast<uint8_t *>(dst);
    std::memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    if (n_span == 0) {
        return sizeof(hdr);
    }

    std::vector<int64_t> tags(ggml_cuda_dflash2::kRing);
    if (cudaMemcpy(tags.data(), d->tag, (size_t) ggml_cuda_dflash2::kRing * sizeof(int64_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 0;
    }
    const int64_t ep = (int64_t) d->epoch << 32;
    for (int32_t i = 0; i < n_span; ++i) {
        const int64_t pos = lo + i;
        const int slot = (int) (pos % ggml_cuda_dflash2::kRing);
        p[i] = (tags[(size_t) slot] == (ep | pos)) ? 1u : 0u;
    }
    p += (size_t) n_span;

    const int slot0 = (int) (lo % ggml_cuda_dflash2::kRing);
    const int n1    = std::min<int>(n_span, ggml_cuda_dflash2::kRing - slot0);
    const int n2    = n_span - n1;
    const size_t row_b = (size_t) d->HD * (size_t) elem_b;

    for (int l = 0; l < d->L; ++l) {
        const uint8_t * kr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<const uint8_t *>(d->kring16[l])
                                                           : reinterpret_cast<const uint8_t *>(d->kring[l]);
        const uint8_t * vr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<const uint8_t *>(d->vring16[l])
                                                           : reinterpret_cast<const uint8_t *>(d->vring[l]);
        for (int h = 0; h < d->NKV; ++h) {
            const size_t h_off = (size_t) h * (size_t) ggml_cuda_dflash2::kRing * row_b;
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

bool ggml_backend_cuda_dflash2_set_state(ggml_cuda_dflash2 * d, const void * src, size_t src_len, int64_t * out_ring_hi) {
    if (!d || !src || src_len < sizeof(Df2RingStateHdr)) {
        return false;
    }
    Df2RingStateHdr hdr;
    std::memcpy(&hdr, src, sizeof(hdr));
    const int32_t cur_elem_b = (d->f16_ring || d->bf16_ring) ? 2 : 4;
    const int32_t cur_rfmt   = d->f16_ring ? 1 : (d->bf16_ring ? 2 : 0);
    if (hdr.magic != kDf2RingStateMagic || hdr.version != kDf2RingStateVersion ||
            hdr.L != d->L || hdr.NKV != d->NKV || hdr.HD != d->HD ||
            hdr.elem_bytes != cur_elem_b || hdr.ring_fmt != cur_rfmt ||
            hdr.n_span < 0 || hdr.n_span > d->window || hdr.pos_lo < 0) {
        return false;
    }
    const size_t row_b = (size_t) d->HD * (size_t) cur_elem_b;
    const size_t expect = sizeof(hdr) + (size_t) hdr.n_span +
                          (size_t) hdr.n_span * (size_t) d->L * (size_t) d->NKV * row_b * 2u;
    if (src_len != expect) {
        return false;
    }

    df2_device_guard dg(d->device);
    cudaStreamSynchronize(d->cs);
    ++d->epoch;

    const uint8_t * p = static_cast<const uint8_t *>(src) + sizeof(hdr);
    std::vector<int64_t> tags(ggml_cuda_dflash2::kRing, -1ll);
    if (hdr.n_span > 0) {
        const int64_t ep = (int64_t) d->epoch << 32;
        for (int32_t i = 0; i < hdr.n_span; ++i) {
            if (p[i] != 0u) {
                const int64_t pos = hdr.pos_lo + i;
                tags[(size_t) (pos % ggml_cuda_dflash2::kRing)] = ep | pos;
            }
        }
        p += (size_t) hdr.n_span;

        const int slot0 = (int) (hdr.pos_lo % ggml_cuda_dflash2::kRing);
        const int n1    = std::min<int>(hdr.n_span, ggml_cuda_dflash2::kRing - slot0);
        const int n2    = hdr.n_span - n1;
        for (int l = 0; l < d->L; ++l) {
            uint8_t * kr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<uint8_t *>(d->kring16[l])
                                                         : reinterpret_cast<uint8_t *>(d->kring[l]);
            uint8_t * vr = (d->f16_ring || d->bf16_ring) ? reinterpret_cast<uint8_t *>(d->vring16[l])
                                                         : reinterpret_cast<uint8_t *>(d->vring[l]);
            for (int h = 0; h < d->NKV; ++h) {
                const size_t h_off = (size_t) h * (size_t) ggml_cuda_dflash2::kRing * row_b;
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
    }
    cudaMemcpyAsync(d->tag, tags.data(), (size_t) ggml_cuda_dflash2::kRing * sizeof(int64_t), cudaMemcpyHostToDevice, d->cs);
    if (cudaStreamSynchronize(d->cs) != cudaSuccess) {
        return false;
    }
    if (out_ring_hi) {
        *out_ring_hi = hdr.ring_hi;
    }
    return true;
}

int ggml_backend_cuda_dflash2_debug_top(ggml_cuda_dflash2 * d, int32_t * tok, float * val) {
    cudaSetDevice(d->device);
    cudaStreamSynchronize(d->cs);
    cudaMemcpy(tok, d->toptok, (size_t) d->ndraft * 16 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(val, d->topval, (size_t) d->ndraft * 16 * 4, cudaMemcpyDeviceToHost);
    return d->ndraft;
}

bool ggml_backend_cuda_dflash2_debug_rows(ggml_cuda_dflash2 * d, int stage, float * out) {
    if (!d->dbg || stage < 0 || stage > d->L + 1) {
        return false;
    }
    cudaSetDevice(d->device);
    cudaMemcpy(out, d->dbg + (size_t) stage * ggml_cuda_dflash2::kRows * d->N, (size_t) ggml_cuda_dflash2::kRows * d->N * 4, cudaMemcpyDeviceToHost);
    return true;
}
