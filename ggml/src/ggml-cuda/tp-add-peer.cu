#include "tp-add-peer.cuh"
#include "moe-cache.cuh"
#include "../ggml-dev-config.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

// Exchange memory owned by the CUDA/HIP backend (pinned, mapped, coherent host memory):
//   hdr   : tp_hdr (error report + optional GPU-side spin timing counters)
//   seq   : uint32 [2 ranks][n_max rows]
//   pay   : float  [2 ranks][2 parities][n_max rows][n_embd] (aligned to 64B)
struct tp_hdr {
    uint32_t err;          // 0 = fine; 1 = a wait ran out of time
    int32_t  rank;
    int32_t  row;
    uint32_t mine;
    uint32_t peer;
    uint32_t pad0[3];
    // GPU-side spin kernel tp_gpu_clock() stats per rank (ticks scaled by hipDeviceAttributeWallClockRate on HIP, 1 GHz on CUDA)
    unsigned long long spin_write_ticks[2];
    unsigned long long spin_wait_ticks[2];
    unsigned long long spin_add_ticks[2];
    unsigned long long spin_total_ticks[2];
    unsigned long long spin_count[2];
    uint64_t pad1[4];
    uint32_t single_seq0;
    uint32_t pad_s0[15];
    uint32_t single_seq1;
    uint32_t pad_s1[15];
};

static std::mutex  g_tp_mu;
static void      * g_tp_mem    = nullptr;
static void      * g_tp_pay    = nullptr;
static size_t      g_tp_bytes  = 0;
static int64_t     g_tp_n_embd = 0;
static int64_t     g_tp_n_max  = 0;
// 8-slot SDMA host ring + 4-slot direct-P2P VRAM staging for large prefill exchanges (n_tokens > 1024).
static void      * g_tp_eager_pay[2][8]    = {};
static void      * g_tp_eager_dev[2][8]    = {};
static half      * g_tp_eager_f16[2]       = {nullptr, nullptr};
static void      * g_tp_eager_q8_out[2][2] = {};
static void      * g_tp_eager_q8_in[2][4]  = {};
static cudaStream_t g_tp_d2h_stream[2]     = {nullptr, nullptr};
static cudaStream_t g_tp_h2d_stream[2]     = {nullptr, nullptr};
static cudaEvent_t  g_tp_quant_ev[2][2]    = {};
static cudaEvent_t  g_tp_d2h_ev[2][2]      = {};
static cudaEvent_t  g_tp_h2d_ev[2][2]      = {};
static cudaEvent_t  g_tp_add_ev[2][4]      = {};
static bool         g_tp_add_ev_used[2][4] = {};
static std::atomic<uint64_t> g_tp_eager_seq[2]      = {{0}, {0}};
static std::atomic<uint64_t> g_tp_p2p_sent[2]       = {{0}, {0}};
static std::atomic<uint64_t> g_tp_p2p_consumed[2]   = {{0}, {0}};
static uint64_t    g_tp_eager_local[2]     = {0, 0};
static uint64_t    g_tp_p2p_local[2]       = {0, 0};
static bool        g_tp_p2p_probed         = false;
static bool        g_tp_p2p_ok             = false;
static int         g_tp_p2p_devs[2]        = {-1, -1};
static std::atomic<int> g_tp_rank_dev[2]   = { {-1}, {-1} };
// Direct HIP P2P VRAM-to-VRAM decode exchange buffers (<= 32 tokens): peer writes directly into our VRAM,
// eliminating host DDR4 roundtrips and PCIe spin-polling.
static void      * g_tp_p2p_dec_pay[2]     = {nullptr, nullptr};
static uint32_t  * g_tp_p2p_dec_seq[2]     = {nullptr, nullptr};
static uint32_t  * g_tp_p2p_dec_mine[2]    = {nullptr, nullptr};
static int64_t     g_tp_p2p_dec_embd       = 0;
static std::atomic<bool> g_tp_p2p_dec_ready{false};

static inline size_t tp_hdr_aligned() {
    return (sizeof(tp_hdr) + 63) & ~(size_t) 63;
}
static inline size_t tp_seq_aligned(int64_t n_max) {
    return ((size_t) (2 * n_max) * sizeof(uint32_t) + 63) & ~(size_t) 63;
}

static tp_hdr   * tp_hdr_ptr() { return (tp_hdr *) g_tp_mem; }
static uint32_t * tp_seq_ptr() { return (uint32_t *) ((char *) g_tp_mem + tp_hdr_aligned()); }
static float    * tp_pay_ptr() {
    return g_tp_pay ? (float *) g_tp_pay : (float *) ((char *) g_tp_mem + tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
}

bool ggml_backend_cuda_tp_init(int64_t n_embd, int64_t n_max) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        // Every exchange kernel takes runtime n_embd and g_tp_n_max as arguments, so a secondary context
        // (e.g. a smaller draft model) with n_embd <= g_tp_n_embd and n_max <= g_tp_n_max can safely reuse the slab.
        return n_embd > 0 && n_max > 0 && n_embd <= g_tp_n_embd && n_max <= g_tp_n_max;
    }
    const bool pay_noncoherent = !getenv("GGML_TP_PAY_NONCOHERENT") || atoi(getenv("GGML_TP_PAY_NONCOHERENT")) != 0;
    const size_t hdr_seq_bytes = tp_hdr_aligned() + tp_seq_aligned(n_max);
    const size_t pay_bytes     = (size_t) (4 * n_max * n_embd) * sizeof(float);
    const size_t mem_bytes     = pay_noncoherent ? hdr_seq_bytes : (hdr_seq_bytes + pay_bytes);
    void * mem = nullptr;
    void * pay = nullptr;
#if defined(GGML_USE_HIP)
    const hipError_t err = hipHostMalloc(&mem, mem_bytes, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
    if (err != hipSuccess) {
        fprintf(stderr, "%s: hipHostMalloc(%zu) failed: %s\n", __func__, mem_bytes, hipGetErrorString(err));
        (void) hipGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const hipError_t perr = hipHostMalloc(&pay, pay_bytes, hipHostMallocMapped | hipHostMallocPortable);
        if (perr != hipSuccess) {
            fprintf(stderr, "%s: hipHostMalloc noncoherent pay(%zu) failed: %s\n", __func__, pay_bytes, hipGetErrorString(perr));
            (void) hipGetLastError();
            (void) hipHostFree(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#else
    const cudaError_t err = cudaHostAlloc(&mem, mem_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: cudaHostAlloc(%zu) failed: %s\n", __func__, mem_bytes, cudaGetErrorString(err));
        (void) cudaGetLastError();
        return false;
    }
    if (pay_noncoherent) {
        const cudaError_t perr = cudaHostAlloc(&pay, pay_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (perr != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(mem);
            return false;
        }
        memset(pay, 0, pay_bytes);
    }
#endif
    memset(mem, 0, mem_bytes);
    g_tp_mem    = mem;
    g_tp_pay    = pay;
    g_tp_bytes  = mem_bytes + (pay ? pay_bytes : 0);
    g_tp_n_embd = n_embd;
    g_tp_n_max  = n_max;
    return true;
}

static inline size_t tp_q8_scales_bytes(int rows, int n_embd) {
    return (((size_t) rows * (size_t) (n_embd >> 5) * sizeof(half)) + 15u) & ~(size_t) 15u;
}
static inline size_t tp_q8_chunk_bytes(int rows, int n_embd) {
    return tp_q8_scales_bytes(rows, n_embd) + (size_t) rows * (size_t) n_embd;
}

static bool tp_eager_ensure_locked(int dev_idx, int self_idx, bool need_f16, bool need_q8) {
    const size_t half_bytes = (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(half);
    const size_t q8_bytes   = tp_q8_chunk_bytes((int) g_tp_n_max, (int) g_tp_n_embd);
    const size_t slot_bytes = (need_f16 || need_q8)
        ? std::max(half_bytes, q8_bytes)
        : (size_t) g_tp_n_max * (size_t) g_tp_n_embd * sizeof(float);
    for (int r = 0; r < 2; ++r) {
        for (int p = 0; p < 8; ++p) {
            if (!g_tp_eager_pay[r][p]) {
                void * h = nullptr;
                void * d = nullptr;
#if defined(GGML_USE_HIP)
                if (hipHostMalloc(&h, slot_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess ||
                    hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
                    (void) hipGetLastError();
                    return false;
                }
#else
                if (cudaHostAlloc(&h, slot_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
#endif
                g_tp_eager_pay[r][p] = h;
                g_tp_eager_dev[r][p] = d;
            }
        }
    }
    auto ensure_rank_q8 = [&](int r_idx, int r_dev) -> bool {
        ggml_cuda_set_device(r_dev);
        for (int b = 0; b < 4; ++b) {
            if (!g_tp_eager_q8_in[r_idx][b] &&
                cudaMalloc(&g_tp_eager_q8_in[r_idx][b], q8_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_add_ev[r_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_add_ev[r_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (!g_tp_eager_q8_out[r_idx][b] &&
                cudaMalloc(&g_tp_eager_q8_out[r_idx][b], q8_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_quant_ev[r_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_quant_ev[r_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_d2h_ev[r_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_d2h_ev[r_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!g_tp_h2d_ev[r_idx][b] &&
                cudaEventCreateWithFlags(&g_tp_h2d_ev[r_idx][b], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (!g_tp_d2h_stream[r_idx] &&
            cudaStreamCreateWithFlags(&g_tp_d2h_stream[r_idx], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (!g_tp_h2d_stream[r_idx] &&
            cudaStreamCreateWithFlags(&g_tp_h2d_stream[r_idx], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    if (need_q8) {
        const int d0 = g_tp_rank_dev[0].load(std::memory_order_relaxed);
        const int d1 = g_tp_rank_dev[1].load(std::memory_order_relaxed);
        if (d0 >= 0 && d1 >= 0 && d0 != d1) {
            if (!ensure_rank_q8(0, d0) || !ensure_rank_q8(1, d1)) {
                ggml_cuda_set_device(dev_idx);
                return false;
            }
            if (!g_tp_p2p_probed) {
                g_tp_p2p_probed = true;
                g_tp_p2p_devs[0] = d0;
                g_tp_p2p_devs[1] = d1;
#if defined(GGML_USE_HIP)
                int c01 = 0, c10 = 0;
                const int p0 = ggml_cuda_info().devices[d0].physical_device;
                const int p1 = ggml_cuda_info().devices[d1].physical_device;
                if (hipDeviceCanAccessPeer(&c01, p0, p1) == hipSuccess &&
                    hipDeviceCanAccessPeer(&c10, p1, p0) == hipSuccess && c01 && c10) {
                    ggml_cuda_set_device(d0);
                    hipError_t e0 = hipDeviceEnablePeerAccess(p1, 0);
                    if (e0 == hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); e0 = hipSuccess; }
                    ggml_cuda_set_device(d1);
                    hipError_t e1 = hipDeviceEnablePeerAccess(p0, 0);
                    if (e1 == hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); e1 = hipSuccess; }
                    if (e0 == hipSuccess && e1 == hipSuccess) {
                        g_tp_p2p_ok = true;
                        fprintf(stderr, "[tp-peer] direct HIP P2P enabled between ROCm%d and ROCm%d\n", d0, d1);
                    } else {
                        (void) hipGetLastError();
                    }
                }
#endif
            }
            ggml_cuda_set_device(dev_idx);
        } else {
            if (!ensure_rank_q8(self_idx, dev_idx)) {
                return false;
            }
        }
    } else if (need_f16 && !g_tp_eager_f16[self_idx]) {
        ggml_cuda_set_device(dev_idx);
        if (cudaMalloc((void **) &g_tp_eager_f16[self_idx], half_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

void ggml_backend_cuda_tp_reset(void) {
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_mem) {
        memset(g_tp_mem, 0, tp_hdr_aligned() + tp_seq_aligned(g_tp_n_max));
    }
    if (g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        const int prev_dev = ggml_cuda_get_device();
        for (int r = 0; r < 2; ++r) {
            if (g_tp_p2p_devs[r] >= 0) {
                ggml_cuda_set_device(g_tp_p2p_devs[r]);
                if (g_tp_p2p_dec_seq[r])  { (void) cudaMemset(g_tp_p2p_dec_seq[r],  0, GGML_CUDA_TP_P2P_DEC_MAX_TOK * sizeof(uint32_t)); }
                if (g_tp_p2p_dec_mine[r]) { (void) cudaMemset(g_tp_p2p_dec_mine[r], 0, GGML_CUDA_TP_P2P_DEC_MAX_TOK * sizeof(uint32_t)); }
            }
        }
        ggml_cuda_set_device(prev_dev);
    }
    g_tp_eager_seq[0].store(0, std::memory_order_relaxed);
    g_tp_eager_seq[1].store(0, std::memory_order_relaxed);
    g_tp_p2p_sent[0].store(0, std::memory_order_relaxed);
    g_tp_p2p_sent[1].store(0, std::memory_order_relaxed);
    g_tp_p2p_consumed[0].store(0, std::memory_order_relaxed);
    g_tp_p2p_consumed[1].store(0, std::memory_order_relaxed);
    g_tp_eager_local[0] = 0;
    g_tp_eager_local[1] = 0;
    g_tp_p2p_local[0]   = 0;
    g_tp_p2p_local[1]   = 0;
}

static bool tp_p2p_decode_ensure(int dev_idx) {
#if defined(GGML_USE_HIP)
    if (g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        return true;
    }
    std::lock_guard<std::mutex> lk(g_tp_mu);
    if (g_tp_p2p_dec_ready.load(std::memory_order_relaxed)) {
        return true;
    }
    const int d0 = g_tp_rank_dev[0].load(std::memory_order_relaxed);
    const int d1 = g_tp_rank_dev[1].load(std::memory_order_relaxed);
    if (d0 < 0 || d1 < 0 || d0 == d1 || g_tp_n_embd <= 0) {
        return false;
    }
    if (!g_tp_p2p_probed) {
        g_tp_p2p_probed = true;
        g_tp_p2p_devs[0] = d0;
        g_tp_p2p_devs[1] = d1;
        int c01 = 0, c10 = 0;
        const int p0 = ggml_cuda_info().devices[d0].physical_device;
        const int p1 = ggml_cuda_info().devices[d1].physical_device;
        if (hipDeviceCanAccessPeer(&c01, p0, p1) == hipSuccess &&
            hipDeviceCanAccessPeer(&c10, p1, p0) == hipSuccess && c01 && c10) {
            ggml_cuda_set_device(d0);
            hipError_t e0 = hipDeviceEnablePeerAccess(p1, 0);
            if (e0 == hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); e0 = hipSuccess; }
            ggml_cuda_set_device(d1);
            hipError_t e1 = hipDeviceEnablePeerAccess(p0, 0);
            if (e1 == hipErrorPeerAccessAlreadyEnabled) { (void) hipGetLastError(); e1 = hipSuccess; }
            if (e0 == hipSuccess && e1 == hipSuccess) {
                g_tp_p2p_ok = true;
                fprintf(stderr, "[tp-peer] direct HIP P2P enabled between ROCm%d and ROCm%d\n", d0, d1);
            } else {
                (void) hipGetLastError();
            }
        }
    }
    if (!g_tp_p2p_ok) {
        ggml_cuda_set_device(dev_idx);
        return false;
    }
    const size_t pay_bytes = (size_t) (2 * GGML_CUDA_TP_P2P_DEC_MAX_TOK * g_tp_n_embd) * sizeof(float);
    const size_t seq_bytes = GGML_CUDA_TP_P2P_DEC_MAX_TOK * sizeof(uint32_t);
    const int devs[2] = {d0, d1};
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(devs[r]);
        if (!g_tp_p2p_dec_pay[r] &&
            hipExtMallocWithFlags(&g_tp_p2p_dec_pay[r], pay_bytes, hipDeviceMallocUncached) != hipSuccess) {
            (void) hipGetLastError();
            ggml_cuda_set_device(dev_idx);
            return false;
        }
        if (!g_tp_p2p_dec_seq[r]) {
            if (hipExtMallocWithFlags((void **) &g_tp_p2p_dec_seq[r], seq_bytes, hipDeviceMallocUncached) != hipSuccess) {
                (void) hipGetLastError();
                ggml_cuda_set_device(dev_idx);
                return false;
            }
            (void) cudaMemset(g_tp_p2p_dec_seq[r], 0, seq_bytes);
        }
        if (!g_tp_p2p_dec_mine[r]) {
            if (cudaMalloc(&g_tp_p2p_dec_mine[r], seq_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                ggml_cuda_set_device(dev_idx);
                return false;
            }
            (void) cudaMemset(g_tp_p2p_dec_mine[r], 0, seq_bytes);
        }
    }
    g_tp_p2p_dec_embd = g_tp_n_embd;
    g_tp_p2p_dec_ready.store(true, std::memory_order_release);
    fprintf(stderr, "[tp-peer] direct HIP P2P decode AllReduce active (ROCm%d <-> ROCm%d, %.2f MiB/GPU)\n",
            d0, d1, (double) (pay_bytes + 2 * seq_bytes) / (1024.0 * 1024.0));
    ggml_cuda_set_device(dev_idx);
    return true;
#else
    (void) dev_idx;
    return false;
#endif
}

static uint64_t tp_wall_clock_khz(int dev) {
#if defined(GGML_USE_HIP)
    static std::atomic<uint64_t> cached[GGML_CUDA_MAX_DEVICES] = {};
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
        uint64_t v = cached[dev].load(std::memory_order_relaxed);
        if (v > 0) {
            return v;
        }
        int khz = 0;
        const int phys = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].physical_device : dev;
        if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, phys) == hipSuccess && khz > 0) {
            v = (uint64_t) khz;
        } else {
            (void) hipGetLastError();
            v = 100000ull; // fallback: 100 MHz
        }
        cached[dev].store(v, std::memory_order_relaxed);
        return v;
    }
    return 100000ull;
#else
    GGML_UNUSED(dev);
    return 1000000ull; // globaltimer is 1 GHz on CUDA
#endif
}

static bool tp_time_enabled() {
    static const bool on = getenv("GGML_TP_TIME") && atoi(getenv("GGML_TP_TIME")) != 0;
    return on;
}

static void tp_maybe_report_spin_stats() {
    if (!tp_time_enabled() || !g_tp_mem) {
        return;
    }
    static std::mutex rep_mu;
    static unsigned long long last_cnt[2] = {0, 0};
    static unsigned long long last_w[2]   = {0, 0};
    static unsigned long long last_s[2]   = {0, 0};
    static unsigned long long last_a[2]   = {0, 0};
    static unsigned long long last_t[2]   = {0, 0};
    static const unsigned long long stride = getenv("GGML_TP_TIME_N") ? (unsigned long long) std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96ull;
    std::lock_guard<std::mutex> lk(rep_mu);
    volatile tp_hdr * h = tp_hdr_ptr();
    for (int r = 0; r < 2; ++r) {
        const unsigned long long c = h->spin_count[r];
        if (c - last_cnt[r] >= stride) {
            const unsigned long long dc = c - last_cnt[r];
            const unsigned long long dw = h->spin_write_ticks[r] - last_w[r];
            const unsigned long long ds = h->spin_wait_ticks[r]  - last_s[r];
            const unsigned long long da = h->spin_add_ticks[r]   - last_a[r];
            const unsigned long long dt = h->spin_total_ticks[r] - last_t[r];
            last_cnt[r] = c;
            last_w[r]   = h->spin_write_ticks[r];
            last_s[r]   = h->spin_wait_ticks[r];
            last_a[r]   = h->spin_add_ticks[r];
            last_t[r]   = h->spin_total_ticks[r];
            const int dev_r = g_tp_rank_dev[r].load(std::memory_order_relaxed);
            const double ticks_per_us = (double) tp_wall_clock_khz(dev_r) / 1000.0;
            const double inv = 1.0 / ((double) dc * ticks_per_us);
            fprintf(stderr, "tp spin: rank %d  n=%llu  write %.2f us, spin %.2f us, add %.2f us, total %.2f us\n",
                    r, dc, dw * inv, ds * inv, da * inv, dt * inv);
        }
    }
}

bool ggml_backend_cuda_tp_check(char * msg, size_t n) {
    if (!g_tp_mem) {
        return true;
    }
    tp_maybe_report_spin_stats();
    const volatile tp_hdr * h = tp_hdr_ptr();
    if (h->err == 0) {
        return true;
    }
    snprintf(msg, n, "tensor-parallel exchange: a wait ran out of time on rank %d, row %d (its seq %u, the peer's %u)",
             (int) h->rank, (int) h->row, (unsigned) h->mine, (unsigned) h->peer);
    return false;
}

uint32_t ggml_backend_cuda_tp_seq(int rank, int row) {
    if (!g_tp_mem || rank < 0 || rank > 1 || row < 0 || row >= g_tp_n_max) {
        return 0;
    }
    return ((volatile uint32_t *) tp_seq_ptr())[rank * g_tp_n_max + row];
}

static uint64_t tp_now_us() {
    using namespace std::chrono;
    return (uint64_t) duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

static uint64_t tp_now_ms() {
    return tp_now_us() / 1000ull;
}

static uint64_t tp_timeout_ms() {
    const char * env = getenv("GGML_TP_TIMEOUT_MS");
    return env ? (uint64_t) atoll(env) : 120000ull;
}

#if defined(GGML_USE_HIP)
typedef float    tp_f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t tp_u32x4 __attribute__((ext_vector_type(4)));
#endif

static __global__ void tp_f32_to_f16_kernel(
        const float * __restrict__ src,
        half        * __restrict__ dst,
        const int n_embd) {
    const int r = blockIdx.x;
    const float4 * s4 = (const float4 *) (src + (size_t) r * n_embd);
    uint4        * d4 = (uint4 *)        (dst + (size_t) r * n_embd);
    const int n8 = n_embd / 8;
    for (int j = threadIdx.x; j < n8; j += blockDim.x) {
        const float4 a = s4[j * 2 + 0];
        const float4 b = s4[j * 2 + 1];
        half2 h0 = __floats2half2_rn(a.x, a.y);
        half2 h1 = __floats2half2_rn(a.z, a.w);
        half2 h2 = __floats2half2_rn(b.x, b.y);
        half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 pack;
        pack.x = *(uint32_t *) &h0;
        pack.y = *(uint32_t *) &h1;
        pack.z = *(uint32_t *) &h2;
        pack.w = *(uint32_t *) &h3;
        d4[j] = pack;
    }
}

template <bool use_fp16>
static __global__ void tp_eager_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const void  * __restrict__ peer_raw,
        const int n_embd,
        const int row0,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        const half * peer_row = (const half *) peer_raw + (size_t) r * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_row) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_row)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_row = (const float *) peer_raw + (size_t) r * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) peer_row) + j);
                a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
#else
                const float4 p = ((const float4 *) peer_row)[j];
                a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
#endif
            }
            ((float4 *) out_row)[j] = a;
        }
    }
}

// ---- Eager (host-wait) kernels: used on first uncaptured warmup pass (avoids rocBLAS lazy loader deadlock)
// and on large prefill chunks (> capture limit). Vectorized 16B nontemporal transfers.
template <bool use_fp16>
static __global__ void tp_publish_kernel(
        const float * __restrict__ self,
        uint32_t    * seq,
        void        * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_mine;
    if (tid == 0) {
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
    }
}

template <bool use_fp16>
static __global__ void tp_add_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const uint32_t * seq,
        const void     * pay_raw,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const int ok) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;
    const float * src_row = self + (size_t) row * n_embd;
    float       * out_row = dst  + (size_t) row * n_embd;
    if (!ok) {
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) out_row)[j] = ((const float4 *) src_row)[j];
        }
        return;
    }
    const uint32_t mine   = ((const volatile uint32_t *) seq)[self_idx * n_max + r];
    const int      parity = (int) (mine & 1);
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
            uint4 pack = {v[0], v[1], v[2], v[3]};
#else
            const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
            half2 h0, h1, h2, h3;
            *(uint32_t *) &h0 = pack.x;
            *(uint32_t *) &h1 = pack.y;
            *(uint32_t *) &h2 = pack.z;
            *(uint32_t *) &h3 = pack.w;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
            b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            const tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            const tp_f32x4 b = __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            ((tp_f32x4 *) out_row)[j] = a + b;
#else
            const float4 a = ((const float4 *) src_row)[j];
            const float4 b = ((const float4 *) peer_pay)[j];
            ((float4 *) out_row)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
#endif
        }
    }
}

// ---- Fused capture-safe GPU-spin kernel: runs inside captured HIP/CUDA graphs (zero host sync).
// All Tensile/rocBLAS modules were pre-loaded during eager warmup before capture.
static __device__ __forceinline__ uint64_t tp_gpu_clock() {
#if defined(GGML_USE_HIP)
    return (uint64_t) wall_clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (uint64_t) t;
#endif
}

template <bool use_fp16, bool record_time>
static __global__ void tp_exchange_spin_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_max,
        const int row0,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int r   = blockIdx.x;
    const int row = row0 + r;
    const int tid = threadIdx.x;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0 && r == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    if (tid == 0) {
#if defined(GGML_USE_HIP)
        s_mine = __hip_atomic_load(&seq[self_idx * n_max + r], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
#else
        s_mine = ((volatile uint32_t *) seq)[self_idx * n_max + r] + 1;
#endif
        s_ok   = 1;
    }
    __syncthreads();
    const uint32_t mine   = s_mine;
    const int      parity = (int) (mine & 1);

    const float * src_row = self + (size_t) row * n_embd;
    if constexpr (use_fp16) {
        half * my_pay = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            const float4 a = ((const float4 *) src_row)[j * 2 + 0];
            const float4 b = ((const float4 *) src_row)[j * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) my_pay)[j] = pack;
        }
    } else {
        float * my_pay = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
            ((float4 *) my_pay)[j] = ((const float4 *) src_row)[j];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence_system();
#if defined(GGML_USE_HIP)
        __hip_atomic_store(&seq[self_idx * n_max + r], mine, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        ((volatile uint32_t *) seq)[self_idx * n_max + r] = mine;
        __threadfence_system();
#endif
        if constexpr (record_time) {
            if (r == 0) {
                t_after_write = tp_gpu_clock();
            }
        }
        uint32_t * peer_seq_p = &seq[(1 - self_idx) * n_max + r];
        const uint64_t t0 = tp_gpu_clock();
        uint32_t peer = 0;
        uint32_t iters = 0;
#if defined(GGML_USE_HIP)
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
#else
        if (*(volatile uint32_t *) &hdr->err != 0u) {
            s_ok = 0;
        }
#endif
        while (s_ok) {
#if defined(GGML_USE_HIP)
            peer = __hip_atomic_load(peer_seq_p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            peer = *(volatile uint32_t *) peer_seq_p;
#endif
            if ((int32_t) (peer - mine) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = row;
                        hdr->mine = mine;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
        __threadfence_system();
        if constexpr (record_time) {
            if (r == 0) {
                t_after_spin = tp_gpu_clock();
            }
        }
    }
    __syncthreads();

    float * out_row = dst + (size_t) row * n_embd;
    const int ok = s_ok;
    if constexpr (use_fp16) {
        const half * peer_pay = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n8 = n_embd / 8;
        for (int j = tid; j < n8; j += blockDim.x) {
            float4 a = ((const float4 *) src_row)[j * 2 + 0];
            float4 b = ((const float4 *) src_row)[j * 2 + 1];
            if (ok) {
#if defined(GGML_USE_HIP)
                const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay) + j);
                uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                const uint4 pack = ((const uint4 *) peer_pay)[j];
#endif
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pack.x;
                *(uint32_t *) &h1 = pack.y;
                *(uint32_t *) &h2 = pack.z;
                *(uint32_t *) &h3 = pack.w;
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            ((float4 *) out_row)[j * 2 + 0] = a;
            ((float4 *) out_row)[j * 2 + 1] = b;
        }
    } else {
        const float * peer_pay = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + r) * n_embd;
        const int n4 = n_embd / 4;
        for (int j = tid; j < n4; j += blockDim.x) {
#if defined(GGML_USE_HIP)
            tp_f32x4 a = ((const tp_f32x4 *) src_row)[j];
            if (ok) {
                a += __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay) + j);
            }
            ((tp_f32x4 *) out_row)[j] = a;
#else
            float4 a = ((const float4 *) src_row)[j];
            if (ok) {
                const float4 b = ((const float4 *) peer_pay)[j];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
            }
            ((float4 *) out_row)[j] = a;
#endif
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0 && r == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

// F2.3: Vectorized 8-lane/block (float4 load, 32-bit packed q8 store) Q8_0 prefill quantizer
static __global__ void tp_f32_to_q8_0_kernel(
        const float * __restrict__ src,
        void        * __restrict__ dst_raw,
        const int n_embd,
        const int scales_bytes) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int n_grps = blockDim.x >> 3;
    const int nb_row = n_embd >> 5;

    const float4 * srow4 = (const float4 *) (src + (size_t) r * n_embd);
    half         * dout  = (half *) dst_raw + (size_t) r * nb_row;
    uint32_t     * qout4 = (uint32_t *) ((char *) dst_raw + scales_bytes + (size_t) r * n_embd);

    for (int b = grp; b < nb_row; b += n_grps) {
        const float4 v = srow4[b * 8 + sub];
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = warp_reduce_max<8>(amax);
        const float d  = amax / 127.0f;
        const float id = amax == 0.0f ? 0.0f : 127.0f / amax;
        if (sub == 0) {
            dout[b] = __float2half(d);
        }
        const uint32_t q0 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.x * id));
        const uint32_t q1 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.y * id));
        const uint32_t q2 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.z * id));
        const uint32_t q3 = (uint8_t) (int8_t) (amax == 0.0f ? 0 : __float2int_rn(v.w * id));
        qout4[b * 8 + sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

// F2.3: Vectorized 8-lane/block (float4 load/store, 32-bit packed q8 load) Q8_0 prefill adder
static __global__ void tp_eager_add_q8_0_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        const void  * __restrict__ q8_in,
        const int n_embd,
        const int scales_bytes,
        const int row0,
        const int ok) {
    const int r = blockIdx.x;
    const int row = row0 + r;
    const float * srow = self + (size_t) row * n_embd;
    float       * orow = dst  + (size_t) row * n_embd;
    if (!ok) {
        const int n4 = n_embd >> 2;
        for (int j = threadIdx.x; j < n4; j += blockDim.x) {
            ((float4 *) orow)[j] = ((const float4 *) srow)[j];
        }
        return;
    }
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    const int n_grps = blockDim.x >> 3;
    const int nb_row = n_embd >> 5;

    const half     * din  = (const half *) q8_in + (size_t) r * nb_row;
    const uint32_t * qin4 = (const uint32_t *) ((const char *) q8_in + scales_bytes + (size_t) r * n_embd);
    const float4   * s4p  = (const float4 *) srow;
    float4         * o4p  = (float4 *) orow;

    for (int b = grp; b < nb_row; b += n_grps) {
        const float scale = __half2float(din[b]);
        const int idx4 = b * 8 + sub;
        const uint32_t q4 = qin4[idx4];
        const float4 s4 = s4p[idx4];
        float4 o4;
        o4.x = s4.x + scale * (float) (int8_t) (q4      );
        o4.y = s4.y + scale * (float) (int8_t) (q4 >>  8);
        o4.z = s4.z + scale * (float) (int8_t) (q4 >> 16);
        o4.w = s4.w + scale * (float) (int8_t) (q4 >> 24);
        o4p[idx4] = o4;
    }
}

template <bool use_fp16, bool record_time, int MAX_CHUNK>
static __global__ void tp_exchange_spin_1blk_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_tokens,
        const int n_max,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int tid = threadIdx.x;
    const int n_tot = n_tokens * n_embd;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine[GGML_CUDA_TP_P2P_DEC_MAX_TOK];
    __shared__ int      s_ok;
    if (tid < n_tokens) {
#if defined(GGML_USE_HIP)
        s_mine[tid] = __hip_atomic_load(&seq[self_idx * n_max + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
#else
        s_mine[tid] = ((volatile uint32_t *) seq)[self_idx * n_max + tid] + 1;
#endif
    }
    if (tid == 0) {
        s_ok = 1;
    }
    __syncthreads();

    float4 reg_a[MAX_CHUNK];
    float4 reg_b[MAX_CHUNK];

    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                const int row    = j / n8_row;
                const int col    = j - row * n8_row;
                const int parity = (int) (s_mine[row] & 1u);
                half * my_pay_row = (half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd;
                const float4 a = ((const float4 *) self)[j * 2 + 0];
                const float4 b = ((const float4 *) self)[j * 2 + 1];
                reg_a[k] = a;
                reg_b[k] = b;
                half2 h0 = __floats2half2_rn(a.x, a.y);
                half2 h1 = __floats2half2_rn(a.z, a.w);
                half2 h2 = __floats2half2_rn(b.x, b.y);
                half2 h3 = __floats2half2_rn(b.z, b.w);
                uint4 pack;
                pack.x = *(uint32_t *) &h0;
                pack.y = *(uint32_t *) &h1;
                pack.z = *(uint32_t *) &h2;
                pack.w = *(uint32_t *) &h3;
                ((uint4 *) my_pay_row)[col] = pack;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                const int row    = j / n4_row;
                const int col    = j - row * n4_row;
                const int parity = (int) (s_mine[row] & 1u);
                float * my_pay_row = (float *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd;
                const float4 a = ((const float4 *) self)[j];
                reg_a[k] = a;
                ((float4 *) my_pay_row)[col] = a;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    // F2.3 (2P.4b): publish all per-row seq flags (1 cache line, compatible with qwen4_hc_tp_stage),
    // then spin with ONLY tid == 0 (cuts system-scope PCIe acquire polling traffic by n_tokens x).
    if (tid < n_tokens) {
        const uint32_t mine_r = s_mine[tid];
        uint32_t * my_seq_r   = &seq[self_idx * n_max + tid];
#if defined(GGML_USE_HIP)
        __hip_atomic_store(my_seq_r, mine_r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *(volatile uint32_t *) my_seq_r = mine_r;
#endif
    }
#if !defined(GGML_USE_HIP)
    if (tid == 0) {
        __threadfence_system();
    }
#endif
    if (tid == 0) {
        if constexpr (record_time) {
            t_after_write = tp_gpu_clock();
        }
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        int next_r = 0;
#if defined(GGML_USE_HIP)
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
#else
        if (*(volatile uint32_t *) &hdr->err != 0u) {
            s_ok = 0;
        }
#endif
        while (s_ok && next_r < n_tokens) {
            uint32_t * peer_seq_r = &seq[(1 - self_idx) * n_max + next_r];
            const uint32_t mine_r = s_mine[next_r];
#if defined(GGML_USE_HIP)
            const uint32_t peer = __hip_atomic_load(peer_seq_r, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const uint32_t peer = *(volatile uint32_t *) peer_seq_r;
#endif
            if ((int32_t) (peer - mine_r) >= 0) {
                ++next_r;
                continue;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = next_r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
    __syncthreads();
    if constexpr (record_time) {
        if (tid == 0) {
            t_after_spin = tp_gpu_clock();
        }
    }

    const int ok = s_ok;
    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                float4 a = reg_a[k];
                float4 b = reg_b[k];
                if (ok) {
                    const int row    = j / n8_row;
                    const int col    = j - row * n8_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const half * peer_pay_row = (const half *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd;
#if defined(GGML_USE_HIP)
                    const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) peer_pay_row) + col);
                    uint4 pack = {v[0], v[1], v[2], v[3]};
#else
                    const uint4 pack = ((const uint4 *) peer_pay_row)[col];
#endif
                    half2 h0, h1, h2, h3;
                    *(uint32_t *) &h0 = pack.x;
                    *(uint32_t *) &h1 = pack.y;
                    *(uint32_t *) &h2 = pack.z;
                    *(uint32_t *) &h3 = pack.w;
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2);
                    const float2 f3 = __half22float2(h3);
                    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
                }
                ((float4 *) dst)[j * 2 + 0] = a;
                ((float4 *) dst)[j * 2 + 1] = b;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                float4 a = reg_a[k];
                if (ok) {
                    const int row    = j / n4_row;
                    const int col    = j - row * n4_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const float * peer_pay_row = (const float *) pay_raw + ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd;
#if defined(GGML_USE_HIP)
                    const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) peer_pay_row) + col);
                    a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
#else
                    const float4 p = ((const float4 *) peer_pay_row)[col];
                    a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w;
#endif
                }
                ((float4 *) dst)[j] = a;
            }
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

#if defined(GGML_USE_HIP)
// Direct HIP P2P decode AllReduce: each GPU pushes its FP16/F32 payload + seq directly into the peer's
// local VRAM over PCIe BAR1, then spins on and reads from its OWN local VRAM (0 host DDR4 hops, 0 PCIe spin polls).
template <bool use_fp16, bool record_time, int MAX_CHUNK>
static __global__ void tp_exchange_spin_1blk_p2p_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * my_mine,
        uint32_t    * my_recv_seq,
        uint32_t    * peer_recv_seq,
        const void  * my_recv_pay,
        void        * peer_recv_pay,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_tokens,
        const int self_idx,
        const uint64_t wait_ticks) {
    const int tid = threadIdx.x;
    const int n_tot = n_tokens * n_embd;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine[GGML_CUDA_TP_P2P_DEC_MAX_TOK];
    __shared__ int      s_ok;
    if (tid < n_tokens) {
        const uint32_t next_v = my_mine[tid] + 1u;
        my_mine[tid] = next_v;
        s_mine[tid]  = next_v;
    }
    if (tid == 0) {
        s_ok = 1;
    }
    __syncthreads();

    float4 reg_a[MAX_CHUNK];
    float4 reg_b[MAX_CHUNK];

    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                const int row    = j / n8_row;
                const int col    = j - row * n8_row;
                const int parity = (int) (s_mine[row] & 1u);
                half * peer_pay_row = (half *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + row) * n_embd;
                const float4 a = ((const float4 *) self)[j * 2 + 0];
                const float4 b = ((const float4 *) self)[j * 2 + 1];
                reg_a[k] = a;
                reg_b[k] = b;
                half2 h0 = __floats2half2_rn(a.x, a.y);
                half2 h1 = __floats2half2_rn(a.z, a.w);
                half2 h2 = __floats2half2_rn(b.x, b.y);
                half2 h3 = __floats2half2_rn(b.z, b.w);
                uint4 pack;
                pack.x = *(uint32_t *) &h0;
                pack.y = *(uint32_t *) &h1;
                pack.z = *(uint32_t *) &h2;
                pack.w = *(uint32_t *) &h3;
                ((uint4 *) peer_pay_row)[col] = pack;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                const int row    = j / n4_row;
                const int col    = j - row * n4_row;
                const int parity = (int) (s_mine[row] & 1u);
                float * peer_pay_row = (float *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + row) * n_embd;
                const float4 a = ((const float4 *) self)[j];
                reg_a[k] = a;
                ((float4 *) peer_pay_row)[col] = a;
            }
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid < n_tokens) {
        __hip_atomic_store(&peer_recv_seq[tid], s_mine[tid], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid == 0) {
        if constexpr (record_time) {
            t_after_write = tp_gpu_clock();
        }
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        int next_r = 0;
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok && next_r < n_tokens) {
            const uint32_t mine_r = s_mine[next_r];
            const uint32_t peer = __hip_atomic_load(&my_recv_seq[next_r], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine_r) >= 0) {
                ++next_r;
                continue;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = next_r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    if constexpr (record_time) {
        if (tid == 0) {
            t_after_spin = tp_gpu_clock();
        }
    }

    const int ok = s_ok;
    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const int n8     = n_tot >> 3;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n8) {
                float4 a = reg_a[k];
                float4 b = reg_b[k];
                if (ok) {
                    const int row    = j / n8_row;
                    const int col    = j - row * n8_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const half * local_pay_row = (const half *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + row) * n_embd;
                    const tp_u32x4 v = __builtin_nontemporal_load(((const tp_u32x4 *) local_pay_row) + col);
                    uint4 pack = {v[0], v[1], v[2], v[3]};
                    half2 h0, h1, h2, h3;
                    *(uint32_t *) &h0 = pack.x;
                    *(uint32_t *) &h1 = pack.y;
                    *(uint32_t *) &h2 = pack.z;
                    *(uint32_t *) &h3 = pack.w;
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2);
                    const float2 f3 = __half22float2(h3);
                    a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                    b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
                }
                ((float4 *) dst)[j * 2 + 0] = a;
                ((float4 *) dst)[j * 2 + 1] = b;
            }
        }
    } else {
        const int n4_row = n_embd >> 2;
        const int n4     = n_tot >> 2;
#pragma unroll
        for (int k = 0; k < MAX_CHUNK; ++k) {
            const int j = tid + k * 1024;
            if (j < n4) {
                float4 a = reg_a[k];
                if (ok) {
                    const int row    = j / n4_row;
                    const int col    = j - row * n4_row;
                    const int parity = (int) (s_mine[row] & 1u);
                    const float * local_pay_row = (const float *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + row) * n_embd;
                    const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) local_pay_row) + col);
                    a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
                }
                ((float4 *) dst)[j] = a;
            }
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

// Pass 3C: Fused direct HIP P2P decode AllReduce + RMS_NORM + MUL(norm_w) (+ optional Q8_1 quantize)
// Uses identical wire format & per-row seq protocol to tp_exchange_spin_1blk_p2p_kernel (FP16 or F32).
// Grid = n_tokens blocks (1 block per token, 100% parallel across CUs), 256 threads/block (8 warps);
// each warp processes K = n_embd / 256 Q8_1 blocks of 32 lanes (e.g. K=3 for n_embd=768).
template <bool use_fp16, int K_BLKS>
static __global__ void __launch_bounds__(256)
tp_exchange_p2p_rms_norm_mul_q8_kernel(
        const float * __restrict__ self,
        const float * __restrict__ norm_w,
        float       * __restrict__ mul_dst,
        block_q8_1  * __restrict__ q8_out,
        uint32_t    * my_mine,
        uint32_t    * my_recv_seq,
        uint32_t    * peer_recv_seq,
        const void  * my_recv_pay,
        void        * peer_recv_pay,
        tp_hdr      * hdr,
        const int n_embd,
        const int pad_blks,
        const int n_tokens,
        const int self_idx,
        const float eps,
        const uint64_t wait_ticks) {
    const int r    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    (void) n_tokens;

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    __shared__ float    s_sq[8];
    __shared__ float    s_inv_rms;

    if (tid == 0) {
        const uint32_t next_v = my_mine[r] + 1u;
        my_mine[r] = next_v;
        s_mine     = next_v;
        s_ok       = 1;
    }
    __syncthreads();

    const uint32_t mine_r = s_mine;
    const int      parity = (int) (mine_r & 1u);
    const float * self_row = self + (size_t) r * n_embd;

    // Phase 1: Push row r of self -> peer_recv_pay over PCIe BAR1
    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        half * peer_pay_row = (half *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + r) * n_embd;
        for (int col = tid; col < n8_row; col += 256) {
            const float4 a = ((const float4 *) self_row)[col * 2 + 0];
            const float4 b = ((const float4 *) self_row)[col * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) peer_pay_row)[col] = pack;
        }
    } else {
        const int n4_row = n_embd >> 2;
        float * peer_pay_row = (float *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + r) * n_embd;
        for (int col = tid; col < n4_row; col += 256) {
            ((float4 *) peer_pay_row)[col] = ((const float4 *) self_row)[col];
        }
    }
    __threadfence_system();
    __syncthreads();

    // Preload norm_w while BAR1 publish & spin proceed
    float nw[K_BLKS];
#pragma unroll
    for (int k = 0; k < K_BLKS; ++k) {
        nw[k] = norm_w[(warp + k * 8) * 32 + lane];
    }

    // Phase 2: Publish peer_recv_seq[r] and spin on local uncached my_recv_seq[r]
    if (tid == 0) {
        __hip_atomic_store(&peer_recv_seq[r], mine_r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok) {
            const uint32_t peer = __hip_atomic_load(&my_recv_seq[r], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine_r) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // Phase 3: Fused add + RMSNorm + mul(norm_w) + optional Q8_1 quantize for row r
    const int ok = s_ok;
    const int n_blks = K_BLKS * 8;
    const float inv_n = 1.0f / (float) n_embd;

    float v[K_BLKS];
    float sq = 0.0f;
    if constexpr (use_fp16) {
        const half * local_pay_row = (const half *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + r) * n_embd;
#pragma unroll
        for (int k = 0; k < K_BLKS; ++k) {
            const int col = (warp + k * 8) * 32 + lane;
            float val = self_row[col];
            if (ok) {
                val += __half2float(local_pay_row[col]);
            }
            v[k] = val;
            sq = fmaf(val, val, sq);
        }
    } else {
        const float * local_pay_row = (const float *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + r) * n_embd;
#pragma unroll
        for (int k = 0; k < K_BLKS; ++k) {
            const int col = (warp + k * 8) * 32 + lane;
            float val = self_row[col];
            if (ok) {
                val += local_pay_row[col];
            }
            v[k] = val;
            sq = fmaf(val, val, sq);
        }
    }
    sq = warp_reduce_sum<32>(sq);
    if (lane == 0) {
        s_sq[warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7];
        s_inv_rms = rsqrtf(tot * inv_n + eps);
    }
    __syncthreads();

    const float sc = s_inv_rms;
    float * out_row = mul_dst + (size_t) r * n_embd;
    block_q8_1 * q8_row = q8_out ? (q8_out + (size_t) r * pad_blks) : nullptr;
#pragma unroll
    for (int k = 0; k < K_BLKS; ++k) {
        const int blk = warp + k * 8;
        const int col = blk * 32 + lane;
        const float y = (v[k] * sc) * nw[k];
        out_row[col] = y;
        if (q8_row != nullptr) {
            const float amax = warp_reduce_max<32>(fabsf(y));
            const float sum  = warp_reduce_sum<32>(y);
            const float d    = amax / 127.0f;
            q8_row[blk].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(y / d);
            if (lane == 0) {
                q8_row[blk].ds = make_half2(fminf(d, 65504.0f), fminf(fmaxf(sum, -65504.0f), 65504.0f));
            }
        }
    }
    if (q8_row != nullptr) {
        for (int pb = n_blks + warp; pb < pad_blks; pb += 8) {
            q8_row[pb].qs[lane] = 0;
            if (lane == 0) {
                q8_row[pb].ds = make_half2(0.0f, 0.0f);
            }
        }
    }
}

// Pass 3D: Fused direct HIP P2P decode AllReduce + optional add(other_u) + wide-residual write (S=3)
// + 1 or 2 normalized reads + optional Q8_1 quantization (eliminates 72 standalone wres launches on NemoChonk!).
// Grid = n_tokens blocks (1 block per token, 100% parallel across CUs), 256 threads/block.
// Uses identical wire format & per-row seq protocol to tp_exchange_spin_1blk_p2p_kernel (FP16 or F32).
static __device__ __forceinline__ float tp_wres_load_mix_val(const void * mix, const int mix_type, const int idx) {
    if (mix_type == 1) {
        return __half2float(((const half *) mix)[idx]);
    }
    if (mix_type == 2) {
        return __uint_as_float(((uint32_t) ((const uint16_t *) mix)[idx]) << 16);
    }
    return ((const float *) mix)[idx];
}

static __device__ __forceinline__ void tp_wres_store_q8_1_vec4(
        block_q8_1 * __restrict__ dst_q8, const int blk_idx, const int sub, const float4 v) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    float sum  = (v.x + v.y) + (v.z + v.w);
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask, 32));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask, 32);
    }
    const float d = amax / 127.0f;
    int8_t * qs = dst_q8[blk_idx].qs + sub * 4;
    qs[0] = amax == 0.0f ? 0 : (int8_t) roundf(v.x / d);
    qs[1] = amax == 0.0f ? 0 : (int8_t) roundf(v.y / d);
    qs[2] = amax == 0.0f ? 0 : (int8_t) roundf(v.z / d);
    qs[3] = amax == 0.0f ? 0 : (int8_t) roundf(v.w / d);
    if (sub == 0) {
        dst_q8[blk_idx].ds = make_half2(fminf(d, 65504.0f), fminf(fmaxf(sum, -65504.0f), 65504.0f));
    }
}

template <bool use_fp16, bool DUAL, bool ADD_U2, bool HAS_Q8>
static __global__ void __launch_bounds__(256)
tp_exchange_p2p_wres_write_read_s3_vec4_kernel(
        const float * __restrict__ self,
        const float * __restrict__ u2_ptr,
        uint32_t    * my_mine,
        uint32_t    * my_recv_seq,
        uint32_t    * peer_recv_seq,
        const void  * my_recv_pay,
        void        * peer_recv_pay,
        tp_hdr      * hdr,
        const void  * __restrict__ mix,
        const int     mix_type,
        const float * __restrict__ w_write,
        const float * __restrict__ streams_in,
        float       * __restrict__ streams_out,
        const float * __restrict__ rw0,
        const float * __restrict__ nw0,
        float       * __restrict__ dst0,
        const float * __restrict__ rw1,
        const float * __restrict__ nw1,
        float       * __restrict__ dst1,
        block_q8_1  * __restrict__ dst0_q8_1,
        block_q8_1  * __restrict__ dst1_q8_1,
        const int     D4,
        const int     n_tokens,
        const int     self_idx,
        const float   eps0,
        const float   eps1,
        const uint64_t wait_ticks) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_WAVES    = BLOCK_SIZE / WARP_SIZE;
    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;
    const int D    = D4 * 4;
    (void) n_tokens;

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    __shared__ float    s_sum[2 * 32];

    if (tid == 0) {
        const uint32_t next_v = my_mine[t] + 1u;
        my_mine[t] = next_v;
        s_mine     = next_v;
        s_ok       = 1;
    }
    __syncthreads();

    const uint32_t mine_t = s_mine;
    const int      parity = (int) (mine_t & 1u);
    const float4 * self_4 = (const float4 *) (self + (int64_t) t * D);

    // Phase 1: Push row t of self -> peer_recv_pay over PCIe BAR1 (100% parallel across all T blocks)
    if constexpr (use_fp16) {
        const int n8_row = D >> 3;
        half * peer_pay_row = (half *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D;
        for (int col = tid; col < n8_row; col += BLOCK_SIZE) {
            const float4 a = self_4[col * 2 + 0];
            const float4 b = self_4[col * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) peer_pay_row)[col] = pack;
        }
    } else {
        float * peer_pay_row = (float *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D;
        for (int col = tid; col < D4; col += BLOCK_SIZE) {
            ((float4 *) peer_pay_row)[col] = self_4[col];
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store(&peer_recv_seq[t], mine_t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // Load small scalar coefficients while peer BAR1 transfer is in flight!
    const float m00 = tp_wres_load_mix_val(mix, mix_type, 0), m01 = tp_wres_load_mix_val(mix, mix_type, 1), m02 = tp_wres_load_mix_val(mix, mix_type, 2);
    const float m10 = tp_wres_load_mix_val(mix, mix_type, 3), m11 = tp_wres_load_mix_val(mix, mix_type, 4), m12 = tp_wres_load_mix_val(mix, mix_type, 5);
    const float m20 = tp_wres_load_mix_val(mix, mix_type, 6), m21 = tp_wres_load_mix_val(mix, mix_type, 7), m22 = tp_wres_load_mix_val(mix, mix_type, 8);
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float r00 = rw0[0], r01 = rw0[1], r02 = rw0[2];
    const float r10 = DUAL ? rw1[0] : 0.0f;
    const float r11 = DUAL ? rw1[1] : 0.0f;
    const float r12 = DUAL ? rw1[2] : 0.0f;

    // Phase 2: Spin on local uncached my_recv_seq[t]
    if (tid == 0) {
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok) {
            const uint32_t peer = __hip_atomic_load(&my_recv_seq[t], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine_t) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = t;
                        hdr->mine = mine_t;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // Phase 3: Fused (self + peer [+ u2]) -> wide-residual S=3 write -> 1 or 2 RMSNorm + Mul (+ Q8_1) for row t
    const int ok = s_ok;
    const float4 * nw0_4   = (const float4 *) nw0;
    const float4 * nw1_4   = DUAL ? (const float4 *) nw1 : nullptr;
    const float4 * st_in4  = (const float4 *) (streams_in  + (int64_t) t * D * 3);
    float4 *       st_out4 = (float4 *)       (streams_out + (int64_t) t * D * 3);
    const float4 * up2_4   = ADD_U2 ? (const float4 *) (u2_ptr + (int64_t) t * D) : nullptr;
    float4 *       out0_4  = (float4 *)       (dst0        + (int64_t) t * D);
    float4 *       out1_4  = DUAL ? (float4 *) (dst1       + (int64_t) t * D) : nullptr;
    const void * local_pay_row = use_fp16
        ? (const void *) ((const half *)  my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D)
        : (const void *) ((const float *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D);
    typedef uint32_t tp_u32x2 __attribute__((ext_vector_type(2)));

    float sum_sq0 = 0.0f;
    float sum_sq1 = 0.0f;
    float4 v0[3];
    float4 v1[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c4 = tid + j * BLOCK_SIZE;
        if (c4 < D4) {
            const float4 a0 = st_in4[3 * c4 + 0];
            const float4 a1 = st_in4[3 * c4 + 1];
            const float4 a2 = st_in4[3 * c4 + 2];
            float4 u = self_4[c4];
            if (ok) {
                if constexpr (use_fp16) {
                    const tp_u32x2 pv = __builtin_nontemporal_load(((const tp_u32x2 *) local_pay_row) + c4);
                    half2 h0, h1;
                    *(uint32_t *) &h0 = pv[0];
                    *(uint32_t *) &h1 = pv[1];
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    u.x += f0.x; u.y += f0.y; u.z += f1.x; u.w += f1.y;
                } else {
                    const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) local_pay_row) + c4);
                    u.x += p[0]; u.y += p[1]; u.z += p[2]; u.w += p[3];
                }
            }
            if constexpr (ADD_U2) {
                const float4 u2 = up2_4[c4];
                u.x += u2.x; u.y += u2.y; u.z += u2.z; u.w += u2.w;
            }

            float4 d0, d1, d2;
            d0.x = fmaf(m00, a0.x, fmaf(m01, a0.y, fmaf(m02, a0.z, ww0 * u.x)));
            d0.y = fmaf(m10, a0.x, fmaf(m11, a0.y, fmaf(m12, a0.z, ww1 * u.x)));
            d0.z = fmaf(m20, a0.x, fmaf(m21, a0.y, fmaf(m22, a0.z, ww2 * u.x)));

            d0.w = fmaf(m00, a0.w, fmaf(m01, a1.x, fmaf(m02, a1.y, ww0 * u.y)));
            d1.x = fmaf(m10, a0.w, fmaf(m11, a1.x, fmaf(m12, a1.y, ww1 * u.y)));
            d1.y = fmaf(m20, a0.w, fmaf(m21, a1.x, fmaf(m22, a1.y, ww2 * u.y)));

            d1.z = fmaf(m00, a1.z, fmaf(m01, a1.w, fmaf(m02, a2.x, ww0 * u.z)));
            d1.w = fmaf(m10, a1.z, fmaf(m11, a1.w, fmaf(m12, a2.x, ww1 * u.z)));
            d2.x = fmaf(m20, a1.z, fmaf(m21, a1.w, fmaf(m22, a2.x, ww2 * u.z)));

            d2.y = fmaf(m00, a2.y, fmaf(m01, a2.z, fmaf(m02, a2.w, ww0 * u.w)));
            d2.z = fmaf(m10, a2.y, fmaf(m11, a2.z, fmaf(m12, a2.w, ww1 * u.w)));
            d2.w = fmaf(m20, a2.y, fmaf(m21, a2.z, fmaf(m22, a2.w, ww2 * u.w)));

            st_out4[3 * c4 + 0] = d0;
            st_out4[3 * c4 + 1] = d1;
            st_out4[3 * c4 + 2] = d2;

            float4 o0;
            o0.x = fmaf(r00, d0.x, fmaf(r01, d0.y, r02 * d0.z));
            o0.y = fmaf(r00, d0.w, fmaf(r01, d1.x, r02 * d1.y));
            o0.z = fmaf(r00, d1.z, fmaf(r01, d1.w, r02 * d2.x));
            o0.w = fmaf(r00, d2.y, fmaf(r01, d2.z, r02 * d2.w));
            v0[j] = o0;
            sum_sq0 = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o0.z, o0.z, fmaf(o0.w, o0.w, sum_sq0))));

            if constexpr (DUAL) {
                float4 o1;
                o1.x = fmaf(r10, d0.x, fmaf(r11, d0.y, r12 * d0.z));
                o1.y = fmaf(r10, d0.w, fmaf(r11, d1.x, r12 * d1.y));
                o1.z = fmaf(r10, d1.z, fmaf(r11, d1.w, r12 * d2.x));
                o1.w = fmaf(r10, d2.y, fmaf(r11, d2.z, r12 * d2.w));
                v1[j] = o1;
                sum_sq1 = fmaf(o1.x, o1.x, fmaf(o1.y, o1.y, fmaf(o1.z, o1.z, fmaf(o1.w, o1.w, sum_sq1))));
            }
        }
    }

    sum_sq0 = warp_reduce_sum(sum_sq0);
    if constexpr (DUAL) {
        sum_sq1 = warp_reduce_sum(sum_sq1);
    }
    if (lane == 0) {
        s_sum[wave] = sum_sq0;
        if constexpr (DUAL) {
            s_sum[32 + wave] = sum_sq1;
        }
    }
    ggml_lds_barrier();
    float red0 = lane < N_WAVES ? s_sum[lane] : 0.0f;
    sum_sq0 = warp_reduce_sum(red0);
    float inv0 = rsqrtf(sum_sq0 / (float) D + eps0);
    float inv1 = 0.0f;
    if constexpr (DUAL) {
        float red1 = lane < N_WAVES ? s_sum[32 + lane] : 0.0f;
        sum_sq1 = warp_reduce_sum(red1);
        inv1 = rsqrtf(sum_sq1 / (float) D + eps1);
    }

    block_q8_1 * q8_0_row = HAS_Q8 && dst0_q8_1 ? (dst0_q8_1 + (int64_t) t * (D >> 5)) : nullptr;
    block_q8_1 * q8_1_row = (HAS_Q8 && DUAL && dst1_q8_1) ? (dst1_q8_1 + (int64_t) t * (D >> 5)) : nullptr;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int c4 = tid + j * BLOCK_SIZE;
        if (c4 < D4) {
            const float4 n0 = nw0_4[c4];
            float4 o0;
            o0.x = v0[j].x * inv0 * n0.x;
            o0.y = v0[j].y * inv0 * n0.y;
            o0.z = v0[j].z * inv0 * n0.z;
            o0.w = v0[j].w * inv0 * n0.w;
            out0_4[c4] = o0;
            if constexpr (HAS_Q8) {
                if (q8_0_row) {
                    tp_wres_store_q8_1_vec4(q8_0_row, c4 >> 3, c4 & 7, o0);
                }
            }
            if constexpr (DUAL) {
                const float4 n1 = nw1_4[c4];
                float4 o1;
                o1.x = v1[j].x * inv1 * n1.x;
                o1.y = v1[j].y * inv1 * n1.y;
                o1.z = v1[j].z * inv1 * n1.z;
                o1.w = v1[j].w * inv1 * n1.w;
                out1_4[c4] = o1;
                if constexpr (HAS_Q8) {
                    if (q8_1_row) {
                        tp_wres_store_q8_1_vec4(q8_1_row, c4 >> 3, c4 & 7, o1);
                    }
                }
            }
        }
    }
}

// Multi-block direct HIP P2P decode AllReduce (<<<n_tokens, 256>>>) for wide embeddings / larger decode T
// where single-block MAX_CHUNK <= 5 would overflow (e.g. Muse-Glimmer n_embd=6656 at T=7..16).
// 100% wire-compatible with tp_exchange_spin_1blk_p2p_kernel (same per-row my_mine / seq / parity*32+t layout).
template <bool use_fp16>
static __global__ void __launch_bounds__(256)
tp_exchange_spin_multiblk_p2p_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * my_mine,
        uint32_t    * my_recv_seq,
        uint32_t    * peer_recv_seq,
        const void  * my_recv_pay,
        void        * peer_recv_pay,
        tp_hdr      * hdr,
        const int     n_embd,
        const int     n_tokens,
        const int     self_idx,
        const uint64_t wait_ticks) {
    constexpr int BLOCK_SIZE = 256;
    const int t   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    (void) n_tokens;

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;

    if (tid == 0) {
        const uint32_t next_v = my_mine[t] + 1u;
        my_mine[t] = next_v;
        s_mine     = next_v;
        s_ok       = 1;
    }
    __syncthreads();

    const uint32_t mine_t = s_mine;
    const int      parity = (int) (mine_t & 1u);
    const float4 * self_4 = (const float4 *) (self + (int64_t) t * n_embd);
    float4       * dst_4  = (float4 *)       (dst  + (int64_t) t * n_embd);

    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        half * peer_pay_row = (half *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * n_embd;
        for (int col = tid; col < n8_row; col += BLOCK_SIZE) {
            const float4 a = self_4[col * 2 + 0];
            const float4 b = self_4[col * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) peer_pay_row)[col] = pack;
        }
    } else {
        const int n4_row = n_embd >> 2;
        float * peer_pay_row = (float *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * n_embd;
        for (int col = tid; col < n4_row; col += BLOCK_SIZE) {
            ((float4 *) peer_pay_row)[col] = self_4[col];
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store(&peer_recv_seq[t], mine_t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok) {
            const uint32_t peer = __hip_atomic_load(&my_recv_seq[t], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine_t) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = t;
                        hdr->mine = mine_t;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    const int ok = s_ok;
    if constexpr (use_fp16) {
        const int n8_row = n_embd >> 3;
        const half * local_pay_row = (const half *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * n_embd;
        for (int col = tid; col < n8_row; col += BLOCK_SIZE) {
            float4 a = self_4[col * 2 + 0];
            float4 b = self_4[col * 2 + 1];
            if (ok) {
                const tp_u32x4 pv = __builtin_nontemporal_load(((const tp_u32x4 *) local_pay_row) + col);
                half2 h0, h1, h2, h3;
                *(uint32_t *) &h0 = pv[0];
                *(uint32_t *) &h1 = pv[1];
                *(uint32_t *) &h2 = pv[2];
                *(uint32_t *) &h3 = pv[3];
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2);
                const float2 f3 = __half22float2(h3);
                a.x += f0.x; a.y += f0.y; a.z += f1.x; a.w += f1.y;
                b.x += f2.x; b.y += f2.y; b.z += f3.x; b.w += f3.y;
            }
            dst_4[col * 2 + 0] = a;
            dst_4[col * 2 + 1] = b;
        }
    } else {
        const int n4_row = n_embd >> 2;
        const float * local_pay_row = (const float *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * n_embd;
        for (int col = tid; col < n4_row; col += BLOCK_SIZE) {
            float4 a = self_4[col];
            if (ok) {
                const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) local_pay_row) + col);
                a.x += p[0]; a.y += p[1]; a.z += p[2]; a.w += p[3];
            }
            dst_4[col] = a;
        }
    }
}

// Pass 3F: Fused multi-block P2P decode AllReduce + Post-RMSNorm*w1 + Residual Add + Pre-RMSNorm*w2 (+ optional Q8_1)
// Eliminates 520 kernel launches & ~110 MiB DRAM traffic per verify step on Muse-Glimmer (D=6656, 104 sites/pass).
template <bool use_fp16, bool HAS_Q8, int MAX_J>
static __global__ void __launch_bounds__(256)
tp_exchange_p2p_post_add_pre_norm_q8_kernel(
        const float * __restrict__ self,
        uint32_t    * my_mine,
        uint32_t    * my_recv_seq,
        uint32_t    * peer_recv_seq,
        const void  * my_recv_pay,
        void        * peer_recv_pay,
        tp_hdr      * hdr,
        const float * __restrict__ post_w,
        const float * __restrict__ res_in,
        float       * __restrict__ res_add_dst,
        const float * __restrict__ pre_w,
        float       * __restrict__ pre_mul_dst,
        block_q8_1  * __restrict__ pre_q8_out,
        const int     D4,
        const int     pad_blks,
        const int     n_tokens,
        const int     self_idx,
        const float   eps1,
        const float   eps2,
        const uint64_t wait_ticks) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_WAVES    = BLOCK_SIZE / WARP_SIZE;
    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;
    const int D    = D4 * 4;
    (void) n_tokens;

    __shared__ uint32_t s_mine;
    __shared__ int      s_ok;
    __shared__ float    s_sum[32];

    if (tid == 0) {
        const uint32_t next_v = my_mine[t] + 1u;
        my_mine[t] = next_v;
        s_mine     = next_v;
        s_ok       = 1;
    }
    __syncthreads();

    const uint32_t mine_t = s_mine;
    const int      parity = (int) (mine_t & 1u);
    const float4 * self_4 = (const float4 *) (self + (int64_t) t * D);

    // Phase 1: Push row t to peer VRAM over PCIe BAR1
    if constexpr (use_fp16) {
        const int n8_row = D >> 3;
        half * peer_pay_row = (half *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D;
        for (int col = tid; col < n8_row; col += BLOCK_SIZE) {
            const float4 a = self_4[col * 2 + 0];
            const float4 b = self_4[col * 2 + 1];
            half2 h0 = __floats2half2_rn(a.x, a.y);
            half2 h1 = __floats2half2_rn(a.z, a.w);
            half2 h2 = __floats2half2_rn(b.x, b.y);
            half2 h3 = __floats2half2_rn(b.z, b.w);
            uint4 pack;
            pack.x = *(uint32_t *) &h0;
            pack.y = *(uint32_t *) &h1;
            pack.z = *(uint32_t *) &h2;
            pack.w = *(uint32_t *) &h3;
            ((uint4 *) peer_pay_row)[col] = pack;
        }
    } else {
        float * peer_pay_row = (float *) peer_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D;
        for (int col = tid; col < D4; col += BLOCK_SIZE) {
            ((float4 *) peer_pay_row)[col] = self_4[col];
        }
    }
    __threadfence_system();
    __syncthreads();

    // Phase 2: Release seq & spin on local uncached my_recv_seq[t]
    if (tid == 0) {
        __hip_atomic_store(&peer_recv_seq[t], mine_t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_ok = 0;
        }
        while (s_ok) {
            const uint32_t peer = __hip_atomic_load(&my_recv_seq[t], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if ((int32_t) (peer - mine_t) >= 0) {
                break;
            }
            if ((++iters & 15u) == 0u) {
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = t;
                        hdr->mine = mine_t;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();

    // Phase 3: Compute u = self + peer in registers & accumulate post-RMSNorm sum_sq1
    const int ok = s_ok;
    const void * local_pay_row = use_fp16
        ? (const void *) ((const half *)  my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D)
        : (const void *) ((const float *) my_recv_pay + ((size_t) parity * GGML_CUDA_TP_P2P_DEC_MAX_TOK + t) * D);
    typedef uint32_t tp_u32x2 __attribute__((ext_vector_type(2)));

    float4 u[MAX_J];
    float sum_sq1 = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int c4 = tid + j * BLOCK_SIZE;
        if (c4 < D4) {
            float4 v = self_4[c4];
            if (ok) {
                if constexpr (use_fp16) {
                    const tp_u32x2 pv = __builtin_nontemporal_load(((const tp_u32x2 *) local_pay_row) + c4);
                    half2 h0, h1;
                    *(uint32_t *) &h0 = pv[0];
                    *(uint32_t *) &h1 = pv[1];
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    v.x += f0.x; v.y += f0.y; v.z += f1.x; v.w += f1.y;
                } else {
                    const tp_f32x4 p = __builtin_nontemporal_load(((const tp_f32x4 *) local_pay_row) + c4);
                    v.x += p[0]; v.y += p[1]; v.z += p[2]; v.w += p[3];
                }
            }
            u[j] = v;
            sum_sq1 = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq1))));
        }
    }

    sum_sq1 = warp_reduce_sum(sum_sq1);
    if (lane == 0) {
        s_sum[wave] = sum_sq1;
    }
    ggml_lds_barrier();
    float red1 = lane < N_WAVES ? s_sum[lane] : 0.0f;
    sum_sq1 = warp_reduce_sum(red1);
    const float inv1 = rsqrtf(sum_sq1 / (float) D + eps1);

    // Phase 4: res_add = u * inv1 * post_w + res_in -> store res_add_dst & accumulate pre-RMSNorm sum_sq2
    const float4 * post_w4 = (const float4 *) post_w;
    const float4 * res_in4 = (const float4 *) (res_in      + (int64_t) t * D);
    float4 *       res_o4  = (float4 *)       (res_add_dst + (int64_t) t * D);
    float sum_sq2 = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int c4 = tid + j * BLOCK_SIZE;
        if (c4 < D4) {
            const float4 pw = post_w4[c4];
            const float4 ri = res_in4[c4];
            float4 x;
            x.x = fmaf(u[j].x * inv1, pw.x, ri.x);
            x.y = fmaf(u[j].y * inv1, pw.y, ri.y);
            x.z = fmaf(u[j].z * inv1, pw.z, ri.z);
            x.w = fmaf(u[j].w * inv1, pw.w, ri.w);
            res_o4[c4] = x;
            u[j] = x;
            sum_sq2 = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sum_sq2))));
        }
    }

    sum_sq2 = warp_reduce_sum(sum_sq2);
    if (lane == 0) {
        s_sum[wave] = sum_sq2;
    }
    ggml_lds_barrier();
    float red2 = lane < N_WAVES ? s_sum[lane] : 0.0f;
    sum_sq2 = warp_reduce_sum(red2);
    const float inv2 = rsqrtf(sum_sq2 / (float) D + eps2);

    // Phase 5: pre_mul = res_add * inv2 * pre_w -> store pre_mul_dst (+ optional Q8_1)
    const float4 * pre_w4 = (const float4 *) pre_w;
    float4 *       pre_o4 = (float4 *)       (pre_mul_dst + (int64_t) t * D);
    block_q8_1 *   q8_row = (HAS_Q8 && pre_q8_out) ? (pre_q8_out + (int64_t) t * pad_blks) : nullptr;
#pragma unroll
    for (int j = 0; j < MAX_J; ++j) {
        const int c4 = tid + j * BLOCK_SIZE;
        if (c4 < D4) {
            const float4 nw = pre_w4[c4];
            float4 y;
            y.x = u[j].x * inv2 * nw.x;
            y.y = u[j].y * inv2 * nw.y;
            y.z = u[j].z * inv2 * nw.z;
            y.w = u[j].w * inv2 * nw.w;
            pre_o4[c4] = y;
            if constexpr (HAS_Q8) {
                if (q8_row) {
                    tp_wres_store_q8_1_vec4(q8_row, c4 >> 3, c4 & 7, y);
                }
            }
        }
    }
    if constexpr (HAS_Q8) {
        if (q8_row) {
            const int n_blks = D >> 5;
            for (int b = n_blks + tid; b < pad_blks; b += BLOCK_SIZE) {
                q8_row[b].ds = make_half2(0.0f, 0.0f);
                for (int k = 0; k < QK8_1; ++k) {
                    q8_row[b].qs[k] = 0;
                }
            }
        }
    }
}
#endif

// Tier 3.3b (GGML_TP_DECODE_Q8=1): the decode/verification exchange with a Q8_0 payload instead of FP16. Same
// protocol as tp_exchange_spin_1blk_kernel (per-row sequence flags, two parities), so the flags stay compatible.
// A row's slot (2*n_embd bytes, the FP16 layout) holds n_embd int8 values, then n_embd/32 half scales.
// Thread j owns 8 consecutive values; the 4 threads of a 32-value block sit in one wave (rows are 320 threads,
// a multiple of the wave), so the block's max is a 4-lane reduction. Each rank adds its own exact partial to the
// peer's dequantized one, as the FP16 path does.
// PHASE 0: publish, spin, add (captured graphs); 1: publish only, 2: add only (the eager path waits on the host in
// between, ok_in = the wait's result), so an eager rank and a capturing rank use the same payload format.
template <bool record_time, int MAX_CHUNK, int PHASE = 0>
static __global__ void tp_exchange_spin_1blk_q8_kernel(
        const float * __restrict__ self,
        float       * __restrict__ dst,
        uint32_t    * seq,
        void        * pay_raw,
        tp_hdr      * hdr,
        const int n_embd,
        const int n_tokens,
        const int n_max,
        const int self_idx,
        const uint64_t wait_ticks,
        const int ok_in = 1) {
    const int tid    = threadIdx.x;
    const int lane   = tid % WARP_SIZE;
    const int n8_row = n_embd >> 3;
    const int n8     = (n_tokens * n_embd) >> 3;

    uint64_t t_start = 0, t_after_write = 0, t_after_spin = 0;
    if constexpr (record_time) {
        if (tid == 0) {
            t_start = tp_gpu_clock();
        }
    }

    __shared__ uint32_t s_mine[GGML_CUDA_TP_P2P_DEC_MAX_TOK];
    __shared__ int      s_ok;
    if (tid < n_tokens) {
#if defined(GGML_USE_HIP)
        s_mine[tid] = __hip_atomic_load(&seq[self_idx * n_max + tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + (PHASE == 2 ? 0u : 1u);
#else
        s_mine[tid] = ((volatile uint32_t *) seq)[self_idx * n_max + tid] + (PHASE == 2 ? 0u : 1u);
#endif
    }
    if (tid == 0) {
        s_ok = PHASE == 2 ? ok_in : 1;
    }
    __syncthreads();

    float4 reg_a[MAX_CHUNK];
    float4 reg_b[MAX_CHUNK];

#pragma unroll
    for (int k = 0; k < MAX_CHUNK; ++k) {
        const int j = tid + k * 1024;
        if (PHASE != 2 && j < n8) {   // whole waves: n8 is a multiple of n8_row, itself a multiple of the wave
            const int row    = j / n8_row;
            const int col    = j - row * n8_row;
            const int parity = (int) (s_mine[row] & 1u);
            int8_t * my_row  = (int8_t *) ((half *) pay_raw + ((size_t) (self_idx * 2 + parity) * n_max + row) * n_embd);
            half   * my_d    = (half *) (my_row + n_embd);
            const float4 a = ((const float4 *) self)[j * 2 + 0];
            const float4 b = ((const float4 *) self)[j * 2 + 1];
            reg_a[k] = a;
            reg_b[k] = b;
            float amax = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                               fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            amax = warp_reduce_max<4>(amax);
            const float d   = amax / 127.0f;
            const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
            const uint32_t lo = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.x * inv))       |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.y * inv) << 8)  |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.z * inv) << 16) |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(a.w * inv) << 24);
            const uint32_t hi = ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.x * inv))       |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.y * inv) << 8)  |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.z * inv) << 16) |
                                ((uint32_t) (uint8_t) (int8_t) __float2int_rn(b.w * inv) << 24);
            ((uint2 *) my_row)[col] = make_uint2(lo, hi);
            // the wave's 8 scales from lanes 0, 4, .., 28, written by lanes 0 .. 7 (16 contiguous bytes)
            const float dw = __shfl_sync(0xffffffff, d, (lane & 7) * 4, WARP_SIZE);
            if (lane < 8) {
                my_d[(col - (lane & 31) + lane * 4) >> 2] = __float2half(dw);
            }
        }
    }
    if constexpr (PHASE != 2) {
        __threadfence_system();
    }
    __syncthreads();

    if (PHASE != 2 && tid < n_tokens) {
        const uint32_t mine_r = s_mine[tid];
        uint32_t * my_seq_r   = &seq[self_idx * n_max + tid];
#if defined(GGML_USE_HIP)
        __hip_atomic_store(my_seq_r, mine_r, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *(volatile uint32_t *) my_seq_r = mine_r;
#endif
    }
#if !defined(GGML_USE_HIP)
    if (PHASE != 2 && tid == 0) {
        __threadfence_system();
    }
#endif
    if (PHASE != 2 && tid == 0) {
        if constexpr (record_time) {
            t_after_write = tp_gpu_clock();
        }
        const uint64_t t0 = tp_gpu_clock();
        uint32_t iters = 0;
        int next_r = 0;
        if (PHASE == 0) {
#if defined(GGML_USE_HIP)
            if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                s_ok = 0;
            }
#else
            if (*(volatile uint32_t *) &hdr->err != 0u) {
                s_ok = 0;
            }
#endif
        }
        while (PHASE == 0 && s_ok && next_r < n_tokens) {
            uint32_t * peer_seq_r = &seq[(1 - self_idx) * n_max + next_r];
            const uint32_t mine_r = s_mine[next_r];
#if defined(GGML_USE_HIP)
            const uint32_t peer = __hip_atomic_load(peer_seq_r, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
            const uint32_t peer = *(volatile uint32_t *) peer_seq_r;
#endif
            if ((int32_t) (peer - mine_r) >= 0) {
                ++next_r;
                continue;
            }
            if ((++iters & 15u) == 0u) {
#if defined(GGML_USE_HIP)
                if (__hip_atomic_load(&hdr->err, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                    s_ok = 0;
                    break;
                }
#else
                if (*(volatile uint32_t *) &hdr->err != 0u) {
                    s_ok = 0;
                    break;
                }
#endif
                const uint64_t now_t = tp_gpu_clock();
                if (now_t > t0 && (now_t - t0) > wait_ticks) {
                    s_ok = 0;
                    if (atomicCAS(&hdr->err, 0u, 1u) == 0u) {
                        hdr->rank = self_idx;
                        hdr->row  = next_r;
                        hdr->mine = mine_r;
                        hdr->peer = peer;
                        __threadfence_system();
                    }
                    break;
                }
            }
#if defined(GGML_USE_HIP)
            __builtin_amdgcn_s_sleep(1);
#endif
        }
    }
    __syncthreads();
    if constexpr (record_time) {
        if (tid == 0) {
            t_after_spin = tp_gpu_clock();
        }
    }

    const int ok = s_ok;
#pragma unroll
    for (int k = 0; k < MAX_CHUNK; ++k) {
        const int j = tid + k * 1024;
        if (PHASE != 1 && j < n8) {
            float4 a, b;
            if constexpr (PHASE == 2) {
                a = ((const float4 *) self)[j * 2 + 0];
                b = ((const float4 *) self)[j * 2 + 1];
            } else {
                a = reg_a[k];
                b = reg_b[k];
            }
            if (ok) {
                const int row    = j / n8_row;
                const int col    = j - row * n8_row;
                const int parity = (int) (s_mine[row] & 1u);
                const int8_t * peer_row = (const int8_t *) ((const half *) pay_raw +
                        ((size_t) ((1 - self_idx) * 2 + parity) * n_max + row) * n_embd);
                const half * peer_d = (const half *) (peer_row + n_embd);
#if defined(GGML_USE_HIP)
                typedef uint32_t tp_u32x2 __attribute__((ext_vector_type(2)));
                const tp_u32x2 qv = __builtin_nontemporal_load(((const tp_u32x2 *) peer_row) + col);
                const uint2 q = make_uint2(qv[0], qv[1]);
                const uint16_t dbits = __builtin_nontemporal_load(((const uint16_t *) peer_d) + (col >> 2));
                half dh;
                memcpy(&dh, &dbits, sizeof(dh));
                const float d = __half2float(dh);
#else
                const uint2 q = ((const uint2 *) peer_row)[col];
                const float d = __half2float(peer_d[col >> 2]);
#endif
                a.x += d * (float) (int8_t) (q.x);
                a.y += d * (float) (int8_t) (q.x >> 8);
                a.z += d * (float) (int8_t) (q.x >> 16);
                a.w += d * (float) (int8_t) (q.x >> 24);
                b.x += d * (float) (int8_t) (q.y);
                b.y += d * (float) (int8_t) (q.y >> 8);
                b.z += d * (float) (int8_t) (q.y >> 16);
                b.w += d * (float) (int8_t) (q.y >> 24);
            }
            ((float4 *) dst)[j * 2 + 0] = a;
            ((float4 *) dst)[j * 2 + 1] = b;
        }
    }
    if constexpr (record_time) {
        __syncthreads();
        if (tid == 0) {
            const uint64_t t_end = tp_gpu_clock();
            atomicAdd(&hdr->spin_write_ticks[self_idx], (unsigned long long) (t_after_write - t_start));
            atomicAdd(&hdr->spin_wait_ticks[self_idx],  (unsigned long long) (t_after_spin  - t_after_write));
            atomicAdd(&hdr->spin_add_ticks[self_idx],   (unsigned long long) (t_end         - t_after_spin));
            atomicAdd(&hdr->spin_total_ticks[self_idx], (unsigned long long) (t_end         - t_start));
            atomicAdd(&hdr->spin_count[self_idx],       1ull);
        }
    }
}

static bool tp_same_gpu_mode() {
    static const bool env_on = getenv("LLAMA_TP_SAME_GPU") && atoi(getenv("LLAMA_TP_SAME_GPU")) != 0;
    if (env_on) {
        return true;
    }
    const int d0 = g_tp_rank_dev[0].load(std::memory_order_relaxed);
    const int d1 = g_tp_rank_dev[1].load(std::memory_order_relaxed);
    const auto & info = ggml_cuda_info();
    if (d0 >= 0 && d0 < info.device_count && d1 >= 0 && d1 < info.device_count &&
        info.devices[d0].physical_device == info.devices[d1].physical_device) {
        return true;
    }
    return false;
}

static std::mutex g_tp_same_gpu_mu;
static thread_local int g_tp_same_gpu_held = 0;

void ggml_cuda_tp_same_gpu_lock() {
    if (!tp_same_gpu_mode()) {
        return;
    }
    if (g_tp_same_gpu_held == 0) {
        g_tp_same_gpu_mu.lock();
    }
    ++g_tp_same_gpu_held;
}

void ggml_cuda_tp_same_gpu_unlock() {
    if (!tp_same_gpu_mode() || g_tp_same_gpu_held <= 0) {
        return;
    }
    if (--g_tp_same_gpu_held == 0) {
        g_tp_same_gpu_mu.unlock();
    }
}

static inline bool tp_stream_is_capturing(cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(stream, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone;
#endif
}

// Eager (uncaptured) passes must never leave an unmatched GPU-spin TP kernel in flight on the stream:
// a later op in the same eager graph acquires ggml_cuda_compute_forward's module_mu and may invoke a
// device-synchronizing HIP/rocBLAS call (e.g. hipblasSetWorkspace -> hipFree or hipModuleLoadData),
// which would ABBA-deadlock with the peer rank waiting on module_mu before submitting its TP kernel.
static inline void tp_eager_spin_drain(ggml_backend_cuda_context & ctx, bool is_capturing) {
    if (is_capturing) {
        return;
    }
    if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    }
}

bool ggml_cuda_tp_fusable(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_cuda_tp_xargs * out) {
    static const bool fuse_on = !getenv("GGML_TP_FUSE_K1") || atoi(getenv("GGML_TP_FUSE_K1")) != 0;
    if (!fuse_on || !g_tp_mem || dst->op != GGML_OP_TP_ADD_PEER || tp_same_gpu_mode()) {
        return false;
    }
    const ggml_tensor * self = dst->src[0];
    const int32_t self_idx = ggml_get_op_params_i32(dst, 0);
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);
    static const bool fp16_all   = !getenv("GGML_TP_FP16") || atoi(getenv("GGML_TP_FP16")) != 0;
    static const bool dec_q8     = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
    static const bool one_blk    = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
    GGML_DEV_ENV_BOOL(p2p_dec_env, "GGML_TP_DECODE_P2P", false);
    static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
    if (self->type != GGML_TYPE_F32 || !ggml_is_contiguous(self) || (self_idx != 0 && self_idx != 1) ||
            n_embd <= 0 || n_embd > g_tp_n_embd || n_tokens < 1 || n_tokens > GGML_CUDA_TP_P2P_DEC_MAX_TOK || n_tokens > g_tp_n_max ||
            !fp16_all || dec_q8 || !one_blk || g_tp_pay == nullptr) {
        return false;
    }
    bool use_p2p = false;
    if (p2p_dec_env) {
#if defined(GGML_USE_HIP)
        const int max_chunks_1blk = (n_tokens * n_embd / 8 + 1023) / 1024;
        if (!g_tp_p2p_dec_ready.load(std::memory_order_acquire) ||
                n_embd > g_tp_p2p_dec_embd || max_chunks_1blk < 1 || max_chunks_1blk > 5) {
            return false;
        }
        use_p2p = true;
#else
        return false;
#endif
    }
    const bool is_capturing = tp_stream_is_capturing(ctx.stream());
    if (!is_capturing) {
        return false;   // only fuse inside captured graphs; eager passes drain outside module_mu
    }
    g_tp_rank_dev[self_idx].store(ctx.device, std::memory_order_relaxed);
    out->self         = (const float *) self->data;
    out->dst          = (float *) dst->data;
    out->seq          = tp_seq_ptr();
    out->pay          = g_tp_pay;
    out->hdr          = (uint32_t *) tp_hdr_ptr();
    out->n_max        = (int) g_tp_n_max;
    out->self_idx     = self_idx;
    out->wait_ticks   = std::min<uint64_t>(tp_timeout_ms(), spin_cap_ms) * tp_wall_clock_khz(ctx.device);
    out->p2p_my_mine  = use_p2p ? g_tp_p2p_dec_mine[self_idx]     : nullptr;
    out->p2p_my_seq   = use_p2p ? g_tp_p2p_dec_seq[self_idx]      : nullptr;
    out->p2p_peer_seq = use_p2p ? g_tp_p2p_dec_seq[1 - self_idx]  : nullptr;
    out->p2p_my_pay   = use_p2p ? g_tp_p2p_dec_pay[self_idx]      : nullptr;
    out->p2p_peer_pay = use_p2p ? g_tp_p2p_dec_pay[1 - self_idx]  : nullptr;
    out->use_p2p      = use_p2p ? 1 : 0;
    if (use_p2p) {
        static std::atomic<bool> logged_k1_p2p{false};
        if (!logged_k1_p2p.exchange(true)) {
            fprintf(stderr, "[tp-peer] fused direct HIP P2P AllReduce inside qwen4-hc K1 active (n_embd=%d)\n", n_embd);
        }
    }
    return true;
}

bool ggml_cuda_tp_p2p_rms_norm_mul_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node) {
#if defined(GGML_USE_HIP)
    GGML_DEV_ENV_BOOL(p2p_dec_env, "GGML_TP_DECODE_P2P", false);
    GGML_DEV_ENV_BOOL(fuse_rms_env, "GGML_TP_FUSE_RMS_NORM", true);
    static const bool one_blk    = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
    static const bool dec_q8     = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
    if (!p2p_dec_env || !fuse_rms_env || !one_blk || dec_q8 || tp_same_gpu_mode() || !g_tp_mem || !g_tp_pay) {
        return false;
    }
    if (!g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        return false;
    }
    const ggml_tensor * self = tp_node->src[0];
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);
    if (n_tokens < 1 || n_tokens > 32 || n_tokens > (int) g_tp_n_max ||
            n_embd < 256 || n_embd > 1024 || n_embd % 256 != 0 || n_embd > g_tp_p2p_dec_embd) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(tp_node);
    return false;
#endif
}

void ggml_cuda_op_tp_add_peer_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node,
        const ggml_tensor * rms_node, const ggml_tensor * norm_w, ggml_tensor * mul_dst, void * q8_out) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * self = tp_node->src[0];
    const int32_t self_idx   = ggml_get_op_params_i32(tp_node, 0);
    const int peer_idx       = 1 - self_idx;
    const int n_embd         = (int) self->ne[0];
    const int n_tokens       = (int) ggml_nrows(self);
    const int pad_blks       = (int) (GGML_PAD(n_embd, MATRIX_ROW_PADDING) / QK8_1);
    float eps = 1e-5f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    static const bool fp16_all = !getenv("GGML_TP_FP16") || atoi(getenv("GGML_TP_FP16")) != 0;
    static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
    const uint64_t wait_ticks = std::min<uint64_t>(tp_timeout_ms(), spin_cap_ms) * tp_wall_clock_khz(ctx.device);
    const int k_blks = n_embd / 256;

    auto launch = [&]<int KB>() {
        if (fp16_all) {
            tp_exchange_p2p_rms_norm_mul_q8_kernel<true, KB><<<n_tokens, 256, 0, ctx.stream()>>>(
                (const float *) self->data, (const float *) norm_w->data, (float *) mul_dst->data, (block_q8_1 *) q8_out,
                g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx], g_tp_p2p_dec_seq[peer_idx],
                g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx], tp_hdr_ptr(),
                n_embd, pad_blks, n_tokens, self_idx, eps, wait_ticks);
        } else {
            tp_exchange_p2p_rms_norm_mul_q8_kernel<false, KB><<<n_tokens, 256, 0, ctx.stream()>>>(
                (const float *) self->data, (const float *) norm_w->data, (float *) mul_dst->data, (block_q8_1 *) q8_out,
                g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx], g_tp_p2p_dec_seq[peer_idx],
                g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx], tp_hdr_ptr(),
                n_embd, pad_blks, n_tokens, self_idx, eps, wait_ticks);
        }
    };
    switch (k_blks) {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        default: GGML_ABORT("tp_exchange_p2p_rms_norm_mul_q8_kernel unsupported n_embd=%d", n_embd);
    }
    CUDA_CHECK(cudaGetLastError());
    tp_eager_spin_drain(ctx, tp_stream_is_capturing(ctx.stream()));
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        fprintf(stderr, "[tp-peer] Pass 3C fused P2P AllReduce+RMSNorm+Mul+Q8_1 active (n_embd=%d, q8=%d)\n",
                n_embd, q8_out != nullptr ? 1 : 0);
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(tp_node); GGML_UNUSED(rms_node); GGML_UNUSED(norm_w); GGML_UNUSED(mul_dst); GGML_UNUSED(q8_out);
#endif
}

bool ggml_cuda_tp_p2p_wres_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node) {
#if defined(GGML_USE_HIP)
    GGML_DEV_ENV_BOOL(p2p_dec_env, "GGML_TP_DECODE_P2P", false);
    GGML_DEV_ENV_BOOL(fuse_wres_env, "GGML_TP_FUSE_WRES", true);
    static const bool one_blk = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
    static const bool dec_q8  = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
    if (!p2p_dec_env || !fuse_wres_env || !one_blk || dec_q8 || tp_same_gpu_mode() || !g_tp_mem || !g_tp_pay) {
        return false;
    }
    if (!g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        return false;
    }
    const ggml_tensor * self = tp_node->src[0];
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);
    if (self->type != GGML_TYPE_F32 || !ggml_is_contiguous(self) ||
            n_tokens < 1 || n_tokens > 32 || n_tokens > (int) g_tp_n_max ||
            n_embd < 32 || (n_embd % 8) != 0 || n_embd > 3 * 4 * 256 || n_embd > g_tp_p2p_dec_embd) {
        return false;
    }
    return true;
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(tp_node);
    return false;
#endif
}

void ggml_cuda_op_tp_add_peer_wres_write_read(ggml_backend_cuda_context & ctx,
        const ggml_tensor * tp_node, const ggml_tensor * other_u_opt,
        const ggml_tensor * mm_wu, const ggml_tensor * mm_mix, ggml_tensor * add_streams,
        const ggml_tensor * mm0, const ggml_tensor * rms0, ggml_tensor * mul0,
        const ggml_tensor * mm1_opt, const ggml_tensor * rms1_opt, ggml_tensor * mul1_opt,
        void * dst0_q8_1, void * dst1_q8_1) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * self    = tp_node->src[0];
    const int32_t self_idx      = ggml_get_op_params_i32(tp_node, 0);
    const int peer_idx          = 1 - self_idx;
    const ggml_tensor * w_write = mm_wu->src[0];
    const ggml_tensor * mix     = mm_mix->src[0];
    const ggml_tensor * st_in   = mm_mix->src[1];
    const ggml_tensor * rw0     = mm0->src[0];
    const ggml_tensor * nw0     = mul0->src[0] == rms0 ? mul0->src[1] : mul0->src[0];
    const bool dual             = (mm1_opt != nullptr && rms1_opt != nullptr && mul1_opt != nullptr);
    const ggml_tensor * rw1     = dual ? mm1_opt->src[0] : nullptr;
    const ggml_tensor * nw1     = dual ? (mul1_opt->src[0] == rms1_opt ? mul1_opt->src[1] : mul1_opt->src[0]) : nullptr;

    const int mix_type = (mix->type == GGML_TYPE_F16) ? 1 : (mix->type == GGML_TYPE_BF16 ? 2 : 0);
    const int D        = (int) mul0->ne[0];
    const int D4       = D >> 2;
    const int n_tokens = (int) mul0->ne[1];
    float eps0 = 0.0f, eps1 = 0.0f;
    memcpy(&eps0, rms0->op_params, sizeof(float));
    if (dual) {
        memcpy(&eps1, rms1_opt->op_params, sizeof(float));
    }

    static const bool fp16_all = !getenv("GGML_TP_FP16") || atoi(getenv("GGML_TP_FP16")) != 0;
    static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
    const uint64_t wait_ticks = std::min<uint64_t>(tp_timeout_ms(), spin_cap_ms) * tp_wall_clock_khz(ctx.device);

    const bool add_u2 = (other_u_opt != nullptr);
    const bool has_q8 = (dst0_q8_1 != nullptr || (dual && dst1_q8_1 != nullptr)) && (D % QK8_1) == 0;
    block_q8_1 * q8_0 = has_q8 ? (block_q8_1 *) dst0_q8_1 : nullptr;
    block_q8_1 * q8_1 = (has_q8 && dual) ? (block_q8_1 *) dst1_q8_1 : nullptr;

    auto launch = [&]<bool FP16, bool D_ON, bool U2_ON, bool Q8_ON>() {
        tp_exchange_p2p_wres_write_read_s3_vec4_kernel<FP16, D_ON, U2_ON, Q8_ON><<<n_tokens, 256, 0, ctx.stream()>>>(
            (const float *) self->data,
            U2_ON ? (const float *) other_u_opt->data : nullptr,
            g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx], g_tp_p2p_dec_seq[peer_idx],
            g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx], tp_hdr_ptr(),
            (const void *) mix->data, mix_type, (const float *) w_write->data,
            (const float *) st_in->data, (float *) add_streams->data,
            (const float *) rw0->data, (const float *) nw0->data, (float *) mul0->data,
            D_ON ? (const float *) rw1->data : nullptr,
            D_ON ? (const float *) nw1->data : nullptr,
            D_ON ? (float *) mul1_opt->data  : nullptr,
            Q8_ON ? q8_0 : nullptr,
            (Q8_ON && D_ON) ? q8_1 : nullptr,
            D4, n_tokens, self_idx, eps0, eps1, wait_ticks);
    };
    auto dispatch_q8 = [&]<bool FP16, bool D_ON, bool U2_ON>() {
        if (has_q8) { launch.template operator()<FP16, D_ON, U2_ON, true>(); }
        else        { launch.template operator()<FP16, D_ON, U2_ON, false>(); }
    };
    auto dispatch_du = [&]<bool FP16>() {
        if (dual && add_u2)       { dispatch_q8.template operator()<FP16, true,  true>(); }
        else if (dual && !add_u2) { dispatch_q8.template operator()<FP16, true,  false>(); }
        else if (!dual && add_u2) { dispatch_q8.template operator()<FP16, false, true>(); }
        else                      { dispatch_q8.template operator()<FP16, false, false>(); }
    };
    if (fp16_all) { dispatch_du.template operator()<true>(); }
    else          { dispatch_du.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
    tp_eager_spin_drain(ctx, tp_stream_is_capturing(ctx.stream()));

    static std::atomic<int> logged_mask{0};
    const int bit = (dual ? 2 : 1) | (add_u2 ? 4 : 0);
    if ((logged_mask.fetch_or(bit) & bit) != bit) {
        fprintf(stderr, "[tp-peer] Pass 3D fused P2P AllReduce+wres_write_read active (D=%d, dual=%d, add_u2=%d, q8=%d)\n",
                D, dual ? 1 : 0, add_u2 ? 1 : 0, has_q8 ? 1 : 0);
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(tp_node); GGML_UNUSED(other_u_opt);
    GGML_UNUSED(mm_wu); GGML_UNUSED(mm_mix); GGML_UNUSED(add_streams);
    GGML_UNUSED(mm0); GGML_UNUSED(rms0); GGML_UNUSED(mul0);
    GGML_UNUSED(mm1_opt); GGML_UNUSED(rms1_opt); GGML_UNUSED(mul1_opt);
    GGML_UNUSED(dst0_q8_1); GGML_UNUSED(dst1_q8_1);
#endif
}

bool ggml_cuda_tp_p2p_post_add_pre_norm_can_run(ggml_backend_cuda_context & ctx, const ggml_tensor * tp_node) {
#if defined(GGML_USE_HIP)
    GGML_DEV_ENV_BOOL(p2p_dec_env, "GGML_TP_DECODE_P2P", false);
    GGML_DEV_ENV_BOOL(fuse_pp_env, "GGML_TP_FUSE_POST_PRE_NORM", true);
    static const bool dec_q8 = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
    if (!p2p_dec_env || !fuse_pp_env || dec_q8 || tp_same_gpu_mode() || !g_tp_mem || !g_tp_pay) {
        return false;
    }
    if (!g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        return false;
    }
    const ggml_tensor * self = tp_node->src[0];
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);
    if (self->type != GGML_TYPE_F32 || !ggml_is_contiguous(self) ||
            n_tokens < 1 || n_tokens > GGML_CUDA_TP_P2P_DEC_MAX_TOK || n_tokens > (int) g_tp_n_max ||
            n_embd < 32 || (n_embd % 8) != 0 || n_embd > 8192 || n_embd > g_tp_p2p_dec_embd) {
        return false;
    }
    (void) ctx;
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(tp_node);
    return false;
#endif
}

void ggml_cuda_op_tp_add_peer_post_add_pre_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * tp_node,
        const ggml_tensor * post_rms, const ggml_tensor * post_w,
        const ggml_tensor * res_in, ggml_tensor * res_add_dst,
        const ggml_tensor * pre_rms, const ggml_tensor * pre_w, ggml_tensor * pre_mul_dst,
        void * pre_q8_1_out) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * self = tp_node->src[0];
    const int32_t self_idx   = ggml_get_op_params_i32(tp_node, 0);
    const int peer_idx       = 1 - self_idx;
    const int D              = (int) self->ne[0];
    const int D4             = D >> 2;
    const int n_tokens       = (int) ggml_nrows(self);
    const int pad_blks       = (int) (GGML_PAD(D, MATRIX_ROW_PADDING) / QK8_1);
    float eps1 = 1e-8f, eps2 = 1e-5f;
    memcpy(&eps1, post_rms->op_params, sizeof(float));
    memcpy(&eps2, pre_rms->op_params, sizeof(float));

    static const bool fp16_all = !getenv("GGML_TP_FP16") || atoi(getenv("GGML_TP_FP16")) != 0;
    static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
    const uint64_t wait_ticks = std::min<uint64_t>(tp_timeout_ms(), spin_cap_ms) * tp_wall_clock_khz(ctx.device);
    const bool has_q8 = (pre_q8_1_out != nullptr) && ((D % QK8_1) == 0);
    block_q8_1 * q8_ptr = has_q8 ? (block_q8_1 *) pre_q8_1_out : nullptr;

    auto launch = [&]<bool FP16, bool Q8_ON, int MJ>() {
        tp_exchange_p2p_post_add_pre_norm_q8_kernel<FP16, Q8_ON, MJ><<<n_tokens, 256, 0, ctx.stream()>>>(
            (const float *) self->data,
            g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx], g_tp_p2p_dec_seq[peer_idx],
            g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx], tp_hdr_ptr(),
            (const float *) post_w->data, (const float *) res_in->data, (float *) res_add_dst->data,
            (const float *) pre_w->data, (float *) pre_mul_dst->data, q8_ptr,
            D4, pad_blks, n_tokens, self_idx, eps1, eps2, wait_ticks);
    };
    auto dispatch_mj = [&]<bool FP16, bool Q8_ON>() {
        if (D4 <= 4 * 256)      { launch.template operator()<FP16, Q8_ON, 4>(); }
        else if (D4 <= 7 * 256) { launch.template operator()<FP16, Q8_ON, 7>(); }
        else                    { launch.template operator()<FP16, Q8_ON, 8>(); }
    };
    auto dispatch_q8 = [&]<bool FP16>() {
        if (has_q8) { dispatch_mj.template operator()<FP16, true>(); }
        else        { dispatch_mj.template operator()<FP16, false>(); }
    };
    if (fp16_all) { dispatch_q8.template operator()<true>(); }
    else          { dispatch_q8.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
    tp_eager_spin_drain(ctx, tp_stream_is_capturing(ctx.stream()));

    static std::atomic<bool> logged_pp{false};
    if (!logged_pp.exchange(true)) {
        fprintf(stderr, "[tp-peer] Pass 3F fused P2P AllReduce+PostNorm+Add+PreNorm active (D=%d, q8=%d)\n",
                D, has_q8 ? 1 : 0);
    }
#else
    GGML_UNUSED(ctx); GGML_UNUSED(tp_node); GGML_UNUSED(post_rms); GGML_UNUSED(post_w);
    GGML_UNUSED(res_in); GGML_UNUSED(res_add_dst); GGML_UNUSED(pre_rms); GGML_UNUSED(pre_w);
    GGML_UNUSED(pre_mul_dst); GGML_UNUSED(pre_q8_1_out);
#endif
}

void ggml_cuda_op_tp_add_peer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * self = dst->src[0];

    const int32_t self_idx = ggml_get_op_params_i32(dst, 0);
    const int n_embd   = (int) self->ne[0];
    const int n_tokens = (int) ggml_nrows(self);

    GGML_ASSERT(self->type == GGML_TYPE_F32 && ggml_is_contiguous(self));
    GGML_ASSERT(self_idx == 0 || self_idx == 1);
    GGML_ASSERT(g_tp_mem && "ggml_backend_cuda_tp_init was not called");
    GGML_ASSERT(n_embd <= g_tp_n_embd);
    GGML_ASSERT(n_embd % 8 == 0);

    if (n_tokens == 0 || n_embd == 0) {
        return;
    }

    const float * self_d = (const float *) self->data;
    float       * dst_d  = (float *) dst->data;
    uint32_t    * seq    = tp_seq_ptr();
    void        * pay    = (void *) tp_pay_ptr();
    tp_hdr      * hdr    = tp_hdr_ptr();

    static const bool fp16_all   = !getenv("GGML_TP_FP16") || atoi(getenv("GGML_TP_FP16")) != 0;
    static const bool fp16_pre   = !getenv("GGML_TP_PREFILL_FP16") || atoi(getenv("GGML_TP_PREFILL_FP16")) != 0;
    const bool use_fp16          = fp16_all || (fp16_pre && n_tokens > GGML_CUDA_TP_P2P_DEC_MAX_TOK);
    static const bool force_spin = getenv("GGML_TP_FORCE_SPIN") && atoi(getenv("GGML_TP_FORCE_SPIN")) != 0;
    const bool time_on           = tp_time_enabled();
    const uint64_t timeout_ms    = tp_timeout_ms();

    const bool is_capturing = tp_stream_is_capturing(ctx.stream());

    // Capture path (or GGML_TP_FORCE_SPIN=1 / P2P decode for small batches): fused GPU-spin kernel.
    // On eager (uncaptured) passes, tp_eager_spin_drain() drains the stream outside module_mu so a
    // subsequent op's hipFree/hipModuleLoadData cannot ABBA-deadlock against the peer rank.
    // Never spin-wait on GPU when both TP ranks share one physical GPU (LLAMA_TP_SAME_GPU=1) to avoid single-GPU deadlock.
    g_tp_rank_dev[self_idx].store(ctx.device, std::memory_order_release);
#if defined(GGML_USE_HIP)
    GGML_DEV_ENV_BOOL(p2p_dec_env, "GGML_TP_DECODE_P2P", false);
    if (!is_capturing && p2p_dec_env && !tp_same_gpu_mode() && !g_tp_p2p_dec_ready.load(std::memory_order_acquire)) {
        // Wait for peer rank to register its device ordinal so both ranks agree on P2P init
        const uint64_t tw0 = tp_now_ms();
        const uint64_t init_wait_ms = std::min<uint64_t>(timeout_ms, 10000ull);
        while ((g_tp_rank_dev[0].load(std::memory_order_acquire) < 0 ||
                g_tp_rank_dev[1].load(std::memory_order_acquire) < 0) &&
               tp_now_ms() - tw0 < init_wait_ms) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        (void) tp_p2p_decode_ensure(ctx.device);
    }
    const bool p2p_dec_active = p2p_dec_env && !tp_same_gpu_mode() && g_tp_p2p_dec_ready.load(std::memory_order_acquire);
#else
    const bool p2p_dec_active = false;
#endif
    // When P2P decode is active, BOTH captured and eager n_tokens<=64 passes MUST use the P2P wire protocol so a
    // rank that invalidated its graph and re-runs eagerly stays 100% lockstep with a peer replaying a graph.
    if ((is_capturing || force_spin || p2p_dec_active) && !tp_same_gpu_mode() && n_tokens <= GGML_CUDA_TP_P2P_DEC_MAX_TOK && n_tokens <= (int) g_tp_n_max) {
        static const bool one_blk = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
        // GGML_TP_SPIN_CAP_MS (diagnostic): the cap of a GPU-side wait (15 s), raised to keep a hang in place for a debugger
        static const uint64_t spin_cap_ms = getenv("GGML_TP_SPIN_CAP_MS") ? (uint64_t) atoll(getenv("GGML_TP_SPIN_CAP_MS")) : 15000ull;
        const uint64_t wait_ticks = std::min<uint64_t>(timeout_ms, spin_cap_ms) * tp_wall_clock_khz(ctx.device);
        const int n_tot = n_tokens * n_embd;
        const int max_chunks_1blk = use_fp16 ? ((n_tot / 8 + 1023) / 1024) : ((n_tot / 4 + 1023) / 1024);
        // GGML_TP_DECODE_Q8=1 (Tier 3.3b): Q8_0 payload (the same env on both ranks: the payload layouts differ)
        static const bool dec_q8 = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
        const int max_chunks_q8 = (n_tot / 8 + 1023) / 1024;
        if (dec_q8 && one_blk && n_embd % 256 == 0 && max_chunks_q8 >= 1 && max_chunks_q8 <= 5 && pay == g_tp_pay) {
            auto launch_q8 = [&]<int MC>() {
                if (time_on) {
                    tp_exchange_spin_1blk_q8_kernel<true, MC><<<1, 1024, 0, ctx.stream()>>>(
                        self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                } else {
                    tp_exchange_spin_1blk_q8_kernel<false, MC><<<1, 1024, 0, ctx.stream()>>>(
                        self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                }
            };
            switch (max_chunks_q8) {
                case 1: launch_q8.template operator()<1>(); break;
                case 2: launch_q8.template operator()<2>(); break;
                case 3: launch_q8.template operator()<3>(); break;
                case 4: launch_q8.template operator()<4>(); break;
                default: launch_q8.template operator()<5>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            tp_eager_spin_drain(ctx, is_capturing);
            return;
        }
#if defined(GGML_USE_HIP)
        if (p2p_dec_env && one_blk && g_tp_p2p_dec_ready.load(std::memory_order_acquire) &&
                max_chunks_1blk >= 1 && max_chunks_1blk <= 5 && pay == g_tp_pay && n_embd <= g_tp_p2p_dec_embd) {
            const int peer_idx = 1 - self_idx;
            auto launch_p2p = [&]<int MC>() {
                if (use_fp16) {
                    if (time_on) {
                        tp_exchange_spin_1blk_p2p_kernel<true, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                            g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                            hdr, n_embd, n_tokens, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_p2p_kernel<true, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                            g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                            hdr, n_embd, n_tokens, self_idx, wait_ticks);
                    }
                } else {
                    if (time_on) {
                        tp_exchange_spin_1blk_p2p_kernel<false, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                            g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                            hdr, n_embd, n_tokens, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_p2p_kernel<false, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                            g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                            hdr, n_embd, n_tokens, self_idx, wait_ticks);
                    }
                }
            };
            switch (max_chunks_1blk) {
                case 1: launch_p2p.template operator()<1>(); break;
                case 2: launch_p2p.template operator()<2>(); break;
                case 3: launch_p2p.template operator()<3>(); break;
                case 4: launch_p2p.template operator()<4>(); break;
                default: launch_p2p.template operator()<5>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            tp_eager_spin_drain(ctx, is_capturing);
            return;
        }
        if (p2p_dec_env && g_tp_p2p_dec_ready.load(std::memory_order_acquire) &&
                pay == g_tp_pay && n_embd <= g_tp_p2p_dec_embd) {
            const int peer_idx = 1 - self_idx;
            if (use_fp16) {
                tp_exchange_spin_multiblk_p2p_kernel<true><<<n_tokens, 256, 0, ctx.stream()>>>(
                    self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                    g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                    hdr, n_embd, n_tokens, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_multiblk_p2p_kernel<false><<<n_tokens, 256, 0, ctx.stream()>>>(
                    self_d, dst_d, g_tp_p2p_dec_mine[self_idx], g_tp_p2p_dec_seq[self_idx],
                    g_tp_p2p_dec_seq[peer_idx], g_tp_p2p_dec_pay[self_idx], g_tp_p2p_dec_pay[peer_idx],
                    hdr, n_embd, n_tokens, self_idx, wait_ticks);
            }
            CUDA_CHECK(cudaGetLastError());
            tp_eager_spin_drain(ctx, is_capturing);
            return;
        }
#endif
        if (one_blk && max_chunks_1blk >= 1 && max_chunks_1blk <= 5 && pay == g_tp_pay) {
            auto launch_1blk = [&]<int MC>() {
                if (use_fp16) {
                    if (time_on) {
                        tp_exchange_spin_1blk_kernel<true, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_kernel<true, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    }
                } else {
                    if (time_on) {
                        tp_exchange_spin_1blk_kernel<false, true, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    } else {
                        tp_exchange_spin_1blk_kernel<false, false, MC><<<1, 1024, 0, ctx.stream()>>>(
                            self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, wait_ticks);
                    }
                }
            };
            switch (max_chunks_1blk) {
                case 1: launch_1blk.template operator()<1>(); break;
                case 2: launch_1blk.template operator()<2>(); break;
                case 3: launch_1blk.template operator()<3>(); break;
                case 4: launch_1blk.template operator()<4>(); break;
                default: launch_1blk.template operator()<5>(); break;
            }
            CUDA_CHECK(cudaGetLastError());
            tp_eager_spin_drain(ctx, is_capturing);
            return;
        }
        const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
        if (use_fp16) {
            if (time_on) {
                tp_exchange_spin_kernel<true, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<true, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        } else {
            if (time_on) {
                tp_exchange_spin_kernel<false, true><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            } else {
                tp_exchange_spin_kernel<false, false><<<n_tokens, block, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, (int) g_tp_n_max, 0, self_idx, wait_ticks);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        tp_eager_spin_drain(ctx, is_capturing);
        return;
    }

    // Fast hardware-SDMA double-buffered path for large ring-prefill exchanges (n_tokens > 1024).
    // Hosted MoE only runs for n_tokens <= ~819 (rows <= 8191): keeping SDMA strictly above 1024
    // guarantees zero ROCr SDMA-ring ABBA deadlock with moe_cache_worker's H2D fill stream while
    // keeping both ranks 100% lockstep on the exact same exchange path.
    static const bool sdma_on      = !getenv("GGML_TP_PREFILL_SDMA") || atoi(getenv("GGML_TP_PREFILL_SDMA")) != 0;
    GGML_DEV_ENV_INT(sdma_min_tok, "GGML_TP_SDMA_MIN_TOK", 1024);
    static const bool q8_pre       = !getenv("GGML_TP_PREFILL_Q8") || atoi(getenv("GGML_TP_PREFILL_Q8")) != 0;
    static const bool pipe_pre     = !getenv("GGML_TP_PREFILL_PIPE") || atoi(getenv("GGML_TP_PREFILL_PIPE")) != 0;
    if (sdma_on && !tp_same_gpu_mode() && n_tokens > sdma_min_tok && !is_capturing) {
        const bool use_q8 = q8_pre && use_fp16 && (n_embd % 32 == 0);
        bool sdma_ok = false;
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            sdma_ok = tp_eager_ensure_locked(ctx.device, self_idx, use_fp16, use_q8);
        }
        if (sdma_ok && use_q8) {
            const int n_chunks = (n_tokens + (int) g_tp_n_max - 1) / (int) g_tp_n_max;
            uint64_t chunk_mine[64];
            auto rows_of = [&](int c) {
                return std::min((int) g_tp_n_max, n_tokens - c * (int) g_tp_n_max);
            };
#if defined(GGML_USE_HIP)
            GGML_DEV_ENV_BOOL(p2p_env, "GGML_TP_PREFILL_P2P", true);
            if (p2p_env && g_tp_p2p_ok && n_chunks <= 64) {
                const int peer_idx  = 1 - self_idx;
                const int self_phys = ggml_cuda_info().devices[g_tp_p2p_devs[self_idx]].physical_device;
                const int peer_phys = ggml_cuda_info().devices[g_tp_p2p_devs[peer_idx]].physical_device;
                auto start_p2p = [&](int c) -> bool {
                    const int rows = rows_of(c);
                    const int row0 = c * (int) g_tp_n_max;
                    const uint64_t mine = ++g_tp_p2p_local[self_idx];
                    chunk_mine[c & 63] = mine;
                    const int slot = (int) (mine & 3ull);
                    const int buf  = c & 1;
                    const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);
                    const size_t tbytes = tp_q8_chunk_bytes(rows, n_embd);
                    // Wait until peer has consumed slot (mine - 4) before overwriting peer's VRAM slot.
                    const uint64_t t_wait0 = tp_now_ms();
                    while (g_tp_p2p_consumed[peer_idx].load(std::memory_order_acquire) + 4ull < mine) {
                        if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u ||
                            tp_now_ms() - t_wait0 > timeout_ms) {
                            return false;
                        }
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                    if (c >= 2) {
                        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), g_tp_d2h_ev[self_idx][buf], 0));
                    }
                    tp_f32_to_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d + (size_t) row0 * n_embd, g_tp_eager_q8_out[self_idx][buf], n_embd, sbytes);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(g_tp_quant_ev[self_idx][buf], ctx.stream()));
                    CUDA_CHECK(cudaStreamWaitEvent(g_tp_d2h_stream[self_idx], g_tp_quant_ev[self_idx][buf], 0));
                    CUDA_CHECK(hipMemcpyPeerAsync(
                        g_tp_eager_q8_in[peer_idx][slot], peer_phys,
                        g_tp_eager_q8_out[self_idx][buf], self_phys,
                        tbytes, g_tp_d2h_stream[self_idx]));
                    CUDA_CHECK(cudaEventRecord(g_tp_d2h_ev[self_idx][buf], g_tp_d2h_stream[self_idx]));
                    return true;
                };

                bool p2p_ok = start_p2p(0);
                if (p2p_ok && pipe_pre && 1 < n_chunks) {
                    p2p_ok = start_p2p(1);
                }
                for (int c = 0; c < n_chunks; ++c) {
                    // Release slot (c - 2) BEFORE start_p2p(c + 2) waits on peer's consumed counter;
                    // otherwise n_chunks >= 5 with 4 P2P slots deadlocks at c == 2 (mine = base + 5).
                    if (c >= 2) {
                        const uint64_t old_mine = chunk_mine[(c - 2) & 63];
                        const int old_slot = (int) (old_mine & 3ull);
                        CUDA_CHECK(cudaEventSynchronize(g_tp_add_ev[self_idx][old_slot]));
                        g_tp_p2p_consumed[self_idx].store(old_mine, std::memory_order_release);
                    }
                    const int rows = rows_of(c);
                    const int row0 = c * (int) g_tp_n_max;
                    const uint64_t mine = chunk_mine[c & 63];
                    const int slot = (int) (mine & 3ull);
                    const int buf  = c & 1;
                    const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);

                    if (p2p_ok) {
                        if (!ggml_cuda_moe_hosted_wait(nullptr, (void *) g_tp_d2h_ev[self_idx][buf], ctx.device)) {
                            CUDA_CHECK(cudaEventSynchronize(g_tp_d2h_ev[self_idx][buf]));
                        }
                        g_tp_p2p_sent[self_idx].store(mine, std::memory_order_release);
                    }
                    const uint64_t t0 = tp_now_ms();
                    bool ok = p2p_ok;
                    while (ok && g_tp_p2p_sent[peer_idx].load(std::memory_order_acquire) < mine) {
                        if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u) {
                            ok = false;
                            break;
                        }
                        if (tp_now_ms() - t0 > timeout_ms) {
                            ok = false;
                            tp_hdr * h = tp_hdr_ptr();
                            if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                                h->rank = self_idx; h->row = row0;
                                h->mine = (uint32_t) mine;
                                h->peer = (uint32_t) g_tp_p2p_sent[peer_idx].load(std::memory_order_relaxed);
                            }
                            break;
                        }
#if defined(__x86_64__)
                        __builtin_ia32_pause();
#endif
                    }
                    // Queue c+2 (or c+1 if !pipe_pre) BEFORE launching add so quant(c+2)+P2P(c+2) overlap with add(c).
                    const int next_c = pipe_pre ? (c + 2) : (c + 1);
                    if (p2p_ok && next_c < n_chunks) {
                        p2p_ok = start_p2p(next_c);
                    }
                    tp_eager_add_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_q8_in[self_idx][slot], n_embd, sbytes, row0, ok ? 1 : 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(g_tp_add_ev[self_idx][slot], ctx.stream()));
                    g_tp_add_ev_used[self_idx][slot] = true;
                }
                CUDA_CHECK(cudaStreamSynchronize(g_tp_d2h_stream[self_idx]));
                const int tail_start = std::max(0, n_chunks - 2);
                for (int tc = tail_start; tc < n_chunks; ++tc) {
                    const uint64_t old_mine = chunk_mine[tc & 63];
                    const int old_slot = (int) (old_mine & 3ull);
                    CUDA_CHECK(cudaEventSynchronize(g_tp_add_ev[self_idx][old_slot]));
                    g_tp_p2p_consumed[self_idx].store(old_mine, std::memory_order_release);
                }
                return;
            }
#endif
            auto start_d2h = [&](int c) {
                const int rows = rows_of(c);
                const int row0 = c * (int) g_tp_n_max;
                const uint64_t mine = ++g_tp_eager_local[self_idx];
                chunk_mine[c & 63] = mine;
                const int slot = (int) (mine & 7ull);
                const int buf  = c & 1;
                const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);
                const size_t tbytes = tp_q8_chunk_bytes(rows, n_embd);
                if (c >= 2) {
                    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), g_tp_d2h_ev[self_idx][buf], 0));
                }
                tp_f32_to_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                    self_d + (size_t) row0 * n_embd, g_tp_eager_q8_out[self_idx][buf], n_embd, sbytes);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(g_tp_quant_ev[self_idx][buf], ctx.stream()));
                CUDA_CHECK(cudaStreamWaitEvent(g_tp_d2h_stream[self_idx], g_tp_quant_ev[self_idx][buf], 0));
                CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][slot], g_tp_eager_q8_out[self_idx][buf],
                    tbytes, cudaMemcpyDeviceToHost, g_tp_d2h_stream[self_idx]));
                CUDA_CHECK(cudaEventRecord(g_tp_d2h_ev[self_idx][buf], g_tp_d2h_stream[self_idx]));
            };
            start_d2h(0);
            // Pre-issue chunk 1 BEFORE blocking on chunk 0 so quant(1)+D2H(1) overlap with D2H(0)+peer sync!
            if (pipe_pre && 1 < n_chunks) {
                start_d2h(1);
            }
            for (int c = 0; c < n_chunks; ++c) {
                const int rows = rows_of(c);
                const int row0 = c * (int) g_tp_n_max;
                const uint64_t mine = chunk_mine[c & 63];
                const int slot = (int) (mine & 7ull);
                const int buf  = c & 1;
                const int sbytes = (int) tp_q8_scales_bytes(rows, n_embd);
                const size_t tbytes = tp_q8_chunk_bytes(rows, n_embd);

                if (!ggml_cuda_moe_hosted_wait(nullptr, (void *) g_tp_d2h_ev[self_idx][buf], ctx.device)) {
                    CUDA_CHECK(cudaEventSynchronize(g_tp_d2h_ev[self_idx][buf]));
                }
                g_tp_eager_seq[self_idx].store(mine, std::memory_order_release);
                const uint64_t t0 = tp_now_ms();
                bool ok = true;
                while (g_tp_eager_seq[1 - self_idx].load(std::memory_order_acquire) < mine) {
                    if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u) {
                        ok = false;
                        break;
                    }
                    if (tp_now_ms() - t0 > timeout_ms) {
                        ok = false;
                        tp_hdr * h = tp_hdr_ptr();
                        if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                            h->rank = self_idx; h->row = row0;
                            h->mine = (uint32_t) mine;
                            h->peer = (uint32_t) g_tp_eager_seq[1 - self_idx].load(std::memory_order_relaxed);
                        }
                        break;
                    }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                static const bool fulldup = !getenv("GGML_TP_PREFILL_FULLDUP") || atoi(getenv("GGML_TP_PREFILL_FULLDUP")) != 0;
                if (fulldup) {
                    // Kick off H2D(c) immediately on dedicated h2d_stream so it overlaps quant(c+2)+D2H(c+2).
                    if (ok) {
                        if (g_tp_add_ev_used[self_idx][buf]) {
                            CUDA_CHECK(cudaStreamWaitEvent(g_tp_h2d_stream[self_idx], g_tp_add_ev[self_idx][buf], 0));
                        }
                        CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_q8_in[self_idx][buf], g_tp_eager_pay[1 - self_idx][slot],
                            tbytes, cudaMemcpyHostToDevice, g_tp_h2d_stream[self_idx]));
                        CUDA_CHECK(cudaEventRecord(g_tp_h2d_ev[self_idx][buf], g_tp_h2d_stream[self_idx]));
                    }
                    if (pipe_pre && c + 2 < n_chunks) {
                        start_d2h(c + 2);
                    }
                    if (ok) {
                        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), g_tp_h2d_ev[self_idx][buf], 0));
                    }
                    tp_eager_add_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_q8_in[self_idx][buf], n_embd, sbytes, row0, ok ? 1 : 0);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(g_tp_add_ev[self_idx][buf], ctx.stream()));
                    g_tp_add_ev_used[self_idx][buf] = true;
                    if (!pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                } else {
                    if (pipe_pre && c + 2 < n_chunks) {
                        start_d2h(c + 2);
                    }
                    if (ok) {
                        CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_q8_in[self_idx][0], g_tp_eager_pay[1 - self_idx][slot],
                            tbytes, cudaMemcpyHostToDevice, ctx.stream()));
                    }
                    tp_eager_add_q8_0_kernel<<<rows, 256, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_q8_in[self_idx][0], n_embd, sbytes, row0, ok ? 1 : 0);
                    CUDA_CHECK(cudaGetLastError());
                    if (!pipe_pre && c + 1 < n_chunks) {
                        start_d2h(c + 1);
                    }
                }
            }
            static const bool fulldup_sync = !getenv("GGML_TP_PREFILL_FULLDUP") || atoi(getenv("GGML_TP_PREFILL_FULLDUP")) != 0;
            CUDA_CHECK(cudaStreamSynchronize(g_tp_d2h_stream[self_idx]));
            if (fulldup_sync) {
                CUDA_CHECK(cudaStreamSynchronize(g_tp_h2d_stream[self_idx]));
            }
            return;
        }
        if (sdma_ok) {
            const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
            struct tp_sdma_acc {
                hipEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
                bool add_pending = false;
                double pub_us = 0, add_us = 0, wait_us = 0;
                int n = 0;
            };
            static tp_sdma_acc sacc[2];
            tp_sdma_acc * ta = time_on ? &sacc[self_idx] : nullptr;
            if (ta && !ta->pub0) {
                CUDA_CHECK(hipEventCreate(&ta->pub0));
                CUDA_CHECK(hipEventCreate(&ta->pub1));
                CUDA_CHECK(hipEventCreate(&ta->add0));
                CUDA_CHECK(hipEventCreate(&ta->add1));
            }
            static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;
            for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
                const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
                const uint64_t mine = ++g_tp_eager_local[self_idx];
                const int parity = (int) (mine & 3ull);
                if (ta) { CUDA_CHECK(hipEventRecord(ta->pub0, ctx.stream())); }
                if (use_fp16) {
                    tp_f32_to_f16_kernel<<<rows, std::min(n_embd / 8, 256), 0, ctx.stream()>>>(
                        self_d + (size_t) row0 * n_embd, g_tp_eager_f16[self_idx], n_embd);
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], g_tp_eager_f16[self_idx],
                        (size_t) rows * n_embd * sizeof(half), cudaMemcpyDeviceToHost, ctx.stream()));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(g_tp_eager_pay[self_idx][parity], self_d + (size_t) row0 * n_embd,
                        (size_t) rows * n_embd * sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
                }
                if (ta) { CUDA_CHECK(hipEventRecord(ta->pub1, ctx.stream())); }
                if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
                    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                }
                if (ta) {
                    float ms = 0;
                    CUDA_CHECK(hipEventElapsedTime(&ms, ta->pub0, ta->pub1));
                    ta->pub_us += (double) ms * 1000.0;
                    if (ta->add_pending) {
                        CUDA_CHECK(hipEventElapsedTime(&ms, ta->add0, ta->add1));
                        ta->add_us += (double) ms * 1000.0;
                        ta->add_pending = false;
                    }
                }
                g_tp_eager_seq[self_idx].store(mine, std::memory_order_release);
                const uint64_t t0 = tp_now_ms();
                uint64_t wait_t0_us = 0;
                if (ta) {
                    wait_t0_us = tp_now_us();
                }
                bool ok = true;
                while (g_tp_eager_seq[1 - self_idx].load(std::memory_order_acquire) < mine) {
                    if (__atomic_load_n(&tp_hdr_ptr()->err, __ATOMIC_ACQUIRE) != 0u) {
                        ok = false;
                        break;
                    }
                    if (tp_now_ms() - t0 > timeout_ms) {
                        ok = false;
                        tp_hdr * h = tp_hdr_ptr();
                        if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                            h->rank = self_idx; h->row = row0;
                            h->mine = (uint32_t) mine;
                            h->peer = (uint32_t) g_tp_eager_seq[1 - self_idx].load(std::memory_order_relaxed);
                        }
                        break;
                    }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
                if (ta) { CUDA_CHECK(hipEventRecord(ta->add0, ctx.stream())); }
                if (use_fp16) {
                    tp_eager_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                } else {
                    tp_eager_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(
                        self_d, dst_d, g_tp_eager_dev[1 - self_idx][parity], n_embd, row0, ok ? 1 : 0);
                }
                CUDA_CHECK(cudaGetLastError());
                if (ta) {
                    CUDA_CHECK(hipEventRecord(ta->add1, ctx.stream()));
                    ta->add_pending = true;
                    const uint64_t now_us = tp_now_us();
                    ta->wait_us += (double) now_us - (double) wait_t0_us;
                    ta->n += 1;
                    if (ta->n % eager_stride == 0) {
                        const double inv = 1.0 / (double) eager_stride;
                        fprintf(stderr, "tp sdma: rank %d  publish %.2f us, peer wait %.2f us, add %.2f us\n",
                                self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                        ta->pub_us = ta->add_us = ta->wait_us = 0;
                    }
                }
            }
            return;
        }
    }

    // GGML_TP_DECODE_Q8: the eager form of the Q8 exchange for the batches the captured path takes (same format)
    {
        static const bool dec_q8 = getenv("GGML_TP_DECODE_Q8") && atoi(getenv("GGML_TP_DECODE_Q8")) != 0;
        static const bool one_blk = !getenv("GGML_TP_SPIN_1BLK") || atoi(getenv("GGML_TP_SPIN_1BLK")) != 0;
        const int max_chunks_q8 = (n_tokens * n_embd / 8 + 1023) / 1024;
        if (dec_q8 && one_blk && n_tokens <= GGML_CUDA_TP_P2P_DEC_MAX_TOK && n_tokens <= (int) g_tp_n_max && n_embd % 256 == 0 &&
                max_chunks_q8 >= 1 && max_chunks_q8 <= 5 && pay == g_tp_pay) {
            auto launch_ph = [&]<int MC, int PH>(int ok_in) {
                tp_exchange_spin_1blk_q8_kernel<false, MC, PH><<<1, 1024, 0, ctx.stream()>>>(
                    self_d, dst_d, seq, pay, hdr, n_embd, n_tokens, (int) g_tp_n_max, self_idx, 0, ok_in);
            };
            auto launch = [&]<int PH>(int ok_in) {
                switch (max_chunks_q8) {
                    case 1: launch_ph.template operator()<1, PH>(ok_in); break;
                    case 2: launch_ph.template operator()<2, PH>(ok_in); break;
                    case 3: launch_ph.template operator()<3, PH>(ok_in); break;
                    case 4: launch_ph.template operator()<4, PH>(ok_in); break;
                    default: launch_ph.template operator()<5, PH>(ok_in); break;
                }
            };
            launch.template operator()<1>(1);
            CUDA_CHECK(cudaGetLastError());
            if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            }
            const uint64_t t0 = tp_now_ms();
            int bad = -1;
            uint32_t bad_mine = 0, bad_peer = 0;
            for (int r = 0; r < n_tokens && bad < 0; ++r) {
                const uint32_t mine = ((volatile uint32_t *) seq)[self_idx * (int) g_tp_n_max + r];
                uint32_t peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
                while ((int32_t) (peer - mine) < 0) {
                    if (tp_now_ms() - t0 > timeout_ms) {
                        bad = r; bad_mine = mine; bad_peer = peer;
                        break;
                    }
                    peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
                }
            }
            if (bad >= 0) {
                tp_hdr * h = tp_hdr_ptr();
                if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                    h->rank = self_idx; h->row = bad; h->mine = bad_mine; h->peer = bad_peer;
                }
            }
            launch.template operator()<2>(bad < 0 ? 1 : 0);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }

    // Eager / prefill fallback: deadlock-safe publish + host wait + add (vectorized 16B transfers).
    const int block = use_fp16 ? std::min(n_embd / 8, 256) : std::min(n_embd / 4, 256);
    struct tp_time_acc {
        hipEvent_t pub0 = nullptr, pub1 = nullptr, add0 = nullptr, add1 = nullptr;
        bool add_pending = false;
        double pub_us = 0, add_us = 0, wait_us = 0;
        int n = 0;
    };
    static tp_time_acc acc[2];
    tp_time_acc * ta = time_on ? &acc[self_idx] : nullptr;
    if (ta && !ta->pub0) {
        CUDA_CHECK(hipEventCreate(&ta->pub0));
        CUDA_CHECK(hipEventCreate(&ta->pub1));
        CUDA_CHECK(hipEventCreate(&ta->add0));
        CUDA_CHECK(hipEventCreate(&ta->add1));
    }
    static const int eager_stride = getenv("GGML_TP_TIME_N") ? std::max(1, atoi(getenv("GGML_TP_TIME_N"))) : 96;

    for (int row0 = 0; row0 < n_tokens; row0 += (int) g_tp_n_max) {
        const int rows = std::min((int) g_tp_n_max, n_tokens - row0);
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub0, ctx.stream()));
        }
        if (use_fp16) {
            tp_publish_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        } else {
            tp_publish_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->pub1, ctx.stream()));
        }
        if (!ggml_cuda_moe_hosted_wait((void *) ctx.stream(), nullptr, ctx.device)) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        }
        if (ta) {
            float ms = 0;
            CUDA_CHECK(hipEventElapsedTime(&ms, ta->pub0, ta->pub1));
            ta->pub_us += (double) ms * 1000.0;
            if (ta->add_pending) {
                CUDA_CHECK(hipEventElapsedTime(&ms, ta->add0, ta->add1));
                ta->add_us += (double) ms * 1000.0;
                ta->add_pending = false;
            }
        }

        const bool relock_same = tp_same_gpu_mode() && g_tp_same_gpu_held > 0;
        if (relock_same) {
            g_tp_same_gpu_mu.unlock();
        }
        const uint64_t t0 = tp_now_ms();
        uint64_t wait_t0_us = 0;
        if (ta) {
            wait_t0_us = tp_now_us();
        }
        int bad = -1;
        uint32_t bad_mine = 0, bad_peer = 0;
        for (int r = 0; r < rows; ++r) {
            const uint32_t mine = ((volatile uint32_t *) seq)[self_idx * (int) g_tp_n_max + r];
            uint32_t peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            while ((int32_t) (peer - mine) < 0) {
                if (tp_now_ms() - t0 > timeout_ms) {
                    bad = row0 + r;
                    bad_mine = mine;
                    bad_peer = peer;
                    break;
                }
                peer = __atomic_load_n(&seq[(1 - self_idx) * (int) g_tp_n_max + r], __ATOMIC_ACQUIRE);
            }
            if (bad >= 0) {
                break;
            }
        }
        if (relock_same) {
            g_tp_same_gpu_mu.lock();
        }
        if (bad >= 0) {
            tp_hdr * h = tp_hdr_ptr();
            if (__sync_bool_compare_and_swap(&h->err, 0u, 1u)) {
                h->rank = self_idx;
                h->row  = bad;
                h->mine = bad_mine;
                h->peer = bad_peer;
            }
        }
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->add0, ctx.stream()));
        }
        if (use_fp16) {
            tp_add_kernel<true><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        } else {
            tp_add_kernel<false><<<rows, block, 0, ctx.stream()>>>(self_d, dst_d, seq, pay, n_embd, (int) g_tp_n_max, row0, self_idx, bad < 0);
        }
        CUDA_CHECK(cudaGetLastError());
        if (ta) {
            CUDA_CHECK(hipEventRecord(ta->add1, ctx.stream()));
            ta->add_pending = true;
            const uint64_t now_us = tp_now_us();
            ta->wait_us += (double) now_us - (double) wait_t0_us;
            ta->n += 1;
            if (ta->n % eager_stride == 0) {
                const double inv = 1.0 / (double) eager_stride;
                fprintf(stderr, "tp eager: rank %d  per exchange publish %.2f us, peer wait %.2f us, add %.2f us\n",
                        self_idx, ta->pub_us * inv, ta->wait_us * inv, ta->add_us * inv);
                ta->pub_us = ta->add_us = ta->wait_us = 0;
            }
        }
    }
}
