// WP 5.4: Standalone Pre-Split Planar Q8_0 vs Interleaved Q8_0 Microbenchmark (T = 1, 2, 4, 8).
// Evaluates coalesced 16-byte uint4 planar Q8_0 loads + `#pragma unroll 1` + multi-token weight reuse
// against standard 34-byte interleaved block_q8_0 DP4A GEMV across RDNA3 (gfx1100) and RDNA4 (gfx1201).
// Do NOT merge into production mmvq.cu until live A-B-A hardware results beat existing mmvq cleanly.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Standalone implementations for internal ggml-cuda helper hooks referenced by common.cuh macros.
bool ggml_cuda_vtrack_on = false;
void ggml_cuda_vtrack_alloc(void *, size_t) {}
void ggml_cuda_vtrack_free(void *) {}
[[noreturn]] void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "HIP/CUDA error: %s at %s:%d (%s): %s\n", stmt, file, line, func, msg);
    std::abort();
}

namespace {

static __device__ __forceinline__ int dp4a_s8(const int a, const int b, const int c) {
    return ggml_cuda_dp4a(a, b, c);
}

// Baseline 1: Standard interleaved 34-byte block_q8_0 x block_q8_1 (T tokens reusing weights).
template <int T>
static __global__ void __launch_bounds__(128, 2)
k_q8_interleaved_dp4a(
        const block_q8_0 * __restrict__ W,
        const block_q8_1 * __restrict__ X,
        float * __restrict__ Y,
        const int N,
        const int n_blks) {
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + wave;
    if (row >= N) {
        return;
    }
    const block_q8_0 * wr = W + (size_t) row * n_blks;
    const int iqs = (lane & 3) * 2;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int kb = lane >> 2; kb < n_blks; kb += 8) {
        const block_q8_0 * b = wr + kb;
        const float dw = __half2float(b->d);
        const int w0 = get_int_b2(b->qs, iqs + 0);
        const int w1 = get_int_b2(b->qs, iqs + 1);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * xb = X + (size_t) t * n_blks + kb;
            const int x0 = get_int_b4(xb->qs, iqs + 0);
            const int x1 = get_int_b4(xb->qs, iqs + 1);
            int s = dp4a_s8(w0, x0, 0);
            s     = dp4a_s8(w1, x1, s);
            acc[t] = fmaf((float) s, dw * __low2float(xb->ds), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            Y[(size_t) t * N + row] = s;
        }
    }
}

// Variant 2: Pre-split planar [N][K] int8 (pure 16-byte uint4 loads) + [N][K/32] half scales, DP4A x Q8_1.
template <int T>
static __global__ void __launch_bounds__(128, 2)
k_q8_planar_dp4a(
        const uint4 * __restrict__ W_qs,
        const half * __restrict__ W_sc,
        const block_q8_1 * __restrict__ X,
        float * __restrict__ Y,
        const int N,
        const int n_blks) {
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + wave;
    if (row >= N) {
        return;
    }
    const uint4 * wq_row = W_qs + (size_t) row * n_blks * 2;
    const half  * ws_row = W_sc + (size_t) row * n_blks;
    // 2 lanes per 32-byte block -> each lane loads one aligned 16-byte uint4 (16 int8 weights)!
    const int half_blk = lane & 1;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int kb = lane >> 1; kb < n_blks; kb += 16) {
        const uint4 w4 = wq_row[kb * 2 + half_blk];
        const float dw = __half2float(ws_row[kb]);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1 * xb = X + (size_t) t * n_blks + kb;
            const uint4 x4 = ((const uint4 *) xb->qs)[half_blk];
            int s = dp4a_s8((int) w4.x, (int) x4.x, 0);
            s     = dp4a_s8((int) w4.y, (int) x4.y, s);
            s     = dp4a_s8((int) w4.z, (int) x4.z, s);
            s     = dp4a_s8((int) w4.w, (int) x4.w, s);
            acc[t] = fmaf((float) s, dw * __low2float(xb->ds), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            Y[(size_t) t * N + row] = s;
        }
    }
}

// Variant 3: Pre-split planar Q8_0 (16-byte uint4 loads) x F32 direct (no Q8_1 quantization needed).
template <int T>
static __global__ void __launch_bounds__(128, 2)
k_q8_planar_f32(
        const uint4 * __restrict__ W_qs,
        const half * __restrict__ W_sc,
        const float4 * __restrict__ X,
        float * __restrict__ Y,
        const int N,
        const int n_blks) {
    const int wave = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * 4 + wave;
    if (row >= N) {
        return;
    }
    const uint4 * wq_row = W_qs + (size_t) row * n_blks * 2;
    const half  * ws_row = W_sc + (size_t) row * n_blks;
    const int half_blk   = lane & 1;
    const int K4         = n_blks * 8;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int kb = lane >> 1; kb < n_blks; kb += 16) {
        const uint4 w4 = wq_row[kb * 2 + half_blk];
        const float dw = __half2float(ws_row[kb]);
        const int base_x4 = kb * 8 + half_blk * 4;
        const int words[4] = { (int) w4.x, (int) w4.y, (int) w4.z, (int) w4.w };
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 * xt = X + (size_t) t * K4 + base_x4;
            float bsum = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = xt[q];
                const int w = words[q];
                bsum = fmaf((float) (int8_t) (w & 0xFF),         xv.x, bsum);
                bsum = fmaf((float) (int8_t) ((w >> 8) & 0xFF),  xv.y, bsum);
                bsum = fmaf((float) (int8_t) ((w >> 16) & 0xFF), xv.z, bsum);
                bsum = fmaf((float) (int8_t) ((w >> 24) & 0xFF), xv.w, bsum);
            }
            acc[t] = fmaf(bsum, dw, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            Y[(size_t) t * N + row] = s;
        }
    }
}

template <int T>
static void run_bench_shape(const char * label, int K, int N, int iters) {
    const int n_blks = K / QK8_0;
    std::vector<block_q8_0> h_w((size_t) N * n_blks);
    std::vector<int8_t>     h_wqs((size_t) N * K);
    std::vector<half>       h_wsc((size_t) N * n_blks);
    std::vector<float>      h_xf((size_t) T * K);
    std::vector<block_q8_1> h_xq((size_t) T * n_blks);

    uint32_t rng = 0x12345678u;
    auto next_f = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return ((float) (int32_t) (rng >> 8) / 8388608.0f) - 1.0f;
    };

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < n_blks; ++b) {
            const float d = 0.005f + 0.01f * fabsf(next_f());
            const half dh = __float2half(d);
            block_q8_0 & blk = h_w[(size_t) r * n_blks + b];
            blk.d = dh;
            h_wsc[(size_t) r * n_blks + b] = dh;
            for (int k = 0; k < QK8_0; ++k) {
                const int8_t q = (int8_t) (int) roundf(next_f() * 120.0f);
                blk.qs[k] = q;
                h_wqs[(size_t) r * K + b * QK8_0 + k] = q;
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < n_blks; ++b) {
            float amax = 0.0f, sum = 0.0f;
            float vals[QK8_0];
            for (int k = 0; k < QK8_0; ++k) {
                vals[k] = next_f();
                h_xf[(size_t) t * K + b * QK8_0 + k] = vals[k];
                amax = fmaxf(amax, fabsf(vals[k]));
                sum += vals[k];
            }
            const float d = amax / 127.0f;
            block_q8_1 & xb = h_xq[(size_t) t * n_blks + b];
            xb.ds = make_half2(__float2half(d), __float2half(sum));
            for (int k = 0; k < QK8_0; ++k) {
                xb.qs[k] = d > 0.0f ? (int8_t) roundf(vals[k] / d) : 0;
            }
        }
    }

    // FP64 reference on first 16 rows for quick accuracy check.
    std::vector<double> ref((size_t) T * 16, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 16 && r < N; ++r) {
            double acc = 0.0;
            for (int b = 0; b < n_blks; ++b) {
                const double dw = (double) __half2float(h_wsc[(size_t) r * n_blks + b]);
                const double dx = (double) __low2float(h_xq[(size_t) t * n_blks + b].ds);
                int s = 0;
                for (int k = 0; k < QK8_0; ++k) {
                    s += (int) h_wqs[(size_t) r * K + b * QK8_0 + k] * (int) h_xq[(size_t) t * n_blks + b].qs[k];
                }
                acc += (double) s * dw * dx;
            }
            ref[(size_t) t * 16 + r] = acc;
        }
    }

    block_q8_0 * d_w   = nullptr;
    uint4      * d_wqs = nullptr;
    half       * d_wsc = nullptr;
    block_q8_1 * d_xq  = nullptr;
    float4     * d_xf  = nullptr;
    float      * d_y   = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w,   h_w.size()   * sizeof(block_q8_0)));
    CUDA_CHECK(cudaMalloc(&d_wqs, h_wqs.size() * sizeof(int8_t)));
    CUDA_CHECK(cudaMalloc(&d_wsc, h_wsc.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_xq,  h_xq.size()  * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_xf,  h_xf.size()  * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,   (size_t) T * N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size()   * sizeof(block_q8_0), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wqs, h_wqs.data(), h_wqs.size() * sizeof(int8_t),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size() * sizeof(half),       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xq,  h_xq.data(),  h_xq.size()  * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xf,  h_xf.data(),  h_xf.size()  * sizeof(float),      cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev0, 0));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev1, 0));
    const unsigned grid = (unsigned) ((N + 3) / 4);
    const double bytes_w = (double) N * n_blks * sizeof(block_q8_0);
    std::vector<float> h_y((size_t) T * N);

    auto measure = [&](const char * name, auto fn) {
        for (int w = 0; w < 5; ++w) fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double us = (ms * 1000.0) / iters;
        const double gbps = (bytes_w / 1e9) / (us * 1e-6);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < 16 && r < N; ++r) {
                max_err = fmax(max_err, fabs((double) h_y[(size_t) t * N + r] - ref[(size_t) t * 16 + r]));
            }
        }
        printf("  %-18s T=%d  %7.1f us  %6.1f GB/s  max_err=%.2e\n", name, T, us, gbps, max_err);
    };

    printf("[%s] K=%d N=%d (%.1f MiB Q8_0)\n", label, K, N, bytes_w / 1048576.0);
    measure("interleaved_dp4a", [&]() { k_q8_interleaved_dp4a<T><<<grid, 128>>>(d_w, d_xq, d_y, N, n_blks); });
    measure("planar_dp4a",      [&]() { k_q8_planar_dp4a<T><<<grid, 128>>>(d_wqs, d_wsc, d_xq, d_y, N, n_blks); });
    measure("planar_f32",       [&]() { k_q8_planar_f32<T><<<grid, 128>>>(d_wqs, d_wsc, d_xf, d_y, N, n_blks); });

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_wqs));
    CUDA_CHECK(cudaFree(d_wsc));
    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xf));
    CUDA_CHECK(cudaFree(d_y));
}

} // namespace

int main(int argc, char ** argv) {
    int iters = 50;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = atoi(argv[++i]);
        }
    }
    struct shape { const char * name; int K; int N; };
    const shape shapes[] = {
        { "proj_3072x3072",   3072, 3072   },
        { "proj_3072x10240",  3072, 10240  },
        { "lm_head_3072x131k", 3072, 131072 },
    };
    for (const auto & s : shapes) {
        run_bench_shape<1>(s.name, s.K, s.N, iters);
        run_bench_shape<2>(s.name, s.K, s.N, iters);
        run_bench_shape<4>(s.name, s.K, s.N, iters);
        run_bench_shape<8>(s.name, s.K, s.N, iters);
    }
    return 0;
}
