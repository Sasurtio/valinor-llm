// Unit tests for WP 1.4 (AVX-512 CPU MoE) and WP 3.1/3.2/3.3/3.4 (Column-Major Striped MXFP4 Sparse W2)
// Run with `--cpu-only` for strictly offline CPU verification (no GPU touched).

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "../ggml/src/ggml-moe-mxfp4-col.h"
#define GGML_NEMOCHONK_MOE_CPU_KERNELS_ONLY
#include "../ggml/src/ggml-cpu/nemochonk-moe-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_f32(uint32_t & s, float lo, float hi) {
    const float u = (float) (xorshift32(s) & 0x00FFFFFFu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static float ref_e8m0_to_f32(uint8_t e) {
    const uint32_t bits = (e == 0u) ? 0x00400000u : ((uint32_t) e << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static double ref_mxfp4_row_elem(const block_mxfp4 * blocks, int64_t nb, int64_t row, int64_t col) {
    static const double lut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    const int64_t cb = col / 32;
    const int64_t ci = col % 32;
    const block_mxfp4 & b = blocks[row * nb + cb];
    const uint8_t byte = b.qs[ci & 15];
    const uint8_t code = (ci < 16) ? (byte & 0x0Fu) : (uint8_t) (byte >> 4);
    return lut[code] * (double) ref_e8m0_to_f32(b.e);
}

static int test_repack_exact() {
    const int64_t I_cols = 4096;
    const int64_t L_rows = 768;
    const int64_t nb     = I_cols / 32;
    if (!ggml_mxfp4_col_shape_ok(I_cols, L_rows)) {
        fprintf(stderr, "FAIL: ggml_mxfp4_col_shape_ok returned false\n");
        return 1;
    }
    const size_t total = ggml_mxfp4_col_total_bytes(I_cols, L_rows);
    if (total != (size_t) L_rows * (size_t) nb * sizeof(block_mxfp4)) {
        fprintf(stderr, "FAIL: byte size mismatch %zu vs %zu\n", total, (size_t) L_rows * (size_t) nb * sizeof(block_mxfp4));
        return 1;
    }

    std::vector<block_mxfp4> row_w((size_t) L_rows * (size_t) nb);
    uint32_t rng = 0x13579BDFu;
    for (auto & b : row_w) {
        b.e = (uint8_t) (118 + (xorshift32(rng) % 20)); // realistic scale exponents
        for (int j = 0; j < 16; ++j) {
            b.qs[j] = (uint8_t) (xorshift32(rng) & 0xFFu);
        }
    }

    std::vector<uint8_t> col_w(total);
    ggml_repack_mxfp4_row_to_col(row_w.data(), col_w.data(), I_cols, L_rows);

    // Verify every single element bit-for-bit against row-major decode!
    for (int64_t r = 0; r < L_rows; ++r) {
        for (int64_t c = 0; c < I_cols; ++c) {
            const float got = ggml_mxfp4_col_get_elem(col_w.data(), I_cols, L_rows, r, c);
            const float ref = (float) ref_mxfp4_row_elem(row_w.data(), nb, r, c);
            if (got != ref && !(got == 0.0f && ref == 0.0f)) {
                fprintf(stderr, "FAIL: repack mismatch at (r=%lld, c=%lld): got=%g ref=%g\n",
                        (long long) r, (long long) c, (double) got, (double) ref);
                return 1;
            }
        }
    }
    printf("PASS: test_repack_exact (768x4096 = 3,145,728 elements bit-exact)\n");
    return 0;
}

static int test_clamped_relu2_and_sparse_w2() {
    const int64_t L_rows = 768;
    const int64_t I_cols = 4096;
    const int64_t nb     = I_cols / 32;
    const float clamp_lim = 16.0f;

    std::vector<block_mxfp4> row_w((size_t) L_rows * (size_t) nb);
    uint32_t rng = 0x2468ACE1u;
    for (auto & b : row_w) {
        b.e = (uint8_t) (121 + (xorshift32(rng) % 12));
        for (int j = 0; j < 16; ++j) {
            b.qs[j] = (uint8_t) (xorshift32(rng) & 0xFFu);
        }
    }
    std::vector<uint8_t> col_w(ggml_mxfp4_col_total_bytes(I_cols, L_rows));
    ggml_repack_mxfp4_row_to_col(row_w.data(), col_w.data(), I_cols, L_rows);

    // Create ~88% sparse activations (typical clamped ReLU^2 sparsity in NemoChonk)
    std::vector<float> pre_act((size_t) I_cols);
    std::vector<float> act((size_t) I_cols);
    int n_nz = 0;
    for (int64_t c = 0; c < I_cols; ++c) {
        // 88% negative -> exact zero after ReLU^2, 12% positive
        const float u = rand_f32(rng, 0.0f, 1.0f);
        pre_act[c] = (u < 0.88f) ? rand_f32(rng, -5.0f, 0.0f) : rand_f32(rng, 0.01f, 20.0f);
        if (pre_act[c] > 0.0f) {
            const float t = clamp_lim * std::tanh(pre_act[c] / clamp_lim);
            act[c] = t * t;
            n_nz++;
        } else {
            act[c] = 0.0f;
        }
    }

    // Test vectorized clamped ReLU^2 helper vs FP64 reference
#if defined(__AVX512F__)
    {
        std::vector<float> act_vec(I_cols);
        const float inv_clamp = 1.0f / clamp_lim;
        for (int64_t c = 0; c < I_cols; c += 16) {
            __m512 vx = _mm512_loadu_ps(pre_act.data() + c);
            __m512 vy = nemochonk_clamped_relu2_avx512(vx, clamp_lim, inv_clamp);
            _mm512_storeu_ps(act_vec.data() + c, vy);
        }
        double max_abs = 0.0, max_rel = 0.0;
        for (int64_t c = 0; c < I_cols; ++c) {
            double ref = 0.0;
            if (pre_act[c] > 0.0f) {
                double t = (double) clamp_lim * std::tanh((double) pre_act[c] / (double) clamp_lim);
                ref = t * t;
            }
            const double err = std::abs((double) act_vec[c] - ref);
            max_abs = std::max(max_abs, err);
            if (ref > 1e-6) {
                max_rel = std::max(max_rel, err / ref);
            }
            if (pre_act[c] <= 0.0f && act_vec[c] != 0.0f) {
                fprintf(stderr, "FAIL: non-zero output for negative input at c=%lld: %g\n", (long long) c, (double) act_vec[c]);
                return 1;
            }
        }
        if (max_rel > 1e-4) {
            fprintf(stderr, "FAIL: nemochonk_clamped_relu2_avx512 max_rel=%g (max_abs=%g)\n", max_rel, max_abs);
            return 1;
        }
        printf("PASS: test_clamped_relu2_avx512 (nz=%d/%lld = %.1f%%, max_rel=%.2e)\n",
               n_nz, (long long) I_cols, 100.0 * n_nz / I_cols, max_rel);
    }
#endif

    // FP64 reference W2 * act
    std::vector<double> ref_out((size_t) L_rows, 0.0);
    for (int64_t r = 0; r < L_rows; ++r) {
        double sum = 0.0;
        for (int64_t c = 0; c < I_cols; ++c) {
            if (act[c] == 0.0f) continue;
            sum += ref_mxfp4_row_elem(row_w.data(), nb, r, c) * (double) act[c];
        }
        ref_out[r] = sum;
    }

    auto verify_sparse_w2 = [&](const char * label, const std::vector<float> & got_out) -> int {
        double l2_err = 0.0, l2_ref = 0.0, max_rel = 0.0;
        for (int64_t r = 0; r < L_rows; ++r) {
            const double d = (double) got_out[r] - ref_out[r];
            l2_err += d * d;
            l2_ref += ref_out[r] * ref_out[r];
            if (std::abs(ref_out[r]) > 1e-3) {
                max_rel = std::max(max_rel, std::abs(d) / std::abs(ref_out[r]));
            }
        }
        const double rel_l2 = std::sqrt(l2_err / std::max(l2_ref, 1e-12));
        if (rel_l2 > 1e-4) {
            fprintf(stderr, "FAIL: %s rel_l2=%.6e (max_rel=%.6e)\n", label, rel_l2, max_rel);
            return 1;
        }
        printf("PASS: %s (rel_l2=%.2e, max_rel=%.2e)\n", label, rel_l2, max_rel);
        return 0;
    };

    const int64_t n_stripes = L_rows / 128;
    // 1) Scalar sparse W2
    {
        std::vector<int32_t> active;
        for (int64_t c = 0; c < I_cols; ++c) if (act[c] != 0.0f) active.push_back((int32_t) c);
        std::vector<float> got_out((size_t) L_rows, 0.0f);
        for (int64_t p = 0; p < n_stripes; ++p) {
            nemochonk_sparse_w2_stripe_scalar(col_w.data(), I_cols, L_rows, p, act.data(), active.data(), (int) active.size(), got_out.data() + p * 128);
        }
        if (verify_sparse_w2("test_cpu_sparse_w2_scalar", got_out) != 0) return 1;
    }
#if defined(__AVX2__)
    // 2) AVX2 sparse W2
    {
        std::vector<int32_t> active((size_t) I_cols);
        const int na = nemochonk_compact_nonzero_avx2(act.data(), I_cols, active.data());
        if (na != n_nz) {
            fprintf(stderr, "FAIL: nemochonk_compact_nonzero_avx2 got %d expected %d\n", na, n_nz);
            return 1;
        }
        std::vector<float> got_out((size_t) L_rows, 0.0f);
        for (int64_t p = 0; p < n_stripes; ++p) {
            nemochonk_sparse_w2_stripe_avx2(col_w.data(), I_cols, L_rows, p, act.data(), active.data(), na, got_out.data() + p * 128);
        }
        if (verify_sparse_w2("test_cpu_sparse_w2_avx2", got_out) != 0) return 1;
    }
#endif
#if defined(__AVX512F__)
    // 3) AVX-512 sparse W2
    {
        std::vector<int32_t> active((size_t) I_cols);
        const int na = nemochonk_compact_nonzero_avx512(act.data(), I_cols, active.data());
        if (na != n_nz) {
            fprintf(stderr, "FAIL: nemochonk_compact_nonzero_avx512 got %d expected %d\n", na, n_nz);
            return 1;
        }
        std::vector<float> got_out((size_t) L_rows, 0.0f);
        for (int64_t p = 0; p < n_stripes; ++p) {
            nemochonk_sparse_w2_stripe_avx512(col_w.data(), I_cols, L_rows, p, act.data(), active.data(), na, got_out.data() + p * 128);
        }
        if (verify_sparse_w2("test_cpu_sparse_w2_avx512", got_out) != 0) return 1;
    }

    // 4) Direct-LUT AVX-512 MXFP4 GEMV (row-major W1: [768, 512] * x[768]) vs FP64 reference!
    {
        const int64_t K = 768;
        const int64_t N = 512;
        const int64_t knb = K / 32;
        std::vector<block_mxfp4> w1((size_t) N * (size_t) knb);
        for (auto & b : w1) {
            b.e = (uint8_t) (123 + (xorshift32(rng) % 10));
            for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (xorshift32(rng) & 0xFFu);
        }
        std::vector<float> x((size_t) K);
        for (int64_t k = 0; k < K; ++k) x[k] = rand_f32(rng, -2.0f, 2.0f);

        std::vector<float> y_got((size_t) N, 0.0f);
        for (int64_t n = 0; n < N; ++n) {
            y_got[n] = nemochonk_vec_dot_mxfp4_f32_avx512((int) K, w1.data() + n * knb, x.data());
        }

        double g_err = 0.0, g_ref = 0.0;
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref += ref_mxfp4_row_elem(w1.data(), knb, n, k) * (double) x[k];
            }
            const double d = (double) y_got[n] - ref;
            g_err += d * d;
            g_ref += ref * ref;
        }
        const double g_rel = std::sqrt(g_err / std::max(g_ref, 1e-12));
        if (g_rel > 1e-4) {
            fprintf(stderr, "FAIL: nemochonk_vec_dot_mxfp4_f32_avx512 rel_l2=%.6e\n", g_rel);
            return 1;
        }
        printf("PASS: test_cpu_mxfp4_gemv_avx512 (rel_l2=%.2e)\n", g_rel);
    }

    // 5) Multi-token L1-resident AVX-512 GEMM (4 tokens) vs FP64 reference!
    {
        const int64_t K = 768;
        const int64_t N = 256;
        const int64_t M = 4;
        const int64_t knb = K / 32;
        std::vector<block_mxfp4> w1((size_t) N * (size_t) knb);
        for (auto & b : w1) {
            b.e = (uint8_t) (123 + (xorshift32(rng) % 10));
            for (int j = 0; j < 16; ++j) b.qs[j] = (uint8_t) (xorshift32(rng) & 0xFFu);
        }
        std::vector<float> xm((size_t) M * (size_t) K);
        for (auto & v : xm) v = rand_f32(rng, -2.0f, 2.0f);
        const float * xptrs[4] = { xm.data(), xm.data() + K, xm.data() + 2 * K, xm.data() + 3 * K };
        std::vector<float> ym((size_t) M * (size_t) N, 0.0f);
        alignas(64) float w_l1[768];
        for (int64_t n = 0; n < N; ++n) {
            float row_out[4] = {};
            nemochonk_vec_dot_mxfp4_f32_multi_avx512((int) K, row_out, w1.data() + n * knb, xptrs, (int) M, w_l1);
            for (int64_t m = 0; m < M; ++m) ym[(size_t) m * N + n] = row_out[m];
        }

        double m_err = 0.0, m_ref = 0.0;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double ref = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    ref += ref_mxfp4_row_elem(w1.data(), knb, n, k) * (double) xptrs[m][k];
                }
                const double d = (double) ym[(size_t) m * N + n] - ref;
                m_err += d * d;
                m_ref += ref * ref;
            }
        }
        const double m_rel = std::sqrt(m_err / std::max(m_ref, 1e-12));
        if (m_rel > 1e-4) {
            fprintf(stderr, "FAIL: nemochonk_vec_dot_mxfp4_f32_multi_avx512 rel_l2=%.6e\n", m_rel);
            return 1;
        }
        printf("PASS: test_cpu_mxfp4_gemm_multi_avx512 (M=4, rel_l2=%.2e)\n", m_rel);
    }
#endif

    return 0;
}

int main(int argc, char ** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) {
            cpu_only = true;
        }
    }
    if (test_repack_exact() != 0) {
        return 1;
    }
    if (test_clamped_relu2_and_sparse_w2() != 0) {
        return 1;
    }
    if (!cpu_only) {
        printf("NOTE: GPU decode/prefill sparse W2 checks are validated via test-backend-ops / replay_kl on live GPU.\n");
    }
    printf("ALL TESTS PASSED (cpu_only=%d)\n", (int) cpu_only);
    return 0;
}
