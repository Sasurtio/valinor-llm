#include "common.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool read_bin_raw(const std::string & path, void * dst, size_t bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
        return false;
    }
    f.read(reinterpret_cast<char *>(dst), (std::streamsize) bytes);
    if (!f) {
        fprintf(stderr, "ERROR: short read from %s (wanted %zu bytes)\n", path.c_str(), bytes);
        return false;
    }
    return true;
}

template <typename T>
static std::vector<T> read_bin_vec(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
        return {};
    }
    const auto sz = f.tellg();
    if (sz < 0 || (size_t) sz % sizeof(T) != 0) {
        fprintf(stderr, "ERROR: invalid size for %s\n", path.c_str());
        return {};
    }
    std::vector<T> v((size_t) sz / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), sz);
    return v;
}

static double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

static float max_abs_diff(const float * a, const float * b, size_t n) {
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

// Mode 1: --mode nemochonk-tap --target <gguf> --tokens <i32.bin> --taps <i32.bin> --expected <f32.bin> [--tail N]
static int run_nemochonk_tap(int argc, char ** argv) {
    std::string target_path, tokens_path, taps_path, expected_path;
    uint32_t tail = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--target" && i + 1 < argc) target_path = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_path = argv[++i];
        else if (a == "--taps" && i + 1 < argc) taps_path = argv[++i];
        else if (a == "--expected" && i + 1 < argc) expected_path = argv[++i];
        else if (a == "--tail" && i + 1 < argc) tail = (uint32_t) std::atoi(argv[++i]);
    }
    auto tokens = read_bin_vec<int32_t>(tokens_path);
    auto tap_ids = read_bin_vec<int32_t>(taps_path);
    auto expected = read_bin_vec<float>(expected_path);
    if (tokens.empty() || tap_ids.empty() || expected.empty()) {
        return 1;
    }

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(target_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load target model %s\n", target_path.c_str());
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 64;
    cparams.n_ubatch = 64;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        return 1;
    }

    for (int32_t lid : tap_ids) {
        llama_set_embeddings_layer_inp(ctx, (uint32_t) lid, true);
    }
    if (tail > 0) {
        llama_set_embeddings_layer_inp_tail(ctx, tail);
    }

    const int32_t n_tok = (int32_t) tokens.size();
    const int32_t n_embd = llama_model_n_embd(model);
    const int32_t n_rows = (tail > 0 && (int32_t) tail < n_tok) ? (int32_t) tail : n_tok;
    const int32_t row_off = n_tok - n_rows;

    llama_batch batch = llama_batch_init(n_tok, 0, 1);
    batch.n_tokens = n_tok;
    for (int32_t i = 0; i < n_tok; ++i) {
        batch.token[i] = tokens[(size_t) i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n_tok - 1) ? 1 : 0;
    }

    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        fprintf(stderr, "ERROR: llama_decode returned %d\n", rc);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    const int32_t first = llama_get_embeddings_layer_inp_first(ctx);
    if (first != row_off) {
        fprintf(stderr, "ERROR: row_first=%d != expected %d (tail=%u)\n", first, row_off, tail);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    int fail = 0;
    const size_t stride_layer = (size_t) n_tok * (size_t) n_embd;
    for (size_t li = 0; li < tap_ids.size(); ++li) {
        const float * got = llama_get_embeddings_layer_inp(ctx, (uint32_t) tap_ids[li]);
        if (!got) {
            fprintf(stderr, "ERROR: null tap buffer for layer %d\n", tap_ids[li]);
            fail = 1;
            continue;
        }
        const float * ref = expected.data() + li * stride_layer + (size_t) row_off * (size_t) n_embd;
        const size_t count = (size_t) n_rows * (size_t) n_embd;
        const float md = max_abs_diff(got, ref, count);
        const double cs = cosine_sim(got, ref, count);
        printf("[nemochonk-tap tail=%u] layer %d: max_abs=%.3e cos=%.8f\n", tail, tap_ids[li], md, cs);
        if (md > 1e-4f || cs < 0.99999) {
            fprintf(stderr, "FAIL: layer %d tap mismatch!\n", tap_ids[li]);
            fail = 1;
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    return fail;
}

// Mode 2: --mode dspine --target <gguf> --draft <gguf> --ctx-taps <f32.bin> --block <i32.bin>
//         --ref-cand <i32.bin> --ref-table <f32.bin> --ref-sel <i32.bin> [--tol FLOAT] [--min-sel INT]
static int run_dspine(int argc, char ** argv) {
    std::string target_path, draft_path, ctx_taps_path, block_path, ref_cand_path, ref_table_path, ref_sel_path;
    float tol = 2e-3f;
    int min_sel = 7;
    int min_cand_ov = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--target" && i + 1 < argc) target_path = argv[++i];
        else if (a == "--draft" && i + 1 < argc) draft_path = argv[++i];
        else if (a == "--ctx-taps" && i + 1 < argc) ctx_taps_path = argv[++i];
        else if (a == "--block" && i + 1 < argc) block_path = argv[++i];
        else if (a == "--ref-cand" && i + 1 < argc) ref_cand_path = argv[++i];
        else if (a == "--ref-table" && i + 1 < argc) ref_table_path = argv[++i];
        else if (a == "--ref-sel" && i + 1 < argc) ref_sel_path = argv[++i];
        else if (a == "--tol" && i + 1 < argc) tol = (float) std::atof(argv[++i]);
        else if (a == "--min-sel" && i + 1 < argc) min_sel = std::atoi(argv[++i]);
        else if (a == "--min-cand-ov" && i + 1 < argc) min_cand_ov = std::atoi(argv[++i]);
    }

    auto ctx_taps = read_bin_vec<float>(ctx_taps_path);
    auto block_toks = read_bin_vec<int32_t>(block_path);
    auto ref_cand = read_bin_vec<int32_t>(ref_cand_path);
    auto ref_table = read_bin_vec<float>(ref_table_path);
    auto ref_sel = read_bin_vec<int32_t>(ref_sel_path);
    if (ctx_taps.empty() || block_toks.empty() || ref_cand.empty() || ref_table.empty() || ref_sel.empty()) {
        return 1;
    }

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model * model_tgt = llama_model_load_from_file(target_path.c_str(), mparams);
    llama_model * model_dft = llama_model_load_from_file(draft_path.c_str(), mparams);
    if (!model_tgt || !model_dft) {
        fprintf(stderr, "ERROR: failed to load target or draft model\n");
        if (model_dft) llama_model_free(model_dft);
        if (model_tgt) llama_model_free(model_tgt);
        return 1;
    }

    if (!llama_model_is_dspine(model_dft)) {
        fprintf(stderr, "FAIL: llama_model_is_dspine(model_dft) == false\n");
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }
    if (llama_model_is_dspine(model_tgt)) {
        fprintf(stderr, "FAIL: llama_model_is_dspine(model_tgt) == true\n");
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    const int32_t top_k = llama_model_dflash_selector_top_k(model_dft);
    const int32_t n_embd = llama_model_n_embd(model_dft);
    const uint32_t n_taps = llama_model_target_layer_ids_n(model_dft);
    const int32_t n_enc = (int32_t) n_taps * n_embd;
    const int32_t n_ctx_rows = (int32_t) (ctx_taps.size() / (size_t) n_enc);
    const int32_t block = (int32_t) block_toks.size();
    const int32_t n_pos = block - 1;
    if (min_cand_ov <= 0) {
        min_cand_ov = top_k;
    }

    auto ct_params = llama_context_default_params();
    ct_params.n_ctx = 128;
    ct_params.n_batch = 64;
    ct_params.n_ubatch = 64;
    ct_params.n_threads = 2;
    ct_params.n_threads_batch = 2;
    ct_params.offload_kqv = false;
    ct_params.op_offload = false;
    ct_params.type_k = GGML_TYPE_F32;
    ct_params.type_v = GGML_TYPE_F32;
    ct_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx_tgt = llama_init_from_model(model_tgt, ct_params);
    if (!ctx_tgt) {
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    auto cd_params = ct_params;
    cd_params.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cd_params);
    if (!ctx_dft) {
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ false);
    llama_set_causal_attn(ctx_dft, true);

    // 1. Inject target context taps into draft KV cache
    common_batch batch_inj(ctx_dft);
    for (int32_t i = 0; i < n_ctx_rows; ++i) {
        const llama_pos pos_arr[4] = { i, i, i, 0 };
        batch_inj.add_embd({ ctx_taps.data() + (size_t) i * n_enc, 1, (size_t) n_enc }, pos_arr, 0, false);
    }
    int rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inj.get());
    if (rc != 0) {
        fprintf(stderr, "ERROR: context inject returned %d\n", rc);
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    // 2. Run DSpine noise block
    common_batch batch_blk(ctx_dft);
    for (int32_t i = 0; i < block; ++i) {
        batch_blk.add(block_toks[(size_t) i], n_ctx_rows + i, 0, false);
    }
    rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_blk.get());
    if (rc != 0) {
        fprintf(stderr, "ERROR: block decode returned %d\n", rc);
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    const float * lattice = llama_get_embeddings_nextn(ctx_dft);
    if (!lattice) {
        fprintf(stderr, "FAIL: null lattice output\n");
        llama_free(ctx_dft);
        llama_free(ctx_tgt);
        llama_model_free(model_dft);
        llama_model_free(model_tgt);
        return 1;
    }

    int fail = 0;
    // Check row 0 is all zeros
    float row0_max = 0.0f;
    for (int32_t c = 0; c < n_embd; ++c) {
        row0_max = std::max(row0_max, std::fabs(lattice[c]));
    }
    if (row0_max != 0.0f) {
        fprintf(stderr, "FAIL: lattice row 0 max abs = %e (expected 0)\n", row0_max);
        fail = 1;
    }

    // Compare candidates & transition score tables (matching predecessor-major layout of common/speculative.cpp)
    int32_t pred = 0;
    std::vector<int32_t> selected;
    std::vector<int32_t> prev_g2r((size_t) top_k, 0);
    for (int32_t i = 0; i < top_k; ++i) prev_g2r[(size_t) i] = i; // p==0: anchor repeated across j
    int cand_ov_min = top_k;
    float worst_table_diff = 0.0f;
    double worst_table_cos = 1.0;

    for (int32_t p = 0; p < n_pos; ++p) {
        const float * row = lattice + (size_t) (p + 1) * n_embd;
        std::vector<int32_t> got_c(top_k);
        for (int32_t i = 0; i < top_k; ++i) {
            got_c[(size_t) i] = (int32_t) row[i];
        }
        const int32_t * rc_p = ref_cand.data() + (size_t) p * top_k;

        int ov = 0;
        for (int32_t i = 0; i < top_k; ++i) {
            if (std::find(rc_p, rc_p + top_k, got_c[(size_t) i]) != rc_p + top_k) {
                ov++;
            }
        }
        cand_ov_min = std::min(cand_ov_min, ov);

        // Compare table entries for all (pred_j, cand_i) pairs present in both got and ref
        std::vector<int32_t> g2r((size_t) top_k, -1);
        for (int32_t i = 0; i < top_k; ++i) {
            for (int32_t r = 0; r < top_k; ++r) {
                if (got_c[(size_t) i] == rc_p[r]) {
                    g2r[(size_t) i] = r;
                    break;
                }
            }
        }
        const float * got_tbl = row + top_k;
        const float * ref_tbl = ref_table.data() + (size_t) p * top_k * top_k;
        std::vector<float> gm, rm;
        for (int32_t j = 0; j < top_k; ++j) {
            const int32_t rj = (p == 0) ? j : prev_g2r[(size_t) j];
            if (rj < 0) continue;
            for (int32_t i = 0; i < top_k; ++i) {
                const int32_t ri = g2r[(size_t) i];
                if (ri < 0) continue;
                gm.push_back(got_tbl[(size_t) j * top_k + i]);
                rm.push_back(ref_tbl[(size_t) rj * top_k + ri]);
            }
        }
        if (!gm.empty()) {
            const float md = max_abs_diff(gm.data(), rm.data(), gm.size());
            const double cs = cosine_sim(gm.data(), rm.data(), gm.size());
            worst_table_diff = std::max(worst_table_diff, md);
            worst_table_cos = std::min(worst_table_cos, cs);
        }
        prev_g2r = g2r;

        // Exact common/speculative.cpp:2842-2863 lattice walk
        const float * scores = row + top_k + (size_t) pred * top_k;
        pred = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
        selected.push_back((int32_t) row[pred]);
    }

    int sel_match = 0;
    for (int32_t p = 0; p < n_pos && (size_t) p < ref_sel.size(); ++p) {
        if (selected[(size_t) p] == ref_sel[(size_t) p]) {
            sel_match++;
        }
    }

    printf("[dspine %s] top-%d min_overlap=%d/%d | table max_abs=%.3e min_cos=%.6f | sel=%d/%d\n",
            draft_path.c_str(), top_k, cand_ov_min, top_k, worst_table_diff, worst_table_cos, sel_match, n_pos);

    if (cand_ov_min < min_cand_ov) {
        fprintf(stderr, "FAIL: cand overlap %d < %d\n", cand_ov_min, min_cand_ov);
        fail = 1;
    }
    if (worst_table_diff > tol) {
        fprintf(stderr, "FAIL: table max_abs_diff %.3e > tol %.3e\n", worst_table_diff, tol);
        fail = 1;
    }
    if (sel_match < min_sel) {
        fprintf(stderr, "FAIL: selected tokens %d/%d < min_sel %d\n", sel_match, n_pos, min_sel);
        fail = 1;
    }

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    return fail;
}

// Mode 3: --mode phase2-math
// Verifies CPU-equivalent math for Phase 2 native GPU DSpine kernels:
//   1. Exact q8_tile_kernel / q4_tile_kernel packing vs dspine_score16_pick_kernel indexing (rows 0..31, N=512,1024,3072)
//   2. GQA-3 (24,8) & GQA-4 (32,8) attention head mapping (bijective coverage, zero OOB padding writes)
//   3. Serial 7-step dspine_refine_walk bit-identical to full 7x16x16 lattice + select_cached (incl. d2t & ties)
static uint32_t p2_xorshift(uint32_t & state) {
    uint32_t x = state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state = x;
    return x;
}

static float p2_randf(uint32_t & state, float lo = -1.0f, float hi = 1.0f) {
    const float u = (float) (p2_xorshift(state) & 0x00ffffffu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

static int run_phase2_math() {
    int fail = 0;
    uint32_t rng = 0xD5914E02u;

    // 1. q8_tile & q4_tile packing + dspine_score16_pick_kernel dot indexing
    const int n_rows = 32;
    for (int N : { 512, 1024, 3072 }) {
        const int nb = N / 32;
        std::vector<float> ref_h((size_t) N);
        for (int i = 0; i < N; ++i) ref_h[(size_t) i] = p2_randf(rng, -0.5f, 0.5f);

        // --- Q8_0 ---
        std::vector<uint8_t> q8_raw((size_t) n_rows * nb * 34);
        std::vector<float>   q8_ref((size_t) n_rows * N);
        std::vector<int8_t>  q8_qs((size_t) n_rows * N);
        std::vector<float>   q8_d((size_t) n_rows * nb);
        for (int row = 0; row < n_rows; ++row) {
            for (int blk = 0; blk < nb; ++blk) {
                const int64_t b = (int64_t) row * nb + blk;
                const float d = p2_randf(rng, 0.01f, 0.05f);
                uint8_t * src = q8_raw.data() + b * 34;
                for (int i = 0; i < 32; ++i) {
                    const int8_t q = (int8_t) ((int) (p2_xorshift(rng) % 255) - 127);
                    src[2 + i] = (uint8_t) q;
                    q8_ref[(size_t) row * N + blk * 32 + i] = (float) q * d;
                }
                // Mirror q8_tile_kernel exact layout
                const int g = row / 8, r = row % 8, st = blk / 16, bi = blk % 16;
                q8_d[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi] = d;
                int8_t * o = q8_qs.data() + (size_t) g * 8 * N + (size_t) st * 4096 + r * 512 + bi * 32;
                for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
            }
        }
        float max_q8_err = 0.0f;
        for (int row = 0; row < n_rows; ++row) {
            double ref_dot = 0.0;
            for (int i = 0; i < N; ++i) ref_dot += (double) q8_ref[(size_t) row * N + i] * ref_h[(size_t) i];
            // Mirror dspine_score16_pick_kernel Q8_0 indexing
            const int g = row / 8, r = row % 8;
            float got_dot = 0.0f;
            for (int blk = 0; blk < nb; ++blk) {
                const int st = blk / 16, bi = blk % 16;
                const float d = q8_d[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi];
                for (int lane = 0; lane < 32; ++lane) {
                    const int8_t q = q8_qs[(size_t) g * 8 * N + (size_t) st * 4096 + r * 512 + bi * 32 + lane];
                    got_dot += ((float) q * d) * ref_h[(size_t) blk * 32 + lane];
                }
            }
            max_q8_err = std::max(max_q8_err, (float) std::fabs((double) got_dot - ref_dot));
        }

        // --- Q4_0 ---
        std::vector<uint8_t> q4_raw((size_t) n_rows * nb * 18, 0);
        std::vector<float>   q4_ref((size_t) n_rows * N);
        std::vector<uint8_t> q4_qs((size_t) n_rows * (N / 2), 0);
        std::vector<float>   q4_d((size_t) n_rows * nb);
        for (int row = 0; row < n_rows; ++row) {
            for (int blk = 0; blk < nb; ++blk) {
                const int64_t b = (int64_t) row * nb + blk;
                const float d = p2_randf(rng, 0.01f, 0.1f);
                uint8_t * src = q4_raw.data() + b * 18;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t ql = (uint8_t) (p2_xorshift(rng) & 15u);
                    const uint8_t qh = (uint8_t) (p2_xorshift(rng) & 15u);
                    src[2 + j] = (uint8_t) (ql | (qh << 4));
                    q4_ref[(size_t) row * N + blk * 32 + j]      = (float) ((int) ql - 8) * d;
                    q4_ref[(size_t) row * N + blk * 32 + j + 16] = (float) ((int) qh - 8) * d;
                }
                // Mirror q4_tile_kernel packing EXACTLY (dflash2-kernels.cu:1714-1727)
                const int g = row / 8, r = row % 8, st = blk / 16, bi = blk % 16;
                q4_d[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi] = d;
                for (int half = 0; half < 2; ++half) {
                    uint32_t wd[2];
                    for (int w = 0; w < 2; ++w) {
                        uint32_t v = 0;
                        for (int p = 0; p < 4; ++p) {
                            const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                            const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4);
                            const uint32_t q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                            v |= (q_lo | (q_hi << 4)) << (p * 8);
                        }
                        wd[w] = v;
                    }
                    uint8_t * o = q4_qs.data() + (size_t) g * 8 * (N / 2) + (size_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
                    std::memcpy(o, wd, 8);
                }
            }
        }
        float max_q4_err = 0.0f;
        for (int row = 0; row < n_rows; ++row) {
            double ref_dot = 0.0;
            for (int i = 0; i < N; ++i) ref_dot += (double) q4_ref[(size_t) row * N + i] * ref_h[(size_t) i];
            // Mirror dspine_score16_pick_kernel Q4_0 indexing EXACTLY
            const int g = row / 8, r = row % 8;
            float got_dot = 0.0f;
            for (int blk = 0; blk < nb; ++blk) {
                const int st = blk / 16, bi = blk % 16;
                const float d = q4_d[(size_t) g * 8 * nb + (size_t) st * 128 + r * 16 + bi];
                for (int lane = 0; lane < 32; ++lane) {
                    const int half   = lane >> 4;
                    const int in_h   = lane & 15;
                    const int w      = in_h >> 3;
                    const int in_w   = in_h & 7;
                    const int hi_nib = in_w >> 2;
                    const int p_byte = in_w & 3;
                    const int b_off  = (half * 8) + (w * 4) + p_byte;
                    const uint8_t byte = q4_qs[(size_t) g * 8 * (N / 2) + (size_t) st * 2048 + r * 256 + bi * 16 + b_off];
                    const int q = hi_nib ? (byte >> 4) : (byte & 15);
                    got_dot += ((float) (q - 8) * d) * ref_h[(size_t) blk * 32 + lane];
                }
            }
            max_q4_err = std::max(max_q4_err, (float) std::fabs((double) got_dot - ref_dot));
        }
        printf("[phase2-math tile N=%4d] q8_max_err=%.3e q4_max_err=%.3e\n", N, max_q8_err, max_q4_err);
        if (max_q8_err > 5e-4f || max_q4_err > 5e-4f) {
            fprintf(stderr, "FAIL: tile dot mismatch for N=%d\n", N);
            fail = 1;
        }
    }

    // 2. GQA head mapping check: (NH=24, NKV=8) GQA-3 and (NH=32, NKV=8) GQA-4
    for (auto cfg : { std::pair<int, int>{ 24, 8 }, std::pair<int, int>{ 32, 8 }, std::pair<int, int>{ 16, 4 } }) {
        const int NH = cfg.first, NKV = cfg.second;
        const int q_per_kv = NH / NKV;
        const int groups_per_kv = (q_per_kv + 3) / 4;
        const int groups = NKV * groups_per_kv;
        std::vector<int> hits((size_t) NH, 0);
        int padded = 0;
        for (int qgroup = 0; qgroup < groups; ++qgroup) {
            const int kvh = qgroup / groups_per_kv;
            for (int g = 0; g < 4; ++g) {
                const int local_qh = (qgroup % groups_per_kv) * 4 + g;
                if (local_qh < q_per_kv) {
                    const int qh = kvh * q_per_kv + local_qh;
                    if (qh < 0 || qh >= NH) {
                        fprintf(stderr, "FAIL: OOB qh=%d for NH=%d NKV=%d\n", qh, NH, NKV);
                        fail = 1;
                    } else {
                        hits[(size_t) qh]++;
                    }
                } else {
                    padded++;
                }
            }
        }
        bool ok = true;
        for (int h = 0; h < NH; ++h) ok &= (hits[(size_t) h] == 1);
        printf("[phase2-math GQA (%d,%d)] groups=%d q_per_kv=%d padded=%d bijective=%s\n",
               NH, NKV, groups, q_per_kv, padded, ok ? "yes" : "NO");
        if (!ok) fail = 1;
    }

    // 3. Serial 7-step dspine_refine_walk bit-identical to full 7x16x16 lattice + select_cached
    // Includes FR cut-vocab d2t mapping (anchor outside cut vocab) and deliberate exact score ties!
    const int n_pos = 7, K = 16, D = 128, code = 64, rank = 32, V_full = 512, V_cut = 128;
    std::vector<int32_t> d2t((size_t) V_cut);
    for (int i = 0; i < V_cut; ++i) d2t[(size_t) i] = i * 2 + 1; // odd IDs only; anchor=400 not in d2t!
    const int32_t anchor = 400;

    std::vector<float> cb((size_t) V_full * code);
    std::vector<float> wpg((size_t) rank * code), wpv((size_t) rank * code), bg((size_t) rank);
    std::vector<float> ww((size_t) D * rank), nw((size_t) D), head((size_t) V_cut * D);
    std::vector<float> raw((size_t) n_pos * D), rms((size_t) (n_pos + 1)), q_st((size_t) (n_pos + 1) * rank);
    for (auto * vec : { &cb, &wpg, &wpv, &bg, &ww, &head, &raw, &q_st }) {
        for (float & v : *vec) v = p2_randf(rng, -0.25f, 0.25f);
    }
    for (float & v : nw) v = p2_randf(rng, 0.8f, 1.2f);
    for (float & v : rms) v = p2_randf(rng, 0.5f, 1.5f);

    std::vector<int32_t> topidx((size_t) n_pos * K), toptok((size_t) n_pos * K);
    for (int p = 0; p < n_pos; ++p) {
        for (int k = 0; k < K; ++k) {
            const int32_t di = (p * 17 + k * 7) % V_cut;
            topidx[(size_t) p * K + k] = di;
            toptok[(size_t) p * K + k] = d2t[(size_t) di];
        }
    }
    // Force a tie on p=2 by duplicating candidate 3's head row into candidate 7
    std::memcpy(head.data() + (size_t) topidx[2 * K + 7] * D,
                head.data() + (size_t) topidx[2 * K + 3] * D, (size_t) D * sizeof(float));

    const float sc = std::sqrt((float) code), eps = 1e-6f;
    auto eval_step = [&](int p, int32_t pred_tok, float out_scores[K]) {
        std::vector<float> pc((size_t) code), msg((size_t) rank), rh((size_t) D);
        for (int i = 0; i < code; ++i) pc[(size_t) i] = sc * cb[(size_t) pred_tok * code + i];
        for (int m = 0; m < rank; ++m) {
            float gp = 0.0f, pv = 0.0f;
            for (int i = 0; i < code; ++i) {
                gp += wpg[(size_t) m * code + i] * pc[(size_t) i];
                pv += wpv[(size_t) m * code + i] * pc[(size_t) i];
            }
            const float g = 1.0f / (1.0f + std::exp(-(gp + q_st[(size_t) (p + 1) * rank + m] + bg[(size_t) m])));
            msg[(size_t) m] = g * pv;
        }
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int m = 0; m < rank; ++m) acc += ww[(size_t) d * rank + m] * msg[(size_t) m];
            const float v = raw[(size_t) p * D + d] + acc * rms[(size_t) (p + 1)];
            rh[(size_t) d] = v;
            ss += v * v;
        }
        const float inv = 1.0f / std::sqrt(ss / (float) D + eps);
        for (int d = 0; d < D; ++d) rh[(size_t) d] = rh[(size_t) d] * inv * nw[(size_t) d];
        for (int k = 0; k < K; ++k) {
            const int32_t row = topidx[(size_t) p * K + k];
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) dot += head[(size_t) row * D + d] * rh[(size_t) d];
            out_scores[k] = dot;
        }
    };

    // Full 7x16x16 lattice + select_cached
    std::vector<float> lattice((size_t) n_pos * K * K);
    for (int p = 0; p < n_pos; ++p) {
        for (int j = 0; j < K; ++j) {
            const int32_t pred_tok = (p == 0) ? anchor : toptok[(size_t) (p - 1) * K + j];
            eval_step(p, pred_tok, lattice.data() + (size_t) (p * K + j) * K);
        }
    }
    int32_t lat_tok[7], ser_tok[7];
    float   lat_prob[7], ser_prob[7];
    int pred_j = 0;
    for (int p = 0; p < n_pos; ++p) {
        const float * s = lattice.data() + (size_t) (p * K + pred_j) * K;
        int best = (int) std::distance(s, std::max_element(s, s + K));
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += std::exp(s[k] - s[best]);
        lat_tok[p] = toptok[(size_t) p * K + best];
        lat_prob[p] = 1.0f / sum;
        pred_j = best;
    }

    // Serial 7-step walk (mirrors df2_dspine_refine_walk)
    int32_t prev_tok = anchor;
    for (int p = 0; p < n_pos; ++p) {
        float s[K];
        eval_step(p, prev_tok, s);
        int best = 0;
        for (int k = 1; k < K; ++k) if (s[k] > s[best]) best = k;
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) sum += std::exp(s[k] - s[best]);
        ser_tok[p] = toptok[(size_t) p * K + best];
        ser_prob[p] = 1.0f / sum;
        prev_tok = ser_tok[p];
    }

    bool bit_exact = true;
    for (int p = 0; p < n_pos; ++p) {
        uint32_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &lat_prob[p], 4);
        std::memcpy(&b_bits, &ser_prob[p], 4);
        if (lat_tok[p] != ser_tok[p] || a_bits != b_bits) {
            bit_exact = false;
            fprintf(stderr, "FAIL: step %d mismatch lat=(%d,%.8f) ser=(%d,%.8f)\n",
                    p, lat_tok[p], lat_prob[p], ser_tok[p], ser_prob[p]);
        }
    }
    printf("[phase2-math refine-walk] bit_exact=%s (7/7 steps, d2t cut-vocab + tie-break)\n", bit_exact ? "yes" : "NO");
    if (!bit_exact) fail = 1;
    if (!fail) printf("ALL PHASE 2 MATH TESTS PASSED!\n");
    return fail;
}

int main(int argc, char ** argv) {
    common_init();
    std::string mode;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--mode" && i + 1 < argc) {
            mode = argv[++i];
            break;
        }
    }
    if (mode == "nemochonk-tap") {
        return run_nemochonk_tap(argc, argv);
    }
    if (mode == "dspine") {
        return run_dspine(argc, argv);
    }
    if (mode == "phase2-math") {
        return run_phase2_math();
    }
    fprintf(stderr, "Usage: %s --mode {nemochonk-tap|dspine|phase2-math} ...\n", argv[0]);
    return 1;
}
