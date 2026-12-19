// End-to-end & op-level verification for packed multi-sequence pos_mode concurrency
// (NemoChonk, Qwen4Exp/Agnes, GLM5-Next, Llama, and ggml-pos-seq helpers/ops).

#include "common.h"
#include "log.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-pos-seq.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: " #cond " -- ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

static int32_t pack_pos(int32_t pos, uint32_t seq_mask) {
    GGML_ASSERT(pos >= 0 && pos <= GGML_POS_SEQ_POS_MASK);
    GGML_ASSERT(seq_mask != 0 && (seq_mask & ~0xFFu) == 0);
    return (int32_t) ((seq_mask << GGML_POS_SEQ_SHIFT) | (uint32_t) pos);
}

// -----------------------------------------------------------------------------
// Part 1: ggml-pos-seq.h helper unit tests
// -----------------------------------------------------------------------------
static void test_pos_seq_helpers() {
    printf("[1/3] Testing ggml-pos-seq.h helpers...\n");

    // Empty / negative always invisible
    CHECK(!ggml_pos_seq_visible(-1, 0), "empty cell vs unpacked tok");
    CHECK(!ggml_pos_seq_visible(0, -1), "unpacked cell vs empty tok");
    CHECK(!ggml_pos_seq_visible(-1, pack_pos(0, 1u)), "empty cell vs packed tok");
    CHECK(!ggml_pos_seq_visible(pack_pos(0, 1u), -1), "packed cell vs empty tok");
    CHECK(!ggml_pos_seq_visible(-1, -1), "both empty");

    // Unpacked single-seq compatibility (full 23-bit position range up to 8,388,607)
    for (int32_t p : { 0, 1, 1024, 262144, 524288, GGML_POS_SEQ_POS_MASK }) {
        CHECK(ggml_pos_seq_pos(p) == p, "unpacked pos=%d", p);
        CHECK(ggml_pos_seq_visible(p, p), "unpacked self pos=%d", p);
        CHECK(ggml_pos_seq_visible(0, p), "unpacked 0 <= %d", p);
        if (p > 0) {
            CHECK(!ggml_pos_seq_visible(p, p - 1), "unpacked future %d <= %d", p, p - 1);
        }
    }

    // Packed 8 sequences: disjoint, causal, shared prefixes, boundary positions
    for (int s1 = 0; s1 < GGML_POS_SEQ_MAX; ++s1) {
        for (int s2 = 0; s2 < GGML_POS_SEQ_MAX; ++s2) {
            const int32_t c_lo = pack_pos(100, 1u << s1);
            const int32_t c_hi = pack_pos(500, 1u << s1);
            const int32_t t_mid = pack_pos(262144, 1u << s2);
            CHECK(ggml_pos_seq_pos(c_lo) == 100, "pos extract c_lo");
            CHECK(ggml_pos_seq_pos(t_mid) == 262144, "pos extract t_mid");
            CHECK(ggml_pos_seq_visible(c_lo, t_mid) == (s1 == s2), "s1=%d s2=%d lo<=mid", s1, s2);
            CHECK(ggml_pos_seq_visible(c_hi, t_mid) == (s1 == s2), "s1=%d s2=%d hi<=mid", s1, s2);
            CHECK(!ggml_pos_seq_visible(t_mid, c_hi), "future must be hidden s1=%d s2=%d", s1, s2);
        }
    }

    // Shared prefix cell visible to bits 0 and 1, hidden from bit 2
    const int32_t shared_cell = pack_pos(20, 0x03u);
    CHECK(ggml_pos_seq_pos(shared_cell) == 20, "shared cell pos");
    CHECK(ggml_pos_seq_visible(shared_cell, pack_pos(20, 1u << 0)), "shared vis seq 0 eq");
    CHECK(ggml_pos_seq_visible(shared_cell, pack_pos(50, 1u << 1)), "shared vis seq 1 gt");
    CHECK(!ggml_pos_seq_visible(shared_cell, pack_pos(19, 1u << 0)), "shared future seq 0");
    CHECK(!ggml_pos_seq_visible(shared_cell, pack_pos(100, 1u << 2)), "shared hidden from seq 2");

    // Max 23-bit packed position (8,388,607)
    const int32_t max_c = pack_pos(GGML_POS_SEQ_POS_MASK, 1u << 7);
    const int32_t max_t = pack_pos(GGML_POS_SEQ_POS_MASK, 1u << 7);
    CHECK(max_c > 0 && max_t > 0, "max packed must stay positive (sign bit 31 clear)");
    CHECK(ggml_pos_seq_pos(max_c) == GGML_POS_SEQ_POS_MASK, "max packed pos extract");
    CHECK(ggml_pos_seq_visible(max_c, max_t), "max packed visible");
    CHECK(!ggml_pos_seq_visible(max_c, pack_pos(GGML_POS_SEQ_POS_MASK - 1, 1u << 7)), "max packed causal");
    CHECK(!ggml_pos_seq_visible(max_c, pack_pos(GGML_POS_SEQ_POS_MASK, 1u << 6)), "max packed seq isolation");
}

// -----------------------------------------------------------------------------
// Part 2: Op-level equivalence (packed pos_mode vs explicit dense F16 kq_mask)
// -----------------------------------------------------------------------------
static void test_op_packed_vs_dense(ggml_backend_t backend) {
    printf("[2/3] Testing op-level packed pos_mode vs explicit dense mask on %s...\n", ggml_backend_name(backend));

    const int64_t dim   = 128;
    const int64_t heads = 4;
    const int64_t n_kv  = 160;
    const int64_t n_t   = 12;
    const int64_t n_top = 16;

    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> wdist(0.1f, 1.0f);

    std::vector<float> q_data(dim * heads * n_t);
    std::vector<float> k_data(dim * n_kv);
    std::vector<float> w_data(heads * n_t);
    for (float & v : q_data) v = dist(rng);
    for (float & v : k_data) v = dist(rng);
    for (float & v : w_data) v = wdist(rng);

    // Build cell_pos with 4 sequences + shared prefix (cells 0..19 shared by seqs 0 & 1) + empty holes (-1)
    std::vector<int32_t> cell_pos(n_kv, -1);
    for (int i = 0; i < 20; ++i) {
        cell_pos[i] = pack_pos(i, 0x03u); // shared prefix for seq 0 and seq 1
    }
    for (int i = 20; i < 55; ++i) {
        cell_pos[i] = pack_pos(i, 1u << 0); // seq 0 private
    }
    for (int i = 55; i < 90; ++i) {
        cell_pos[i] = pack_pos(20 + (i - 55), 1u << 1); // seq 1 private
    }
    for (int i = 95; i < 125; ++i) {
        cell_pos[i] = pack_pos(i - 95, 1u << 2); // seq 2 (cells 90..94 left empty = -1)
    }
    for (int i = 130; i < 155; ++i) {
        cell_pos[i] = pack_pos(i - 130, 1u << 3); // seq 3 (cells 125..129, 155..159 empty)
    }

    std::vector<int32_t> tok_pos(n_t);
    for (int t = 0; t < n_t; ++t) {
        const int s = t % 4;
        const int p = (s <= 1) ? (22 + t * 2) : (10 + t);
        tok_pos[t] = pack_pos(p, 1u << s);
    }

    // Build ground-truth dense F16 mask [n_kv, n_t]
    std::vector<ggml_fp16_t> mask_f16(n_kv * n_t);
    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int t = 0; t < n_t; ++t) {
        for (int c = 0; c < n_kv; ++c) {
            mask_f16[t * n_kv + c] = ggml_pos_seq_visible(cell_pos[c], tok_pos[t]) ? h_zero : h_ninf;
        }
    }

    // 2a. ggml_lightning_indexer_pos vs ggml_lightning_indexer (dense mask)
    std::vector<float> score_dense(n_kv * n_t), score_pos(n_kv * n_t);
    {
        ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, n_t, 1);
        ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, n_kv, 1);
        ggml_tensor * tw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, heads, n_t, 1, 1);
        ggml_tensor * tm = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_t);
        ggml_tensor * tc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * tt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_t);

        ggml_tensor * out_dense = ggml_lightning_indexer(ctx, tq, tk, tw, tm);
        ggml_tensor * out_pos   = ggml_lightning_indexer_pos(ctx, tq, tk, tw, tc, tt);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_dense);
        ggml_build_forward_expand(gf, out_pos);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(tq, q_data.data(),   0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(tk, k_data.data(),   0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(tw, w_data.data(),   0, w_data.size() * sizeof(float));
        ggml_backend_tensor_set(tm, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(tc, cell_pos.data(), 0, cell_pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tt, tok_pos.data(),  0, tok_pos.size() * sizeof(int32_t));

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);

        ggml_backend_tensor_get(out_dense, score_dense.data(), 0, score_dense.size() * sizeof(float));
        ggml_backend_tensor_get(out_pos,   score_pos.data(),   0, score_pos.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        int mismatches = 0;
        for (size_t i = 0; i < score_dense.size(); ++i) {
            const bool a_inf = std::isinf(score_dense[i]) && score_dense[i] < 0.0f;
            const bool b_inf = std::isinf(score_pos[i])   && score_pos[i]   < 0.0f;
            if (a_inf != b_inf || (!a_inf && fabsf(score_dense[i] - score_pos[i]) > 1e-5f)) {
                ++mismatches;
            }
        }
        CHECK(mismatches == 0, "LIGHTNING_INDEXER pos_mode vs dense mask mismatches=%d", mismatches);
    }

    // 2b. ggml_lightning_indexer_pos_topk: verify zero foreign-sequence cells selected & matches dense top-k
    {
        ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, n_t, 1);
        ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, n_kv, 1);
        ggml_tensor * tw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, heads, n_t, 1, 1);
        ggml_tensor * tc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
        ggml_tensor * tt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_t);

        ggml_tensor * out_topk = ggml_lightning_indexer_pos_topk(ctx, tq, tk, tw, tc, tt, (int) n_top);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_topk);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        GGML_ASSERT(buf != nullptr);
        ggml_backend_tensor_set(tq, q_data.data(),   0, q_data.size() * sizeof(float));
        ggml_backend_tensor_set(tk, k_data.data(),   0, k_data.size() * sizeof(float));
        ggml_backend_tensor_set(tw, w_data.data(),   0, w_data.size() * sizeof(float));
        ggml_backend_tensor_set(tc, cell_pos.data(), 0, cell_pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(tt, tok_pos.data(),  0, tok_pos.size() * sizeof(int32_t));

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);

        std::vector<int32_t> topk_out(n_top * n_t * 2);
        ggml_backend_tensor_get(out_topk, topk_out.data(), 0, topk_out.size() * sizeof(int32_t));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        int leaks = 0;
        int set_mismatch = 0;
        for (int t = 0; t < n_t; ++t) {
            std::vector<std::pair<float, int32_t>> ref;
            for (int c = 0; c < n_kv; ++c) {
                ref.push_back({ score_dense[t * n_kv + c], c });
            }
            std::stable_sort(ref.begin(), ref.end(), [](const auto & a, const auto & b) {
                return a.first > b.first;
            });
            std::vector<int32_t> ref_ids, got_ids;
            for (int k = 0; k < n_top; ++k) {
                const int32_t idx = topk_out[t * n_top + k];
                const int32_t sbits = topk_out[n_top * n_t + t * n_top + k];
                float sc = 0.0f;
                memcpy(&sc, &sbits, sizeof(float));
                if (std::isfinite(sc) && !ggml_pos_seq_visible(cell_pos[idx], tok_pos[t])) {
                    ++leaks;
                }
                if (std::isfinite(ref[k].first)) {
                    ref_ids.push_back(ref[k].second);
                }
                if (std::isfinite(sc)) {
                    got_ids.push_back(idx);
                }
            }
            std::sort(ref_ids.begin(), ref_ids.end());
            std::sort(got_ids.begin(), got_ids.end());
            if (ref_ids != got_ids) {
                ++set_mismatch;
            }
        }
        CHECK(leaks == 0, "LIGHTNING_INDEXER_POS_TOPK foreign seq leaks=%d", leaks);
        CHECK(set_mismatch == 0, "LIGHTNING_INDEXER_POS_TOPK vs dense ref set_mismatch=%d", set_mismatch);
    }

    // 2c. ggml_qsa_select (MASK, DENSE, CAUSAL) packed pos_mode vs dense mask
    {
        std::vector<int32_t> sel_idx(n_top * n_t);
        std::vector<float> top_score(n_top * n_t, 0.0f);
        for (int t = 0; t < n_t; ++t) {
            for (int k = 0; k < n_top; ++k) {
                // Deliberately include a mix of own-seq, foreign-seq, shared-prefix, and empty cells
                sel_idx[t * n_top + k] = (k * 10 + t * 3) % n_kv;
            }
        }

        for (int mode : { (int) GGML_QSA_SELECT_MASK, (int) GGML_QSA_SELECT_DENSE, (int) GGML_QSA_SELECT_CAUSAL }) {
            ggml_init_params p = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * tsel = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top, n_t);
            ggml_tensor * tsc  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_top, n_t);
            ggml_tensor * tm   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_t);
            ggml_tensor * tc   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
            ggml_tensor * tt   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_t);

            ggml_tensor * out_pos = ggml_qsa_select(ctx,
                    mode == GGML_QSA_SELECT_CAUSAL ? nullptr : tsel,
                    mode == GGML_QSA_SELECT_CAUSAL ? nullptr : tsc,
                    tc, tt, 1, (ggml_qsa_select_mode) mode);
            ggml_tensor * out_ref = (mode == GGML_QSA_SELECT_CAUSAL) ? nullptr :
                ggml_qsa_select(ctx, tsel, tsc, tm, nullptr, 1, (ggml_qsa_select_mode) mode);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out_pos);
            if (out_ref) ggml_build_forward_expand(gf, out_ref);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            GGML_ASSERT(buf != nullptr);
            ggml_backend_tensor_set(tsel, sel_idx.data(),   0, sel_idx.size() * sizeof(int32_t));
            ggml_backend_tensor_set(tsc,  top_score.data(), 0, top_score.size() * sizeof(float));
            ggml_backend_tensor_set(tm,   mask_f16.data(),  0, mask_f16.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(tc,   cell_pos.data(),  0, cell_pos.size() * sizeof(int32_t));
            ggml_backend_tensor_set(tt,   tok_pos.data(),   0, tok_pos.size() * sizeof(int32_t));

            GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);

            std::vector<ggml_fp16_t> got(ggml_nelements(out_pos));
            ggml_backend_tensor_get(out_pos, got.data(), 0, got.size() * sizeof(ggml_fp16_t));
            std::vector<ggml_fp16_t> ref(got.size());
            if (out_ref) {
                ggml_backend_tensor_get(out_ref, ref.data(), 0, ref.size() * sizeof(ggml_fp16_t));
            } else {
                ref = mask_f16;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            int mismatches = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (got[i] != ref[i]) {
                    ++mismatches;
                }
            }
            CHECK(mismatches == 0, "QSA_SELECT mode=%d packed pos_mode vs dense ref mismatches=%d", mode, mismatches);
        }
    }
}

// -----------------------------------------------------------------------------
// Part 3: End-to-end synthetic model multi-sequence concurrency equivalence
// -----------------------------------------------------------------------------
struct tensor_fill_params {
    size_t seed;
    float  stdev;
};

static void fill_normal(std::vector<float> & dst, const char * key, const tensor_fill_params & params) {
    std::mt19937 gen(params.seed ^ std::hash<std::string>{}(key));
    std::normal_distribution<float> dis(0.0f, params.stdev);
    for (float & v : dst) v = dis(gen);
}

static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_fill_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) v = -fabsf(v);
}

static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_fill_params &) {
    for (size_t i = 0; i < dst.size(); i++) dst[i] = 2.0f * i;
}

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const auto & params = *(const tensor_fill_params *) userdata;
    std::vector<float> tmp(ggml_nelements(tensor));
    if (strstr(tensor->name, "ssm_a") != nullptr) {
        fill_ssm_a(tmp, tensor->name, params);
    } else if (strstr(tensor->name, "exp_probs_b") != nullptr) {
        fill_exp_probs_b(tmp, tensor->name, params);
    } else {
        fill_normal(tmp, tensor->name, params);
    }
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported tensor type");
    }
}

static bool silent_progress(float, void *) { return true; }

static gguf_context_ptr make_synth_gguf(llm_arch arch, uint32_t indexer_top_k, bool qsa_tile_geom = false) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(arch, ret.get());

    const uint32_t n_ctx   = 512;
    const uint32_t n_vocab = 128;
    uint32_t n_embd    = 256;
    uint32_t n_head    = 2;
    uint32_t n_head_kv = 2;
    uint32_t n_ff      = 384;
    uint32_t n_layer   = 2;

    if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_DEEPSEEK32) {
        n_embd    = 128;
        n_head    = 1;
        n_head_kv = 1;
        n_ff      = 192;
    } else if (arch == LLM_ARCH_QWEN4EXP && qsa_tile_geom) {
        // Real Carnelian Agnes QSA geometry (DKQ=DV=256, GQA ratio=4) so GPU qsa_tiles MMA kernel runs
        n_embd    = 256;
        n_head    = 4;
        n_head_kv = 1;
    }

    const uint32_t n_embd_head = qsa_tile_geom ? 256u : (n_embd / n_head);
    const bool moe = (arch != LLM_ARCH_LLAMA);

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       n_ff);
    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,     false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,               1.0f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,   uint32_t(2));

    if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_DEEPSEEK32) {
        if (arch == LLM_ARCH_GLM5_NEXT) {
            std::vector<uint32_t> kv = { n_head, 0 };
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,    n_head);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,    n_head);
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head);
        }
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,    n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
        if (qsa_tile_geom) {
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   uint32_t(64));
        }
    }

    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,       uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,      uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    n_ctx / 8);
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));

    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        const uint32_t ple_ngram_size = 3, ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
        const uint32_t ple_head_dim = n_embd / ple_n_heads;
        std::vector<uint64_t> ple_head_offsets(ple_n_heads), ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) ple_head_offsets[h] = uint64_t(h) * n_vocab;

        ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,            uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,           uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       ple_head_vocab_sizes);
    }

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   (arch == LLM_ARCH_QWEN4EXP && !qsa_tile_geom) ? n_embd_head : uint32_t(128));
    // Realistic small top_k so sparse DSA / QSA selection genuinely runs during multi-seq concurrency!
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        indexer_top_k);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    const uint32_t n_rot_eff = qsa_tile_geom ? 64u : n_embd_head;
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({ n_rot_eff/4, n_rot_eff/4, n_rot_eff/4, n_rot_eff/4 }));

    std::vector<std::string> toks(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) toks[i] = "tok_" + std::to_string(i);
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "test");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,   toks);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES, scores);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,              n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,         uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_COUNT,                      uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,                 uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,               uint32_t(1));
        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,                uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,                1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,                 uint32_t(1));
    }

    ms.add_kv(LLM_KV_SSM_INNER_SIZE,     arch == LLM_ARCH_QWEN4EXP ? (n_head * 128u) : 2u * n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,    uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,     uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,    uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,       uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,      true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);

    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv = { 0, 1 };
        std::vector<uint32_t> ff = { n_ff, 0 };
        std::vector<uint32_t> ff_exp = { 0, n_ff };
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,    kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,        ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,             n_head * 64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,          "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
    }

    return ret;
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_ctx, uint32_t n_seq_max, bool kv_unified) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = 256;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = n_seq_max;
    cp.kv_unified      = kv_unified;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    return ctx;
}

static double calc_nmse(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    GGML_ASSERT(a.size() == b.size() && !a.empty());
    double num = 0.0, den = 0.0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = fabsf(a[i] - b[i]);
        max_abs = std::max(max_abs, d);
        num += (double) d * d;
        den += (double) a[i] * a[i];
    }
    return den > 0.0 ? num / den : num;
}

// Reference logits for a single sequence decoded step-by-step after prefill
static std::vector<std::vector<float>> run_single_seq_ref(
        llama_model * model, const std::vector<llama_token> & prompt, const std::vector<llama_token> & gen_toks) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto ctx = make_ctx(model, 512, 1, true);
    common_batch batch(ctx.get());
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.add(prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
    }
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

    std::vector<std::vector<float>> out;
    const float * l0 = llama_get_logits_ith(ctx.get(), (int32_t) prompt.size() - 1);
    out.emplace_back(l0, l0 + n_vocab);

    llama_pos pos = (llama_pos) prompt.size();
    for (llama_token tok : gen_toks) {
        batch.clear();
        batch.add(tok, pos++, 0, true);
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        const float * l = llama_get_logits_ith(ctx.get(), 0);
        out.emplace_back(l, l + n_vocab);
    }
    return out;
}

static void test_e2e_arch(llm_arch arch, ggml_backend_dev_t dev, uint32_t indexer_top_k, bool qsa_tile_geom = false) {
    printf("[3/3] Testing E2E multi-seq concurrency for arch=%s (top_k=%u%s, dev=%s)...\n",
           llm_arch_name(arch), indexer_top_k, qsa_tile_geom ? ", qsa_tiles=D256/GQA4" : "", ggml_backend_dev_name(dev));

    gguf_context_ptr gguf = make_synth_gguf(arch, indexer_top_k, qsa_tile_geom);
    llama_model_params mp = llama_model_default_params();
    mp.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devs = { dev, nullptr };
    mp.devices = devs.data();

    tensor_fill_params fp = { 4242, 0.1f };
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &fp, mp));
    GGML_ASSERT(model != nullptr);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    // Deterministic distinct prompts & continuations for 4 sequences
    auto make_seq_toks = [&](uint32_t seed, size_t n) {
        std::mt19937 g(seed);
        std::uniform_int_distribution<llama_token> d(1, (llama_token) n_vocab - 1);
        std::vector<llama_token> v(n);
        for (auto & x : v) x = d(g);
        return v;
    };

    const auto p0 = make_seq_toks(100, 40);
    const auto g0 = make_seq_toks(101, 10);
    const auto p1 = make_seq_toks(200, 36);
    const auto g1 = make_seq_toks(201, 10);

    const auto ref0 = run_single_seq_ref(model.get(), p0, g0);
    const auto ref1 = run_single_seq_ref(model.get(), p1, g1);

    // Scenario A: 2 concurrent streams (unified KV, packed pos_mode) - interleaved prefill + batched decode
    {
        auto ctx = make_ctx(model.get(), 512, 2, true);
        common_batch batch(ctx.get());

        // Prefill first half of seq 0, then all of seq 1, then second half of seq 0 in one mixed-seq batch
        for (size_t i = 0; i < 20; ++i) {
            batch.add(p0[i], (llama_pos) i, 0, false);
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        batch.clear();
        for (size_t i = 0; i < p1.size(); ++i) {
            batch.add(p1[i], (llama_pos) i, 1, i + 1 == p1.size());
        }
        for (size_t i = 20; i < p0.size(); ++i) {
            batch.add(p0[i], (llama_pos) i, 0, i + 1 == p0.size());
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        const float * l1_p = llama_get_logits_ith(ctx.get(), (int32_t) p1.size() - 1);
        const float * l0_p = llama_get_logits_ith(ctx.get(), (int32_t) (p1.size() + p0.size() - 20) - 1);
        float max_d0 = 0, max_d1 = 0;
        const double e0 = calc_nmse(ref0[0], std::vector<float>(l0_p, l0_p + n_vocab), max_d0);
        const double e1 = calc_nmse(ref1[0], std::vector<float>(l1_p, l1_p + n_vocab), max_d1);
        CHECK(e0 < 1e-5, "%s Scenario A prefill seq0 nmse=%.3e max=%.3e", llm_arch_name(arch), e0, max_d0);
        CHECK(e1 < 1e-5, "%s Scenario A prefill seq1 nmse=%.3e max=%.3e", llm_arch_name(arch), e1, max_d1);

        // Concurrent decode steps (both seq 0 and seq 1 in every batch!)
        double worst_e0 = e0, worst_e1 = e1;
        for (size_t step = 0; step < g0.size(); ++step) {
            batch.clear();
            batch.add(g0[step], (llama_pos) (p0.size() + step), 0, true);
            batch.add(g1[step], (llama_pos) (p1.size() + step), 1, true);
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

            const float * ld0 = llama_get_logits_ith(ctx.get(), 0);
            const float * ld1 = llama_get_logits_ith(ctx.get(), 1);
            float md0 = 0, md1 = 0;
            const double ed0 = calc_nmse(ref0[step + 1], std::vector<float>(ld0, ld0 + n_vocab), md0);
            const double ed1 = calc_nmse(ref1[step + 1], std::vector<float>(ld1, ld1 + n_vocab), md1);
            worst_e0 = std::max(worst_e0, ed0);
            worst_e1 = std::max(worst_e1, ed1);
            CHECK(ed0 < 1e-5, "%s Scenario A step %zu seq0 nmse=%.3e max=%.3e", llm_arch_name(arch), step, ed0, md0);
            CHECK(ed1 < 1e-5, "%s Scenario A step %zu seq1 nmse=%.3e max=%.3e", llm_arch_name(arch), step, ed1, md1);
        }
        printf("  Scenario A (2-seq unified pos_mode):     OK (worst nmse seq0=%.2e, seq1=%.2e)\n", worst_e0, worst_e1);
    }

    // Scenario B: Shared prefix via seq_cp + diverging continuations + seq_rm eviction
    {
        const auto prefix = make_seq_toks(300, 24);
        const auto cont0  = make_seq_toks(301, 20);
        const auto cont1  = make_seq_toks(302, 20);
        const auto tail0  = make_seq_toks(303, 6);

        std::vector<llama_token> full0 = prefix; full0.insert(full0.end(), cont0.begin(), cont0.end());
        std::vector<llama_token> full1 = prefix; full1.insert(full1.end(), cont1.begin(), cont1.end());
        const auto sref0 = run_single_seq_ref(model.get(), full0, tail0);
        const auto sref1 = run_single_seq_ref(model.get(), full1, {});

        auto ctx = make_ctx(model.get(), 512, 2, true);
        llama_memory_t mem = llama_get_memory(ctx.get());
        common_batch batch(ctx.get());

        // Prefill shared prefix on seq 0
        for (size_t i = 0; i < prefix.size(); ++i) {
            batch.add(prefix[i], (llama_pos) i, 0, false);
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        // Copy shared prefix to seq 1 (sets seq_mask = 0b11 on prefix cells!)
        llama_memory_seq_cp(mem, 0, 1, 0, -1);

        // Decode diverging continuations concurrently in one batch
        batch.clear();
        for (size_t i = 0; i < cont0.size(); ++i) {
            batch.add(cont0[i], (llama_pos) (prefix.size() + i), 0, i + 1 == cont0.size());
        }
        for (size_t i = 0; i < cont1.size(); ++i) {
            batch.add(cont1[i], (llama_pos) (prefix.size() + i), 1, i + 1 == cont1.size());
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        const float * lc0 = llama_get_logits_ith(ctx.get(), (int32_t) cont0.size() - 1);
        const float * lc1 = llama_get_logits_ith(ctx.get(), (int32_t) (cont0.size() + cont1.size()) - 1);
        float md0 = 0, md1 = 0;
        const double ec0 = calc_nmse(sref0[0], std::vector<float>(lc0, lc0 + n_vocab), md0);
        const double ec1 = calc_nmse(sref1[0], std::vector<float>(lc1, lc1 + n_vocab), md1);
        CHECK(ec0 < 1e-5, "%s Scenario B shared-prefix seq0 nmse=%.3e max=%.3e", llm_arch_name(arch), ec0, md0);
        CHECK(ec1 < 1e-5, "%s Scenario B shared-prefix seq1 nmse=%.3e max=%.3e", llm_arch_name(arch), ec1, md1);

        // Evict seq 1 completely (clears bit 1 from shared prefix cells & frees seq 1 private cells)
        GGML_ASSERT(llama_memory_seq_rm(mem, 1, -1, -1));

        // Continue decoding seq 0 and verify exact match with single-seq reference
        double worst_post = ec0;
        for (size_t step = 0; step < tail0.size(); ++step) {
            batch.clear();
            batch.add(tail0[step], (llama_pos) (full0.size() + step), 0, true);
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            const float * lt = llama_get_logits_ith(ctx.get(), 0);
            float mdt = 0;
            const double et = calc_nmse(sref0[step + 1], std::vector<float>(lt, lt + n_vocab), mdt);
            worst_post = std::max(worst_post, et);
            CHECK(et < 1e-5, "%s Scenario B post-evict step %zu nmse=%.3e max=%.3e", llm_arch_name(arch), step, et, mdt);
        }
        printf("  Scenario B (seq_cp shared + seq_rm):     OK (nmse seq0=%.2e, seq1=%.2e, post-rm=%.2e)\n", ec0, ec1, worst_post);
    }

    // Scenario C: 4 concurrent sequences (unified KV, bits 0..3)
    {
        std::vector<std::vector<llama_token>> ps(4), gs(4);
        std::vector<std::vector<std::vector<float>>> refs(4);
        for (int s = 0; s < 4; ++s) {
            ps[s] = make_seq_toks(400 + s * 10, 20 + s * 6);
            gs[s] = make_seq_toks(405 + s * 10, 4);
            refs[s] = run_single_seq_ref(model.get(), ps[s], gs[s]);
        }

        auto ctx = make_ctx(model.get(), 512, 4, true);
        common_batch batch(ctx.get());
        for (int s = 0; s < 4; ++s) {
            for (size_t i = 0; i < ps[s].size(); ++i) {
                batch.add(ps[s][i], (llama_pos) i, s, i + 1 == ps[s].size());
            }
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        double worst = 0.0;
        for (size_t step = 0; step < 4; ++step) {
            batch.clear();
            for (int s = 0; s < 4; ++s) {
                batch.add(gs[s][step], (llama_pos) (ps[s].size() + step), s, true);
            }
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            for (int s = 0; s < 4; ++s) {
                const float * ls = llama_get_logits_ith(ctx.get(), s);
                float md = 0;
                const double es = calc_nmse(refs[s][step + 1], std::vector<float>(ls, ls + n_vocab), md);
                worst = std::max(worst, es);
                CHECK(es < 1e-5, "%s Scenario C step %zu seq%d nmse=%.3e max=%.3e", llm_arch_name(arch), step, s, es, md);
            }
        }
        printf("  Scenario C (4-seq unified pos_mode):     OK (worst nmse=%.2e)\n", worst);
    }

    // Scenario D: Fallback modes (n_seq_max=10 > 8 unified, AND n_seq_max=2 non-unified)
    for (auto [n_seq_max, unified, label] : std::vector<std::tuple<uint32_t, bool, const char *>>{
            { 10u, true,  "10-seq unified fallback" },
            {  2u, false, "2-seq non-unified"       } }) {
        auto ctx = make_ctx(model.get(), 512, n_seq_max, unified);
        common_batch batch(ctx.get());
        for (size_t i = 0; i < p0.size(); ++i) batch.add(p0[i], (llama_pos) i, 0, i + 1 == p0.size());
        for (size_t i = 0; i < p1.size(); ++i) batch.add(p1[i], (llama_pos) i, 1, i + 1 == p1.size());
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);

        double worst = 0.0;
        for (size_t step = 0; step < 4; ++step) {
            batch.clear();
            batch.add(g0[step], (llama_pos) (p0.size() + step), 0, true);
            batch.add(g1[step], (llama_pos) (p1.size() + step), 1, true);
            GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            float md0 = 0, md1 = 0;
            const double ed0 = calc_nmse(ref0[step + 1], std::vector<float>(llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ctx.get(), 0) + n_vocab), md0);
            const double ed1 = calc_nmse(ref1[step + 1], std::vector<float>(llama_get_logits_ith(ctx.get(), 1), llama_get_logits_ith(ctx.get(), 1) + n_vocab), md1);
            worst = std::max({ worst, ed0, ed1 });
            CHECK(ed0 < 1e-5, "%s Scenario D (%s) step %zu seq0 nmse=%.3e", llm_arch_name(arch), label, step, ed0);
            CHECK(ed1 < 1e-5, "%s Scenario D (%s) step %zu seq1 nmse=%.3e", llm_arch_name(arch), label, step, ed1);
        }
        printf("  Scenario D (%-24s): OK (worst nmse=%.2e)\n", label, worst);
    }
}

int main(int argc, char ** argv) {
    common_log_set_verbosity_thold(LOG_LEVEL_ERROR);
    common_init();
    llama_backend_init();

    const char * backend_name = "CPU";
    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) && i + 1 < argc) {
            backend_name = argv[++i];
        }
    }

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (!dev) {
        fprintf(stderr, "Unknown backend device: %s\n", backend_name);
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    GGML_ASSERT(backend != nullptr);

    test_pos_seq_helpers();
    test_op_packed_vs_dense(backend);

    // Sparse top_k=16 (exercises packed pos_mode DSA/QSA selection), QSA tile-mask D256/GQA4, AND large top_k=131072
    test_e2e_arch(LLM_ARCH_NEMOCHONK,  dev, 16);
    test_e2e_arch(LLM_ARCH_QWEN4EXP,   dev, 16, false);
    test_e2e_arch(LLM_ARCH_QWEN4EXP,   dev, 16, true);
    test_e2e_arch(LLM_ARCH_QWEN4EXP,   dev, 131072);
    test_e2e_arch(LLM_ARCH_GLM5_NEXT,  dev, 16);
    test_e2e_arch(LLM_ARCH_DEEPSEEK32, dev, 16);
    test_e2e_arch(LLM_ARCH_LLAMA,      dev, 16);

    ggml_backend_free(backend);
    llama_backend_free();

    if (g_failures == 0) {
        printf("\nALL MULTI-SEQUENCE CONCURRENCY TESTS PASSED (0 failures)!\n");
        return 0;
    } else {
        fprintf(stderr, "\nFAILED: %d check(s) failed!\n", g_failures);
        return 1;
    }
}
