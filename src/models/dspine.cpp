#include "models.h"

#include "llama-impl.h"

#include <cmath>
#include <vector>

void llama_model_dflash::load_tensors_dspine() {
    LLAMA_LOAD_LOCALS;

    // DSpine: code bridge after every layer, its last write is refined over the top-k lattice
    const struct ggml_tensor * codebook_meta = ml->get_tensor_meta("dspine_codebook.weight");
    const struct ggml_tensor * gate_meta     = ml->get_tensor_meta("dspine_gate.weight");
    if (!codebook_meta || !gate_meta) {
        throw std::runtime_error("DSpine model is missing its code bridge tensors");
    }

    const int64_t code  = codebook_meta->ne[0];
    const int64_t rank  = gate_meta->ne[1];
    const int64_t top_k = hparams.dflash_selector_top_k;
    if (top_k < 2 || n_embd < top_k * (top_k + 1) || hparams.dflash_block_size < 2) {
        throw std::runtime_error("invalid DSpine metadata");
    }

    dspine_codebook  = create_tensor(tn(LLM_TENSOR_DSPINE_CODEBOOK,  "weight"), { code, n_vocab }, 0);
    dspine_gate      = create_tensor(tn(LLM_TENSOR_DSPINE_GATE,      "weight"), { code, rank }, 0);
    dspine_gate_b    = create_tensor(tn(LLM_TENSOR_DSPINE_GATE,      "bias"),   { rank }, 0);
    dspine_pred_gate = create_tensor(tn(LLM_TENSOR_DSPINE_PRED_GATE, "weight"), { code, rank }, 0);
    dspine_prev      = create_tensor(tn(LLM_TENSOR_DSPINE_PREV,      "weight"), { code, rank }, 0);
    for (int i = 0; i < n_layer; ++i) {
        layers[i].dspine_read  = create_tensor(tn(LLM_TENSOR_DSPINE_READ,  "weight", i), { n_embd, code }, 0);
        layers[i].dspine_write = create_tensor(tn(LLM_TENSOR_DSPINE_WRITE, "weight", i), { rank, n_embd }, 0);
    }

    LLAMA_LOG_INFO("%s: DSpine code bridge (code = %lld, rank = %lld, top-k = %lld)\n", __func__,
            (long long) code, (long long) rank, (long long) top_k);
}

ggml_tensor * llama_model_dflash::get_d2t_i32() const {
    if (!d2t || !d2t->buffer) {
        return nullptr;
    }
    if (d2t_i32.src_d2t == d2t && d2t_i32.tensor != nullptr) {
        return d2t_i32.tensor;
    }
    GGML_ASSERT(d2t->type == GGML_TYPE_I64);
    const int64_t n_draft_vocab = d2t->ne[0];
    const int64_t n_vocab_full  = (int64_t) vocab.n_tokens();

    std::vector<int64_t> ids64((size_t) n_draft_vocab);
    ggml_backend_tensor_get(d2t, ids64.data(), 0, ggml_nbytes(d2t));

    std::vector<int32_t> ids32((size_t) n_draft_vocab);
    for (int64_t i = 0; i < n_draft_vocab; ++i) {
        const int64_t v = ids64[(size_t) i];
        GGML_ASSERT(v >= 0 && v < n_vocab_full);
        ids32[(size_t) i] = (int32_t) v;
    }

    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx { ggml_init(ip) };
    ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 1, n_draft_vocab);
    ggml_set_name(t, "d2t_i32");

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(d2t->buffer);
    ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
    GGML_ASSERT(buf != nullptr && "failed to allocate DSpine d2t_i32 cache");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(t, ids32.data(), 0, ids32.size() * sizeof(int32_t));

    d2t_i32.src_d2t = d2t;
    d2t_i32.ctx     = std::move(ctx);
    d2t_i32.buf     = std::move(buf);
    d2t_i32.tensor  = t;
    return d2t_i32.tensor;
}

// anchor (token 0) of every block
static ggml_tensor * dspine_anchor_ids(llm_graph_context & g, ggml_tensor * tokens, int64_t block, int64_t n_blocks) {
    return ggml_cont_1d(g.ctx0, ggml_view_2d(g.ctx0, tokens, 1, n_blocks, block * tokens->nb[0], 0), n_blocks);
}

// DSpine code bridge write after layer il: every row reads a unit code from its hidden state (the anchor row
// uses its token's codebook row), then row t gets a gated message from the code of row t-1
ggml_tensor * llama_model_dflash::build_dspine_write(llm_graph_context & g, const llama_model & model,
        ggml_tensor * cur, ggml_tensor * tokens, int il, dspine_stash * stash) {
    ggml_context * ctx0 = g.ctx0;

    const auto & layer = model.layers[il];

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];
    const float   eps      = g.hparams.f_norm_rms_eps;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    if (block < 2) {
        return cur;
    }

    // codes are L2-normalized, so the read is scale-invariant and only the rms is kept for the write
    ggml_tensor * rms = ggml_sqrt(ctx0, ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, cur)), 1.0f / n_embd));

    ggml_tensor * codes = g.build_lora_mm(layer.dspine_read, ggml_rms_norm(ctx0, cur, eps));
    codes = ggml_scale(ctx0, ggml_l2_norm(ctx0, codes, eps), sqrtf((float) code));
    g.cb(codes, "dspine_codes", il);

    ggml_tensor * anchor_codes = ggml_get_rows(ctx0, model.dspine_codebook, dspine_anchor_ids(g, tokens, block, n_blocks));
    anchor_codes = ggml_scale(ctx0, ggml_reshape_3d(ctx0, anchor_codes, code, 1, n_blocks), sqrtf((float) code));

    codes = ggml_reshape_3d(ctx0, codes, code, block, n_blocks);
    codes = ggml_concat(ctx0, anchor_codes,
            ggml_cont(ctx0, ggml_view_3d(ctx0, codes, code, block - 1, n_blocks, codes->nb[1], codes->nb[2], codes->nb[1])), 1);
    codes = ggml_reshape_2d(ctx0, codes, code, n_tokens);

    ggml_tensor * q = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_gate,      codes), rank, block, n_blocks);
    ggml_tensor * s = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_pred_gate, codes), rank, block, n_blocks);
    ggml_tensor * v = ggml_reshape_3d(ctx0, g.build_lora_mm(model.dspine_prev,      codes), rank, block, n_blocks);

    const auto rows = [&](ggml_tensor * t, int64_t beg) {
        return ggml_view_3d(ctx0, t, rank, block - 1, n_blocks, t->nb[1], t->nb[2], beg * t->nb[1]);
    };

    // message(t) = sigmoid(Wg c_t + Wp c_(t-1) + b) * (Wv c_(t-1)), nothing for the anchor row
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, rows(q, 1), rows(s, 0)), model.dspine_gate_b));
    ggml_tensor * msg  = ggml_mul(ctx0, gate, rows(v, 0));

    ggml_tensor * delta = g.build_lora_mm(layer.dspine_write, ggml_reshape_2d(ctx0, msg, rank, (block - 1) * n_blocks));
    delta = ggml_pad_ext(ctx0, ggml_reshape_3d(ctx0, delta, n_embd, block - 1, n_blocks), 0, 0, 1, 0, 0, 0, 0, 0);
    delta = ggml_mul(ctx0, ggml_reshape_2d(ctx0, delta, n_embd, n_tokens), rms);

    if (stash) {
        stash->raw = cur;
        stash->rms = rms;
        stash->q   = ggml_reshape_2d(ctx0, q, rank, n_tokens);
    }

    return ggml_add(ctx0, cur, delta);
}

// DSpine serial refinement: redo the last bridge write once per exact predecessor candidate and score the top-k
// candidates of every row, packed like the DFlash2 lattice: [cand (k), scores (k x k, predecessor-major)].
// Supports both full-vocab heads and FR65k cut heads (model.d2t != nullptr): cand_draft indexes output.weight
// while cand_tgt indexes dspine_codebook and is written into the packed lattice.
void llama_model_dflash::build_dspine_lattice(llm_graph_context & g, const llama_model & model,
        ggml_tensor * tokens, ggml_tensor * output, ggml_tensor * logits_draft, const dspine_stash & stash) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t top_k    = g.hparams.dflash_selector_top_k;
    const int64_t code     = model.dspine_codebook->ne[0];
    const int64_t rank     = model.dspine_gate->ne[1];

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    const int64_t block = n_tokens / n_blocks;
    const int64_t n_pos = block - 1;
    if (block < 2 || block > (int64_t) g.hparams.dflash_block_size || stash.raw == nullptr) {
        return;
    }

    const int64_t n_logits_rows = logits_draft->ne[1];
    const bool    skip_anchor   = (n_logits_rows == n_pos * n_blocks);
    GGML_ASSERT(n_logits_rows == n_tokens || skip_anchor);

    // rows 1..block-1 of every block, with a broadcast candidate dim: [ne0, 1, n_pos, n_blocks]
    const auto pos_rows = [&](ggml_tensor * t) {
        ggml_tensor * t3 = ggml_reshape_3d(ctx0, t, t->ne[0], block, n_blocks);
        t3 = ggml_cont(ctx0, ggml_view_3d(ctx0, t3, t->ne[0], n_pos, n_blocks, t3->nb[1], t3->nb[2], t3->nb[1]));
        return ggml_reshape_4d(ctx0, t3, t->ne[0], 1, n_pos, n_blocks);
    };

    ggml_tensor * cand_draft = nullptr;
    if (skip_anchor) {
        cand_draft = ggml_reshape_3d(ctx0, ggml_top_k(ctx0, logits_draft, top_k), top_k, n_pos, n_blocks);
    } else {
        ggml_tensor * cand = ggml_reshape_3d(ctx0, ggml_top_k(ctx0, logits_draft, top_k), top_k, block, n_blocks);
        cand_draft = ggml_cont(ctx0, ggml_view_3d(ctx0, cand, top_k, n_pos, n_blocks, cand->nb[1], cand->nb[2], cand->nb[1]));
    }

    // Remap draft-vocab candidate indices -> target-vocab token IDs for codebook lookup & lattice output
    ggml_tensor * cand_tgt = cand_draft;
    if (model.d2t != nullptr) {
        ggml_tensor * d2t_i32_t = static_cast<const llama_model_dflash &>(model).get_d2t_i32();
        if (d2t_i32_t == nullptr) {
            // Dry-run / --fit (no_alloc): d2t->buffer is not allocated yet, create a shape placeholder
            d2t_i32_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, model.d2t->ne[0]);
            ggml_set_name(d2t_i32_t, "d2t_i32_dryrun");
        }
        ggml_tensor * flat_draft = ggml_reshape_1d(ctx0, cand_draft, top_k * n_pos * n_blocks);
        ggml_tensor * flat_tgt   = ggml_get_rows(ctx0, d2t_i32_t, flat_draft);
        cand_tgt = ggml_reshape_3d(ctx0, flat_tgt, top_k, n_pos, n_blocks);
    }

    // exact predecessor codes: the anchor for row 1, the target-vocab candidates of row t-1 for row t
    ggml_tensor * pred = ggml_get_rows(ctx0, model.dspine_codebook, dspine_anchor_ids(g, tokens, block, n_blocks));
    pred = ggml_repeat_4d(ctx0, ggml_reshape_4d(ctx0, pred, code, 1, 1, n_blocks), code, top_k, 1, n_blocks);
    if (n_pos > 1) {
        ggml_tensor * prev_ids = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_tgt, top_k, n_pos - 1, n_blocks, cand_tgt->nb[1], cand_tgt->nb[2], 0));
        ggml_tensor * prev = ggml_get_rows(ctx0, model.dspine_codebook, ggml_reshape_1d(ctx0, prev_ids, top_k * (n_pos - 1) * n_blocks));
        pred = ggml_concat(ctx0, pred, ggml_reshape_4d(ctx0, prev, code, top_k, n_pos - 1, n_blocks), 2);
    }
    pred = ggml_scale(ctx0, ggml_reshape_2d(ctx0, pred, code, top_k * n_pos * n_blocks), sqrtf((float) code));

    ggml_tensor * gp = ggml_reshape_4d(ctx0, g.build_lora_mm(model.dspine_pred_gate, pred), rank, top_k, n_pos, n_blocks);
    ggml_tensor * pv = ggml_reshape_4d(ctx0, g.build_lora_mm(model.dspine_prev,      pred), rank, top_k, n_pos, n_blocks);

    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_add(ctx0, gp, pos_rows(stash.q)), model.dspine_gate_b));
    ggml_tensor * msg  = ggml_mul(ctx0, gate, pv);

    const auto & last = model.layers[g.n_layer - 1];
    ggml_tensor * delta = g.build_lora_mm(last.dspine_write, ggml_reshape_2d(ctx0, msg, rank, top_k * n_pos * n_blocks));
    delta = ggml_reshape_4d(ctx0, delta, n_embd, top_k, n_pos, n_blocks);

    ggml_tensor * refined = ggml_add(ctx0, ggml_mul(ctx0, delta, pos_rows(stash.rms)), pos_rows(stash.raw));
    refined = g.build_norm(refined, model.output_norm, NULL, LLM_NORM_RMS, -1);
    g.cb(refined, "dspine_refined", -1);

    // table[k][j]: logit of candidate k after the write with predecessor candidate j
    ggml_tensor * head = ggml_get_rows(ctx0, output, ggml_reshape_1d(ctx0, cand_draft, top_k * n_pos * n_blocks));
    head = ggml_reshape_4d(ctx0, head, n_embd, top_k, n_pos, n_blocks);
    ggml_tensor * table = ggml_mul_mat(ctx0, head, refined);
    if (g.hparams.f_logit_scale != 0.0f) {
        table = ggml_scale(ctx0, table, g.hparams.f_logit_scale);
    }
    if (g.hparams.f_final_logit_softcapping > 0.0f) {
        table = ggml_scale(ctx0, table, 1.0f / g.hparams.f_final_logit_softcapping);
        table = ggml_tanh(ctx0, table);
        table = ggml_scale(ctx0, table, g.hparams.f_final_logit_softcapping);
    }

    ggml_tensor * row = ggml_concat(ctx0,
            ggml_cast(ctx0, cand_tgt, GGML_TYPE_F32),
            ggml_reshape_3d(ctx0, table, top_k * top_k, n_pos, n_blocks), 0);
    row = ggml_pad(ctx0, row, n_embd - top_k - top_k * top_k, 0, 0, 0);

    ggml_tensor * packed = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
    packed = ggml_reshape_2d(ctx0, ggml_concat(ctx0, packed, row, 1), n_embd, n_tokens);
    g.cb(packed, "dspine_lattice", -1);

    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}
