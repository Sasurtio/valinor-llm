#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <numeric>
#include <tuple>

// Mistral NemoChonk (hybrid gated-delta-net / MQA, wide-residual hyper-connection streams, latent MoE)
// ref: https://github.com/ggml-org/llama.cpp/pull/35028
//
// Port notes (Avalon):
//  - text only; the MTP head and the vision tower are not ported
//  - DSA: each MQA layer scores the cached cells with a lightning indexer (llama_memory_hybrid_idx's per-token
//    indexer key cache) and attends the top `indexer_top_k` (2048) of them. While the cache holds no more cells
//    than that the attention is dense and the indexer only writes its keys, which is exact
//  - TP is not supported (llm_arch_supports_sm_tensor)

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    // an MTP draft file carries the trunk's hyperparameters and one more block: attention + MoE
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    // an MTP draft file holds the MTP block alone (blk.<n_layer>): the trunk's tensors are in the target's file
    const bool draft = n_layer_nextn > 0;
    if (draft && !ml.load_mtp) {
        throw std::runtime_error("this is a NemoChonk MTP head: load it as the draft model of the main GGUF (--spec-type draft-mtp -md)");
    }

    if (!draft) {
        tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
        output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    } else {
        // the draft takes the target's embeddings and LM head (llama_model_share_mtp_io): the same tensors the target
        // uses, so no second 1.5 GB copy of each in memory and the draft's logits are the target's head applied to its
        // own hidden state. LLAMA_NEMOCHONK_MTP_OWN_IO=1 keeps the file's own copies (a file without them always shares)
        static const bool own_io = getenv("LLAMA_NEMOCHONK_MTP_OWN_IO") && atoi(getenv("LLAMA_NEMOCHONK_MTP_OWN_IO")) != 0;
        const int io_flags = TENSOR_NOT_REQUIRED | (own_io ? 0 : TENSOR_SKIP);
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, io_flags);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), {n_embd, n_vocab}, io_flags);
    }

    for (int i = draft ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, 0);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, 0);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, 0);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read  = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// the cells of the indexer key cache that this ubatch's keys are written to (its slots are its own: llama_memory_hybrid_idx)
class llama_model_nemochonk::llm_graph_input_idx : public llm_graph_input_i {
public:
    explicit llm_graph_input_idx(const llama_memory_hybrid_idx_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_idx() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return mctx->get_idx() != nullptr && k_idxs->ne[0] == (int64_t) params.ubatch.n_tokens;
    }

    ggml_tensor * k_idxs = nullptr; // I64 [n_tokens]

    const llama_memory_hybrid_idx_context * mctx;
};

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft != (hparams.n_layer_nextn > 0)) {
        throw std::runtime_error("NemoChonk MTP: the draft head and its context type do not match (the head is a separate draft GGUF)");
    }
    auto * inp = build_inp_mem_hybrid();
    // nemochonk always builds llama_memory_hybrid_idx, so this downcast is safe; the indexer cache inside it is
    // absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    if (mctx_hyb->get_idx() != nullptr) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                    "the indexer cache is a side buffer over the attention cells: same n_kv");
        auto idx = std::make_unique<llm_graph_input_idx>(mctx_hyb);
        idx->k_idxs = mctx_hyb->get_idx()->build_input_k_idxs(ctx0, ubatch);
        inp_idx = (llm_graph_input_idx *) res->add_input(std::move(idx));
    }
    auto * ids = build_inp_out_ids();
    ggml_tensor * x;
    if (draft) {
        // narrows to the output rows itself, ahead of its MoE
        x = build_mtp(inp, ids);
    } else {
        x = build_trunk(inp);
        if (crop_before_nextn(ids)) {
            x = ggml_get_rows(ctx0, x, ids);
        }
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    if (model.output) {
        res->t_logits = build_lora_mm(model.output, x);
    } else {
        // a draft built alone, for --fit to measure it before the target's LM head exists (llama_model_share_mtp_io)
        res->t_logits = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t) model.vocab.n_tokens(), x->ne[1]);
        ggml_set_input(res->t_logits);
    }
    cb(res->t_logits, "result_output", -1);
    ggml_build_forward_expand(gf, res->t_logits);
}

// The MTP draft head. Its inputs are the next token's embedding and the target's last hidden state (the normed output that
// feeds the LM head; for the following draft steps, its own). One attention + MoE block, no hyper-connection streams:
//   x = eh_proj [norm_e(embd); norm_h(h)];  r = x + attn(attn_norm(x));  out = shared_head_norm(r + moe(ffn_norm(r), routed(x)))
// The routed experts read the block input x, normed, where the trunk's read the stream that entered the block.
ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp, ggml_tensor * ids) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    GGML_ASSERT(l.nextn.eh_proj && l.nextn.enorm && l.nextn.hnorm && l.nextn.shared_head_norm &&
                "NemoChonk MTP block missing, load the MTP head as the draft model");

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(input->tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(input->embd);
    input->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->h);
    // the target's rows are copied on the device when the draft context has their source (llama_set_mtp_h_from), else the
    // host fills h from the batch
    input->h_src = cparams.mtp_h_src;
    input->h_dev = input->h_src && (input->h_src->src || input->h_src->host);
    if (input->h_dev) {
        cb(input->h, "mtp_h_input_dev", -1);
    } else {
        ggml_set_name(input->h, "mtp_h_input");
    }

    ggml_tensor * e;
    if (!ubatch.token) {
        e = input->embd;
    } else if (model.tok_embd) {
        e = ggml_get_rows(ctx0, model.tok_embd, input->tokens);
    } else {
        // built alone for --fit: the target's embedding rows stand in, as an input of their shape
        e = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(e);
    }
    cb(e, "mtp_tok_embd", il);
    ggml_tensor * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    cb(x, "mtp_eh_proj", il);

    ggml_tensor * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "attn_norm", il);
    ggml_tensor * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cb(residual, "mtp_attn_out", il);

    // the attention above wrote every token's keys; only the output rows go through the MoE when nothing reads the others
    if (crop_before_nextn(ids)) {
        residual = ggml_get_rows(ctx0, residual, ids);
        x        = ggml_get_rows(ctx0, x, ids);
    }

    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    cb(cur, "mtp_ffn_out", il);

    cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "h_nextn", -1);
    return cur;
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    // n_stream copies of the embedding: [n_stream, n_embd*n_tokens]
    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);

    // read: weighted sum of the streams, then RMS norm
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    // write: mix the streams and add the sublayer output with per-stream weights
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    return read(model.hc_head_read, model.output_norm, -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);
    // no RoPE; the indexer writes this token's key into its cache, then (once the cache is longer than top_k) limits
    // the attention to the cells it selects
    ggml_tensor * mask = build_indexer_mask(inp, x, il);
    if (!mask) {
        return build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il);
    }
    return build_attn_masked(inp->get_attn(), l.wo, q, k, v, mask, 1.0f/sqrtf(n_embd_head_k), il);
}

// DSA (ref: the PR's build_indexer_mask). The indexer reads the same normed block input as q/k/v:
//   key    = LayerNorm(indexer_attn_k x), one head of indexer_head_size, cached for every token
//   query  = indexer_attn_q_b LayerNorm(x), indexer_n_head heads
//   weight = indexer_proj x / sqrt(head_size * n_head)
//   score  = sum_h weight_h * relu(q_h . key)      (ggml_lightning_indexer, masked by the attention's own mask)
// and the attention keeps the indexer_top_k best cells of each query
ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    if (!inp_idx) {
        return nullptr;
    }

    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    cb(k, "indexer_k", il);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, inp_idx->k_idxs, il));

    // up to indexer_top_k cells every cell is selected: dense attention gives the same result
    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il); // [dim, 1, n_kv, streams]
    const int64_t streams = keys->ne[3];
    const int64_t tokens  = n_tokens / streams;

    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    cb(q, "indexer_q", il);
    // the weights are pre-scaled: no scaling pass over the [n_kv, tokens] scores
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf((float) (dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);
    cb(weights, "indexer_weights", il);

    ggml_tensor * mask  = inp->get_attn()->get_kq_mask();
    ggml_tensor * score = nullptr;
    if (cparams.fused_lid) {
        score = ggml_lightning_indexer(ctx0, q, keys, weights, mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
        cb(score, "indexer_score", il);
        res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    } else {
        // the backend has no fused indexer: relu(q.k) * weight summed over the heads, then the mask
        auto * qp = ggml_permute(ctx0, q,    0, 2, 1, 3); // [dim, tokens, heads, streams]
        auto * kp = ggml_permute(ctx0, keys, 0, 2, 1, 3); // [dim, n_kv, 1, streams]
        auto * kq = ggml_mul_mat(ctx0, kp, qp);           // [n_kv, tokens, heads, streams]
        kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3)); // [heads, tokens, n_kv, streams]
        score = ggml_mul(ctx0, ggml_relu(ctx0, kq), weights);
        score = ggml_sum_rows(ctx0, score);
        score = ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3)); // [n_kv, tokens, 1, streams]
        score = ggml_add(ctx0, score, mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
        cb(score, "indexer_score", il);
    }

    auto * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, hparams.indexer_top_k)); // [top_k, tokens, 1, streams]
    cb(top_k, "indexer_top_k", il);
    return build_top_k_mask(mask, top_k, il);
}

// the attention mask with every cell outside the selection at -inf (the causal mask is kept: a selected cell that the
// mask hides stays hidden, which is what happens to the -inf scores picked when fewer than top_k cells are visible)
ggml_tensor * llama_model_nemochonk::graph::build_top_k_mask(ggml_tensor * kq_mask, ggml_tensor * top_k, int il) {
    GGML_ASSERT(kq_mask && top_k);

    ggml_tensor * all = ggml_fill(ctx0, kq_mask, -INFINITY);
    all = ggml_view_4d(ctx0, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);

    ggml_tensor * rows = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, 1, rows->ne[0], rows->ne[1], rows->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * sel = ggml_set_rows(ctx0, all, zeros, rows);
    sel = ggml_view_4d(ctx0, sel, sel->ne[1], sel->ne[2], 1, sel->ne[3], sel->nb[2], sel->nb[3], sel->nb[3], 0);

    sel = ggml_add(ctx0, sel, kq_mask);
    cb(sel, "kq_mask_top_k", il);
    return sel;
}

// build_attn (llama-graph.cpp) with the attention mask given: the same rotations, cache writes, attention and output
// projection, so a layer whose mask is the whole cache's computes what build_attn does
ggml_tensor * llama_model_nemochonk::graph::build_attn_masked(
        llm_graph_input_attn_kv * inp, ggml_tensor * wo, ggml_tensor * q_cur, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor * mask, float kq_scale, int il) {
    if (inp->self_k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;
    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = build_attn_mha(q_cur, k, v, nullptr, mask, nullptr, nullptr, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot);
    }
    return build_lora_mm(wo, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    // the router and the latent projection read the shortcut stream; the shared expert reads the FFN input
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    moe_hot = static_cast<const llama_model_nemochonk &>(model).hot_layer(il);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    moe_hot = nullptr;
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

// gated delta net with 3 householder updates per token
ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il, r);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}

// ---------------------------------------------------------------------------------------------------------------------
// Hot experts (LLAMA_NEMOCHONK_HOT=1, with the experts in host memory: --cpu-moe). The expert cache of this build hosts
// gated experts only, so for NemoChonk's ungated ones this keeps, per layer, the most used experts resident on the GPU.
// Decode (a few tokens) then computes the resident experts on the GPU and only the others on the CPU (see
// llm_moe_hot in llama-graph.h): with ~85-90% of the routed experts resident, the CPU's share of a token falls to
// a tenth, and a draft's verification (up to 8 tokens) stops reading ten times the experts of one.
//   LLAMA_NEMOCHONK_HOT=1                  on
//   LLAMA_NEMOCHONK_HOT_PROFILE=FILE       the routing profile that picks the experts (see below); none: the first n
//   LLAMA_NEMOCHONK_HOT_PROFILE_OUT=FILE   collect: count the selected experts of every layer into FILE (no hot experts)
//   LLAMA_NEMOCHONK_HOT_EXPERTS=N          experts per layer instead of what the free memory of each device allows
//   LLAMA_NEMOCHONK_HOT_MARGIN_MB=N        memory left free on each device (default: 1.25 GiB, or 1/16 of the device)
// The memory is measured once the first context has reserved its compute buffers (llama_context::sched_reserve)
// ---------------------------------------------------------------------------------------------------------------------

struct llama_model_nemochonk::hot_state {
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<llm_moe_hot>             layers;   // [n_layer_all]
    // zero-copy cold experts: the host ranges registered with the GPU runtime, unregistered with the model
    std::vector<void *>                  zc_ranges;
    void                              (* zc_unregister)(void *) = nullptr;

    ~hot_state() {
        if (zc_unregister) {
            for (void * p : zc_ranges) {
                zc_unregister(p);
            }
        }
    }
};

const llm_moe_hot * llama_model_nemochonk::hot_layer(int il) const {
    if (!hot || il < 0 || (size_t) il >= hot->layers.size()) {
        return nullptr;
    }
    const llm_moe_hot * l = &hot->layers[il];
    return l->up || l->prof_fn ? l : nullptr;
}

namespace {

struct nchot_profile {
    std::mutex            mu;
    std::vector<uint32_t> counts;   // [n_layer][n_expert]
    uint32_t              n_layer  = 0;
    uint32_t              n_expert = 0;
    std::string           path;
    uint64_t              calls    = 0;
    int                   first_il = -1;
};

nchot_profile & nchot_prof() {
    static nchot_profile p;
    return p;
}

const uint32_t NCHOT_MAGIC = 0x5048434eu;   // "NCHP"

bool nchot_read_profile(const std::string & path, uint32_t n_layer, uint32_t n_expert, std::vector<uint32_t> & counts) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    uint32_t hdr[3] = {0, 0, 0};
    f.read((char *) hdr, sizeof(hdr));
    if (!f || hdr[0] != NCHOT_MAGIC || hdr[1] != n_layer || hdr[2] != n_expert) {
        return false;
    }
    counts.assign((size_t) n_layer*n_expert, 0);
    f.read((char *) counts.data(), counts.size()*sizeof(uint32_t));
    return (bool) f;
}

void nchot_write_profile(nchot_profile & p) {
    const std::string tmp = p.path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        const uint32_t hdr[3] = {NCHOT_MAGIC, p.n_layer, p.n_expert};
        f.write((const char *) hdr, sizeof(hdr));
        f.write((const char *) p.counts.data(), p.counts.size()*sizeof(uint32_t));
    }
    std::rename(tmp.c_str(), p.path.c_str());
}

// ggml_map_custom1 on a layer's selected experts [n_used, n_tokens] (I32): counts them
void nchot_prof_fn(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
    (void) dst; (void) nth;
    if (ith != 0) {
        return;
    }
    auto & p = nchot_prof();
    const int il = (int) (intptr_t) ud;
    std::lock_guard<std::mutex> lock(p.mu);
    if ((size_t) il >= p.n_layer) {
        return;
    }
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        for (int64_t k = 0; k < a->ne[0]; ++k) {
            const int32_t e = *(const int32_t *) ((const char *) a->data + t*a->nb[1] + k*a->nb[0]);
            if (e >= 0 && (uint32_t) e < p.n_expert) {
                p.counts[(size_t) il*p.n_expert + e]++;
            }
        }
    }
    // the first MoE layer's calls count the graph evaluations (layer 0 is a dense block); a small file, so often
    if (il == p.first_il && (++p.calls % 16) == 0) {
        nchot_write_profile(p);
    }
}

} // namespace

// called by llama_context::sched_reserve once its buffers exist; builds the hot experts once for the model
bool llama_nemochonk_hot_build(const llama_model & model_);
bool llama_nemochonk_hot_build(const llama_model & model_) {
    if (model_.arch != LLM_ARCH_NEMOCHONK) {
        return false;
    }
    auto & model = const_cast<llama_model_nemochonk &>(static_cast<const llama_model_nemochonk &>(model_));
    const auto & hp = model.hparams;
    if (model.hot || hp.no_alloc || hp.n_layer_nextn > 0) {
        return false;
    }
    const char * prof_out = getenv("LLAMA_NEMOCHONK_HOT_PROFILE_OUT");
    const bool on = getenv("LLAMA_NEMOCHONK_HOT") && atoi(getenv("LLAMA_NEMOCHONK_HOT")) != 0;
    if (!on && !(prof_out && *prof_out)) {
        return false;
    }
    model.hot = std::make_shared<llama_model_nemochonk::hot_state>();
    auto & hs = *model.hot;
    const uint32_t n_layer  = hp.n_layer();
    const uint32_t n_expert = hp.n_expert;
    hs.layers.assign(hp.n_layer_all, llm_moe_hot());

    if (prof_out && *prof_out) {
        // collect mode: the host-resident layers' routing is counted, nothing is made resident
        auto & p = nchot_prof();
        std::lock_guard<std::mutex> lock(p.mu);
        p.n_layer = n_layer;
        p.n_expert = n_expert;
        p.path = prof_out;
        p.counts.assign((size_t) n_layer*n_expert, 0);
        std::vector<uint32_t> old;
        if (nchot_read_profile(p.path, n_layer, n_expert, old)) {
            p.counts = old;   // keep adding to an earlier run's counts
        }
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (model.layers[il].ffn_up_exps) {
                hs.layers[il].prof_fn = nchot_prof_fn;
                hs.layers[il].prof_ud = (void *) (intptr_t) il;
                if (p.first_il < 0) {
                    p.first_il = (int) il;
                }
            }
        }
        fprintf(stderr, "nemochonk hot experts: collecting the routing profile into %s\n", prof_out);
        return true;
    }

    // the layers whose experts are in host memory, by the device that runs the layer
    std::map<ggml_backend_dev_t, std::vector<uint32_t>> by_dev;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        if (!l.ffn_up_exps || !l.ffn_down_exps || !l.ffn_up_exps->buffer || !ggml_backend_buffer_is_host(l.ffn_up_exps->buffer) ||
                l.ffn_up_exps->nb[2] != l.ffn_up_exps->nb[1]*l.ffn_up_exps->ne[1] ||
                l.ffn_down_exps->nb[2] != l.ffn_down_exps->nb[1]*l.ffn_down_exps->ne[1]) {
            continue;
        }
        ggml_backend_dev_t dev = model.dev_layer((int) il);
        // LLAMA_NEMOCHONK_HOT_ALLOW_CPU=1 (a test of the graph on a CPU-only machine): the "resident" copies in host memory
        static const bool allow_cpu = getenv("LLAMA_NEMOCHONK_HOT_ALLOW_CPU") && atoi(getenv("LLAMA_NEMOCHONK_HOT_ALLOW_CPU")) != 0;
        if (!dev || (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && !allow_cpu)) {
            continue;
        }
        by_dev[dev].push_back(il);
    }
    if (by_dev.empty()) {
        fprintf(stderr, "nemochonk hot experts: no layer has its experts in host memory on a GPU layer (use --cpu-moe)\n");
        return false;
    }

    std::vector<uint32_t> counts;
    const char * prof_in = getenv("LLAMA_NEMOCHONK_HOT_PROFILE");
    const bool have_prof = prof_in && *prof_in && nchot_read_profile(prof_in, n_layer, n_expert, counts);
    if (prof_in && *prof_in && !have_prof) {
        fprintf(stderr, "nemochonk hot experts: profile %s unreadable or for another model, using the first experts of each layer\n", prof_in);
    } else if (!have_prof) {
        fprintf(stderr, "nemochonk hot experts: no routing profile (LLAMA_NEMOCHONK_HOT_PROFILE), using the first experts of each layer\n");
    }
    const int64_t force_h = getenv("LLAMA_NEMOCHONK_HOT_EXPERTS") ? atoll(getenv("LLAMA_NEMOCHONK_HOT_EXPERTS")) : 0;
    const char * margin_env = getenv("LLAMA_NEMOCHONK_HOT_MARGIN_MB");
    const char * rsv_env    = getenv("LLAMA_NEMOCHONK_HOT_RESERVE_MB");

    double covered = 0.0, total_w = 0.0;
    size_t total_bytes = 0;
    for (auto & [dev, layers] : by_dev) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        // + what a draft model loaded after this will take (common/arg.cpp), shared by the devices that hot experts are on
        const size_t reserve = rsv_env ? ((size_t) atoll(rsv_env) << 20)/by_dev.size() : 0;
        const size_t margin  = (margin_env ? (size_t) atoll(margin_env) << 20 : std::max<size_t>((size_t) 1280 << 20, total_b/16)) + reserve;
        const size_t budget = free_b > margin ? free_b - margin : 0;
        size_t per_expert = 0;   // the dearest layer's: one count for all of the device's layers
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            per_expert = std::max(per_expert, (size_t) (l.ffn_up_exps->nb[2] + l.ffn_down_exps->nb[2]));
        }
        int64_t h = (int64_t) std::min<size_t>(n_expert, budget/(layers.size()*per_expert));
        if (force_h > 0) {
            h = std::min<int64_t>(force_h, n_expert);
        }
        fprintf(stderr, "nemochonk hot experts: %s: %zu layers, %.0f MiB free of %.0f, margin %.0f MiB -> %d of %u experts per layer\n",
                ggml_backend_dev_name(dev), layers.size(), free_b/1048576.0, total_b/1048576.0, margin/1048576.0, (int) h, n_expert);
        if (h < 1) {
            continue;
        }

        ggml_init_params ip = { ggml_tensor_overhead()*(3*layers.size() + 8), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            continue;
        }
        hs.ctxs.emplace_back(ctx);
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            llm_moe_hot & hl = hs.layers[il];
            hl.up   = ggml_new_tensor_3d(ctx, l.ffn_up_exps->type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   h);
            hl.down = ggml_new_tensor_3d(ctx, l.ffn_down_exps->type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], h);
            hl.map  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
            ggml_format_name(hl.up,   "hot_up.%u",   il);
            ggml_format_name(hl.down, "hot_down.%u", il);
            ggml_format_name(hl.map,  "hot_map.%u",  il);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
        if (!buf) {
            fprintf(stderr, "nemochonk hot experts: %s: the allocation failed, no hot experts there\n", ggml_backend_dev_name(dev));
            for (uint32_t il : layers) {
                hs.layers[il] = llm_moe_hot();
            }
            continue;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        hs.bufs.emplace_back(buf);
        total_bytes += ggml_backend_buffer_get_size(buf);

        std::vector<uint8_t> tmp;
        for (uint32_t il : layers) {
            const auto & l = model.layers[il];
            llm_moe_hot & hl = hs.layers[il];
            std::vector<uint32_t> order(n_expert);
            std::iota(order.begin(), order.end(), 0u);
            if (have_prof) {
                const uint32_t * c = counts.data() + (size_t) il*n_expert;
                std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return c[a] > c[b]; });
                for (uint32_t e = 0; e < n_expert; ++e) {
                    total_w += c[e];
                }
                for (int64_t k = 0; k < h; ++k) {
                    covered += c[order[k]];
                }
            }
            order.resize(h);
            std::sort(order.begin(), order.end());
            std::vector<float> map(n_expert, -1.0f);
            for (int64_t k = 0; k < h; ++k) {
                map[order[k]] = (float) k;
                const size_t su = (size_t) l.ffn_up_exps->nb[2], sd = (size_t) l.ffn_down_exps->nb[2];
                ggml_backend_tensor_set(hl.up,   (const char *) l.ffn_up_exps->data   + (size_t) order[k]*su, (size_t) k*su, su);
                ggml_backend_tensor_set(hl.down, (const char *) l.ffn_down_exps->data + (size_t) order[k]*sd, (size_t) k*sd, sd);
            }
            ggml_backend_tensor_set(hl.map, map.data(), 0, map.size()*sizeof(float));
        }
    }
    if (have_prof && total_w > 0) {
        fprintf(stderr, "nemochonk hot experts: %.0f MiB resident, %.1f%% of the profiled routing hits them\n", total_bytes/1048576.0, 100.0*covered/total_w);
    } else {
        fprintf(stderr, "nemochonk hot experts: %.0f MiB resident\n", total_bytes/1048576.0);
    }

    // Zero-copy cold experts (LLAMA_NEMOCHONK_ZC=1): the host-resident experts of the layers that have hot copies are registered
    // with the GPU runtime and read in place by the GPU (a buffer of the device's type over the mapped weights), so the product
    // of the experts that are not resident runs on the GPU too, in the same graph: no CPU hop for the ids, the CPU's products and
    // the copies of their results back. The reads cross the PCIe link (about 0.25 ms for an expert at 14 GB/s)
    if (getenv("LLAMA_NEMOCHONK_ZC") && atoi(getenv("LLAMA_NEMOCHONK_ZC")) != 0) {
        typedef bool                  (* reg_fn_t)(void *, size_t);
        typedef void                  (* unreg_fn_t)(void *);
        typedef ggml_backend_buffer_t (* from_fn_t)(ggml_backend_buffer_type_t, void *, size_t);
        const int64_t t0 = ggml_time_ms();
        const uintptr_t page = 4096;
        struct zc_item { uint32_t il; ggml_backend_dev_t dev; uintptr_t beg, end; int range; };
        std::vector<zc_item> items;
        std::map<ggml_backend_dev_t, std::tuple<reg_fn_t, unreg_fn_t, from_fn_t>> fns;
        for (auto & [dev, layers] : by_dev) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            reg_fn_t   rf = (reg_fn_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_range");
            unreg_fn_t uf = (unreg_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_range");
            from_fn_t  ff = (from_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_from_host_range");
            if (!rf || !uf || !ff) {
                fprintf(stderr, "nemochonk hot experts: %s cannot read host memory in place (backend without the zero-copy calls)\n", ggml_backend_dev_name(dev));
                continue;
            }
            fns[dev] = { rf, uf, ff };
            for (uint32_t il : layers) {
                if (!hs.layers[il].up) {
                    continue;
                }
                const auto & l = model.layers[il];
                for (const ggml_tensor * t : { l.ffn_up_exps, l.ffn_down_exps }) {
                    const uintptr_t b = (uintptr_t) t->data, e = b + ggml_nbytes(t);
                    items.push_back({ il, dev, b & ~(page - 1), (e + page - 1) & ~(page - 1), -1 });
                }
            }
        }
        // the page-aligned ranges merged where they touch, registered in pieces of at most 4 GiB
        std::vector<size_t> order(items.size());
        std::iota(order.begin(), order.end(), (size_t) 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return items[a].beg < items[b].beg; });
        struct zc_range { uintptr_t beg, end; bool ok; };
        std::vector<zc_range> ranges;
        for (size_t k : order) {
            if (!ranges.empty() && items[k].beg <= ranges.back().end) {
                ranges.back().end = std::max(ranges.back().end, items[k].end);
            } else {
                ranges.push_back({ items[k].beg, items[k].end, true });
            }
            items[k].range = (int) ranges.size() - 1;
        }
        const size_t piece_max = (size_t) 4 << 30;
        double reg_gib = 0.0;
        for (auto & r : ranges) {
            std::vector<void *> done;
            reg_fn_t rf = std::get<0>(fns.begin()->second);
            for (uintptr_t p = r.beg; p < r.end && r.ok; p += piece_max) {
                const size_t n = std::min<size_t>(piece_max, r.end - p);
                if (rf((void *) p, n)) {
                    done.push_back((void *) p);
                } else {
                    r.ok = false;
                }
            }
            if (r.ok) {
                reg_gib += (r.end - r.beg)/1073741824.0;
                hs.zc_ranges.insert(hs.zc_ranges.end(), done.begin(), done.end());
                hs.zc_unregister = std::get<1>(fns.begin()->second);
            } else {
                for (void * p : done) {
                    std::get<1>(fns.begin()->second)(p);
                }
            }
        }
        // per device: one buffer over the span of its tensors, the layers' full expert tensors placed in it by hand
        const int64_t zc_tokens = getenv("LLAMA_NEMOCHONK_ZC_MAX_TOKENS") ? atoll(getenv("LLAMA_NEMOCHONK_ZC_MAX_TOKENS")) : 4;
        size_t n_zc = 0;
        for (auto & [dev, fn] : fns) {
            uintptr_t lo = UINTPTR_MAX, hi = 0;
            std::vector<uint32_t> ok_layers;
            for (uint32_t il : by_dev.at(dev)) {
                bool ok = hs.layers[il].up != nullptr;
                uintptr_t blo = UINTPTR_MAX, bhi = 0;
                for (const zc_item & it : items) {
                    if (it.il == il && it.dev == dev) {
                        ok = ok && it.range >= 0 && ranges[it.range].ok;
                        blo = std::min(blo, it.beg);
                        bhi = std::max(bhi, it.end);
                    }
                }
                const auto & l = model.layers[il];
                ok = ok && l.ffn_up_exps->nb[1] == ggml_row_size(l.ffn_up_exps->type, l.ffn_up_exps->ne[0]) &&
                           l.ffn_down_exps->nb[1] == ggml_row_size(l.ffn_down_exps->type, l.ffn_down_exps->ne[0]);
                if (ok) {
                    ok_layers.push_back(il);
                    lo = std::min(lo, blo);
                    hi = std::max(hi, bhi);
                }
            }
            if (ok_layers.empty()) {
                continue;
            }
            ggml_backend_buffer_t buf = std::get<2>(fn)(ggml_backend_dev_buffer_type(dev), (void *) lo, hi - lo);
            if (!buf) {
                continue;
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            hs.bufs.emplace_back(buf);
            ggml_init_params ip = { ggml_tensor_overhead()*(2*ok_layers.size() + 4), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            if (!ctx) {
                continue;
            }
            hs.ctxs.emplace_back(ctx);
            for (uint32_t il : ok_layers) {
                const auto & l = model.layers[il];
                llm_moe_hot & hl = hs.layers[il];
                hl.up_zc   = ggml_new_tensor_3d(ctx, l.ffn_up_exps->type,   l.ffn_up_exps->ne[0],   l.ffn_up_exps->ne[1],   l.ffn_up_exps->ne[2]);
                hl.down_zc = ggml_new_tensor_3d(ctx, l.ffn_down_exps->type, l.ffn_down_exps->ne[0], l.ffn_down_exps->ne[1], l.ffn_down_exps->ne[2]);
                ggml_format_name(hl.up_zc,   "zc_up.%u",   il);
                ggml_format_name(hl.down_zc, "zc_down.%u", il);
                hl.up_zc->buffer   = buf;
                hl.up_zc->data     = l.ffn_up_exps->data;
                hl.down_zc->buffer = buf;
                hl.down_zc->data   = l.ffn_down_exps->data;
                hl.zc_max_tokens   = zc_tokens;
                n_zc++;
            }
        }
        fprintf(stderr, "nemochonk hot experts: zero-copy cold experts: %zu layers, %.1f GiB of host memory registered in %.1f s%s\n",
                n_zc, reg_gib, (ggml_time_ms() - t0)/1000.0, n_zc ? "" : " (none: the cold experts stay on the CPU)");
    }
    return true;
}
